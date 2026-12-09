"""Tests for the plain chat's web capability.

POST /chat now lets the chat model call the agent's web plugin tools
(web_search / web_read) through a capped tool loop before answering.
A system prompt tells the model to reach for those tools only when it
wants live web information and otherwise answer normally. These tests
cover the system prompt, the tool dispatch helper, the SSE stream
(delta, status, complete events), chat persistence (system and tool
traffic must not be saved), tool failures, and the loop cap.
"""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from app import server as server_module
from app.server import ChatRequest


EMAIL = "user@example.test"
CHAT_ID = "chat-1"


def _fake_request(session=None):
    return SimpleNamespace(session=session if session is not None else {})


class FakeChatTable:
    def __init__(self, rows=None):
        self.rows = rows or []
        self.updates = []

    def select(self, *_columns):
        return self

    def update(self, payload):
        self.updates.append(payload)
        return self

    def eq(self, *_args):
        return self

    def limit(self, _count):
        return self

    def execute(self):
        return SimpleNamespace(data=self.rows)


def _fake_sup(table):
    return SimpleNamespace(table=lambda _name: table)


def _chat_row(history=None):
    return [{
        "chat_id": CHAT_ID,
        "chat_name": "Chat",
        "role": "user",
        "content": json.dumps(history or []),
    }]


def _content_chunk(text):
    return SimpleNamespace(
        choices=[SimpleNamespace(
            delta=SimpleNamespace(content=text, tool_calls=None),
        )],
    )


def _tool_call_chunk(call_id, name, arguments):
    return SimpleNamespace(
        choices=[SimpleNamespace(
            delta=SimpleNamespace(
                content=None,
                tool_calls=[SimpleNamespace(
                    index=0,
                    id=call_id,
                    function=SimpleNamespace(name=name, arguments=arguments),
                )],
            ),
        )],
    )


class FakeStream:
    def __init__(self, chunks):
        self._chunks = list(chunks)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._chunks:
            raise StopAsyncIteration
        return self._chunks.pop(0)


class FakeChatLLM:
    model = "test-model"

    def __init__(self, streams):
        self.streams = list(streams)
        self.requests = []

    async def create_completion(self, **kwargs):
        self.requests.append(kwargs)
        stream = self.streams.pop(0)
        if callable(stream):
            stream = stream()
        return stream


def _sse_events(body):
    events = []
    for line in body.split("\n\n"):
        line = line.strip()
        if line.startswith("data: "):
            events.append(json.loads(line[len("data: "):]))
    return events


class ChatToolHelpersTests(unittest.IsolatedAsyncioTestCase):
    def test_status_text_per_tool(self):
        self.assertEqual(server_module.chat_tool_status("web_search"), "Searching the web...")
        self.assertEqual(server_module.chat_tool_status("web_read"), "Reading the webpage...")
        self.assertEqual(server_module.chat_tool_status("other"), "Using the web...")

    async def test_dispatches_search_and_read(self):
        with (
            patch(
                "taut_mcp.server.tools.web.search_web",
                new_callable=AsyncMock,
                return_value={"query": "q", "results": []},
            ) as search,
            patch(
                "taut_mcp.server.tools.web.read_webpage",
                new_callable=AsyncMock,
                return_value={"url": "u", "content": "text"},
            ) as read,
        ):
            result_search = await server_module.run_chat_tool(
                CHAT_ID, "web_search", {"query": "q", "max_results": 3},
            )
            result_read = await server_module.run_chat_tool(
                CHAT_ID, "web_read", {"url": "u"},
            )

        self.assertEqual(result_search, {"query": "q", "results": []})
        self.assertEqual(result_read, {"url": "u", "content": "text"})
        search.assert_awaited_once_with("q", max_results=3)
        read.assert_awaited_once_with("u", max_chars=8000)

    async def test_unknown_tool_raises(self):
        with self.assertRaises(ValueError):
            await server_module.run_chat_tool(CHAT_ID, "web_delete", {})


class ChatWebFlowTests(unittest.IsolatedAsyncioTestCase):
    async def _run_chat(self, llm, table, search_result=None, search_error=None):
        req = ChatRequest(chat_id=CHAT_ID, user_prompt="Search the web", effort="low")
        with (
            patch.object(server_module, "llm", llm),
            patch.object(server_module, "sup", _fake_sup(table)),
        ):
            response = await server_module.get_response(req, _fake_request({"email": EMAIL}))
            # The stream only runs while iterated, so consume it inside the
            # patch context or the real llm/sup would be used.
            body = "".join(
                [part async for part in response.body_iterator]
            )
        return _sse_events(body)

    async def test_system_prompt_steers_every_round_and_is_not_saved(self):
        llm = FakeChatLLM([
            FakeStream([_tool_call_chunk(
                "call-1", "web_search", '{"query": "news"}',
            )]),
            FakeStream([_content_chunk("Answer.")]),
        ])
        table = FakeChatTable(rows=_chat_row([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]))

        with patch(
            "taut_mcp.server.tools.web.search_web",
            AsyncMock(return_value={"query": "news", "results": []}),
        ):
            await self._run_chat(llm, table)

        # The system prompt leads every request round...
        for request in llm.requests:
            self.assertEqual(request["messages"][0], {
                "role": "system",
                "content": server_module.CHAT_SYSTEM_PROMPT,
            })
        # ...followed by the loaded history and the new user prompt.
        # (messages is one mutated list shared by every round, so check
        # the stable prefixes each round actually sent.)
        self.assertEqual(
            [message["role"] for message in llm.requests[0]["messages"][:4]],
            ["system", "user", "assistant", "user"],
        )
        # Round two still leads with the system prompt, now over the
        # assistant tool call and its tool result.
        self.assertEqual(
            [message["role"] for message in llm.requests[1]["messages"][:6]],
            ["system", "user", "assistant", "user", "assistant", "tool"],
        )
        # The prompt itself points at both tools and the normal mode.
        for tool in ("web_search", "web_read"):
            self.assertIn(tool, server_module.CHAT_SYSTEM_PROMPT)
        self.assertIn("normal response", server_module.CHAT_SYSTEM_PROMPT)
        # But it never leaks into the persisted chat history.
        saved = json.loads(table.updates[0]["content"])
        self.assertTrue(
            all(message["role"] != "system" for message in saved)
        )

    async def test_searches_then_answers_over_sse(self):
        llm = FakeChatLLM([
            FakeStream([_tool_call_chunk(
                "call-1", "web_search", '{"query": "latest news"}',
            )]),
            FakeStream([_content_chunk("Here is what I found.")]),
        ])
        table = FakeChatTable(rows=_chat_row([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]))
        search = AsyncMock(return_value={
            "query": "latest news",
            "results": [{"title": "News", "url": "https://x", "snippet": "s"}],
        })

        with patch("taut_mcp.server.tools.web.search_web", search):
            events = await self._run_chat(llm, table)

        # The model got the web + file tools on every round.
        self.assertEqual(len(llm.requests), 2)
        self.assertEqual(llm.requests[0]["tools"], server_module.CHAT_TOOLS)
        search.assert_awaited_once_with("latest news", max_results=5)
        # SSE: status before the tool runs, then the answer, then complete.
        types = [event["type"] for event in events]
        self.assertEqual(
            types,
            ["status", "delta", "complete"],
        )
        self.assertEqual(events[0]["text"], "Searching the web...")
        self.assertEqual(events[1]["text"], "Here is what I found.")
        # Saved history keeps only user/assistant messages.
        self.assertEqual(len(table.updates), 1)
        saved = json.loads(table.updates[0]["content"])
        self.assertEqual(
            [message["role"] for message in saved],
            ["user", "assistant", "user", "assistant"],
        )
        self.assertEqual(saved[-1]["content"], "Here is what I found.")
        self.assertNotIn("tool", json.dumps(saved))

    async def test_plain_answer_never_touches_the_web(self):
        llm = FakeChatLLM([FakeStream([_content_chunk("Just answering.")])])
        table = FakeChatTable(rows=_chat_row())

        with patch(
            "taut_mcp.server.tools.web.search_web", AsyncMock()
        ) as search:
            events = await self._run_chat(llm, table)

        search.assert_not_awaited()
        self.assertEqual(
            [event["type"] for event in events],
            ["delta", "complete"],
        )
        saved = json.loads(table.updates[0]["content"])
        self.assertEqual(saved[-1]["content"], "Just answering.")

    async def test_tool_failure_still_answers(self):
        llm = FakeChatLLM([
            FakeStream([_tool_call_chunk(
                "call-1", "web_search", '{"query": "anything"}',
            )]),
            FakeStream([_content_chunk("Search failed, but here is my answer.")]),
        ])
        table = FakeChatTable(rows=_chat_row())
        search = AsyncMock(side_effect=RuntimeError("network down"))

        with patch("taut_mcp.server.tools.web.search_web", search):
            events = await self._run_chat(llm, table)

        search.assert_awaited_once()
        types = [event["type"] for event in events]
        self.assertEqual(types, ["status", "delta", "complete"])
        saved = json.loads(table.updates[0]["content"])
        self.assertEqual(
            saved[-1]["content"], "Search failed, but here is my answer."
        )

    async def test_tool_loop_is_capped(self):
        # The model wants to search forever; the chat must stop after
        # CHAT_WEB_TOOL_ROUNDS + 1 rounds and still finish cleanly.
        def endless_tool_stream():
            return FakeStream([
                _tool_call_chunk("call-x", "web_search", '{"query": "again"}'),
            ])

        llm = FakeChatLLM([endless_tool_stream] * 50)
        table = FakeChatTable(rows=_chat_row())
        search = AsyncMock(return_value={"query": "again", "results": []})

        with patch("taut_mcp.server.tools.web.search_web", search):
            events = await self._run_chat(llm, table)

        self.assertEqual(
            len(llm.requests),
            server_module.CHAT_WEB_TOOL_ROUNDS + 1,
        )
        self.assertEqual(events[-1]["type"], "complete")
        # Only the user prompt is worth saving when nothing was answered.
        saved = json.loads(table.updates[0]["content"])
        self.assertEqual([message["role"] for message in saved], ["user"])


if __name__ == "__main__":
    unittest.main()
