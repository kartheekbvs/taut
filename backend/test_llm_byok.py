"""Tests for bring-your-own-key: developers run chats and agents on
their own api key + base url + model.

The details are temporary: the browser keeps them in this-tab memory and
sends them along each request to dedicated /byok endpoints; the backend
never stores them. A separate completion client (UserLLMClient) runs
every LLM call on the user's provider, and the agent side gets a
per-request manager that shares the process-wide run state so both lanes
behave identically. The normal endpoints are untouched.
"""

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from openai import APIError, APIStatusError

from app import server as server_module
from app.server import (
    AgentByokRequest,
    AgentTaskByokRunRequest,
    ChatByokRequest,
    ChatTitleByokRequest,
)
from llm.llm import UserLLMClient, normalize_llm_settings


EMAIL = "user@example.test"
CHAT_ID = "chat-byok-1"
AGENT_ID = "agent-byok-1"
BYOK = {
    "api_key": "sk-user",
    "base_url": "https://user.example/v1",
    "model": "user-model",
}


def _fake_request(session=None):
    return SimpleNamespace(session=session if session is not None else {})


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


class FakeStream:
    def __init__(self, chunks):
        self._chunks = list(chunks)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._chunks:
            raise StopAsyncIteration
        return self._chunks.pop(0)


def _sse_events(body):
    events = []
    for line in body.split("\n\n"):
        line = line.strip()
        if line.startswith("data: "):
            events.append(json.loads(line[len("data: "):]))
    return events


class FakeChatTable:
    """The taut_chats shape used by the chat stream endpoint."""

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


class FakeNameTable:
    """A one-row table whose update is reflected in the next execute()."""

    def __init__(self, row):
        self.row = row
        self.updates = []

    def select(self, *_columns):
        return self

    def update(self, payload):
        self.updates.append(payload)
        self.row.update(payload)
        return self

    def eq(self, *_args):
        return self

    def limit(self, _count):
        return self

    def execute(self):
        return SimpleNamespace(data=[self.row])


class FakeUserLLM:
    """Stands in for UserLLMClient inside the server module."""

    streams = []
    title = "Fake Title"
    error = None
    instances = []

    def __init__(self, api_key, base_url, model):
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.requests = []
        self.helper_prompts = []
        FakeUserLLM.instances.append(self)

    async def create_completion(self, **kwargs):
        self.requests.append(kwargs)
        if FakeUserLLM.error is not None:
            raise FakeUserLLM.error
        stream = FakeUserLLM.streams.pop(0)
        return stream() if callable(stream) else stream

    async def helper_llm(self, user_prompt, effort="medium"):
        self.helper_prompts.append(user_prompt)
        return FakeUserLLM.title


class FakeOpenAI:
    """Stands in for AsyncOpenAI inside llm.llm."""

    outcomes = []
    last_instance = None

    def __init__(self, base_url=None, api_key=None):
        self.base_url = base_url
        self.api_key = api_key
        self.create_calls = []
        FakeOpenAI.last_instance = self

    @property
    def chat(self):
        return self

    @property
    def completions(self):
        return self

    async def create(self, **request):
        self.create_calls.append(request)
        outcome = FakeOpenAI.outcomes.pop(0) if FakeOpenAI.outcomes else "ok"
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _api_status_error(status_code):
    request = httpx.Request("POST", "https://user.example/v1")
    response = httpx.Response(status_code, request=request)
    return APIStatusError(f"Error code: {status_code}", response=response, body=None)


def _completion_response(content="ok"):
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=content),
    )])


class NormalizeLlmSettingsTests(unittest.TestCase):
    def test_requires_all_three_fields(self):
        self.assertIsNone(normalize_llm_settings(None))
        self.assertIsNone(normalize_llm_settings("nope"))
        self.assertIsNone(normalize_llm_settings({}))
        for missing in ("api_key", "base_url", "model"):
            partial = dict(BYOK)
            partial[missing] = "  "
            self.assertIsNone(normalize_llm_settings(partial))

    def test_returns_cleaned_settings(self):
        self.assertEqual(
            normalize_llm_settings({
                "api_key": " sk-user ",
                "base_url": " https://user.example/v1 ",
                "model": " user-model ",
            }),
            BYOK,
        )


class UserLLMClientTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        FakeOpenAI.outcomes = []
        FakeOpenAI.last_instance = None

    async def test_runs_on_the_users_key_base_url_and_model(self):
        with patch("llm.llm.AsyncOpenAI", FakeOpenAI):
            client = UserLLMClient(
                api_key="sk-user",
                base_url="https://user.example/v1",
                model="user-model",
            )
            await client.create_completion(
                messages=[{"role": "user", "content": "hi"}],
                reasoning_effort="low",
            )

        instance = FakeOpenAI.last_instance
        self.assertEqual(instance.api_key, "sk-user")
        self.assertEqual(instance.base_url, "https://user.example/v1")
        self.assertEqual(len(instance.create_calls), 1)
        self.assertEqual(instance.create_calls[0]["model"], "user-model")
        self.assertEqual(instance.create_calls[0]["reasoning_effort"], "low")

    async def test_no_key_rotation_on_rate_limit(self):
        # One client, one attempt: their key, their quota. A 429 must
        # surface straight to the caller instead of rotating.
        FakeOpenAI.outcomes = [_api_status_error(429)]
        with patch("llm.llm.AsyncOpenAI", FakeOpenAI):
            client = UserLLMClient(
                api_key="sk-user",
                base_url="https://user.example/v1",
                model="user-model",
            )
            with self.assertRaises(APIStatusError):
                await client.create_completion(
                    messages=[{"role": "user", "content": "hi"}],
                )
        self.assertEqual(len(FakeOpenAI.last_instance.create_calls), 1)

    async def test_retries_once_without_reasoning_effort_on_400(self):
        # Many OpenAI-compatible providers reject reasoning_effort; the
        # second attempt drops it and succeeds.
        FakeOpenAI.outcomes = [
            _api_status_error(400),
            _completion_response("fine"),
        ]
        with patch("llm.llm.AsyncOpenAI", FakeOpenAI):
            client = UserLLMClient(
                api_key="sk-user",
                base_url="https://user.example/v1",
                model="user-model",
            )
            result = await client.create_completion(
                messages=[{"role": "user", "content": "hi"}],
                reasoning_effort="low",
            )
        calls = FakeOpenAI.last_instance.create_calls
        self.assertEqual(len(calls), 2)
        self.assertIn("reasoning_effort", calls[0])
        self.assertNotIn("reasoning_effort", calls[1])
        self.assertEqual(result.choices[0].message.content, "fine")

    async def test_other_400s_raise(self):
        FakeOpenAI.outcomes = [_api_status_error(400)]
        with patch("llm.llm.AsyncOpenAI", FakeOpenAI):
            client = UserLLMClient(
                api_key="sk-user",
                base_url="https://user.example/v1",
                model="user-model",
            )
            with self.assertRaises(APIStatusError):
                await client.create_completion(
                    messages=[{"role": "user", "content": "hi"}],
                )
        self.assertEqual(len(FakeOpenAI.last_instance.create_calls), 1)

    async def test_helper_llm_builds_the_title_prompt(self):
        FakeOpenAI.outcomes = [_completion_response("  My Title  ")]
        with patch("llm.llm.AsyncOpenAI", FakeOpenAI):
            client = UserLLMClient(
                api_key="sk-user",
                base_url="https://user.example/v1",
                model="user-model",
            )
            title = await client.helper_llm("build a login page")

        self.assertEqual(title, "My Title")
        request = FakeOpenAI.last_instance.create_calls[0]
        self.assertEqual(request["model"], "user-model")
        self.assertEqual(
            [message["role"] for message in request["messages"]],
            ["system", "user"],
        )
        self.assertEqual(request["messages"][1]["content"], "build a login page")


class ByokChatEndpointTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        FakeUserLLM.streams = []
        FakeUserLLM.error = None
        FakeUserLLM.instances = []

    async def test_requires_authentication(self):
        req = ChatByokRequest(
            chat_id=CHAT_ID, user_prompt="hello", effort="low", byok=BYOK,
        )
        with self.assertRaises(server_module.HTTPException) as raised:
            await server_module.get_response_byok(req, _fake_request())
        self.assertEqual(raised.exception.status_code, 401)

    async def test_rejects_empty_prompt(self):
        req = ChatByokRequest(
            chat_id=CHAT_ID, user_prompt="   ", effort="low", byok=BYOK,
        )
        with self.assertRaises(server_module.HTTPException) as raised:
            await server_module.get_response_byok(
                req, _fake_request({"email": EMAIL}),
            )
        self.assertEqual(raised.exception.status_code, 400)

    async def test_unknown_chat_is_404(self):
        req = ChatByokRequest(
            chat_id=CHAT_ID, user_prompt="hello", effort="low", byok=BYOK,
        )
        with patch.object(server_module, "sup", _fake_sup(FakeChatTable())):
            with self.assertRaises(server_module.HTTPException) as raised:
                await server_module.get_response_byok(
                    req, _fake_request({"email": EMAIL}),
                )
        self.assertEqual(raised.exception.status_code, 404)

    async def test_streams_and_saves_like_the_normal_chat(self):
        # Same system prompt, same tools, same SSE events, same saved
        # history as /chat — only the LLM client differs.
        FakeUserLLM.streams = [FakeStream([_content_chunk("Hi from your model.")])]
        req = ChatByokRequest(
            chat_id=CHAT_ID, user_prompt="hello", effort="low", byok=BYOK,
        )
        table = FakeChatTable(rows=_chat_row([
            {"role": "user", "content": "before"},
        ]))

        with (
            patch.object(server_module, "UserLLMClient", FakeUserLLM),
            patch.object(server_module, "sup", _fake_sup(table)),
        ):
            response = await server_module.get_response_byok(
                req, _fake_request({"email": EMAIL}),
            )
            body = "".join(
                [part async for part in response.body_iterator]
            )

        events = _sse_events(body)
        self.assertEqual(
            [event["type"] for event in events],
            ["delta", "complete"],
        )
        self.assertEqual(events[0]["text"], "Hi from your model.")

        # The three details from the request body reached the client.
        client = FakeUserLLM.instances[0]
        self.assertEqual(client.api_key, "sk-user")
        self.assertEqual(client.base_url, "https://user.example/v1")
        self.assertEqual(client.model, "user-model")

        # Same functionality as /chat: system prompt leads, tools are
        # offered, and only user/assistant turns are persisted.
        request = client.requests[0]
        self.assertEqual(request["messages"][0], {
            "role": "system",
            "content": server_module.CHAT_SYSTEM_PROMPT,
        })
        self.assertEqual(request["tools"], server_module.CHAT_TOOLS)
        self.assertEqual(request["model"], "user-model")

        saved = json.loads(table.updates[0]["content"])
        self.assertEqual(
            [(message["role"], message["content"]) for message in saved],
            [
                ("user", "before"),
                ("user", "hello"),
                ("assistant", "Hi from your model."),
            ],
        )

    async def test_provider_errors_explain_themselves(self):
        # The user typed their own key / base url / model, so a provider
        # rejection must say what the provider actually said.
        FakeUserLLM.error = APIError(
            "Error code: 401 - bad key",
            httpx.Request("POST", "https://user.example/v1"),
            body=None,
        )
        req = ChatByokRequest(
            chat_id=CHAT_ID, user_prompt="hello", effort="low", byok=BYOK,
        )
        table = FakeChatTable(rows=_chat_row())

        with (
            patch.object(server_module, "UserLLMClient", FakeUserLLM),
            patch.object(server_module, "sup", _fake_sup(table)),
        ):
            response = await server_module.get_response_byok(
                req, _fake_request({"email": EMAIL}),
            )
            body = "".join(
                [part async for part in response.body_iterator]
            )

        events = _sse_events(body)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["type"], "error")
        self.assertIn("Your LLM provider rejected the request", events[0]["message"])
        self.assertIn("bad key", events[0]["message"])


class ByokAgentManagerTests(unittest.TestCase):
    def test_byok_manager_runs_on_the_client_and_shares_run_state(self):
        client = SimpleNamespace(model="user-model")
        manager = server_module._byok_agent_manager(client)
        main = server_module.agent_manager

        # Every LLM call (manager and planner) goes through the user's
        # client, while the process-wide run bookkeeping stays shared so
        # stop / duplicate-run checks work across both lanes.
        self.assertIs(manager.llm, client)
        self.assertIs(manager.planner.llm, client)
        self.assertIs(manager._active_runs, main._active_runs)
        self.assertIs(manager._agent_locks, main._agent_locks)
        self.assertIs(manager.local_previews, main.local_previews)
        self.assertIs(manager._preview_activity, main._preview_activity)
        self.assertIs(manager._preview_idle_tasks, main._preview_idle_tasks)


def _fake_byok_manager():
    return SimpleNamespace(
        _get_project=MagicMock(),
        _is_agent_running=MagicMock(return_value=False),
        save_plugins=AsyncMock(),
        run_prompt=AsyncMock(),
        create_plan=AsyncMock(),
        run_task=AsyncMock(),
    )


class ByokAgentEndpointTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        FakeUserLLM.instances = []

    async def _drain_background_run(self, manager):
        for _ in range(200):
            if manager.run_prompt.await_count:
                break
            await asyncio.sleep(0.001)
        task = server_module._agent_background_tasks.get(AGENT_ID)
        if task is not None:
            await task

    async def test_agent_run_uses_the_byok_manager(self):
        FakeUserLLM.instances = []
        manager = _fake_byok_manager()
        req = AgentByokRequest(
            user_prompt="Build it",
            effort="medium",
            plugins=["web"],
            byok=BYOK,
        )

        with (
            patch.object(server_module, "UserLLMClient", FakeUserLLM),
            patch.object(
                server_module, "_byok_agent_manager",
                MagicMock(return_value=manager),
            ) as byok_manager,
        ):
            result = await server_module.send_agent_message_byok(
                AGENT_ID, req, _fake_request({"email": EMAIL}),
            )
            await self._drain_background_run(manager)

        self.assertEqual(result, {"status": "started", "agent_id": AGENT_ID})
        # The client was built from the request's three details and the
        # run went through a manager wired to that client.
        self.assertEqual(FakeUserLLM.instances[0].api_key, "sk-user")
        self.assertEqual(FakeUserLLM.instances[0].base_url, "https://user.example/v1")
        self.assertEqual(FakeUserLLM.instances[0].model, "user-model")
        self.assertIs(byok_manager.call_args[0][0], FakeUserLLM.instances[0])

        manager._get_project.assert_called_once_with(AGENT_ID, EMAIL)
        manager.save_plugins.assert_awaited_once_with(AGENT_ID, EMAIL, ["web"])
        self.assertEqual(manager.run_prompt.await_count, 1)
        self.assertEqual(
            manager.run_prompt.await_args.args[:4],
            (AGENT_ID, EMAIL, "Build it", "medium"),
        )

    async def test_agent_run_does_not_duplicate_active_run(self):
        manager = _fake_byok_manager()
        manager._is_agent_running = MagicMock(return_value=True)
        req = AgentByokRequest(
            user_prompt="Build it", effort="medium", byok=BYOK,
        )

        with (
            patch.object(server_module, "UserLLMClient", FakeUserLLM),
            patch.object(
                server_module, "_byok_agent_manager",
                MagicMock(return_value=manager),
            ),
        ):
            result = await server_module.send_agent_message_byok(
                AGENT_ID, req, _fake_request({"email": EMAIL}),
            )

        self.assertEqual(result, {"status": "running", "agent_id": AGENT_ID})
        manager.run_prompt.assert_not_awaited()
        manager.save_plugins.assert_not_awaited()

    async def test_plan_byok_streams_through_the_byok_manager(self):
        manager = _fake_byok_manager()
        req = AgentByokRequest(
            user_prompt="Plan it", effort="low", byok=BYOK,
        )

        with (
            patch.object(server_module, "UserLLMClient", FakeUserLLM),
            patch.object(
                server_module, "_byok_agent_manager",
                MagicMock(return_value=manager),
            ),
        ):
            response = await server_module.plan_agent_byok(
                AGENT_ID, req, _fake_request({"email": EMAIL}),
            )
            body = "".join([part async for part in response.body_iterator])

        events = _sse_events(body)
        self.assertFalse([event for event in events if event["type"] == "error"])
        manager._get_project.assert_called_once_with(AGENT_ID, EMAIL)
        manager.create_plan.assert_awaited_once()
        self.assertEqual(
            manager.create_plan.await_args.args,
            (AGENT_ID, EMAIL, "Plan it", "low"),
        )
        self.assertIn("on_event", manager.create_plan.await_args.kwargs)

    async def test_task_run_byok_streams_through_the_byok_manager(self):
        manager = _fake_byok_manager()
        req = AgentTaskByokRunRequest(effort="high", plugins=None, byok=BYOK)

        with (
            patch.object(server_module, "UserLLMClient", FakeUserLLM),
            patch.object(
                server_module, "_byok_agent_manager",
                MagicMock(return_value=manager),
            ),
        ):
            response = await server_module.run_agent_task_byok(
                AGENT_ID, "task-1", req, _fake_request({"email": EMAIL}),
            )
            body = "".join([part async for part in response.body_iterator])

        events = _sse_events(body)
        self.assertFalse([event for event in events if event["type"] == "error"])
        manager.run_task.assert_awaited_once()
        self.assertEqual(
            manager.run_task.await_args.args,
            (AGENT_ID, EMAIL, "task-1", "high"),
        )


class ByokNameEndpointTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        FakeUserLLM.instances = []

    async def test_chat_name_byok_uses_the_users_model(self):
        FakeUserLLM.title = "  My Chat  "
        table = FakeNameTable({"chat_name": "New Chat"})
        req = ChatTitleByokRequest(user_prompt="hello there", byok=BYOK)

        with (
            patch.object(server_module, "UserLLMClient", FakeUserLLM),
            patch.object(server_module, "sup", _fake_sup(table)),
        ):
            result = await server_module.create_chat_name_byok(
                CHAT_ID, req, _fake_request({"email": EMAIL}),
            )

        self.assertEqual(result, {"chat_name": "My Chat"})
        self.assertEqual(table.updates, [{"chat_name": "My Chat"}])
        client = FakeUserLLM.instances[0]
        self.assertEqual(client.api_key, "sk-user")
        self.assertEqual(client.helper_prompts, ["hello there"])

    async def test_chat_name_byok_keeps_an_existing_name(self):
        table = FakeNameTable({"chat_name": "Already Named"})
        req = ChatTitleByokRequest(user_prompt="hello again", byok=BYOK)

        with (
            patch.object(server_module, "UserLLMClient", FakeUserLLM),
            patch.object(server_module, "sup", _fake_sup(table)),
        ):
            result = await server_module.create_chat_name_byok(
                CHAT_ID, req, _fake_request({"email": EMAIL}),
            )

        self.assertEqual(result, {"chat_name": "Already Named"})
        self.assertEqual(table.updates, [])
        # The name already existed, so the user's model was never asked for a title.
        self.assertEqual(FakeUserLLM.instances[0].helper_prompts, [])

    async def test_agent_name_byok_uses_the_users_model(self):
        FakeUserLLM.title = "My Agent"
        table = FakeNameTable({"title": "New Agent"})
        req = ChatTitleByokRequest(user_prompt="build a site", byok=BYOK)

        with (
            patch.object(server_module, "UserLLMClient", FakeUserLLM),
            patch.object(server_module, "sup", _fake_sup(table)),
        ):
            result = await server_module.create_agent_name_byok(
                AGENT_ID, req, _fake_request({"email": EMAIL}),
            )

        self.assertEqual(result, {"agent_name": "My Agent"})
        self.assertEqual(table.updates, [{"title": "My Agent"}])
        self.assertEqual(FakeUserLLM.instances[0].model, "user-model")

    async def test_name_byok_requires_authentication(self):
        req = ChatTitleByokRequest(user_prompt="hello", byok=BYOK)
        with self.assertRaises(server_module.HTTPException) as raised:
            await server_module.create_chat_name_byok(
                CHAT_ID, req, _fake_request(),
            )
        self.assertEqual(raised.exception.status_code, 401)


if __name__ == "__main__":
    unittest.main()
