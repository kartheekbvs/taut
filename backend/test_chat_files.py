"""Tests for the plain chat's file tools and file delivery.

The chat model may call create_file / edit_file / patch_file; the files
live in a capped temporary in-memory store per chat (LRU across chats,
nothing persisted) and are delivered through
GET /api/chat/{chat_id}/files, .../file/{path}, and .../files.zip while
a `files` SSE event keeps the frontend's Files tab live.
"""

import io
import json
import unittest
import zipfile
from types import SimpleNamespace
from unittest.mock import patch

from app import server as server_module
from app.server import ChatRequest
from fastapi import HTTPException


EMAIL = "user@example.test"
CHAT_ID = "chat-files-1"


def _fake_request(session=None):
    return SimpleNamespace(session=session if session is not None else {"email": EMAIL})


class FakeChatTable:
    def __init__(self, rows=None):
        self.rows = rows if rows is not None else [{
            "chat_id": CHAT_ID,
            "chat_name": "Chat",
            "role": "user",
            "content": json.dumps([]),
        }]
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


def _content_chunk(text):
    return SimpleNamespace(
        choices=[SimpleNamespace(
            delta=SimpleNamespace(content=text, tool_calls=None),
        )],
    )


def _tool_call_chunk(index, call_id, name, arguments):
    return SimpleNamespace(
        choices=[SimpleNamespace(
            delta=SimpleNamespace(
                content=None,
                tool_calls=[SimpleNamespace(
                    index=index,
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
        return self.streams.pop(0)


def _sse_events(body):
    events = []
    for line in body.split("\n\n"):
        line = line.strip()
        if line.startswith("data: "):
            events.append(json.loads(line[len("data: "):]))
    return events


class ChatFileToolTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        server_module._CHAT_FILES.clear()

    async def test_create_edit_patch_flow(self):
        result = await server_module.run_chat_tool(CHAT_ID, "create_file", {
            "path": "index.html",
            "content": "<html>\n<title>Old</title>\n</html>\n",
        })
        self.assertEqual(
            result,
            {"path": "index.html", "bytes": 34, "created": True},
        )

        result = await server_module.run_chat_tool(CHAT_ID, "edit_file", {
            "path": "index.html",
            "old_string": "<title>Old</title>",
            "new_string": "<title>New</title>",
        })
        self.assertEqual(result, {"path": "index.html", "updated": True})

        result = await server_module.run_chat_tool(CHAT_ID, "patch_file", {
            "path": "index.html",
            "patch": (
                "--- a/index.html\n"
                "+++ b/index.html\n"
                "@@ -1,3 +1,4 @@\n"
                " <html>\n"
                "+<body>hello</body>\n"
                " <title>New</title>\n"
                " </html>\n"
            ),
        })
        self.assertEqual(
            result,
            {"path": "index.html", "updated": True, "hunks_applied": 1},
        )

        files = server_module._CHAT_FILES[CHAT_ID]
        self.assertEqual(
            files["index.html"],
            "<html>\n<body>hello</body>\n<title>New</title>\n</html>\n",
        )

    async def test_edit_file_requires_existing_unique_match(self):
        with self.assertRaises(ValueError):
            await server_module.run_chat_tool(CHAT_ID, "edit_file", {
                "path": "missing.txt",
                "old_string": "a",
                "new_string": "b",
            })

        await server_module.run_chat_tool(CHAT_ID, "create_file", {
            "path": "note.txt", "content": "x x",
        })
        with self.assertRaises(ValueError):  # no match
            await server_module.run_chat_tool(CHAT_ID, "edit_file", {
                "path": "note.txt",
                "old_string": "y",
                "new_string": "z",
            })
        with self.assertRaises(ValueError):  # ambiguous match
            await server_module.run_chat_tool(CHAT_ID, "edit_file", {
                "path": "note.txt",
                "old_string": "x",
                "new_string": "z",
            })

    async def test_patch_validation(self):
        await server_module.run_chat_tool(CHAT_ID, "create_file", {
            "path": "app.js", "content": "let a = 1;\n",
        })
        with self.assertRaises(ValueError):  # patch on a missing file
            await server_module.run_chat_tool(CHAT_ID, "patch_file", {
                "path": "missing.js", "patch": "@@ -1 +1 @@\n-a\n+b\n",
            })
        with self.assertRaises(ValueError):  # no hunks
            await server_module.run_chat_tool(CHAT_ID, "patch_file", {
                "path": "app.js", "patch": "not a diff",
            })
        with self.assertRaises(ValueError):  # hunk does not match
            await server_module.run_chat_tool(CHAT_ID, "patch_file", {
                "path": "app.js",
                "patch": "@@ -1 +1 @@\n-wrong\n+right\n",
            })

    async def test_patch_finds_hunks_with_wrong_line_numbers(self):
        await server_module.run_chat_tool(CHAT_ID, "create_file", {
            "path": "list.txt",
            "content": "one\ntwo\nthree\nfour\nfive\n",
        })
        # The hunk claims line 9 but really matches at line 3.
        result = await server_module.run_chat_tool(CHAT_ID, "patch_file", {
            "path": "list.txt",
            "patch": "@@ -9 +9 @@\n-three\n+THREE\n",
        })
        self.assertEqual(result["hunks_applied"], 1)
        self.assertEqual(
            server_module._CHAT_FILES[CHAT_ID]["list.txt"],
            "one\ntwo\nTHREE\nfour\nfive\n",
        )

    async def test_path_validation(self):
        for bad_path in ("", "  ", "..", "a/../../b"):
            with self.assertRaises(ValueError):
                await server_module.run_chat_tool(CHAT_ID, "create_file", {
                    "path": bad_path, "content": "x",
                })
        # Backslashes and noise normalize to clean relative paths (a
        # leading slash is harmless: the store is a flat namespace).
        result = await server_module.run_chat_tool(CHAT_ID, "create_file", {
            "path": ".\\assets\\style.css", "content": "body{}",
        })
        self.assertEqual(result["path"], "assets/style.css")
        self.assertIn("assets/style.css", server_module._CHAT_FILES[CHAT_ID])

    async def test_store_caps(self):
        with patch.object(server_module, "CHAT_FILE_MAX_PER_FILE", 10):
            with self.assertRaises(ValueError):
                await server_module.run_chat_tool(CHAT_ID, "create_file", {
                    "path": "big.txt", "content": "x" * 11,
                })
            await server_module.run_chat_tool(CHAT_ID, "create_file", {
                "path": "ok.txt", "content": "x" * 10,
            })

        # Over the per-chat total, the oldest files are evicted FIFO so
        # the newest file always fits.
        server_module._CHAT_FILES.clear()
        with patch.object(server_module, "CHAT_FILE_MAX_TOTAL", 15):
            await server_module.run_chat_tool(CHAT_ID, "create_file", {
                "path": "first.txt", "content": "x" * 10,
            })
            await server_module.run_chat_tool(CHAT_ID, "create_file", {
                "path": "second.txt", "content": "y" * 10,
            })
            self.assertEqual(
                list(server_module._CHAT_FILES[CHAT_ID]), ["second.txt"],
            )
            await server_module.run_chat_tool(CHAT_ID, "create_file", {
                "path": "small.txt", "content": "z" * 5,
            })
            self.assertEqual(
                list(server_module._CHAT_FILES[CHAT_ID]),
                ["second.txt", "small.txt"],
            )

    async def test_chat_store_is_lru_capped(self):
        with patch.object(server_module, "CHAT_FILE_STORE_MAX_CHATS", 2):
            for chat_id, marker in (("a", "1"), ("b", "2")):
                await server_module.run_chat_tool(chat_id, "create_file", {
                    "path": "f.txt", "content": marker,
                })
            # Touch chat "a" so "b" becomes the least recently used.
            server_module._chat_file_map("a")
            await server_module.run_chat_tool("c", "create_file", {
                "path": "f.txt", "content": "3",
            })
            self.assertEqual(set(server_module._CHAT_FILES), {"a", "c"})
            self.assertEqual(server_module._CHAT_FILES["a"]["f.txt"], "1")
            self.assertEqual(server_module._CHAT_FILES["c"]["f.txt"], "3")


class ChatFilesFlowTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        server_module._CHAT_FILES.clear()

    async def _run_chat(self, llm, table):
        req = ChatRequest(
            chat_id=CHAT_ID, user_prompt="Build a website", effort="low",
        )
        with (
            patch.object(server_module, "llm", llm),
            patch.object(server_module, "sup", _fake_sup(table)),
        ):
            response = await server_module.get_response(req, _fake_request())
            body = "".join(
                [part async for part in response.body_iterator]
            )
        return _sse_events(body)

    async def test_builds_files_and_delivers_them_over_sse(self):
        llm = FakeChatLLM([
            FakeStream([
                _tool_call_chunk(
                    0, "call-1", "create_file",
                    '{"path": "index.html", "content": "<h1>Hi</h1>"}',
                ),
                _tool_call_chunk(
                    1, "call-2", "create_file",
                    '{"path": "css/style.css", "content": "body{margin:0}"}',
                ),
            ]),
            FakeStream([_content_chunk("Built a two file site.")]),
        ])
        table = FakeChatTable()

        events = await self._run_chat(llm, table)

        # Both rounds offered every chat tool.
        self.assertEqual(len(llm.requests), 2)
        self.assertEqual(llm.requests[0]["tools"], server_module.CHAT_TOOLS)
        for tool in ("create_file", "edit_file", "patch_file"):
            self.assertIn(tool, server_module.CHAT_SYSTEM_PROMPT)
        # Status and file list arrive while the run is still streaming.
        self.assertEqual(
            [event["type"] for event in events],
            ["status", "files", "status", "files", "delta", "complete"],
        )
        self.assertEqual(events[0]["text"], "Creating file...")
        self.assertEqual(
            [file["path"] for file in events[1]["files"]],
            ["index.html"],
        )
        self.assertEqual(
            [file["path"] for file in events[3]["files"]],
            ["index.html", "css/style.css"],
        )
        # The model's round two saw both tool results in order.
        tool_messages = [
            message
            for message in llm.requests[1]["messages"]
            if message["role"] == "tool"
        ]
        self.assertEqual(
            [json.loads(message["content"])["path"] for message in tool_messages],
            ["index.html", "css/style.css"],
        )
        # Tool traffic stays out of the persisted history.
        saved = json.loads(table.updates[0]["content"])
        self.assertEqual(
            [message["role"] for message in saved],
            ["user", "assistant"],
        )
        self.assertEqual(saved[-1]["content"], "Built a two file site.")

    async def test_failed_file_tool_sends_error_but_no_files_event(self):
        llm = FakeChatLLM([
            FakeStream([
                _tool_call_chunk(
                    0, "call-1", "edit_file",
                    '{"path": "ghost.txt", "old_string": "a", "new_string": "b"}',
                ),
            ]),
            FakeStream([_content_chunk("There was nothing to edit.")]),
        ])
        table = FakeChatTable()

        events = await self._run_chat(llm, table)

        self.assertEqual(
            [event["type"] for event in events],
            ["status", "delta", "complete"],
        )
        tool_message = next(
            message
            for message in llm.requests[1]["messages"]
            if message["role"] == "tool"
        )
        self.assertIn("error", json.loads(tool_message["content"]))
        self.assertEqual(server_module.chat_file_list(CHAT_ID), [])


class ChatFilesEndpointTests(unittest.TestCase):
    def setUp(self):
        server_module._CHAT_FILES.clear()

    def _seed(self):
        server_module._CHAT_FILES[CHAT_ID] = {
            "index.html": "<h1>Hi</h1>",
            "css/style.css": "body{margin:0}",
        }

    def test_lists_files_for_owned_chat(self):
        self._seed()
        table = FakeChatTable()
        with patch.object(server_module, "sup", _fake_sup(table)):
            result = server_module.list_chat_files(CHAT_ID, _fake_request())
        self.assertEqual(
            result["files"],
            [
                {"path": "index.html", "bytes": 11},
                {"path": "css/style.css", "bytes": 14},
            ],
        )

    def test_requires_authentication(self):
        with self.assertRaises(HTTPException) as ctx:
            server_module.list_chat_files(CHAT_ID, _fake_request({}))
        self.assertEqual(ctx.exception.status_code, 401)

    def test_unknown_chat_404s(self):
        table = FakeChatTable(rows=[])
        with (
            patch.object(server_module, "sup", _fake_sup(table)),
            self.assertRaises(HTTPException) as ctx,
        ):
            server_module.list_chat_files(CHAT_ID, _fake_request())
        self.assertEqual(ctx.exception.status_code, 404)

    def test_downloads_one_file_as_attachment(self):
        self._seed()
        table = FakeChatTable()
        with patch.object(server_module, "sup", _fake_sup(table)):
            response = server_module.download_chat_file(
                CHAT_ID, "css/style.css", _fake_request(),
            )
        self.assertEqual(response.body.decode(), "body{margin:0}")
        self.assertEqual(response.media_type, "text/css")
        self.assertEqual(
            response.headers["content-disposition"],
            'attachment; filename="style.css"',
        )

    def test_missing_file_404s(self):
        table = FakeChatTable()
        with (
            patch.object(server_module, "sup", _fake_sup(table)),
            self.assertRaises(HTTPException) as ctx,
        ):
            server_module.download_chat_file(
                CHAT_ID, "nope.txt", _fake_request(),
            )
        self.assertEqual(ctx.exception.status_code, 404)

    def test_delivers_zip_of_all_files(self):
        self._seed()
        table = FakeChatTable()
        with patch.object(server_module, "sup", _fake_sup(table)):
            response = server_module.download_chat_files_zip(
                CHAT_ID, _fake_request(),
            )
        self.assertEqual(response.media_type, "application/zip")
        self.assertIn(
            "attachment", response.headers["content-disposition"],
        )
        with zipfile.ZipFile(io.BytesIO(response.body)) as archive:
            self.assertEqual(
                sorted(archive.namelist()),
                ["css/style.css", "index.html"],
            )
            self.assertEqual(
                archive.read("index.html").decode(), "<h1>Hi</h1>",
            )

    def test_empty_chat_zip_404s(self):
        table = FakeChatTable()
        with (
            patch.object(server_module, "sup", _fake_sup(table)),
            self.assertRaises(HTTPException) as ctx,
        ):
            server_module.download_chat_files_zip(CHAT_ID, _fake_request())
        self.assertEqual(ctx.exception.status_code, 404)


if __name__ == "__main__":
    unittest.main()
