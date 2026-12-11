"""Tests for bring-your-own-keys: a user saves any number of providers
(base url + model + any number of api keys) on the BYOK page, and the
server runs every chat and agent request on that pool.

The user's providers are stored per email in the taut_byok table.
Each (base url, api key) pair becomes one entry in a round-robin pool:
rotation load balances traffic across all keys and base urls, a 429
cools down just that entry while the request fails over to the next
one, and more keys / providers means more parallel capacity. When a
user has no saved providers the normal os.getenv-configured lane
serves everything exactly as before.
"""

import asyncio
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from openai import APIError, APIStatusError

from app import server as server_module
from app.server import ByokSettingsRequest
from llm.llm import LLMClient, UserLLMClient, normalize_byok_providers


EMAIL = "user@example.test"
CHAT_ID = "chat-byok-1"
AGENT_ID = "agent-byok-1"
PROVIDERS = [
    {
        "base_url": "https://user.example/v1",
        "model": "user-model",
        "api_keys": ["sk-one", "sk-two"],
    },
    {
        "base_url": "https://other.example/v1",
        "model": "other-model",
        "api_keys": ["sk-three"],
    },
]


def _fake_request(session=None):
    return SimpleNamespace(session=session if session is not None else {})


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


class FakeByokTable:
    """The taut_byok shape: one row per email with a providers json."""

    def __init__(self, rows=None):
        self.rows = rows or []
        self.upserts = []
        self.deleted = False

    def select(self, *_columns):
        return self

    def eq(self, *_args):
        return self

    def limit(self, _count):
        return self

    def execute(self):
        return SimpleNamespace(data=self.rows)

    def upsert(self, payload):
        self.upserts.append(payload)
        self.rows = [dict(payload)]
        return self

    def delete(self):
        self.deleted = True
        self.rows = []
        return self


def _fake_sup(tables, default=None):
    """Route each table name to its own fake so the byok store never
    sees chat or project rows and vice versa."""
    fallback = default if default is not None else FakeChatTable()
    return SimpleNamespace(table=lambda name: tables.get(name, fallback))


class FakeUserLLM:
    """Stands in for UserLLMClient inside the server module."""

    streams = []
    title = "Fake Title"
    error = None
    instances = []

    def __init__(self, providers):
        cleaned = normalize_byok_providers(providers)
        self.providers = cleaned
        self.providers_signature = None  # server sets this for the cache
        self.model = cleaned[0]["model"]
        self.model_label = " · ".join(dict.fromkeys(
            p["model"] for p in cleaned
        ))
        self.key_count = sum(len(p["api_keys"]) for p in cleaned)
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
    all_instances = []

    def __init__(self, base_url=None, api_key=None):
        self.base_url = base_url
        self.api_key = api_key
        self.create_calls = []
        FakeOpenAI.all_instances.append(self)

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


def _rate_limit_error(retry_after="30"):
    request = httpx.Request("POST", "https://user.example/v1")
    response = httpx.Response(
        429,
        headers={"retry-after": retry_after},
        request=request,
    )
    return APIStatusError(
        "Error code: 429",
        response=response,
        body={"error": {"message": "Rate limit exceeded, too many requests"}},
    )


def _quota_error():
    request = httpx.Request("POST", "https://user.example/v1")
    response = httpx.Response(429, request=request)
    return APIStatusError(
        "Error code: 429",
        response=response,
        body={"error": {"code": "insufficient_quota", "message": "quota exceeded"}},
    )


def _api_status_error(status_code):
    request = httpx.Request("POST", "https://user.example/v1")
    response = httpx.Response(status_code, request=request)
    return APIStatusError(f"Error code: {status_code}", response=response, body=None)


def _completion_response(content="ok"):
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=content),
    )])


class NormalizeByokProvidersTests(unittest.TestCase):
    def test_requires_a_list_with_full_providers(self):
        self.assertIsNone(normalize_byok_providers(None))
        self.assertIsNone(normalize_byok_providers("nope"))
        self.assertIsNone(normalize_byok_providers([]))
        self.assertIsNone(normalize_byok_providers([{"base_url": "x"}]))
        self.assertIsNone(normalize_byok_providers([{
            "base_url": "x", "model": "m", "api_keys": [],
        }]))
        self.assertIsNone(normalize_byok_providers([{
            "base_url": "x", "model": "m", "api_keys": ["  "],
        }]))
        self.assertIsNone(normalize_byok_providers([{
            "base_url": "x", "model": "  ", "api_keys": ["k"],
        }]))

    def test_strips_whitespace_and_dedupes_keys(self):
        self.assertEqual(
            normalize_byok_providers([{
                "base_url": " https://a.example/v1 ",
                "model": " model-a ",
                "api_keys": [" k1 ", "k1", "k2", ""],
            }]),
            [{
                "base_url": "https://a.example/v1",
                "model": "model-a",
                "api_keys": ["k1", "k2"],
            }],
        )

    def test_caps_the_pool_size(self):
        many_keys = {
            "base_url": "https://a.example/v1",
            "model": "m",
            "api_keys": [f"k-{i}" for i in range(30)],
        }
        cleaned = normalize_byok_providers([many_keys])
        self.assertEqual(len(cleaned[0]["api_keys"]), 20)

        many_providers = [
            {
                "base_url": f"https://p{i}.example/v1",
                "model": "m",
                "api_keys": ["k"],
            }
            for i in range(15)
        ]
        self.assertEqual(len(normalize_byok_providers(many_providers)), 10)


class UserLLMClientTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        FakeOpenAI.outcomes = []
        FakeOpenAI.all_instances = []

    def test_one_pool_entry_per_key_and_base_url(self):
        with patch("llm.llm.AsyncOpenAI", FakeOpenAI):
            client = UserLLMClient(PROVIDERS)
        self.assertEqual(len(client.entries), 3)
        self.assertEqual(client.key_count, 3)
        self.assertEqual(client.model, "user-model")
        built = [
            (instance.base_url, instance.api_key)
            for instance in FakeOpenAI.all_instances
        ]
        self.assertEqual(
            built,
            [
                ("https://user.example/v1", "sk-one"),
                ("https://user.example/v1", "sk-two"),
                ("https://other.example/v1", "sk-three"),
            ],
        )

    def test_model_label_lists_every_distinct_saved_model(self):
        # The composer label shows every model the user saved — not just
        # the first provider's — in provider order, without duplicates.
        with patch("llm.llm.AsyncOpenAI", FakeOpenAI):
            client = UserLLMClient(PROVIDERS)
        self.assertEqual(client.model_label, "user-model · other-model")
        with patch("llm.llm.AsyncOpenAI", FakeOpenAI):
            client = UserLLMClient([
                {"base_url": "https://a.example/v1", "model": "same-model",
                 "api_keys": ["sk-one", "sk-two"]},
                {"base_url": "https://b.example/v1", "model": "same-model",
                 "api_keys": ["sk-three"]},
            ])
        self.assertEqual(client.model_label, "same-model")

    async def test_rotation_load_balances_every_key_and_provider(self):
        # Three entries in the pool: three round-robin completions must
        # use each entry exactly once, and each request carries the model
        # of whichever provider served it.
        FakeOpenAI.outcomes = [
            _completion_response("one"),
            _completion_response("two"),
            _completion_response("three"),
        ]
        with patch("llm.llm.AsyncOpenAI", FakeOpenAI):
            client = UserLLMClient(PROVIDERS)
            replies = []
            for _ in range(3):
                response = await client.create_completion(
                    messages=[{"role": "user", "content": "hi"}],
                )
                replies.append(response.choices[0].message.content)

        self.assertEqual(replies, ["one", "two", "three"])
        used = [
            instance.create_calls[0]["model"]
            for instance in FakeOpenAI.all_instances
            if instance.create_calls
        ]
        self.assertEqual(used, ["user-model", "user-model", "other-model"])

    async def test_rate_limited_key_fails_over_to_the_next_key(self):
        # The first key 429s: that pool entry cools down and the very
        # same request succeeds on the next entry.
        FakeOpenAI.outcomes = [
            _rate_limit_error(retry_after="30"),
            _completion_response("from second key"),
        ]
        with patch("llm.llm.AsyncOpenAI", FakeOpenAI):
            client = UserLLMClient(PROVIDERS)
            result = await client.create_completion(
                messages=[{"role": "user", "content": "hi"}],
            )
        self.assertEqual(result.choices[0].message.content, "from second key")
        self.assertEqual(len(FakeOpenAI.all_instances[0].create_calls), 1)
        self.assertEqual(len(FakeOpenAI.all_instances[1].create_calls), 1)

    async def test_cooled_down_key_is_skipped_by_the_next_request(self):
        # After a 429 the entry is on a cooldown, so the next request
        # goes to a different key instead of hammering the limited one.
        FakeOpenAI.outcomes = [
            _rate_limit_error(retry_after="30"),
            _completion_response("second"),
            _completion_response("third"),
        ]
        with patch("llm.llm.AsyncOpenAI", FakeOpenAI):
            client = UserLLMClient(PROVIDERS)
            await client.create_completion(
                messages=[{"role": "user", "content": "hi"}],
            )
            second = await client.create_completion(
                messages=[{"role": "user", "content": "hi"}],
            )
        self.assertEqual(second.choices[0].message.content, "third")
        # The cooled-down entry was hit exactly once (the failed 429
        # attempt) and never again on the second request.
        self.assertEqual(len(FakeOpenAI.all_instances[0].create_calls), 1)

    async def test_quota_errors_do_not_rotate(self):
        # An exhausted quota is the user's problem to fix in BYOK: no
        # amount of key rotation helps, so it surfaces immediately.
        FakeOpenAI.outcomes = [_quota_error()]
        with patch("llm.llm.AsyncOpenAI", FakeOpenAI):
            client = UserLLMClient(PROVIDERS)
            with self.assertRaises(APIStatusError):
                await client.create_completion(
                    messages=[{"role": "user", "content": "hi"}],
                )
        self.assertEqual(len(FakeOpenAI.all_instances[0].create_calls), 1)

    async def test_retries_once_without_reasoning_effort_on_400(self):
        FakeOpenAI.outcomes = [
            _api_status_error(400),
            _completion_response("fine"),
        ]
        with patch("llm.llm.AsyncOpenAI", FakeOpenAI):
            client = UserLLMClient(PROVIDERS)
            result = await client.create_completion(
                messages=[{"role": "user", "content": "hi"}],
                reasoning_effort="low",
            )
        calls = FakeOpenAI.all_instances[0].create_calls
        self.assertEqual(len(calls), 2)
        self.assertIn("reasoning_effort", calls[0])
        self.assertNotIn("reasoning_effort", calls[1])
        self.assertEqual(result.choices[0].message.content, "fine")

    async def test_helper_llm_builds_the_title_prompt(self):
        FakeOpenAI.outcomes = [_completion_response("  My Title  ")]
        with patch("llm.llm.AsyncOpenAI", FakeOpenAI):
            client = UserLLMClient(PROVIDERS)
            title = await client.helper_llm("build a login page")

        self.assertEqual(title, "My Title")
        request = FakeOpenAI.all_instances[0].create_calls[0]
        self.assertEqual(request["model"], "user-model")
        self.assertEqual(
            [message["role"] for message in request["messages"]],
            ["system", "user"],
        )
        self.assertEqual(request["messages"][1]["content"], "build a login page")


class ByokStoreTests(unittest.TestCase):
    def setUp(self):
        server_module._user_llm_clients.clear()
        FakeUserLLM.instances = []

    def test_load_returns_providers_for_the_email(self):
        table = FakeByokTable(rows=[{
            "email": EMAIL,
            "providers": PROVIDERS,
        }])
        with patch.object(server_module, "sup", _fake_sup({"taut_byok": table})):
            self.assertEqual(
                server_module._load_user_providers(EMAIL),
                normalize_byok_providers(PROVIDERS),
            )

    def test_load_treats_garbage_rows_as_no_providers(self):
        # A chat row (or any unreadable shape) must never crash a
        # request or accidentally enable the byok lane.
        chat_shaped = FakeChatTable(rows=_chat_row())
        with patch.object(
            server_module, "sup",
            _fake_sup({"taut_byok": chat_shaped}, default=chat_shaped),
        ):
            self.assertEqual(server_module._load_user_providers(EMAIL), [])
        missing = FakeByokTable(rows=[])
        with patch.object(server_module, "sup", _fake_sup({"taut_byok": missing})):
            self.assertEqual(server_module._load_user_providers(EMAIL), [])

    def test_user_llm_caches_the_client_per_email(self):
        # The round-robin position and cooldowns live on the client, so
        # the same user must get the same client across requests.
        table = FakeByokTable(rows=[{"email": EMAIL, "providers": PROVIDERS}])
        with (
            patch.object(server_module, "sup", _fake_sup({"taut_byok": table})),
            patch.object(server_module, "UserLLMClient", FakeUserLLM),
        ):
            first = server_module._user_llm(EMAIL)
            second = server_module._user_llm(EMAIL)
            self.assertIs(first, second)

    def test_user_llm_rebuilds_when_providers_change(self):
        table = FakeByokTable(rows=[{"email": EMAIL, "providers": PROVIDERS}])
        with (
            patch.object(server_module, "sup", _fake_sup({"taut_byok": table})),
            patch.object(server_module, "UserLLMClient", FakeUserLLM),
        ):
            first = server_module._user_llm(EMAIL)
            table.rows = [{
                "email": EMAIL,
                "providers": [{
                    "base_url": "https://new.example/v1",
                    "model": "new-model",
                    "api_keys": ["sk-new"],
                }],
            }]
            second = server_module._user_llm(EMAIL)
            self.assertIsNot(first, second)
            self.assertEqual(second.model, "new-model")

    def test_user_llm_lane_falls_back_to_the_default_lane(self):
        table = FakeByokTable(rows=[])
        with patch.object(server_module, "sup", _fake_sup({"taut_byok": table})):
            client, manager = server_module._user_llm_lane(EMAIL)
        self.assertIs(client, server_module.llm)
        self.assertIs(manager, server_module.agent_manager)

    def test_user_llm_lane_uses_the_byok_manager(self):
        table = FakeByokTable(rows=[{"email": EMAIL, "providers": PROVIDERS}])
        with (
            patch.object(server_module, "sup", _fake_sup({"taut_byok": table})),
            patch.object(server_module, "UserLLMClient", FakeUserLLM),
        ):
            client, manager = server_module._user_llm_lane(EMAIL)
        self.assertIs(client, FakeUserLLM.instances[0])
        self.assertIs(manager.llm, client)
        self.assertIs(manager.planner.llm, client)
        # Process-wide run bookkeeping stays shared with the main
        # manager so stop / duplicate-run checks work across lanes.
        main = server_module.agent_manager
        self.assertIs(manager._active_runs, main._active_runs)
        self.assertIs(manager._agent_locks, main._agent_locks)
        self.assertIs(manager.local_previews, main.local_previews)


class ByokEndpointTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        server_module._user_llm_clients.clear()
        FakeUserLLM.instances = []
        FakeUserLLM.error = None
        FakeUserLLM.streams = []

    async def test_get_requires_authentication(self):
        with self.assertRaises(server_module.HTTPException) as raised:
            await server_module.get_byok(_fake_request())
        self.assertEqual(raised.exception.status_code, 401)

    async def test_get_returns_saved_providers_and_window(self):
        table = FakeByokTable(rows=[{"email": EMAIL, "providers": PROVIDERS}])
        with patch.object(server_module, "sup", _fake_sup({"taut_byok": table})):
            result = server_module.get_byok(_fake_request({"email": EMAIL}))
        self.assertTrue(result["active"])
        self.assertEqual(result["providers"], normalize_byok_providers(PROVIDERS))
        self.assertIn("2 provider(s)", result["summary"])
        self.assertIn("3 api key(s)", result["summary"])
        self.assertEqual(result["context_window_tokens"], 48000)

    async def test_post_requires_authentication(self):
        req = ByokSettingsRequest(providers=[])
        with self.assertRaises(server_module.HTTPException) as raised:
            await server_module.save_byok(req, _fake_request())
        self.assertEqual(raised.exception.status_code, 401)

    async def test_post_rejects_incomplete_providers(self):
        req = ByokSettingsRequest(providers=[{
            "base_url": "https://user.example/v1",
            "model": "m",
            "api_keys": [],
        }])
        with self.assertRaises(server_module.HTTPException) as raised:
            await server_module.save_byok(
                req, _fake_request({"email": EMAIL}),
            )
        self.assertEqual(raised.exception.status_code, 422)

    async def test_post_saves_normalized_providers_and_invalidates_cache(self):
        table = FakeByokTable(rows=[])
        cached = SimpleNamespace(providers_signature="stale")
        server_module._user_llm_clients[EMAIL] = cached
        req = ByokSettingsRequest(
            providers=[{
                "base_url": " https://user.example/v1 ",
                "model": "user-model",
                "api_keys": [" sk-one ", "sk-one", "sk-two"],
            }],
        )
        with patch.object(server_module, "sup", _fake_sup({"taut_byok": table})):
            result = await server_module.save_byok(
                req, _fake_request({"email": EMAIL}),
            )
        self.assertTrue(result["active"])
        self.assertEqual(
            table.upserts,
            [{
                "email": EMAIL,
                "providers": [{
                    "base_url": "https://user.example/v1",
                    "model": "user-model",
                    "api_keys": ["sk-one", "sk-two"],
                }],
            }],
        )
        # The stale cached client is gone: the next request rebuilds
        # the pool from the freshly saved providers.
        self.assertNotIn(EMAIL, server_module._user_llm_clients)

    async def test_delete_clears_the_providers(self):
        table = FakeByokTable(rows=[{"email": EMAIL, "providers": PROVIDERS}])
        server_module._user_llm_clients[EMAIL] = SimpleNamespace()
        with patch.object(server_module, "sup", _fake_sup({"taut_byok": table})):
            result = server_module.clear_byok(_fake_request({"email": EMAIL}))
        self.assertFalse(result["active"])
        self.assertEqual(result["providers"], [])
        self.assertTrue(table.deleted)
        self.assertNotIn(EMAIL, server_module._user_llm_clients)

    async def test_delete_requires_authentication(self):
        with self.assertRaises(server_module.HTTPException) as raised:
            server_module.clear_byok(_fake_request())
        self.assertEqual(raised.exception.status_code, 401)


class LaneChatTests(unittest.IsolatedAsyncioTestCase):
    """Saved providers put the normal /chat on the user's pool."""

    def setUp(self):
        server_module._user_llm_clients.clear()
        FakeUserLLM.instances = []
        FakeUserLLM.error = None
        FakeUserLLM.streams = []

    def _sup(self, table):
        return _fake_sup({"taut_byok": table})

    async def test_saved_providers_run_the_chat(self):
        FakeUserLLM.streams = [FakeStream([_content_chunk("Hi from your pool.")])]
        byok_table = FakeByokTable(rows=[{
            "email": EMAIL, "providers": PROVIDERS,
        }])
        chat_table = FakeChatTable(rows=_chat_row([
            {"role": "user", "content": "before"},
        ]))
        req = server_module.ChatRequest(
            chat_id=CHAT_ID, user_prompt="hello", effort="low",
        )
        tables = {"taut_byok": byok_table, "taut_chats": chat_table}

        with (
            patch.object(server_module, "UserLLMClient", FakeUserLLM),
            patch.object(server_module, "sup", _fake_sup(tables)),
        ):
            response = await server_module.get_response(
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
        self.assertEqual(events[0]["text"], "Hi from your pool.")

        # The pool was built from the saved providers and served the
        # completion with the user's first model.
        client = FakeUserLLM.instances[0]
        self.assertEqual(client.model, "user-model")
        request = client.requests[0]
        self.assertEqual(request["messages"][0], {
            "role": "system",
            "content": server_module.CHAT_SYSTEM_PROMPT,
        })
        self.assertEqual(request["tools"], server_module.CHAT_TOOLS)
        self.assertEqual(request["model"], "user-model")

        # Same persistence as always: only user/assistant turns saved.
        saved = json.loads(chat_table.updates[0]["content"])
        self.assertEqual(
            [(message["role"], message["content"]) for message in saved],
            [
                ("user", "before"),
                ("user", "hello"),
                ("assistant", "Hi from your pool."),
            ],
        )

    async def test_provider_errors_explain_themselves(self):
        FakeUserLLM.error = APIError(
            "Error code: 401 - bad key",
            httpx.Request("POST", "https://user.example/v1"),
            body=None,
        )
        byok_table = FakeByokTable(rows=[{
            "email": EMAIL, "providers": PROVIDERS,
        }])
        chat_table = FakeChatTable(rows=_chat_row())
        req = server_module.ChatRequest(
            chat_id=CHAT_ID, user_prompt="hello", effort="low",
        )
        tables = {"taut_byok": byok_table, "taut_chats": chat_table}

        with (
            patch.object(server_module, "UserLLMClient", FakeUserLLM),
            patch.object(server_module, "sup", _fake_sup(tables)),
        ):
            response = await server_module.get_response(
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

    async def test_without_providers_the_default_lane_serves_chat(self):
        # No saved providers: the request must use TAUT's own client
        # (proved here by the lane resolving to it, without streaming).
        byok_table = FakeByokTable(rows=[])
        with (
            patch.object(server_module, "sup", _fake_sup({"taut_byok": byok_table})),
            patch.object(server_module, "_chat_stream", AsyncMock(
                return_value="default-lane-response",
            )) as stream_mock,
        ):
            req = server_module.ChatRequest(
                chat_id=CHAT_ID, user_prompt="hello", effort="low",
            )
            result = await server_module.get_response(
                req, _fake_request({"email": EMAIL}),
            )
        self.assertEqual(result, "default-lane-response")
        self.assertIs(stream_mock.await_args.args[2], server_module.llm)
        self.assertFalse(stream_mock.await_args.kwargs.get("byok"))


class LaneNameTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        server_module._user_llm_clients.clear()
        FakeUserLLM.instances = []
        FakeUserLLM.title = "Fake Title"

    async def test_chat_name_runs_on_the_saved_pool(self):
        byok_table = FakeByokTable(rows=[{
            "email": EMAIL, "providers": PROVIDERS,
        }])
        name_table = FakeNameTable({"chat_name": "New Chat"})
        tables = {"taut_byok": byok_table, "taut_chats": name_table}
        req = server_module.ChatTitleRequest(user_prompt="hello there")

        with (
            patch.object(server_module, "UserLLMClient", FakeUserLLM),
            patch.object(server_module, "sup", _fake_sup(tables)),
        ):
            result = await server_module.create_chat_name(
                CHAT_ID, req, _fake_request({"email": EMAIL}),
            )

        self.assertEqual(result, {"chat_name": "Fake Title"})
        self.assertEqual(name_table.updates, [{"chat_name": "Fake Title"}])
        self.assertEqual(FakeUserLLM.instances[0].helper_prompts, ["hello there"])

    async def test_agent_name_runs_on_the_saved_pool(self):
        byok_table = FakeByokTable(rows=[{
            "email": EMAIL, "providers": PROVIDERS,
        }])
        name_table = FakeNameTable({"title": "New Agent"})
        tables = {"taut_byok": byok_table, "taut_projects": name_table}
        req = server_module.ChatTitleRequest(user_prompt="build a site")

        with (
            patch.object(server_module, "UserLLMClient", FakeUserLLM),
            patch.object(server_module, "sup", _fake_sup(tables)),
        ):
            result = await server_module.create_agent_name(
                AGENT_ID, req, _fake_request({"email": EMAIL}),
            )

        self.assertEqual(result, {"agent_name": "Fake Title"})
        self.assertEqual(FakeUserLLM.instances[0].model, "user-model")

    async def test_agent_name_label_reports_the_pool(self):
        byok_table = FakeByokTable(rows=[{
            "email": EMAIL, "providers": PROVIDERS,
        }])
        with (
            patch.object(server_module, "UserLLMClient", FakeUserLLM),
            patch.object(server_module, "sup", _fake_sup({"taut_byok": byok_table})),
        ):
            result = server_module.get_agent_name(
                _fake_request({"email": EMAIL}),
            )
        self.assertEqual(
            result["agent_name"],
            "user-model · other-model (yours, 3 keys load balanced)",
        )

    async def test_agent_name_label_falls_back_to_the_default(self):
        byok_table = FakeByokTable(rows=[])
        with patch.object(server_module, "sup", _fake_sup({"taut_byok": byok_table})):
            result = server_module.get_agent_name(
                _fake_request({"email": EMAIL}),
            )
        self.assertEqual(result["agent_name"], server_module.llm.model)


def _fake_lane_manager():
    return SimpleNamespace(
        _get_project=MagicMock(),
        _is_agent_running=MagicMock(return_value=False),
        save_plugins=AsyncMock(),
        run_prompt=AsyncMock(),
        create_plan=AsyncMock(),
        run_task=AsyncMock(),
    )


class LaneAgentTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        server_module._user_llm_clients.clear()
        FakeUserLLM.instances = []

    async def _drain_background_run(self, manager):
        for _ in range(200):
            if manager.run_prompt.await_count:
                break
            await asyncio.sleep(0.001)
        task = server_module._agent_background_tasks.get(AGENT_ID)
        if task is not None:
            await task

    def _providers_sup(self):
        return _fake_sup({
            "taut_byok": FakeByokTable(rows=[{
                "email": EMAIL, "providers": PROVIDERS,
            }]),
        })

    async def test_agent_run_goes_through_the_users_pool(self):
        manager = _fake_lane_manager()
        req = server_module.AgentRequest(
            user_prompt="Build it",
            effort="medium",
            plugins=["web"],
        )

        with (
            patch.object(server_module, "UserLLMClient", FakeUserLLM),
            patch.object(
                server_module, "_start_agent_run",
                AsyncMock(return_value={"status": "started", "agent_id": AGENT_ID}),
            ) as start_run,
            patch.object(server_module, "sup", self._providers_sup()),
        ):
            result = await server_module.send_agent_message(
                AGENT_ID, req, _fake_request({"email": EMAIL}),
            )
            await self._drain_background_run(manager)

        self.assertEqual(result, {"status": "started", "agent_id": AGENT_ID})
        lane_manager = start_run.await_args.args[0]
        self.assertIs(lane_manager.llm, FakeUserLLM.instances[0])
        self.assertEqual(FakeUserLLM.instances[0].model, "user-model")
        self.assertEqual(
            start_run.await_args.args[1:],
            (AGENT_ID, EMAIL, "Build it", "medium", ["web"]),
        )

    async def test_agent_run_without_providers_uses_the_default_manager(self):
        req = server_module.AgentRequest(user_prompt="Build it", effort="medium")
        with (
            patch.object(server_module, "sup", _fake_sup({
                "taut_byok": FakeByokTable(rows=[]),
            })),
            patch.object(
                server_module, "_start_agent_run",
                AsyncMock(return_value={"status": "started", "agent_id": AGENT_ID}),
            ) as start_run,
        ):
            await server_module.send_agent_message(
                AGENT_ID, req, _fake_request({"email": EMAIL}),
            )
        self.assertIs(
            start_run.await_args.args[0], server_module.agent_manager,
        )

    async def test_plan_goes_through_the_users_pool(self):
        manager = _fake_lane_manager()
        req = server_module.AgentRequest(user_prompt="Plan it", effort="low")

        with (
            patch.object(server_module, "UserLLMClient", FakeUserLLM),
            patch.object(
                server_module, "_plan_agent_flow",
                AsyncMock(return_value="plan-response"),
            ) as plan_flow,
            patch.object(server_module, "sup", self._providers_sup()),
        ):
            result = await server_module.plan_agent(
                AGENT_ID, req, _fake_request({"email": EMAIL}),
            )

        self.assertEqual(result, "plan-response")
        self.assertIs(plan_flow.await_args.args[0].llm, FakeUserLLM.instances[0])
        self.assertEqual(plan_flow.await_args.args[1:], (AGENT_ID, EMAIL, req))

    async def test_task_run_goes_through_the_users_pool(self):
        req = server_module.AgentTaskRunRequest(effort="high", plugins=None)

        with (
            patch.object(server_module, "UserLLMClient", FakeUserLLM),
            patch.object(
                server_module, "_run_agent_task_flow",
                AsyncMock(return_value="task-response"),
            ) as run_flow,
            patch.object(server_module, "sup", self._providers_sup()),
        ):
            result = await server_module.run_agent_task(
                AGENT_ID, "task-1", req, _fake_request({"email": EMAIL}),
            )

        self.assertEqual(result, "task-response")
        self.assertIs(run_flow.await_args.args[0].llm, FakeUserLLM.instances[0])
        self.assertEqual(
            run_flow.await_args.args[1:], (AGENT_ID, "task-1", EMAIL, req),
        )


if __name__ == "__main__":
    unittest.main()
