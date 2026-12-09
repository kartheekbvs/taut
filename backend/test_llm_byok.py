"""Tests for the bring-your-own LLM key (BYOK) flow.

A signed-in user can send their own api key, base url, and model name
from the browser (stored locally, attached as X-LLM-* headers). The
chat, the agent runs, and the chat/agent naming helpers all route
through LLMClient.create_completion with those settings, which uses one
dedicated client and the user's model instead of TAUT's rotated keys.
"""

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from agents.manager import AgentManager
from agents.planner import AgentPlanner
from app import server as server_module
from app.server import AgentRequest, ChatRequest
from llm.llm import LLMClient, normalize_llm_settings


EMAIL = "user@example.test"
CHAT_ID = "chat-byok-1"
SETTINGS = {
    "api_key": "sk-user-key",
    "base_url": "https://user.example.com/v1",
    "model": "user-model",
}


def _fake_request(headers=None, session=None):
    return SimpleNamespace(
        session=session if session is not None else {"email": EMAIL},
        headers=headers or {},
    )


class FakeChatTable:
    def __init__(self, rows=None):
        self.rows = rows if rows is not None else [{
            "chat_id": CHAT_ID,
            "chat_name": "Chat",
            "role": "user",
            "content": json.dumps([]),
        }]

    def select(self, *_columns):
        return self

    def update(self, _payload):
        return self

    def eq(self, *_args):
        return self

    def limit(self, _count):
        return self

    def execute(self):
        return SimpleNamespace(data=self.rows)


def _fake_sup(table):
    return SimpleNamespace(table=lambda _name: table)


class FakeCompletions:
    def __init__(self, owner):
        self.owner = owner
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            ok=True,
            choices=[SimpleNamespace(
                message=SimpleNamespace(content="ok"),
            )],
        )


class FakeAsyncOpenAI:
    """Stand-in for AsyncOpenAI that records every instance and call."""

    instances = []

    def __init__(self, base_url=None, api_key=None):
        self.base_url = base_url
        self.api_key = api_key
        self.chat = SimpleNamespace(completions=FakeCompletions(self))
        FakeAsyncOpenAI.instances.append(self)


def _client_with(api_key):
    return [
        client
        for client in FakeAsyncOpenAI.instances
        if client.api_key == api_key
    ]


class NormalizeSettingsTests(unittest.TestCase):
    def test_requires_key_and_base_url(self):
        self.assertIsNone(normalize_llm_settings(None))
        self.assertIsNone(normalize_llm_settings("nope"))
        self.assertIsNone(normalize_llm_settings({}))
        self.assertIsNone(normalize_llm_settings({
            "api_key": "sk-1", "base_url": "  ",
        }))
        self.assertIsNone(normalize_llm_settings({
            "api_key": "", "base_url": "https://x",
        }))

    def test_normalizes_and_strips(self):
        self.assertEqual(
            normalize_llm_settings(SETTINGS),
            {
                "api_key": "sk-user-key",
                "base_url": "https://user.example.com/v1",
                "model": "user-model",
            },
        )
        # The model is optional and becomes None when missing.
        self.assertIsNone(
            normalize_llm_settings({
                "api_key": " sk-1 ",
                "base_url": " https://x ",
                "model": "",
            })["model"],
        )


class LLMClientByokTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        FakeAsyncOpenAI.instances = []

    async def test_settings_route_to_a_dedicated_client(self):
        with patch("llm.llm.AsyncOpenAI", FakeAsyncOpenAI):
            client = LLMClient()
            result = await client.create_completion(
                model="taut-default",
                messages=[{"role": "user", "content": "hi"}],
                settings=SETTINGS,
            )
        self.assertTrue(result.ok)
        user_clients = _client_with("sk-user-key")
        self.assertEqual(len(user_clients), 1)
        self.assertEqual(
            user_clients[0].base_url, "https://user.example.com/v1",
        )
        # The user's model replaces TAUT's default.
        self.assertEqual(
            user_clients[0].chat.completions.calls[0]["model"],
            "user-model",
        )

    async def test_user_clients_are_cached(self):
        with patch("llm.llm.AsyncOpenAI", FakeAsyncOpenAI):
            client = LLMClient()
            for _ in range(2):
                await client.create_completion(
                    model="m",
                    messages=[],
                    settings=SETTINGS,
                )
            self.assertEqual(len(_client_with("sk-user-key")), 1)
            # A different key gets its own client.
            await client.create_completion(
                model="m",
                messages=[],
                settings={**SETTINGS, "api_key": "sk-other"},
            )
            self.assertEqual(len(_client_with("sk-other")), 1)

    async def test_without_settings_uses_configured_clients(self):
        with patch("llm.llm.AsyncOpenAI", FakeAsyncOpenAI):
            client = LLMClient()
            # The env-configured key, not a user key.
            configured = [
                instance
                for instance in FakeAsyncOpenAI.instances
                if instance.api_key != "sk-user-key"
            ]
            self.assertTrue(configured)
            await client.create_completion(
                model="taut-default",
                messages=[],
            )
            user_clients = _client_with("sk-user-key")
            self.assertEqual(user_clients, [])
            self.assertEqual(
                configured[0].chat.completions.calls[0]["model"],
                "taut-default",
            )

    async def test_helper_llm_honors_settings(self):
        with patch("llm.llm.AsyncOpenAI", FakeAsyncOpenAI):
            client = LLMClient()
            await client.helper_llm(
                "build a login page", settings=SETTINGS,
            )
        user_client = _client_with("sk-user-key")[0]
        call = user_client.chat.completions.calls[0]
        self.assertEqual(call["model"], "user-model")
        roles = [message["role"] for message in call["messages"]]
        self.assertEqual(roles, ["system", "user"])


class HeaderExtractionTests(unittest.TestCase):
    def test_extracts_all_three_headers(self):
        request = _fake_request({
            "x-llm-api-key": " sk-user-key ",
            "x-llm-base-url": "https://user.example.com/v1",
            "x-llm-model": "user-model",
        })
        self.assertEqual(
            server_module.llm_settings_from_request(request),
            SETTINGS,
        )

    def test_requires_key_and_base_url(self):
        self.assertIsNone(
            server_module.llm_settings_from_request(_fake_request({})),
        )
        self.assertIsNone(
            server_module.llm_settings_from_request(_fake_request({
                "x-llm-api-key": "sk-user-key",
            })),
        )
        self.assertIsNone(
            server_module.llm_settings_from_request(_fake_request({
                "x-llm-base-url": "https://user.example.com/v1",
            })),
        )


class _RecordingChatLLM:
    model = "taut-default"

    def __init__(self):
        self.requests = []

    async def create_completion(self, **kwargs):
        self.requests.append(kwargs)
        return FakeStream([])


class FakeStream:
    def __init__(self, chunks):
        self._chunks = list(chunks)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._chunks:
            raise StopAsyncIteration
        return self._chunks.pop(0)


class ChatByokFlowTests(unittest.IsolatedAsyncioTestCase):
    async def test_chat_passes_header_settings_to_the_llm(self):
        llm = _RecordingChatLLM()
        req = ChatRequest(
            chat_id=CHAT_ID, user_prompt="hi", effort="low",
        )
        request = _fake_request({
            "x-llm-api-key": "sk-user-key",
            "x-llm-base-url": "https://user.example.com/v1",
            "x-llm-model": "user-model",
        })
        with (
            patch.object(server_module, "llm", llm),
            patch.object(server_module, "sup", _fake_sup(FakeChatTable())),
        ):
            response = await server_module.get_response(req, request)
            body = "".join(
                [part async for part in response.body_iterator]
            )
        self.assertIn('"type": "complete"', body)
        self.assertEqual(llm.requests[0]["settings"], SETTINGS)


class AgentByokTests(unittest.IsolatedAsyncioTestCase):
    def _agent_request(self):
        return AgentRequest(user_prompt="Build it", effort="medium")

    async def test_run_prompt_endpoint_threads_settings(self):
        manager = SimpleNamespace(
            _get_project=lambda *_args: None,
            _is_agent_running=lambda *_args: False,
            run_prompt=AsyncMock(),
        )
        request = _fake_request({
            "x-llm-api-key": "sk-user-key",
            "x-llm-base-url": "https://user.example.com/v1",
            "x-llm-model": "user-model",
        })
        with patch.object(server_module, "agent_manager", manager):
            result = await server_module.send_agent_message(
                "agent-1", self._agent_request(), request,
            )
            # Let the background task actually call run_prompt.
            await asyncio.sleep(0)
        self.assertEqual(result["status"], "started")
        manager.run_prompt.assert_awaited_once()
        self.assertEqual(
            manager.run_prompt.await_args.kwargs["llm_settings"],
            SETTINGS,
        )

    async def test_plan_endpoint_threads_settings(self):
        manager = SimpleNamespace(
            _get_project=lambda *_args: None,
            create_plan=AsyncMock(),
        )
        request = _fake_request({
            "x-llm-api-key": "sk-user-key",
            "x-llm-base-url": "https://user.example.com/v1",
            "x-llm-model": "user-model",
        })
        with patch.object(server_module, "agent_manager", manager):
            response = await server_module.plan_agent(
                "agent-1", self._agent_request(), request,
            )
            # Consume the SSE stream so the plan coroutine runs.
            "".join([part async for part in response.body_iterator])
        manager.create_plan.assert_awaited_once()
        self.assertEqual(
            manager.create_plan.await_args.kwargs["llm_settings"],
            SETTINGS,
        )

    async def test_task_run_endpoint_threads_settings(self):
        manager = SimpleNamespace(
            _get_project=lambda *_args: None,
            run_task=AsyncMock(),
        )
        request = _fake_request({
            "x-llm-api-key": "sk-user-key",
            "x-llm-base-url": "https://user.example.com/v1",
        })
        req = server_module.AgentTaskRunRequest(effort="low")
        with patch.object(server_module, "agent_manager", manager):
            response = await server_module.run_agent_task(
                "agent-1", "task-1", req, request,
            )
            "".join([part async for part in response.body_iterator])
        manager.run_task.assert_awaited_once()
        self.assertEqual(
            manager.run_task.await_args.kwargs["llm_settings"],
            {
                "api_key": "sk-user-key",
                "base_url": "https://user.example.com/v1",
                "model": "",
            },
        )

    async def test_agent_name_endpoint_prefers_user_model(self):
        request = _fake_request({
            "x-llm-api-key": "sk-user-key",
            "x-llm-base-url": "https://user.example.com/v1",
            "x-llm-model": "user-model",
        })
        result = server_module.get_agent_name(request)
        self.assertEqual(result, {"agent_name": "user-model"})
        # Without the override, fall back to the configured model.
        fallback = server_module.get_agent_name(_fake_request({}))
        self.assertEqual(
            fallback, {"agent_name": server_module.llm.model or "unknown"},
        )


class ManagerThreadingTests(unittest.IsolatedAsyncioTestCase):
    async def test_public_runs_forward_settings(self):
        manager = AgentManager(
            SimpleNamespace(table=lambda _n: None), object(),
        )
        settings = dict(SETTINGS)
        with (
            patch.object(
                manager, "_claim_active_run", lambda *_args: object(),
            ),
            patch.object(manager, "_agent_lock") as lock,
            patch.object(
                manager, "_run_prompt", AsyncMock(),
            ) as run_prompt_mock,
            patch.object(
                manager, "_run_single_task", AsyncMock(),
            ) as run_single_mock,
        ):
            lock.return_value.__aenter__ = AsyncMock(return_value=None)
            lock.return_value.__aexit__ = AsyncMock(return_value=False)
            await manager.run_prompt(
                "a", "e", "p", "low", llm_settings=settings,
            )
            await manager.run_task(
                "a", "e", "t", "low", llm_settings=settings,
            )
            # Assert inside the patch context; leaving it restores the
            # real methods.
            run_prompt_mock.assert_awaited_once_with(
                "a", "e", "p", "low", None, settings,
            )
            run_single_mock.assert_awaited_once_with(
                "a", "e", "t", "low", None, settings,
            )

    async def test_planner_forwards_settings_to_the_llm(self):
        recorded = {}

        class RecordingLLM:
            model = "taut-default"

            async def create_completion(self, **kwargs):
                recorded.update(kwargs)
                return SimpleNamespace(
                    choices=[SimpleNamespace(
                        message=SimpleNamespace(
                            content=json.dumps({
                                "tasks": [{"title": "t", "instructions": "i"}],
                            }),
                        ),
                    )],
                    usage=None,
                )

        planner = AgentPlanner(RecordingLLM())
        tasks = await planner.create_plan(
            "prompt", [], [], "low",
            llm_settings={"api_key": "k", "base_url": "u", "model": "m"},
        )
        self.assertEqual(tasks[0]["title"], "t")
        self.assertEqual(
            recorded["settings"],
            {"api_key": "k", "base_url": "u", "model": "m"},
        )


if __name__ == "__main__":
    unittest.main()
