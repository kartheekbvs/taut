"""Tests for the token usage dashboard.

The dashboard sums taut_projects.active_tokens for the signed-in user via
GET /api/token_count. Agent runs keep that column current: the planner
reports completion.usage through on_usage, the streaming executor reads
usage chunks, and AgentManager._record_token_usage bumps the column
best-effort (a failed counter update must never break a run).
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException

from agents.manager import AgentManager
from agents.planner import AgentPlanner
from app import server as server_module


AGENT_ID = "agent-tokens"
EMAIL = "user@example.test"
PLAN_JSON = '{"tasks": [{"title": "T1", "instructions": "Do it"}]}'


def _fake_request(session=None):
    return SimpleNamespace(session=session if session is not None else {})


class FakeTable:
    def __init__(self, rows=None):
        self.rows = rows or []
        self.updates = []
        self.eq_filters = []

    def select(self, *_columns):
        return self

    def update(self, payload):
        self.updates.append(payload)
        return self

    def eq(self, column, value):
        self.eq_filters.append((column, value))
        return self

    def limit(self, _count):
        return self

    def execute(self):
        return SimpleNamespace(data=self.rows)


def _fake_sup(table):
    return SimpleNamespace(table=lambda _name: table)


class TokenCountRouteTests(unittest.TestCase):
    def test_requires_authentication(self):
        with self.assertRaises(HTTPException) as ctx:
            server_module.token_count(_fake_request())
        self.assertEqual(ctx.exception.status_code, 401)

    def test_sums_active_tokens_of_the_users_projects(self):
        table = FakeTable(rows=[
            {"active_tokens": 120},
            {"active_tokens": 30},
            {"active_tokens": None},
        ])
        with patch.object(server_module, "sup", _fake_sup(table)):
            result = server_module.token_count(_fake_request({"email": EMAIL}))

        self.assertEqual(result, {"token_count": 150})
        self.assertEqual(table.eq_filters, [("email", EMAIL)])

    def test_no_projects_is_zero(self):
        table = FakeTable(rows=[])
        with patch.object(server_module, "sup", _fake_sup(table)):
            result = server_module.token_count(_fake_request({"email": EMAIL}))

        self.assertEqual(result, {"token_count": 0})


class RecordTokenUsageTests(unittest.IsolatedAsyncioTestCase):
    def _make_manager(self, table):
        manager = AgentManager(SimpleNamespace(table=lambda _n: table), None)
        return manager

    def test_adds_total_tokens_to_the_project_column(self):
        table = FakeTable(rows=[{"active_tokens": 150}])
        manager = self._make_manager(table)

        manager._record_token_usage(
            AGENT_ID,
            EMAIL,
            SimpleNamespace(total_tokens=42, prompt_tokens=30, completion_tokens=12),
        )

        self.assertEqual(len(table.updates), 1)
        self.assertEqual(table.updates[0], {"active_tokens": 192})
        self.assertIn(("id", AGENT_ID), table.eq_filters)
        self.assertIn(("email", EMAIL), table.eq_filters)

    def test_falls_back_to_prompt_plus_completion_tokens(self):
        table = FakeTable(rows=[{"active_tokens": 10}])
        manager = self._make_manager(table)

        manager._record_token_usage(
            AGENT_ID,
            EMAIL,
            SimpleNamespace(total_tokens=None, prompt_tokens=7, completion_tokens=5),
        )

        self.assertEqual(table.updates, [{"active_tokens": 22}])

    def test_missing_project_row_starts_from_zero(self):
        table = FakeTable(rows=[])
        manager = self._make_manager(table)

        manager._record_token_usage(
            AGENT_ID,
            EMAIL,
            SimpleNamespace(total_tokens=5, prompt_tokens=5, completion_tokens=0),
        )

        self.assertEqual(table.updates, [{"active_tokens": 5}])

    def test_ignores_usage_without_tokens(self):
        table = FakeTable(rows=[{"active_tokens": 1}])
        manager = self._make_manager(table)

        manager._record_token_usage(
            AGENT_ID,
            EMAIL,
            SimpleNamespace(total_tokens=None, prompt_tokens=None, completion_tokens=None),
        )
        manager._record_token_usage(AGENT_ID, EMAIL, None)

        self.assertEqual(table.updates, [])

    def test_database_failure_is_swallowed(self):
        # A usage counter must never break an agent run, not even when the
        # database is unreachable.
        manager = AgentManager(None, None)
        manager._record_token_usage(
            AGENT_ID,
            EMAIL,
            SimpleNamespace(total_tokens=99, prompt_tokens=99, completion_tokens=0),
        )

    async def test_recorder_callback_skips_none_usage(self):
        manager = self._make_manager(FakeTable())
        record = manager._token_usage_recorder(AGENT_ID, EMAIL)
        await record(None)  # must not raise
        await record(SimpleNamespace(total_tokens=3, prompt_tokens=3, completion_tokens=0))


class PlannerUsageTests(unittest.IsolatedAsyncioTestCase):
    def _make_planner(self, usage):
        completion = SimpleNamespace(
            usage=usage,
            choices=[SimpleNamespace(message=SimpleNamespace(content=PLAN_JSON))],
        )

        async def create_completion(**_kwargs):
            return completion

        llm = SimpleNamespace(model="test-model", create_completion=create_completion)
        return AgentPlanner(llm)

    async def test_reports_completion_usage(self):
        recorded = []

        async def on_usage(usage):
            recorded.append(usage)

        await self._make_planner(
            SimpleNamespace(total_tokens=77, prompt_tokens=70, completion_tokens=7)
        ).create_plan(
            "Build a site",
            [],
            [],
            "medium",
            on_usage=on_usage,
        )

        self.assertEqual([u.total_tokens for u in recorded], [77])

    async def test_skips_usage_reporting_without_usage(self):
        recorded = []

        async def on_usage(usage):
            recorded.append(usage)

        await self._make_planner(None).create_plan(
            "Build a site",
            [],
            [],
            "medium",
            on_usage=on_usage,
        )

        self.assertEqual(recorded, [])

    async def test_on_usage_is_optional(self):
        tasks = await self._make_planner(
            SimpleNamespace(total_tokens=5, prompt_tokens=5, completion_tokens=0)
        ).create_plan("Build a site", [], [], "medium")

        self.assertEqual(len(tasks), 1)


class FakeStream:
    def __init__(self, chunks):
        self._chunks = chunks

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._chunks:
            raise StopAsyncIteration
        return self._chunks.pop(0)


class ExecutorUsageTests(unittest.IsolatedAsyncioTestCase):
    def _make_manager(self, chunks):
        async def create_completion(**_kwargs):
            return FakeStream(list(chunks))

        return AgentManager(None, SimpleNamespace(
            create_completion=create_completion,
            model="test-model",
        ))

    async def test_usage_chunk_reaches_the_recorder(self):
        # The final stream chunk carries usage with an empty choices list,
        # so usage must be read before the "no choices" skip.
        content_chunk = SimpleNamespace(
            choices=[SimpleNamespace(
                delta=SimpleNamespace(content="Done.", tool_calls=None),
            )],
            usage=None,
        )
        usage_chunk = SimpleNamespace(
            choices=[],
            usage=SimpleNamespace(total_tokens=64, prompt_tokens=60, completion_tokens=4),
        )
        manager = self._make_manager([content_chunk, usage_chunk])
        recorded = []

        async def record_token_usage(usage):
            recorded.append(usage)

        async def emit_event(_event):
            return None

        async def record_response(_content):
            return None

        async def checkpoint_workspace():
            return [], None

        output = await manager._execute_task(
            SimpleNamespace(call_tool=None),
            [],
            {"id": "task-1", "title": "T", "instructions": "Do"},
            "Do it",
            "medium",
            [],
            [],
            emit_event,
            record_response,
            checkpoint_workspace,
            record_token_usage=record_token_usage,
        )

        self.assertEqual(output, "Done.")
        self.assertEqual([u.total_tokens for u in recorded], [64])

    async def test_no_usage_chunk_leaves_the_recorder_alone(self):
        content_chunk = SimpleNamespace(
            choices=[SimpleNamespace(
                delta=SimpleNamespace(content="Done.", tool_calls=None),
            )],
            usage=None,
        )
        manager = self._make_manager([content_chunk])
        recorded = []

        async def record_token_usage(usage):
            recorded.append(usage)

        async def emit_event(_event):
            return None

        async def record_response(_content):
            return None

        async def checkpoint_workspace():
            return [], None

        await manager._execute_task(
            SimpleNamespace(call_tool=None),
            [],
            {"id": "task-1", "title": "T", "instructions": "Do"},
            "Do it",
            "medium",
            [],
            [],
            emit_event,
            record_response,
            checkpoint_workspace,
            record_token_usage=record_token_usage,
        )

        self.assertEqual(recorded, [])


class DashboardPageRouteTests(unittest.TestCase):
    def test_both_dashboard_paths_serve_the_page(self):
        from fastapi.testclient import TestClient
        from app.server import app

        client = TestClient(app)
        for path in ("/dashboard", "/dashboard.html"):
            response = client.get(path)
            self.assertEqual(
                response.status_code,
                200,
                f"{path} should serve the dashboard page",
            )
            self.assertTrue(
                response.headers.get("content-type", "").startswith("text/html"),
                f"{path} should serve HTML",
            )


if __name__ == "__main__":
    unittest.main()
