import asyncio
import json
import os
import sys
import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from fastapi import HTTPException

from agents.manager import AgentManager, AgentWorkflowError
from agents import manager as agents_manager_module
from agents.planner import AgentPlanner
from agents.context import (
    AGENT_CONTEXT_WINDOW_TOKENS,
    build_execution_context,
    estimate_tokens,
    fit_messages_to_budget,
)
from agents.local_preview import LocalPreviewManager
from agents.storage import WorkspaceStorage
from llm.llm import LLMClient
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from sandbox.workspace import RemoteWorkspace
from openai import APIConnectionError, RateLimitError
from taut_mcp.server.tools.browser import (
    _same_origin,
    register_browser_tools,
)
from taut_mcp.server.tools.files import register_file_tools
from taut_mcp.server.tools.preview import (
    register_preview_tools,
    start_sandbox_preview,
)


class FakeSession:
    def __init__(self, content: str):
        self.content = content

    async def call_tool(self, name, arguments):
        if name != "read_file" or arguments.get("path") != "frontend/package.json":
            raise AssertionError("Unexpected MCP tool request")
        return SimpleNamespace(
            isError=False,
            structuredContent={"result": self.content},
            content=[],
        )

class FakeBrowserCompanion:
    preview_url = "https://preview.example.test"

    async def call(self, action, **arguments):
        return {"action": action, "arguments": arguments}


class FakeCommand:
    def __init__(self, command_id, exit_code=None):
        self.id = command_id
        self.returncode = exit_code

    async def wait(self):
        return self.returncode

    async def refresh(self):
        return None

    async def terminate(self):
        self.returncode = 0


class FakeSandbox:
    def __init__(self):
        self.routes = []
        self.commands = {}
        self.ports = []

    async def update(self, ports):
        self.ports = ports
        self.routes = [
            SimpleNamespace(
                port=port,
                url=f"https://sandbox.example.test:{port}",
            )
            for port in ports
        ]

    async def create_command(
        self,
        command,
        args,
        cwd,
        env=None,
        kill_after=None,
    ):
        command_id = f"command-{len(self.commands) + 1}"
        exit_code = 0 if kill_after is not None else None
        result = FakeCommand(command_id, exit_code)
        self.commands[command_id] = result
        return result

    async def get_command(self, command_id):
        return self.commands[command_id]


class FakeFileSystem:
    def __init__(self):
        self.files = {"/workspace/remove-me.txt": b"old"}

    async def is_file(self, path):
        return path in self.files

    async def remove(self, path):
        del self.files[path]

    async def listdir(self, directory):
        return [
            SimpleNamespace(path=path, kind="file")
            for path in self.files
            if path.rpartition("/")[0] == directory
        ]

    async def mkdir(self, path, recursive=False):
        return None

    async def write_bytes(self, path, content):
        self.files[path] = content


class FakeRemoteFileSystem:
    def __init__(self):
        self.files = {"/workspace/stale.txt": b"old"}

    async def remove(self, path, recursive=False, missing_ok=False):
        if path not in self.files and path != "/workspace" and not missing_ok:
            raise FileNotFoundError(path)
        if path == "/workspace" and recursive:
            self.files.clear()
        else:
            self.files.pop(path, None)

    async def mkdir(self, _path, recursive=False):
        return None

    async def write_bytes(self, path, content):
        self.files[path] = content


class FakeStream:
    def __init__(self, chunks):
        self.chunks = chunks

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk


class FakeCompletions:
    def __init__(self):
        self.calls = 0

    async def create(self, **_kwargs):
        self.calls += 1
        if self.calls == 1:
            call = SimpleNamespace(
                index=0,
                id="call-1",
                function=SimpleNamespace(
                    name="write_file_bytes",
                    arguments='{"path":"logo.png","content_base64":"eA=="}',
                ),
            )
            delta = SimpleNamespace(content=None, tool_calls=[call])
        else:
            delta = SimpleNamespace(content="Restored the image.", tool_calls=[])
        return FakeStream([SimpleNamespace(choices=[
            SimpleNamespace(delta=delta),
        ])])


class AgentPreviewTests(unittest.IsolatedAsyncioTestCase):
    def test_workspace_directories_are_scoped_by_agent_id(self):
        manager = AgentManager(None, None)
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("agents.manager.WORKSPACES_DIR", Path(temp_dir) / "workspaces"):
                first = manager._workspace_path("agent-one")
                second = manager._workspace_path("agent-two")

                self.assertNotEqual(first, second)
                self.assertTrue(first.is_dir())
                self.assertTrue(second.is_dir())
                with self.assertRaises(AgentWorkflowError):
                    manager._workspace_path("../outside")

    async def test_idle_workspace_is_checkpointed_before_local_cleanup(self):
        manager = AgentManager(None, None)
        project = {
            "id": "agent-one",
            "title": "Agent",
            "todos": [],
            "responses": None,
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("agents.manager.WORKSPACES_DIR", Path(temp_dir) / "workspaces"):
                workspace = manager._workspace_path("agent-one")
                (workspace / "file.txt").write_text("saved", encoding="utf-8")
                manager._get_project = lambda *_args: project
                manager._save_state = lambda _id, _email, _todos, responses: (
                    project.update({"responses": responses})
                )

                @asynccontextmanager
                async def fake_session(*_args, **_kwargs):
                    yield object()

                async def checkpoint(_session, _id, _email, todos, responses):
                    self.assertTrue((workspace / "file.txt").exists())
                    checkpoint_info = {"id": "checkpoint"}
                    responses["workspace_snapshot"] = checkpoint_info
                    manager._save_state(
                        "agent-one",
                        "user@example.test",
                        todos,
                        responses,
                    )
                    return checkpoint_info, ["file.txt"]

                manager._mcp_session = fake_session
                manager._checkpoint_workspace = checkpoint
                saved = await manager._checkpoint_and_clear_workspace(
                    "agent-one",
                    "user@example.test",
                )

                self.assertEqual(saved["files"], ["file.txt"])
                self.assertFalse(workspace.exists())
                self.assertEqual(
                    project["responses"]["workspace_snapshot"],
                    {"id": "checkpoint"},
                )

    async def test_stopping_preview_checkpoints_workspace_before_cleanup(self):
        manager = AgentManager(None, None)
        project = {
            "id": "agent-one",
            "title": "Agent",
            "todos": [],
            "responses": {"preview": {"url": "http://127.0.0.1:8080"}},
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("agents.manager.WORKSPACES_DIR", Path(temp_dir) / "workspaces"):
                workspace = manager._workspace_path("agent-one")
                (workspace / "preview-change.txt").write_text(
                    "saved",
                    encoding="utf-8",
                )
                manager._get_project = lambda *_args: project
                manager._save_state = lambda _id, _email, _todos, responses: (
                    project.update({"responses": responses})
                )

                async def stop_preview(*_args):
                    return True

                manager.local_previews.stop = stop_preview

                @asynccontextmanager
                async def fake_session(*_args, **_kwargs):
                    yield object()

                async def checkpoint(_session, _id, _email, todos, responses):
                    self.assertTrue((workspace / "preview-change.txt").exists())
                    checkpoint_info = {"id": "checkpoint"}
                    responses["workspace_snapshot"] = checkpoint_info
                    manager._save_state(
                        "agent-one",
                        "user@example.test",
                        todos,
                        responses,
                    )
                    return checkpoint_info, ["preview-change.txt"]

                manager._mcp_session = fake_session
                manager._checkpoint_workspace = checkpoint
                result = await manager._stop_preview(
                    "agent-one",
                    "user@example.test",
                )

                self.assertIsNone(result["preview"])
                self.assertFalse(workspace.exists())
                self.assertEqual(
                    project["responses"]["workspace_snapshot"],
                    {"id": "checkpoint"},
                )

    async def test_blocked_upload_does_not_abort_the_agent_loop(self):
        # Supabase Storage sits behind a WAF that can reject an upload with
        # an HTML block page; the checkpoint must degrade to a warning event
        # and the previous snapshot instead of stopping the run.
        manager = AgentManager(None, None)
        responses = {"workspace_snapshot": {"id": "previous-checkpoint"}}

        async def blocked_checkpoint(*_args, **_kwargs):
            raise AgentWorkflowError(
                "Could not persist agent workspace: Supabase upload failed"
            )

        async def local_files(*_args):
            return ["kept.txt", "subdir/"]

        async def failing_list(*_args):
            raise AgentWorkflowError("Could not list files in the agent workspace")

        manager._checkpoint_workspace = blocked_checkpoint
        manager._list_workspace = local_files
        events = []

        async def emit(event):
            events.append(event)

        files, checkpoint = await manager._checkpoint_workspace_safe(
            object(),
            "agent-one",
            "user@example.test",
            [],
            responses,
            emit,
        )

        self.assertEqual(files, ["kept.txt"])
        # No new checkpoint was persisted, so None is returned (the previous
        # snapshot stays in responses["workspace_snapshot"]).
        self.assertIsNone(checkpoint)
        self.assertEqual(
            [event["type"] for event in events],
            ["workspace_checkpoint_failed"],
        )
        self.assertEqual(
            responses["workspace_snapshot"],
            {"id": "previous-checkpoint"},
        )

        # Even a failing local listing must not re-raise.
        manager._list_workspace = failing_list
        files, checkpoint = await manager._checkpoint_workspace_safe(
            object(),
            "agent-one",
            "user@example.test",
            [],
            responses,
            emit,
        )
        self.assertEqual(files, [])
        self.assertIsNone(checkpoint)

    async def test_blocked_upload_keeps_local_workspace_for_retry(self):
        manager = AgentManager(None, None)
        project = {
            "id": "agent-one",
            "title": "Agent",
            "todos": [],
            "responses": None,
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("agents.manager.WORKSPACES_DIR", Path(temp_dir) / "workspaces"):
                workspace = manager._workspace_path("agent-one")
                (workspace / "unsaved.txt").write_text("work", encoding="utf-8")
                manager._get_project = lambda *_args: project

                @asynccontextmanager
                async def fake_session(*_args, **_kwargs):
                    yield object()

                async def blocked_checkpoint(*_args, **_kwargs):
                    raise AgentWorkflowError(
                        "Could not persist agent workspace: Supabase upload failed"
                    )

                manager._mcp_session = fake_session
                manager._checkpoint_workspace = blocked_checkpoint
                saved = await manager._checkpoint_and_clear_workspace(
                    "agent-one",
                    "user@example.test",
                )

                self.assertIsNone(saved)
                # The unsaved work stays on disk for the next checkpoint.
                self.assertTrue((workspace / "unsaved.txt").exists())

    def test_context_budget_removes_complete_old_tool_rounds(self):
        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "task"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "call-1"}],
            },
            {"role": "tool", "tool_call_id": "call-1", "content": "x" * 8000},
        ]
        base_tokens = estimate_tokens({
            "messages": messages[:2],
            "tools": [],
        })

        used_tokens, trimmed = fit_messages_to_budget(
            messages,
            [],
            token_budget=base_tokens + 200,
        )

        self.assertTrue(trimmed)
        self.assertEqual([item["role"] for item in messages], ["system", "user"])
        self.assertIn("older tool-call details were omitted", messages[1]["content"])
        self.assertLessEqual(used_tokens, base_tokens + 200)

    def test_tool_error_is_returned_for_agent_retry(self):
        error = SimpleNamespace(
            isError=True,
            structuredContent=None,
            content=[SimpleNamespace(text="check must be pytest or python-compile")],
        )

        result = AgentManager._tool_text(error)

        self.assertIn("Tool error:", result)
        self.assertIn("python-compile", result)

    def test_execution_context_keeps_outputs_from_older_tasks(self):
        context = build_execution_context(
            "Implement the whole request",
            {"title": "Current task", "instructions": "Continue carefully"},
            [],
            [
                {"title": f"Task {index}", "output": f"Result {index}"}
                for index in range(8)
            ],
            plan_state=[
                {"title": "Create backend", "status": "completed"},
                {
                    "title": "Connect frontend",
                    "status": "blocked",
                    "error": "Provider temporarily unavailable",
                    "source_prompt": "Build a dashboard with an API",
                },
            ],
        )

        self.assertIn('"title": "Task 0"', context)
        self.assertIn('"title": "Task 7"', context)
        self.assertIn('"status": "completed"', context)
        self.assertIn("Provider temporarily unavailable", context)
        self.assertIn("Build a dashboard with an API", context)
        self.assertIn("Persistent agent memory", context)

    def test_request_planning_matches_task_complexity(self):
        self.assertFalse(
            AgentManager._request_needs_planning(
                "Create index.html and add a hello message"
            )
        )
        self.assertTrue(
            AgentManager._request_needs_planning(
                "Create a modern LLM dashboard with a FastAPI backend and database"
            )
        )
        self.assertTrue(
            AgentManager._request_needs_planning(
                "Build a project with these requirements:\n- API\n- dashboard\n- tests"
            )
        )

    def test_resume_prompt_matches_explicit_continue_commands(self):
        self.assertTrue(
            AgentManager._is_resume_prompt("Continue the saved plan.")
        )
        self.assertTrue(
            AgentManager._is_resume_prompt("finsish the taks")
        )
        self.assertFalse(
            AgentManager._is_resume_prompt(
                "Continue by adding an API endpoint to the project"
            )
        )

    def test_last_user_request_skips_resume_commands(self):
        original_request = "Create a simple HTML preview"
        result = AgentManager._last_user_request(
            [
                {"role": "user", "content": original_request},
                {"role": "user", "content": "continue"},
                {"role": "user", "content": "complete and continue"},
                {"role": "user", "content": "finsish the taks"},
            ],
            "",
        )

        self.assertEqual(result, original_request)

    def test_matching_saved_plan_excludes_other_requests(self):
        matching = {
            "id": "matching",
            "title": "Implement dashboard",
            "instructions": "Build dashboard",
            "source_prompt": "Build a dashboard",
            "status": "blocked",
        }
        unrelated = {
            "id": "unrelated",
            "title": "Add settings",
            "instructions": "Build settings",
            "source_prompt": "Add a settings page",
            "status": "pending",
        }

        result = AgentManager._matching_saved_plan(
            [matching, unrelated],
            "Build a dashboard",
            [{"role": "user", "content": "Build a dashboard"}],
        )

        self.assertEqual([task["id"] for task in result], ["matching"])

    async def test_saved_plan_request_runs_only_unfinished_tasks(self):
        manager = AgentManager(None, None)
        original_request = "Build a full-stack dashboard"
        project = {
            "id": "agent-1",
            "title": "Dashboard",
            "todos": [
                {
                    "id": "done",
                    "title": "Create dashboard shell",
                    "instructions": "Create the shell",
                    "source_prompt": original_request,
                    "status": "completed",
                },
                {
                    "id": "duplicate-blocked",
                    "title": "Create dashboard shell",
                    "instructions": "Create the dashboard shell",
                    "source_prompt": original_request,
                    "status": "blocked",
                },
                {
                    "id": "blocked-1",
                    "title": "Add API",
                    "instructions": "Implement the API",
                    "source_prompt": original_request,
                    "status": "blocked",
                    "blocked_by": "previous-error",
                },
                {
                    "id": "blocked-2",
                    "title": "Connect the dashboard",
                    "instructions": "Connect to the API",
                    "source_prompt": original_request,
                    "status": "blocked",
                    "blocked_by": "blocked-1",
                },
            ],
            "responses": {
                "messages": [
                    {"role": "user", "content": original_request},
                ],
                "task_outputs": {
                    "done": {
                        "title": "Create dashboard shell",
                        "output": "Saved dashboard shell",
                    },
                },
                "events": [],
                "selected_files": [],
                "workspace_snapshot": None,
                "preview": None,
            },
        }
        manager._get_project = lambda _agent_id, _email: project
        manager._save_state = lambda _agent_id, _email, todos, responses: (
            project.update({"todos": todos, "responses": responses})
        )
        manager.planner.create_plan = AsyncMock(
            side_effect=AssertionError("Resume must not create another plan")
        )
        executions = []

        class FakeSession:
            async def list_tools(self):
                return SimpleNamespace(tools=[])

        @asynccontextmanager
        async def fake_mcp_session(*_args, **_kwargs):
            yield FakeSession()

        async def fake_execute(
            _session,
            _tools,
            task,
            prompt,
            _effort,
            previous_outputs,
            *_args,
            **_kwargs,
        ):
            executions.append({
                "task_id": task["id"],
                "prompt": prompt,
                "previous_outputs": list(previous_outputs),
            })
            return f"Completed {task['id']}"

        async def fake_checkpoint(*_args, **_kwargs):
            return ["index.html"], {"saved": True}

        manager._mcp_session = fake_mcp_session
        manager._list_workspace = AsyncMock(return_value=["index.html"])
        manager._execute_task = fake_execute
        manager._checkpoint_workspace = fake_checkpoint
        manager._detect_preview_command = AsyncMock(return_value=None)
        manager._checkpoint_and_clear_workspace = AsyncMock(return_value=None)

        result = await manager._run_prompt(
            "agent-1",
            "user@example.test",
            original_request,
            "high",
        )

        manager.planner.create_plan.assert_not_awaited()
        self.assertEqual(
            [execution["task_id"] for execution in executions],
            ["blocked-1", "blocked-2"],
        )
        self.assertTrue(all(
            execution["prompt"] == original_request
            for execution in executions
        ))
        self.assertIn(
            "Saved dashboard shell",
            str(executions[0]["previous_outputs"]),
        )
        self.assertEqual(
            [task["status"] for task in result["todos"]],
            ["completed", "completed", "completed", "completed"],
        )
        self.assertEqual(result["todos"][1]["duplicate_of"], "done")

    async def test_simple_prompt_uses_one_step_without_calling_planner(self):
        manager = AgentManager(None, None)
        project = {
            "id": "agent-1",
            "title": "Simple page",
            "todos": [],
            "responses": {
                "messages": [],
                "task_outputs": {},
                "events": [],
                "selected_files": [],
                "workspace_snapshot": None,
                "preview": None,
            },
        }
        manager._get_project = lambda _agent_id, _email: project
        manager._save_state = lambda _agent_id, _email, todos, responses: (
            project.update({"todos": todos, "responses": responses})
        )
        manager.planner.create_plan = AsyncMock(
            side_effect=AssertionError("A simple prompt must skip the planner")
        )
        executed = AsyncMock(return_value="Created index.html with a hello message")

        class FakeSession:
            async def list_tools(self):
                return SimpleNamespace(tools=[])

        @asynccontextmanager
        async def fake_mcp_session(*_args, **_kwargs):
            yield FakeSession()

        async def fake_checkpoint(*_args, **_kwargs):
            return ["index.html"], {"saved": True}

        manager._mcp_session = fake_mcp_session
        manager._list_workspace = AsyncMock(return_value=[])
        manager._execute_task = executed
        manager._checkpoint_workspace = fake_checkpoint
        manager._detect_preview_command = AsyncMock(return_value=None)
        manager._checkpoint_and_clear_workspace = AsyncMock(return_value=None)

        result = await manager._run_prompt(
            "agent-1",
            "user@example.test",
            "Create index.html and add a hello message",
            "medium",
        )

        manager.planner.create_plan.assert_not_awaited()
        self.assertEqual(len(result["todos"]), 1)
        self.assertEqual(result["todos"][0]["status"], "completed")
        self.assertEqual(executed.await_args.args[3], "Create index.html and add a hello message")

    async def test_planner_reports_bounded_context_before_creating_tasks(self):
        class FakePlannerCompletions:
            async def create(self, **kwargs):
                self.request = kwargs
                return SimpleNamespace(choices=[SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps({
                        "tasks": [{
                            "title": "Implement feature",
                            "instructions": "Make the requested change",
                        }],
                    })),
                )])

        completions = FakePlannerCompletions()
        async def create_completion(**kwargs):
            return await completions.create(**kwargs)

        planner = AgentPlanner(SimpleNamespace(
            create_completion=create_completion,
            model="test-model",
        ))
        reported_context = []

        async def report_context(tokens, trimmed):
            reported_context.append((tokens, trimmed))

        tasks = await planner.create_plan(
            "Implement the feature",
            ["src/main.py"],
            [],
            "high",
            on_context=report_context,
            saved_plan=[{
                "title": "Create backend",
                "status": "completed",
                "source_prompt": "Build a dashboard with an API",
            }],
            previous_outputs=[{
                "title": "Create backend",
                "output": "Saved FastAPI implementation",
            }],
        )

        self.assertEqual(len(tasks), 1)
        self.assertIsInstance(reported_context[0][1], bool)
        self.assertLessEqual(reported_context[0][0], AGENT_CONTEXT_WINDOW_TOKENS)
        self.assertEqual(completions.request["reasoning_effort"], "high")
        self.assertIn(
            "Saved FastAPI implementation",
            completions.request["messages"][1]["content"],
        )
        self.assertIn(
            "Build a dashboard with an API",
            completions.request["messages"][1]["content"],
        )

    async def test_detects_next_preview_and_install_commands(self):
        package = {
            "scripts": {"dev": "next dev"},
            "dependencies": {"next": "latest"},
        }
        manager = AgentManager(None, None)

        result = await manager._detect_preview_command(
            FakeSession(json.dumps(package)),
            ["frontend/package.json", "frontend/package-lock.json"],
        )

        self.assertEqual(
            result["command"],
            [
                "npm",
                "--prefix",
                "frontend",
                "run",
                "dev",
                "--",
                "--hostname",
                "{host}",
                "--port",
                "{port}",
            ],
        )
        self.assertEqual(
            result["install_command"],
            ["npm", "--prefix", "frontend", "ci", "--no-audit", "--no-fund"],
        )

    async def test_detects_static_frontend_preview(self):
        result = await AgentManager(None, None)._detect_preview_command(
            FakeSession(""),
            ["frontend/index.html"],
        )

        self.assertEqual(
            result,
            {
                "command": [
                    "python",
                    "-m",
                    "http.server",
                    "{port}",
                    "--bind",
                    "{host}",
                    "--directory",
                    "frontend",
                ],
                "install_command": None,
                "cwd": "/workspace",
            },
        )

    async def test_detects_fastapi_preview_before_static_frontend(self):
        source = (
            "from fastapi import FastAPI\n"
            "app = FastAPI()\n"
            "@app.get('/')\n"
            "def home():\n"
            "    return {'ok': True}\n"
        )

        class PythonAppSession:
            async def call_tool(self, name, arguments):
                if name != "read_file" or arguments.get("path") != "main.py":
                    raise AssertionError("Unexpected MCP tool request")
                return SimpleNamespace(
                    isError=False,
                    structuredContent={"result": source},
                    content=[],
                )

        result = await AgentManager(None, None)._detect_preview_command(
            PythonAppSession(),
            ["index.html", "main.py"],
        )

        self.assertEqual(
            result,
            {
                "command": [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "main:app",
                    "--host",
                    "{host}",
                    "--port",
                    "{port}",
                ],
                "install_command": None,
                "cwd": "/workspace",
            },
        )

    async def test_detects_fastapi_entry_point_in_subdirectory(self):
        source = "from fastapi import FastAPI\napi = FastAPI()\n"

        class PythonAppSession:
            async def call_tool(self, name, arguments):
                if name != "read_file" or arguments.get("path") != "backend/main.py":
                    raise AssertionError("Unexpected MCP tool request")
                return SimpleNamespace(
                    isError=False,
                    structuredContent={"result": source},
                    content=[],
                )

        result = await AgentManager(None, None)._detect_preview_command(
            PythonAppSession(),
            ["backend/main.py", "backend/index.html"],
        )

        self.assertEqual(result["command"][3], "main:api")
        self.assertEqual(result["cwd"], "/workspace/backend")

    async def test_invalid_package_manifest_reports_preview_issue(self):
        with self.assertRaisesRegex(AgentWorkflowError, "invalid JSON"):
            await AgentManager(None, None)._detect_preview_command(
                FakeSession("{"),
                ["frontend/package.json"],
            )

    def test_browser_navigation_is_limited_to_preview_origin(self):
        preview = "https://preview.example.test"
        self.assertTrue(_same_origin("https://preview.example.test/page", preview))
        self.assertFalse(_same_origin("https://other.example.test/", preview))
        self.assertFalse(_same_origin("javascript:alert(1)", preview))

    def test_browser_check_requires_explicit_browser_intent(self):
        self.assertTrue(AgentManager._browser_check_requested("Check this in the browser"))
        self.assertFalse(AgentManager._browser_check_requested("Add a settings page"))

    def test_mcp_environment_excludes_llm_keys(self):
        with patch.dict(
            os.environ,
            {
                "api_key": "test-key-one",
                "api_key2": "test-key-two",
                "OPENAI_API_KEY": "test-key-three",
                "PATH": "safe-path",
            },
        ):
            environment = AgentManager._mcp_environment()

        self.assertNotIn("api_key", environment)
        self.assertNotIn("api_key2", environment)
        self.assertNotIn("OPENAI_API_KEY", environment)
        self.assertEqual(environment["PATH"], "safe-path")

    def test_mcp_stderr_redacts_secret_values(self):
        secret = "local-vercel-token"
        with patch.dict(os.environ, {"VERCEL_TOKEN": secret}):
            output = AgentManager._redact_mcp_stderr(
                f"Sandbox startup failed for token {secret}"
            )

        self.assertNotIn(secret, output)
        self.assertIn("[REDACTED]", output)

    def test_mcp_stderr_summary_returns_provider_error(self):
        output = (
            "  File \"server.py\", line 10, in lifespan\n"
            "vercel.sandbox.errors.SandboxApiError: HTTP 402: Snapshot quota exceeded"
        )

        self.assertEqual(
            AgentManager._summarize_mcp_stderr(output),
            "HTTP 402: Snapshot quota exceeded",
        )

    async def test_mcp_session_launches_with_active_python(self):
        manager = AgentManager(None, None)
        captured = []

        @asynccontextmanager
        async def fake_stdio_client(parameters, errlog=None):
            captured.append(parameters)
            yield None, None

        class FakeClientSession:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_args):
                return False

            async def initialize(self):
                return None

        with tempfile.TemporaryDirectory() as temp_dir:
            with (
                patch(
                    "agents.manager.WORKSPACES_DIR",
                    Path(temp_dir) / "workspaces",
                ),
                patch("agents.manager.stdio_client", fake_stdio_client),
                patch(
                    "agents.manager.ClientSession",
                    return_value=FakeClientSession(),
                ),
            ):
                async with manager._mcp_session("agent-1"):
                    pass

        self.assertEqual(captured[0].command, sys.executable)
        self.assertEqual(
            captured[0].args,
            ["-m", "taut_mcp.server.server"],
        )
        self.assertEqual(
            captured[0].env["TAUT_WORKSPACE_PATH"],
            str(Path(temp_dir) / "workspaces" / "agent-1"),
        )
        self.assertNotIn("TAUT_STOP_SANDBOX", captured[0].env)

    async def test_mcp_session_preserves_errors_from_the_session_body(self):
        manager = AgentManager(None, None)

        @asynccontextmanager
        async def fake_stdio_client(_parameters, errlog=None):
            try:
                yield None, None
            except Exception as exc:
                raise ExceptionGroup("stdio task failed", [exc])

        class FakeClientSession:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_args):
                return False

            async def initialize(self):
                return None

        with tempfile.TemporaryDirectory() as temp_dir:
            with (
                patch(
                    "agents.manager.WORKSPACES_DIR",
                    Path(temp_dir) / "workspaces",
                ),
                patch("agents.manager.stdio_client", fake_stdio_client),
                patch(
                    "agents.manager.ClientSession",
                    return_value=FakeClientSession(),
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "DNS lookup failed"):
                    async with manager._mcp_session("agent-1"):
                        raise RuntimeError("DNS lookup failed")

    async def test_mcp_session_operates_on_local_agent_workspace(self):
        manager = AgentManager(None, None)
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch(
                "agents.manager.WORKSPACES_DIR",
                Path(temp_dir) / "workspaces",
            ):
                async with manager._mcp_session("agent-1", {}) as session:
                    tools = await session.list_tools()
                    self.assertIn("write_file", {tool.name for tool in tools.tools})
                    result = await session.call_tool(
                        "write_file",
                        {"path": "app.py", "content": "print('local')"},
                    )
                    self.assertFalse(result.isError)

            self.assertEqual(
                (Path(temp_dir) / "workspaces" / "agent-1" / "app.py")
                .read_text(encoding="utf-8"),
                "print('local')",
            )

    async def test_browser_tools_are_registered_for_agent_mcp(self):
        mcp = FastMCP("browser-test")
        register_browser_tools(mcp, FakeBrowserCompanion())

        names = {tool.name for tool in await mcp.list_tools()}

        self.assertTrue({
            "browser_navigate",
            "browser_click",
            "browser_inspect",
            "browser_console_errors",
            "browser_screenshot",
        } <= names)

    async def test_file_tools_delete_and_restore_workspace_files(self):
        mcp = FastMCP("file-test")
        sandbox = SimpleNamespace(fs=FakeFileSystem())
        register_file_tools(mcp, sandbox)

        await mcp.call_tool(
            "write_file_bytes",
            {"path": "logo.png", "content_base64": "eA=="},
        )
        self.assertEqual(sandbox.fs.files["/workspace/logo.png"], b"x")

        await mcp.call_tool("delete_file", {"path": "remove-me.txt"})
        self.assertNotIn("/workspace/remove-me.txt", sandbox.fs.files)

    async def test_read_selected_without_selection_returns_a_notice(self):
        mcp = FastMCP("empty-selection-test")
        with tempfile.TemporaryDirectory() as temp_dir:
            register_file_tools(mcp, Path(temp_dir))
            result, _ = await mcp.call_tool("read_selected", {})

        self.assertIn("No files are selected", str(result))

    async def test_file_tools_use_agent_local_workspace_and_reject_traversal(self):
        mcp = FastMCP("local-file-test")
        with tempfile.TemporaryDirectory() as temp_dir:
            register_file_tools(
                mcp,
                Path(temp_dir),
                selected_files=["src/main.py"],
            )
            tool_definitions = await mcp.list_tools()
            check_tool = next(
                tool for tool in tool_definitions if tool.name == "run_check"
            )
            self.assertIn("report_progress", {
                tool.name for tool in tool_definitions
            })
            self.assertEqual(
                set(check_tool.inputSchema["properties"]["check"]["enum"]),
                {"python-compile", "python-unittest", "pytest"},
            )

            await mcp.call_tool(
                "write_file",
                {"path": "src/main.py", "content": "print('local')"},
            )
            await mcp.call_tool(
                "apply_patch",
                {
                    "path": "src/main.py",
                    "old_text": "print('local')",
                    "new_text": "print('patched')",
                },
            )
            self.assertEqual(
                (Path(temp_dir) / "src" / "main.py").read_text(encoding="utf-8"),
                "print('patched')",
            )
            ranged_read, _ = await mcp.call_tool(
                "read_file",
                {
                    "path": "src/main.py",
                    "start_line": 1,
                    "end_line": 1,
                },
            )
            self.assertIn("1: print('patched')", [entry.text for entry in ranged_read])
            search_result, _ = await mcp.call_tool(
                "search_files",
                {
                    "query": "patched",
                    "path": "src",
                    "file_pattern": "*.py",
                },
            )
            self.assertIn(
                "src/main.py:1: print('patched')",
                [entry.text for entry in search_result],
            )
            selected_result, _ = await mcp.call_tool("read_selected", {})
            self.assertIn("patched", str(selected_result))
            check_content, check_result = await mcp.call_tool(
                "run_check",
                {"check": "python-compile", "target": "src/main.py"},
            )
            self.assertTrue(check_content)
            self.assertIsNotNone(check_result)
            result, _content = await mcp.call_tool(
                "list_files",
                {"path": ".", "recursive": True},
            )
            self.assertIn("src/main.py", [entry.text for entry in result])
            with self.assertRaisesRegex(ToolError, "outside workspace"):
                await mcp.call_tool(
                    "write_file",
                    {"path": "../outside.txt", "content": "not allowed"},
                )

    async def test_local_restore_replaces_agent_workspace_from_supabase_manifest(self):
        storage = WorkspaceStorage(None)
        async def download_manifest(_agent_id, _checkpoint):
            return {"files": {"src/main.py": {"key": "stored"}}}

        async def read_verified(_path, _entry):
            return b"from supabase"

        storage._download_manifest = download_manifest
        storage._read_verified_bytes = read_verified
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "stale.txt").write_text("stale", encoding="utf-8")

            restored = await storage.restore_local(
                root,
                "agent-1",
                {"manifest_key": "agents/agent-1/latest.json"},
            )

            self.assertEqual(restored, ["src/main.py"])
            self.assertFalse((root / "stale.txt").exists())
            self.assertEqual(
                (root / "src" / "main.py").read_bytes(),
                b"from supabase",
            )

    async def test_local_preview_starts_on_loopback_and_can_stop(self):
        previews = LocalPreviewManager()
        with tempfile.TemporaryDirectory() as temp_dir:
            preview = await previews.start(
                "agent-1",
                temp_dir,
                [
                    sys.executable,
                    "-m",
                    "http.server",
                    "{port}",
                    "--bind",
                    "{host}",
                ],
            )

            self.assertTrue(preview["url"].startswith("http://127.0.0.1:"))
            self.assertTrue(await previews.stop("agent-1"))
            self.assertFalse(await previews.stop("agent-1"))

    async def test_remote_workspace_replaces_files_safely(self):
        filesystem = FakeRemoteFileSystem()
        workspace = RemoteWorkspace(SimpleNamespace(fs=filesystem))

        with self.assertRaises(ValueError):
            await workspace.replace_files({"../outside.txt": b"unsafe"})
        self.assertIn("/workspace/stale.txt", filesystem.files)

        await workspace.replace_files({
            "frontend/index.html": b"<h1>Preview</h1>",
            "logo.png": b"\x00\x01",
        })

        self.assertEqual(
            filesystem.files,
            {
                "/workspace/frontend/index.html": b"<h1>Preview</h1>",
                "/workspace/logo.png": b"\x00\x01",
            },
        )

    async def test_isolated_preview_uploads_workspace_before_launch(self):
        manager = AgentManager(None, None)
        manager._workspace_contents = AsyncMock(return_value={
            "backend/main.py": b"from fastapi import FastAPI\napp = FastAPI()",
            "backend/requirements.txt": b"fastapi\nuvicorn[standard]\n",
        })

        @asynccontextmanager
        async def fake_mcp_session(*_args, **_kwargs):
            yield object()

        manager._mcp_session = fake_mcp_session
        filesystem = FakeRemoteFileSystem()
        sandbox = SimpleNamespace(fs=filesystem)

        @asynccontextmanager
        async def fake_sandbox_context(_agent_id):
            yield sandbox, True

        launch = AsyncMock(return_value={
            "url": "https://sandbox.example.test",
            "port": 30000,
        })
        with (
            patch("agents.manager.get_project_sandbox", fake_sandbox_context),
            patch("agents.manager.start_sandbox_preview", launch),
        ):
            preview = await manager._start_isolated_preview(
                "agent-1",
                {},
                [
                    "/opt/render/project/src/.venv/bin/python3.13",
                    "-m",
                    "uvicorn",
                    "main:app",
                    "--port",
                    "{port}",
                ],
                install_command=None,
                cwd="/workspace/backend",
            )

        self.assertEqual(preview["runner"], "vercel")
        self.assertEqual(
            filesystem.files["/workspace/backend/main.py"],
            b"from fastapi import FastAPI\napp = FastAPI()",
        )
        self.assertIn(
            "/workspace/backend/requirements.txt",
            filesystem.files,
        )
        launch.assert_awaited_once_with(
            sandbox,
            [
                "python3",
                "-m",
                "uvicorn",
                "main:app",
                "--port",
                "{port}",
            ],
            cwd="/workspace/backend",
            install_command=[
                "python3",
                "-m",
                "pip",
                "install",
                "-r",
                "requirements.txt",
            ],
        )

    async def test_render_preview_uses_isolated_sandbox_runner(self):
        manager = AgentManager(None, None)
        project = {
            "id": "agent-1",
            "todos": [],
            "responses": {
                "messages": [],
                "task_outputs": {},
                "events": [],
                "selected_files": [],
                "workspace_snapshot": {"id": "checkpoint"},
                "preview": None,
            },
        }
        manager._get_project = lambda *_args: project
        manager._save_state = lambda *_args: None
        manager._restore_local_workspace = AsyncMock(return_value=[])
        isolated_start = AsyncMock(return_value={
            "url": "https://sandbox.example.test",
            "port": 30000,
            "runner": "vercel",
        })
        manager._start_isolated_preview = isolated_start

        with patch.dict("os.environ", {"RENDER": "true"}):
            with patch.object(
                manager.local_previews,
                "start",
                new_callable=AsyncMock,
            ) as local_start:
                preview = await manager._start_preview(
                    "agent-1",
                    "user@example.test",
                    ["npm", "run", "dev", "--", "--port", "{port}"],
                    cwd="/workspace/frontend",
                )

        self.assertEqual(preview["runner"], "vercel")
        isolated_start.assert_awaited_once()
        local_start.assert_not_awaited()

    async def test_render_preview_reuses_saved_sandbox_url(self):
        manager = AgentManager(None, None)
        preview = {
            "url": "https://sandbox.example.test",
            "port": 30000,
            "runner": "vercel",
        }
        project = {
            "id": "agent-1",
            "todos": [],
            "responses": {
                "messages": [],
                "task_outputs": {},
                "events": [],
                "selected_files": [],
                "workspace_snapshot": {"id": "checkpoint"},
                "preview": preview,
            },
        }
        manager._get_project = lambda *_args: project

        with patch.dict("os.environ", {"RENDER": "true"}):
            result = await manager.ensure_preview("agent-1", "user@example.test")

        self.assertEqual(result, preview)

    def test_preview_redirect_requires_owned_isolated_preview(self):
        manager = AgentManager(None, None)
        project = {
            "responses": {
                "preview": {
                    "url": "/preview/agent-1",
                    "sandbox_url": "https://sandbox.example.test",
                    "runner": "vercel",
                },
            },
        }
        def get_project(agent_id, email):
            if agent_id != "agent-1" or email != "user@example.test":
                raise HTTPException(status_code=404, detail="Agent not found")
            return project

        manager._get_project = get_project

        self.assertEqual(
            manager.get_preview_redirect_url("agent-1", "user@example.test"),
            "https://sandbox.example.test",
        )

        project["responses"]["preview"]["sandbox_url"] = "http://127.0.0.1:8000"
        with self.assertRaises(HTTPException) as error:
            manager.get_preview_redirect_url("agent-1", "user@example.test")
        self.assertEqual(error.exception.status_code, 404)
        with self.assertRaises(HTTPException) as error:
            manager.get_preview_redirect_url("agent-1", "other@example.test")
        self.assertEqual(error.exception.status_code, 404)

    async def test_local_preview_supports_selector_event_loop(self):
        async def run_preview():
            previews = LocalPreviewManager()
            with tempfile.TemporaryDirectory() as temp_dir:
                preview = await previews.start(
                    "agent-selector-loop",
                    temp_dir,
                    [
                        sys.executable,
                        "-m",
                        "http.server",
                        "{port}",
                        "--bind",
                        "{host}",
                    ],
                )
                self.assertTrue(preview["url"].startswith("http://127.0.0.1:"))
                self.assertTrue(await previews.stop("agent-selector-loop"))

        def run_in_selector_loop():
            loop = asyncio.SelectorEventLoop()
            try:
                loop.run_until_complete(run_preview())
            finally:
                loop.close()

        await asyncio.to_thread(run_in_selector_loop)

    async def test_preview_tool_lifecycle_can_stop_and_restart(self):
        mcp = FastMCP("preview-test")
        sandbox = FakeSandbox()
        state = {"preview": None, "stop_requested": False}
        register_preview_tools(mcp, sandbox, state)

        await mcp.call_tool(
            "start_preview",
            {"command": ["npm", "run", "dev", "--", "--port", "{port}"]},
        )
        preview = state["preview"]
        self.assertEqual(state["preview"], preview)
        self.assertFalse(state["stop_requested"])

        await mcp.call_tool("stop_preview", {})
        self.assertIsNone(state["preview"])
        self.assertTrue(state["stop_requested"])
        self.assertEqual(sandbox.ports, [])

        await mcp.call_tool(
            "start_preview",
            {"command": ["npm", "run", "dev", "--", "--port", "{port}"]},
        )
        self.assertIsNotNone(state["preview"])
        self.assertFalse(state["stop_requested"])

    async def test_preview_tool_cleans_up_command_when_route_is_missing(self):
        class SandboxWithoutRoutes(FakeSandbox):
            async def update(self, ports):
                self.ports = ports
                self.routes = []

        sandbox = SandboxWithoutRoutes()
        with self.assertRaisesRegex(
            RuntimeError,
            "Vercel did not provide a URL",
        ):
            await start_sandbox_preview(
                sandbox,
                ["python", "-m", "http.server", "{port}"],
            )

        self.assertEqual(sandbox.ports, [])
        self.assertEqual(sandbox.commands["command-1"].returncode, 0)

    async def test_isolated_preview_stop_closes_port_and_sandbox(self):
        manager = AgentManager(None, None)
        sandbox = SimpleNamespace(stop=AsyncMock())

        @asynccontextmanager
        async def fake_sandbox_context(_agent_id):
            yield sandbox, False

        preview = {"command_id": "command-1"}
        with (
            patch("agents.manager.get_project_sandbox", fake_sandbox_context),
            patch(
                "agents.manager.stop_sandbox_preview",
                new_callable=AsyncMock,
            ) as stop_command,
        ):
            await manager._stop_isolated_preview("agent-1", preview)

        stop_command.assert_awaited_once_with(sandbox, preview)
        sandbox.stop.assert_awaited_once()

    async def test_binary_file_tool_triggers_workspace_checkpoint(self):
        completions = FakeCompletions()
        llm_client = SimpleNamespace(
            chat=SimpleNamespace(completions=completions),
        )
        async def create_completion(**kwargs):
            kwargs.pop("on_retry", None)
            return await llm_client.chat.completions.create(**kwargs)

        manager = AgentManager(None, SimpleNamespace(
            create_completion=create_completion,
            model="test-model",
        ))
        checkpoints = []
        tool_events = []

        async def emit_event(event):
            tool_events.append(event)

        async def record_response(_content):
            return None

        async def checkpoint_workspace():
            checkpoints.append(True)
            return [], "checkpoint-id"

        async def call_tool(name, arguments):
            self.assertEqual(name, "write_file_bytes")
            self.assertEqual(arguments["path"], "logo.png")
            return SimpleNamespace(
                isError=False,
                structuredContent={"result": "File restored: logo.png"},
                content=[],
            )

        result = await manager._execute_task(
            SimpleNamespace(call_tool=call_tool),
            [],
            {"id": "task-1", "title": "Restore asset", "instructions": "Restore it"},
            "Restore the image",
            "medium",
            [],
            [],
            emit_event,
            record_response,
            checkpoint_workspace,
        )

        self.assertEqual(result, "Restored the image.")
        self.assertEqual(checkpoints, [True])
        self.assertEqual(
            [event["status"] for event in tool_events if event["type"] == "tool_activity"],
            ["running", "completed"],
        )

    async def test_agent_can_recover_from_a_rejected_tool_argument(self):
        class ErrorThenAnswer:
            def __init__(self):
                self.calls = 0

            async def create(self, **_kwargs):
                self.calls += 1
                if self.calls == 1:
                    call = SimpleNamespace(
                        index=0,
                        id="call-invalid-check",
                        function=SimpleNamespace(
                            name="run_check",
                            arguments='{"check":"python-test"}',
                        ),
                    )
                    delta = SimpleNamespace(content=None, tool_calls=[call])
                else:
                    delta = SimpleNamespace(
                        content="Corrected the check and finished.",
                        tool_calls=[],
                    )
                return FakeStream([SimpleNamespace(choices=[
                    SimpleNamespace(delta=delta),
                ])])

        completions = ErrorThenAnswer()
        client = SimpleNamespace(chat=SimpleNamespace(completions=completions))

        async def create_completion(**kwargs):
            kwargs.pop("on_retry", None)
            return await client.chat.completions.create(**kwargs)

        manager = AgentManager(None, SimpleNamespace(
            create_completion=create_completion,
            model="test-model",
        ))
        events = []
        tool_messages = []

        async def emit_event(event):
            events.append(event)

        async def record_response(content):
            tool_messages.append(content)

        async def call_tool(name, arguments):
            self.assertEqual(name, "run_check")
            self.assertEqual(arguments["check"], "python-test")
            return SimpleNamespace(
                isError=True,
                structuredContent=None,
                content=[SimpleNamespace(
                    text="check must be one of: python-compile, python-unittest, pytest",
                )],
            )

        output = await manager._execute_task(
            SimpleNamespace(call_tool=call_tool),
            [SimpleNamespace(
                name="run_check",
                description="Run supported checks",
                inputSchema={"type": "object"},
            )],
            {"id": "task-2", "title": "Run checks", "instructions": "Verify changes"},
            "Build the feature",
            "medium",
            [],
            [],
            emit_event,
            record_response,
            lambda: None,
        )

        self.assertEqual(output, "Corrected the check and finished.")
        self.assertEqual(completions.calls, 2)
        self.assertEqual(tool_messages, [output])
        self.assertEqual(
            [event["status"] for event in events if event["type"] == "tool_activity"],
            ["running", "error"],
        )

    @patch("llm.llm.AsyncOpenAI")
    def test_llm_requests_round_robin_between_configured_keys(self, create_client):
        create_client.side_effect = ["client-one", "client-two", "client-three"]
        with patch.dict(
            os.environ,
            {
                "base_url": "https://llm.example.test/v1",
                "LLM_MODEL": "same-model",
                "api_key": "first-key",
                "api_key1": "legacy-key",
                "api_key2": "second-key",
            },
            clear=True,
        ):
            llm = LLMClient()

        self.assertEqual(
            [
                llm.next_client(),
                llm.next_client(),
                llm.next_client(),
                llm.next_client(),
            ],
            ["client-one", "client-two", "client-three", "client-one"],
        )
        self.assertEqual(create_client.call_count, 3)

    async def test_llm_completions_rotate_keys_between_requests(self):
        class FakeCompletion:
            def __init__(self, value):
                self.value = value

            async def create(self, **_kwargs):
                return self.value

        clients = [
            SimpleNamespace(chat=SimpleNamespace(
                completions=FakeCompletion("first"),
            )),
            SimpleNamespace(chat=SimpleNamespace(
                completions=FakeCompletion("second"),
            )),
        ]
        with (
            patch("llm.llm.AsyncOpenAI", side_effect=clients),
            patch.dict(
                os.environ,
                {
                    "base_url": "https://llm.example.test/v1",
                    "LLM_MODEL": "same-model",
                    "api_key": "first-key",
                    "api_key2": "second-key",
                },
                clear=True,
            ),
        ):
            llm = LLMClient()

        results = [
            await llm.create_completion(),
            await llm.create_completion(),
            await llm.create_completion(),
        ]

        self.assertEqual(results, ["first", "second", "first"])

    async def test_llm_fails_over_on_temporary_rate_limit(self):
        response = SimpleNamespace(
            status_code=429,
            headers={},
            request=SimpleNamespace(headers={}),
            history=[],
            next_request=None,
        )
        rate_limit = RateLimitError(
            "temporary rate limit",
            response=response,
            body={"error": {
                "code": "rate_limit_exceeded",
                "message": "Requests per minute limit reached",
            }},
        )

        class FakeCompletion:
            def __init__(self, result=None, error=None):
                self.result = result
                self.error = error
                self.calls = 0

            async def create(self, **_kwargs):
                self.calls += 1
                if self.error:
                    raise self.error
                return self.result

        first = FakeCompletion(error=rate_limit)
        second = FakeCompletion(result="success")
        clients = [
            SimpleNamespace(chat=SimpleNamespace(completions=first)),
            SimpleNamespace(chat=SimpleNamespace(completions=second)),
        ]
        with (
            patch("llm.llm.AsyncOpenAI", side_effect=clients),
            patch.dict(
                os.environ,
                {
                    "base_url": "https://llm.example.test/v1",
                    "LLM_MODEL": "same-model",
                    "api_key": "first-key",
                    "api_key2": "second-key",
                },
                clear=True,
            ),
        ):
            llm = LLMClient()

        retries = []

        async def record_retry(attempt, total):
            retries.append((attempt, total))

        result = await llm.create_completion(on_retry=record_retry)
        next_result = await llm.create_completion()

        self.assertEqual(result, "success")
        self.assertEqual(next_result, "success")
        self.assertEqual(first.calls, 1)
        self.assertEqual(second.calls, 2)
        self.assertEqual(retries, [(1, 2)])

    async def test_llm_reports_dns_resolution_errors_clearly(self):
        class FakeCompletion:
            async def create(self, **_kwargs):
                try:
                    raise OSError("[Errno 11001] getaddrinfo failed")
                except OSError as cause:
                    raise APIConnectionError(
                        message="Connection error.",
                        request=httpx.Request(
                            "POST",
                            "https://llm.example.test/v1/chat/completions",
                        ),
                    ) from cause

        client = SimpleNamespace(
            chat=SimpleNamespace(completions=FakeCompletion())
        )
        with (
            patch("llm.llm.AsyncOpenAI", return_value=client),
            patch.dict(
                os.environ,
                {
                    "base_url": "https://llm.example.test/v1",
                    "LLM_MODEL": "same-model",
                },
                clear=True,
            ),
        ):
            llm = LLMClient()

        with self.assertRaisesRegex(APIConnectionError, "DNS could not resolve"):
            await llm.create_completion()

    async def test_llm_does_not_rotate_keys_to_bypass_exhausted_quota(self):
        response = SimpleNamespace(
            status_code=429,
            headers={},
            request=SimpleNamespace(headers={}),
            history=[],
            next_request=None,
        )
        quota_error = RateLimitError(
            "quota exhausted",
            response=response,
            body={"error": {
                "code": "insufficient_quota",
                "message": "You exceeded your current quota",
            }},
        )

        class FakeCompletion:
            def __init__(self, error=None):
                self.error = error
                self.calls = 0

            async def create(self, **_kwargs):
                self.calls += 1
                if self.error:
                    raise self.error
                return "should not be called"

        first = FakeCompletion(error=quota_error)
        second = FakeCompletion()
        clients = [
            SimpleNamespace(chat=SimpleNamespace(completions=first)),
            SimpleNamespace(chat=SimpleNamespace(completions=second)),
        ]
        with (
            patch("llm.llm.AsyncOpenAI", side_effect=clients),
            patch.dict(
                os.environ,
                {
                    "base_url": "https://llm.example.test/v1",
                    "LLM_MODEL": "same-model",
                    "api_key": "first-key",
                    "api_key2": "second-key",
                },
                clear=True,
            ),
        ):
            llm = LLMClient()

        with self.assertRaises(RateLimitError):
            await llm.create_completion()
        self.assertEqual(first.calls, 1)
        self.assertEqual(second.calls, 0)

    async def test_stop_run_cancels_active_execution_and_marks_tasks(self):
        manager = AgentManager(None, None)
        project = {
            "id": "agent-1",
            "title": "Agent",
            "todos": [{
                "id": "task-1",
                "title": "Build feature",
                "instructions": "Implement the feature",
                "status": "active",
            }],
            "responses": None,
        }
        manager._get_project = lambda _agent_id, _email: project

        def save_state(_agent_id, _email, todos, responses):
            project["todos"] = todos
            project["responses"] = responses

        manager._save_state = save_state

        async def wait_forever(*_args):
            await asyncio.Event().wait()

        manager._run_prompt = wait_forever
        emitted = []

        async def emit_event(event):
            emitted.append(event)

        run = asyncio.create_task(
            manager.run_prompt(
                "agent-1",
                "user@example.test",
                "Build a feature",
                "medium",
                on_event=emit_event,
            )
        )
        await asyncio.sleep(0)
        state = await manager.get_state("agent-1", "user@example.test")
        self.assertTrue(state["running"])
        with self.assertRaisesRegex(
            AgentWorkflowError,
            "already running for this agent",
        ):
            await manager.run_prompt(
                "agent-1",
                "user@example.test",
                "A second prompt",
                "medium",
            )

        self.assertEqual(
            await manager.stop_run("agent-1", "user@example.test"),
            {"stopping": True},
        )
        result = await asyncio.wait_for(run, timeout=1)

        self.assertEqual(result, {"stopped": True})
        self.assertEqual(project["todos"][0]["status"], "cancelled")
        self.assertEqual(emitted[0]["type"], "stopped")
        self.assertEqual(emitted[0]["todos"][0]["status"], "cancelled")
        self.assertEqual(emitted[0]["messages"][-1]["content"], "Stopped by user")
        self.assertFalse(manager._is_agent_running("agent-1"))


class WorkspaceLruTests(unittest.IsolatedAsyncioTestCase):
    """Local workspaces are an LRU cache capped at MAX_LOCAL_WORKSPACES."""

    @staticmethod
    def _remaining(temp_dir):
        workspaces = Path(temp_dir) / "workspaces"
        return sorted(
            entry.name for entry in workspaces.iterdir() if entry.is_dir()
        )

    def test_sixth_workspace_evicts_the_least_recently_used(self):
        manager = AgentManager(None, None)
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("agents.manager.WORKSPACES_DIR", Path(temp_dir) / "workspaces"):
                for index in range(5):
                    workspace = manager._workspace_path(f"agent-{index}")
                    (workspace / "file.txt").write_text("data", encoding="utf-8")
                    stamp = 2000 + index
                    os.utime(workspace, (stamp, stamp))
                manager._workspace_path("agent-five")

                self.assertEqual(
                    self._remaining(temp_dir),
                    [
                        "agent-1",
                        "agent-2",
                        "agent-3",
                        "agent-4",
                        "agent-five",
                    ],
                )

    async def test_running_agents_are_never_evicted(self):
        manager = AgentManager(None, None)
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("agents.manager.WORKSPACES_DIR", Path(temp_dir) / "workspaces"):
                for index in range(5):
                    workspace = manager._workspace_path(f"agent-{index}")
                    (workspace / "file.txt").write_text("data", encoding="utf-8")
                    stamp = 2000 + index
                    os.utime(workspace, (stamp, stamp))
                # The oldest workspace belongs to an agent that is running.
                manager._active_runs["agent-0"] = asyncio.current_task()
                manager._workspace_path("agent-five")

                self.assertEqual(
                    self._remaining(temp_dir),
                    [
                        "agent-0",
                        "agent-2",
                        "agent-3",
                        "agent-4",
                        "agent-five",
                    ],
                )

    def test_prune_local_workspaces_evicts_owned_beyond_the_limit(self):
        manager = AgentManager(None, None)
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("agents.manager.WORKSPACES_DIR", Path(temp_dir) / "workspaces"):
                names = ("mine-a", "mine-b", "mine-c", "theirs-a")
                for index, name in enumerate(names):
                    workspace = manager._workspace_path(name)
                    (workspace / "file.txt").write_text("data", encoding="utf-8")
                    stamp = 2000 + index
                    os.utime(workspace, (stamp, stamp))
                manager._owned_agent_ids = lambda _email: {
                    "mine-a",
                    "mine-b",
                    "mine-c",
                }
                result = manager.prune_local_workspaces(
                    "user@example.test",
                    max_workspaces=1,
 )

                self.assertEqual(result["evicted"], ["mine-a", "mine-b"])
                self.assertEqual(result["remaining"], 1)
                self.assertEqual(result["max_local"], 1)
                # Other users' workspaces are never touched.
                self.assertIn("theirs-a", self._remaining(temp_dir))
                self.assertIn("mine-c", self._remaining(temp_dir))

    def test_list_local_workspaces_reports_owned_entries(self):
        manager = AgentManager(None, None)
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("agents.manager.WORKSPACES_DIR", Path(temp_dir) / "workspaces"):
                for name in ("mine-a", "theirs-a"):
                    workspace = manager._workspace_path(name)
                    (workspace / "file.txt").write_text("data", encoding="utf-8")
                manager._owned_agent_ids = lambda _email: {"mine-a"}
                manager._protected_workspace_agents = lambda: {"mine-a"}

                result = manager.list_local_workspaces("user@example.test")

                self.assertEqual(
                    result["max_local"],
                    agents_manager_module.MAX_LOCAL_WORKSPACES,
                )
                self.assertEqual(len(result["workspaces"]), 1)
                entry = result["workspaces"][0]
                self.assertEqual(entry["agent_id"], "mine-a")
                self.assertEqual(entry["bytes"], 4)
                self.assertTrue(entry["protected"])
                self.assertTrue(entry["last_used"])


if __name__ == "__main__":
    unittest.main()
