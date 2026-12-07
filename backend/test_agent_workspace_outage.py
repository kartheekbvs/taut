"""Opening and checkpointing agents must survive a Supabase outage.

The WAF in front of Supabase Storage can reject both uploads and manifest
downloads with a Cloudflare 403 block page. The run loop already degrades
(see _checkpoint_workspace_safe); these tests cover the remaining surfaces:
opening an agent (GET /state), the Save-checkpoint button, and the state
of a running agent. None of them may raise or stop the loop.
"""

import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agents.manager import AgentManager
from agents.storage import WorkspaceStorageError


AGENT_ID = "agent-outage"
EMAIL = "user@example.test"
BLOCKED = "Supabase upload failed for 'agents/agent-outage/objects/x': 403 blocked"


class BlockedDownloadStorage:
    """WorkspaceStorage fake whose manifest downloads always fail."""

    async def list_files(self, agent_id, checkpoint):
        raise WorkspaceStorageError(
            "Supabase download failed for "
            f"'agents/{agent_id}/latest.json': 403 blocked"
        )


class WorkspaceOutageTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._temp_dir.cleanup)
        self._workspaces_patch = patch(
            "agents.manager.WORKSPACES_DIR",
            Path(self._temp_dir.name) / "workspaces",
        )
        self._workspaces_patch.start()
        self.addCleanup(self._workspaces_patch.stop)

    def _make_manager(self, project):
        manager = AgentManager(None, None)
        manager._get_project = lambda *_args: project

        def fake_save(_agent_id, _email, _todos, responses):
            project["responses"] = responses

        manager._save_state = fake_save
        return manager

    def _fake_session(self, manager):
        @asynccontextmanager
        async def fake_session(*_args, **_kwargs):
            yield object()

        manager._mcp_session = fake_session

    async def test_safe_checkpoint_success_keeps_return_order(self):
        # Regression: the success path used to return (checkpoint, files)
        # while callers unpacked (files, checkpoint), so every successful
        # checkpoint swapped the two values and broke the UI file list.
        manager = self._make_manager({"id": AGENT_ID, "responses": None})

        async def good_checkpoint(*_args, **_kwargs):
            return {"id": "checkpoint"}, ["index.html"]

        manager._checkpoint_workspace = good_checkpoint

        files, checkpoint = await manager._checkpoint_workspace_safe(
            object(),
            AGENT_ID,
            EMAIL,
            [],
            {"workspace_snapshot": None},
        )

        self.assertEqual(files, ["index.html"])
        self.assertEqual(checkpoint, {"id": "checkpoint"})

    async def test_open_agent_survives_blocked_upload(self):
        # The reported openAgent failure: a fresh workspace whose first
        # checkpoint upload is blocked used to 502 GET /state and stop the
        # frontend agent loop.
        project = {"id": AGENT_ID, "title": "Agent", "todos": [], "responses": None}
        manager = self._make_manager(project)
        workspace = manager._workspace_path(AGENT_ID)
        (workspace / "unsaved.txt").write_text("work", encoding="utf-8")
        self._fake_session(manager)

        async def blocked_checkpoint(*_args, **_kwargs):
            raise WorkspaceStorageError(BLOCKED)

        async def local_files(*_args):
            return ["unsaved.txt"]

        manager._checkpoint_workspace = blocked_checkpoint
        manager._list_workspace = local_files

        state = await manager._get_state(AGENT_ID, EMAIL)

        # No exception; the open degrades to the local file listing.
        self.assertEqual(state["files"], ["unsaved.txt"])
        self.assertIsNone(state["workspace_snapshot"])
        # The workspace stays on disk so the next checkpoint retries.
        self.assertTrue(workspace.exists())

    async def test_open_agent_survives_blocked_manifest_download(self):
        project = {
            "id": AGENT_ID,
            "title": "Agent",
            "todos": [],
            "responses": {
                "messages": [],
                "task_outputs": {},
                "events": [],
                "selected_files": [],
                "plugins": [],
                "workspace_snapshot": {"id": "previous-checkpoint"},
                "preview": None,
            },
        }
        manager = self._make_manager(project)
        manager.workspace_storage = BlockedDownloadStorage()

        state = await manager._get_state(AGENT_ID, EMAIL)

        self.assertEqual(state["files"], [])
        self.assertEqual(
            state["workspace_snapshot"],
            {"id": "previous-checkpoint"},
        )

    async def test_running_agent_state_survives_blocked_manifest_download(self):
        project = {
            "id": AGENT_ID,
            "title": "Agent",
            "todos": [],
            "responses": {
                "messages": [],
                "task_outputs": {},
                "events": [],
                "selected_files": [],
                "plugins": [],
                "workspace_snapshot": {"id": "previous-checkpoint"},
                "preview": None,
            },
        }
        manager = self._make_manager(project)
        manager.workspace_storage = BlockedDownloadStorage()
        manager._active_runs[AGENT_ID] = SimpleNamespace(done=lambda: False)

        state = await manager.get_state(AGENT_ID, EMAIL)

        self.assertEqual(state["files"], [])
        self.assertEqual(
            state["workspace_snapshot"],
            {"id": "previous-checkpoint"},
        )
        self.assertTrue(state["running"])

    async def test_save_checkpoint_button_survives_blocked_upload(self):
        project = {"id": AGENT_ID, "title": "Agent", "todos": [], "responses": None}
        manager = self._make_manager(project)
        workspace = manager._workspace_path(AGENT_ID)
        (workspace / "unsaved.txt").write_text("work", encoding="utf-8")
        self._fake_session(manager)

        async def blocked_checkpoint(*_args, **_kwargs):
            raise WorkspaceStorageError(BLOCKED)

        async def local_files(*_args):
            return ["unsaved.txt"]

        manager._checkpoint_workspace = blocked_checkpoint
        manager._list_workspace = local_files

        result = await manager._create_checkpoint(AGENT_ID, EMAIL)

        self.assertFalse(result["persisted"])
        self.assertIsNone(result["checkpoint"])
        self.assertEqual(result["files"], ["unsaved.txt"])
        # The workspace is kept so the next checkpoint retries the upload.
        self.assertTrue(workspace.exists())


if __name__ == "__main__":
    unittest.main()
