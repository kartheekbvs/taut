"""Tests for downloading an agent's saved workspace as a ZIP archive.

The feature packs every file of the latest workspace snapshot into a
single archive: WorkspaceStorage.read_all_files fetches and verifies the
snapshot files, AgentManager.download_workspace_zip builds the archive
(in a worker thread so compression never blocks the event loop), and the
/api/agents/{agent_id}/files.zip route streams it back with a download
filename.
"""

import io
import unittest
import zipfile
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException

from agents.manager import AgentManager, AgentWorkflowError
from agents.storage import WorkspaceStorage, WorkspaceStorageError
from app import server as server_module


AGENT_ID = "agent-zip-1"
EMAIL = "user@example.test"


def _project(responses):
    return {
        "id": AGENT_ID,
        "title": "Agent",
        "todos": [],
        "responses": responses,
    }


def _responses(snapshot):
    return {
        "messages": [],
        "task_outputs": {},
        "events": [],
        "selected_files": [],
        "plugins": [],
        "workspace_snapshot": snapshot,
        "preview": None,
    }


def _zip_members(archive):
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        self_check = zf.testzip()
        assert self_check is None, f"corrupt member: {self_check}"
        return {name: zf.read(name) for name in zf.namelist()}


class StubWorkspaceStorage:
    """WorkspaceStorage fake whose read_all_files is fully controlled."""

    def __init__(self, files=None, error=None):
        self.files = dict(files or {})
        self.error = error
        self.calls = []

    async def read_all_files(self, agent_id, checkpoint):
        self.calls.append((agent_id, checkpoint))
        if self.error:
            raise self.error
        return dict(self.files)


class ReadAllFilesTests(unittest.IsolatedAsyncioTestCase):
    async def test_reads_every_file_from_the_manifest(self):
        storage = WorkspaceStorage(None)
        manifest = {
            "version": 1,
            "agent_id": AGENT_ID,
            "files": {
                "index.html": {"object_key": "a", "sha256": "x"},
                "src/app.js": {"object_key": "b", "sha256": "y"},
            },
        }
        contents = {"a": b"<h1>Hi</h1>", "b": b"console.log(1)"}

        async def fake_manifest(_agent_id, _checkpoint):
            return manifest

        async def fake_read(_path, entry):
            return contents[entry["object_key"]]

        storage._download_manifest = fake_manifest
        storage._read_verified_bytes = fake_read

        files = await storage.read_all_files(
            AGENT_ID,
            {"manifest_key": f"agents/{AGENT_ID}/latest.json"},
        )

        self.assertEqual(
            files,
            {"index.html": b"<h1>Hi</h1>", "src/app.js": b"console.log(1)"},
        )

    async def test_returns_nothing_without_a_snapshot(self):
        storage = WorkspaceStorage(None)
        self.assertEqual(await storage.read_all_files(AGENT_ID, None), {})


class DownloadWorkspaceZipTests(unittest.IsolatedAsyncioTestCase):
    def _make_manager(self, project, storage):
        manager = AgentManager(None, None)
        manager._get_project = lambda *_args: project
        manager.workspace_storage = storage
        return manager

    async def test_zips_all_workspace_files(self):
        storage = StubWorkspaceStorage({
            "index.html": b"<h1>Hi</h1>",
            "src/app.js": b"console.log(1)",
        })
        manager = self._make_manager(
            _project(_responses({"id": "checkpoint-1", "manifest_key": "k"})),
            storage,
        )

        archive, filename = await manager.download_workspace_zip(AGENT_ID, EMAIL)

        self.assertEqual(filename, f"{AGENT_ID}-workspace.zip")
        self.assertTrue(archive.startswith(b"PK"))
        self.assertEqual(
            _zip_members(archive),
            {"index.html": b"<h1>Hi</h1>", "src/app.js": b"console.log(1)"},
        )
        self.assertEqual(
            storage.calls,
            [(AGENT_ID, {"id": "checkpoint-1", "manifest_key": "k"})],
        )

    async def test_missing_snapshot_is_a_404(self):
        manager = self._make_manager(_project(None), StubWorkspaceStorage())

        with self.assertRaises(HTTPException) as ctx:
            await manager.download_workspace_zip(AGENT_ID, EMAIL)

        self.assertEqual(ctx.exception.status_code, 404)

    async def test_empty_snapshot_is_a_404(self):
        manager = self._make_manager(
            _project(_responses({"id": "checkpoint-1"})),
            StubWorkspaceStorage(files={}),
        )

        with self.assertRaises(HTTPException) as ctx:
            await manager.download_workspace_zip(AGENT_ID, EMAIL)

        self.assertEqual(ctx.exception.status_code, 404)

    async def test_storage_failure_maps_to_workflow_error(self):
        manager = self._make_manager(
            _project(_responses({"id": "checkpoint-1"})),
            StubWorkspaceStorage(error=WorkspaceStorageError("403 blocked")),
        )

        with self.assertRaises(AgentWorkflowError):
            await manager.download_workspace_zip(AGENT_ID, EMAIL)

    async def test_zip_name_is_sanitized(self):
        storage = StubWorkspaceStorage({"a.txt": b"a"})
        manager = self._make_manager(_project(_responses({"id": "cp"})), storage)

        archive, filename = await manager.download_workspace_zip(
            "weird id/../x",
            EMAIL,
        )

        self.assertEqual(filename, "weird-id-..-x-workspace.zip")
        self.assertEqual(_zip_members(archive), {"a.txt": b"a"})


def _fake_request(session=None):
    return SimpleNamespace(session=session if session is not None else {})


class StubManager:
    def __init__(self, payload=None, error=None):
        self.payload = payload
        self.error = error
        self.calls = []

    async def download_workspace_zip(self, agent_id, email):
        self.calls.append((agent_id, email))
        if self.error:
            raise self.error
        return self.payload


class WorkspaceZipRouteTests(unittest.IsolatedAsyncioTestCase):
    async def test_requires_authentication(self):
        with self.assertRaises(HTTPException) as ctx:
            await server_module.download_agent_workspace_zip(
                AGENT_ID,
                _fake_request(),
            )
        self.assertEqual(ctx.exception.status_code, 401)

    async def test_returns_the_zip_attachment(self):
        payload = (b"PK\x03\x04fake-archive", f"{AGENT_ID}-workspace.zip")
        stub = StubManager(payload=payload)
        with patch.object(server_module, "agent_manager", stub):
            response = await server_module.download_agent_workspace_zip(
                AGENT_ID,
                _fake_request({"email": EMAIL}),
            )

        self.assertEqual(stub.calls, [(AGENT_ID, EMAIL)])
        self.assertEqual(response.body, b"PK\x03\x04fake-archive")
        self.assertEqual(response.media_type, "application/zip")
        self.assertEqual(
            response.headers["content-disposition"],
            f'attachment; filename="{AGENT_ID}-workspace.zip"',
        )
        self.assertEqual(response.headers["content-length"], "16")

    async def test_maps_workflow_errors_to_502(self):
        stub = StubManager(error=AgentWorkflowError("Supabase is blocked"))
        with patch.object(server_module, "agent_manager", stub):
            with self.assertRaises(HTTPException) as ctx:
                await server_module.download_agent_workspace_zip(
                    AGENT_ID,
                    _fake_request({"email": EMAIL}),
                )
        self.assertEqual(ctx.exception.status_code, 502)

    async def test_passes_missing_workspace_through_as_404(self):
        stub = StubManager(error=HTTPException(status_code=404, detail="gone"))
        with patch.object(server_module, "agent_manager", stub):
            with self.assertRaises(HTTPException) as ctx:
                await server_module.download_agent_workspace_zip(
                    AGENT_ID,
                    _fake_request({"email": EMAIL}),
                )
        self.assertEqual(ctx.exception.status_code, 404)


if __name__ == "__main__":
    unittest.main()
