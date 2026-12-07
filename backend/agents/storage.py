import asyncio
import base64
import hashlib
import json
import os
import posixpath
from pathlib import Path
from uuid import uuid4

from storage3.exceptions import StorageException
from taut_mcp.server.tools.files import resolve_path


PREFERRED_BUCKETS = ("eai-workspaces", "taut-agent-workspaces")
CREATE_BUCKET = "taut-agent-workspaces"


class WorkspaceStorageError(RuntimeError):
    pass


class WorkspaceStorage:
    def __init__(self, db):
        self.db = db
        self._bucket_name = None

    def _ensure_bucket(self):
        if self._bucket_name:
            return self._bucket_name

        try:
            buckets = self.db.storage.list_buckets()
        except StorageException as exc:
            raise WorkspaceStorageError(
                f"Could not list Supabase Storage buckets: {exc}"
            ) from exc
        by_name = {bucket.name: bucket for bucket in buckets}
        for name in PREFERRED_BUCKETS:
            bucket = by_name.get(name)
            if bucket is not None and not bucket.public:
                self._bucket_name = name
                return name

        bucket = by_name.get(CREATE_BUCKET)
        if bucket is not None:
            if bucket.public:
                raise WorkspaceStorageError(
                    f"Supabase bucket '{CREATE_BUCKET}' must be private"
                )
            self._bucket_name = CREATE_BUCKET
            return CREATE_BUCKET

        try:
            self.db.storage.create_bucket(
                id=CREATE_BUCKET,
                name=CREATE_BUCKET,
                options={"public": False},
            )
        except StorageException as exc:
            raise WorkspaceStorageError(
                f"Could not create private Supabase bucket '{CREATE_BUCKET}': {exc}"
            ) from exc
        self._bucket_name = CREATE_BUCKET
        return CREATE_BUCKET

    def _upload(self, key: str, content: bytes, content_type: str):
        try:
            bucket = self.db.storage.from_(self._ensure_bucket())
            bucket.upload(
                key,
                content,
                {
                    "upsert": "true",
                    "content-type": content_type,
                },
            )
        except StorageException as exc:
            raise WorkspaceStorageError(f"Supabase upload failed for '{key}': {exc}") from exc

    def _download(self, key: str):
        try:
            bucket = self.db.storage.from_(self._ensure_bucket())
            return bucket.download(key)
        except StorageException as exc:
            raise WorkspaceStorageError(
                f"Supabase download failed for '{key}': {exc}"
            ) from exc

    async def create_checkpoint(
        self,
        agent_id: str,
        files: dict[str, bytes | str],
        previous_checkpoint: dict | None,
    ):
        prefix = f"agents/{agent_id}/"
        previous_files = {}
        if previous_checkpoint:
            manifest = await self._download_manifest(agent_id, previous_checkpoint)
            previous_files = manifest["files"]

        checkpoint_id = str(uuid4())
        current_files = {}

        for path, content in files.items():
            self._validate_file_path(path)
            if isinstance(content, str):
                encoded = content.encode("utf-8")
            elif isinstance(content, bytes):
                encoded = content
            else:
                raise WorkspaceStorageError(f"Workspace file '{path}' has invalid data")
            digest = hashlib.sha256(encoded).hexdigest()
            prior = previous_files.get(path)
            if prior and prior.get("sha256") == digest:
                object_key = prior["object_key"]
            else:
                object_key = f"{prefix}objects/{digest}"
                await asyncio.to_thread(
                    self._upload,
                    object_key,
                    encoded,
                    "application/octet-stream",
                )

            current_files[path] = {
                "object_key": object_key,
                "sha256": digest,
                "size": len(encoded),
            }

        manifest_key = f"{prefix}checkpoints/{checkpoint_id}.json"
        latest_manifest_key = f"{prefix}latest.json"
        manifest = {
            "version": 1,
            "agent_id": agent_id,
            "checkpoint_id": checkpoint_id,
            "files": current_files,
        }
        await asyncio.to_thread(
            self._upload,
            manifest_key,
            json.dumps(manifest, ensure_ascii=False).encode("utf-8"),
            "application/json",
        )
        await asyncio.to_thread(
            self._upload,
            latest_manifest_key,
            json.dumps(manifest, ensure_ascii=False).encode("utf-8"),
            "application/json",
        )
        return {
            "id": checkpoint_id,
            "manifest_key": latest_manifest_key,
            "history_manifest_key": manifest_key,
            "file_count": len(current_files),
        }

    async def _download_manifest(self, agent_id: str, checkpoint: dict):
        prefix = f"agents/{agent_id}/"
        manifest_key = checkpoint.get("manifest_key")
        if (
            not isinstance(manifest_key, str)
            or posixpath.normpath(manifest_key) != manifest_key
            or (
                manifest_key != f"{prefix}latest.json"
                and not manifest_key.startswith(f"{prefix}checkpoints/")
            )
        ):
            raise WorkspaceStorageError("Stored workspace checkpoint has an invalid key")

        try:
            content = await asyncio.to_thread(self._download, manifest_key)
            manifest = json.loads(content.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise WorkspaceStorageError(
                "Stored workspace checkpoint manifest is invalid"
            ) from exc

        if (
            not isinstance(manifest, dict)
            or manifest.get("version") != 1
            or manifest.get("agent_id") != agent_id
            or not isinstance(manifest.get("files"), dict)
        ):
            raise WorkspaceStorageError("Stored workspace checkpoint has an invalid shape")

        for path, entry in manifest["files"].items():
            self._validate_file_path(path)
            if (
                not isinstance(entry, dict)
                or not isinstance(entry.get("object_key"), str)
                or not entry["object_key"].startswith(f"{prefix}objects/")
                or posixpath.normpath(entry["object_key"]) != entry["object_key"]
                or not isinstance(entry.get("sha256"), str)
            ):
                raise WorkspaceStorageError("Stored workspace file manifest is invalid")
        return manifest

    async def restore(self, session, agent_id: str, checkpoint: dict | None):
        if not checkpoint:
            return []

        manifest = await self._download_manifest(agent_id, checkpoint)
        restored_files = []
        for path, entry in manifest["files"].items():
            content = await self._read_verified_bytes(path, entry)
            result = await session.call_tool(
                "write_file_bytes",
                arguments={
                    "path": path,
                    "content_base64": base64.b64encode(content).decode("ascii"),
                },
            )
            if result.isError:
                messages = [
                    item.text for item in result.content
                    if getattr(item, "text", None)
                ]
                detail = "\n".join(messages) or "MCP file restoration failed"
                raise WorkspaceStorageError(f"Could not restore '{path}': {detail}")
            restored_files.append(path)
        return restored_files

    async def restore_sandbox(self, sandbox, agent_id: str, checkpoint: dict | None):
        if not checkpoint:
            return []

        manifest = await self._download_manifest(agent_id, checkpoint)
        restored_files = []
        for path, entry in manifest["files"].items():
            content = await self._read_verified_bytes(path, entry)
            target = resolve_path(path)
            await sandbox.fs.mkdir(posixpath.dirname(target), recursive=True)
            await sandbox.fs.write_bytes(target, content)
            restored_files.append(path)
        return restored_files

    async def restore_local(
        self,
        workspace_root: str | Path,
        agent_id: str,
        checkpoint: dict | None,
    ):
        root = Path(workspace_root).resolve()
        root.mkdir(parents=True, exist_ok=True)
        if not checkpoint:
            return []

        manifest = await self._download_manifest(agent_id, checkpoint)
        contents = {
            path: await self._read_verified_bytes(path, entry)
            for path, entry in manifest["files"].items()
        }

        for current, directories, files in os.walk(root, topdown=False):
            current_path = Path(current)
            for name in files:
                (current_path / name).unlink()
            for name in directories:
                directory = current_path / name
                if directory.is_symlink():
                    directory.unlink()
                else:
                    directory.rmdir()

        for path, content in contents.items():
            target = root.joinpath(*path.split("/"))
            if not target.resolve().is_relative_to(root):
                raise WorkspaceStorageError(
                    "Stored workspace file resolves outside the agent workspace"
                )
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        return list(contents)

    async def list_files(self, agent_id: str, checkpoint: dict | None):
        if not checkpoint:
            return []
        manifest = await self._download_manifest(agent_id, checkpoint)
        files = set(manifest["files"])
        directories = set()
        for path in files:
            parent = posixpath.dirname(path)
            while parent:
                directories.add(parent + "/")
                parent = posixpath.dirname(parent)
        return sorted(directories | files)

    async def read_file(self, agent_id: str, checkpoint: dict | None, path: str):
        if not checkpoint:
            return None
        self._validate_file_path(path)
        manifest = await self._download_manifest(agent_id, checkpoint)
        entry = manifest["files"].get(path)
        if entry is None:
            return None
        return await self._read_verified_bytes(path, entry)

    async def read_all_files(self, agent_id: str, checkpoint: dict | None):
        """Return {path: bytes} for every file of a workspace snapshot."""
        if not checkpoint:
            return {}
        manifest = await self._download_manifest(agent_id, checkpoint)
        return {
            path: await self._read_verified_bytes(path, entry)
            for path, entry in manifest["files"].items()
        }

    async def _read_verified_bytes(self, path: str, entry: dict):
        content = await asyncio.to_thread(self._download, entry["object_key"])
        if hashlib.sha256(content).hexdigest() != entry["sha256"]:
            raise WorkspaceStorageError(f"Stored workspace file '{path}' failed integrity check")
        return content

    @staticmethod
    def _validate_file_path(path: str):
        if (
            not isinstance(path, str)
            or not path
            or "\\" in path
            or path.startswith("/")
            or posixpath.normpath(path) != path
            or path in {".", ".."}
            or path.startswith("../")
        ):
            raise WorkspaceStorageError("Workspace snapshot contains an invalid file path")
