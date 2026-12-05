"""GitHub repository tools for the TAUT local workspace MCP harness.

These tools let a connected agent load a GitHub repository into its workspace
(github_pull), inspect the connection (github_status), and publish workspace
changes back to the repository as a single commit (github_push). All tool
output is bounded so repository contents never consume the agent context
budget.
"""

import asyncio
import base64
import hashlib
import io
import json
import os
import posixpath
import re
import shutil
import tarfile
from datetime import datetime, timezone
from pathlib import Path

import httpx
from mcp.server.fastmcp import FastMCP


GITHUB_API_BASE = "https://api.github.com"
SYNC_DIRECTORY = ".taut"
SYNC_FILE = "github-sync.json"
REPO_PATTERN = r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+"
BRANCH_PATTERN = r"[A-Za-z0-9._\-/]+"

MAX_PULL_BYTES = 200 * 1024 * 1024
MAX_PULL_FILES = 5000
MAX_PUSH_FILES = 2000
MAX_PUSH_BYTES = 200 * 1024 * 1024
MAX_BLOB_BYTES = 50 * 1024 * 1024
MAX_TREE_ENTRIES_PER_REQUEST = 500
MAX_SUMMARY_PATHS = 20
MAX_COMMIT_MESSAGE_CHARS = 500

SYNC_SKIPPED_DIRECTORIES = {
    ".git",
    ".venv",
    ".taut",
    "__pycache__",
    "node_modules",
    "venv",
}

_connect_timeout = httpx.Timeout(connect=10.0, read=120.0, write=120.0, pool=10.0)


def parse_repo_spec(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("Repository must be a 'owner/name' string")
    repo = value.strip().strip("/")
    if not re.fullmatch(REPO_PATTERN, repo) or len(repo) > 140:
        raise ValueError("Repository must look like 'owner/name'")
    return repo


def validate_branch(branch: str) -> str:
    branch = (branch or "").strip()
    if (
        not branch
        or not re.fullmatch(BRANCH_PATTERN, branch)
        or len(branch) > 200
        or ".." in branch
    ):
        raise ValueError("Branch name is invalid")
    return branch


def redact_token(text: str, token: str | None) -> str:
    if token:
        text = text.replace(token, "[REDACTED]")
    return text


def git_blob_sha(content: bytes) -> str:
    header = b"blob " + str(len(content)).encode("ascii") + b"\x00"
    return hashlib.sha1(header + content).hexdigest()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _summary_paths(paths) -> dict:
    listed = sorted(paths)[:MAX_SUMMARY_PATHS]
    return {
        "count": len(paths),
        "sample": listed,
        "truncated": len(paths) > len(listed),
    }


class GitHubClient:
    """Small async GitHub REST client used by the GitHub workspace tools."""

    def __init__(self, token: str, repo: str):
        self.token = token
        self.repo = parse_repo_spec(repo)
        self._client = httpx.AsyncClient(
            base_url=GITHUB_API_BASE,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "taut-agent-github-plugin",
            },
            timeout=_connect_timeout,
            follow_redirects=True,
        )

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        await self.close()

    async def close(self):
        await self._client.aclose()

    def _error(self, response: httpx.Response, action: str) -> ValueError:
        detail = ""
        try:
            body = response.json()
            if isinstance(body, dict) and body.get("message"):
                detail = str(body["message"])
        except ValueError:
            detail = response.text[:200]
        message = f"GitHub {action} failed (HTTP {response.status_code})"
        if detail:
            message = f"{message}: {detail}"
        return ValueError(redact_token(message, self.token))

    async def _request(self, method: str, path: str, json_body=None):
        response = await self._client.request(method, path, json=json_body)
        if response.status_code == 404:
            raise self._error(response, path)
        if response.status_code == 401:
            raise ValueError(
                "GitHub rejected the configured token; reconnect the repository "
                "with a token that has repo access"
            )
        if response.status_code in (403, 422, 409):
            raise self._error(response, path)
        if response.status_code >= 400:
            raise self._error(response, path)
        return response

    async def repo_info(self) -> dict:
        response = await self._request("GET", f"/repos/{self.repo}")
        return response.json()

    async def branch_sha(self, branch: str) -> str:
        branch = validate_branch(branch)
        response = await self._request(
            "GET", f"/repos/{self.repo}/git/ref/heads/{branch}"
        )
        payload = response.json()
        sha = payload.get("object", {}).get("sha") if isinstance(payload, dict) else None
        if not sha:
            raise ValueError(f"GitHub branch '{branch}' could not be resolved")
        return sha

    async def commit_tree_sha(self, commit_sha: str) -> str:
        response = await self._request(
            "GET", f"/repos/{self.repo}/git/commits/{commit_sha}"
        )
        payload = response.json()
        tree = payload.get("tree", {}).get("sha") if isinstance(payload, dict) else None
        if not tree:
            raise ValueError("GitHub commit tree could not be resolved")
        return tree

    async def download_tarball(self, branch: str) -> bytes:
        branch = validate_branch(branch)
        url = f"/repos/{self.repo}/tarball/{branch}"
        chunks = bytearray()
        async with self._client.stream("GET", url) as response:
            if response.status_code >= 400:
                # Materialize the body so error handling can read it.
                await response.aread()
                raise self._error(response, url)
            async for chunk in response.aiter_bytes():
                chunks.extend(chunk)
                if len(chunks) > MAX_PULL_BYTES:
                    raise ValueError(
                        f"Repository archive exceeds the {MAX_PULL_BYTES // (1024 * 1024)} MB "
                        "pull limit"
                    )
        return bytes(chunks)

    async def create_blob(self, content: bytes) -> str:
        response = await self._request(
            "POST",
            f"/repos/{self.repo}/git/blobs",
            {"content": base64.b64encode(content).decode("ascii"), "encoding": "base64"},
        )
        return response.json()["sha"]

    async def create_tree(self, entries: list[dict], base_tree: str | None) -> str:
        body: dict = {"tree": entries}
        if base_tree:
            body["base_tree"] = base_tree
        response = await self._request(
            "POST", f"/repos/{self.repo}/git/trees", body
        )
        return response.json()["sha"]

    async def create_commit(self, message: str, tree_sha: str, parent: str) -> dict:
        response = await self._request(
            "POST",
            f"/repos/{self.repo}/git/commits",
            {"message": message, "tree": tree_sha, "parents": [parent]},
        )
        return response.json()

    async def update_branch_ref(self, branch: str, sha: str) -> dict:
        branch = validate_branch(branch)
        response = await self._request(
            "PATCH", f"/repos/{self.repo}/git/refs/heads/{branch}", {"sha": sha}
        )
        return response.json()


def snapshot_path(root: Path) -> Path:
    return root / SYNC_DIRECTORY / SYNC_FILE


def load_snapshot(root: Path) -> dict | None:
    path = snapshot_path(root)
    if not path.is_file():
        return None
    try:
        snapshot = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Stored GitHub sync state is invalid; pull again") from exc
    if not isinstance(snapshot, dict) or snapshot.get("version") != 1:
        raise ValueError("Stored GitHub sync state is invalid; pull again")
    for key in ("repo", "branch", "commit_sha", "tree_sha", "files"):
        if not snapshot.get(key):
            raise ValueError("Stored GitHub sync state is incomplete; pull again")
    if not isinstance(snapshot["files"], dict):
        raise ValueError("Stored GitHub sync state is invalid; pull again")
    return snapshot


def save_snapshot(root: Path, snapshot: dict) -> None:
    path = snapshot_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _safe_member_path(name: str) -> str | None:
    if name.startswith("/") or name.startswith("\\"):
        return None
    cleaned = name.replace("\\", "/").strip("/")
    if not cleaned or ".." in cleaned.split("/"):
        return None
    parts = cleaned.split("/")
    if len(parts) <= 1:
        return None
    # GitHub archives wrap everything in one 'owner-repo-sha' directory.
    return posixpath.normpath(posixpath.join(*parts[1:]))


def extract_repo_tarball(root: Path, archive: bytes) -> tuple[dict[str, bytes], list[str]]:
    """Extract a GitHub tarball into path -> bytes, skipping unsafe entries."""

    files: dict[str, bytes] = {}
    executables: list[str] = []
    total_bytes = 0
    try:
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as archive_file:
            for member in archive_file.getmembers():
                if not member.isreg():
                    continue
                relative = _safe_member_path(member.name)
                if not relative:
                    continue
                if len(files) >= MAX_PULL_FILES:
                    raise ValueError(
                        f"Repository has more than {MAX_PULL_FILES} files; "
                        "pull a smaller repository or a subdirectory checkout"
                    )
                if member.size > MAX_BLOB_BYTES:
                    raise ValueError(
                        f"Repository file '{relative}' exceeds the "
                        f"{MAX_BLOB_BYTES // (1024 * 1024)} MB pull limit"
                    )
                extracted = archive_file.extractfile(member)
                if extracted is None:
                    continue
                content = extracted.read()
                total_bytes += len(content)
                if total_bytes > MAX_PULL_BYTES:
                    raise ValueError(
                        f"Repository archive exceeds the {MAX_PULL_BYTES // (1024 * 1024)} MB "
                        "pull limit"
                    )
                files[relative] = content
                if member.mode & 0o111:
                    executables.append(relative)
    except tarfile.TarError as exc:
        raise ValueError(f"Repository archive could not be read: {exc}") from exc
    if not files:
        raise ValueError("Repository archive contained no regular files")
    return files, executables


def write_workspace_files(root: Path, files: dict[str, bytes], replace: bool) -> None:
    root = root.resolve()
    if replace:
        for entry in root.iterdir():
            if entry.name == SYNC_DIRECTORY:
                shutil.rmtree(entry, ignore_errors=True)
            elif entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry)
            else:
                entry.unlink()
    for relative, content in files.items():
        target = root.joinpath(*relative.split("/"))
        resolved = target.resolve()
        if not resolved.is_relative_to(root):
            raise ValueError(f"Repository path escapes the workspace: {relative}")
        resolved.parent.mkdir(parents=True, exist_ok=True)
        resolved.write_bytes(content)


def _workspace_file_mode(path: Path) -> str:
    return "100755" if path.stat().st_mode & 0o111 else "100644"


def collect_workspace_files(root: Path) -> dict[str, tuple[str, str, bytes]]:
    """Walk the workspace and return path -> (git blob sha, file mode, content)."""

    root = root.resolve()
    collected: dict[str, tuple[str, str, bytes]] = {}
    total_bytes = 0

    def walk(directory: Path, prefix: str):
        nonlocal total_bytes
        for entry in sorted(directory.iterdir()):
            name = entry.name
            if entry.is_symlink():
                continue
            relative = f"{prefix}{name}"
            if entry.is_dir():
                if name in SYNC_SKIPPED_DIRECTORIES:
                    continue
                walk(entry, f"{relative}/")
                continue
            if not entry.is_file():
                continue
            if len(collected) >= MAX_PUSH_FILES:
                raise ValueError(
                    f"The workspace has more than {MAX_PUSH_FILES} files to push"
                )
            content = entry.read_bytes()
            size = len(content)
            if size > MAX_BLOB_BYTES:
                raise ValueError(
                    f"Workspace file '{relative}' exceeds the "
                    f"{MAX_BLOB_BYTES // (1024 * 1024)} MB push limit"
                )
            if total_bytes + size > MAX_PUSH_BYTES:
                raise ValueError(
                    f"Workspace changes exceed the {MAX_PUSH_BYTES // (1024 * 1024)} MB "
                    "push limit"
                )
            total_bytes += size
            collected[relative] = (
                git_blob_sha(content),
                _workspace_file_mode(entry),
                content,
            )

    walk(root, "")
    return collected


def diff_against_snapshot(
    snapshot_files: dict[str, str],
    snapshot_executables: list[str],
    workspace: dict[str, tuple[str, str, bytes]],
) -> dict[str, list[str]]:
    changed = []
    added = []
    deleted = []
    for path, (blob_sha, mode, _) in workspace.items():
        remote_sha = snapshot_files.get(path)
        if remote_sha is None:
            added.append(path)
        elif remote_sha != blob_sha:
            changed.append(path)
        elif (path in snapshot_executables) != (mode == "100755"):
            changed.append(path)
    for path in snapshot_files:
        if path not in workspace:
            deleted.append(path)
    return {"changed": changed, "added": added, "deleted": deleted}


def _tree_entry(path: str, mode: str, sha: str | None) -> dict:
    return {"path": path, "mode": mode, "type": "blob", "sha": sha}


async def _create_blob_entries(
    client: GitHubClient,
    workspace: dict[str, tuple[str, str, bytes]],
    paths: list[str],
) -> list[dict]:
    entries: list[dict] = []

    async def upload(path: str):
        _, mode, content = workspace[path]
        blob_sha = await client.create_blob(content)
        entries.append(_tree_entry(path, mode, blob_sha))

    semaphore = asyncio.Semaphore(8)

    async def bounded(path: str):
        async with semaphore:
            await upload(path)

    await asyncio.gather(*(bounded(path) for path in paths))
    return entries


async def _create_chunked_tree(
    client: GitHubClient,
    entries: list[dict],
    base_tree: str,
) -> str:
    tree_sha = base_tree
    for start in range(0, len(entries), MAX_TREE_ENTRIES_PER_REQUEST):
        chunk = entries[start : start + MAX_TREE_ENTRIES_PER_REQUEST]
        tree_sha = await client.create_tree(chunk, tree_sha)
    return tree_sha


async def push_workspace_changes(
    root: Path,
    token: str,
    repo: str,
    branch: str,
    commit_message: str,
) -> dict:
    repo = parse_repo_spec(repo)
    branch = validate_branch(branch)
    snapshot = load_snapshot(root)
    if snapshot is None:
        raise ValueError(
            "No GitHub sync state was found; run github_pull before pushing"
        )
    if snapshot.get("repo") != repo or snapshot.get("branch") != branch:
        raise ValueError(
            "The connected repository or branch changed since the last pull; "
            "run github_pull again"
        )

    message = commit_message.strip()
    if not message:
        raise ValueError("commit_message must contain 1 to 500 characters")
    if len(message) > MAX_COMMIT_MESSAGE_CHARS:
        message = message[:MAX_COMMIT_MESSAGE_CHARS].rstrip()

    workspace = collect_workspace_files(root)
    diff = diff_against_snapshot(
        snapshot["files"], snapshot.get("executables", []), workspace
    )
    changed, added, deleted = diff["changed"], diff["added"], diff["deleted"]
    if not changed and not added and not deleted:
        return {
            "committed": False,
            "reason": "The workspace matches the last pull; nothing to push",
            "repo": repo,
            "branch": branch,
        }

    async with GitHubClient(token, repo) as client:
        head_sha = await client.branch_sha(branch)
        if head_sha != snapshot["commit_sha"]:
            raise ValueError(
                "The remote branch moved after the last pull; run github_pull "
                "to merge those changes before pushing"
            )

        upload_paths = sorted(changed + added)
        entries = await _create_blob_entries(client, workspace, upload_paths)
        for path in sorted(deleted):
            entries.append(
                _tree_entry(path, "100644", None)
            )

        tree_sha = await _create_chunked_tree(client, entries, snapshot["tree_sha"])
        commit = await client.create_commit(message, tree_sha, head_sha)
        commit_sha = commit["sha"]
        await client.update_branch_ref(branch, commit_sha)

        files_map = {
            path: value[0] for path, value in workspace.items()
        }
        new_snapshot = {
            "version": 1,
            "repo": repo,
            "branch": branch,
            "commit_sha": commit_sha,
            "tree_sha": tree_sha,
            "files": files_map,
            "executables": [
                path for path, value in workspace.items() if value[1] == "100755"
            ],
            "pulled_at": _now_iso(),
        }
        save_snapshot(root, new_snapshot)

        return {
            "committed": True,
            "repo": repo,
            "branch": branch,
            "commit": {
                "sha": commit_sha,
                "url": commit.get("html_url") or f"https://github.com/{repo}/commit/{commit_sha}",
            },
            "changed": _summary_paths(changed),
            "added": _summary_paths(added),
            "deleted": _summary_paths(deleted),
        }


async def pull_repository(
    root: Path,
    token: str,
    repo: str,
    branch: str,
    strategy: str,
) -> dict:
    if strategy not in {"replace", "merge"}:
        raise ValueError("strategy must be 'replace' or 'merge'")
    repo = parse_repo_spec(repo)
    branch = validate_branch(branch)
    async with GitHubClient(token, repo) as client:
        head_sha = await client.branch_sha(branch)
        tree_sha = await client.commit_tree_sha(head_sha)
        archive = await client.download_tarball(branch)
    files, executables = extract_repo_tarball(root, archive)
    write_workspace_files(root, files, replace=strategy == "replace")
    snapshot = {
        "version": 1,
        "repo": repo,
        "branch": branch,
        "commit_sha": head_sha,
        "tree_sha": tree_sha,
        "files": {path: git_blob_sha(content) for path, content in files.items()},
        "executables": executables,
        "pulled_at": _now_iso(),
    }
    save_snapshot(root, snapshot)
    return {
        "repo": repo,
        "branch": branch,
        "commit_sha": head_sha,
        "file_count": len(files),
        "strategy": strategy,
        "top_level": sorted(
            {path.split("/")[0] for path in files}
        )[:MAX_SUMMARY_PATHS],
    }


def connection_from_environment() -> dict | None:
    repo = os.getenv("TAUT_GITHUB_REPO", "").strip()
    token = os.getenv("TAUT_GITHUB_TOKEN", "").strip()
    branch = os.getenv("TAUT_GITHUB_BRANCH", "").strip()
    if not repo or not token:
        return None
    return {"repo": parse_repo_spec(repo), "branch": branch or "main", "token": token}


def register_github_tools(mcp: FastMCP, workspace_root: Path):
    connection = connection_from_environment()
    if connection is None:
        return None

    repo = connection["repo"]
    branch = connection["branch"]
    token = connection["token"]

    @mcp.tool()
    async def github_status() -> dict[str, object]:
        """Show the connected GitHub repository, branch, and last sync summary."""
        snapshot = load_snapshot(workspace_root)
        last_pull = None
        if snapshot:
            last_pull = {
                "commit_sha": snapshot.get("commit_sha"),
                "file_count": len(snapshot.get("files", {})),
                "pulled_at": snapshot.get("pulled_at"),
            }
        return {
            "repo": repo,
            "branch": branch,
            "connected": True,
            "last_pull": last_pull,
        }

    @mcp.tool()
    async def github_pull(strategy: str = "replace") -> dict[str, object]:
        """Download the connected GitHub repository into this workspace.

        Use 'replace' to clear the workspace first (default) or 'merge' to
        overlay repository files onto the existing workspace.
        """
        return await pull_repository(
            workspace_root, token, repo, branch, strategy
        )

    @mcp.tool()
    async def github_push(commit_message: str) -> dict[str, object]:
        """Commit workspace changes to the connected GitHub repository branch.

        Pushes modified, new, and deleted files as one commit; requires a
        github_pull first and fails if the remote branch moved since then.
        """
        return await push_workspace_changes(
            workspace_root, token, repo, branch, commit_message
        )

    return connection
