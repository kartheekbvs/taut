import base64
import binascii
import asyncio
import fnmatch
import posixpath
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

from mcp.server.fastmcp import FastMCP


IGNORED_WORKSPACE_DIRECTORIES = {
    ".git",
    ".venv",
    "__pycache__",
    "node_modules",
    "venv",
}
MAX_READ_CHARS = 20000
MAX_SEARCH_FILES = 2000
MAX_SEARCH_RESULTS = 40
MAX_CHECK_OUTPUT_CHARS = 10000


def _bounded_text(content: str, max_chars: int) -> str:
    if len(content) <= max_chars:
        return content
    marker = "\n...[content truncated; use a line range]...\n"
    available = max(0, max_chars - len(marker))
    head_length = available * 3 // 4
    tail_length = available - head_length
    tail = content[-tail_length:] if tail_length else ""
    return content[:head_length] + marker + tail


def resolve_path(path: str) -> str:
    if not isinstance(path, str) or "\\" in path or "\x00" in path:
        raise ValueError("Workspace paths must use POSIX separators")
    workspace = "/workspace"

    target = posixpath.normpath(
        posixpath.join(workspace, path)
    )

    if posixpath.commonpath([workspace, target]) != workspace:
        raise ValueError("Access outside workspace is not allowed")

    return target


class LocalWorkspaceFS:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _local_path(self, path: str):
        virtual_path = resolve_path(path)
        relative = posixpath.relpath(virtual_path, "/workspace")
        target = self.root.joinpath(*relative.split("/")) if relative != "." else self.root
        resolved = target.resolve()
        if not resolved.is_relative_to(self.root):
            raise ValueError("Access outside workspace is not allowed")
        return target

    async def listdir(self, directory: str):
        target = self._local_path(directory)

        def list_entries():
            if not target.is_dir():
                raise NotADirectoryError(str(directory))
            entries = []
            for entry in target.iterdir():
                if entry.is_symlink():
                    continue
                relative = entry.relative_to(self.root).as_posix()
                entries.append(SimpleNamespace(
                    path=posixpath.join("/workspace", relative),
                    kind="directory" if entry.is_dir() else "file",
                ))
            return entries

        return await asyncio.to_thread(list_entries)

    async def mkdir(self, path: str, recursive: bool = False):
        target = self._local_path(path)
        await asyncio.to_thread(
            target.mkdir,
            parents=recursive,
            exist_ok=True,
        )

    async def read_text(self, path: str):
        target = self._local_path(path)
        return await asyncio.to_thread(target.read_text, encoding="utf-8")

    async def read_bytes(self, path: str):
        target = self._local_path(path)
        return await asyncio.to_thread(target.read_bytes)

    async def write_text(self, path: str, content: str):
        target = self._local_path(path)

        def write():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

        await asyncio.to_thread(write)

    async def write_bytes(self, path: str, content: bytes):
        target = self._local_path(path)

        def write():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)

        await asyncio.to_thread(write)

    async def is_file(self, path: str):
        return await asyncio.to_thread(self._local_path(path).is_file)

    async def remove(self, path: str):
        await asyncio.to_thread(self._local_path(path).unlink)


def register_file_tools(
    mcp: FastMCP,
    workspace,
    selected_files: list[str] | None = None,
):
    filesystem = (
        workspace.fs
        if hasattr(workspace, "fs")
        else LocalWorkspaceFS(workspace)
    )
    selected_paths = {
        posixpath.relpath(resolve_path(path), "/workspace")
        for path in (selected_files or [])
    }

    async def write_text_file(path: str, content: str):
        target = resolve_path(path)
        await filesystem.mkdir(posixpath.dirname(target), recursive=True)
        await filesystem.write_text(target, content)

    @mcp.tool()
    async def list_files(path: str = ".", recursive: bool = True) -> list[str]:
        """List files and directories inside this agent's workspace."""

        target = resolve_path(path)

        async def list_directory(directory: str, relative_directory: str = "") -> list[str]:
            paths = []
            entries = await filesystem.listdir(directory)
            for entry in entries:
                entry_name = posixpath.basename(entry.path.rstrip("/"))
                relative_path = posixpath.join(relative_directory, entry_name)
                if entry.kind == "directory":
                    if entry_name in IGNORED_WORKSPACE_DIRECTORIES:
                        continue
                    paths.append(relative_path + "/")
                    if recursive:
                        child_directory = resolve_path(
                            posixpath.join(directory, entry_name)
                        )
                        paths.extend(
                            await list_directory(child_directory, relative_path)
                        )
                else:
                    paths.append(relative_path)
            return paths

        return await list_directory(target)

    @mcp.tool()
    async def read_file(
        path: str,
        start_line: int | None = None,
        end_line: int | None = None,
        max_chars: int = 12000,
    ) -> str:
        """Read a text file; use line ranges for large files. Lines are numbered when ranged."""

        target = resolve_path(path)
        if not 100 <= max_chars <= MAX_READ_CHARS:
            raise ValueError(f"max_chars must be between 100 and {MAX_READ_CHARS}")
        if (start_line is None) != (end_line is None):
            raise ValueError("Provide both start_line and end_line for a ranged read")
        if start_line is not None and (
            start_line < 1 or end_line < start_line
        ):
            raise ValueError("Line range must use positive, ascending line numbers")

        content = await filesystem.read_text(target)
        if start_line is not None:
            lines = content.splitlines()
            selected = [
                f"{number}: {lines[number - 1]}"
                for number in range(
                    start_line,
                    min(end_line, len(lines)) + 1,
                )
            ]
            return _bounded_text("\n".join(selected), max_chars)
        return _bounded_text(content, max_chars)

    @mcp.tool()
    async def read_file_bytes(path: str) -> str:
        """Read any workspace file and return its contents as base64."""

        target = resolve_path(path)
        return base64.b64encode(await filesystem.read_bytes(target)).decode("ascii")

    @mcp.tool()
    async def write_file(path: str, content: str) -> str:
        """Create or overwrite a text file inside this agent's workspace."""

        await write_text_file(path, content)

        return f"File written: {path}"

    @mcp.tool()
    async def apply_patch(path: str, old_text: str, new_text: str) -> str:
        """Replace one unique exact text block in a workspace file; include nearby context."""

        if not old_text:
            raise ValueError("old_text must not be empty; use write_file to create a file")
        target = resolve_path(path)
        content = await filesystem.read_text(target)
        matches = content.count(old_text)
        if matches != 1:
            raise ValueError(
                f"Patch context must match exactly once; found {matches} matches"
            )
        await filesystem.write_text(target, content.replace(old_text, new_text, 1))
        return f"Applied one exact patch to {path}"

    @mcp.tool()
    async def delete_file(path: str) -> str:
        """Delete a file inside the remote workspace."""

        target = resolve_path(path)
        if target == "/workspace":
            raise ValueError("The workspace root cannot be deleted")
        if not await filesystem.is_file(target):
            raise ValueError(f"Workspace file does not exist: {path}")
        await filesystem.remove(target)
        return f"File deleted: {path}"

    @mcp.tool()
    async def write_file_bytes(path: str, content_base64: str) -> str:
        """Write any workspace file from base64 content."""

        try:
            content = base64.b64decode(content_base64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("File content must be valid base64") from exc
        target = resolve_path(path)
        await filesystem.mkdir(posixpath.dirname(target), recursive=True)
        await filesystem.write_bytes(target, content)
        return f"File restored: {path}"

    @mcp.tool()
    async def read_selected() -> dict[str, str]:
        """Read the files selected by the user in the Files tab."""

        if not selected_paths:
            return {
                "_notice": (
                    "No files are selected. Use search_files or read_file "
                    "to inspect the workspace."
                )
            }
        selected = {}
        remaining_chars = 24000
        for path in sorted(selected_paths):
            if remaining_chars <= 0:
                selected["_notice"] = "Additional selected files omitted to limit context."
                break
            content = await filesystem.read_text(resolve_path(path))
            bounded = _bounded_text(content, min(6000, remaining_chars))
            selected[path] = bounded
            remaining_chars -= len(bounded)
        return selected

    @mcp.tool()
    async def write_selected(files: dict[str, str]) -> list[str]:
        """Write content only to files selected by the user in the Files tab."""

        if not selected_paths:
            raise ValueError("Select one or more files in the Files tab first")
        if not isinstance(files, dict) or not files or not all(
            isinstance(path, str)
            and isinstance(content, str)
            and path in selected_paths
            for path, content in files.items()
        ):
            raise ValueError("write_selected accepts only selected file paths and text")
        for path, content in files.items():
            await write_text_file(path, content)
        return list(files)

    @mcp.tool()
    async def report_progress(message: str) -> str:
        """Send a short user-facing progress update, never private reasoning."""

        message = message.strip()
        if not message or len(message) > 240:
            raise ValueError("Progress updates must contain 1 to 240 characters")
        return "Progress update delivered."

    @mcp.tool()
    async def search_files(
        query: str,
        path: str = ".",
        file_pattern: str = "*",
        case_sensitive: bool = False,
    ) -> list[str]:
        """Search workspace text files and return bounded path, line, and snippet matches."""

        if not query.strip():
            raise ValueError("Search query cannot be empty")
        if not file_pattern or "\\" in file_pattern or "\x00" in file_pattern:
            raise ValueError("file_pattern must be a non-empty POSIX glob")
        root = resolve_path(path)
        expected = query if case_sensitive else query.casefold()
        matches = []
        scanned = 0
        limited = False

        async def collect(directory: str):
            nonlocal scanned, limited
            entries = await filesystem.listdir(directory)
            for entry in entries:
                if scanned >= MAX_SEARCH_FILES or len(matches) >= MAX_SEARCH_RESULTS:
                    limited = True
                    return
                name = posixpath.basename(entry.path.rstrip("/"))
                if entry.kind == "directory":
                    if name in IGNORED_WORKSPACE_DIRECTORIES:
                        continue
                    await collect(resolve_path(posixpath.join(directory, name)))
                    continue
                relative = posixpath.relpath(entry.path, "/workspace")
                if not (
                    fnmatch.fnmatch(relative, file_pattern)
                    or fnmatch.fnmatch(name, file_pattern)
                ):
                    continue
                scanned += 1
                try:
                    raw = await filesystem.read_bytes(resolve_path(relative))
                except (OSError, UnicodeDecodeError):
                    continue
                if len(raw) > 1024 * 1024 or b"\x00" in raw:
                    continue
                text = raw.decode("utf-8", errors="replace")
                for line_number, line in enumerate(text.splitlines(), 1):
                    haystack = line if case_sensitive else line.casefold()
                    if expected in haystack:
                        snippet = line.strip()
                        if len(snippet) > 300:
                            snippet = snippet[:297] + "..."
                        matches.append(f"{relative}:{line_number}: {snippet}")

        await collect(root)
        if limited:
            matches.append("Search results were limited; narrow the path or file pattern.")
        return matches

    @mcp.tool()
    async def run_check(
        check: Literal["python-compile", "python-unittest", "pytest"],
        target: str = ".",
        timeout_seconds: int = 120,
    ) -> dict[str, object]:
        """Run python-compile, python-unittest, or pytest inside this local workspace."""

        supported = {"python-compile", "python-unittest", "pytest"}
        if check not in supported:
            raise ValueError(f"check must be one of: {', '.join(sorted(supported))}")
        if not 1 <= timeout_seconds <= 180:
            raise ValueError("timeout_seconds must be between 1 and 180")
        if not isinstance(filesystem, LocalWorkspaceFS):
            raise ValueError("run_check is available only for local workspaces")

        target_path = filesystem._local_path(target)
        if not target_path.exists():
            raise ValueError(f"Check target does not exist: {target}")
        if check == "python-unittest" and not target_path.is_dir():
            raise ValueError("python-unittest target must be a directory")

        workspace_root = filesystem.root
        if check == "python-compile":
            args = [sys.executable, "-m", "compileall", "-q", str(target_path)]
            cwd = workspace_root
        elif check == "python-unittest":
            args = [sys.executable, "-m", "unittest", "discover", "-q"]
            cwd = target_path
        else:
            args = [sys.executable, "-m", "pytest", "-q", str(target_path)]
            cwd = workspace_root

        process = await asyncio.create_subprocess_exec(
            *args,
            cwd=str(cwd),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        async def read_bounded(stream):
            content = bytearray()
            total = 0
            while True:
                chunk = await stream.read(4096)
                if not chunk:
                    break
                total += len(chunk)
                remaining = MAX_CHECK_OUTPUT_CHARS - len(content)
                if remaining > 0:
                    content.extend(chunk[:remaining])
            text = content.decode("utf-8", errors="replace")
            if total > len(content):
                text += f"\n...[output truncated; {total} bytes produced]..."
            return text

        stdout_task = asyncio.create_task(read_bounded(process.stdout))
        stderr_task = asyncio.create_task(read_bounded(process.stderr))
        timed_out = False
        try:
            await asyncio.wait_for(process.wait(), timeout=timeout_seconds)
        except asyncio.TimeoutError:
            timed_out = True
            if process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
            await process.wait()
        except asyncio.CancelledError:
            if process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
            await process.wait()
            await asyncio.gather(stdout_task, stderr_task, return_exceptions=True)
            raise
        stdout, stderr = await asyncio.gather(stdout_task, stderr_task)
        return {
            "check": check,
            "exit_code": process.returncode,
            "timed_out": timed_out,
            "stdout": stdout,
            "stderr": stderr,
        }