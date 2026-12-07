import asyncio
import os
import posixpath
import shutil
import signal
import socket
import subprocess
import tempfile
from pathlib import Path

from taut_mcp.server.tools.files import resolve_path


class LocalPreviewError(RuntimeError):
    pass


def _validate_command(command, label):
    if (
        not isinstance(command, list)
        or not command
        or len(command) > 64
        or not all(isinstance(argument, str) and argument for argument in command)
        or sum(len(argument) for argument in command) > 4096
        or any("\x00" in argument for argument in command)
    ):
        raise ValueError(f"{label} must be a non-empty argument list")


def _preview_environment():
    allowed = {
        "APPDATA",
        "COMSPEC",
        "HOME",
        "HOMEDRIVE",
        "HOMEPATH",
        "LOCALAPPDATA",
        "PATH",
        "PATHEXT",
        "PROGRAMFILES",
        "PROGRAMFILES(X86)",
        "SYSTEMROOT",
        "TEMP",
        "TMP",
        "USERPROFILE",
    }
    return {
        key: value
        for key, value in os.environ.items()
        if key.upper() in allowed
    }


def _command_for_platform(command):
    executable = shutil.which(command[0]) or command[0]
    if os.name == "nt" and Path(executable).suffix.casefold() in {".bat", ".cmd"}:
        if any(
            character in argument
            for argument in command
            for character in '&|<>^()%!"\r\n'
        ):
            raise ValueError("Windows batch preview arguments contain shell metacharacters")
        command_line = subprocess.list2cmdline([executable, *command[1:]])
        return [
            os.environ.get("COMSPEC", "cmd.exe"),
            "/d",
            "/s",
            "/c",
            f'"{command_line}"',
        ]
    return [executable, *command[1:]]


class LocalPreviewManager:
    def __init__(self):
        self._processes = {}

    @staticmethod
    def _working_directory(workspace_root: Path, cwd: str):
        try:
            virtual_path = resolve_path(cwd)
        except ValueError as exc:
            raise ValueError("Preview working directory must be inside /workspace") from exc
        relative = posixpath.relpath(virtual_path, "/workspace")
        target = (
            workspace_root
            if relative == "."
            else workspace_root.joinpath(*relative.split("/"))
        )
        resolved_root = workspace_root.resolve()
        resolved_target = target.resolve()
        if not resolved_target.is_relative_to(resolved_root) or not resolved_target.is_dir():
            raise ValueError("Preview working directory must be inside the agent workspace")
        return resolved_target

    @staticmethod
    def _free_port():
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            return listener.getsockname()[1]

    @staticmethod
    async def _wait_until_ready(process, port, log_file):
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 30
        while loop.time() < deadline:
            return_code = process.poll()
            if return_code is not None:
                log_file.flush()
                log_file.seek(0)
                detail = log_file.read().decode("utf-8", errors="replace")[-2000:]
                raise LocalPreviewError(
                    f"Preview command exited with code {return_code}"
                    + (f": {detail}" if detail.strip() else "")
                )
            try:
                _reader, writer = await asyncio.wait_for(
                    asyncio.open_connection("127.0.0.1", port),
                    timeout=0.5,
                )
                writer.close()
                await writer.wait_closed()
                return
            except (OSError, asyncio.TimeoutError):
                await asyncio.sleep(0.2)
        log_file.flush()
        log_file.seek(0)
        detail = log_file.read().decode("utf-8", errors="replace")[-2000:]
        raise LocalPreviewError(
            "Preview server did not become ready within 30 seconds"
            + (f": {detail}" if detail.strip() else "")
        )

    async def _run_install(self, command, cwd, environment, log_file):
        process_command = _command_for_platform(command)
        process_options = {}
        control_group = False
        if os.name == "nt":
            process_options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            control_group = True
        try:
            process = subprocess.Popen(
                process_command,
                cwd=str(cwd),
                env=environment,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                **process_options,
            )
        except OSError as exc:
            raise LocalPreviewError(
                f"Preview dependency installation could not start: {exc}"
            ) from exc
        try:
            exit_code = await asyncio.wait_for(
                asyncio.to_thread(process.wait),
                timeout=600,
            )
        except asyncio.TimeoutError as exc:
            await self._terminate(process, control_group=control_group)
            raise LocalPreviewError("Preview dependency installation timed out") from exc
        except asyncio.CancelledError:
            await self._terminate(process, control_group=control_group)
            raise
        if exit_code:
            log_file.flush()
            log_file.seek(0)
            detail = log_file.read().decode("utf-8", errors="replace")[-2000:]
            raise LocalPreviewError(
                f"Preview dependency installation failed with exit code {exit_code}"
                + (f": {detail}" if detail.strip() else "")
            )

    async def start(
        self,
        agent_id: str,
        workspace_root: str | Path,
        command: list[str],
        *,
        cwd: str = "/workspace",
        install_command: list[str] | None = None,
    ):
        _validate_command(command, "Preview command")
        if install_command is not None:
            _validate_command(install_command, "Preview install command")
        existing = self._processes.get(agent_id)
        if existing and existing["process"].poll() is None:
            raise LocalPreviewError("A project preview is already running")
        if existing:
            existing["log_file"].close()

        root = Path(workspace_root).resolve()
        working_directory = self._working_directory(root, cwd)
        port = self._free_port()
        command_args = [
            argument.replace("{port}", str(port)).replace("{host}", "127.0.0.1")
            for argument in command
        ]
        install_args = (
            [
                argument.replace("{port}", str(port)).replace("{host}", "127.0.0.1")
                for argument in install_command
            ]
            if install_command is not None
            else None
        )
        environment = _preview_environment()
        environment.update({"PORT": str(port), "HOST": "127.0.0.1"})
        log_file = tempfile.TemporaryFile(mode="w+b")
        try:
            if install_args:
                await self._run_install(
                    install_args,
                    working_directory,
                    environment,
                    log_file,
                )
                log_file.seek(0)
                log_file.truncate()

            process_options = {}
            if os.name == "nt":
                process_options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            process_command = _command_for_platform(command_args)
            control_group = (
                os.name == "nt"
                and Path(process_command[0]).name.casefold() == "cmd.exe"
            )
            try:
                process = subprocess.Popen(
                    process_command,
                    cwd=str(working_directory),
                    env=environment,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    **process_options,
                )
            except OSError as exc:
                raise LocalPreviewError(
                    f"Preview command could not start: {exc}"
                ) from exc
            try:
                await self._wait_until_ready(process, port, log_file)
            except BaseException:
                await self._terminate(process, control_group=control_group)
                raise
        except BaseException:
            log_file.close()
            raise

        preview = {
            "url": f"http://127.0.0.1:{port}",
            "port": port,
            "command_id": str(process.pid),
            "command": command,
            "install_command": install_command,
            "cwd": cwd,
        }
        self._processes[agent_id] = {
            "process": process,
            "log_file": log_file,
            "control_group": control_group,
            "port": port,
            "local_url": preview["url"],
        }
        return preview

    def _active_process(self, agent_id):
        running = self._processes.get(agent_id)
        if running is None:
            return None
        if running["process"].poll() is not None:
            self._processes.pop(agent_id, None)
            running["log_file"].close()
            return None
        return running

    def active_agent_ids(self):
        """Agent ids with a live local preview process (workspace in use)."""
        return [
            agent_id
            for agent_id in list(self._processes)
            if self._active_process(agent_id) is not None
        ]

    def get_port(self, agent_id):
        running = self._active_process(agent_id)
        return running["port"] if running else None

    def get_local_url(self, agent_id):
        running = self._active_process(agent_id)
        return running["local_url"] if running else None

    @staticmethod
    async def _terminate(process, *, control_group=False):
        if process.poll() is not None:
            return
        if os.name == "nt" and control_group:
            try:
                process.send_signal(signal.CTRL_BREAK_EVENT)
                await asyncio.wait_for(
                    asyncio.to_thread(process.wait),
                    timeout=3,
                )
                return
            except (OSError, ProcessLookupError, asyncio.TimeoutError):
                pass
        process.terminate()
        try:
            await asyncio.wait_for(
                asyncio.to_thread(process.wait),
                timeout=3,
            )
        except asyncio.TimeoutError:
            process.kill()
            await asyncio.to_thread(process.wait)

    async def stop(self, agent_id: str):
        running = self._processes.pop(agent_id, None)
        if running is None:
            return False
        try:
            await self._terminate(
                running["process"],
                control_group=running["control_group"],
            )
        finally:
            running["log_file"].close()
        return True
