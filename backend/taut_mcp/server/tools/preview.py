import posixpath
import secrets

from mcp.server.fastmcp import FastMCP

from taut_mcp.server.tools.files import resolve_path


class PreviewLaunchError(RuntimeError):
    pass


def _validate_command(command, label: str):
    if (
        not isinstance(command, list)
        or not command
        or len(command) > 64
        or not all(isinstance(argument, str) and argument for argument in command)
        or sum(len(argument) for argument in command) > 4096
        or any("\x00" in argument for argument in command)
    ):
        raise ValueError(f"{label} must be a non-empty argument list")


async def start_sandbox_preview(
    sandbox,
    command: list[str],
    *,
    cwd: str = ".",
    install_command: list[str] | None = None,
):
    _validate_command(command, "Preview command")
    if install_command is not None:
        _validate_command(install_command, "Preview install command")
    try:
        working_directory = resolve_path(cwd)
    except ValueError as exc:
        raise ValueError("Preview working directory must be inside /workspace") from exc
    if posixpath.commonpath(["/workspace", working_directory]) != "/workspace":
        raise ValueError("Preview working directory must be inside /workspace")

    port = secrets.randbelow(20000) + 30000
    args = [
        argument.replace("{port}", str(port)).replace("{host}", "0.0.0.0")
        for argument in command
    ]
    if install_command:
        install = await sandbox.create_command(
            command=install_command[0],
            args=install_command[1:],
            cwd=working_directory,
            kill_after=600,
        )
        install_status = await install.wait()
        if install_status != 0:
            raise PreviewLaunchError(
                f"Preview dependency installation failed with exit code {install_status}"
            )

    await sandbox.update(ports=[port])
    command_process = None
    try:
        command_process = await sandbox.create_command(
            command=args[0],
            args=args[1:],
            cwd=working_directory,
            env={"PORT": str(port), "HOST": "0.0.0.0"},
        )
        await command_process.refresh()
        if command_process.returncode is not None:
            raise PreviewLaunchError(
                f"Preview command exited with code {command_process.returncode}"
            )
        route = next(
            (route for route in sandbox.routes if route.port == port),
            None,
        )
        if route is None:
            raise PreviewLaunchError("Vercel did not provide a URL for the preview port")
    except BaseException:
        try:
            if command_process and command_process.returncode is None:
                await command_process.terminate()
        finally:
            await sandbox.update(ports=[])
        raise

    return {
        "url": route.url,
        "port": port,
        "command_id": command_process.id,
        "command": command,
        "install_command": install_command,
        "cwd": working_directory,
    }


async def stop_sandbox_preview(sandbox, preview: dict | None):
    if preview:
        command_id = preview.get("command_id")
        if not isinstance(command_id, str) or not command_id:
            raise PreviewLaunchError("Stored preview command ID is invalid")
        command = await sandbox.get_command(command_id)
        await command.refresh()
        if command.returncode is None:
            await command.terminate()
    await sandbox.update(ports=[])


def register_preview_tools(mcp: FastMCP, sandbox, preview_state: dict):
    @mcp.tool()
    async def start_preview(
        command: list[str],
        cwd: str = ".",
        install_command: list[str] | None = None,
    ) -> dict:
        """Start the project in this sandbox and return its browser preview URL."""

        if preview_state.get("preview"):
            raise ValueError("A project preview is already running")
        preview = await start_sandbox_preview(
            sandbox,
            command,
            cwd=cwd,
            install_command=install_command,
        )
        preview_state["preview"] = preview
        preview_state["stop_requested"] = False
        return preview

    @mcp.tool()
    async def stop_preview() -> dict:
        """Stop the project's running preview and release its exposed port."""

        preview = preview_state.get("preview")
        await stop_sandbox_preview(sandbox, preview)
        preview_state["preview"] = None
        preview_state["stop_requested"] = True
        return {"preview": None}

    @mcp.tool()
    async def preview_status() -> dict:
        """Return the project's current preview state."""

        return {"preview": preview_state.get("preview")}
