
import json
import os
import re
import sys
from pathlib import Path
from contextlib import asynccontextmanager

from mcp.server.fastmcp import FastMCP

from taut_mcp.server.tools.browser import (
    BrowserCompanion,
    register_browser_tools,
)
from taut_mcp.server.tools.files import register_file_tools
from taut_mcp.server.tools.github import register_github_tools
from taut_mcp.server.tools.web import register_web_tools


def log(message: str):
    """Write debug messages to stderr, never stdout."""
    print(message, file=sys.stderr, flush=True)


@asynccontextmanager
async def lifespan(server: FastMCP):

    log("[TAUT MCP] Starting MCP server...")

    # 1. Project validation

    project_id = os.getenv("TAUT_PROJECT_ID")

    if not project_id or not re.fullmatch(
        r"[A-Za-z0-9_-]{1,128}", project_id
    ):
        raise RuntimeError("TAUT_PROJECT_ID is missing or invalid")

    workspace_value = os.getenv("TAUT_WORKSPACE_PATH")

    if not workspace_value:
        raise RuntimeError("TAUT_WORKSPACE_PATH is missing")

    workspace_root = Path(workspace_value)

    if not workspace_root.is_absolute():
        raise RuntimeError("TAUT_WORKSPACE_PATH must be absolute")

    workspace_root = workspace_root.resolve()

    if (
        workspace_root.name != project_id
        or workspace_root.parent.name.casefold() != "workspaces"
    ):
        raise RuntimeError(
            "TAUT_WORKSPACE_PATH must be scoped to TAUT_PROJECT_ID"
        )

    workspace_root.mkdir(parents=True, exist_ok=True)

    log(f"[TAUT MCP] Project: {project_id}")
    log(f"[TAUT MCP] Workspace: {workspace_root}")

    # 2. Selected files

    try:
        selected_files = json.loads(
            os.getenv("TAUT_SELECTED_FILES", "[]")
        )
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            "TAUT_SELECTED_FILES must be valid JSON"
        ) from exc

    if not isinstance(selected_files, list) or not all(
        isinstance(path, str) for path in selected_files
    ):
        raise RuntimeError(
            "TAUT_SELECTED_FILES must be a list of file paths"
        )

    # 3. Plugin configuration

    browser_enabled = (
        os.getenv("TAUT_BROWSER_ENABLED", "false").lower() == "true"
    )

    web_enabled = (
        os.getenv("TAUT_WEB_ENABLED", "false").lower() == "true"
    )

    preview_url = os.getenv("TAUT_BROWSER_PREVIEW_URL", "")

    log("[TAUT MCP] Plugin configuration:")
    log(f"  Browser enabled: {browser_enabled}")
    log(f"  Web enabled: {web_enabled}")

    browser_companion = None

    try:

        # 4. Register file tools

        log("[TAUT MCP] Registering file tools...")

        register_file_tools(
            server,
            workspace_root,
            selected_files,
        )

        log("[TAUT MCP] File tools registered")

        # 5. Register GitHub tools

        log("[TAUT MCP] Registering GitHub tools...")

        register_github_tools(
            server,
            workspace_root,
        )

        log("[TAUT MCP] GitHub tools registered")

        # 6. Register Web tools

        if web_enabled:

            log("[TAUT MCP] Registering Web tools...")

            register_web_tools(server)

            log("[TAUT MCP] Web tools registered successfully")

        else:

            log("[TAUT MCP] Web tools are disabled")

        # 7. Register Browser tools

        if browser_enabled:

            if not preview_url:
                raise RuntimeError(
                    "TAUT_BROWSER_PREVIEW_URL is required for browser tools"
                )

            log("[TAUT MCP] Starting browser companion...")

            browser_companion = await BrowserCompanion.start(
                preview_url
            )

            register_browser_tools(
                server,
                browser_companion,
            )

            log("[TAUT MCP] Browser tools registered")

        log("[TAUT MCP] MCP server ready")

        yield

    finally:

        if browser_companion is not None:
            await browser_companion.close()

        log("[TAUT MCP] MCP server shutting down")


mcp = FastMCP(
    "TAUT Local Workspace MCP",
    lifespan=lifespan,
)


def main():
    log("[TAUT MCP] Initializing stdio transport...")
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
