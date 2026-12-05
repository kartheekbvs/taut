
import json
import os
import re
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


@asynccontextmanager
async def lifespan(server: FastMCP):

    print("[TAUT MCP] Starting MCP server...", flush=True)

    # --------------------------------------------------
    # 1. Project validation
    # --------------------------------------------------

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

    print(f"[TAUT MCP] Project: {project_id}", flush=True)
    print(f"[TAUT MCP] Workspace: {workspace_root}", flush=True)

    # --------------------------------------------------
    # 2. Selected files
    # --------------------------------------------------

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

    # --------------------------------------------------
    # 3. Plugin configuration
    # --------------------------------------------------

    browser_enabled = (
        os.getenv("TAUT_BROWSER_ENABLED", "false").lower() == "true"
    )

    web_enabled = (
        os.getenv("TAUT_WEB_ENABLED", "false").lower() == "true"
    )

    preview_url = os.getenv("TAUT_BROWSER_PREVIEW_URL", "")

    print("[TAUT MCP] Plugin configuration:", flush=True)
    print(f"  Browser enabled: {browser_enabled}", flush=True)
    print(f"  Web enabled: {web_enabled}", flush=True)

    # --------------------------------------------------
    # 4. Register tools
    # --------------------------------------------------

    browser_companion = None

    try:

        # File tools
        print("[TAUT MCP] Registering file tools...", flush=True)

        register_file_tools(
            server,
            workspace_root,
            selected_files,
        )

        print("[TAUT MCP] File tools registered", flush=True)

        # GitHub tools
        print("[TAUT MCP] Registering GitHub tools...", flush=True)

        register_github_tools(
            server,
            workspace_root,
        )

        print("[TAUT MCP] GitHub tools registered", flush=True)

        # Web tools
        if web_enabled:

            print("[TAUT MCP] Registering Web tools...", flush=True)

            register_web_tools(server)

            print(
                "[TAUT MCP] Web tools registered successfully",
                flush=True,
            )

        else:

            print(
                "[TAUT MCP] Web tools are disabled",
                flush=True,
            )

        # Browser tools
        if browser_enabled:

            if not preview_url:
                raise RuntimeError(
                    "TAUT_BROWSER_PREVIEW_URL is required for browser tools"
                )

            print(
                "[TAUT MCP] Starting browser companion...",
                flush=True,
            )

            browser_companion = await BrowserCompanion.start(
                preview_url
            )

            register_browser_tools(
                server,
                browser_companion,
            )

            print(
                "[TAUT MCP] Browser tools registered",
                flush=True,
            )

        # Start server
        print(
            "[TAUT MCP] MCP server ready",
            flush=True,
        )

        yield

    finally:

        if browser_companion is not None:

            print(
                "[TAUT MCP] Closing browser companion...",
                flush=True,
            )

            await browser_companion.close()

        print(
            "[TAUT MCP] MCP server shutting down",
            flush=True,
        )


# --------------------------------------------------
# MCP server
# --------------------------------------------------

mcp = FastMCP(
    "TAUT Local Workspace MCP",
    lifespan=lifespan,
)


def main():

    print("[TAUT MCP] Initializing stdio transport...", flush=True)

    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
