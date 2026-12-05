import json
import os
import re
from pathlib import Path
from contextlib import asynccontextmanager

from mcp.server.fastmcp import FastMCP

from taut_mcp.server.tools.browser import BrowserCompanion, register_browser_tools
from taut_mcp.server.tools.files import register_file_tools
from taut_mcp.server.tools.github import register_github_tools
from taut_mcp.server.tools.web import register_web_tools


@asynccontextmanager
async def lifespan(server: FastMCP):
    project_id = os.getenv("TAUT_PROJECT_ID")
    if not project_id or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", project_id):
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
        raise RuntimeError("TAUT_WORKSPACE_PATH must be scoped to TAUT_PROJECT_ID")
    workspace_root.mkdir(parents=True, exist_ok=True)

    try:
        selected_files = json.loads(os.getenv("TAUT_SELECTED_FILES", "[]"))
    except json.JSONDecodeError as exc:
        raise RuntimeError("TAUT_SELECTED_FILES must be valid JSON") from exc
    if not isinstance(selected_files, list) or not all(
        isinstance(path, str) for path in selected_files
    ):
        raise RuntimeError("TAUT_SELECTED_FILES must be a list of file paths")

    browser_enabled = os.getenv("TAUT_BROWSER_ENABLED", "false").lower() == "true"
    preview_url = os.getenv("TAUT_BROWSER_PREVIEW_URL", "")
    web_enabled = os.getenv("TAUT_WEB_ENABLED", "false").lower() == "true"

    browser_companion = None
    try:
        register_file_tools(server, workspace_root, selected_files)
        register_github_tools(server, workspace_root)
        if web_enabled:
            register_web_tools(server)
        if browser_enabled:
            if not preview_url:
                raise RuntimeError(
                    "TAUT_BROWSER_PREVIEW_URL is required for browser tools"
                )
            browser_companion = await BrowserCompanion.start(preview_url)
            register_browser_tools(server, browser_companion)
        yield
    finally:
        if browser_companion is not None:
            await browser_companion.close()


mcp = FastMCP(
    "TAUT Local Workspace MCP",
    lifespan=lifespan,
)


def main():
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
