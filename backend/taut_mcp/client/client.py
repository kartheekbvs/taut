
import asyncio
import os
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():

    project_id = "mcp-inspect-001"

    # Create the workspace
    workspace = Path.cwd() / "workspaces" / project_id
    workspace.mkdir(parents=True, exist_ok=True)

    server_params = StdioServerParameters(
        command="uv",
        args=[
            "run",
            "python",
            "-m",
            "taut_mcp.server.server",
        ],
        env={
            **os.environ,
            "TAUT_PROJECT_ID": project_id,
            "TAUT_WORKSPACE_PATH": str(workspace.resolve()),
            "TAUT_WEB_ENABLED": "true",
        },
        cwd=os.getcwd(),
    )

    async with stdio_client(server_params) as (read, write):

        async with ClientSession(read, write) as session:

            await session.initialize()

            print("Connected to MCP server!")

            response = await session.list_tools()

            print("\nAvailable tools:")

            for tool in response.tools:
                print(f"- {tool.name}")
                print(f"  Description: {tool.description}")


if __name__ == "__main__":
    asyncio.run(main())
