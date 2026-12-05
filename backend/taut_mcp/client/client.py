import asyncio
import os

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():

    project_id = "mcp-inspect-001"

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

            result = await session.call_tool(
                "list_files",
                arguments={"path": "."},
            )

            print("\nWorkspace files:")
            print(result)


if __name__ == "__main__":
    asyncio.run(main())
