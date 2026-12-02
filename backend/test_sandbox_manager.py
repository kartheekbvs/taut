import asyncio

from sandbox.manager import get_project_sandbox


async def main():

    async with get_project_sandbox("manager-test-001") as (sandbox, created):

        print("Created:", created)

        await sandbox.fs.mkdir("/workspace", recursive=True)

        await sandbox.fs.write_text(
            "/workspace/test.txt",
            "TAUT sandbox is working!",
        )

        content = await sandbox.fs.read_text("/workspace/test.txt")

        print("File content:", content)


asyncio.run(main())