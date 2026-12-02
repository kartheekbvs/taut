import asyncio

from sandbox.manager import remote_sandbox
from sandbox.workspace import RemoteWorkspace


async def main():
    async with remote_sandbox() as sandbox:
        workspace = RemoteWorkspace(sandbox)

        await workspace.initialize()
        await workspace.write_file("src/main.py", "print('Hello TAUT!')\n")
        await workspace.write_file("README.md", "# TAUT remote project")

        content = await workspace.read_file("src/main.py")
        entries = await workspace.list_dir(".")

        print("FILE CONTENT:", content)
        print("ROOT ENTRIES:", [entry.path for entry in entries])
        print("README EXISTS:", await workspace.exists("README.md"))

        try:
            workspace._resolve("../escape.txt")
        except ValueError as exc:
            print("PATH PROTECTION:", exc)


if __name__ == "__main__":
    asyncio.run(main())
