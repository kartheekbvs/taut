import asyncio
from runpy import run_path
from sandbox.manager import get_project_sandbox

resolve_path = run_path("mcp/server/tools/files.py")["resolve_path"]

async def main():
    async with get_project_sandbox("mcp-inspect-001") as (sandbox, created):
        print("Sandbox created:", created)
        # 1. Write
        target = resolve_path("demo/hello.py")
        await sandbox.fs.mkdir("/workspace/demo", recursive=True)
        await sandbox.fs.write_text(target, "print('Hello from TAUT!')")
        print("\nWrite: successful")
        # 2. Read
        content = await sandbox.fs.read_text(target)
        print("\nRead:")
        print(content)
        # 3. List
        entries = await sandbox.fs.listdir("/workspace")
        print("\nList workspace:")
        for entry in entries:
            print(entry)
            print(entry.model_dump())
        # 4. Path traversal
        print("\nSecurity test:")
        try:
            resolve_path("../etc/passwd")
        except ValueError as error:
            print("Blocked:", error)

asyncio.run(main())