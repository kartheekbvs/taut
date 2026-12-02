import asyncio
from sandbox.manager import remote_sandbox


async def main():
    async with remote_sandbox() as sandbox:
        fs = sandbox.fs

        await fs.mkdir("/workspace", recursive=True)
        await fs.write_text("/workspace/hello.txt", "TAUT SDK filesystem works!")

        content = await fs.read_text("/workspace/hello.txt")
        exists = await fs.exists("/workspace/hello.txt")

        print("FILE EXISTS:", exists)
        print("FILE CONTENT:", content)


if __name__ == "__main__":
    asyncio.run(main())
