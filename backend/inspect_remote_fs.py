import asyncio
from sandbox.manager import remote_sandbox

async def main():
    async with remote_sandbox() as sandbox:
        fs = sandbox.fs
        print("FILESYSTEM TYPE:", type(fs))
        print("FILESYSTEM METHODS:", [x for x in dir(fs) if not x.startswith("_")])

asyncio.run(main())