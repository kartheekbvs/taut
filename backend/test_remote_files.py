import asyncio
from sandbox.manager import remote_sandbox


async def main():
    async with remote_sandbox() as sandbox:
        print("SANDBOX:", sandbox.name)

        write_result = await sandbox.run_command(
            "bash",
            args=[
                "-c",
                "mkdir -p /workspace && echo 'TAUT remote workspace file' > /workspace/hello.txt",
            ],
            capture_output=True,
        )

        print("WRITE EXIT:", write_result.returncode)

        read_result = await sandbox.run_command(
            "cat",
            args=["/workspace/hello.txt"],
            capture_output=True,
        )

        print("READ EXIT:", read_result.returncode)
        print("FILE CONTENT:", read_result.stdout.decode() if read_result.stdout else "")


if __name__ == "__main__":
    asyncio.run(main())
