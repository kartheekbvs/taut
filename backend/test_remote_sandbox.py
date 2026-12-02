import asyncio
from sandbox.manager import remote_sandbox


async def main():
    async with remote_sandbox() as sandbox:
        print("SANDBOX CREATED:", sandbox.name)

        result = await sandbox.run_command(
            "python",
            args=["-c", "print('Hello from TAUT remote sandbox!')"],
            capture_output=True,
        )

        print("EXIT CODE:", result.returncode)
        print("STDOUT:", result.stdout.decode() if result.stdout else "")
        print("STDERR:", result.stderr.decode() if result.stderr else "")


if __name__ == "__main__":
    asyncio.run(main())
