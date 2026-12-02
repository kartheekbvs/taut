
from pathlib import PurePosixPath


class RemoteWorkspace:
    def __init__(self, sandbox, root: str = "/workspace"):
        self.sandbox = sandbox
        self.fs = sandbox.fs
        self.root = PurePosixPath(root)

    async def initialize(self):
        await self.fs.mkdir(str(self.root), recursive=True)

    async def replace_files(self, files: dict[str, bytes]):
        if not isinstance(files, dict):
            raise ValueError("Remote workspace files must be a mapping")
        prepared = []
        for path, content in files.items():
            if not isinstance(path, str) or not isinstance(content, bytes):
                raise ValueError("Remote workspace paths and contents are invalid")
            target = self._resolve(path)
            prepared.append((target, content))

        await self.fs.remove(
            str(self.root),
            recursive=True,
            missing_ok=True,
        )
        await self.initialize()
        for target, content in prepared:
            parent = str(PurePosixPath(target).parent)
            await self.fs.mkdir(parent, recursive=True)
            await self.fs.write_bytes(target, content)

    def _resolve(self, path: str) -> str:
        relative = PurePosixPath(path)

        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe workspace path: {path}")

        if not path or path == ".":
            return str(self.root)

        return str(self.root / relative)

    async def write_file(self, path: str, content: str):
        target = self._resolve(path)
        parent = str(PurePosixPath(target).parent)

        await self.fs.mkdir(parent, recursive=True)
        await self.fs.write_text(target, content)

    async def read_file(self, path: str) -> str:
        return await self.fs.read_text(self._resolve(path))

    async def exists(self, path: str) -> bool:
        return await self.fs.exists(self._resolve(path))

    async def list_dir(self, path: str = "."):
        return await self.fs.listdir(self._resolve(path))

    async def delete(self, path: str, recursive: bool = False):
        await self.fs.remove(
            self._resolve(path),
            recursive=recursive,
            missing_ok=True,
        )
