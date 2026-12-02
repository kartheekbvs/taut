import asyncio
import os
import secrets
import socket
import subprocess
import sys
import time
from urllib.parse import urlsplit

import httpx
from mcp.server.fastmcp import FastMCP


BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


class BrowserToolError(RuntimeError):
    pass


class BrowserCompanion:
    def __init__(self, process, port: int, token: str, preview_url: str):
        self.process = process
        self.port = port
        self.token = token
        self.preview_url = preview_url
        self.client = httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{port}",
            headers={"Authorization": f"Bearer {token}"},
            timeout=httpx.Timeout(30.0, connect=2.0),
        )

    @classmethod
    async def start(cls, preview_url: str):
        port = cls._available_port()
        token = secrets.token_urlsafe(32)
        env = {
            key: value
            for key, value in os.environ.items()
            if key.upper() in {
                "APPDATA",
                "HOME",
                "LOCALAPPDATA",
                "PATH",
                "QT_QPA_PLATFORM",
                "SYSTEMROOT",
                "TEMP",
                "TMP",
                "USERPROFILE",
                "WINDIR",
            }
        }
        env.update({
            "TAUT_BROWSER_CONTROL_HOST": "127.0.0.1",
            "TAUT_BROWSER_CONTROL_PORT": str(port),
            "TAUT_BROWSER_CONTROL_TOKEN": token,
            "TAUT_BROWSER_PREVIEW_URL": preview_url,
        })
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        process = subprocess.Popen(
            [sys.executable, "-m", "taut_mcp.browser_app"],
            cwd=BACKEND_DIR,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=flags,
        )
        companion = cls(process, port, token, preview_url)
        try:
            await companion._wait_until_ready()
        except (BrowserToolError, OSError, httpx.HTTPError, asyncio.CancelledError):
            await companion.close()
            raise
        return companion

    @staticmethod
    def _available_port():
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            return sock.getsockname()[1]

    async def _wait_until_ready(self):
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                details = b""
                if self.process.stderr:
                    details = await asyncio.to_thread(self.process.stderr.read)
                message = details.decode("utf-8", errors="replace").strip()
                raise BrowserToolError(
                    "PyQt6 browser companion failed to start"
                    + (f": {message}" if message else "")
                )
            try:
                response = await self.client.get("/health")
                if response.status_code == 200:
                    return
            except httpx.HTTPError:
                await asyncio.sleep(0.2)
        raise BrowserToolError("Timed out waiting for the PyQt6 browser companion")

    async def call(self, action: str, **arguments):
        try:
            response = await self.client.post(
                "/action",
                json={"action": action, "arguments": arguments},
            )
        except httpx.HTTPError as exc:
            raise BrowserToolError(f"Browser companion request failed: {exc}") from exc
        if response.status_code != 200:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise BrowserToolError(f"Browser action failed: {detail}")
        return response.json()

    async def close(self):
        await self.client.aclose()
        if self.process.poll() is None:
            self.process.terminate()
            try:
                await asyncio.to_thread(self.process.wait, 5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                await asyncio.to_thread(self.process.wait)
        if self.process.stderr:
            self.process.stderr.close()


def _same_origin(url: str, preview_url: str):
    target = urlsplit(url)
    preview = urlsplit(preview_url)
    if target.scheme not in {"http", "https"} or not target.netloc:
        return False
    return (target.scheme, target.netloc) == (preview.scheme, preview.netloc)


def register_browser_tools(mcp: FastMCP, companion: BrowserCompanion):
    @mcp.tool()
    async def browser_navigate(url: str) -> dict:
        """Navigate the project browser within the current preview origin."""

        if not isinstance(url, str) or not _same_origin(url, companion.preview_url):
            raise ValueError("Browser navigation is restricted to this project's preview origin")
        return await companion.call("navigate", url=url)

    @mcp.tool()
    async def browser_click(selector: str) -> dict:
        """Click a visible project-preview element using its CSS selector."""

        if not isinstance(selector, str) or not selector.strip() or len(selector) > 512:
            raise ValueError("A non-empty CSS selector of at most 512 characters is required")
        return await companion.call("click", selector=selector)

    @mcp.tool()
    async def browser_inspect() -> dict:
        """Read the current preview page title, URL, and visible text."""

        return await companion.call("inspect")

    @mcp.tool()
    async def browser_console_errors() -> dict:
        """Return JavaScript console errors and page load failures."""

        return await companion.call("errors")

    @mcp.tool()
    async def browser_screenshot() -> dict:
        """Capture a JPEG screenshot of the current project preview."""

        return await companion.call("screenshot")
