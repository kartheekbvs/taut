import base64
import concurrent.futures
import hmac
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from PyQt6.QtCore import (
    QByteArray,
    QBuffer,
    QIODevice,
    QObject,
    QTimer,
    Qt,
    QUrl,
    pyqtSignal,
)
from PyQt6.QtWebEngineCore import QWebEnginePage
from PyQt6.QtWebEngineWidgets import QWebEngineView
from PyQt6.QtWidgets import QApplication, QMainWindow


class InspectablePage(QWebEnginePage):
    def __init__(self, preview_url: str, parent=None):
        super().__init__(parent)
        preview = urlsplit(preview_url)
        self.preview_origin = (preview.scheme, preview.netloc)
        self.console_errors = []

    def acceptNavigationRequest(self, url, navigation_type, is_main_frame):
        target = urlsplit(url.toString())
        if is_main_frame and (
            target.scheme,
            target.netloc,
        ) != self.preview_origin:
            return False
        return super().acceptNavigationRequest(url, navigation_type, is_main_frame)

    def javaScriptConsoleMessage(self, level, message, line_number, source_id):
        if level == QWebEnginePage.JavaScriptConsoleMessageLevel.ErrorMessageLevel:
            self.console_errors.append({
                "message": message,
                "line": line_number,
                "source": source_id,
            })
            self.console_errors = self.console_errors[-100:]


class RequestBridge(QObject):
    requested = pyqtSignal(object)


class BrowserWindow(QMainWindow):
    def __init__(self, preview_url: str):
        super().__init__()
        self.preview_url = preview_url
        self.preview_origin = urlsplit(preview_url)
        self.pending_navigation = None
        self.bridge = RequestBridge()
        self.bridge.requested.connect(self.handle_request)
        self.view = QWebEngineView(self)
        self.page = InspectablePage(preview_url, self.view)
        self.view.setPage(self.page)
        self.setCentralWidget(self.view)
        self.setWindowTitle("TAUT Agent Browser")
        self.resize(1280, 800)
        self.view.loadFinished.connect(self.navigation_finished)
        self.view.setUrl(QUrl(preview_url))

    @staticmethod
    def _resolve(future, result):
        if not future.done():
            future.set_result(result)

    def navigation_finished(self, loaded):
        if not loaded:
            self.page.console_errors.append({
                "message": "Page navigation failed to load",
                "line": None,
                "source": "navigation",
            })
            self.page.console_errors = self.page.console_errors[-100:]
        future = self.pending_navigation
        self.pending_navigation = None
        if future is not None:
            self._resolve(future, {
                "url": self.page.url().toString(),
                "loaded": bool(loaded),
            })

    def handle_request(self, request):
        action, arguments, future = request
        if future.done():
            return
        if action == "navigate":
            url = arguments.get("url")
            target = urlsplit(url) if isinstance(url, str) else None
            if (
                target is None
                or target.scheme not in {"http", "https"}
                or (target.scheme, target.netloc)
                != (self.preview_origin.scheme, self.preview_origin.netloc)
            ):
                future.set_exception(ValueError("Navigation is restricted to the preview origin"))
                return
            if self.pending_navigation is not None:
                self._resolve(
                    self.pending_navigation,
                    {"url": self.page.url().toString(), "loaded": False},
                )
            self.pending_navigation = future
            QTimer.singleShot(30000, lambda: self.navigation_timeout(future))
            self.view.setUrl(QUrl(url))
            return

        if action == "inspect":
            script = (
                "(() => ({title: document.title, url: location.href, "
                "text: (document.body ? document.body.innerText : '').slice(0, 12000)}))()"
            )
            self.page.runJavaScript(
                script,
                lambda result: self._resolve(future, result or {}),
            )
            return

        if action == "click":
            selector = json.dumps(arguments.get("selector", ""))
            script = (
                "(() => { const element = document.querySelector("
                f"{selector}); if (!element) return {json.dumps({'clicked': False, 'reason': 'not found'})}; "
                "const style = getComputedStyle(element); "
                "const rect = element.getBoundingClientRect(); "
                "if (!rect.width || !rect.height || style.visibility === 'hidden' || "
                "style.display === 'none') return "
                f"{json.dumps({'clicked': False, 'reason': 'not visible'})}; "
                "element.click(); return {clicked: true}; })()"
            )
            self.page.runJavaScript(
                script,
                lambda result: self._resolve(future, result or {"clicked": False}),
            )
            return

        if action == "errors":
            self._resolve(future, {"errors": list(self.page.console_errors)})
            return

        if action == "screenshot":
            image = self.view.grab().scaled(
                1600,
                1000,
                aspectRatioMode=Qt.AspectRatioMode.KeepAspectRatio,
                transformMode=Qt.TransformationMode.SmoothTransformation,
            )
            data = QByteArray()
            buffer = QBuffer(data)
            if not buffer.open(QIODevice.OpenModeFlag.WriteOnly):
                future.set_exception(RuntimeError("Could not allocate screenshot buffer"))
                return
            if not image.save(buffer, "JPEG", 75):
                buffer.close()
                future.set_exception(RuntimeError("Could not encode browser screenshot"))
                return
            buffer.close()
            self._resolve(future, {
                "mime_type": "image/jpeg",
                "image_base64": base64.b64encode(bytes(data)).decode("ascii"),
            })
            return

        future.set_exception(ValueError(f"Unknown browser action: {action}"))

    def navigation_timeout(self, future):
        if self.pending_navigation is future:
            self.pending_navigation = None
            self._resolve(future, {
                "url": self.page.url().toString(),
                "loaded": False,
                "timed_out": True,
            })


class BrowserRequestHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/health":
            self._send_json(404, {"detail": "Not found"})
            return
        self._send_json(200, {"ready": True})

    def do_POST(self):
        if self.path != "/action":
            self._send_json(404, {"detail": "Not found"})
            return
        provided = self.headers.get("Authorization", "")
        expected = f"Bearer {self.server.control_token}"
        if not hmac.compare_digest(provided, expected):
            self._send_json(401, {"detail": "Invalid browser control token"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 65536:
                raise ValueError("Invalid request size")
            request = json.loads(self.rfile.read(length))
            if not isinstance(request, dict):
                raise ValueError("Invalid browser action request")
            action = request.get("action")
            arguments = request.get("arguments", {})
            if not isinstance(action, str) or not isinstance(arguments, dict):
                raise ValueError("Invalid browser action request")
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(400, {"detail": str(exc)})
            return

        result = concurrent.futures.Future()
        self.server.bridge.requested.emit((action, arguments, result))
        try:
            value = result.result(timeout=35)
        except concurrent.futures.TimeoutError:
            self._send_json(504, {"detail": "Browser action timed out"})
        except (RuntimeError, ValueError) as exc:
            self._send_json(400, {"detail": str(exc)})
        else:
            self._send_json(200, value)

    def _send_json(self, status: int, value):
        body = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, _format, *_args):
        return


def main():
    host = os.getenv("TAUT_BROWSER_CONTROL_HOST", "127.0.0.1")
    port = int(os.environ["TAUT_BROWSER_CONTROL_PORT"])
    token = os.environ["TAUT_BROWSER_CONTROL_TOKEN"]
    preview_url = os.environ["TAUT_BROWSER_PREVIEW_URL"]
    if host != "127.0.0.1" or not token or not preview_url:
        raise RuntimeError("Browser companion configuration is incomplete")

    app = QApplication(sys.argv)
    window = BrowserWindow(preview_url)
    server = ThreadingHTTPServer((host, port), BrowserRequestHandler)
    server.control_token = token
    server.bridge = window.bridge
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    window.show()
    try:
        return app.exec()
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=2)


if __name__ == "__main__":
    raise SystemExit(main())
