"""A localhost stand-in for the served arm, for the capture client, driver and timing tests."""

import json
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, NamedTuple


class FakeRequest(NamedTuple):
    path: str
    query: str
    body: dict[str, Any] | None  # None when the request had no body


class FakeChatServer:
    """on_chat(body) returns the reply JSON (raising gives HTTP 500); on_flush()
    returns whether the flush succeeded (False gives HTTP 400)."""

    def __init__(
        self,
        *,
        on_chat: Callable[[dict], dict],
        on_flush: Callable[[], bool] = lambda: True,
    ):
        self.requests: list[FakeRequest] = []
        self._on_chat = on_chat
        self._on_flush = on_flush
        self._server: ThreadingHTTPServer
        self._thread: threading.Thread
        self.url = ""

    def __enter__(self) -> "FakeChatServer":
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                fake._handle(self)

            def do_POST(self):
                fake._handle(self)

            def log_message(self, format, *args):
                pass

        # Port 0: the OS picks an ephemeral port, never a served arm's.
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()

    def _handle(self, handler: BaseHTTPRequestHandler) -> None:
        url = urllib.parse.urlsplit(handler.path)
        raw = handler.rfile.read(int(handler.headers.get("Content-Length", 0)))
        body = json.loads(raw) if raw else None
        self.requests.append(FakeRequest(path=url.path, query=url.query, body=body))
        status, reply = self._respond(path=url.path, body=body)
        payload = json.dumps(reply).encode()
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(payload)))
        handler.end_headers()
        handler.wfile.write(payload)

    def _respond(self, *, path: str, body: Any) -> tuple[int, Any]:
        try:
            if path == "/v1/chat/completions":
                return 200, self._on_chat(body)
            if path == "/flush_cache":
                ok = self._on_flush()
                return (200, "Cache flushed.") if ok else (400, "Flush cache failed.")
        except Exception as error:  # a test callback's failure is the HTTP error
            return 500, {"error": str(error)}
        return 404, {"error": f"no route {path}"}
