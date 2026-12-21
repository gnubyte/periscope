"""A stand-in OpenAI-compatible server for tests: it plays the teacher and the target model.

    with StubOpenAI(handler) as srv:          # handler(body: dict) -> str (the reply text) or dict (a full response)
        Teacher(base_url=srv.url, model="teacher").ask("hi")
    srv.requests                              # every request body it got

`StubOpenAI.scripted(rules)` builds a handler from (substring, reply) rules matched against the last user message.
It also answers GET /models with `models`.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class StubOpenAI:
    def __init__(self, handler, models=("teacher", "target")):
        self.handler = handler
        self.models = list(models)
        self.requests: list[dict] = []
        stub = self

        class H(BaseHTTPRequestHandler):
            def _send(self, code, obj):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):  # noqa: N802
                if self.path.rstrip("/").endswith("/models"):
                    self._send(200, {"object": "list", "data": [{"id": m, "object": "model"} for m in stub.models]})
                else:
                    self._send(404, {"error": {"message": "not found"}})

            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0) or b"{}")
                stub.requests.append(body)
                try:
                    out = stub.handler(body)
                except Exception as e:  # noqa: BLE001
                    self._send(500, {"error": {"message": str(e)}})
                    return
                if isinstance(out, tuple):   # (status, payload)
                    self._send(out[0], out[1])
                    return
                if isinstance(out, dict):
                    self._send(200, out)
                    return
                self._send(200, {"id": "chatcmpl-stub", "object": "chat.completion", "model": body.get("model"),
                                 "choices": [{"index": 0, "message": {"role": "assistant", "content": out},
                                              "finish_reason": "stop"}]})

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *a):
        self.server.shutdown()
        self.server.server_close()

    @staticmethod
    def last_user(body: dict) -> str:
        for m in reversed(body.get("messages") or []):
            if m.get("role") == "user":
                c = m.get("content")
                if isinstance(c, list):
                    return "\n".join(p.get("text", "") for p in c if isinstance(p, dict))
                return c or ""
        return ""

    @classmethod
    def scripted(cls, rules, default="I don't know."):
        """A handler from [(substring, reply)…]: the first rule whose substring is in the last user message wins.
        A reply may be a callable taking the body."""
        def handler(body):
            text = cls.last_user(body)
            for needle, reply in rules:
                if needle in text:
                    return reply(body) if callable(reply) else reply
            return default
        return handler
