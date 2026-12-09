"""A tiny fake Ollama server for automated tests.

It speaks the same HTTP API as Ollama (/api/version, /api/tags, /api/ps,
/api/chat) but returns predictable answers instantly, so the tests can run
anywhere without downloading a model. Every chat request it receives is
recorded, so tests can check exactly which messages the app sent.

Special model names trigger special behaviour:
    fake:chat       normal model; replies "Echo: <last user message>"
    fake:slow       streams 200 words slowly (for the Stop test)
    fake:thinker    sends "thinking" chunks before the answer
    fake:nothink    rejects the `think` flag like older non-reasoning models
    fake:broken     fails in the middle of the reply
    fake:empty      finishes without producing any text
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

INSTALLED = ["fake:chat", "fake:slow", "fake:thinker", "fake:nothink", "fake:broken", "fake:empty", "fake:cloud"]


class FakeOllama:
    def __init__(self):
        self.requests: list = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.closed_early = threading.Event()  # set when a client hangs up mid-stream

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()

    def chat_requests(self) -> list:
        return [r for r in self.requests if r["path"] == "/api/chat"]

    def _handler(self):
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):  # keep test output quiet
                pass

            def _json(self, status, data):
                body = json.dumps(data).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/api/version":
                    return self._json(200, {"version": "0.0.0-fake"})
                if self.path == "/api/tags":
                    return self._json(200, {"models": [
                        {"name": name, "size": 2_000_000_000,
                         "details": {"parameter_size": "3.2B", "quantization_level": "Q4_K_M", "family": "fake"}}
                        for name in INSTALLED
                    ]})
                if self.path == "/api/ps":
                    return self._json(200, {"models": [
                        {"name": "fake:chat", "size": 2_500_000_000, "size_vram": 2_500_000_000, "context_length": 4096}
                    ]})
                return self._json(404, {"error": "not found"})

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(length) or b"{}")
                fake.requests.append({"path": self.path, "payload": payload})
                if self.path != "/api/chat":
                    return self._json(404, {"error": "not found"})

                model = payload.get("model", "")
                if model not in INSTALLED:
                    return self._json(404, {"error": f'model "{model}" not found, try pulling it first'})
                if model == "fake:nothink" and "think" in payload:
                    return self._json(400, {"error": f'"{model}" does not support thinking'})

                messages = payload.get("messages", [])
                last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")

                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()

                def send(obj):
                    data = (json.dumps(obj) + "\n").encode()
                    self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
                    self.wfile.flush()

                def chunk(text="", thinking="", done=False, **extra):
                    msg = {"role": "assistant", "content": text}
                    if thinking:
                        msg["thinking"] = thinking
                    return {"model": model, "message": msg, "done": done, **extra}

                try:
                    if model == "fake:empty":
                        send(chunk(done=True, eval_count=0, eval_duration=1))
                    elif model == "fake:broken":
                        send(chunk("Partial "))
                        send(chunk("answer"))
                        send({"error": "model runner crashed"})
                    else:
                        if model == "fake:thinker":
                            for word in ["Let", " me", " think."]:
                                send(chunk(thinking=word))
                        words = ([f"word{i} " for i in range(200)] if model == "fake:slow"
                                 else ["Echo: "] + [w + " " for w in last_user.split()])
                        delay = 0.03 if model == "fake:slow" else 0
                        for word in words:
                            send(chunk(word))
                            if delay:
                                time.sleep(delay)
                        send(chunk(done=True, done_reason="stop", total_duration=1_500_000_000,
                                   load_duration=200_000_000, prompt_eval_count=42,
                                   prompt_eval_duration=100_000_000, eval_count=len(words),
                                   eval_duration=500_000_000))
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    fake.closed_early.set()

        return Handler
