"""Transport checks against a local scripted HTTP server. No model required."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Thread
import time
import unittest
from unittest.mock import patch

from prefillscope.stream import stream

_START = b': ping\r\n\r\ndata: {"choices":[{"delta":{"role":"assistant","content":""}}]}\n\n'
_TEXT = b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
_USAGE = b'data: {"choices":[],\ndata: "usage":{"completion_tokens":7}}\n\n'
_DONE = b'data: [DONE]\n\n'


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        server = self.server
        payload = self.rfile.read(int(self.headers["Content-Length"]))
        server.posts.append((self.path, json.loads(payload)))
        self.send_response(server.status)
        self.send_header("Content-Type", "application/x-ndjson" if self.path == "/api/chat"
                         else "text/event-stream")
        if server.status == 307:
            self.send_header("Location", "/forbidden")
        self.end_headers()
        try:
            for chunk in server.chunks:
                if isinstance(chunk, float):
                    time.sleep(chunk)
                else:
                    self.wfile.write(chunk)
        except OSError:
            pass  # Expected if the client rejects a stream early.


class StreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.addClassCleanup(cls.server.server_close)
        Thread(target=cls.server.serve_forever, args=(0.02,), daemon=True).start()
        cls.addClassCleanup(cls.server.shutdown)

    def setUp(self):
        self.server.status = 200
        self.server.posts = []
        self.server.chunks = [_TEXT, _DONE]

    def invoke(self, engine="vllm", **overrides):
        args = dict(port=self.server.server_port, model="local", prompt="secret user data",
                    max_tokens=12, timeout=2)
        return stream(engine, **{**args, **overrides})

    def test_openai_compatible(self):
        for engine in ("vllm", "sglang", "llamacpp"):
            with self.subTest(engine=engine):
                self.server.chunks = [_START, 0.02, _TEXT[:8], _TEXT[8:], 0.02, _USAGE, _DONE]
                result = self.invoke(engine)
                path, posted = self.server.posts[-1]
                self.assertEqual(path, "/v1/chat/completions")
                self.assertEqual(posted["stream_options"], {"include_usage": True})
                self.assertEqual(posted["max_tokens"], 12)
                self.assertTrue(posted["stream"])
                self.assertEqual(result["output_tokens"], 7)
                self.assertGreater(result["ttft_ms"], 10)
                self.assertGreater(result["latency_ms"] - result["ttft_ms"], 10)
                self.assertNotIn("hello", str(result))

    def test_ollama(self):
        self.server.chunks = [
            b'{"done":false,"message":{"thinking":"ignored"}}\n',
            b'{"done":false,"message":{"content":"hey"}}\n',
            b'{"done":true,"message":{"content":""},"eval_count":4}\n']
        self.assertEqual(self.invoke("ollama")["output_tokens"], 4)
        path, posted = self.server.posts[0]
        self.assertEqual(path, "/api/chat")
        self.assertEqual(posted["options"]["num_predict"], 12)

    def test_missing_usage_is_unknown(self):
        self.assertIsNone(self.invoke()["output_tokens"])

    def test_reject_malformed_streams(self):
        for payload in (_TEXT, _START + _DONE, b"data: broken\n\n", b"x" * 65537,
                        b'data: {"error":"private"}\n\n', b'data: {"choices":0}\n\n',
                        _TEXT + _USAGE.replace(b"7", b"true") + _DONE):
            self.server.chunks = [payload]
            with self.assertRaises(ValueError) as error:
                self.invoke()
            self.assertNotIn("private", str(error.exception))
            self.assertNotIn("secret user data", str(error.exception))
        for packet in (b'{"done":false,"message":{"content":"partial"}}\n',
                       b'{"done":true,"error":"private"}\n'):
            self.server.chunks = [packet]
            with self.assertRaises(ValueError):
                self.invoke("ollama")

    def test_reject_redirect(self):
        self.server.status = 307
        with self.assertRaises(ValueError):
            self.invoke()
        self.assertEqual(len(self.server.posts), 1)

    def test_wall_clock_limit_includes_trickled_bytes(self):
        self.server.chunks = [0.01, b":"] * 300
        start = time.monotonic()
        with self.assertRaisesRegex(ValueError, "timed out"):
            self.invoke(timeout=0.08)
        self.assertLess(time.monotonic() - start, 1.5)

    def test_total_response_limit(self):
        with patch("prefillscope.stream._BODY_LIMIT", len(_TEXT) + 1):
            with self.assertRaises(ValueError):
                self.invoke()

    def test_invalid_settings_no_network(self):
        for args in (dict(engine="unknown"), dict(port=True), dict(timeout=float("nan")),
                     dict(max_tokens=0), dict(engine="ollama", model="m:cloud"),
                     dict(engine="ollama", model="m:2b-cloud")):
            with self.assertRaises(ValueError):
                self.invoke(**args)
        self.assertEqual(self.server.posts, [])
