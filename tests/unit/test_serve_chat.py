import io
import json
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

from mlx_agent.cli import build_parser, main
from mlx_agent.serving_access import create_access_key, read_access_key


class _ChatHandler(BaseHTTPRequestHandler):
    records = []
    response_body = None

    def log_message(self, format, *args):
        return

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        type(self).records.append({
            "path": self.path,
            "authorization": self.headers.get("Authorization"),
            "body": body,
        })
        if type(self).response_body is None:
            payload = json.dumps({
                "choices": [{"message": {"role": "assistant", "content": "pong:" + body["messages"][0]["content"]}}],
            }).encode("utf-8")
        else:
            payload = type(self).response_body
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class ServeChatTests(unittest.TestCase):
    def setUp(self):
        _ChatHandler.records = []
        _ChatHandler.response_body = None
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _ChatHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.server.shutdown)
        self.addCleanup(self.server.server_close)
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.key_path = Path(folder.name) / "endpoint.key"
        create_access_key(self.key_path)
        self.key, _ = read_access_key(self.key_path)
        self.base_url = "http://127.0.0.1:{0}".format(self.server.server_address[1])

    def _run(self, argv):
        output = io.StringIO()
        with redirect_stdout(output):
            code = main(argv)
        return code, output.getvalue()

    def test_chat_posts_the_prompt_with_the_serving_key_and_prints_the_completion(self):
        code, output = self._run([
            "serve", "chat", "--base-url", self.base_url, "--api-key-file", str(self.key_path),
            "--prompt", "ping",
        ])
        self.assertEqual(0, code, output)
        self.assertEqual("pong:ping\n", output)
        self.assertEqual(1, len(_ChatHandler.records))
        record = _ChatHandler.records[0]
        self.assertEqual("/v1/chat/completions", record["path"])
        self.assertEqual("Bearer " + self.key, record["authorization"])
        self.assertEqual("default_model", record["body"]["model"])
        self.assertEqual([{"role": "user", "content": "ping"}], record["body"]["messages"])
        self.assertNotIn(self.key, output)

        json_code, json_output = self._run([
            "serve", "chat", "--base-url", self.base_url, "--api-key-file", str(self.key_path),
            "--prompt", "ping", "--json",
        ])
        self.assertEqual(0, json_code, json_output)
        payload = json.loads(json_output)
        self.assertEqual("serve-chat", payload["operation"])
        self.assertEqual("pong:ping", payload["data"]["completion"])
        self.assertNotIn(self.key, json_output)

    def test_chat_refuses_a_non_loopback_origin_without_sending_the_key(self):
        code, output = self._run([
            "serve", "chat", "--base-url", "http://example.com:8080",
            "--api-key-file", str(self.key_path), "--prompt", "ping", "--json",
        ])
        self.assertEqual(2, code, output)
        error = json.loads(output)["error"]
        self.assertEqual("chat_refused", error["code"])
        self.assertEqual([], _ChatHandler.records)
        self.assertNotIn(self.key, output)

    def test_chat_reports_an_invalid_completion_body_as_unavailable(self):
        _ChatHandler.response_body = b"not-json"
        code, output = self._run([
            "serve", "chat", "--base-url", self.base_url, "--api-key-file", str(self.key_path),
            "--prompt", "ping", "--json",
        ])
        self.assertEqual(2, code, output)
        error = json.loads(output)["error"]
        self.assertEqual("chat_unavailable", error["code"])
        self.assertEqual(1, len(_ChatHandler.records))
        self.assertNotIn(self.key, output)
        self.assertNotIn("not-json", output)

    def test_full_parser_registers_serve_chat(self):
        parsed = build_parser().parse_args([
            "serve", "chat", "--base-url", "http://127.0.0.1:8080",
            "--api-key-file", "/private/endpoint.key", "--prompt", "ping",
        ])
        self.assertEqual("chat", parsed.serve_command)
        self.assertEqual("ping", parsed.prompt)
