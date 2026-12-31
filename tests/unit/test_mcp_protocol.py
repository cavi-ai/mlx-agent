import errno
import io
import json
import os
import subprocess
import sys
import types
import unittest
from unittest.mock import patch

from mlx_agent import mcp_server
from mlx_agent.mcp_server import MAX_REQUEST_BYTES, _BoundedWriter, handle_request


def _call(arguments, core=None, name=mcp_server.TOOL_NAME):
    return handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                           "params": {"name": name, "arguments": arguments}}, core=core)


class McpProtocolTests(unittest.TestCase):
    def test_bounded_writer_truncates_and_marks_the_cut(self):
        writer = _BoundedWriter(limit=5)
        self.assertTrue(writer.writable())
        self.assertEqual(3, writer.write("abc"))
        self.assertEqual(4, writer.write("defg"))
        self.assertTrue(writer.truncated)
        self.assertEqual("abcde\n... [output truncated]", writer.value())
        for _ in range(1000):
            writer.write("more")
            writer.write("")
        self.assertEqual(writer.parts, ["abc", "de"])

    def test_invalid_envelopes_are_invalid_requests(self):
        for request in ([], {"jsonrpc": "1.0", "id": 1, "method": "ping"},
                        {"jsonrpc": "2.0", "id": float("nan"), "method": "ping"},
                        {"jsonrpc": "2.0", "id": [1], "method": "ping"},
                        {"jsonrpc": "2.0", "id": 1, "method": 7},
                        {"jsonrpc": "2.0", "id": 1, "method": "ping", "params": "x"}):
            with self.subTest(request=request):
                self.assertEqual({"code": -32600, "message": "Invalid Request"}, handle_request(request)["error"])
        self.assertIsNone(handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"}))

    def test_methods_negotiate_answer_and_refuse(self):
        initialize = handle_request({"jsonrpc": "2.0", "id": "a", "method": "initialize", "params": {"protocolVersion": "1999-01-01"}})
        self.assertEqual(mcp_server.SUPPORTED_PROTOCOL_VERSIONS[-1], initialize["result"]["protocolVersion"])
        self.assertEqual({}, handle_request({"jsonrpc": "2.0", "id": 2, "method": "ping"})["result"])
        names = [tool["name"] for tool in handle_request({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})["result"]["tools"]]
        self.assertEqual([mcp_server.TOOL_NAME, mcp_server.CAPABILITIES_TOOL_NAME], names)
        self.assertEqual(-32601, handle_request({"jsonrpc": "2.0", "id": 4, "method": "resources/list"})["error"]["code"])
        refused = handle_request({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": [1]})["error"]
        self.assertEqual((-32602, False, False), (refused["code"], refused["retryable"], refused["data"]["retryable"]))
        self.assertTrue(refused["message"])
        cases = (
            ("x", "x"),
            ("a" * 100, "a" * 64),
            ("multi\nline", "multi?line"),
            ("user supplied text", "user?supplied?text"),
        )
        for field, sanitized in cases:
            error = f"Invalid parameter(s): {sanitized}. mlx_agent_capabilities expects no parameters (pass an empty arguments object {{}})."
            result = _call({field: "private"}, name=mcp_server.CAPABILITIES_TOOL_NAME)["result"]
            self.assertTrue(result["isError"])
            self.assertEqual(error, result["structuredContent"]["error"])
            self.assertNotIn("private", result["structuredContent"]["error"])
            self.assertNotIn("\n", result["structuredContent"]["error"])
            self.assertEqual(result["structuredContent"], json.loads(result["content"][0]["text"]))
        unknown = _call({}, name="shell")["error"]
        self.assertEqual((-32602, "unknown tool", False, False),
                         (unknown["code"], unknown["message"], unknown["retryable"], unknown["data"]["retryable"]))

    def test_tool_arguments_are_bounded_text(self):
        for arguments in ("scout --json", {"capability": "scout"}, {"capability": "scout", "arguments": 7},
                          {"capability": "scout", "arguments": "\udcff"},
                          {"capability": "scout", "arguments": "--json " * 1000}):
            with self.subTest(arguments=str(arguments)[:40]):
                error = _call(arguments, core=lambda argv: 0)["error"]
                self.assertEqual((-32602, False, False), (error["code"], error["retryable"], error["data"]["retryable"]))
                self.assertTrue(error["message"])
                self.assertNotEqual(error["message"], "Invalid params")

    def test_core_exit_paths_become_tool_results(self):
        def raising(value):
            def core(_argv):
                raise value
            return core

        cases = ((lambda argv: print("ok"), 0, "ok\n", None), (raising(SystemExit(None)), 0, "", None),
                 (raising(SystemExit(3)), 3, "", None), (raising(SystemExit("usage")), 1, "", None),
                 (raising(RuntimeError("boom")), 1, "", "boom"))
        for core, exit_code, stdout, error in cases:
            with self.subTest(exit_code=exit_code, error=error):
                result = _call({"capability": "scout", "arguments": "--json"}, core=core)["result"]
                payload = result["structuredContent"]
                self.assertEqual((exit_code, stdout, exit_code != 0), (payload["exit_code"], payload["stdout"], result["isError"]))
                self.assertEqual(error, payload.get("error"))

    def test_stdio_loop_rejects_oversized_unterminated_and_malformed_frames(self):
        frames = b"".join((
            b"x" * (MAX_REQUEST_BYTES + 10) + b"\n",
            b"{bad json\n",
            b'{"jsonrpc": "2.0", "id": 1, "method": "ping", "params": {"n": NaN}}\n',
            b'{"jsonrpc": "2.0", "method": "notifications/initialized"}\n',
            b'{"jsonrpc": "2.0", "id": 2, "method": "ping"}\n',
            b'{"jsonrpc": "2.0", "id": 3, "method": "ping"}',
        ))
        output = io.StringIO()
        with patch.object(mcp_server.sys, "stdin", types.SimpleNamespace(buffer=io.BytesIO(frames))), \
                patch.object(mcp_server.sys, "stdout", output):
            self.assertEqual(0, mcp_server.main())
        responses = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual([-32600, -32700, -32700], [item["error"]["code"] for item in responses[:3]])
        self.assertEqual({"jsonrpc": "2.0", "id": 2, "result": {}}, responses[3])
        self.assertEqual(-32600, responses[4]["error"]["code"])
        self.assertEqual(5, len(responses))

    def test_unexpected_handler_failure_returns_a_redacted_cause(self):
        frames = (
            b'{"jsonrpc": "2.0", "id": 21, "method": "tools/call", "params": {"name": "mlx_agent_execute",'
            b' "arguments": {"capability": "task", "arguments": "capabilities --json"}}}\n'
        )
        output = io.StringIO()
        with patch.object(mcp_server, "handle_request", side_effect=RuntimeError("boom token=bare-secret")), \
                patch.object(mcp_server.sys, "stdin", types.SimpleNamespace(buffer=io.BytesIO(frames))), \
                patch.object(mcp_server.sys, "stdout", output):
            self.assertEqual(0, mcp_server.main())
        response = json.loads(output.getvalue().splitlines()[0])
        self.assertEqual(21, response["id"])
        self.assertEqual(-32603, response["error"]["code"])
        self.assertIn("boom", response["error"]["message"])
        self.assertNotIn("bare-secret", response["error"]["message"])
        self.assertIn("<redacted>", response["error"]["message"])

        long_output = io.StringIO()
        with patch.object(mcp_server, "handle_request", side_effect=RuntimeError("x" * 2500)), \
                patch.object(mcp_server.sys, "stdin", types.SimpleNamespace(buffer=io.BytesIO(frames))), \
                patch.object(mcp_server.sys, "stdout", long_output):
            self.assertEqual(0, mcp_server.main())
        long_response = json.loads(long_output.getvalue().splitlines()[0])
        self.assertEqual(-32603, long_response["error"]["code"])
        self.assertEqual(2000, len(long_response["error"]["message"]))

    def test_unexpected_tool_errors_return_safe_messages(self):
        class UnprintableError(Exception):
            def __str__(self):
                raise ValueError("could not format exception")

        frame = json.dumps({"jsonrpc": "2.0", "id": 21, "method": "tools/call",
                            "params": {"name": mcp_server.CAPABILITIES_TOOL_NAME}}).encode() + b"\n"
        fallback = "Could not complete the MLX-agent command."
        depth = sys.getrecursionlimit()
        cases = (
            (UnprintableError(), fallback),
            (RuntimeError("[" * depth + "0" + "]" * depth), fallback),
            (PermissionError(errno.EACCES, "Permission denied", "/private/executable"), os.strerror(errno.EACCES)),
            (subprocess.TimeoutExpired(["mlx-agent", "/private/model"], 3), "TimeoutExpired"),
        )
        for cause, expected in cases:
            with self.subTest(cause=type(cause).__name__):
                output = io.StringIO()
                with patch.object(mcp_server, "_execute_cli", side_effect=cause), \
                        patch.object(mcp_server.sys, "stdin", types.SimpleNamespace(buffer=io.BytesIO(frame))), \
                        patch.object(mcp_server.sys, "stdout", output):
                    self.assertEqual(0, mcp_server.main())
                self.assertEqual({"jsonrpc": "2.0", "id": 21, "error": {"code": -32603, "message": expected}},
                                 json.loads(output.getvalue()))

    def test_unsupported_task_flag_returns_the_grammar_correction(self):
        error = _call({"capability": "task", "arguments": "capabilities --unsupported"})["error"]
        self.assertEqual(-32602, error["code"])
        self.assertIn("--unsupported", error["message"])
        self.assertFalse(error["retryable"])
        self.assertFalse(error["data"]["retryable"])

    def test_oversized_frame_keeps_a_parseable_request_id(self):
        payload = json.dumps({"jsonrpc": "2.0", "id": 17, "method": "tools/call",
                              "params": {"name": mcp_server.TOOL_NAME, "arguments": {
                                  "capability": "task", "arguments": "x" * 70000}}}).encode() + b"\n"
        frames = payload + b'{"jsonrpc": "2.0", "id": 18, "method": "ping"}\n'
        output = io.StringIO()
        with patch.object(mcp_server.sys, "stdin", types.SimpleNamespace(buffer=io.BytesIO(frames))), \
                patch.object(mcp_server.sys, "stdout", output):
            self.assertEqual(0, mcp_server.main())
        responses = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(17, responses[0]["id"])
        self.assertEqual(-32600, responses[0]["error"]["code"])
        self.assertEqual({"jsonrpc": "2.0", "id": 18, "result": {}}, responses[1])

    def test_capabilities_tool_does_not_spawn_a_child(self):
        with patch.object(mcp_server.subprocess, "Popen", side_effect=AssertionError("spawned")):
            response = handle_request({"jsonrpc": "2.0", "id": 9, "method": "tools/call",
                                       "params": {"name": mcp_server.CAPABILITIES_TOOL_NAME, "arguments": {}}},
                                      execute=lambda argv: mcp_server._execute_cli(argv, lambda: False))
        self.assertEqual("ok", response["result"]["structuredContent"]["status"])
        self.assertEqual("task.capabilities", json.loads(response["result"]["structuredContent"]["stdout"])["operation"])

    def test_model_capabilities_report_supervised_start_failure(self):
        cause = PermissionError(errno.EACCES, "Permission denied", "/private/executable")
        with patch.object(mcp_server.subprocess, "Popen", side_effect=cause):
            response = handle_request({"jsonrpc": "2.0", "id": 9, "method": "tools/call",
                                       "params": {"name": mcp_server.TOOL_NAME, "arguments": {
                                           "capability": "task", "arguments": "capabilities --model-path /model"}}},
                                      execute=lambda argv: mcp_server._execute_cli(argv, lambda: False))
        result = response["result"]
        self.assertTrue(result["isError"])
        self.assertEqual(f"Could not start the MLX-agent command: {os.strerror(errno.EACCES)}.",
                         result["structuredContent"]["error"])


if __name__ == "__main__":
    unittest.main()
