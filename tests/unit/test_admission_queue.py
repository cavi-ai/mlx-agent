"""Tests for FairAdmissionQueue, EWMA wait estimates, FrontDoor headers/retiring filter, and 32-slot task queue."""
import concurrent.futures
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from mlx_agent import served
from mlx_agent.front_door import FrontDoorServer, route_table
from mlx_agent.inference_runner import InferenceError
from mlx_agent.inference_telemetry import InferenceTelemetry
from mlx_agent.task_contracts import validate_record


AUTH_PROBE = "queue-test-" + "k" * 40
DIGEST = hashlib.sha256(AUTH_PROBE.encode()).hexdigest()


class FairAdmissionQueueUnitTests(unittest.TestCase):
    def test_immediate_admission_queueing_and_cap_rejection(self):
        from mlx_agent.admission_queue import FairAdmissionQueue, QueueFullError

        queue = FairAdmissionQueue(max_active=2, max_queued=2)
        t1 = queue.enqueue("agent-a")
        t2 = queue.enqueue("agent-b")
        self.assertEqual(t1.state, "active")
        self.assertEqual(t2.state, "active")
        self.assertEqual(queue.position(t1), 0)
        self.assertEqual(queue.depth, 0)
        self.assertEqual(queue.active_count, 2)

        t3 = queue.enqueue("agent-a")
        t4 = queue.enqueue("agent-b")
        self.assertEqual(t3.state, "queued")
        self.assertEqual(t4.state, "queued")
        self.assertEqual(queue.position(t3), 1)
        self.assertEqual(queue.position(t4), 2)
        self.assertEqual(queue.depth, 2)

        with self.assertRaises(QueueFullError) as ctx:
            queue.enqueue("agent-c")
        self.assertGreaterEqual(ctx.exception.retry_after_seconds, 1)

        snap = queue.snapshot()
        self.assertEqual(snap["active"], 2)
        self.assertEqual(snap["queued"], 2)
        self.assertEqual(snap["max_active"], 2)
        self.assertEqual(snap["max_queued"], 2)
        self.assertEqual(snap["rejected_total"], 1)

        queue.release(t1)
        self.assertEqual(t3.state, "active")
        self.assertEqual(queue.position(t3), 0)
        self.assertEqual(queue.position(t4), 1)
        self.assertEqual(queue.depth, 1)
        queue.release(t2)
        queue.release(t3)
        queue.release(t4)
        self.assertEqual(queue.active_count, 0)
        self.assertEqual(queue.depth, 0)

    def test_deficit_round_robin_interleaves_callers_fairly(self):
        from mlx_agent.admission_queue import FairAdmissionQueue

        queue = FairAdmissionQueue(max_active=1, max_queued=16)
        blocker = queue.enqueue("setup")
        # Caller A bursts 4 requests, then Caller B submits 2 requests.
        tickets = [
            ("A1", queue.enqueue("agent-a", payload="A1")),
            ("A2", queue.enqueue("agent-a", payload="A2")),
            ("A3", queue.enqueue("agent-a", payload="A3")),
            ("A4", queue.enqueue("agent-a", payload="A4")),
            ("B1", queue.enqueue("agent-b", payload="B1")),
            ("B2", queue.enqueue("agent-b", payload="B2")),
        ]
        # DRR positions should interleave B1 right behind A1.
        pos_map = {name: queue.position(t) for name, t in tickets}
        self.assertEqual(pos_map, {"A1": 1, "B1": 2, "A2": 3, "B2": 4, "A3": 5, "A4": 6})

        admitted = []
        current = blocker
        while current is not None:
            queue.release(current)
            next_active = [t for _, t in tickets if t.state == "active" and t.payload not in admitted]
            if not next_active:
                break
            current = next_active[0]
            admitted.append(current.payload)
        self.assertEqual(admitted, ["A1", "B1", "A2", "B2", "A3", "A4"])

    def test_deficit_round_robin_respects_weighted_cost(self):
        from mlx_agent.admission_queue import FairAdmissionQueue

        queue = FairAdmissionQueue(max_active=1, max_queued=16, quantum=1.0)
        blocker = queue.enqueue("setup")
        a1 = queue.enqueue("heavy", cost=2.0, payload="A1")
        b1 = queue.enqueue("light", cost=0.5, payload="B1")
        b2 = queue.enqueue("light", cost=0.5, payload="B2")
        b3 = queue.enqueue("light", cost=0.5, payload="B3")
        order = []
        current = blocker
        while current is not None:
            queue.release(current)
            ready = [t for t in (a1, b1, b2, b3) if t.state == "active" and t.payload not in order]
            if not ready:
                break
            current = ready[0]
            order.append(current.payload)
        self.assertEqual(order, ["B1", "B2", "A1", "B3"])

    def test_cancel_on_disconnect_immediately_frees_slot(self):
        from mlx_agent.admission_queue import FairAdmissionQueue, QueueCancelledError

        queue = FairAdmissionQueue(max_active=1, max_queued=4)
        active = queue.enqueue("a")
        t1 = queue.enqueue("b")
        t2 = queue.enqueue("c")
        self.assertEqual(queue.position(t2), 2)

        disconnected = threading.Event()
        errors = []

        def waiter():
            try:
                t1.wait(poll_interval=0.02, cancelled=disconnected.is_set)
            except QueueCancelledError as err:
                errors.append(err)

        thread = threading.Thread(target=waiter, daemon=True)
        thread.start()
        time.sleep(0.05)
        disconnected.set()
        thread.join(timeout=2)
        self.assertFalse(thread.is_alive())
        self.assertEqual(len(errors), 1)
        self.assertEqual(t1.state, "cancelled")
        self.assertEqual(queue.depth, 1)
        self.assertEqual(queue.position(t2), 1)
        queue.release(active)
        self.assertEqual(t2.state, "active")
        queue.release(t2)

    def test_caller_key_extraction(self):
        from mlx_agent.admission_queue import caller_key

        self.assertEqual(caller_key({"X-MLX-Agent-Id": "coder-1"}), "agent:coder-1")
        auth_key = caller_key({"Authorization": "Bearer secret-token-123"})
        self.assertTrue(auth_key.startswith("auth:"))
        self.assertNotIn("secret-token-123", auth_key)
        self.assertEqual(caller_key({}), "default")

    def test_concurrent_multithreaded_fair_admission(self):
        from mlx_agent.admission_queue import FairAdmissionQueue

        queue = FairAdmissionQueue(max_active=2, max_queued=32)
        max_observed = 0
        lock = threading.Lock()
        completed = []

        def run_one(idx):
            caller = f"agent-{idx % 3}"
            ticket = queue.enqueue(caller, payload=idx)
            try:
                ticket.wait(timeout=5.0, poll_interval=0.01)
                with lock:
                    nonlocal max_observed
                    max_observed = max(max_observed, queue.active_count)
                time.sleep(0.01)
                with lock:
                    completed.append(idx)
            finally:
                queue.release(ticket)

        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
            list(pool.map(run_one, range(12)))
        self.assertEqual(len(completed), 12)
        self.assertLessEqual(max_observed, 2)
        self.assertEqual(queue.active_count, 0)
        self.assertEqual(queue.depth, 0)


class TelemetryEwmaTests(unittest.TestCase):
    def test_ewma_updates_with_alpha_0_2_and_estimates_wait(self):
        # Clock ticks:
        # req1: begin=0, ready=0, first_token=1 (prompt=1s -> 100 tps), end=5 (decode=4s, 40-1=39? use 41 tokens -> 10 tps, service=5s)
        # req2: begin=10, ready=10, first_token=12 (prompt=2s -> 50 tps), end=14 (decode=2s, 41 tokens -> 20 tps, service=4s)
        ticks = [0.0, 0.0, 1.0, 5.0, 10.0, 10.0, 12.0, 14.0]
        tel = InferenceTelemetry(clock=mock.Mock(side_effect=ticks))

        r1 = tel.begin()
        r1.mark_ready()
        r1.feed(b'data: ' + json.dumps({'choices': [{'delta': {'content': 'hi'}}]}).encode() + b'\n\n')
        r1.feed(b'data: ' + json.dumps({'choices': [], 'usage': {'prompt_tokens': 100, 'completion_tokens': 41}}).encode() + b'\n\n')
        r1.finish(success=True)

        ewma = tel.ewma_snapshot()
        self.assertAlmostEqual(ewma["alpha"], 0.2)
        self.assertAlmostEqual(ewma["prefill_tps"], 100.0)
        self.assertAlmostEqual(ewma["decode_tps"], 10.0)
        self.assertAlmostEqual(ewma["request_duration_seconds"], 5.0)

        r2 = tel.begin()
        r2.mark_ready()
        r2.feed(b'data: ' + json.dumps({'choices': [{'delta': {'content': 'ok'}}]}).encode() + b'\n\n')
        r2.feed(b'data: ' + json.dumps({'choices': [], 'usage': {'prompt_tokens': 100, 'completion_tokens': 41}}).encode() + b'\n\n')
        r2.finish(success=True)

        ewma = tel.ewma_snapshot()
        self.assertAlmostEqual(ewma["prefill_tps"], 0.2 * 50.0 + 0.8 * 100.0)
        self.assertAlmostEqual(ewma["decode_tps"], 0.2 * 20.0 + 0.8 * 10.0)
        self.assertAlmostEqual(ewma["request_duration_seconds"], 0.2 * 4.0 + 0.8 * 5.0)

        tel.record_cold_load(2.0)
        tel.record_cold_load(7.0)
        ewma = tel.ewma_snapshot()
        self.assertAlmostEqual(ewma["cold_load_seconds"], 0.2 * 7.0 + 0.8 * 2.0)

        # estimate_wait_ms scales with position and max_active
        self.assertEqual(tel.estimate_wait_ms(position=0), 0)
        wait_pos1 = tel.estimate_wait_ms(position=1, max_active=1)
        wait_pos2 = tel.estimate_wait_ms(position=2, max_active=1)
        wait_conc = tel.estimate_wait_ms(position=2, max_active=2)
        self.assertAlmostEqual(wait_pos1, 4800, delta=10)
        self.assertAlmostEqual(wait_pos2, 9600, delta=10)
        self.assertAlmostEqual(wait_conc, 4800, delta=10)
        wait_cold = tel.estimate_wait_ms(position=1, max_active=1, cold_load=True)
        self.assertAlmostEqual(wait_cold, 4800 + 3000, delta=10)

        # Failed request must not alter EWMA
        r_fail = InferenceTelemetry(clock=mock.Mock(side_effect=[0.0, 100.0]))
        req = r_fail.begin()
        req.finish(success=False)
        self.assertIsNone(r_fail.ewma_snapshot()["request_duration_seconds"])


class PrivateServeBacklogTests(unittest.TestCase):
    def test_private_endpoint_listens_with_backlog_64(self):
        from mlx_agent.private_serve import PrivateEndpoint

        fake_sock = mock.MagicMock()
        with mock.patch("mlx_agent.private_serve.socket.socket", return_value=fake_sock),              mock.patch("mlx_agent.private_serve.os.chmod"):
            ep = PrivateEndpoint()
            try:
                fake_sock.listen.assert_called_once_with(64)
            finally:
                ep.close()


class FrontDoorHeadersAndRetiringTests(unittest.TestCase):
    def test_route_table_ignores_retiring_claims(self):
        active = {
            "path": "/models/Qwen-7B", "runtime": "mlx_lm", "jit": True,
            "port": 8101, "alive": True, "argv_match": True, "api_key_sha256": DIGEST,
        }
        retiring_direct = dict(active, port=8102, retiring=True)
        retiring_claim = dict(active, port=8103, claim={"retiring": True})
        retiring_endpoint = dict(active, port=8104, endpoint={"retiring": True})
        table = route_table([active, retiring_direct, retiring_claim, retiring_endpoint], DIGEST)
        self.assertIn("Qwen-7B", table)
        self.assertIsNotNone(table["Qwen-7B"])
        self.assertEqual(table["Qwen-7B"]["port"], 8101)

    def test_forward_preserves_x_mlx_and_retry_after_headers(self):
        seen_agent_ids = []

        class HeaderUpstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                seen_agent_ids.append(self.headers.get("X-MLX-Agent-Id"))
                if body.get("busy"):
                    raw = json.dumps({"error": {"code": "queue_full", "message": "busy"}}).encode()
                    self.send_response(429)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Retry-After", "7")
                    self.send_header("X-MLX-Queue-Position", "64")
                    self.send_header("X-MLX-Estimated-Wait-Ms", "7000")
                    self.send_header("X-MLX-Active-Requests", "4")
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                raw = json.dumps({"ok": True}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("X-MLX-Queue-Position", "2")
                self.send_header("X-MLX-Estimated-Wait-Ms", "1500")
                self.send_header("X-MLX-Active-Requests", "3")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), HeaderUpstream)
        t_up = threading.Thread(target=upstream.serve_forever, daemon=True)
        t_up.start()
        self.addCleanup(upstream.server_close)
        self.addCleanup(upstream.shutdown)

        services = [{
            "path": "/models/Chat-7B", "runtime": "mlx_lm", "jit": True,
            "port": upstream.server_port, "alive": True, "argv_match": True,
            "api_key_sha256": DIGEST,
        }]
        front = FrontDoorServer(("127.0.0.1", 0), {"api_key_sha256": DIGEST},
                                lambda: {"services": services, "errors": []})
        t_fd = threading.Thread(target=front.serve_forever, daemon=True)
        t_fd.start()
        self.addCleanup(front.server_close)
        self.addCleanup(front.shutdown)

        conn = http.client.HTTPConnection("127.0.0.1", front.server_port, timeout=5)
        try:
            conn.request(
                "POST", "/v1/chat/completions",
                json.dumps({"model": "Chat-7B", "messages": []}),
                {"Authorization": "Bearer " + AUTH_PROBE, "X-MLX-Agent-Id": "agent-alpha"},
            )
            resp = conn.getresponse()
            resp.read()
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.getheader("X-MLX-Queue-Position"), "2")
            self.assertEqual(resp.getheader("X-MLX-Estimated-Wait-Ms"), "1500")
            self.assertEqual(resp.getheader("X-MLX-Active-Requests"), "3")
        finally:
            conn.close()

        conn = http.client.HTTPConnection("127.0.0.1", front.server_port, timeout=5)
        try:
            conn.request(
                "POST", "/v1/chat/completions",
                json.dumps({"model": "Chat-7B", "messages": [], "busy": True}),
                {"Authorization": "Bearer " + AUTH_PROBE, "X-MLX-Agent-Id": "agent-beta"},
            )
            resp = conn.getresponse()
            resp.read()
            self.assertEqual(resp.status, 429)
            self.assertEqual(resp.getheader("Retry-After"), "7")
            self.assertEqual(resp.getheader("X-MLX-Queue-Position"), "64")
            self.assertEqual(resp.getheader("X-MLX-Estimated-Wait-Ms"), "7000")
            self.assertEqual(resp.getheader("X-MLX-Active-Requests"), "4")
        finally:
            conn.close()

        self.assertEqual(seen_agent_ids, ["agent-alpha", "agent-beta"])


class JitServeQueueTests(unittest.TestCase):
    def setUp(self):
        from mlx_agent.jit_serve import GatewayServer, model_fingerprint

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.model = self.root / "model"
        self.model.mkdir()
        (self.model / "config.json").write_text('{"model_type":"qwen2"}')
        (self.model / "weights.safetensors").write_bytes(b"weights")
        self.worker = self.root / "worker.py"
        self.worker.write_text(
            "import argparse, json, time\n"
            "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n"
            "parser = argparse.ArgumentParser()\n"
            "parser.add_argument('--model')\n"
            "parser.add_argument('--port', type=int)\n"
            "parser.add_argument('--delay', type=float, default=0.35)\n"
            "args = parser.parse_args()\n"
            "class H(BaseHTTPRequestHandler):\n"
            "    protocol_version = 'HTTP/1.1'\n"
            "    def log_message(self, *a): pass\n"
            "    def do_GET(self):\n"
            "        raw = json.dumps({'data': [{'id': args.model}]}).encode()\n"
            "        self.send_response(200)\n"
            "        self.send_header('Content-Type', 'application/json')\n"
            "        self.send_header('Content-Length', str(len(raw)))\n"
            "        self.end_headers()\n"
            "        self.wfile.write(raw)\n"
            "    def do_POST(self):\n"
            "        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))\n"
            "        time.sleep(args.delay)\n"
            "        if body.get('stream'):\n"
            "            self.send_response(200)\n"
            "            self.send_header('Content-Type', 'text/event-stream')\n"
            "            self.send_header('Connection', 'close')\n"
            "            self.end_headers()\n"
            "            self.wfile.write(b'data: ' + json.dumps({'choices':[{'delta':{'content':'ok'}}]}).encode() + b'\\n\\n')\n"
            "            self.wfile.write(b'data: ' + json.dumps({'choices':[],'usage':{'prompt_tokens':10,'completion_tokens':4}}).encode() + b'\\n\\n')\n"
            "            self.wfile.write(b'data: [DONE]\\n\\n')\n"
            "            self.wfile.flush()\n"
            "            return\n"
            "        raw = json.dumps({'choices':[{'message':{'content':'ok'}}],'usage':{'prompt_tokens':10,'completion_tokens':4}}).encode()\n"
            "        self.send_response(200)\n"
            "        self.send_header('Content-Type', 'application/json')\n"
            "        self.send_header('Content-Length', str(len(raw)))\n"
            "        self.send_header('Connection', 'close')\n"
            "        self.end_headers()\n"
            "        self.wfile.write(raw)\n"
            "ThreadingHTTPServer(('127.0.0.1', args.port), H).serve_forever()\n"
        )
        self.config = {
            "model": str(self.model),
            "local_path": str(self.model),
            "fingerprint": model_fingerprint(self.model),
            "max_tokens": 128,
            "control_token": "ctrl-secret",
            "worker_argv": [sys.executable, str(self.worker), "--model", str(self.model), "--port", "{worker_port}"],
            "memory_policy": {"keep_loaded": True, "minimum_headroom_gb": 0},
            "memory_state_dir": str(self.root / "memory"),
            "compute_state_dir": str(self.root / "compute"),
            "max_active_requests": 1,
            "max_queued_requests": 2,
            "queue_keepalive_seconds": 0.05,
        }
        self.server = GatewayServer(("127.0.0.1", 0), self.config)
        self.server.controller.memory_probe = lambda: 100_000_000_000
        self.port = self.server.server_port
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self.thread.start()
        self.addCleanup(self._close)

    def _close(self):
        self.server.shutdown()
        self.thread.join(timeout=5)
        self.server.controller.close()
        self.server.server_close()

    def _post(self, body, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(body), headers or {})
            resp = conn.getresponse()
            raw = resp.read()
            return resp.status, dict(resp.getheaders()), raw
        finally:
            conn.close()

    def test_queue_headers_429_sse_keepalive_and_status_exposure(self):
        # Warm the worker first so timings are deterministic
        status, headers, raw = self._post({"messages": [{"role": "user", "content": "warm"}]})
        self.assertEqual(status, 200, raw)
        lower_headers = {k.lower(): v for k, v in headers.items()}
        self.assertEqual(lower_headers["x-mlx-queue-position"], "0")
        self.assertIn("x-mlx-estimated-wait-ms", lower_headers)
        self.assertIn("x-mlx-active-requests", lower_headers)

        # Send 4 concurrent requests against max_active=1, max_queued=2:
        # 1 active + 2 queued (one streaming!) + 1 rejected with 429 + Retry-After.
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            f_active = pool.submit(self._post, {"messages": [{"role": "user", "content": "1"}]}, {"X-MLX-Agent-Id": "a1"})
            time.sleep(0.06)
            f_stream = pool.submit(self._post, {"messages": [{"role": "user", "content": "2"}], "stream": True}, {"X-MLX-Agent-Id": "a2"})
            time.sleep(0.04)
            f_queued = pool.submit(self._post, {"messages": [{"role": "user", "content": "3"}]}, {"X-MLX-Agent-Id": "a3"})
            time.sleep(0.04)
            f_reject = pool.submit(self._post, {"messages": [{"role": "user", "content": "4"}]}, {"X-MLX-Agent-Id": "a4"})

            r_reject = f_reject.result()
            r_active = f_active.result()
            r_stream = f_stream.result()
            r_queued = f_queued.result()

        self.assertEqual(r_reject[0], 429, r_reject[2])
        rej_headers = {k.lower(): v for k, v in r_reject[1].items()}
        self.assertIn("retry-after", rej_headers)
        self.assertEqual(json.loads(r_reject[2])["error"]["code"], "queue_full")

        self.assertEqual(r_active[0], 200)
        self.assertEqual(r_stream[0], 200)
        self.assertIn(b": mlx-queue pos=", r_stream[2])
        self.assertIn(b"eta_ms=", r_stream[2])
        self.assertIn(b"data: [DONE]", r_stream[2])

        self.assertEqual(r_queued[0], 200)
        q_headers = {k.lower(): v for k, v in r_queued[1].items()}
        self.assertGreaterEqual(int(q_headers["x-mlx-queue-position"]), 1)

        # Queued client disconnecting immediately cancels its slot
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f_hold = pool.submit(self._post, {"messages": [{"role": "user", "content": "hold"}]}, {"X-MLX-Agent-Id": "h"})
            time.sleep(0.06)
            raw_conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
            raw_conn.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": "drop"}]}), {"X-MLX-Agent-Id": "drop"})
            deadline = time.monotonic() + 2
            while self.server.controller.admission_queue.depth < 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertGreaterEqual(self.server.controller.admission_queue.depth, 1)
            raw_conn.close()
            deadline = time.monotonic() + 2
            while self.server.controller.admission_queue.depth > 0 and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(self.server.controller.admission_queue.depth, 0)
            self.assertEqual(f_hold.result()[0], 200)

        # Check /_mlx/status exposes queue and ewma
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request("GET", "/_mlx/status", headers={"Authorization": "Bearer ctrl-secret"})
            resp = conn.getresponse()
            snap = json.loads(resp.read())
            self.assertEqual(resp.status, 200)
            self.assertIn("queue", snap)
            self.assertIn("ewma", snap)
            self.assertEqual(snap["queue"]["max_active"], 1)
            self.assertEqual(snap["queue"]["max_queued"], 2)
            self.assertIsNotNone(snap["ewma"]["request_duration_seconds"])
            self.assertIsNotNone(snap["ewma"]["cold_load_seconds"])
        finally:
            conn.close()


class TaskQueueTests(unittest.TestCase):
    def setUp(self):
        from mlx_agent import task_serving
        from mlx_agent.backends import load_manifests
        from mlx_agent.compute import ComputeLease, process_birth_identity
        from mlx_agent.jit_serve import model_fingerprint
        from mlx_agent.model_serving import acquire
        from mlx_agent.task_identity import capture_identity
        from mlx_agent.task_serve import TaskServer

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.model = self.root / "model"
        self.model.mkdir()
        (self.model / "config.json").write_text('{"model_type":"laya"}')
        (self.model / "model.safetensors").write_bytes(b"fixture")
        self.gate = self.root / "release-job"
        self.order_log = self.root / "order.log"
        (self.root / "fixture_port.py").write_text(
            "import time\n"
            "from pathlib import Path\n"
            "def load(path, **options): return object(), object()\n"
            "def predict(model, tokenizer, state, questions):\n"
            f"    order_log = Path({str(self.order_log)!r})\n"
            "    with order_log.open('a') as f: f.write(state + '\\n')\n"
            "    if state.startswith('hold'):\n"
            f"        marker = Path({str(self.gate)!r})\n"
            "        deadline = time.monotonic() + 8\n"
            "        while not marker.exists() and time.monotonic() < deadline:\n"
            "            time.sleep(0.01)\n"
            "    return {'answers': {'route': state}}\n"
        )
        identity = capture_identity(self.model, load_manifests()["mlx-embeddings"], Path(sys.executable))
        config = {
            "local_path": str(self.model),
            "model": str(self.model),
            "runtime": "tasks",
            "fingerprint": model_fingerprint(self.model),
            "jit": True,
            "task_runtime_fingerprint": task_serving.runtime_fingerprint(identity["backend"]),
            "port": 0,
            "task_identity": identity,
            "task_kinds": ["classification"],
            "task_state_dir": str(self.root / "tasks"),
            "max_tokens": 0,
            "worker_argv": [sys.executable],
            "control_token": "a" * 32,
            "memory_state_dir": str(self.root / "memory"),
            "compute_state_dir": str(self.root / "compute"),
            "memory_policy": {"keep_loaded": True},
            "max_queued_tasks": 4,
        }
        self.env_patch = mock.patch.dict(os.environ, {"XDG_STATE_HOME": str(self.root / "state")})
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)
        self.disc_patch = mock.patch("mlx_agent.service_registry.discover_services", return_value={"services": [], "errors": []})
        self.disc_patch.start()
        self.addCleanup(self.disc_patch.stop)

        self.server = TaskServer(("127.0.0.1", 0), config)
        service = {"port": self.server.server_port, "runtime": "tasks", "auth_required": False}
        claim = acquire(str(self.model), kind="service", service=service, root=self.root / "state" / "mlx-agent/model-serving")
        claim.update(state="active", pid=os.getpid(), birth=process_birth_identity(os.getpid()), pgid=os.getpgrp(), jit=False, ready=True)
        self.server.controller.resident.model_serving_claim = claim
        self.server.controller.config["port"] = self.server.server_port
        self.server.controller.resident.environment = dict(os.environ, PYTHONPATH=str(self.root))
        self.port = self.server.server_port

        def planner(model, request):
            return {
                "backend": "mlx-embeddings",
                "model": model,
                "request": request,
                "argv": [
                    sys.executable,
                    str(Path(task_serving.__file__).with_name("decide_runner.py")),
                    "--module", "fixture_port",
                    "--model", model,
                    "--request", request,
                ],
            }

        for ctx in (
            mock.patch("mlx_agent.task_kinds.plan_decide", side_effect=planner),
            mock.patch("mlx_agent.inference_runner.sync_ports"),
            mock.patch(
                "mlx_agent.task_serving.ComputeLease",
                side_effect=lambda op, root=None, **kw: ComputeLease(op, self.root / "compute", **kw),
            ),
        ):
            ctx.start()
            self.addCleanup(ctx.stop)

        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self.thread.start()
        self.addCleanup(self._close)

    def _close(self):
        self.gate.touch()
        self.server.shutdown()
        self.thread.join(timeout=5)
        self.server.controller.close()
        self.server.server_close()

    def _req(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        try:
            conn.request(method, path, json.dumps(body) if body is not None else None, headers or {})
            resp = conn.getresponse()
            raw = resp.read()
            return resp.status, {k.lower(): v for k, v in resp.getheaders()}, json.loads(raw)
        finally:
            conn.close()

    def _submit(self, state, agent=None):
        headers = {"X-MLX-Agent-Id": agent} if agent else {}
        return self._req(
            "POST",
            "/v1/tasks",
            {"kind": "classification", "parameters": {"state": state, "questions": {"route": {"type": "choice", "instructions": "c"}}}},
            headers,
        )

    def test_concurrent_tasks_queue_fairly_expose_eta_keep_schema_valid_and_cap_with_429(self):
        # 1st task starts active and holds
        s1, h1, r1 = self._submit("hold-1", agent="setup")
        self.assertEqual(s1, 202, r1)
        self.assertEqual(r1["state"], "starting")
        self.assertEqual(r1["queue"]["position"], 0)
        self.assertEqual(h1["x-mlx-queue-position"], "0")
        self.assertIn("x-mlx-estimated-wait-ms", h1)
        self.assertIn("x-mlx-active-requests", h1)

        # Wait until task 1 is actually running
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if self.server.controller.store.get(r1["id"])["state"] == "running":
                break
            time.sleep(0.02)

        # Submit 4 queued tasks (fills max_queued_tasks=4): 3 from agent-a, 1 from agent-b
        s2, h2, r2 = self._submit("A1", agent="agent-a")
        s3, h3, r3 = self._submit("A2", agent="agent-a")
        s4, h4, r4 = self._submit("A3", agent="agent-a")
        s5, h5, r5 = self._submit("B1", agent="agent-b")
        for s, h, r in ((s2, h2, r2), (s3, h3, r3), (s4, h4, r4), (s5, h5, r5)):
            self.assertEqual(s, 202, r)
            self.assertEqual(r["state"], "starting")
            self.assertIn("queue", r)
            self.assertGreaterEqual(r["queue"]["position"], 1)
            self.assertGreaterEqual(r["queue"]["depth"], 1)
            self.assertGreaterEqual(r["queue"]["estimated_wait_seconds"], 0)
            self.assertIn("x-mlx-queue-position", h)
            # On-disk TaskStore record stays strictly schema-compatible (no extra 'queue' key!)
            stored = self.server.controller.store.get(r["id"])
            validate_record(stored)
            self.assertNotIn("queue", stored)

        # DRR places B1 at position 2 (behind A1, ahead of A2 and A3)!
        sg, hg, rg = self._req("GET", f"/v1/tasks/{r5['id']}")
        self.assertEqual(sg, 200)
        self.assertEqual(rg["state"], "starting")
        self.assertEqual(rg["queue"]["position"], 2)
        self.assertEqual(rg["queue"]["depth"], 4)
        self.assertEqual(hg["x-mlx-queue-position"], "2")

        # 5th queued task exceeds cap -> HTTP 429 + Retry-After!
        s_full, h_full, r_full = self._submit("overflow", agent="agent-c")
        self.assertEqual(s_full, 429, r_full)
        self.assertEqual(r_full["error"]["code"], "queue_full")
        self.assertIn("retry-after", h_full)

        # Cancel A3 while still queued -> immediately cancelled, frees queue slot!
        sc, _, rc = self._req("POST", f"/v1/tasks/{r4['id']}/cancel", {})
        self.assertEqual(sc, 200, rc)
        _, _, r4_after = self._req("GET", f"/v1/tasks/{r4['id']}")
        self.assertEqual(r4_after["state"], "cancelled")

        # Release hold-1 -> remaining tasks drain in DRR order: hold-1, A1, B1, A2
        self.gate.touch()
        for tid in (r1["id"], r2["id"], r3["id"], r5["id"]):
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                _, _, rec = self._req("GET", f"/v1/tasks/{tid}")
                if rec["state"] == "succeeded":
                    break
                self.assertNotEqual(rec["state"], "failed", rec)
                time.sleep(0.02)
            self.assertEqual(rec["state"], "succeeded", rec)

        order = self.order_log.read_text().splitlines()
        self.assertEqual(order, ["hold-1", "A1", "B1", "A2"])

    def test_systemone_coordinates_cleanly_with_active_task_without_409(self):
        s1, _, r1 = self._submit("hold-sys", agent="task-caller")
        self.assertEqual(s1, 202)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if self.server.controller.store.get(r1["id"])["state"] == "running":
                break
            time.sleep(0.02)

        def call_systemone():
            return self._req(
                "POST",
                "/v1/systemone",
                {"model": self.model.name, "state": "sys-decision",
                 "questions": {"route": {"type": "choice", "instructions": "c"}}},
                {"X-MLX-Agent-Id": "sys-caller"},
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(call_systemone)
            time.sleep(0.1)
            self.gate.touch()
            status, _, body = fut.result(timeout=10)
        self.assertEqual(status, 200, body)
        self.assertEqual(body["answers"], {"route": "sys-decision"})


class ServedRunQueueSeparationTests(unittest.TestCase):
    def test_queue_wait_does_not_consume_active_execution_timeout(self):
        # Task spends 30s queued (position 2 -> position 1) while active timeout is only 15s,
        # then transitions to running and finishes 10s later -> MUST succeed!
        now = [0.0]

        def clock():
            return now[0]

        def sleep(dt):
            now[0] += 15.0  # simulate 15s passing per poll

        responses = [
            # POST /v1/tasks at t=0 -> queued at pos 2
            {"id": "task-1", "state": "starting", "queue": {"position": 2, "depth": 2, "estimated_wait_seconds": 30.0}},
            # GET poll 1 at t=15 -> still queued at pos 1
            {"id": "task-1", "state": "starting", "queue": {"position": 1, "depth": 1, "estimated_wait_seconds": 15.0}},
            # GET poll 2 at t=30 -> now running! Active deadline starts at t=30 + 15 = 45
            {"id": "task-1", "state": "running", "queue": {"position": 0, "depth": 0, "estimated_wait_seconds": 0.0}},
            # GET poll 3 at t=45 -> wait: make step 10s so t=40 < 45 -> succeeded!
            {"id": "task-1", "state": "succeeded"},
            # GET /v1/tasks/task-1/result
            {"result": {"answers": {"route": "ok"}}},
        ]

        def sleep_10(dt):
            now[0] += 10.0

        with mock.patch.object(served, "execution_limit", return_value=60),              mock.patch.object(served, "_key", return_value=None),              mock.patch.object(served, "_json", side_effect=responses):
            # t=0 POST (queued), t=10 poll1 (queued), t=20 poll2 (running -> deadline=20+15=35), t=30 poll3 (succeeded)
            result = served.run({"port": 8085}, "speak", {"text": "hi"}, None, 15, clock=clock, sleep=sleep_10)
        self.assertEqual(result["answers"], {"route": "ok"})
        self.assertEqual(result["served"]["task_id"], "task-1")

    def test_active_execution_still_enforces_timeout_after_queue_wait(self):
        now = [0.0]
        calls = []

        def fake_json(port, key, method, path, body=None):
            calls.append((method, path))
            if method == "POST" and path == "/v1/tasks":
                return {"id": "task-2", "state": "starting", "queue": {"position": 1, "depth": 1, "estimated_wait_seconds": 20.0}}
            if method == "POST" and path.endswith("/cancel"):
                return {"id": "task-2", "cancel_requested": True}
            if now[0] < 20.0:
                return {"id": "task-2", "state": "starting", "queue": {"position": 1, "depth": 1, "estimated_wait_seconds": 10.0}}
            return {"id": "task-2", "state": "running", "queue": {"position": 0, "depth": 0, "estimated_wait_seconds": 0.0}}

        def sleep_10(dt):
            now[0] += 10.0

        with mock.patch.object(served, "execution_limit", return_value=60),              mock.patch.object(served, "_key", return_value=None),              mock.patch.object(served, "_json", side_effect=fake_json):
            with self.assertRaises(InferenceError) as ctx:
                served.run({"port": 8085}, "speak", {"text": "hi"}, None, 15, clock=lambda: now[0], sleep=sleep_10)
        self.assertEqual(ctx.exception.code, "served_timeout")
        # Should have waited past t=20 (queue), then timed out after t>=35 (active execution > 15s)
        self.assertGreaterEqual(now[0], 35.0)
        self.assertIn(("POST", "/v1/tasks/task-2/cancel"), calls)

    def test_queue_timeout_cancels_task_when_queue_budget_exceeded(self):
        now = [0.0]
        calls = []

        def fake_json(port, key, method, path, body=None):
            calls.append((method, path))
            if method == "POST" and path == "/v1/tasks":
                return {"id": "task-3", "state": "starting", "queue": {"position": 5, "depth": 5, "estimated_wait_seconds": 100.0}}
            if method == "POST" and path.endswith("/cancel"):
                return {"id": "task-3", "cancel_requested": True}
            return {"id": "task-3", "state": "starting", "queue": {"position": 5, "depth": 5, "estimated_wait_seconds": 100.0}}

        def sleep_10(dt):
            now[0] += 10.0

        with mock.patch.object(served, "execution_limit", return_value=60), \
             mock.patch.object(served, "_key", return_value=None), \
             mock.patch.object(served, "_json", side_effect=fake_json):
            with self.assertRaises(InferenceError) as ctx:
                served.run({"port": 8085}, "speak", {"text": "hi"}, None, 15, clock=lambda: now[0], sleep=sleep_10, queue_timeout=25)
        self.assertEqual(ctx.exception.code, "served_queue_timeout")
        self.assertIn(("POST", "/v1/tasks/task-3/cancel"), calls)

    def test_default_queue_capacities_match_spec(self):
        from mlx_agent.jit_serve import DEFAULT_MAX_ACTIVE, DEFAULT_MAX_QUEUED
        from mlx_agent.task_serving import TASK_MAX_QUEUED
        self.assertEqual(DEFAULT_MAX_ACTIVE, 4)
        self.assertEqual(DEFAULT_MAX_QUEUED, 64)
        self.assertEqual(TASK_MAX_QUEUED, 32)


if __name__ == "__main__":
    unittest.main()
