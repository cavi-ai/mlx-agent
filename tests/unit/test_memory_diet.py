"""Regression tests for 128 GB Memory Diet (M1 headroom, M2 phantom/idle, M3 cache & LRU peer eviction)."""
import concurrent.futures
import http.client
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from unittest import mock

from mlx_agent import allocator_cache, memory_policy
from mlx_agent.jit_serve import GatewayError, ModelWorker, available_memory_bytes, make_server, model_fingerprint
from mlx_agent.memory_budget import account
from mlx_agent.private_serve import guarded_handler, private_server_class
from mlx_agent.residency import MemoryAdmissionError, MemoryRegistry
from mlx_agent.task_serving import TaskModelWorker


FAKE_WORKER_SCRIPT = '''
import argparse, json, time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from socketserver import TCPServer
p = argparse.ArgumentParser()
p.add_argument('--model'); p.add_argument('--port', type=int)
p.add_argument('--host', default='127.0.0.1')
p.add_argument('--stream-release')
a = p.parse_args()
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def do_GET(self):
        self.send_response(200); self.end_headers()
        self.wfile.write(b'{"data":[]}')
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.send_response(200); self.end_headers()
        if body.get('stream'):
            self.wfile.write(b'data: {"choices":[{"index":0,"delta":{"content":"hi"}}]}\\n\\n')
            self.wfile.flush()
            if a.stream_release:
                deadline = time.monotonic() + 10
                while not Path(a.stream_release).exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
            self.wfile.write(b'data: [DONE]\\n\\n')
            self.wfile.flush()
        else:
            self.wfile.write(json.dumps({'model': body['model'], 'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'ok'}}]}).encode())
class Server(ThreadingHTTPServer):
    def server_bind(self):
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]
Server(('127.0.0.1', a.port), Handler).serve_forever()
'''


class MemoryDietM1Tests(unittest.TestCase):
    def test_m1_available_memory_counts_speculative_and_purgeable_by_default(self):
        output = (
            "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
            "Pages free: 100.\n"
            "Pages inactive: 200.\n"
            "Pages speculative: 300.\n"
            "Pages purgeable: 400.\n"
        )
        with mock.patch("mlx_agent.jit_serve.sys.platform", "darwin"), \
             mock.patch("mlx_agent.jit_serve.subprocess.run") as run:
            run.return_value.stdout = output
            self.assertEqual(available_memory_bytes(), 1000 * 16384)
            self.assertEqual(available_memory_bytes(("free", "inactive")), 300 * 16384)
            self.assertEqual(available_memory_bytes(("free", "purgeable")), 500 * 16384)

    def test_m1_missing_optional_page_classes_default_to_zero(self):
        output = (
            "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
            "Pages free: 10.\n"
            "Pages inactive: 20.\n"
        )
        with mock.patch("mlx_agent.jit_serve.sys.platform", "darwin"), \
             mock.patch("mlx_agent.jit_serve.subprocess.run") as run:
            run.return_value.stdout = output
            self.assertEqual(available_memory_bytes(), 30 * 16384)

    def test_m1_corrupt_vm_stat_without_any_matching_pages_returns_none(self):
        output = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nGarbage line\n"
        with mock.patch("mlx_agent.jit_serve.sys.platform", "darwin"), \
             mock.patch("mlx_agent.jit_serve.subprocess.run") as run:
            run.return_value.stdout = output
            self.assertIsNone(available_memory_bytes())

    def test_m1_policy_allows_purgeable_page_class(self):
        self.assertIn("purgeable", memory_policy.AVAILABLE_PAGES)
        self.assertEqual(
            memory_policy.DEFAULT_AVAILABLE_PAGES,
            ("free", "inactive", "speculative", "purgeable"),
        )
        validated = memory_policy.validate({"available_pages": ["purgeable", "free"]})
        self.assertEqual(validated["available_pages"], ["free", "purgeable"])


class MemoryDietM2Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()

    def test_m2_resident_worker_charges_observed_phys_footprint_not_inflated_estimate(self):
        gb = 1_000_000_000
        rows = {
            101: {"parent": 1, "group": 101, "rss": 1 * gb, "physical_bytes": 1 * gb, "identity": "owner"},
            201: {"parent": 101, "group": 201, "rss": 10 * gb, "physical_bytes": 30 * gb, "identity": "worker"},
        }
        registry = MemoryRegistry(
            self.root / "mem",
            owner=(101, "owner"),
            inspector=lambda pid: rows.get(pid, {}).get("identity"),
            alive=lambda pid: pid in rows,
            group_probe=lambda _pgid: [],
            process_probe=lambda: rows,
        )
        registry.configure_budget(90 * gb, 10 * gb)  # 80 GB admission
        # Inflated static cold estimate of 65 GB.
        registry.reserve("first", "a" * 64, 65 * gb, 0, 0, lambda: 100 * gb)
        registry.launching("first")
        registry.bind_worker("first", 201, "worker", 201)
        registry.settle("first", workspace_bytes=0)

        budget = registry.snapshot()["agent_budget"]
        self.assertEqual(budget["allocations"]["first"]["resident_bytes"], 30 * gb)
        self.assertEqual(budget["accounted_bytes"], 31 * gb)
        # With phantom +35 GB gone, a second 45 GB model fits inside 80 GB admission!
        registry.reserve("second", "b" * 64, 45 * gb, 0, 0, lambda: 100 * gb)

    def test_m2_launching_and_unobservable_workers_still_fail_safe_to_estimate(self):
        gb = 1_000_000_000
        policy = {"schema": "agent-memory-budget/1", "limit_bytes": 100 * gb, "reserve_bytes": 0, "external": []}
        rows = {
            101: {"parent": 1, "group": 101, "rss": 1 * gb, "physical_bytes": 1 * gb, "identity": "owner"},
            201: {"parent": 101, "group": 201, "rss": 1 * gb, "physical_bytes": 2 * gb, "identity": "worker"},
        }
        # Launching worker with tiny 2 GB observed footprint MUST still charge full 65 GB reservation.
        launching_entry = {
            "owner": [101, "owner"],
            "worker": {"pid": 201, "identity": "worker", "pgid": 201},
            "phase": "launching",
            "model_key": "a" * 64,
            "resident_bytes": 65 * gb,
            "workspace_bytes": 0,
            "growth_bytes": 0,
            "reserved_bytes": 65 * gb,
            "headroom_bytes": 0,
            "telemetry": None,
        }
        res_launching = account(policy, {"k": launching_entry}, rows, (101, "owner"))
        self.assertEqual(res_launching["allocations"]["k"]["pending_bytes"], 65 * gb)

        # Resident entry whose worker PID is missing from process table MUST still fall back to estimate.
        missing_entry = dict(launching_entry, phase="resident", reserved_bytes=0,
                             worker={"pid": 999, "identity": "gone", "pgid": 999})
        res_missing = account(policy, {"k": missing_entry}, rows, (101, "owner"))
        self.assertEqual(res_missing["allocations"]["k"]["resident_bytes"], 65 * gb)

    def test_m2_reserve_execution_uses_observed_resident_not_inflated_floor(self):
        gb = 1_000_000_000
        rows = {
            101: {"parent": 1, "group": 101, "rss": 1 * gb, "physical_bytes": 1 * gb, "identity": "owner"},
            201: {"parent": 101, "group": 201, "rss": 10 * gb, "physical_bytes": 30 * gb, "identity": "worker"},
        }
        registry = MemoryRegistry(
            self.root / "mem-exec",
            owner=(101, "owner"),
            inspector=lambda pid: rows.get(pid, {}).get("identity"),
            alive=lambda pid: pid in rows,
            group_probe=lambda _pgid: [],
            process_probe=lambda: rows,
        )
        registry.configure_budget(90 * gb, 10 * gb)
        registry.reserve("first", "a" * 64, 65 * gb, 2 * gb, 0, lambda: 100 * gb)
        registry.launching("first")
        registry.bind_worker("first", 201, "worker", 201)
        registry.settle("first", workspace_bytes=0)
        # Observed resident is 30 GB + 2 GB workspace = 32 GB, so a 40 GB route cap MUST be admitted.
        grant = registry.reserve_execution("first", limit_bytes=40 * gb, probe=lambda: 100 * gb)
        self.assertEqual(grant, 40 * gb)

    def test_m2_weight_overhead_ratio_lowered_to_0_03(self):
        self.assertEqual(memory_policy.WEIGHT_OVERHEAD_RATIO, 0.03)
        plan = {"runtime": "splash", "splash_weight_bytes": 10_000_000_000, "local_path": "/missing"}
        outcome = memory_policy.reservation(memory_policy.validate(None), plan)
        self.assertEqual(outcome["size"], math.ceil(10_000_000_000 * 1.03 + 1_500_000_000))

    def _start_chat_worker(self):
        model = self.root / "model"
        model.mkdir()
        (model / "config.json").write_text("{}")
        (model / "model.safetensors").write_bytes(b"fixture")
        worker_script = self.root / "worker.py"
        worker_script.write_text(FAKE_WORKER_SCRIPT)
        release_flag = self.root / "release-stream"
        config = {
            "model": str(model),
            "local_path": str(model),
            "fingerprint": model_fingerprint(model),
            "control_token": "tok-diet",
            "worker_argv": [
                sys.executable, str(worker_script),
                "--model", str(model), "--port", "{worker_port}",
                "--stream-release", str(release_flag),
            ],
            "max_tokens": 128,
            "compute_state_dir": str(self.root / "compute"),
            "memory_state_dir": str(self.root / "memory"),
            "state_path": str(self.root / "state.json"),
        }
        server = make_server(config, port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.server_close)
        self.addCleanup(server.controller.close)
        self.addCleanup(server.shutdown)
        server.controller.memory_probe = lambda: 50_000_000_000
        return server, release_flag

    def _open_chat(self, server, *, stream=False):
        conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
        self.addCleanup(conn.close)
        conn.request("POST", "/v1/chat/completions", json.dumps({"messages": [], "stream": stream}),
                     {"Content-Type": "application/json"})
        return conn.getresponse()

    def _wait_for_idle_workspace_release(self, worker):
        with worker.condition:
            self.assertTrue(worker.condition.wait_for(
                lambda: worker.active_requests == 0 and worker.memory_registry.snapshot()["reserved_bytes"] == 0,
                timeout=2,
            ))

    def test_m2_idle_chat_worker_clears_workspace_and_re_reserves_while_active(self):
        server, release_flag = self._start_chat_worker()
        worker = server.controller
        response = self._open_chat(server)
        self.assertEqual(response.status, 200)
        response.read()
        self._wait_for_idle_workspace_release(worker)

        response = self._open_chat(server, stream=True)
        try:
            self.assertEqual(response.status, 200)
            self.assertIn(b"hi", response.readline())
            self.assertEqual(worker.memory_registry.snapshot()["reserved_bytes"], worker.workspace_bytes)
        finally:
            release_flag.touch()
        response.read()
        self._wait_for_idle_workspace_release(worker)

    def test_m2_idle_workspace_release_cannot_clear_a_new_request_reservation(self):
        server, release_flag = self._start_chat_worker()
        worker = server.controller
        first = self._open_chat(server, stream=True)
        self.assertEqual(first.status, 200)
        self.assertIn(b"hi", first.readline())
        sampling = threading.Event()
        allow_settlement = threading.Event()
        settlement_finished = threading.Event()
        observe = worker._observed_worker_bytes
        settle = worker._settle_idle_memory

        def observe_after_wait():
            sampling.set()
            allow_settlement.wait(5)
            return observe()

        def signal_settlement(*args):
            try:
                return settle(*args)
            finally:
                settlement_finished.set()

        with (mock.patch.object(worker, "_observed_worker_bytes", side_effect=observe_after_wait),
              mock.patch.object(worker, "_settle_idle_memory", side_effect=signal_settlement)):
            try:
                release_flag.touch()
                while line := first.readline():
                    if line.strip() == b"data: [DONE]":
                        break
                self.assertTrue(sampling.wait(5))
                release_flag.unlink()
                second = self._open_chat(server, stream=True)
                self.assertEqual(second.status, 200)
                self.assertIn(b"hi", second.readline())
                allow_settlement.set()
                self.assertTrue(settlement_finished.wait(5))
                self.assertEqual(worker.memory_registry.snapshot()["reserved_bytes"], worker.workspace_bytes)
            finally:
                allow_settlement.set()
                release_flag.touch()

    def test_m2_task_serving_workspace_bytes_bounds_and_decays_after_spike(self):
        model = self.root / "task-model"
        model.mkdir()
        (model / "config.json").write_text("{}")
        (model / "model.safetensors").write_bytes(b"fixture")
        config = {
            "model": str(model),
            "local_path": str(model),
            "fingerprint": model_fingerprint(model),
            "runtime": "tasks",
            "task_kinds": ["embedding"],
            "task_state_dir": str(self.root / "tasks"),
            "control_token": "tok-task",
            "worker_argv": [sys.executable, "-c", "pass"],
            "max_tokens": 0,
            "compute_state_dir": str(self.root / "compute"),
            "memory_state_dir": str(self.root / "memory"),
            "port": 0,
        }
        worker = TaskModelWorker(config)
        self.addCleanup(worker.close)
        worker.memory_probe = lambda: 100_000_000_000
        worker._check_memory()

        # Huge 50 GB spike should be bounded rather than unbounded.
        worker.resident.telemetry = {
            "schema": "worker-memory/1",
            "active_bytes": 1_000_000_000,
            "cache_bytes": 0,
            "peak_bytes": 51_000_000_000,
            "loads": 1,
            "cache_hits": 0,
            "load_seconds": 0.1,
            "captured_at": time.time(),
        }
        self.assertTrue(worker._settle_task_memory())
        after_spike = worker.workspace_bytes
        self.assertLessEqual(after_spike, TaskModelWorker.MAX_WORKSPACE_BYTES)
        self.assertGreater(after_spike, 1_500_000_000)

        # Subsequent small job must decay workspace_bytes downward instead of sticking at max().
        worker.resident.telemetry = {
            "schema": "worker-memory/1",
            "active_bytes": 1_000_000_000,
            "cache_bytes": 0,
            "peak_bytes": 1_200_000_000,
            "loads": 1,
            "cache_hits": 1,
            "load_seconds": 0.1,
            "captured_at": time.time(),
        }
        self.assertTrue(worker._settle_task_memory())
        self.assertLess(worker.workspace_bytes, after_spike)
        second = worker.workspace_bytes
        self.assertTrue(worker._settle_task_memory())
        self.assertLess(worker.workspace_bytes, second)


class MemoryDietM3Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="mlx-diet-m3-", dir="/tmp")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()

    def test_m3_allocator_cache_clear_loaded_cache_does_not_import_mlx(self):
        with mock.patch.dict(sys.modules, {"mlx.core": None}), mock.patch("importlib.import_module") as imp:
            self.assertIsNone(allocator_cache.clear_loaded_cache())
            imp.assert_not_called()

        state = {"cache": 8 * 1024**2, "sync": 0, "clear": 0}
        core = types.SimpleNamespace(
            set_cache_limit=lambda v: v,
            get_cache_memory=lambda: state["cache"],
            synchronize=lambda: state.__setitem__("sync", state["sync"] + 1),
            clear_cache=lambda: (state.__setitem__("clear", state["clear"] + 1), state.__setitem__("cache", 0)),
        )
        with mock.patch.dict(sys.modules, {"mlx.core": core}):
            released = allocator_cache.clear_loaded_cache()
        self.assertEqual(released, 8 * 1024**2)
        self.assertEqual((state["sync"], state["clear"], state["cache"]), (1, 1, 0))

    def test_m3_private_serve_clears_metal_cache_only_when_idle(self):
        sock_path = str(self.root / "worker.sock")
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(sock_path)
        listener.listen(8)
        self.addCleanup(listener.close)

        entered = threading.Event()
        release_first = threading.Event()
        second_started = threading.Event()
        events = []

        class SlowHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                tag = body["messages"][0]["content"]
                if tag == "first":
                    entered.set()
                    release_first.wait(5)
                elif tag == "second":
                    second_started.set()
                    time.sleep(0.15)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({"tag": tag}).encode())

        core = types.SimpleNamespace(
            synchronize=lambda: events.append("sync"),
            clear_cache=lambda: events.append("clear"),
        )
        handler = guarded_handler(SlowHandler, "/local/model", max_tokens=32)
        server_cls = private_server_class(os.dup(listener.fileno()))
        server = server_cls(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        def send(tag):
            payload = json.dumps({"messages": [{"role": "user", "content": tag}]}).encode()
            frame = (
                "POST /v1/chat/completions HTTP/1.1\r\n"
                "Host: 127.0.0.1\r\n"
                "Content-Type: application/json\r\n"
                f"Content-Length: {len(payload)}\r\n"
                "Connection: close\r\n\r\n"
            ).encode() + payload
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
                conn.settimeout(5)
                conn.connect(sock_path)
                conn.sendall(frame)
                with http.client.HTTPResponse(conn) as resp:
                    resp.begin()
                    return resp.status, resp.read()

        with mock.patch.dict(sys.modules, {"mlx.core": core}):
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(send, "first")
                self.assertTrue(entered.wait(2))
                f2 = pool.submit(send, "second")
                self.assertTrue(second_started.wait(2))
                # Release first while second is still in-flight: must NOT clear cache yet!
                release_first.set()
                self.assertEqual(f1.result(timeout=5)[0], 200)
                self.assertEqual(events, [])
                self.assertEqual(f2.result(timeout=5)[0], 200)
            # Once both finish (active_requests == 0), synchronize + clear_cache must have fired once!
            self.assertEqual(events, ["sync", "clear"])

    def _start_sibling_gateway(self, name, receipts_root_dir, memory_dir, compute_dir, worker_script,
                               policy=None, stream_release=None):
        model = self.root / name
        model.mkdir(exist_ok=True)
        (model / "config.json").write_text("{}")
        (model / "model.safetensors").write_bytes(b"fixture")
        serve_dir = receipts_root_dir / ".mlx-agent-receipts" / "serve"
        serve_dir.mkdir(parents=True, exist_ok=True)
        argv = [sys.executable, str(worker_script), "--model", str(model), "--port", "{worker_port}"]
        if stream_release is not None:
            argv += ["--stream-release", str(stream_release)]
        config = {
            "model": str(model),
            "local_path": str(model),
            "fingerprint": model_fingerprint(model),
            "control_token": f"tok-memory-diet-{name}-0123456789",
            "worker_argv": argv,
            "max_tokens": 128,
            "compute_state_dir": str(compute_dir),
            "memory_state_dir": str(memory_dir),
            "memory_policy": policy or {},
        }
        server = make_server(config, port=0)
        port = server.server_port
        config["port"] = port
        config_path = serve_dir / f"{port}.jit-config.json"
        config["config_path"] = str(config_path)
        config["state_path"] = str(serve_dir / f"{port}.jit-state.json")
        config_path.write_text(json.dumps(config))
        os.chmod(config_path, 0o600)
        receipt = {
            "kind": "serve",
            "repo": None,
            "path": str(model),
            "runtime": "mlx_lm",
            "port": port,
            "pid": os.getpid(),
            "jit": True,
            "argv": list(sys.argv),
            "started_at": "2026-12-10T10:00:00Z",
        }
        receipt_path = serve_dir / f"{port}.json"
        receipt_path.write_text(json.dumps(receipt))
        os.chmod(receipt_path, 0o600)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.server_close)
        self.addCleanup(server.controller.close)
        self.addCleanup(server.shutdown)
        return server

    @staticmethod
    def _chat(port, stream=False):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            conn.request("POST", "/v1/chat/completions",
                         json.dumps({"messages": [], "stream": stream}),
                         {"Content-Type": "application/json"})
            resp = conn.getresponse()
            body = resp.read()
            return resp.status, json.loads(body) if body else {}
        finally:
            conn.close()

    def test_m3_cold_insufficient_headroom_evicts_lru_idle_sibling_only(self):
        worker_script = self.root / "worker.py"
        worker_script.write_text(FAKE_WORKER_SCRIPT)
        receipts_root = self.root / "receipts"
        mem_dir = self.root / "memory"
        comp_dir = self.root / "compute"

        peer_pinned = self._start_sibling_gateway("pinned", receipts_root, mem_dir, comp_dir, worker_script,
                                                  policy={"keep_loaded": True})
        peer_lru = self._start_sibling_gateway("lru", receipts_root, mem_dir, comp_dir, worker_script)
        peer_mru = self._start_sibling_gateway("mru", receipts_root, mem_dir, comp_dir, worker_script)
        busy_release = self.root / "busy-release"
        peer_busy = self._start_sibling_gateway("busy", receipts_root, mem_dir, comp_dir, worker_script,
                                                stream_release=busy_release)
        cold = self._start_sibling_gateway("cold", receipts_root, mem_dir, comp_dir, worker_script)

        for s in (peer_pinned, peer_lru, peer_mru, peer_busy):
            s.controller.memory_probe = lambda: 100_000_000_000

        # Load all 4 peers; set distinct LRU timestamps (pinned oldest, then lru, then mru).
        self.assertEqual(self._chat(peer_pinned.server_port)[0], 200)
        self.assertEqual(self._chat(peer_lru.server_port)[0], 200)
        self.assertEqual(self._chat(peer_mru.server_port)[0], 200)
        peer_pinned.controller.last_activity_at = 100.0
        peer_lru.controller.last_activity_at = 200.0
        peer_mru.controller.last_activity_at = 300.0

        # Hold peer_busy active with an open stream!
        busy_conn = http.client.HTTPConnection("127.0.0.1", peer_busy.server_port, timeout=10)
        self.addCleanup(busy_conn.close)
        busy_conn.request("POST", "/v1/chat/completions", json.dumps({"messages": [], "stream": True}),
                          {"Content-Type": "application/json"})
        busy_resp = busy_conn.getresponse()
        self.assertEqual(busy_resp.status, 200)
        self.assertIn(b"hi", busy_resp.readline())

        # Cold peer's probe sees insufficient headroom until peer_lru is unloaded!
        def dynamic_probe():
            if peer_lru.controller.model_state == "loaded":
                return 100  # insufficient_headroom
            return 50_000_000_000

        cold.controller.memory_probe = dynamic_probe

        try:
            with mock.patch("mlx_agent.serve._argv_matches", return_value=True):
                status, _ = self._chat(cold.server_port)
            self.assertEqual(status, 200)
            self.assertEqual(cold.controller.model_state, "loaded")
            # LRU idle non-pinned peer was evicted!
            self.assertEqual(peer_lru.controller.model_state, "unloaded")
            # Pinned peer, MRU peer (not needed once LRU freed enough), and busy peer MUST remain loaded!
            self.assertEqual(peer_pinned.controller.model_state, "loaded")
            self.assertEqual(peer_mru.controller.model_state, "loaded")
            self.assertEqual(peer_busy.controller.model_state, "loaded")
        finally:
            busy_release.write_text("go")
            busy_resp.read()

    def test_m3_cold_agent_budget_exceeded_evicts_idle_sibling_and_retries(self):
        worker_script = self.root / "worker.py"
        worker_script.write_text(FAKE_WORKER_SCRIPT)
        receipts_root = self.root / "receipts-budget"
        mem_dir = self.root / "memory-budget"
        comp_dir = self.root / "compute-budget"

        peer_idle = self._start_sibling_gateway("idle-peer", receipts_root, mem_dir, comp_dir, worker_script)
        cold = self._start_sibling_gateway("cold-peer", receipts_root, mem_dir, comp_dir, worker_script)
        peer_idle.controller.memory_probe = lambda: 100_000_000_000
        cold.controller.memory_probe = lambda: 100_000_000_000

        self.assertEqual(self._chat(peer_idle.server_port)[0], 200)
        with peer_idle.controller.condition:
            self.assertTrue(peer_idle.controller.condition.wait_for(
                lambda: peer_idle.controller.active_requests == 0, timeout=2))

        # Configure shared agent memory budget so peer_idle + cold exceeds budget, but cold alone fits!
        gb = 1_000_000_000
        # Fake process probe: owner 1 GB, peer_idle worker 50 GB -> budget 55 GB blocks cold (1.5 GB) until peer_idle unloads!
        peer_pid = peer_idle.controller.process.pid
        peer_ident = peer_idle.controller.worker_identity
        owner_pid = os.getpid()
        from mlx_agent.compute import process_identity
        owner_ident = process_identity(owner_pid)

        def fake_processes():
            rows = {owner_pid: {"parent": 1, "group": os.getpgrp(), "rss": 1 * gb, "physical_bytes": 1 * gb, "identity": owner_ident}}
            if peer_idle.controller.process is not None and peer_idle.controller.process.poll() is None:
                rows[peer_pid] = {"parent": owner_pid, "group": peer_pid, "rss": 50 * gb, "physical_bytes": 50 * gb, "identity": peer_ident}
            if cold.controller.process is not None and cold.controller.process.poll() is None:
                c_pid = cold.controller.process.pid
                rows[c_pid] = {"parent": owner_pid, "group": c_pid, "rss": 2 * gb, "physical_bytes": 2 * gb, "identity": cold.controller.worker_identity}
            return rows

        peer_idle.controller.memory_registry.process_probe = fake_processes
        cold.controller.memory_registry.process_probe = fake_processes
        cold.controller.memory_registry.configure_budget(52 * gb, 0)

        with mock.patch("mlx_agent.serve._argv_matches", return_value=True):
            status, body = self._chat(cold.server_port)
        self.assertEqual(status, 200, body)
        self.assertEqual(peer_idle.controller.model_state, "unloaded")
        self.assertEqual(cold.controller.model_state, "loaded")


if __name__ == "__main__":
    unittest.main()
