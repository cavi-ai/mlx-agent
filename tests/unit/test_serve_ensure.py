"""Single-flight serve ensure and --reuse-existing endpoint deduplication tests."""
import hashlib
import io
import json
import os
import socket
import threading
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from mlx_agent import model_serving
from mlx_agent.cli import _run_serve, build_parser
from mlx_agent.serve import (
    SERVE_RECEIPT_KIND,
    SERVE_RECEIPT_SCHEMA_VERSION,
    ServeError,
    load_recipes,
    plan_start,
    receipts_root,
    start_serve,
)


RECIPES = load_recipes()


def _make_model_dir(parent, name="model"):
    model = parent / name
    model.mkdir(parents=True, exist_ok=True)
    (model / "config.json").write_text(json.dumps({"model_type": "llama"}))
    (model / "model.safetensors").write_bytes(b"weights")
    return model


def _write_key_file(parent, name, secret):
    path = parent / name
    path.write_text(secret + "\n")
    path.chmod(0o600)
    return path


def _command_for_receipt(receipt):
    return " ".join(receipt["argv"])


class ServeEnsureTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.state_home = self.root / "xdg-state"
        self.state_home.mkdir(mode=0o700)
        self.claim_root = self.state_home / "mlx-agent" / "model-serving"
        self.receipts_dir = self.root / "work"
        self.receipts_dir.mkdir(mode=0o700)
        self.model = _make_model_dir(self.root, "model-a")
        self.birth = "Thu Dec 10 12:00:00 2026"
        env_patch = patch.dict(os.environ, {"XDG_STATE_HOME": str(self.state_home)})
        env_patch.start()
        self.addCleanup(env_patch.stop)

    def _start_ready_service(self, plan, *, pid=None, birth=None, receipts_dir=None, claim_root=None):
        pid = os.getpid() if pid is None else pid
        birth = self.birth if birth is None else birth
        receipts_dir = self.receipts_dir if receipts_dir is None else receipts_dir
        claim_root = self.claim_root if claim_root is None else claim_root
        with patch("mlx_agent.compute.process_birth_identity", return_value=birth), \
             patch("mlx_agent.compute.process_alive", return_value=True), \
             patch("mlx_agent.serve._pid_start", return_value=birth), \
             patch("mlx_agent.service_registry.discover_services", return_value={"services": [], "errors": []}):
            outcome = start_serve(
                plan,
                receipts_dir=str(receipts_dir),
                confirm=True,
                preview_hash=plan["preview_hash"],
                which=lambda exe: "/usr/local/bin/" + exe,
                model_present=lambda repo: True,
                port_free=lambda port: True,
                spawn=lambda argv, log_path: pid,
                readiness=lambda url, deadline: True,
                now=lambda: "2026-12-10T12:00:00+00:00",
            )
        self.assertEqual(outcome["status"], "started")
        return outcome["receipt"]

    def test_find_reusable_claim_reuses_live_ready_non_jit_service(self):
        plan_a = plan_start(None, "mlx_lm", RECIPES, path=str(self.model), port=8121)
        receipt = self._start_ready_service(plan_a, pid=4101)
        plan_b = plan_start(None, "mlx_lm", RECIPES, path=str(self.model), port=8122)

        with patch("mlx_agent.compute.process_birth_identity", return_value=self.birth), \
             patch("mlx_agent.compute.process_alive", return_value=True), \
             patch("mlx_agent.serve._pid_command", return_value=_command_for_receipt(receipt)):
            match = model_serving.find_reusable_claim(self.claim_root, plan_b)

        self.assertIsNotNone(match)
        self.assertEqual(match["receipt"]["port"], 8121)
        self.assertEqual(match["receipt"]["pid"], 4101)
        self.assertEqual(match["endpoint"]["origin"], "http://127.0.0.1:8121")
        self.assertEqual(match["endpoint"]["api_base"], "http://127.0.0.1:8121/v1")
        self.assertEqual(match["endpoint"]["runtime"], "mlx_lm")
        self.assertEqual(match["endpoint"]["state"], "ready")
        self.assertFalse(match["endpoint"]["auth_required"])

    def test_start_serve_reuse_existing_returns_reused_without_spawning(self):
        plan_a = plan_start(None, "mlx_lm", RECIPES, path=str(self.model), port=8131)
        receipt = self._start_ready_service(plan_a, pid=4102)
        plan_b = plan_start(None, "mlx_lm", RECIPES, path=str(self.model), reuse_existing=True)
        spawned = []

        with patch("mlx_agent.compute.process_birth_identity", return_value=self.birth), \
             patch("mlx_agent.compute.process_alive", return_value=True), \
             patch("mlx_agent.serve._pid_command", return_value=_command_for_receipt(receipt)), \
             patch("mlx_agent.service_registry.discover_services", return_value={"services": [], "errors": []}):
            outcome = start_serve(
                plan_b,
                receipts_dir=str(self.receipts_dir),
                confirm=True,
                preview_hash=plan_b["preview_hash"],
                which=lambda exe: "/usr/local/bin/" + exe,
                port_free=lambda port: False,
                spawn=lambda argv, log_path: spawned.append(argv) or 9999,
                readiness=lambda url, deadline: True,
                reuse_existing=True,
            )

        self.assertEqual(outcome["status"], "reused")
        self.assertEqual(outcome["receipt"]["port"], 8131)
        self.assertEqual(outcome["endpoint"]["origin"], "http://127.0.0.1:8131")
        self.assertEqual(spawned, [])

    def test_never_reuse_mismatched_api_key_sha256(self):
        key_a = _write_key_file(self.root, "key-a.txt", "a" * 40)
        key_b = _write_key_file(self.root, "key-b.txt", "b" * 40)
        plan_a = plan_start(
            None, "mlx_lm", RECIPES, path=str(self.model), port=8141,
            jit=True, receipts_dir=str(self.receipts_dir), api_key_file=str(key_a),
        )
        receipt = self._start_ready_service(plan_a, pid=4103)

        plan_same_key = plan_start(
            None, "mlx_lm", RECIPES, path=str(self.model), port=8142,
            jit=True, receipts_dir=str(self.receipts_dir), api_key_sha256=plan_a["api_key_sha256"],
        )
        plan_wrong_key = plan_start(
            None, "mlx_lm", RECIPES, path=str(self.model), port=8143,
            jit=True, receipts_dir=str(self.receipts_dir), api_key_file=str(key_b),
        )
        plan_no_key = plan_start(
            None, "mlx_lm", RECIPES, path=str(self.model), port=8144,
            jit=True, receipts_dir=str(self.receipts_dir),
        )

        with patch("mlx_agent.compute.process_birth_identity", return_value=self.birth), \
             patch("mlx_agent.compute.process_alive", return_value=True), \
             patch("mlx_agent.serve._pid_command", return_value=_command_for_receipt(receipt)), \
             patch("mlx_agent.service_registry.discover_services", return_value={"services": [], "errors": []}):
            # Exact same key digest MUST reuse
            matched = model_serving.find_reusable_claim(self.claim_root, plan_same_key)
            self.assertIsNotNone(matched)
            self.assertTrue(matched["endpoint"]["auth_required"])

            # Different key digest MUST NOT reuse
            self.assertIsNone(model_serving.find_reusable_claim(self.claim_root, plan_wrong_key))
            with self.assertRaises(ServeError) as wrong_err:
                start_serve(
                    plan_wrong_key,
                    receipts_dir=str(self.receipts_dir),
                    confirm=True,
                    preview_hash=plan_wrong_key["preview_hash"],
                    which=lambda exe: "/usr/local/bin/" + exe,
                    port_free=lambda port: True,
                    spawn=lambda *_: 9999,
                    readiness=lambda *_: True,
                    reuse_existing=True,
                )
            self.assertEqual(wrong_err.exception.code, "model_already_served")

            # Missing key when endpoint requires auth MUST NOT reuse
            self.assertIsNone(model_serving.find_reusable_claim(self.claim_root, plan_no_key))
            with self.assertRaises(ServeError) as no_key_err:
                start_serve(
                    plan_no_key,
                    receipts_dir=str(self.receipts_dir),
                    confirm=True,
                    preview_hash=plan_no_key["preview_hash"],
                    which=lambda exe: "/usr/local/bin/" + exe,
                    port_free=lambda port: True,
                    spawn=lambda *_: 9999,
                    readiness=lambda *_: True,
                    reuse_existing=True,
                )
            self.assertEqual(no_key_err.exception.code, "model_already_served")

    def test_never_reuse_incompatible_runtime_or_profile(self):
        plan_lm = plan_start(None, "mlx_lm", RECIPES, path=str(self.model), port=8151, max_tokens=8192)
        receipt = self._start_ready_service(plan_lm, pid=4104)

        plan_vlm = plan_start(None, "mlx-vlm", RECIPES, path=str(self.model), port=8152)
        plan_tokens = plan_start(None, "mlx_lm", RECIPES, path=str(self.model), port=8153, max_tokens=2048)
        plan_thinking = plan_start(None, "mlx_lm", RECIPES, path=str(self.model), port=8154, thinking="off")

        with patch("mlx_agent.compute.process_birth_identity", return_value=self.birth), \
             patch("mlx_agent.compute.process_alive", return_value=True), \
             patch("mlx_agent.serve._pid_command", return_value=_command_for_receipt(receipt)), \
             patch("mlx_agent.service_registry.discover_services", return_value={"services": [], "errors": []}):
            self.assertIsNone(model_serving.find_reusable_claim(self.claim_root, plan_vlm))
            self.assertIsNone(model_serving.find_reusable_claim(self.claim_root, plan_tokens))
            self.assertIsNone(model_serving.find_reusable_claim(self.claim_root, plan_thinking))

    def test_vlm_reuse_requires_matching_prefix_cache_budget(self):
        self.enterContext(patch(
            "mlx_agent.serve.resolve_serve_runtime",
            return_value=("mlx-vlm", RECIPES["mlx-vlm"]["executable"]),
        ))
        args = build_parser("serve").parse_args([
            "serve", "ensure", "--path", str(self.model), "--runtime", "mlx-vlm", "--jit",
            "--port", "8164", "--prefix-cache-gib", "8", "--receipts-dir", str(self.receipts_dir), "--json",
        ])
        preview = io.StringIO()
        with patch("mlx_agent.service_registry.discover_services", return_value={"services": [], "errors": []}), \
             redirect_stdout(preview):
            self.assertEqual(_run_serve(args), 2)
        outcome = json.loads(preview.getvalue())
        self.assertEqual(outcome["status"], "ok", outcome)
        plan = outcome["data"]["plan"]
        self.assertEqual(plan["prefix_cache"], {"gib": 8})
        receipt = self._start_ready_service(plan, pid=4110)

        with patch("mlx_agent.compute.process_birth_identity", return_value=self.birth), \
             patch("mlx_agent.compute.process_alive", return_value=True), \
             patch("mlx_agent.serve._pid_command", return_value=_command_for_receipt(receipt)):
            for budget in (None, 4):
                with self.subTest(budget=budget):
                    other = dict(plan)
                    if budget is None:
                        other.pop("prefix_cache")
                    else:
                        other["prefix_cache"] = {"gib": budget}
                    self.assertIsNone(model_serving.find_reusable_claim(self.claim_root, other))

            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(_run_serve(args), 0, output.getvalue())
            self.assertEqual(json.loads(output.getvalue())["data"]["receipt"]["port"], 8164)

    def test_never_reuse_retiring_dead_or_argv_mismatched_claim(self):
        plan = plan_start(None, "mlx_lm", RECIPES, path=str(self.model), port=8161)
        receipt = self._start_ready_service(plan, pid=4105)
        model_id = model_serving.resolve_model(str(self.model))
        key = hashlib.sha256(model_id.encode()).hexdigest()

        # Mismatched argv
        with patch("mlx_agent.compute.process_birth_identity", return_value=self.birth), \
             patch("mlx_agent.compute.process_alive", return_value=True), \
             patch("mlx_agent.serve._pid_command", return_value="python3 unrelated.py"):
            self.assertIsNone(model_serving.find_reusable_claim(self.claim_root, plan))

        # Dead PID
        with patch("mlx_agent.compute.process_birth_identity", return_value=None), \
             patch("mlx_agent.compute.process_alive", return_value=False), \
             patch("mlx_agent.compute.group_members", return_value=[]):
            self.assertIsNone(model_serving.find_reusable_claim(self.claim_root, plan))

        # Retiring claim
        rows = model_serving._read_claims(self.claim_root, key)
        rows[0]["retiring"] = True
        model_serving._write_claims(self.claim_root, key, rows)
        with patch("mlx_agent.compute.process_birth_identity", return_value=self.birth), \
             patch("mlx_agent.compute.process_alive", return_value=True), \
             patch("mlx_agent.serve._pid_command", return_value=_command_for_receipt(receipt)):
            self.assertIsNone(model_serving.find_reusable_claim(self.claim_root, plan))

    def test_single_flight_wait_for_launching_leader_reuses_once_ready(self):
        plan_leader = plan_start(None, "mlx_lm", RECIPES, path=str(self.model), port=8171)
        plan_follower = plan_start(None, "mlx_lm", RECIPES, path=str(self.model), port=8172)
        leader_in_readiness = threading.Event()
        release_leader = threading.Event()
        spawned = []
        results = {}
        errors = []
        leader_pid = 4106

        def leader_readiness(url, deadline):
            leader_in_readiness.set()
            release_leader.wait(5)
            return True

        def run_leader():
            try:
                results["leader"] = start_serve(
                    plan_leader,
                    receipts_dir=str(self.receipts_dir),
                    confirm=True,
                    preview_hash=plan_leader["preview_hash"],
                    which=lambda exe: "/usr/local/bin/" + exe,
                    port_free=lambda port: True,
                    spawn=lambda argv, log_path: spawned.append(argv) or leader_pid,
                    readiness=leader_readiness,
                    now=lambda: "2026-12-10T12:00:00+00:00",
                    reuse_existing=True,
                )
            except BaseException as exc:
                errors.append(("leader", exc))

        def run_follower():
            try:
                results["follower"] = start_serve(
                    plan_follower,
                    receipts_dir=str(self.receipts_dir),
                    confirm=True,
                    preview_hash=plan_follower["preview_hash"],
                    which=lambda exe: "/usr/local/bin/" + exe,
                    port_free=lambda port: True,
                    spawn=lambda argv, log_path: spawned.append(argv) or 9999,
                    readiness=lambda *_: True,
                    reuse_existing=True,
                    wait_timeout=5.0,
                )
            except BaseException as exc:
                errors.append(("follower", exc))

        expected_cmd = _command_for_receipt({"argv": plan_leader["argv"]})
        with patch("mlx_agent.compute.process_birth_identity", return_value=self.birth), \
             patch("mlx_agent.compute.process_alive", return_value=True), \
             patch("mlx_agent.serve._pid_start", return_value=self.birth), \
             patch("mlx_agent.serve._pid_command", return_value=expected_cmd), \
             patch("mlx_agent.service_registry.discover_services", return_value={"services": [], "errors": []}):
            t_leader = threading.Thread(target=run_leader)
            t_leader.start()
            self.assertTrue(leader_in_readiness.wait(5))

            t_follower = threading.Thread(target=run_follower)
            t_follower.start()
            time.sleep(0.15)
            release_leader.set()
            t_leader.join(5)
            t_follower.join(5)

        self.assertEqual(errors, [])
        self.assertEqual(len(spawned), 1)
        self.assertEqual(results["leader"]["status"], "started")
        self.assertEqual(results["follower"]["status"], "reused")
        self.assertEqual(results["follower"]["receipt"]["port"], 8171)
        self.assertEqual(results["follower"]["endpoint"]["origin"], "http://127.0.0.1:8171")

    def test_wait_for_claim_ready_times_out_when_leader_stays_launching(self):
        model_id = model_serving.resolve_model(str(self.model))
        key = hashlib.sha256(model_id.encode()).hexdigest()
        with patch("mlx_agent.compute.process_birth_identity", return_value=self.birth), \
             patch("mlx_agent.compute.process_alive", return_value=True), \
             patch("mlx_agent.service_registry.discover_services", return_value={"services": [], "errors": []}):
            claim = model_serving.acquire(
                model_id, kind="service",
                service={"port": 8181, "runtime": "mlx_lm", "auth_required": False},
                root=self.claim_root,
            )
            claim.update(state="launching")
            with self.assertRaises(model_serving.ModelServingError) as timeout_err:
                model_serving.wait_for_claim_ready(self.claim_root, key, timeout_seconds=0.1, poll_interval=0.02)
            self.assertEqual(timeout_err.exception.code, "model_load_in_progress")

    def test_wait_for_claim_ready_returns_none_when_leader_cancels(self):
        model_id = model_serving.resolve_model(str(self.model))
        key = hashlib.sha256(model_id.encode()).hexdigest()
        with patch("mlx_agent.compute.process_birth_identity", return_value=self.birth), \
             patch("mlx_agent.compute.process_alive", return_value=True), \
             patch("mlx_agent.service_registry.discover_services", return_value={"services": [], "errors": []}):
            claim = model_serving.acquire(
                model_id, kind="service",
                service={"port": 8182, "runtime": "mlx_lm", "auth_required": False},
                root=self.claim_root,
            )
            def cancel_soon():
                time.sleep(0.05)
                claim.cancel_reserved()
            thread = threading.Thread(target=cancel_soon)
            thread.start()
            result = model_serving.wait_for_claim_ready(self.claim_root, key, timeout_seconds=2.0, poll_interval=0.02)
            thread.join(2)
            self.assertIsNone(result)

    def test_ephemeral_port_picked_when_reuse_existing_and_port_omitted(self):
        default_plan = plan_start(None, "mlx_lm", RECIPES, path=str(self.model))
        self.assertEqual(default_plan["port"], RECIPES["mlx_lm"]["default_port"])

        # Bind a socket on a local port and verify reuse_existing=True avoids default_port
        plan_one = plan_start(None, "mlx_lm", RECIPES, path=str(self.model), reuse_existing=True)
        model_b = _make_model_dir(self.root, "model-b")
        plan_two = plan_start(None, "mlx_lm", RECIPES, path=str(model_b), reuse_existing=True)

        self.assertNotEqual(plan_one["port"], RECIPES["mlx_lm"]["default_port"])
        self.assertNotEqual(plan_two["port"], RECIPES["mlx_lm"]["default_port"])
        self.assertNotEqual(plan_one["port"], plan_two["port"])
        self.assertIn(str(plan_one["port"]), plan_one["readiness"])

        # Explicit port is still honored
        explicit = plan_start(None, "mlx_lm", RECIPES, path=str(self.model), port=9123, reuse_existing=True)
        self.assertEqual(explicit["port"], 9123)

    def test_cli_serve_ensure_and_start_reuse_existing(self):
        from mlx_agent.serve import ensure_serve

        parser = build_parser("serve")
        start_args = parser.parse_args([
            "serve", "start", "--path", str(self.model), "--runtime", "mlx_lm",
            "--reuse-existing", "--receipts-dir", str(self.receipts_dir), "--json",
        ])
        self.assertTrue(start_args.reuse_existing)
        self.assertEqual(start_args.serve_command, "start")

        ensure_args = parser.parse_args([
            "serve", "ensure", "--path", str(self.model), "--runtime", "mlx_lm",
            "--receipts-dir", str(self.receipts_dir), "--json",
        ])
        self.assertTrue(ensure_args.reuse_existing)
        self.assertEqual(ensure_args.serve_command, "ensure")

        # Without a live service, serve ensure without --confirm returns preview with ephemeral port
        buf = io.StringIO()
        with patch("mlx_agent.service_registry.discover_services", return_value={"services": [], "errors": []}), \
             redirect_stdout(buf):
            code = _run_serve(ensure_args)
        self.assertEqual(code, 2)
        preview_payload = json.loads(buf.getvalue())
        self.assertEqual(preview_payload["status"], "ok")
        self.assertEqual(preview_payload["operation"], "serve-ensure")
        self.assertTrue(preview_payload["data"]["requires_confirmation"])
        self.assertNotEqual(preview_payload["data"]["plan"]["port"], RECIPES["mlx_lm"]["default_port"])

        # Start a live service, then both ensure_serve and CLI serve ensure return status="reused"
        live_plan = plan_start(None, "mlx_lm", RECIPES, path=str(self.model), port=8191)
        receipt = self._start_ready_service(live_plan, pid=4107)

        with patch("mlx_agent.compute.process_birth_identity", return_value=self.birth), \
             patch("mlx_agent.compute.process_alive", return_value=True), \
             patch("mlx_agent.serve._pid_command", return_value=_command_for_receipt(receipt)), \
             patch("mlx_agent.service_registry.discover_services", return_value={"services": [], "errors": []}):
            reused = ensure_serve(
                plan_start(None, "mlx_lm", RECIPES, path=str(self.model), reuse_existing=True),
                receipts_dir=str(self.receipts_dir),
            )
            self.assertEqual(reused["status"], "reused")
            self.assertEqual(reused["receipt"]["port"], 8191)
            self.assertEqual(reused["endpoint"]["origin"], "http://127.0.0.1:8191")

            buf = io.StringIO()
            with redirect_stdout(buf):
                code = _run_serve(ensure_args)
            self.assertEqual(code, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["status"], "ok")
            self.assertEqual(payload["operation"], "serve-ensure")
            self.assertEqual(payload["data"]["status"], "reused")
            self.assertEqual(payload["data"]["receipt"]["port"], 8191)
            self.assertEqual(payload["data"]["endpoint"]["origin"], "http://127.0.0.1:8191")

            # serve start --reuse-existing --confirm --preview-hash also returns reused
            start_plan = plan_start(None, "mlx_lm", RECIPES, path=str(self.model), port=8192)
            start_confirm_args = parser.parse_args([
                "serve", "start", "--path", str(self.model), "--runtime", "mlx_lm",
                "--port", "8192", "--reuse-existing", "--confirm",
                "--preview-hash", start_plan["preview_hash"],
                "--receipts-dir", str(self.receipts_dir), "--json",
            ])
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = _run_serve(start_confirm_args)
            self.assertEqual(code, 0)
            start_payload = json.loads(buf.getvalue())
            self.assertEqual(start_payload["status"], "ok")
            self.assertEqual(start_payload["operation"], "serve-start")
            self.assertEqual(start_payload["data"]["status"], "reused")
            self.assertEqual(start_payload["data"]["receipt"]["port"], 8191)

        # --reuse-existing cannot be combined with --launchd
        launchd_args = parser.parse_args([
            "serve", "start", "--path", str(self.model), "--runtime", "mlx_lm",
            "--reuse-existing", "--launchd", "--json",
        ])
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = _run_serve(launchd_args)
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(buf.getvalue())["error"]["code"], "invalid_arguments")

    def test_follower_refuses_when_launching_leader_finishes_with_different_api_key(self):
        key_a = _write_key_file(self.root, "flight-key-a.txt", "c" * 40)
        key_b = _write_key_file(self.root, "flight-key-b.txt", "d" * 40)
        plan_a = plan_start(
            None, "mlx_lm", RECIPES, path=str(self.model), port=8195,
            jit=True, receipts_dir=str(self.receipts_dir), api_key_file=str(key_a),
        )
        plan_b = plan_start(
            None, "mlx_lm", RECIPES, path=str(self.model), port=8196,
            jit=True, receipts_dir=str(self.receipts_dir), api_key_file=str(key_b),
        )
        leader_in_readiness = threading.Event()
        release_leader = threading.Event()
        follower_error = []

        def leader_readiness(url, deadline):
            leader_in_readiness.set()
            release_leader.wait(5)
            return True

        def run_leader():
            start_serve(
                plan_a,
                receipts_dir=str(self.receipts_dir),
                confirm=True,
                preview_hash=plan_a["preview_hash"],
                which=lambda exe: "/usr/local/bin/" + exe,
                port_free=lambda port: True,
                spawn=lambda argv, log_path: 4108,
                readiness=leader_readiness,
                now=lambda: "2026-12-10T12:00:00+00:00",
                reuse_existing=True,
            )

        def run_follower():
            try:
                start_serve(
                    plan_b,
                    receipts_dir=str(self.receipts_dir),
                    confirm=True,
                    preview_hash=plan_b["preview_hash"],
                    which=lambda exe: "/usr/local/bin/" + exe,
                    port_free=lambda port: True,
                    spawn=lambda argv, log_path: 9999,
                    readiness=lambda *_: True,
                    reuse_existing=True,
                    wait_timeout=5.0,
                )
            except ServeError as err:
                follower_error.append(err)

        expected_cmd = _command_for_receipt({"argv": plan_a["argv"]})
        with patch("mlx_agent.compute.process_birth_identity", return_value=self.birth), \
             patch("mlx_agent.compute.process_alive", return_value=True), \
             patch("mlx_agent.serve._pid_start", return_value=self.birth), \
             patch("mlx_agent.serve._pid_command", return_value=expected_cmd), \
             patch("mlx_agent.service_registry.discover_services", return_value={"services": [], "errors": []}):
            t_leader = threading.Thread(target=run_leader)
            t_leader.start()
            self.assertTrue(leader_in_readiness.wait(5))
            t_follower = threading.Thread(target=run_follower)
            t_follower.start()
            time.sleep(0.15)
            release_leader.set()
            t_leader.join(5)
            t_follower.join(5)

        self.assertEqual(len(follower_error), 1)
        self.assertEqual(follower_error[0].code, "model_already_served")

    def test_follower_promotes_to_leader_when_initial_leader_cancels(self):
        model_id = model_serving.resolve_model(str(self.model))
        plan_follower = plan_start(None, "mlx_lm", RECIPES, path=str(self.model), port=8197)
        spawned = []

        with patch("mlx_agent.compute.process_birth_identity", return_value=self.birth), \
             patch("mlx_agent.compute.process_alive", return_value=True), \
             patch("mlx_agent.serve._pid_start", return_value=self.birth), \
             patch("mlx_agent.service_registry.discover_services", return_value={"services": [], "errors": []}):
            leader_claim = model_serving.acquire(
                model_id, kind="service",
                service={"port": 8196, "runtime": "mlx_lm", "auth_required": False},
                root=self.claim_root,
            )

            def cancel_leader():
                time.sleep(0.08)
                leader_claim.cancel_reserved()

            canceller = threading.Thread(target=cancel_leader)
            canceller.start()
            outcome = start_serve(
                plan_follower,
                receipts_dir=str(self.receipts_dir),
                confirm=True,
                preview_hash=plan_follower["preview_hash"],
                which=lambda exe: "/usr/local/bin/" + exe,
                port_free=lambda port: True,
                spawn=lambda argv, log_path: spawned.append(argv) or 4109,
                readiness=lambda *_: True,
                now=lambda: "2026-12-10T12:00:00+00:00",
                reuse_existing=True,
                wait_timeout=5.0,
            )
            canceller.join(2)

        self.assertEqual(outcome["status"], "started")
        self.assertEqual(outcome["receipt"]["port"], 8197)
        self.assertEqual(len(spawned), 1)


if __name__ == "__main__":
    unittest.main()
