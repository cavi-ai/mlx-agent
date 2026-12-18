import json
import hashlib
import signal
import os
import subprocess
import sys
import unittest
import unittest.mock
from pathlib import Path
from tempfile import TemporaryDirectory

from mlx_agent.serve import (
    ServeError,
    load_recipes,
    plan_start,
    start_serve,
    status_serve,
    stop_serve,
    wired_port_claim,
)


RECIPES = load_recipes()


def _adapter(root):
    root.mkdir()
    (root / "adapter_config.json").write_text("{}")
    header = json.dumps({"weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    (root / "adapters.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + b"1234")
    return root


def _plan(**overrides):
    values = {"repo": "pub/model", "runtime": "mlx_lm"}
    values.update(overrides)
    return plan_start(values.pop("repo"), values.pop("runtime"), RECIPES, **values)


def _isolate_ownership(test):
    """Give unrelated serve lifecycle fixtures a deterministic ownership collaborator."""
    from contextlib import nullcontext
    claim = unittest.mock.Mock(key='a' * 64, generation='b' * 64, root=Path('/unused'))
    for target, value in (
        ('mlx_agent.model_serving.resolve_model', '/fixture/model'),
        ('mlx_agent.model_serving.acquire', claim),
        ('mlx_agent.compute.process_birth_identity', 'fixture-birth'),
        ('mlx_agent.model_serving._lock', nullcontext()),
        ('mlx_agent.model_serving._read_claims', []),
        ('mlx_agent.model_serving.release_stopped_service', None),
    ):
        patcher = unittest.mock.patch(target, return_value=value)
        patcher.start()
        test.addCleanup(patcher.stop)


class PlanStartTests(unittest.TestCase):
    def test_local_vq_evidence_is_reviewed_without_treating_default_bits_as_uniform(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            config = root / "config.json"
            config.write_text(json.dumps({"quantization": {"bits": 8, "mode": "affine", "layer": {"bits": 4}},
                                          "vq_modules": {"expert": {"bits": 2}}}))
            (root / "model.safetensors").write_bytes(b"local")
            plan = _plan(repo=None, path=str(root), runtime="mlx-vlm")
            self.assertEqual(plan["weight_format"], "safetensors")
            self.assertEqual(plan["weight_quantization"], "VQ + per-tensor affine")
            self.assertNotIn("weights_preserved", plan)
            config.write_text(json.dumps({"quantization": {"bits": 4, "mode": "affine"}}))
            changed = _plan(repo=None, path=str(root), runtime="mlx-vlm")
            self.assertEqual(changed["weight_quantization"], "affine 4-bit")
            self.assertNotEqual(changed["preview_hash"], plan["preview_hash"])

    def test_default_plan(self):
        plan = _plan()
        self.assertEqual(plan["port"], 8080)
        self.assertEqual(
            plan["argv"],
            ["mlx_lm.server", "--model", "pub/model", "--port", "8080", "--max-tokens", "8192"],
        )
        self.assertEqual(plan["readiness"], "http://127.0.0.1:8080/v1/models")
        self.assertEqual(plan["bind"], "127.0.0.1")
        self.assertEqual(len(plan["preview_hash"]), 64)

    def test_thinking_off_is_a_reviewed_chat_template_argument(self):
        default = _plan()
        off = _plan(thinking="off")
        self.assertNotIn("thinking", default)
        self.assertEqual(off["thinking"], "off")
        self.assertEqual(off["argv"][-2:], ["--chat-template-args", '{"enable_thinking":false}'])
        self.assertNotEqual(default["preview_hash"], off["preview_hash"])
        vlm = _plan(runtime="mlx-vlm", thinking="off")
        self.assertEqual(vlm["thinking"], "unsupported")
        self.assertNotIn("--chat-template-args", vlm["argv"])
        with self.assertRaises(ServeError) as caught:
            _plan(thinking="maybe")
        self.assertEqual(caught.exception.code, "invalid_arguments")

    def test_preview_hash_changes_with_plan(self):
        self.assertNotEqual(_plan()["preview_hash"], _plan(port=9090)["preview_hash"])

    def test_vlm_recipe(self):
        plan = _plan(runtime="mlx-vlm")
        self.assertEqual(plan["port"], 8083)
        self.assertEqual(plan["argv"][0], "mlx_vlm.server")

    def test_eager_vlm_passes_a_pinned_snapshot_to_the_offline_server(self):
        with TemporaryDirectory() as folder:
            snapshot = Path(folder) / "models--pub--model" / "snapshots" / ("a" * 40)
            snapshot.mkdir(parents=True)
            (snapshot / "config.json").write_text("{}")
            (snapshot / "model.safetensors").write_bytes(b"weights")
            plan = _plan(runtime="mlx-vlm", hf_cache=folder)
            argv = plan["argv"]
            self.assertEqual(argv[argv.index("--model") + 1], str(snapshot))
            self.assertEqual(plan["repo"], "pub/model")
            jit = _plan(runtime="mlx-vlm", hf_cache=folder, jit=True)
            self.assertEqual(jit["argv"][jit["argv"].index("--model") + 1], "pub/model")
            self.assertEqual(jit["worker_argv"][jit["worker_argv"].index("--model") + 1],
                             str(snapshot.resolve()))

    def test_adapter_path_appends_adapter_argv(self):
        with TemporaryDirectory() as folder:
            adapter = _adapter(Path(folder) / "adapter")
            plan = _plan(adapter_path=str(adapter))
            self.assertEqual(plan["argv"][-2:], ["--adapter-path", str(adapter)])

    def test_adapter_content_changes_the_reviewed_hash(self):
        with TemporaryDirectory() as folder:
            adapter = _adapter(Path(folder) / "adapter")
            first = _plan(adapter_path=str(adapter))
            self.assertIn("adapters.safetensors", first["adapter_identity"])
            (adapter / "adapter_config.json").write_text('{"rank":4}')
            second = _plan(adapter_path=str(adapter))
            self.assertNotEqual(first["preview_hash"], second["preview_hash"])
            tensor = adapter / "adapters.safetensors"
            tensor.write_bytes(tensor.read_bytes()[:-4] + b"5678")
            self.assertNotEqual(second["preview_hash"], _plan(adapter_path=str(adapter))["preview_hash"])

    def test_invalid_and_linked_adapters_are_refused_at_preview(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            adapter = _adapter(root / "adapter")
            link = root / "linked"; link.symlink_to(adapter, target_is_directory=True)
            for path in [root, root / "missing", link]:
                with self.assertRaises(ServeError) as caught:
                    _plan(adapter_path=str(path))
                self.assertEqual(caught.exception.code, "invalid_adapter")

    def test_adapter_rejected_for_vlm(self):
        with self.assertRaises(ServeError) as caught:
            _plan(runtime="mlx-vlm", adapter_path="/tmp/adapters")
        self.assertEqual(caught.exception.code, "unsupported_runtime")

    def test_unsupported_runtime(self):
        with self.assertRaises(ServeError) as caught:
            plan_start("pub/model", "ollama", RECIPES)
        self.assertEqual(caught.exception.code, "unsupported_runtime")

    def test_invalid_repo(self):
        with self.assertRaises(ServeError) as caught:
            plan_start("noslash", "mlx_lm", RECIPES)
        self.assertEqual(caught.exception.code, "invalid_repo")

    def test_path_plan(self):
        plan = _plan(repo=None, path="/models/foo-MLX-4bit")
        self.assertIsNone(plan["repo"])
        self.assertEqual(plan["path"], "/models/foo-MLX-4bit")
        self.assertEqual(
            plan["argv"],
            ["mlx_lm.server", "--model", "/models/foo-MLX-4bit", "--port", "8080", "--max-tokens", "8192"],
        )

    def test_relative_path_is_absolutized(self):
        plan = _plan(repo=None, path="models/foo")
        self.assertTrue(plan["path"].startswith("/"))
        self.assertTrue(plan["path"].endswith("models/foo"))

    def test_repo_and_path_together_are_rejected(self):
        with self.assertRaises(ServeError) as caught:
            plan_start("pub/model", "mlx_lm", RECIPES, path="/models/foo")
        self.assertEqual(caught.exception.code, "invalid_arguments")

    def test_neither_repo_nor_path_is_rejected(self):
        with self.assertRaises(ServeError) as caught:
            plan_start(None, "mlx_lm", RECIPES)
        self.assertEqual(caught.exception.code, "invalid_arguments")

    def test_path_plan_hash_differs_from_repo_plan(self):
        self.assertNotEqual(
            _plan()["preview_hash"],
            _plan(repo=None, path="/pub/model")["preview_hash"],
        )

    def test_port_bounds(self):
        with self.assertRaises(ServeError):
            _plan(port=0)
        with self.assertRaises(ServeError):
            _plan(port=70000)


class TrainingReceiptServeTests(unittest.TestCase):
    def setUp(self):
        _isolate_ownership(self)
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.model = self.root / "base"; self.model.mkdir()
        (self.model / "config.json").write_text('{"model_type":"llama"}')
        (self.model / "model.safetensors").write_bytes(b"local-base")
        self.adapter = _adapter(self.root / "adapter")
        from mlx_agent.lora import adapter_identity
        from mlx_agent.jit_serve import model_fingerprint
        self.receipt = self.root / "training.json"
        self.record = {"kind": "lora", "pid": 9, "argv": [], "repo": "pub/model", "run_id": "run-a",
            "out": str(self.adapter), "exit_status": "done", "adapter_identity": adapter_identity(self.adapter),
            "base_identity": {"path": str(self.model), "fingerprint": model_fingerprint(self.model)}}
        self.receipt.write_text(json.dumps(self.record))

    def plan(self, **options):
        return _plan(repo=None, training_receipt=str(self.receipt), **options)

    def test_completed_receipt_selects_the_pinned_base_and_adapter(self):
        plan = self.plan()
        self.assertIsNone(plan["repo"])
        self.assertEqual(plan["path"], str(self.model))
        self.assertEqual(plan["adapter_path"], str(self.adapter))
        binding = plan["training_binding"]
        self.assertEqual(binding["training_receipt"], str(self.receipt))
        self.assertEqual(binding["training_receipt_sha256"], hashlib.sha256(self.receipt.read_bytes()).hexdigest())
        self.assertEqual(binding["adapter_identity"], plan["adapter_identity"])
        self.assertEqual(binding["base_fingerprint"], self.record["base_identity"]["fingerprint"])

    def test_evaluation_and_serving_use_the_same_receipt_artifacts(self):
        from mlx_agent.training_evaluation import preview
        evaluation = preview(str(self.receipt), "A controlled prompt")
        serving = self.plan()["training_binding"]
        for key in ["training_receipt", "training_receipt_sha256", "base_path", "adapter_path", "adapter_identity"]:
            self.assertEqual(evaluation[key], serving[key])

    def test_receipt_cannot_be_combined_with_other_model_or_adapter_inputs(self):
        for options in [{"repo": "other/model"}, {"path": str(self.model)}, {"adapter_path": str(self.adapter)}]:
            with self.assertRaises(ServeError) as caught:
                plan_start(options.pop("repo", None), "mlx_lm", RECIPES, training_receipt=str(self.receipt), **options)
            self.assertEqual(caught.exception.code, "invalid_arguments")

    def test_unfinished_historical_or_changed_artifacts_cannot_be_selected(self):
        for change in [{"exit_status": "running"}, {"base_identity": None}, {"adapter_identity": {}}]:
            self.receipt.write_text(json.dumps(dict(self.record, **change)))
            with self.assertRaises(ServeError) as caught:
                self.plan()
            self.assertEqual(caught.exception.code, "invalid_training_receipt")
        self.receipt.write_text(json.dumps(self.record))
        (self.model / "config.json").write_text('{"changed":true}')
        with self.assertRaises(ServeError): self.plan()

    def test_changed_receipt_revokes_a_reviewed_plan_before_runtime_checks(self):
        plan = self.plan()
        self.receipt.write_text(json.dumps(dict(self.record, run_id="changed")))
        with self.assertRaises(ServeError) as caught:
            start_serve(plan, receipts_dir=str(self.root), confirm=True, preview_hash=plan["preview_hash"], which=lambda _: None)
        self.assertEqual(caught.exception.code, "training_receipt_changed")
        self.assertFalse((self.root / ".mlx-agent-receipts").exists())

    def test_changed_base_revokes_a_reviewed_plan(self):
        plan = self.plan()
        (self.model / "config.json").write_text('{"changed":true}')
        with self.assertRaises(ServeError) as caught:
            start_serve(plan, receipts_dir=str(self.root), confirm=True, preview_hash=plan["preview_hash"], which=lambda _: None)
        self.assertEqual(caught.exception.code, "training_receipt_changed")

    def test_training_binding_is_retained_by_jit_config_receipt_and_status(self):
        plan = self.plan(jit=True, receipts_dir=str(self.root))
        outcome = start_serve(plan, receipts_dir=str(self.root), confirm=True, preview_hash=plan["preview_hash"],
            which=lambda _: "/python", port_free=lambda _: True, spawn=lambda *_: 4242, readiness=lambda *_: True)
        receipt = outcome["receipt"]
        config = json.loads(Path(plan["control_config"]).read_text())
        status = status_serve(str(self.root), pid_alive=lambda _: False)[0]
        for record in [receipt, config, status]:
            self.assertEqual(record["training_binding"], plan["training_binding"])

    def test_receipt_changes_during_startup_do_not_publish_a_server(self):
        plan = self.plan()
        def ready(*_):
            self.receipt.write_text(json.dumps(dict(self.record, run_id="changed")))
            return True
        with unittest.mock.patch("mlx_agent.serve._terminate_pid") as stop:
            with self.assertRaises(ServeError) as caught:
                start_serve(plan, receipts_dir=str(self.root), confirm=True, preview_hash=plan["preview_hash"],
                    which=lambda _: "/python", port_free=lambda _: True, spawn=lambda *_: 4242, readiness=ready)
        self.assertEqual(caught.exception.code, "training_receipt_changed")
        stop.assert_called_once_with(4242)
        self.assertFalse((self.root / ".mlx-agent-receipts/serve/8080.json").exists())


class StartServeTests(unittest.TestCase):
    def setUp(self):
        _isolate_ownership(self)
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.spawned = []

    def _spawn(self, argv, log_path):
        self.spawned.append((argv, log_path))
        return 4242

    def _start(self, plan, **overrides):
        kwargs = {
            "receipts_dir": str(self.root),
            "confirm": True,
            "preview_hash": plan["preview_hash"],
            "which": lambda executable: "/usr/local/bin/" + executable,
            "model_present": lambda repo: True,
            "port_free": lambda port: True,
            "spawn": self._spawn,
            "readiness": lambda url, deadline: True,
            "now": lambda: "2026-07-25T00:00:00+00:00",
        }
        kwargs.update(overrides)
        return start_serve(plan, **kwargs)

    def test_preview_without_confirm(self):
        outcome = start_serve(_plan(), receipts_dir=str(self.root))
        self.assertEqual(outcome["status"], "preview")
        self.assertTrue(outcome["requires_confirmation"])
        self.assertEqual(self.spawned, [])

    def test_confirm_requires_preview_hash(self):
        with self.assertRaises(ServeError) as caught:
            self._start(_plan(), preview_hash=None)
        self.assertEqual(caught.exception.code, "preview_hash_required")

    def test_stale_preview_hash_is_rejected(self):
        with self.assertRaises(ServeError) as caught:
            self._start(_plan(), preview_hash="0" * 64)
        self.assertEqual(caught.exception.code, "preview_stale")
        self.assertEqual(self.spawned, [])

    def test_missing_runtime_executable(self):
        with self.assertRaises(ServeError) as caught:
            self._start(_plan(), which=lambda executable: None)
        self.assertEqual(caught.exception.code, "runtime_not_installed")

    def test_model_gate(self):
        with self.assertRaises(ServeError) as caught:
            self._start(_plan(), model_present=lambda repo: False)
        self.assertEqual(caught.exception.code, "model_not_local")

    def test_path_gate_rejects_a_missing_directory(self):
        with self.assertRaises(ServeError) as caught:
            self._start(_plan(repo=None, path="/definitely/not/a/model"))
        self.assertEqual(caught.exception.code, "model_not_local")

    def test_path_gate_via_injection(self):
        with self.assertRaises(ServeError) as caught:
            self._start(_plan(repo=None, path="/models/foo"), path_present=lambda path: False)
        self.assertEqual(caught.exception.code, "model_not_local")

    def test_repo_gate_is_not_applied_to_path_plans(self):
        model_dir = self.root / "converted"
        model_dir.mkdir()
        outcome = self._start(
            _plan(repo=None, path=str(model_dir)),
            model_present=lambda repo: False,
        )
        self.assertEqual(outcome["status"], "started")

    def test_path_success_writes_receipt(self):
        model_dir = self.root / "converted"
        model_dir.mkdir()
        outcome = self._start(_plan(repo=None, path=str(model_dir)))
        self.assertEqual(outcome["status"], "started")
        receipt = outcome["receipt"]
        self.assertIsNone(receipt["repo"])
        self.assertEqual(receipt["path"], str(model_dir))
        self.assertIn(str(model_dir), receipt["argv"])

    def test_local_mlx_lm_starts_without_a_hub_model_list(self):
        model_dir = self.root / "converted"
        model_dir.mkdir()
        plan = _plan(repo=None, path=str(model_dir))
        health = "http://127.0.0.1:8080/health"
        response = unittest.mock.MagicMock()
        response.__enter__.return_value.status = 200

        def open_health(request, timeout):
            self.assertEqual(request.full_url, health)
            return response

        with unittest.mock.patch("mlx_agent.inference_auth.loopback_opener") as opener:
            opener.return_value.open.side_effect = open_health
            receipt = self._start(plan, readiness=None)["receipt"]
        self.assertEqual(receipt["path"], str(model_dir))
        self.assertEqual(receipt["readiness"], health)

    def test_port_gate(self):
        with self.assertRaises(ServeError) as caught:
            self._start(_plan(), port_free=lambda port: False)
        self.assertEqual(caught.exception.code, "port_in_use")

    def test_wired_claim_gate(self):
        with self.assertRaises(ServeError) as caught:
            self._start(_plan(), wired_claims=lambda port, runtime: True)
        self.assertEqual(caught.exception.code, "port_in_use")

    def test_missing_adapter_path(self):
        with self.assertRaises(ServeError) as caught:
            _plan(adapter_path=str(self.root / "missing-adapter"))
        self.assertEqual(caught.exception.code, "invalid_adapter")

    def test_adapter_drift_refuses_confirmation_before_spawn(self):
        adapter = _adapter(self.root / "adapter")
        plan = _plan(adapter_path=str(adapter))
        (adapter / "adapter_config.json").write_text('{"rank":8}')
        with self.assertRaises(ServeError) as caught:
            self._start(plan)
        self.assertEqual(caught.exception.code, "adapter_changed")
        self.assertEqual(self.spawned, [])

    def test_adapter_drift_during_load_stops_only_the_started_process(self):
        adapter = _adapter(self.root / "adapter")
        plan = _plan(adapter_path=str(adapter))
        def ready(*_):
            (adapter / "adapter_config.json").write_text('{"rank":8}')
            return True
        with unittest.mock.patch("mlx_agent.serve._terminate_pid") as stop:
            with self.assertRaises(ServeError) as caught:
                self._start(plan, readiness=ready)
        self.assertEqual(caught.exception.code, "adapter_changed")
        stop.assert_called_once_with(4242)
        self.assertFalse((self.root / ".mlx-agent-receipts/serve/8080.json").exists())

    def test_adapter_identity_survives_receipts_status_and_jit_config(self):
        adapter = _adapter(self.root / "adapter")
        model = self.root / "model"; model.mkdir()
        (model / "model.safetensors").write_bytes(b"local")
        plan = _plan(repo=None, path=str(model), adapter_path=str(adapter), jit=True, receipts_dir=str(self.root))
        receipt = self._start(plan)["receipt"]
        config = json.loads(Path(plan["control_config"]).read_text())
        for record in [receipt, config]:
            self.assertEqual(record["adapter_path"], str(adapter))
            self.assertEqual(record["adapter_identity"], plan["adapter_identity"])
        status = status_serve(str(self.root), pid_alive=lambda _: False)[0]
        self.assertEqual(status["adapter_path"], str(adapter))
        self.assertEqual(status["adapter_identity"], plan["adapter_identity"])
        receipt_file = Path(status["receipt"])
        legacy = json.loads(receipt_file.read_text())
        legacy.pop("adapter_path"); legacy.pop("adapter_identity")
        receipt_file.write_text(json.dumps(legacy))
        legacy_status = status_serve(str(self.root), pid_alive=lambda _: False)[0]
        self.assertEqual(legacy_status["adapter_path"], str(adapter))
        self.assertIsNone(legacy_status["adapter_identity"])
        Path(plan["control_config"]).unlink()
        self.assertEqual(status_serve(str(self.root), pid_alive=lambda _: False)[0]["adapter_status"], "unknown")

    def test_eager_adapter_receipt_requires_adapter_arguments_in_the_process(self):
        adapter = _adapter(self.root / "adapter")
        plan = _plan(adapter_path=str(adapter))
        self._start(plan)
        command = " ".join(plan["argv"][:-2])
        self.assertFalse(status_serve(str(self.root), pid_alive=lambda _: True,
            pid_command=lambda _: command)[0]["argv_match"])
        command = " ".join(plan["argv"])
        self.assertTrue(status_serve(str(self.root), pid_alive=lambda _: True,
            pid_command=lambda _: command)[0]["argv_match"])

    def test_readiness_timeout_terminates_child(self):
        terminated = []

        def terminate(pid, sig=signal.SIGTERM):
            terminated.append(pid)
            return True

        with self.assertRaises(ServeError) as caught:
            with unittest.mock.patch("mlx_agent.serve._terminate_pid", terminate):
                self._start(_plan(), readiness=lambda url, deadline: False)
        self.assertEqual(caught.exception.code, "readiness_timeout")
        self.assertEqual(terminated, [4242])

    def test_default_launch_reaps_its_child_when_identity_or_receipt_publication_fails(self):
        recipes = load_recipes()
        recipes["mlx_lm"] = dict(
            recipes["mlx_lm"], executable=sys.executable,
            argv=[sys.executable, "-c", "import time; time.sleep(30)", "--model", "{repo}", "--port", "{port}"],
        )
        plan = plan_start("pub/model", "mlx_lm", recipes)
        children = []
        launch = subprocess.Popen

        def capture(argv, *args, **kwargs):
            process = launch(argv, *args, **kwargs)
            if argv == plan["argv"]:
                children.append(process)
            return process

        for stage in ("mlx_agent.compute.process_birth_identity", "mlx_agent.serve._atomic_in_directory",
                      "mlx_agent.serve.threading.Thread.start"):
            with self.subTest(stage=stage), unittest.mock.patch.dict(os.environ, XDG_STATE_HOME=str(self.root)), \
                 unittest.mock.patch("subprocess.Popen", side_effect=capture), \
                 unittest.mock.patch(stage, side_effect=OSError("launch interrupted")):
                children.clear()
                try:
                    with self.assertRaisesRegex(OSError, "launch interrupted"):
                        self._start(plan, spawn=None)
                    self.assertEqual(len(children), 1)
                    self.assertIsNotNone(children[0].poll(), "failed start left an untracked process")
                    self.assertFalse((self.root / ".mlx-agent-receipts/serve/8080.json").exists())
                finally:
                    for child in children:
                        if child.poll() is None:
                            child.terminate()
                            child.wait(timeout=5)

    def test_success_writes_receipt(self):
        outcome = self._start(_plan())
        self.assertEqual(outcome["status"], "started")
        receipt = outcome["receipt"]
        self.assertEqual(receipt["pid"], 4242)
        self.assertEqual(receipt["kind"], "serve")
        receipt_path = self.root / ".mlx-agent-receipts" / "serve" / "8080.json"
        self.assertTrue(receipt_path.is_file())
        persisted = json.loads(receipt_path.read_text())
        self.assertEqual(persisted["argv"], receipt["argv"])

    def test_live_receipt_blocks_second_start(self):
        self._start(_plan(), pid_alive=lambda pid: True)
        with self.assertRaises(ServeError) as caught:
            self._start(_plan(), pid_alive=lambda pid: True)
        self.assertEqual(caught.exception.code, "port_in_use")


class StatusAndStopTests(unittest.TestCase):
    def test_status_batches_live_identities_and_keeps_exact_start_times(self):
        self._start_one()
        root = self.root / ".mlx-agent-receipts/serve"
        first = json.loads((root / "8080.json").read_text())
        for port, pid in ((8081, 4243), (8082, 4244)):
            (root / f"{port}.json").write_text(json.dumps(dict(first, port=port, pid=pid)))
        birth = "Thu Dec  3 01:02:03 2026"
        rows = {4242: birth + " " + self._COMMAND, 4243: birth + " another process"}
        with unittest.mock.patch("mlx_agent.process_table.identities", return_value=rows) as read, \
             unittest.mock.patch("mlx_agent.serve.subprocess.run", side_effect=AssertionError("unexpected per-PID ps")):
            services = status_serve(str(self.root), pid_alive=lambda pid: pid != 4244)
        read.assert_called_once()
        self.assertEqual(read.call_args.args[0], {4242, 4243})
        self.assertEqual(read.call_args.kwargs["env"]["LC_ALL"], "C")
        self.assertEqual([s["process_started_at"] for s in services], [birth, birth, None])
        self.assertEqual([s["argv_match"] for s in services], [True, False, False])

    def test_status_retries_only_the_missing_identity(self):
        self._start_one()
        root = self.root / ".mlx-agent-receipts/serve"
        first = json.loads((root / "8080.json").read_text())
        (root / "8081.json").write_text(json.dumps(dict(first, port=8081, pid=4243)))
        rows = {4242: "Fri Dec 11 01:02:03 2026 " + self._COMMAND}
        with unittest.mock.patch("mlx_agent.process_table.identities", return_value=rows), \
             unittest.mock.patch("mlx_agent.serve.subprocess.run", return_value=subprocess.CompletedProcess([], 1)) as ps:
            services = status_serve(str(self.root), pid_alive=lambda _: True)
        self.assertEqual([s["argv_match"] for s in services], [True, False])
        self.assertIsNone(services[1]["process_started_at"])
        self.assertEqual([call.args[0][2] for call in ps.call_args_list], ["4243", "4243"])

    def test_status_bounds_missing_identity_retries_by_deadline(self):
        self._start_one()
        current = 10
        errors = []

        def ps(command, **kwargs):
            nonlocal current
            current += 0.25
            return subprocess.CompletedProcess(command, 1)

        with unittest.mock.patch("mlx_agent.serve.time.monotonic", side_effect=lambda: current), \
             unittest.mock.patch("mlx_agent.process_table.identities", return_value={}), \
             unittest.mock.patch("mlx_agent.serve.subprocess.run", side_effect=ps) as read:
            services = status_serve(str(self.root), pid_alive=lambda _: True, deadline=10.5, errors=errors)
        self.assertEqual([call.kwargs["timeout"] for call in read.call_args_list], [0.5, 0.25])
        self.assertFalse(services[0]["argv_match"])
        self.assertEqual(len(errors), 1)

    def test_status_does_not_start_more_lookups_after_batch_timeout(self):
        self._start_one()
        errors = []
        with unittest.mock.patch("mlx_agent.serve.time.monotonic", side_effect=[1, 2, 4]), \
             unittest.mock.patch("mlx_agent.process_table.identities", side_effect=subprocess.TimeoutExpired("ps", 1)) as read, \
             unittest.mock.patch("mlx_agent.serve.subprocess.run", side_effect=AssertionError("deadline exceeded")):
            services = status_serve(str(self.root), pid_alive=lambda _: True, deadline=3, errors=errors)
        self.assertEqual(read.call_args.kwargs["timeout"], 1)
        self.assertEqual(services, [])
        self.assertEqual(len(errors), 1)

    def test_isolated_worker_matches_framework_python_by_its_bootstrap(self):
        from mlx_agent import owned_worker
        from mlx_agent.serve import _argv_matches
        bootstrap = str(Path(owned_worker.__file__).resolve())
        arguments = ['-I', '-B', bootstrap, '8', '9', '4242', '/runtime/server.py',
                     '--model', 'pub/model', '--port', '8080']
        receipt = {'argv': ['/runtime/bin/python3.12', *arguments], 'repo': 'pub/model', 'port': 8080}
        command = '/Library/Frameworks/Python.framework/Versions/3.12/Resources/Python.app/Contents/MacOS/Python ' + ' '.join(arguments)
        self.assertTrue(_argv_matches(receipt, command))
        for expected, replacement in ((bootstrap, '/runtime/other.py'),
                                      ('pub/model', 'other/model'), ('--port 8080', '--port 8081')):
            with self.subTest(replacement=replacement):
                self.assertFalse(_argv_matches(receipt, command.replace(expected, replacement)))

    def test_malformed_receipt_does_not_abort_other_service_status(self):
        self._start_one()
        root = self.root / '.mlx-agent-receipts/serve'
        (root / '8081.json').write_text(json.dumps({'kind': 'serve', 'pid': 1, 'port': 8081, 'argv': ['python']}))
        services = status_serve(str(self.root), pid_alive=lambda _: True, pid_command=lambda _: self._COMMAND)
        self.assertEqual(len(services), 1)

    @unittest.skipUnless(hasattr(os, 'mkfifo'), 'requires named pipes')
    def test_receipt_fifo_is_rejected_without_blocking(self):
        root = self.root / '.mlx-agent-receipts/serve'; root.mkdir(parents=True)
        os.mkfifo(root / '8080.json')
        code = "from mlx_agent.serve import status_serve; import sys; assert status_serve(sys.argv[1]) == []"
        subprocess.run([sys.executable, '-c', code, str(self.root)], timeout=3, check=True)

    def test_deadline_preserves_previously_observed_processes(self):
        self._start_one()
        root = self.root / '.mlx-agent-receipts/serve'
        (root / '8081.json').write_bytes((root / '8080.json').read_bytes())
        errors = []
        with unittest.mock.patch('mlx_agent.serve.time.monotonic', side_effect=[0, 9]):
            services = status_serve(str(self.root), pid_alive=lambda _: True,
                                    pid_command=lambda _: self._COMMAND, deadline=8, errors=errors)
        self.assertEqual(len(services), 1)
        self.assertTrue(services[0]['argv_match'])
        self.assertEqual(len(errors), 1)

    def test_symlinked_receipt_is_not_an_owned_service(self):
        self._start_one()
        receipt = self.root / '.mlx-agent-receipts/serve/8080.json'
        outside = self.root / 'outside.json'; outside.write_bytes(receipt.read_bytes())
        receipt.unlink(); receipt.symlink_to(outside)
        self.assertEqual(status_serve(str(self.root), pid_alive=lambda _: True, pid_command=lambda _: self._COMMAND), [])


    def test_same_pid_with_a_different_start_identity_refuses_stop(self):
        self._start_one()
        from unittest.mock import patch
        with patch('mlx_agent.serve._pid_start', return_value='new-start'):
            with self.assertRaises(ServeError) as caught:
                stop_serve(8080, str(self.root), expected_pid=4242, expected_start='old-start')
        self.assertEqual(caught.exception.code, 'server_changed')

    def test_selected_process_replacement_refuses_stop_without_signalling(self):
        self._start_one()
        calls = []
        with self.assertRaises(ServeError) as caught:
            stop_serve(8080, str(self.root), expected_pid=99, pid_alive=lambda pid: True,
                       terminate=lambda *args: calls.append(args))
        self.assertEqual(caught.exception.code, 'server_changed')
        self.assertEqual(calls, [])
        self.assertTrue((self.root / '.mlx-agent-receipts/serve/8080.json').exists())


    def setUp(self):
        _isolate_ownership(self)
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.spawned = []

    def _start_one(self):
        plan = _plan()
        return start_serve(
            plan,
            receipts_dir=str(self.root),
            confirm=True,
            preview_hash=plan["preview_hash"],
            which=lambda executable: "/bin/" + executable,
            spawn=lambda argv, log_path: 4242,
            readiness=lambda url, deadline: True,
            now=lambda: "2026-07-25T00:00:00+00:00",
        )

    _COMMAND = "mlx_lm.server --model pub/model --port 8080 --max-tokens 8192"

    def test_status_reports_live_server(self):
        self._start_one()
        entries = status_serve(
            str(self.root),
            pid_alive=lambda pid: True,
            pid_command=lambda pid: self._COMMAND,
        )
        self.assertEqual(len(entries), 1)
        self.assertTrue(entries[0]["alive"])
        self.assertTrue(entries[0]["argv_match"])

    def test_status_marks_dead_server(self):
        self._start_one()
        entries = status_serve(str(self.root), pid_alive=lambda pid: False)
        self.assertFalse(entries[0]["alive"])
        self.assertFalse(entries[0]["argv_match"])

    def test_stop_requires_receipt(self):
        with self.assertRaises(ServeError) as caught:
            stop_serve(8080, str(self.root))
        self.assertEqual(caught.exception.code, "receipt_not_found")

    def test_stop_refuses_argv_mismatch(self):
        self._start_one()
        with self.assertRaises(ServeError) as caught:
            stop_serve(
                8080, str(self.root),
                pid_alive=lambda pid: True,
                pid_command=lambda pid: "some-other-server --port 9999",
            )
        self.assertEqual(caught.exception.code, "pid_argv_mismatch")
        receipt = self.root / ".mlx-agent-receipts" / "serve" / "8080.json"
        self.assertTrue(receipt.is_file())

    def test_stop_terminates_matching_process(self):
        self._start_one()
        signals = []

        def terminate(pid, sig=signal.SIGTERM):
            signals.append(sig)
            return True

        alive = {"value": True}

        def pid_alive(pid):
            return alive["value"]

        def terminate_and_kill(pid, sig=signal.SIGTERM):
            signals.append(sig)
            alive["value"] = False
            return True

        outcome = stop_serve(
            8080, str(self.root),
            pid_alive=pid_alive,
            pid_command=lambda pid: self._COMMAND,
            terminate=terminate_and_kill,
        )
        self.assertEqual(outcome["status"], "stopped")
        self.assertEqual(signals, [signal.SIGTERM])
        receipt = self.root / ".mlx-agent-receipts" / "serve" / "8080.json"
        self.assertFalse(receipt.exists())

    def test_stop_reports_already_stopped(self):
        self._start_one()
        outcome = stop_serve(8080, str(self.root), pid_alive=lambda pid: False)
        self.assertEqual(outcome["status"], "already_stopped")

    def _start_path_one(self, model_dir):
        plan = _plan(repo=None, path=str(model_dir))
        return plan, start_serve(
            plan,
            receipts_dir=str(self.root),
            confirm=True,
            preview_hash=plan["preview_hash"],
            which=lambda executable: "/bin/" + executable,
            spawn=lambda argv, log_path: 4343,
            readiness=lambda url, deadline: True,
            now=lambda: "2026-07-25T00:00:00+00:00",
        )

    def test_status_includes_path_and_matches_argv(self):
        model_dir = self.root / "converted"
        model_dir.mkdir()
        self._start_path_one(model_dir)
        command = "mlx_lm.server --model {0} --port 8080 --max-tokens 8192".format(model_dir)
        entries = status_serve(
            str(self.root),
            pid_alive=lambda pid: True,
            pid_command=lambda pid: command,
        )
        self.assertEqual(len(entries), 1)
        self.assertIsNone(entries[0]["repo"])
        self.assertEqual(entries[0]["path"], str(model_dir))
        self.assertTrue(entries[0]["argv_match"])

    def test_stop_terminates_path_served_process(self):
        model_dir = self.root / "converted"
        model_dir.mkdir()
        self._start_path_one(model_dir)
        command = "mlx_lm.server --model {0} --port 8080 --max-tokens 8192".format(model_dir)
        alive = {"value": True}

        def terminate(pid, sig=signal.SIGTERM):
            alive["value"] = False
            return True

        outcome = stop_serve(
            8080, str(self.root),
            pid_alive=lambda pid: alive["value"],
            pid_command=lambda pid: command,
            terminate=terminate,
        )
        self.assertEqual(outcome["status"], "stopped")
        self.assertEqual(outcome["pid"], 4343)

    def test_max_tokens_accepts_up_to_one_million_and_rejects_above(self):
        from mlx_agent.serve import MAX_TOKENS_MAX, load_recipes, plan_start
        recipes = load_recipes()
        model_dir = self.root / "converted"
        model_dir.mkdir(exist_ok=True)
        plan = plan_start(None, "mlx_lm", recipes, port=8080, path=str(model_dir), max_tokens=MAX_TOKENS_MAX)
        self.assertEqual(plan["max_tokens"], 1_048_576)
        with self.assertRaises(ServeError):
            plan_start(None, "mlx_lm", recipes, port=8080, path=str(model_dir), max_tokens=1_048_577)

    def test_stop_serve_kills_child_that_outlives_non_jit_server(self):
        import os
        import subprocess
        import sys
        import threading
        import time
        from mlx_agent.process_table import group

        child_pid_file = self.root / "grandchild.pid"
        script_path = self.root / "dummy_server.py"
        script_path.write_text(
            "import os, pathlib, signal, subprocess, sys, time\n"
            "if '--child' in sys.argv:\n"
            "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            f"    pathlib.Path({str(child_pid_file)!r}).write_text(str(os.getpid()))\n"
            "else:\n"
            "    subprocess.Popen([sys.executable, __file__, '--child'])\n"
            "time.sleep(60)\n",
            encoding="utf-8",
        )
        model_dir = str(self.root / "converted")
        argv = [sys.executable, str(script_path), "--model", model_dir, "--port", "61755"]
        proc = subprocess.Popen(argv, start_new_session=True)
        threading.Thread(target=proc.wait, daemon=True).start()
        self.addCleanup(lambda: (proc.kill(), proc.wait()) if proc.poll() is None else None)
        deadline = time.monotonic() + 5.0
        while not child_pid_file.is_file() and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertTrue(child_pid_file.is_file())
        grandchild_pid = int(child_pid_file.read_text())
        receipts = self.root / ".mlx-agent-receipts" / "serve"
        receipts.mkdir(parents=True, exist_ok=True)
        (receipts / "61755.json").write_text(json.dumps({
            "kind": "serve",
            "runtime": "mlx-vlm",
            "port": 61755,
            "pid": proc.pid,
            "repo": None,
            "argv": argv,
            "path": model_dir,
        }), encoding="utf-8")
        self.addCleanup(lambda: os.kill(grandchild_pid, signal.SIGKILL) if grandchild_pid in group(proc.pid) else None)
        with unittest.mock.patch("mlx_agent.serve.STOP_DEADLINE_SECONDS", 1):
            outcome = stop_serve(61755, str(self.root))
        self.assertEqual(outcome["status"], "stopped")
        self.assertTrue(outcome["forced"])
        proc.wait(timeout=5)
        self.assertEqual(group(proc.pid), [])


class WiredPortClaimTests(unittest.TestCase):
    def test_claim_detects_other_runtime_on_port(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "wired.json").write_text(json.dumps({
                "mlx_agent_wire": {
                    "marker": "MLX_AGENT_WIRE",
                    "runtime": "lmstudio",
                    "model": "pub/model",
                    "provider": {"base_url": "http://127.0.0.1:8080/v1"},
                }
            }))
            claims = wired_port_claim([root])
            self.assertTrue(claims(8080, "mlx_lm"))
            self.assertFalse(claims(8080, "lmstudio"))
            self.assertFalse(claims(9999, "mlx_lm"))


if __name__ == "__main__":
    unittest.main()
