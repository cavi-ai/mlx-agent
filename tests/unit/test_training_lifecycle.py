"""Exercise real process ownership with tiny, CPU-only commands."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from mlx_agent import compute, fuse, lora
from tests.unit.test_training_hardening import _make_adapter, _make_dataset


class TrainingLifecycleTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.compute = self.root / "leases"
        self.enterContext(patch.object(compute, "compute_root", return_value=self.compute))

    def wait_until(self, finished):
        deadline = time.monotonic() + 4
        while not finished():
            self.assertLess(time.monotonic(), deadline)
            time.sleep(.02)

    def test_failed_persistence_does_not_dispatch_either_trainer(self):
        for module, kind, data in ((lora, "lora", _make_dataset(self.root)), (fuse, "fuse", _make_adapter(self.root))):
            with self.subTest(kind=kind):
                marker = self.root / ("dispatched-" + kind)
                plan = getattr(module, "plan_" + kind)("pub/model", str(data), out=str(self.root / kind))
                plan["argv"][:1] = [sys.executable, "-c", f"open({str(marker)!r}, 'w').close()"]
                pids = []
                def fail(root, receipt, name):
                    pids.append(receipt["pid"])
                    raise OSError("receipt write failed")
                with patch.object(module, "_write_receipt", side_effect=fail), self.assertRaisesRegex(OSError, "receipt write"):
                    compute.guarded_start(kind, getattr(module, "start_" + kind), plan, receipts_dir=self.root,
                                          confirm=True, preview_hash=plan["preview_hash"], which=lambda _: sys.executable)
                self.wait_until(lambda: not compute.process_alive(pids[0]))
                self.assertFalse(marker.exists())
                with compute.ComputeLease("next"):
                    pass

    def test_cancellation_waits_for_surviving_group(self):
        plan = lora.plan_lora("pub/model", str(_make_dataset(self.root)))
        started = lora.start_lora(plan, receipts_dir=self.root, confirm=True, preview_hash=plan["preview_hash"],
                                  which=lambda _: sys.executable, spawn=lambda *_: 4321)
        command = " ".join(started["receipt"]["argv"])
        with patch("os.getpgid", return_value=4321), patch.object(compute, "group_members", return_value=[4322]) as members:
            result = lora.stop_lora(4321, self.root, pid_alive=lambda _: True,
                                    pid_command=lambda _: command, terminate=lambda *_: None)
            self.assertEqual(result["status"], "cancelling")
            self.assertEqual(lora.status_lora(self.root, pid_alive=lambda _: False)[0]["state"], "cancelling")
            self.assertIsNone(json.loads(Path(result["receipt"]).read_text())["completed_at"])
            members.return_value = []
            self.assertEqual(lora.status_lora(self.root, pid_alive=lambda _: False)[0]["state"], "cancelled")

    def test_mlx_null_metadata_is_valid_for_adapters_and_fused_shards(self):
        adapter = _make_adapter(self.root)
        tensor = adapter / "adapters.safetensors"
        fields = {"weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
        for metadata, valid in ((None, True), ({"format": "mlx"}, True), ([], False), ({"n": 1}, False)):
            with self.subTest(metadata=metadata):
                header = json.dumps({"__metadata__": metadata, **fields}).encode()
                tensor.write_bytes(len(header).to_bytes(8, "little") + header + b"1234")
                self.assertEqual(bool(lora.adapter_identity(adapter)), valid)
                self.assertEqual(bool(fuse.fused_model_identity(adapter)), valid)

    def test_bad_tensor_shape_cannot_be_certified(self):
        adapter = _make_adapter(self.root)
        tensor = adapter / "adapters.safetensors"
        for fields in (
            {"__metadata__": None, "x": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}},
            {"x": {"dtype": "I16", "shape": [1], "data_offsets": [0, 2]}},
            {key: {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]} for key in ("x", "y")},
        ):
            header = json.dumps(fields).encode()
            tensor.write_bytes(len(header).to_bytes(8, "little") + header + b"1234")
            self.assertIsNone(lora.adapter_identity(adapter))
            self.assertIsNone(fuse.fused_model_identity(adapter))

    def test_fallback_releases_baseline_before_loading_adapter(self):
        import weakref
        from mlx_agent import training_eval_runtime as runtime
        models = []
        class Base:
            pass
        def load(*args, **kwargs):
            self.assertFalse(any(ref() is not None for ref in models))
            model = Base()
            models.append(weakref.ref(model))
            return model, None

        plan = dict(prompt="p", max_tokens=1, seed=42, temperature=0, base_path="b", adapter_path="a")
        seeds = []
        def unsupported(*args):
            raise TypeError("unsupported")
        with patch.object(runtime, "_apply_adapter_in_place", unsupported):
            result = runtime.generate_paired_outputs(
                plan, load, lambda *a, **kw: str(len(models)), lambda **kw: None, seeds.append)
        self.assertEqual(seeds, [42, 42])
        self.assertEqual(result, {"baseline": "1", "adapter": "2", "single_load": False})

    def test_split_count_and_snapshot_drift(self):
        data = _make_dataset(self.root)
        out = str(self.root / "adapter")
        plan = lora.plan_lora("pub/model", str(data), out=out)
        real_open = Path.open
        reads = []
        def observe(path, *args, **kwargs):
            if path.parent == data and path.name == "train.jsonl":
                reads.append(path)
            return real_open(path, *args, **kwargs)
        with patch.object(Path, "open", observe):
            lora.validate_dataset(data)
        self.assertEqual(len(reads), 1)
        original = lora.validate_dataset
        def drift(*args, **kwargs):
            checked = original(*args, **kwargs)
            (data / "train.jsonl").write_bytes(b"changed")
            return checked
        with patch.object(lora, "validate_dataset", drift), self.assertRaises(lora.LoraError) as error:
            lora.start_lora(plan, receipts_dir=self.root, confirm=True, preview_hash=plan["preview_hash"],
                            which=lambda _: sys.executable, spawn=lambda *_: self.fail("trainer dispatched"))
        self.assertEqual(error.exception.code, "preview_stale")
        self.assertFalse(list(self.root.rglob("*.dataset")))

    def test_detached_child_outlives_cancelled_runner_and_blocks_admission(self):
        ready = self.root / "ready"
        finish = self.root / "finish"
        script = self.root / "delayed.py"
        script.write_text(
            "import signal, time, pathlib, sys\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "pathlib.Path(sys.argv[1]).touch()\n"
            "for _ in range(300):\n"
            "    if pathlib.Path(sys.argv[2]).exists(): break\n"
            "    time.sleep(.02)\n")
        plan = lora.plan_lora("pub/model", str(_make_dataset(self.root)), out=str(self.root / "out"))
        plan["argv"][:1] = [sys.executable, str(script), str(ready), str(finish)]
        result = compute.guarded_start("lora", lora.start_lora, plan, receipts_dir=self.root, confirm=True,
                                       preview_hash=plan["preview_hash"], which=lambda _: sys.executable)
        pid = result["receipt"]["pid"]
        try:
            self.wait_until(ready.exists)
            self.assertEqual(lora.stop_lora(pid, self.root)["status"], "cancelling")
            self.wait_until(lambda: not compute.process_alive(pid))
            self.assertEqual(lora.status_lora(self.root)[0]["state"], "cancelling")
            self.assertEqual(lora.stop_lora(pid, self.root)["status"], "cancelling")
            with self.assertRaises(compute.ComputeBusy), compute.ComputeLease("next"):
                self.fail("live child released the host")
        finally:
            finish.touch()
        self.wait_until(lambda: not compute.group_members(pid))
        self.assertEqual(lora.status_lora(self.root)[0]["state"], "cancelled")
        with compute.ComputeLease("next"):
            pass

    def test_fusion_preview_binds_the_adapter_bytes(self):
        adapter = _make_adapter(self.root)
        plan = fuse.plan_fuse("pub/model", str(adapter), out=str(self.root / "out"))
        tensor = adapter / "adapters.safetensors"
        tensor.write_bytes(tensor.read_bytes()[:-4] + b"abcd")
        fresh = fuse.plan_fuse("pub/model", str(adapter), out=plan["out"])
        self.assertNotEqual(plan["preview_hash"], fresh["preview_hash"])
        with self.assertRaises(fuse.FuseError) as error:
            fuse.start_fuse(plan, receipts_dir=self.root, confirm=True, preview_hash=plan["preview_hash"],
                            which=lambda _: sys.executable, spawn=lambda *_: self.fail("trainer dispatched"))
        self.assertEqual(error.exception.code, "preview_stale")

    def test_bad_tensor_cannot_complete_either_job_even_on_zero_exit(self):
        adapter = _make_adapter(self.root)
        for module, kind, source in ((lora, "lora", _make_dataset(self.root)), (fuse, "fuse", adapter)):
            with self.subTest(kind=kind):
                destination = self.root / ("bad-" + kind)
                plan = getattr(module, "plan_" + kind)("pub/model", str(source), out=str(destination))
                started = getattr(module, "start_" + kind)(
                    plan, receipts_dir=self.root, confirm=True, preview_hash=plan["preview_hash"],
                    which=lambda _: sys.executable, spawn=lambda *_: 4321)
                destination.mkdir()
                (destination / "adapter_config.json").write_text("{}")
                header = json.dumps({"x": {"shape": [1], "dtype": "F16", "data_offsets": [0, 4]}}).encode()
                (destination / "adapters.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + b"1234")
                Path(started["receipt"]["result_path"]).write_text(json.dumps({"exit_code": 0}))
                job = getattr(module, "status_" + kind)(self.root, pid_alive=lambda _: False)[0]
                self.assertEqual(job["state"], "failed")

    def test_split_mutation_while_parsing_and_copying_fails_closed(self):
        data = _make_dataset(self.root)
        source = data / "train.jsonl"
        original = source.read_bytes()
        validate = lora._validate_record
        def change(*args):
            source.write_bytes(original.replace(b"billing", b"support"))
            return validate(*args)
        with patch.object(lora, "_validate_record", change), self.assertRaises(lora.LoraError):
            lora.validate_dataset(data)
        source.write_bytes(original)
        plan = lora.plan_lora("pub/model", str(data))
        real_open = Path.open
        def replace(path, *args, **kwargs):
            stream = real_open(path, *args, **kwargs)
            if path.name == "train.jsonl" and args == ("xb",):
                source.write_bytes(original.replace(b"billing", b"support"))
            return stream
        dest = self.root / "snapshot"
        with patch.object(Path, "open", replace), self.assertRaises(lora.LoraError):
            lora._snapshot_splits(plan, dest)
        self.assertFalse(dest.exists())
