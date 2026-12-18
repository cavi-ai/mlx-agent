"""Regression tests for Track 4 Lane T1 training/fuse/macro-F1/video_lab hardening."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import math
import os
import os
import struct
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from mlx_agent.cli import main as cli_main
from mlx_agent.fuse import (
    FuseError,
    fused_model_identity,
    plan_fuse,
    start_fuse,
    status_fuse,
)
from mlx_agent.lora import (
    LoraError,
    plan_lora,
    start_lora,
)
from mlx_agent import training_evaluation as evaluation
from mlx_agent.training_eval_runtime import generate_paired_outputs


def _write_valid_safetensors(path: Path, tensor_name: str = "weight", data: bytes = b"1234") -> None:
    header = json.dumps(
        {
            tensor_name: {
                "dtype": "F32",
                "shape": [max(1, len(data) // 4)],
                "data_offsets": [0, len(data)],
            }
        }
    ).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header)) + header + data)


def _make_cached_model(cache_root: Path, repo: str = "pub/model", model_type: str = "qwen2") -> Path:
    publisher, model_name = repo.split("/", 1)
    entry = cache_root / f"models--{publisher}--{model_name}"
    (entry / "refs").mkdir(parents=True, exist_ok=True)
    (entry / "refs" / "main").write_text("rev123")
    snapshot = entry / "snapshots" / "rev123"
    snapshot.mkdir(parents=True, exist_ok=True)
    (snapshot / "config.json").write_text(json.dumps({"model_type": model_type}))
    _write_valid_safetensors(snapshot / "model.safetensors")
    return snapshot


def _make_adapter(root: Path) -> Path:
    adapter = root / "adapter"
    adapter.mkdir(exist_ok=True)
    (adapter / "adapter_config.json").write_text(json.dumps({"fine_tune_type": "lora"}))
    _write_valid_safetensors(adapter / "adapters.safetensors")
    return adapter


def _make_dataset(root: Path, count: int = 4) -> Path:
    data = root / "data"
    data.mkdir(exist_ok=True)
    for split in ("train.jsonl", "valid.jsonl"):
        (data / split).write_text(
            "\n".join(json.dumps({"prompt": f"q{i}", "completion": "billing"}) for i in range(count)) + "\n"
        )
    return data


class FuseHardeningTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.cache = self.root / "hf-cache"
        self.snapshot = _make_cached_model(self.cache)
        self.adapter = _make_adapter(self.root)

    def test_plan_and_start_pin_base_identity_and_use_uuid_receipts(self):
        plan = plan_fuse(
            "pub/model",
            str(self.adapter),
            out=str(self.root / "fused-1"),
            hf_cache=str(self.cache),
        )
        self.assertIsNotNone(plan.get("base_identity"))
        self.assertEqual(plan["base_identity"]["path"], str(self.snapshot))

        spawned_argvs = []

        def fake_default_spawn(argv, log_path, *, pass_fds):
            self.addCleanup(os.close, os.dup(pass_fds[0]))
            spawned_argvs.append((list(argv), log_path))
            return 4242

        with patch("mlx_agent.serve._default_spawn", side_effect=fake_default_spawn):
            outcome = start_fuse(
                plan,
                receipts_dir=str(self.root),
                confirm=True,
                preview_hash=plan["preview_hash"],
                which=lambda exe: "/usr/local/bin/" + exe,
                model_present=lambda repo: True,
                now=lambda: "2026-12-10T00:00:00+00:00",
            )

        self.assertEqual(outcome["status"], "started")
        receipt = outcome["receipt"]
        self.assertTrue(receipt.get("run_id"))
        self.assertEqual(receipt.get("runner"), "training_runner")
        self.assertTrue(receipt.get("result_path"))
        # Spawned argv must go through training_runner.py and pin base_identity["path"]
        argv, _ = spawned_argvs[0]
        self.assertIn("training_runner.py", argv[1])
        self.assertIn("--result", argv)
        self.assertIn(str(self.snapshot), argv)
        self.assertNotIn("pub/model", argv)

        # Receipt filename must be UUID-suffixed
        receipts = list((self.root / ".mlx-agent-receipts" / "fuse").glob("*.json"))
        self.assertEqual(len(receipts), 1)
        self.assertIn(receipt["run_id"], receipts[0].name)

    def test_start_fuse_rejects_drifted_base_snapshot(self):
        plan = plan_fuse(
            "pub/model",
            str(self.adapter),
            out=str(self.root / "fused-drift"),
            hf_cache=str(self.cache),
        )
        (self.snapshot / "config.json").write_text(json.dumps({"model_type": "qwen2", "tampered": True}))
        with self.assertRaises(FuseError) as caught:
            start_fuse(
                plan,
                receipts_dir=str(self.root),
                confirm=True,
                preview_hash=plan["preview_hash"],
                which=lambda exe: "/usr/local/bin/" + exe,
                model_present=lambda repo: True,
                spawn=lambda argv, log_path: 1234,
            )
        self.assertEqual(caught.exception.code, "preview_stale")

    def test_status_fuse_fails_closed_on_crash_nonzero_or_corrupt_safetensors(self):
        for case in ("missing_result", "nonzero_exit", "empty_output", "corrupt_safetensors", "valid"):
            with self.subTest(case=case):
                sub = self.root / f"case-{case}"
                sub.mkdir()
                out = sub / "fused"
                plan = plan_fuse(
                    "pub/model",
                    str(self.adapter),
                    out=str(out),
                    hf_cache=str(self.cache),
                )
                def spawn(argv, log_path, *, pass_fds):
                    self.addCleanup(os.close, os.dup(pass_fds[0]))
                    return 5555
                with patch("mlx_agent.serve._default_spawn", side_effect=spawn):
                    outcome = start_fuse(
                        plan,
                        receipts_dir=str(sub),
                        confirm=True,
                        preview_hash=plan["preview_hash"],
                        which=lambda exe: "/usr/local/bin/" + exe,
                        model_present=lambda repo: True,
                        now=lambda: "2026-12-10T00:00:00+00:00",
                    )
                result_path = Path(outcome["receipt"]["result_path"])
                out.mkdir()
                if case == "missing_result":
                    _write_valid_safetensors(out / "model.safetensors")
                elif case == "nonzero_exit":
                    _write_valid_safetensors(out / "model.safetensors")
                    result_path.write_text(json.dumps({"exit_code": 1}))
                elif case == "empty_output":
                    result_path.write_text(json.dumps({"exit_code": 0}))
                elif case == "corrupt_safetensors":
                    (out / "model.safetensors").write_bytes(b"\x05\x00\x00\x00\x00\x00\x00\x00bad")
                    result_path.write_text(json.dumps({"exit_code": 0}))
                elif case == "valid":
                    _write_valid_safetensors(out / "model.safetensors")
                    result_path.write_text(json.dumps({"exit_code": 0}))

                entries = status_fuse(str(sub), pid_alive=lambda pid: False)
                self.assertEqual(len(entries), 1)
                if case == "valid":
                    self.assertEqual(entries[0]["state"], "done")
                    self.assertIsNotNone(entries[0].get("fused_identity"))
                elif case == "missing_result":
                    self.assertNotEqual(entries[0]["state"], "done")
                else:
                    self.assertEqual(entries[0]["state"], "failed")

    def test_fused_model_identity_rejects_truncated_and_accepts_valid_shards(self):
        out = self.root / "shards"
        out.mkdir()
        _write_valid_safetensors(out / "model-00001-of-00002.safetensors", "w1", b"abcd")
        _write_valid_safetensors(out / "model-00002-of-00002.safetensors", "w2", b"efgh")
        ident = fused_model_identity(out)
        self.assertIsNotNone(ident)
        self.assertIn("model-00001-of-00002.safetensors", ident)
        self.assertIn("model-00002-of-00002.safetensors", ident)

        # Truncate second shard so data_offsets exceeds file size
        (out / "model-00002-of-00002.safetensors").write_bytes(
            (out / "model-00002-of-00002.safetensors").read_bytes()[:-2]
        )
        self.assertIsNone(fused_model_identity(out))


class LoraHyperparameterHardeningTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.data = _make_dataset(self.root)

    def test_plan_lora_validates_and_wires_new_hyperparameters(self):
        plan = plan_lora(
            "pub/model",
            str(self.data),
            lora_rank=16,
            lora_alpha=32.0,
            lora_keys=["self_attn.q_proj", "self_attn.v_proj"],
            grad_checkpoint=True,
            max_seq_length=2048,
            out=str(self.root / "out-lora"),
        )
        self.assertEqual(plan["lora_rank"], 16)
        self.assertEqual(plan["lora_alpha"], 32.0)
        self.assertEqual(plan["lora_keys"], ["self_attn.q_proj", "self_attn.v_proj"])
        self.assertTrue(plan["grad_checkpoint"])
        self.assertEqual(plan["max_seq_length"], 2048)
        self.assertIn("--grad-checkpoint", plan["argv"])
        idx = plan["argv"].index("--max-seq-length")
        self.assertEqual(plan["argv"][idx + 1], "2048")
        self.assertEqual(
            plan["lora_config"],
            {
                "lora_parameters": {
                    "rank": 16,
                    "scale": 2.0,
                    "keys": ["self_attn.q_proj", "self_attn.v_proj"],
                }
            },
        )

        # Changing any parameter changes preview_hash
        plan2 = plan_lora(
            "pub/model",
            str(self.data),
            lora_rank=32,
            lora_alpha=32.0,
            lora_keys=["self_attn.q_proj", "self_attn.v_proj"],
            grad_checkpoint=True,
            max_seq_length=2048,
            out=str(self.root / "out-lora"),
        )
        self.assertNotEqual(plan["preview_hash"], plan2["preview_hash"])

        # start_lora materializes config file and passes -c
        spawned = []
        outcome = start_lora(
            plan,
            receipts_dir=str(self.root),
            confirm=True,
            preview_hash=plan["preview_hash"],
            which=lambda exe: "/bin/" + exe,
            model_present=lambda repo: True,
            spawn=lambda argv, log_path: (spawned.append(list(argv)) or 7777),
        )
        self.assertIn("-c", spawned[0])
        cfg_path = Path(spawned[0][spawned[0].index("-c") + 1])
        self.assertTrue(cfg_path.is_file())
        self.assertEqual(json.loads(cfg_path.read_text()), plan["lora_config"])
        self.assertEqual(outcome["receipt"]["lora_config_path"], str(cfg_path))

    def test_plan_lora_rejects_invalid_new_hyperparameters(self):
        bad_cases = [
            {"lora_rank": 0},
            {"lora_rank": 257},
            {"lora_rank": True},
            {"lora_alpha": 0},
            {"lora_alpha": -4.0},
            {"lora_alpha": float("nan")},
            {"lora_alpha": float("inf")},
            {"lora_alpha": True},
            {"lora_keys": []},
            {"lora_keys": ["self_attn.q_proj", "evil;rm -rf /"]},
            {"lora_keys": "unknown_module"},
            {"grad_checkpoint": "yes"},
            {"max_seq_length": 63},
            {"max_seq_length": 131073},
            {"max_seq_length": True},
        ]
        for kwargs in bad_cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(LoraError) as caught:
                    plan_lora("pub/model", str(self.data), **kwargs)
                self.assertEqual(caught.exception.code, "invalid_arguments")

    def test_cli_lora_start_exposes_new_flags(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main([
                "lora", "start",
                "--repo", "pub/model",
                "--data", str(self.data),
                "--lora-rank", "8",
                "--lora-alpha", "16",
                "--lora-keys", "self_attn.q_proj,self_attn.o_proj",
                "--grad-checkpoint",
                "--max-seq-length", "4096",
                "--json",
            ])
        self.assertEqual(code, 2)
        payload = json.loads(buf.getvalue())
        plan = payload["data"]["plan"]
        self.assertEqual(plan["lora_rank"], 8)
        self.assertEqual(plan["lora_alpha"], 16.0)
        self.assertEqual(plan["lora_keys"], ["self_attn.q_proj", "self_attn.o_proj"])
        self.assertTrue(plan["grad_checkpoint"])
        self.assertEqual(plan["max_seq_length"], 4096)
        self.assertIn("--grad-checkpoint", plan["argv"])
        self.assertIn("--max-seq-length", plan["argv"])


class SingleLoadAndMacroF1EvaluationTests(unittest.TestCase):
    def test_generate_paired_outputs_loads_base_once_and_applies_adapter_in_place(self):
        plan = {
            "base_path": "/base",
            "adapter_path": "/adapter",
            "prompt_suite": {
                "id": "clf",
                "name": "Classifier eval",
                "prompts": [
                    {"id": "p1", "text": "Invoice?", "max_tokens": 16, "expected_label": "billing"},
                    {"id": "p2", "text": "Crash?", "max_tokens": 16, "expected_label": "support"},
                ],
            },
            "seed": 42,
            "temperature": 0.0,
        }
        loads = []
        applied = []
        seeds = []
        state = {"adapted": False}

        def fake_load(path, adapter_path=None):
            loads.append((path, adapter_path))
            return state, "tok"

        def fake_apply(model, adapter_path):
            applied.append(adapter_path)
            model["adapted"] = True
            return model

        def fake_generate(model, tokenizer, **kwargs):
            return ("billing" if "Invoice" in kwargs["prompt"] else "support") if model["adapted"] else "billing"

        result = generate_paired_outputs(
            plan,
            fake_load,
            fake_generate,
            lambda **kw: kw,
            seeds.append,
            apply_adapter=fake_apply,
        )
        self.assertEqual(len(loads), 1)
        self.assertEqual(loads[0], ("/base", None))
        self.assertEqual(applied, ["/adapter"])
        self.assertTrue(result["single_load"])
        self.assertEqual(seeds, [42, 42, 42, 42])
        self.assertEqual([s["text"] for s in result["baseline"]], ["billing", "billing"])
        self.assertEqual([s["text"] for s in result["adapter"]], ["billing", "support"])

    def test_compute_classification_metrics_accuracy_and_macro_f1(self):
        metrics = evaluation.compute_classification_metrics(
            expected_labels=["billing", "billing", "support", "support"],
            predicted_labels=["Billing\n", "support", "support", "support"],
        )
        # billing: tp=1, fp=0, fn=1 -> p=1.0, r=0.5, f1=2/3
        # support: tp=2, fp=1, fn=0 -> p=2/3, r=1.0, f1=0.8
        self.assertEqual(metrics["total"], 4)
        self.assertEqual(metrics["correct"], 3)
        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        expected_macro_f1 = ((2.0 / 3.0) + 0.8) / 2.0
        self.assertAlmostEqual(metrics["macro_f1"], expected_macro_f1)
        self.assertAlmostEqual(metrics["per_label"]["billing"]["f1"], 2.0 / 3.0)
        self.assertAlmostEqual(metrics["per_label"]["support"]["f1"], 0.8)
        self.assertEqual(metrics["out_of_label_predictions"], 0)

    def test_validate_suite_accepts_expected_label_and_rejects_unknown_keys(self):
        suite = {
            "id": "clf-1",
            "name": "Support triage",
            "prompts": [
                {"id": "p1", "text": "Refund please", "max_tokens": 16, "expected_label": "billing"},
                {"id": "p2", "text": "App crashed", "max_tokens": 16, "expected_label": "support"},
            ],
        }
        validated = evaluation.validate_suite(suite)
        self.assertEqual(validated["prompts"][0]["expected_label"], "billing")
        with self.assertRaises(ValueError):
            evaluation.validate_suite({
                "id": "clf-1",
                "name": "Bad",
                "prompts": [{"id": "p1", "text": "x", "max_tokens": 8, "expected_label": "  "}],
            })

    @unittest.skipUnless(
        sys.version_info >= (3, 12) and importlib.util.find_spec("pydantic") is not None,
        "Optional lab runtime dependencies not installed.",
    )
    def test_evaluation_run_uses_single_subprocess_and_computes_macro_f1_metrics(self):
        lab_dir = str(Path(evaluation.__file__).parent / "_lab")
        sys.path.insert(0, lab_dir)
        self.addCleanup(lambda: sys.path.remove(lab_dir))
        from video_lab.artifacts import ArtifactStore
        from video_lab.database import Database
        from mlx_agent.jit_serve import model_fingerprint
        from mlx_agent.lora import adapter_identity

        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            db = Database(root / "exp.sqlite3")
            db.migrate()
            artifacts = ArtifactStore(db, root / "artifacts")
            base = root / "base"
            base.mkdir()
            (base / "config.json").write_text('{"model_type":"qwen2"}')
            _write_valid_safetensors(base / "model.safetensors")
            adapter = _make_adapter(root)
            receipt_path = root / "receipt.json"
            receipt_path.write_text(
                json.dumps(
                    {
                        "kind": "lora",
                        "pid": 11,
                        "argv": [],
                        "repo": "pub/model",
                        "run_id": "run-1",
                        "out": str(adapter),
                        "exit_status": "done",
                        "adapter_identity": adapter_identity(adapter),
                        "base_identity": {"path": str(base), "fingerprint": model_fingerprint(base)},
                    }
                )
            )
            suite = {
                "id": "triage",
                "name": "Triage",
                "prompts": [
                    {"id": "p1", "text": "Bill", "max_tokens": 16, "expected_label": "billing"},
                    {"id": "p2", "text": "Bug", "max_tokens": 16, "expected_label": "support"},
                ],
            }
            plan = evaluation.preview(str(receipt_path), prompt_suite=suite)
            child_calls = []

            def fake_run_child(argv, env, timeout=900, pass_fds=()):
                child_calls.append(list(argv))
                variant = argv[4]
                dest = Path(argv[5])
                self.assertEqual(variant, "both")
                dest.write_text(
                    json.dumps(
                        {
                            "baseline": [
                                {"id": "p1", "text": "billing"},
                                {"id": "p2", "text": "billing"},
                            ],
                            "adapter": [
                                {"id": "p1", "text": "billing"},
                                {"id": "p2", "text": "support"},
                            ],
                            "single_load": True,
                        }
                    )
                )
                return SimpleNamespace(returncode=0, stderr="")

            with patch("mlx_agent.compute.compute_root", return_value=root / "compute"), patch(
                "mlx_agent.training_evaluation._run_child", side_effect=fake_run_child
            ):
                result = evaluation.run(
                    db,
                    artifacts,
                    {"receipt": str(receipt_path), "prompt_suite": suite, "preview_hash": plan["preview_hash"]},
                )

            # Single child process invoked with "both"
            self.assertEqual(len(child_calls), 1)
            metrics = result["report"]["metrics"]
            self.assertAlmostEqual(metrics["baseline"]["accuracy"], 0.5)
            self.assertAlmostEqual(metrics["adapter"]["accuracy"], 1.0)
            self.assertAlmostEqual(metrics["adapter"]["macro_f1"], 1.0)
            self.assertGreater(metrics["delta"]["macro_f1"], 0.0)


@unittest.skipUnless(
    sys.version_info >= (3, 12) and importlib.util.find_spec("pydantic") is not None,
    "Optional lab runtime dependencies not installed.",
)
class WanMpsOptimizationTests(unittest.TestCase):
    def setUp(self):
        self.lab_dir = str(Path(evaluation.__file__).parent / "_lab")
        sys.path.insert(0, self.lab_dir)
        self.addCleanup(lambda: sys.path.remove(self.lab_dir))

    def test_wan_mps_moves_full_inventory_and_reverify_to_boundaries(self):
        from video_lab.trainer_protocol import (
            LoRAConfiguration,
            OptimizerConfiguration,
            OptimizerParameter,
            TrainingMaterialHandles,
            TrainingRequest,
        )
        from video_lab.trainers.wan_mps import (
            WAN_LORA_MPS_BACKEND_ID,
            WanLoRAMpsTrainer,
            WanMpsObservation,
            WanPreparedTraining,
            WanRuntimeCheckpointState,
            WanSourceDescriptor,
            WanTrainingSourceLease,
            WanTrainingSourceResolver,
        )

        def sha(data: bytes) -> str:
            return "sha256:" + hashlib.sha256(data).hexdigest()

        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            base = root / "base.safetensors"
            base.write_bytes(b"base-weights")
            info = base.stat()
            desc = WanSourceDescriptor(
                name="base_model",
                path=lambda: base,
                expected_digest=sha(b"base-weights"),
                expected_size=len(b"base-weights"),
                expected_device=info.st_dev,
                expected_inode=info.st_ino,
            )
            source_payload = json.dumps(
                {"files": [{"name": "base_model", "sha256": desc.expected_digest, "size_bytes": desc.expected_size}]},
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
            source_digest = sha(source_payload)
            backend_digest = sha(b"backend")
            runtime_digest = sha(b"runtime")
            material_digest = sha(b"material")
            target = "transformer.blocks.0.attn.to_q"

            class CountingHandle:
                def __init__(self):
                    self.inventory_calls = 0
                    self.trainable_key_calls = 0
                    self.injected = False
                    self.rogue_key_at = None
                    self.current_step = 0

                def eligible_lora_modules(self):
                    return (target,)

                def inject_lora(self, **kwargs):
                    self.injected = True

                def parameter_inventory(self):
                    self.inventory_calls += 1
                    items = [
                        {
                            "name": "transformer.norm.weight",
                            "module": "transformer.norm",
                            "requires_grad": False,
                            "digest": sha(b"frozen"),
                            "device": "mps",
                            "dtype": "bfloat16",
                            "shape": (1,),
                        }
                    ]
                    if self.injected:
                        for suffix, shape in (("A", (8, 2)), ("B", (2, 8))):
                            items.append(
                                {
                                    "name": f"{target}.lora_{suffix}.weight",
                                    "module": target,
                                    "requires_grad": True,
                                    "digest": sha(f"lora-{suffix}-{self.current_step}".encode()),
                                    "device": "mps",
                                    "dtype": "bfloat16",
                                    "shape": shape,
                                }
                            )
                    return tuple(items)

                def trainable_parameter_keys(self):
                    self.trainable_key_calls += 1
                    keys = [
                        (f"{target}.lora_A.weight", target),
                        (f"{target}.lora_B.weight", target),
                    ]
                    if self.rogue_key_at == self.current_step:
                        keys.append(("transformer.norm.weight", "transformer.norm"))
                    return tuple(keys)

                def train_step(self, *, step: int, total_steps: int):
                    self.current_step = step
                    return {"loss": 0.5 / step, "gradient_norm": 1.0}

                def restore_checkpoint(self, state):
                    pass

                def observe_restored_state(self):
                    return None

                def checkpoint_state(self, *, step: int):
                    header = json.dumps(
                        {
                            f"{target}.lora_A.weight": {"dtype": "BF16", "shape": [8, 2], "data_offsets": [0, 32]},
                            f"{target}.lora_B.weight": {"dtype": "BF16", "shape": [2, 8], "data_offsets": [32, 64]},
                        },
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode()
                    weights = struct.pack("<Q", len(header)) + header + (b"\x00" * 64)
                    rng = {
                        dev: {
                            "algorithm": "torch.Generator",
                            "device": dev,
                            "state_hex": "00" * 32,
                            "digest": sha(b"\x00" * 32),
                        }
                        for dev in ("cpu", "mps")
                    }
                    return WanRuntimeCheckpointState(
                        weights=weights,
                        optimizer={
                            "schema_version": "trainer-optimizer-state.v2",
                            "request_id": "req-1",
                            "run_id": "run-1",
                            "step": step,
                            "algorithm": "adamw",
                            "config": {"learning_rate": 1e-4},
                            "global_step": step,
                            "parameter_groups": [
                                {"group_id": "default", "parameters": [target], "hyperparameters": {"learning_rate": 1e-4}}
                            ],
                            "parameter_state": {target: {"step": step, "slots": {"exp_avg_norm": 0.1}}},
                            "backend_state": {WAN_LORA_MPS_BACKEND_ID: {"optimizer_updates": step}},
                            "parent_optimizer_state_digest": None,
                        },
                        trainer_state={
                            "schema_version": "trainer-state.v3",
                            "request_id": "req-1",
                            "run_id": "run-1",
                            "backend_id": WAN_LORA_MPS_BACKEND_ID,
                            "seed": 7,
                            "step": step,
                            "total_steps": 6,
                            "global_step": step,
                            "rng_states": rng,
                            "scheduler_state": {"step": step, "rate_scale": 1.0},
                            "scaler_state": {"schema_version": "torch-amp-scaler-state.v1", "enabled": False, "scale": 1.0},
                            "backend_state": {WAN_LORA_MPS_BACKEND_ID: {"data_cursor": step}},
                        },
                    )

            handle = CountingHandle()

            class FakeRuntime:
                def observe_host(self):
                    return WanMpsObservation(
                        runtime_digest=runtime_digest,
                        built=True,
                        available=True,
                        bf16_supported=True,
                        component_placements=(
                            ("text_encoder", "mps"),
                            ("transformer", "mps"),
                            ("transformer_2", "mps"),
                            ("vae", "mps"),
                        ),
                        disk_free_bytes=20000,
                        disk_required_bytes=1000,
                        memory_headroom_bytes=20000,
                        memory_required_bytes=1000,
                    )

                def prepare(self, sources, request):
                    return WanPreparedTraining(handle=handle)

                def release(self, prepared):
                    pass

            reverify_count = 0
            authority_count = 0
            orig_reverify = WanTrainingSourceLease.reverify
            orig_authority = WanTrainingSourceLease._verify_authority

            def counting_reverify(lease_self):
                nonlocal reverify_count
                reverify_count += 1
                return orig_reverify(lease_self)

            def counting_authority(lease_self):
                nonlocal authority_count
                authority_count += 1
                return orig_authority(lease_self)

            scratch = root / "scratch"
            scratch.mkdir()
            req = TrainingRequest(
                request_id="req-1",
                run_id="run-1",
                backend_id=WAN_LORA_MPS_BACKEND_ID,
                materials=TrainingMaterialHandles(
                    recipe_digest=sha(b"r"),
                    dataset_digest=sha(b"d"),
                    base_model_digest=desc.expected_digest,
                    backend_digest=backend_digest,
                    source_digest=source_digest,
                    runtime_digest=runtime_digest,
                    material_digest=material_digest,
                ),
                scratch_root=scratch,
                total_steps=6,
                start_step=0,
                checkpoint_steps=(3, 6),
                trainable_targets=(target,),
                lora=LoRAConfiguration(rank=8, alpha=16, dropout=0.0),
                optimizer=OptimizerConfiguration(
                    algorithm="adamw",
                    parameters=(OptimizerParameter(name="learning_rate", value=1e-4),),
                ),
                seed=7,
                deadline_seconds=60,
            )
            trainer = WanLoRAMpsTrainer(
                backend_digest=backend_digest,
                material_digest=material_digest,
                source_resolver=WanTrainingSourceResolver((desc,)),
                runtime=FakeRuntime(),
            )
            with patch.object(WanTrainingSourceLease, "reverify", counting_reverify), patch.object(
                WanTrainingSourceLease, "_verify_authority", counting_authority
            ):
                trainer.train(req, lambda item: None, lambda: False)

            # Full parameter_inventory ONLY at load (before + injected) and checkpoint boundaries (steps 3 & 6) = 4
            self.assertEqual(handle.inventory_calls, 4)
            # Lightweight trainable_parameter_keys on non-checkpoint steps (1, 2, 4, 5) = 4
            self.assertEqual(handle.trainable_key_calls, 4)
            # Fast fstat authority check ran on steps, full reverify only at boundaries
            self.assertGreaterEqual(authority_count, 12)
            self.assertLess(reverify_count, 12)

            # Now verify rogue trainable key on non-checkpoint step 2 fails closed immediately!
            handle2 = CountingHandle()
            handle2.rogue_key_at = 2
            scratch2 = root / "scratch2"
            scratch2.mkdir()
            req2 = req.model_copy(update={"scratch_root": scratch2})

            class FakeRuntime2(FakeRuntime):
                def prepare(self, sources, request):
                    return WanPreparedTraining(handle=handle2)

            trainer2 = WanLoRAMpsTrainer(
                backend_digest=backend_digest,
                material_digest=material_digest,
                source_resolver=WanTrainingSourceResolver((desc,)),
                runtime=FakeRuntime2(),
            )
            with self.assertRaisesRegex(ValueError, "wan_parameter_inventory_invalid"):
                trainer2.train(req2, lambda item: None, lambda: False)

            # Verify os.replace on a non-checkpoint step is still caught immediately by _verify_authority()
            handle3 = CountingHandle()
            orig_step = handle3.train_step

            def replacing_step(*, step: int, total_steps: int):
                out = orig_step(step=step, total_steps=total_steps)
                if step == 2:
                    replacement = root / "replaced-base.safetensors"
                    replacement.write_bytes(b"base-weights")
                    os.replace(replacement, base)
                return out

            handle3.train_step = replacing_step
            scratch3 = root / "scratch3"
            scratch3.mkdir()
            req3 = req.model_copy(update={"scratch_root": scratch3})

            class FakeRuntime3(FakeRuntime):
                def prepare(self, sources, request):
                    return WanPreparedTraining(handle=handle3)

            trainer3 = WanLoRAMpsTrainer(
                backend_digest=backend_digest,
                material_digest=material_digest,
                source_resolver=WanTrainingSourceResolver((desc,)),
                runtime=FakeRuntime3(),
            )
            with self.assertRaisesRegex(ValueError, "wan_source_invalid"):
                trainer3.train(req3, lambda item: None, lambda: False)
            self.assertEqual(handle3.current_step, 2)

    def test_wan_diffusers_skips_unused_t5_vae_and_advances_batch_cursor(self):
        from video_lab.trainers.wan_diffusers_runtime import (
            WanDiffusersAdapterPaths,
            _WanDiffusersOperations,
        )

        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "wan").mkdir()
            for name in ("high.safetensors", "low.safetensors", "batch.json", "batch.safetensors"):
                (root / name).write_bytes(b"placeholder")
            paths = WanDiffusersAdapterPaths(
                wan_snapshot=Path("wan"),
                high_transformer=Path("high.safetensors"),
                low_transformer=Path("low.safetensors"),
                batch_manifest=Path("batch.json"),
                batch_tensors=Path("batch.safetensors"),
            )
            loaded_models = []

            class FakeTensor:
                def __init__(self, val, device="mps", dtype="torch.bfloat16", requires_grad=False):
                    self.val = val
                    self.device = device
                    self.dtype = dtype
                    self.requires_grad = requires_grad
                    self.grad = None
                    self.shape = (1,)

                def to(self, *args, **kwargs):
                    return self

                def detach(self):
                    return self

                def item(self):
                    return float(self.val)

                def any(self):
                    return FakeTensor(1.0 if self.val else 0.0)

                def __eq__(self, other):
                    return FakeTensor(1.0 if self.val == other else 0.0)

                def __getitem__(self, idx):
                    return self

                def __setitem__(self, idx, val):
                    self.val = val.val

                def backward(self):
                    pass

            class FakeModel:
                def __init__(self, tag):
                    self.tag = tag
                    self.hf_device_map = {"": "mps"}
                    self.config = SimpleNamespace(in_channels=16)
                    self._p = FakeTensor(1.0, requires_grad=True)

                def to(self, **kwargs):
                    return self

                def parameters(self):
                    return [self._p]

                def buffers(self):
                    return []

                def named_parameters(self):
                    return [("blocks.0.attn.to_q.lora_A.weight", self._p)]

                def __call__(self, **kwargs):
                    return SimpleNamespace(sample=kwargs["hidden_states"])

            class FakeDiffusers:
                class AutoencoderKLWan:
                    @staticmethod
                    def from_pretrained(*args, **kwargs):
                        loaded_models.append("vae")
                        return FakeModel("vae")

                class WanTransformer3DModel:
                    @staticmethod
                    def from_single_file(path, **kwargs):
                        loaded_models.append(Path(path).name)
                        return FakeModel(Path(path).name)

            class FakeTransformers:
                class UMT5EncoderModel:
                    @staticmethod
                    def from_pretrained(*args, **kwargs):
                        loaded_models.append("text_encoder")
                        return FakeModel("text_encoder")

            class FakeTorch:
                bfloat16 = "torch.bfloat16"
                float32 = "torch.float32"
                int64 = "torch.int64"
                uint8 = "torch.uint8"

                class mps:
                    @staticmethod
                    def manual_seed(seed):
                        pass

                class nn:
                    class functional:
                        @staticmethod
                        def mse_loss(pred, target):
                            return FakeTensor(abs(pred.val - target.val))

                @staticmethod
                def manual_seed(seed):
                    pass

                @staticmethod
                def use_deterministic_algorithms(flag):
                    pass

                @staticmethod
                def empty_like(t):
                    return FakeTensor(0.0)

                @staticmethod
                def isfinite(t):
                    return FakeTensor(1.0)

            def importer(name):
                if name == "torch":
                    return FakeTorch
                if name == "diffusers":
                    return FakeDiffusers
                if name == "transformers":
                    return FakeTransformers
                raise ImportError(name)

            req = SimpleNamespace(seed=7, lora=SimpleNamespace(dropout=0.0))
            ops = _WanDiffusersOperations(
                root=root,
                paths=paths,
                request=req,
                importer=importer,
                reverify=lambda: None,
            )

            def mk_batch(val):
                return {
                    "hidden_states": FakeTensor(val),
                    "timestep": FakeTensor(500.0),
                    "encoder_hidden_states": FakeTensor(val),
                    "clean_latents": FakeTensor(val),
                    "noise_latents": FakeTensor(val),
                    "target": FakeTensor(0.0),
                    "transformer_selector": FakeTensor(0),
                }

            with patch.object(ops, "_load_batch", return_value=mk_batch(1.0)):
                ops.load()

            # Unused T5 text_encoder and VAE must NOT be loaded or kept resident when pre-encoded latents exist
            self.assertNotIn("text_encoder", loaded_models)
            self.assertNotIn("vae", loaded_models)
            self.assertEqual(set(ops.components), {"transformer", "transformer_2"})

            # O(1) trainable_parameter_keys works without touching CPU/SHA-256
            keys = ops.trainable_parameter_keys()
            self.assertEqual(
                keys,
                (
                    ("transformer.blocks.0.attn.to_q.lora_A.weight", "transformer.blocks.0.attn.to_q"),
                    ("transformer_2.blocks.0.attn.to_q.lora_A.weight", "transformer_2.blocks.0.attn.to_q"),
                ),
            )

            # Multi-batch cursor advancement wraps cleanly and respects restored offset
            ops.batches = (mk_batch(1.0), mk_batch(2.0), mk_batch(3.0))
            ops.optimizer = SimpleNamespace(zero_grad=lambda **kw: None, step=lambda: None)
            ops.gradient_accumulation_steps = 1
            with patch.object(ops, "_gradient_norm", return_value=1.0):
                losses = [ops.train_step(step=s, total_steps=4)["loss"] for s in range(1, 5)]
            self.assertEqual(losses, [1.0, 2.0, 3.0, 1.0])
            self.assertEqual(ops.batch_cursor, 4)

            # Restored batch_cursor=2 picks batch index 2 cleanly on next step
            ops.batch_cursor = 2
            with patch.object(ops, "_gradient_norm", return_value=1.0):
                resumed_loss = ops.train_step(step=1, total_steps=2)["loss"]
            self.assertEqual(resumed_loss, 3.0)
            self.assertEqual(ops.batch_cursor, 3)


if __name__ == "__main__":
    unittest.main()
