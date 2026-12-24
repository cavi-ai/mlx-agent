"""The serving plan's projections share one field set."""
import unittest

from mlx_agent.serving_plan import (
    Contribution, START_FIELDS, cli_start_kwargs, memory_basis, normalize_start, preview_hash,
    receipt_fields, request_defaults, request_defaults_from_plan, worker_config,
)


def _plan(**extra):
    plan = {
        "runtime": "mlx_lm", "worker_argv": ["mlx_lm.server", "--model", "local"],
        "local_path": "/model", "fingerprint": "abc", "max_tokens": 8, "repo": None, "path": "/model",
    }
    plan.update(extra)
    return plan


class ServingPlanTests(unittest.TestCase):
    def test_preview_hash_ignores_its_own_key_and_dict_order(self):
        plan = _plan(preview_hash="stale")
        again = {"preview_hash": "other", "path": "/model", "repo": None, "max_tokens": 8,
                 "fingerprint": "abc", "local_path": "/model", "worker_argv": plan["worker_argv"], "runtime": "mlx_lm"}
        self.assertEqual(preview_hash(plan), preview_hash(again))
        self.assertNotEqual(preview_hash(plan), "stale")

    def test_contribution_retargets_the_worker_program_only(self):
        contribution = Contribution(["--draft", "x"], {"executable": "splash"}, {"splash_served_model": "local/model"},
                                    worker_entry=["/python", "/launcher"])
        values, argv, plan = {}, ["recipe"], {}
        contribution.apply_values(values)
        contribution.extend_argv(argv)
        contribution.apply_fields(plan)
        worker = ["splash", "--model", "local/model"]
        self.assertTrue(contribution.retarget_worker(worker))
        self.assertEqual(values["executable"], "splash")
        self.assertEqual(argv, ["recipe", "--draft", "x"])
        self.assertEqual(plan["splash_served_model"], "local/model")
        self.assertEqual(worker, ["/python", "/launcher", "--model", "local/model"])
        self.assertFalse(Contribution([], {}, {}).retarget_worker(["mlx_lm.server"]))

    def test_splash_projection_is_one_field_set(self):
        plan = _plan(runtime="splash", splash_served_model="local/model", splash_weight_bytes=10,
                     splash_max_memory_gb=3, splash_version="1.6.0", jit=True)
        config = worker_config(plan, control_token="token", state_path="/state")
        receipt = receipt_fields(plan)
        basis = memory_basis(plan)
        self.assertEqual(config["splash_served_model"], "local/model")
        self.assertEqual(config["splash_weight_bytes"], 10)
        self.assertEqual(config["splash_max_memory_gb"], 3)
        self.assertEqual(receipt["splash_served_model"], "local/model")
        self.assertEqual(receipt["splash_version"], "1.6.0")
        self.assertEqual(receipt["jit"], True)
        self.assertEqual((basis.kind, basis.weights, basis.cap_gb), ("splash", 10, 3))

    def test_strata_projection_keeps_allocation_on_the_worker_and_the_receipt(self):
        allocation = {"estimated_resident_bytes": 40, "mode": "resident"}
        plan = _plan(runtime="strata", strata_decoding="mtp", strata_memory_allocation=allocation,
                     strata_memory_estimate_bytes=40, strata_memory_growth_bytes=5, strata_context_tokens=1024)
        config = worker_config(plan, control_token="token", state_path="/state")
        self.assertEqual(config["strata_decoding"], "mtp")
        self.assertEqual(config["strata_memory_allocation"], allocation)
        self.assertEqual(config["strata_context_tokens"], 1024)
        self.assertEqual(receipt_fields(plan)["strata_memory_allocation"], allocation)
        basis = memory_basis(plan)
        self.assertEqual((basis.kind, basis.allocation_bytes, basis.growth_bytes), ("strata", 40, 5))

    def test_chat_plan_does_not_require_runtime_sizes(self):
        self.assertEqual(memory_basis(_plan()).kind, "local")
        self.assertNotIn("splash_served_model", receipt_fields(_plan()))
        config = worker_config(_plan(memory_policy={"keep_loaded": False}), control_token="token", state_path="/state")
        self.assertEqual(config["memory_policy"]["keep_loaded"], False)
        self.assertNotIn("log_path", config)

    def test_task_worker_config_takes_its_state_directory_from_the_caller(self):
        plan = _plan(runtime="tasks", task_identity={"backend": "embed"}, task_kinds=["embedding"], port=9,
                     task_runtime_fingerprint="abc")
        config = worker_config(plan, control_token="token", state_path="/state", task_state_dir="/tasks")
        self.assertEqual(config["task_state_dir"], "/tasks")
        self.assertEqual(receipt_fields(plan)["task_kinds"], ["embedding"])

    def test_cli_start_kwargs_and_request_defaults_share_the_plan_surface(self):
        from types import SimpleNamespace
        arguments = SimpleNamespace(
            repo="pub/model", port=8080, max_tokens=32, adapter_path=None, training_receipt=None,
            path=None, jit=False, api_key_file=None, api_key_sha256=None, receipts_dir=None, hf_cache=None,
            strata_speculation=None, strata_decoding=None, strata_expert_memory_gb=None, strata_context_tokens=None,
            thinking="default", m5_prefill=False, prompt_lookup=False, shared_prefix_cache_mib=None,
            serial_prefix_scheduling=False, adaptive_prefix_scheduling=False, auto_prefix_scheduling=False,
            capacity_prefix_scheduling=False, prefix_cache_gib=None, vision_cache=False, splash_draft_model=None,
            splash_max_memory_gb=None, splash_max_context_tokens=None, splash_chat_template=None,
            ssd_moe_expert_memory_gb=None, system_prompt=None, default_temperature=None, default_top_p=None,
            default_top_k=None, default_min_p=None, default_repetition_penalty=None,
            default_presence_penalty=None, default_frequency_penalty=None, default_seed=None,
            keep_loaded=None, unload_under_pressure=None, splash_verify_rows=None, splash_cached_states=None,
            splash_kv_format=None, splash_reasoning_effort=None, splash_thinking_token_budget=None,
            splash_persistent_cache=None, splash_max_cache_disk_gb=None, splash_project_cache=None,
        )
        kwargs = cli_start_kwargs(arguments, "mlx_lm", {}, "/bin/mlx", None, None, False)
        self.assertEqual(kwargs["repo"], "pub/model")
        self.assertEqual(kwargs["runtime"], "mlx_lm")
        self.assertEqual(kwargs["runtime_executable"], "/bin/mlx")
        self.assertEqual(request_defaults({}), {})
        with self.assertRaises(ValueError):
            request_defaults({"unknown": 1})
        self.assertEqual(request_defaults_from_plan({"system_prompt": None}), {})
        policy = normalize_start(kwargs)
        self.assertEqual(policy["repo"], "pub/model")
        self.assertEqual(policy["runtime"], "mlx_lm")
        self.assertEqual(policy["max_tokens"], 32)

    def test_plan_start_matches_normalized_serving_policy(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from mlx_agent.serve import load_recipes, plan_start
        with TemporaryDirectory() as raw:
            model = Path(raw) / "model"
            model.mkdir()
            (model / "config.json").write_text(json.dumps({"model_type": "llama"}))
            (model / "model.safetensors").write_bytes(b"weights")
            kwargs = {
                "repo": None, "runtime": "mlx_lm", "recipes": load_recipes(),
                "path": str(model), "port": 8121,
            }
            direct = plan_start(**kwargs)
            through_policy = plan_start(policy=normalize_start(kwargs))
            self.assertEqual(through_policy["preview_hash"], direct["preview_hash"])
            self.assertEqual(through_policy["argv"], direct["argv"])

    def test_plan_start_kwargs_defaults_match_normalized_policy(self):
        import inspect
        from mlx_agent.serve import MAX_TOKENS_DEFAULT, plan_start
        from mlx_agent.serving_plan import _START_DEFAULTS
        parameters = inspect.signature(plan_start).parameters
        self.assertEqual(("repo", "runtime", "recipes") + tuple(_START_DEFAULTS), START_FIELDS)
        self.assertEqual(MAX_TOKENS_DEFAULT, _START_DEFAULTS["max_tokens"])
        for name in START_FIELDS:
            if name in {"repo", "runtime", "recipes"}:
                self.assertIsNone(parameters[name].default)
            else:
                self.assertEqual(parameters[name].default, _START_DEFAULTS[name], name)
