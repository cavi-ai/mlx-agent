import unittest

from mlx_agent.contextfit import (
    context_reserve_bytes,
    extract_architecture,
    fit,
    kv_bytes_per_token,
    kv_cache_bytes,
    max_context_tokens,
)


QWEN3_32B_CONFIG = {
    "num_hidden_layers": 64,
    "num_attention_heads": 64,
    "num_key_value_heads": 8,
    "hidden_size": 5120,
    "max_position_embeddings": 40960,
}


class ExtractArchitectureTests(unittest.TestCase):
    def test_nemotron_attention_growth_and_fixed_state_are_distinct(self):
        config = dict(model_type="nemotron_h", num_hidden_layers=52, num_key_value_heads=2, head_dim=128,
                      hybrid_override_pattern="MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME",
                      max_position_embeddings=1048576)
        arch = extract_architecture(config)
        self.assertEqual((arch["attention_layers"], arch["recurrent_layers"]), (6, 23))
        self.assertEqual(kv_bytes_per_token(arch), 6144)
        self.assertEqual(kv_cache_bytes(arch, 131072), 805306368)
        self.assertIsNone(max_context_tokens(arch, 1, 10**12))
        self.assertIsNone(context_reserve_bytes(arch, 131072))
        config.update(mamba_num_heads=64, mamba_head_dim=64, ssm_state_size=128, n_groups=8, conv_kernel=4)
        arch = extract_architecture(config)
        fixed = 23 * 4 * (4096 * 128 + 3 * 6144)
        self.assertEqual(context_reserve_bytes(arch, 131072), 805306368 + fixed)
        self.assertEqual(max_context_tokens(arch, 1, 805306368 + fixed + 1), 131072)
        self.assertEqual(max_context_tokens(arch, 1, 10**12), 1048576)
        for pattern in ("M*", "Z" * 51 + "*", None, ["M"] * 52):
            self.assertIsNone(extract_architecture(dict(config, hybrid_override_pattern=pattern)))

    def test_context_fit_is_bounded_before_rounding(self):
        from mlx_agent.discovery import _kv_estimate, _memory_fit
        arch = extract_architecture(dict(num_hidden_layers=1, num_key_value_heads=1, head_dim=128,
                                         max_position_embeddings=4096))
        budget = 800_000_000
        size = budget - 1024 * 512
        for weights, expected in ((size, True), (size + 1, False)):
            block = _kv_estimate(arch, weights, budget, 1024)
            self.assertEqual(block["kv_gb"], 0.0)
            self.assertEqual(_memory_fit(weights, budget, 1024, arch, block), (expected, "context"))
        self.assertEqual(_memory_fit(1, budget, 8192, arch, None), (False, "position_limit"))
        self.assertEqual(_memory_fit(1, budget, 1024, None, None), (None, "context_unverified"))
        self.assertEqual(_memory_fit(None, budget, 1024, arch, None), (None, "unknown"))

    def test_qwen_hybrid_counts_only_full_attention_layers(self):
        config = dict(QWEN3_32B_CONFIG, num_hidden_layers=8, full_attention_interval=4,
                      layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 2)
        arch = extract_architecture(config)
        self.assertEqual((arch["attention_layers"], arch["recurrent_layers"]), (2, 6))
        self.assertEqual(kv_bytes_per_token(arch), 2 * 2 * 8 * 80 * 2)
        self.assertIsNone(context_reserve_bytes(arch, 1024))
        self.assertIsNone(max_context_tokens(arch, 1, 10**9))
        config.update(linear_num_key_heads=2, linear_key_head_dim=64, linear_num_value_heads=4,
                      linear_value_head_dim=128, linear_conv_kernel_dim=4)
        arch = extract_architecture(config)
        fixed = 6 * 4 * (4 * 128 * 64 + 3 * (2 * 2 * 64 + 4 * 128))
        attention = kv_cache_bytes(arch, 1024)
        self.assertEqual(context_reserve_bytes(arch, 1024), attention + fixed)
        self.assertEqual(max_context_tokens(arch, 1, attention + fixed + 1), 1024)
        interval_only = dict(QWEN3_32B_CONFIG, num_hidden_layers=8, full_attention_interval=4)
        self.assertEqual(extract_architecture(interval_only)["attention_layers"], 2)
        explicit_full = extract_architecture(dict(interval_only, layer_types=["full_attention"] * 8))
        self.assertEqual((explicit_full["attention_layers"], explicit_full["recurrent_layers"]), (8, 0))
        self.assertEqual(context_reserve_bytes(explicit_full, 1024), kv_cache_bytes(explicit_full, 1024))

    def test_gqa_config(self):
        arch = extract_architecture(QWEN3_32B_CONFIG)
        self.assertEqual(arch["layers"], 64)
        self.assertEqual(arch["kv_heads"], 8)
        self.assertEqual(arch["head_dim"], 80)
        self.assertEqual(arch["max_position_embeddings"], 40960)

    def test_mha_fallback_uses_attention_heads(self):
        config = dict(QWEN3_32B_CONFIG)
        del config["num_key_value_heads"]
        arch = extract_architecture(config)
        self.assertEqual(arch["kv_heads"], 64)

    def test_explicit_head_dim_wins(self):
        config = dict(QWEN3_32B_CONFIG, head_dim=128)
        arch = extract_architecture(config)
        self.assertEqual(arch["head_dim"], 128)

    def test_missing_layers_returns_none(self):
        config = dict(QWEN3_32B_CONFIG)
        del config["num_hidden_layers"]
        self.assertIsNone(extract_architecture(config))

    def test_non_dict_returns_none(self):
        self.assertIsNone(extract_architecture("nope"))
        self.assertIsNone(extract_architecture(None))

    def test_out_of_range_values_return_none(self):
        config = dict(QWEN3_32B_CONFIG, num_hidden_layers=-3)
        self.assertIsNone(extract_architecture(config))


class KvMathTests(unittest.TestCase):
    def test_kv_bytes_per_token_gqa(self):
        arch = extract_architecture(QWEN3_32B_CONFIG)
        self.assertEqual(kv_bytes_per_token(arch), 2 * 64 * 8 * 80 * 2)

    def test_kv_cache_bytes_scales_with_context(self):
        arch = extract_architecture(QWEN3_32B_CONFIG)
        per_token = kv_bytes_per_token(arch)
        self.assertEqual(kv_cache_bytes(arch, 32768), per_token * 32768)

    def test_context_bounds(self):
        arch = extract_architecture(QWEN3_32B_CONFIG)
        with self.assertRaises(ValueError):
            kv_cache_bytes(arch, 8)
        with self.assertRaises(ValueError):
            kv_cache_bytes(arch, 2 ** 30)

    def test_max_context_respects_budget(self):
        arch = extract_architecture(QWEN3_32B_CONFIG)
        weights = 20e9
        budget = 25e9
        maximum = max_context_tokens(arch, weights, budget)
        per_token = kv_bytes_per_token(arch)
        self.assertEqual(maximum, min(int(5e9 // per_token), 40960))

    def test_max_context_zero_when_weights_exceed_budget(self):
        arch = extract_architecture(QWEN3_32B_CONFIG)
        self.assertEqual(max_context_tokens(arch, 30e9, 25e9), 0)

    def test_max_context_unknown_without_arch(self):
        self.assertIsNone(max_context_tokens(None, 1e9, 2e9))

    def test_fit_keeps_dense_gqa_kv_bytes(self):
        arch = extract_architecture(QWEN3_32B_CONFIG)
        fitted = fit(arch, 20e9, 25e9, 32768)
        expected = 2 * 64 * 8 * 80 * 2 * 32768
        self.assertEqual(fitted["kv_bytes"], expected)
        self.assertEqual(fitted["reserve_bytes"], expected)
        self.assertEqual(fitted["max_context_tokens"], max_context_tokens(arch, 20e9, 25e9))

    def test_fit_reserves_kv_bytes_at_requested_dtype(self):
        arch = extract_architecture(dict(num_hidden_layers=1, num_key_value_heads=1, head_dim=1))
        fitted = fit(arch, weight_bytes=0, budget_bytes=2048, context_tokens=1024, dtype_bytes=1)
        self.assertEqual(fitted["kv_bytes"], 2048)
        self.assertEqual(fitted["reserve_bytes"], 2048)
        self.assertEqual(fitted["max_context_tokens"], 1024)

    def test_hybrid_discovery_kv_gb_uses_attention_layers(self):
        from mlx_agent.discovery import _kv_estimate
        config = dict(QWEN3_32B_CONFIG, num_hidden_layers=8, full_attention_interval=4,
                      layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 2,
                      linear_num_key_heads=2, linear_key_head_dim=64, linear_num_value_heads=4,
                      linear_value_head_dim=128, linear_conv_kernel_dim=4)
        hybrid = extract_architecture(config)
        dense = extract_architecture(dict(QWEN3_32B_CONFIG, num_hidden_layers=8))
        context = 32768
        hybrid_block = _kv_estimate(hybrid, 1e9, 8e9, context)
        dense_kv_gb = round(kv_cache_bytes(dense, context) / 1e9, 1)
        self.assertEqual(hybrid["attention_layers"], 2)
        self.assertLess(hybrid_block["kv_gb"], dense_kv_gb)
        self.assertEqual(hybrid_block["kv_gb"], round(kv_cache_bytes(hybrid, context) / 1e9, 1))
        self.assertEqual(fit(hybrid, 1e9, 8e9, context)["reserve_bytes"], context_reserve_bytes(hybrid, context))


if __name__ == "__main__":
    unittest.main()
