"""Bounded KV-cache arithmetic for context-aware memory fit."""

from __future__ import annotations


_MAX_INT = 2 ** 63 - 1
MAX_ARCH_VALUE = 1000000
DEFAULT_DTYPE_BYTES = 2
CONTEXT_MIN, CONTEXT_MAX = 1024, 1048576
_NEMOTRON_BLOCKS = {
    "full_attention": "*", "attention": "*", "linear_attention": "M", "mamba": "M",
    "conv": "M", "moe": "E", "mlp": "-",
}


def _nemotron_layout(config, layers):
    pattern = config.get("hybrid_override_pattern")
    if pattern is None:
        blocks = config.get("layers_block_type") or config.get("layer_types")
        if not isinstance(blocks, list) or len(blocks) != layers or not all(isinstance(b, str) for b in blocks):
            return None
        pattern = [_NEMOTRON_BLOCKS.get(block) for block in blocks]
    if (not isinstance(pattern, (list, str)) or len(pattern) != layers or "*" not in pattern
            or any(block not in ("*", "M", "E", "-") for block in pattern)):
        return None
    return pattern.count("*"), pattern.count("M")


def extract_architecture(config):
    """Return bounded architecture facts from a Hugging Face config object."""
    if not isinstance(config, dict):
        return None

    def _positive_int(key, limit=MAX_ARCH_VALUE):
        value = config.get(key)
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or not 0 < value <= limit
        ):
            return None
        return value

    layers = _positive_int("num_hidden_layers")
    attention_heads = _positive_int("num_attention_heads")
    kv_heads = _positive_int("num_key_value_heads") if "num_key_value_heads" in config else attention_heads
    head_dim = _positive_int("head_dim")
    if head_dim is None:
        hidden_size = _positive_int("hidden_size")
        if hidden_size is not None and attention_heads:
            if hidden_size % attention_heads != 0:
                return None
            head_dim = hidden_size // attention_heads
    if layers is None or kv_heads is None or head_dim is None:
        return None
    architecture = {
        "layers": layers,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "max_position_embeddings": _positive_int("max_position_embeddings", _MAX_INT),
    }
    hybrid = _hybrid_attention_layers(config, layers)
    if config.get("model_type") == "nemotron_h":
        layout = _nemotron_layout(config, layers)
        if layout is None:
            return None
        attention, recurrent = layout
        architecture.update(attention_layers=attention, recurrent_layers=recurrent)
        if recurrent:
            # One sequence retains the SSM state plus the last K-1 convolution
            # inputs per Mamba block. Reserve four bytes per element for both.
            heads, width, state, groups, kernel = (_positive_int(key) for key in
                ("mamba_num_heads", "mamba_head_dim", "ssm_state_size", "n_groups", "conv_kernel"))
            fixed = None
            if heads and width and state and groups and kernel and heads % groups == 0:
                inner = heads * width
                fixed = min(recurrent * 4 * (inner * state + (kernel - 1) * (inner + 2 * groups * state)), _MAX_INT)
            architecture["recurrent_reserve_bytes"] = fixed
    elif config.get("hybrid_override_pattern") is not None:
        return None
    elif hybrid is not None:
        attention, recurrent = hybrid
        architecture.update(attention_layers=attention, recurrent_layers=recurrent)
        if recurrent:
            key_heads, key_width, value_heads, value_width, kernel = (_positive_int(key) for key in (
                "linear_num_key_heads", "linear_key_head_dim", "linear_num_value_heads",
                "linear_value_head_dim", "linear_conv_kernel_dim",
            ))
            fixed = None
            if key_heads and key_width and value_heads and value_width and kernel and value_heads % key_heads == 0:
                # Reserve four bytes per element for gated-delta state and the last K-1 convolution inputs.
                value_dim = value_heads * value_width
                state = value_dim * key_width
                convolution = (kernel - 1) * (2 * key_heads * key_width + value_dim)
                fixed = min(recurrent * 4 * (state + convolution), _MAX_INT)
            architecture["recurrent_reserve_bytes"] = fixed
    return architecture


def _hybrid_attention_layers(config, layers):
    """Count layers that keep a growing attention cache in Qwen-style hybrids."""
    types = config.get("layer_types")
    if isinstance(types, list) and len(types) == layers and all(isinstance(item, str) for item in types):
        if set(types) <= {"full_attention", "linear_attention", "attention"}:
            attention = sum(item in ("full_attention", "attention") for item in types)
            return attention, layers - attention
    interval = config.get("full_attention_interval")
    if isinstance(interval, int) and not isinstance(interval, bool) and 0 < interval <= layers:
        attention = layers // interval
        return attention, layers - attention
    return None


def kv_bytes_per_token(architecture, dtype_bytes=DEFAULT_DTYPE_BYTES):
    if not isinstance(architecture, dict):
        return None
    layers = architecture.get("attention_layers", architecture.get("layers"))
    kv_heads = architecture.get("kv_heads")
    head_dim = architecture.get("head_dim")
    if not all(type(value) is int and value > 0 for value in (layers, kv_heads, head_dim, dtype_bytes)):
        return None
    return min(2 * layers * kv_heads * head_dim * dtype_bytes, _MAX_INT)


def kv_cache_bytes(architecture, context_tokens, dtype_bytes=DEFAULT_DTYPE_BYTES):
    per_token = kv_bytes_per_token(architecture, dtype_bytes)
    if per_token is None:
        return None
    if not isinstance(context_tokens, int) or isinstance(context_tokens, bool):
        raise TypeError("context_tokens must be an integer")
    if not CONTEXT_MIN <= context_tokens <= CONTEXT_MAX:
        raise ValueError(
            "context_tokens must be between {0} and {1}".format(CONTEXT_MIN, CONTEXT_MAX)
        )
    return min(per_token * context_tokens, _MAX_INT)


def context_reserve_bytes(architecture, context_tokens, dtype_bytes=DEFAULT_DTYPE_BYTES):
    attention = kv_cache_bytes(architecture, context_tokens, dtype_bytes)
    if attention is None:
        return None
    fixed = architecture.get("recurrent_reserve_bytes", 0)
    return None if fixed is None else min(attention + fixed, _MAX_INT)


def fit(architecture, weight_bytes=None, budget_bytes=None, context_tokens=None, dtype_bytes=DEFAULT_DTYPE_BYTES):
    """Shared scout and reservation context fit. Dense KV bytes stay attention-only."""
    known = isinstance(architecture, dict) and kv_bytes_per_token(architecture, dtype_bytes) is not None
    kv_bytes = None
    reserve_bytes = None
    maximum = None
    if known:
        maximum = max_context_tokens(architecture, weight_bytes, budget_bytes, dtype_bytes)
        if context_tokens is not None:
            kv_bytes = kv_cache_bytes(architecture, context_tokens, dtype_bytes)
            reserve_bytes = context_reserve_bytes(architecture, context_tokens, dtype_bytes)
    return {
        "kv_bytes": kv_bytes,
        "reserve_bytes": reserve_bytes,
        "max_context_tokens": maximum,
        "dtype_bytes": dtype_bytes,
    }


def max_context_tokens(architecture, weight_bytes, budget_bytes, dtype_bytes=DEFAULT_DTYPE_BYTES):
    """Largest context whose weights + KV fit the budget; None when unknown."""
    per_token = kv_bytes_per_token(architecture, dtype_bytes)
    if per_token is None:
        return None
    if not isinstance(weight_bytes, (int, float)) or not isinstance(budget_bytes, (int, float)):
        return None
    if weight_bytes < 0 or budget_bytes <= 0:
        return None
    fixed = architecture.get("recurrent_reserve_bytes", 0)
    if fixed is None:
        return None
    headroom = budget_bytes - weight_bytes - fixed
    if headroom <= 0:
        return 0
    maximum = int(headroom // per_token)
    cap = architecture.get("max_position_embeddings")
    if isinstance(cap, int) and cap > 0:
        maximum = min(maximum, cap)
    return min(maximum, CONTEXT_MAX)
