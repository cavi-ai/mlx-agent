"""TRELLIS.2 flow transformers (sparse structure and structured latent) and the guidance-interval Euler sampler."""

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np

FREQUENCY_SIZE = 256
SIGMA_MIN = 1e-5
DTYPES = {"float32": mx.float32, "float16": mx.float16, "bfloat16": mx.bfloat16}


def compute_dtype(config):
    """The dtype a flow's checkpoint config names for its transformer blocks; float32 when it names none."""
    name = config.get("dtype", "float32")
    if name not in DTYPES:
        raise ValueError("TRELLIS.2 flow dtype must be one of " + ", ".join(DTYPES) + ".")
    return DTYPES[name]


def block_values(values, dtype):
    """Floating ``blocks.*`` tensors in ``dtype``, as the reference converts its blocks; packed weights stay packed."""
    return {name: value.astype(dtype) if name.startswith("blocks.") and mx.issubdtype(value.dtype, mx.floating)
            else value for name, value in values.items()}


def timestep_embedding(t, dim=FREQUENCY_SIZE, max_period=10000):
    half = dim // 2
    freqs = mx.exp(-math.log(max_period) * mx.arange(half, dtype=mx.float32) / half)
    args = t[:, None].astype(mx.float32) * freqs[None]
    return mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1)


def rope_tables(positions, head_dim, theta=10000.0):
    """Per-token rotation of (even, odd) channel pairs from integer (x, y, z) positions; unused pairs stay fixed."""
    positions = np.asarray(positions, dtype=np.float32)
    freq_dim = head_dim // 2 // positions.shape[1]
    freqs = 1.0 / theta ** (np.arange(freq_dim, dtype=np.float32) / freq_dim)
    angles = (positions[:, :, None] * freqs[None, None]).reshape(len(positions), -1)
    angles = np.pad(angles, ((0, 0), (0, head_dim // 2 - angles.shape[1])))
    return mx.array(np.cos(angles)), mx.array(np.sin(angles))


def grid_positions(resolution):
    axes = np.arange(resolution)
    return np.stack(np.meshgrid(axes, axes, axes, indexing="ij"), axis=-1).reshape(-1, 3)


def _rotate(x, cos, sin):
    # Rotations, head norms and layer norms run in float32 and return the block dtype, as in the reference.
    pairs = x.astype(mx.float32).reshape(*x.shape[:-1], -1, 2)
    even, odd = pairs[..., 0], pairs[..., 1]
    return mx.stack([even * cos - odd * sin, even * sin + odd * cos], axis=-1).reshape(x.shape).astype(x.dtype)


def _head_norm(x, gamma):
    y = x.astype(mx.float32)
    norm = mx.sqrt(mx.sum(y * y, axis=-1, keepdims=True))
    return (y / mx.maximum(norm, 1e-12) * gamma[:, None, :].astype(mx.float32) * math.sqrt(x.shape[-1])).astype(x.dtype)


def _layer_norm(x, eps=1e-6):
    return mx.fast.layer_norm(x.astype(mx.float32), None, None, eps).astype(x.dtype)


def _cross_keys_values(w, cross, context, heads, head_dim):
    batch = context.shape[0]
    kv = w.linear(cross + ".to_kv", context).reshape(batch, -1, 2, heads, head_dim)
    k, v = (value.squeeze(2).transpose(0, 2, 1, 3) for value in mx.split(kv, 2, axis=2))
    k = _head_norm(k, w[cross + ".k_rms_norm.gamma"])
    return k, v


class _CrossAttentionCache:
    """Cache static DINOv3 cross-attention K/V (with k_rms_norm) for one flow model and conditioning input."""

    def __init__(self, weights, context):
        self.weights, self.context = weights, context
        self.values = {}
        self._typed = {}

    def get(self, w, cross, context, dtype, heads, head_dim):
        if w is not self.weights or context is not self.context:
            raise ValueError("Cross-attention cache belongs to another conditioning input.")
        key = (cross, dtype, heads, head_dim)
        if key not in self.values:
            typed = self._typed.get(dtype)
            if typed is None:
                typed = context.astype(dtype)
                self._typed[dtype] = typed
            k, v = _cross_keys_values(w, cross, typed, heads, head_dim)
            mx.eval(k, v)
            self.values[key] = (k, v)
        return self.values[key]


def _block(w, name, x, mod, context, cos, sin, heads, proj=None, context_cache=None, raw_context=None, dtype=None):
    """One shared-modulation block; with ``proj``, per-token image features add to the cross-attention output."""
    batch, tokens, channels = x.shape
    cross = name + (".cross_attn" if proj is None else ".cross_attn.cross_attn_block")
    head_dim = channels // heads
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mx.split(
        w[name + ".modulation"] + mod, 6, axis=-1)
    h = _layer_norm(x) * (1 + scale_msa[:, None]) + shift_msa[:, None]
    q, k, v = mx.split(w.linear(name + ".self_attn.to_qkv", h).reshape(batch, tokens, 3, heads, head_dim), 3, axis=2)
    q, k, v = (value.squeeze(2).transpose(0, 2, 1, 3) for value in (q, k, v))
    q = _rotate(_head_norm(q, w[name + ".self_attn.q_rms_norm.gamma"]), cos, sin)
    k = _rotate(_head_norm(k, w[name + ".self_attn.k_rms_norm.gamma"]), cos, sin)
    h = mx.fast.scaled_dot_product_attention(q, k, v, scale=head_dim ** -0.5)
    h = w.linear(name + ".self_attn.to_out", h.transpose(0, 2, 1, 3).reshape(batch, tokens, channels))
    x = x + h * gate_msa[:, None]
    h = w.norm(name + ".norm2", x, 1e-6)
    q = w.linear(cross + ".to_q", h).reshape(batch, tokens, heads, head_dim).transpose(0, 2, 1, 3)
    if context_cache is not None:
        k, v = context_cache.get(w, cross, raw_context, dtype, heads, head_dim)
    else:
        k, v = _cross_keys_values(w, cross, context, heads, head_dim)
    q = _head_norm(q, w[cross + ".q_rms_norm.gamma"])
    h = mx.fast.scaled_dot_product_attention(q, k, v, scale=head_dim ** -0.5)
    h = w.linear(cross + ".to_out", h.transpose(0, 2, 1, 3).reshape(batch, tokens, channels))
    if proj is not None:
        h = h + w.linear(name + ".cross_attn.proj_linear", proj)
    x = x + h
    h = _layer_norm(x) * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
    h = w.linear(name + ".mlp.mlp.2", nn.gelu_approx(w.linear(name + ".mlp.mlp.0", h)))
    return x + h * gate_mlp[:, None]


def velocity(w, config, x, t, context, rope, proj=None, context_cache=None):
    """Predicted flow velocity for tokens ``x`` (B, N, in) at timesteps ``t`` (B,) given image tokens ``context``
    and, for projection-conditioned models, image features ``proj`` (B, N, P) aligned with the tokens.
    TRELLIS.2 blocks run in the configured dtype; input, timestep and output layers stay float32."""
    # The Pixal3D loader keeps float32 block weights and quantization scales.
    dtype = mx.float32 if proj is not None else compute_dtype(config)
    cos, sin = rope
    h = w.linear("input_layer", x).astype(dtype)
    mod = w.linear("t_embedder.mlp.0", timestep_embedding(t))
    mod = w.linear("t_embedder.mlp.2", nn.silu(mod))
    mod = w.linear("adaLN_modulation.1", nn.silu(mod)).astype(dtype)
    typed_context = None if context_cache is not None else context.astype(dtype)
    proj = None if proj is None else proj.astype(dtype)
    for index in range(config["num_blocks"]):
        h = _block(w, "blocks.{0}".format(index), h, mod, typed_context, cos, sin, config["num_heads"], proj,
                   context_cache=context_cache, raw_context=context, dtype=dtype)
    return w.linear("out_layer", _layer_norm(h.astype(mx.float32), 1e-5))


def schedule(steps, rescale_t):
    t = np.linspace(1, 0, steps + 1)
    t = rescale_t * t / (1 + (rescale_t - 1) * t)
    return [(float(t[i]), float(t[i + 1])) for i in range(steps)]


def _guided(x_t, t, positive, negative, strength, rescale):
    pred = strength * positive + (1 - strength) * negative
    if rescale <= 0:
        return pred
    scale = SIGMA_MIN + (1 - SIGMA_MIN) * t
    x0_pos = (1 - SIGMA_MIN) * x_t - scale * positive
    x0_cfg = (1 - SIGMA_MIN) * x_t - scale * pred
    ratio = mx.sqrt(mx.var(x0_pos)) / mx.sqrt(mx.var(x0_cfg))
    x0 = rescale * x0_cfg * ratio + (1 - rescale) * x0_cfg
    return ((1 - SIGMA_MIN) * x_t - x0) / scale


def sample(w, config, noise, cond, neg_cond, rope, steps, guidance_strength, guidance_rescale,
           guidance_interval, rescale_t, extra=None, proj=None):
    """Euler integration from t=1 to 0; classifier-free guidance only inside ``guidance_interval``.
    A list ``cond`` conditions step ``i`` on view ``i % len(cond)``, TRELLIS's stochastic multi-image mode.
    The unconditional branch of a projection-conditioned model sees zero projected features."""
    views = list(cond) if isinstance(cond, (list, tuple)) else [cond]
    x = noise
    both_proj = None if proj is None else mx.concatenate([proj, mx.zeros_like(proj)], axis=0)
    guided_caches, unguided_caches = {}, {}
    for index, (t, t_prev) in enumerate(schedule(steps, rescale_t)):
        view_index = index % len(views)
        view = views[view_index]
        guided = guidance_strength != 1 and guidance_interval[0] <= t <= guidance_interval[1]
        if guided_caches and t < guidance_interval[0]:
            guided_caches.clear()
        inputs = x if extra is None else mx.concatenate([x, extra], axis=-1)
        if guided:
            pair = guided_caches.get(view_index)
            if pair is None:
                both_cond = mx.concatenate([view, neg_cond], axis=0)
                pair = (both_cond, _CrossAttentionCache(w, both_cond))
                guided_caches[view_index] = pair
            both_cond, cache = pair
            both = velocity(w, config, mx.concatenate([inputs, inputs], axis=0),
                            mx.array([1000 * t, 1000 * t], dtype=mx.float32),
                            both_cond, rope, both_proj, context_cache=cache)
            v = _guided(x, t, both[:1], both[1:], guidance_strength, guidance_rescale)
        else:
            cache = unguided_caches.get(view_index)
            if cache is None:
                cache = _CrossAttentionCache(w, view)
                unguided_caches[view_index] = cache
            v = velocity(w, config, inputs, mx.array([1000 * t], dtype=mx.float32), view, rope, proj,
                         context_cache=cache)
        x = x - (t - t_prev) * v
        mx.eval(x)
    return x
