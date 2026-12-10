"""Frame-local causal prefix reuse for the pinned MiniMax music backend."""

import mlx.core as mx
import mlx.nn as nn


class _DepthCache(nn.Module):
    """Append one codebook position; reset for the next frame's two-position prefix."""

    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder
        object.__setattr__(self, "_prefix", None)

    @property
    def projection(self):
        return self.decoder.projection

    @property
    def audio_embeddings(self):
        return self.decoder.audio_embeddings

    @property
    def audio_heads(self):
        return self.decoder.audio_heads

    @staticmethod
    def _allocate(template, shape):
        if hasattr(mx, "zeros"):
            return mx.zeros(shape, dtype=template.dtype)
        seed = template.reshape(-1)[:1].reshape((1,) * len(shape))
        return mx.zeros_like(mx.broadcast_to(seed, shape))

    def _capacity(self, length):
        pos_weight = getattr(self.decoder.pos_embedding, "weight", None)
        base = int(pos_weight.shape[0]) if pos_weight is not None else 16
        return max(base, length)

    def __call__(self, embeddings):
        batch, length, width = embeddings.shape
        previous = self._prefix
        reset = (length == 2 or previous is None or length != previous[0] + 1
                 or batch != previous[1] or embeddings.dtype != previous[2] or length > previous[5])
        if reset:
            offset = 0
            capacity = self._capacity(length)
            reuse_kv = (previous is not None and batch == previous[1]
                        and embeddings.dtype == previous[2] and capacity <= previous[5])
            if reuse_kv:
                capacity = previous[5]
                past = previous[3]
            else:
                past = [None] * len(self.decoder.layers)
            outputs = None
        else:
            offset, past, outputs, capacity = previous[0], previous[3], previous[4], previous[5]
        hidden = embeddings[:, offset:] + self.decoder.pos_embedding(mx.arange(offset, length))
        keys_values = []
        for layer, cached in zip(self.decoder.layers, past):
            normalized = layer.input_layernorm(hidden)
            attention = layer.attn
            heads, dim, count = attention.heads, attention.head_dim, hidden.shape[1]
            q_new, k_new, v_new = (project(normalized).reshape(batch, count, heads, dim).transpose(0, 2, 1, 3)
                                   for project in (attention.to_q, attention.to_k, attention.to_v))
            if cached is None:
                q_buf = self._allocate(q_new, (batch, heads, capacity, dim))
                k_buf = self._allocate(k_new, (batch, heads, capacity, dim))
                v_buf = self._allocate(v_new, (batch, heads, capacity, dim))
            else:
                q_buf, k_buf, v_buf = cached
            q_buf[:, :, offset:length, :] = q_new
            k_buf[:, :, offset:length, :] = k_new
            v_buf[:, :, offset:length, :] = v_new
            keys_values.append((q_buf, k_buf, v_buf))
            # Preserve prefix-shaped attention: its GPU rounding is closer to the
            # original than single-query SDPA. Projections/FFN only visit new rows.
            attended = mx.fast.scaled_dot_product_attention(
                q_buf[:, :, :length, :], k_buf[:, :, :length, :], v_buf[:, :, :length, :],
                scale=dim ** -0.5, mask="causal",
            )
            attended = attended[:, :, -count:]
            hidden = hidden + attention.to_out(attended.transpose(0, 2, 1, 3).reshape(batch, count, -1))
            normalized = layer.post_attention_layernorm(hidden)
            hidden = hidden + layer.down_proj(nn.silu(layer.gate_proj(normalized)) * layer.up_proj(normalized))
        hidden = self.decoder.norm(hidden)
        if outputs is None:
            outputs = self._allocate(hidden, (batch, capacity, width))
        outputs[:, offset:length, :] = hidden
        object.__setattr__(self, "_prefix", (length, batch, embeddings.dtype, keys_values, outputs, capacity))
        return outputs[:, :length, :]


def configure_depth_cache(model):
    """Wrap a supported decoder once; never change installed backend code or weights."""
    if model.model_type != "minimax_music3":
        return False
    decoder = model.rvq_depth_decoder
    if isinstance(decoder, _DepthCache):
        return True
    from mlx_audio.music.models.minimax_music3.depth import RVQDepthDecoder
    if type(decoder) is not RVQDepthDecoder:
        return False
    model.rvq_depth_decoder = _DepthCache(decoder)
    return True
