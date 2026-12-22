"""Exercise the pinned GGUF stack with synthetic dense and MoE checkpoints."""

import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from mlx_agent import gguf_runner


@unittest.skipUnless(sys.platform == "darwin" and platform.machine() == "arm64"
                     and all(importlib.util.find_spec(name) for name in (*gguf_runner.REQUIRED_MODULES, "mlx_lm")),
                     "requires the Apple Silicon runtime requirements")
class GGUFConversionRuntimeTests(unittest.TestCase):
    def test_llama_conversion_preserves_rope_theta(self):
        from mlx_lm.models.llama import ModelArgs

        output = self.convert("llama")
        config = json.loads((output / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(ModelArgs.from_dict(config).rope_theta, 500000.0)
        self.assertNotIn("quantization_config", config)
        self.assertTrue((output / gguf_runner.PROVENANCE_NAME).is_file())
        self.assertTrue(any(output.glob("*.safetensors")))

    def test_qwen3_moe_conversion_preserves_expert_weights(self):
        import mlx.core as mx

        output = self.convert("qwen3moe")
        weights = mx.load(str(output / "model.safetensors"))
        experts = "model.layers.0.mlp.switch_mlp"
        for projection, shape in (("gate", (2, 768, 64)), ("up", (2, 768, 64)), ("down", (2, 64, 768))):
            self.assertEqual(weights[f"{experts}.{projection}_proj.weight"].shape, shape)

    def convert(self, architecture):
        root = Path(self.enterContext(TemporaryDirectory()))
        source = root / "tiny.gguf"
        output = root / "mlx"
        self.write_tiny_gguf(source, architecture)
        environment = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        environment["PATH"] = str(Path(sys.executable).parent) + os.pathsep + environment.get("PATH", "")

        result = subprocess.run(
            [sys.executable, gguf_runner.__file__, "--gguf", str(source), "--out", str(output), "--q-bits", "32"],
            env=environment, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return output

    @staticmethod
    def write_tiny_gguf(path, architecture):
        import gguf
        import numpy as np

        writer = gguf.GGUFWriter(path, architecture)
        hidden = 64
        intermediate = 768 if architecture == "qwen3moe" else 128
        tokens = ["<unk>", "<s>", "</s>", "▁", "a", "b", "c", "d"]
        writer.add_name(f"tiny-{architecture}")
        writer.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0)
        writer.add_context_length(128)
        writer.add_embedding_length(hidden)
        writer.add_block_count(1)
        writer.add_feed_forward_length(intermediate)
        writer.add_head_count(4)
        writer.add_head_count_kv(4)
        writer.add_layer_norm_rms_eps(1e-5)
        writer.add_rope_freq_base(500000.0)
        writer.add_tokenizer_model("llama")
        writer.add_token_list(tokens)
        writer.add_token_types([2, 3, 3, 1, 1, 1, 1, 1])
        writer.add_token_scores([0.0] * len(tokens))
        writer.add_bos_token_id(1)
        writer.add_eos_token_id(2)

        shapes = {
            "token_embd.weight": (len(tokens), hidden),
            "output.weight": (len(tokens), hidden),
            "output_norm.weight": (hidden,),
            "blk.0.attn_norm.weight": (hidden,),
            "blk.0.attn_q.weight": (hidden, hidden),
            "blk.0.attn_k.weight": (hidden, hidden),
            "blk.0.attn_v.weight": (hidden, hidden),
            "blk.0.attn_output.weight": (hidden, hidden),
            "blk.0.ffn_norm.weight": (hidden,),
        }
        if architecture == "qwen3moe":
            writer.add_expert_count(2)
            writer.add_expert_used_count(1)
            writer.add_expert_feed_forward_length(intermediate)
            writer.add_key_length(16)
            writer.add_value_length(16)
            shapes.update({
                "blk.0.attn_q_norm.weight": (16,),
                "blk.0.attn_k_norm.weight": (16,),
                "blk.0.ffn_gate_inp.weight": (2, hidden),
                "blk.0.ffn_gate_exps.weight": (2, intermediate, hidden),
                "blk.0.ffn_up_exps.weight": (2, intermediate, hidden),
                "blk.0.ffn_down_exps.weight": (2, hidden, intermediate),
            })
        else:
            shapes.update({
                "blk.0.ffn_gate.weight": (intermediate, hidden),
                "blk.0.ffn_up.weight": (intermediate, hidden),
                "blk.0.ffn_down.weight": (hidden, intermediate),
            })
        for name, shape in shapes.items():
            weights = np.ones(shape, dtype=np.float32)
            if len(shape) >= 2:
                quantization = gguf.GGMLQuantizationType.Q8_0
                writer.add_tensor(name, gguf.quantize(weights, quantization), raw_dtype=quantization)
            else:
                writer.add_tensor(name, weights)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
