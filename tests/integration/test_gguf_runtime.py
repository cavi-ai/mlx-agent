"""Exercise the pinned GGUF stack with a synthetic Llama checkpoint."""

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
                     and all(importlib.util.find_spec(name) for name in ("gguf", "mlx_lm", "torch", "transformers")),
                     "requires the Apple Silicon runtime requirements")
class GGUFConversionRuntimeTests(unittest.TestCase):
    def test_llama_conversion_preserves_rope_theta(self):
        from mlx_lm.models.llama import ModelArgs

        with TemporaryDirectory() as raw:
            root = Path(raw)
            source = root / "tiny.gguf"
            output = root / "mlx"
            self.write_tiny_llama(source)
            environment = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
            environment["PATH"] = str(Path(sys.executable).parent) + os.pathsep + environment.get("PATH", "")

            result = subprocess.run(
                [sys.executable, gguf_runner.__file__, "--gguf", str(source), "--out", str(output), "--q-bits", "32"],
                env=environment, capture_output=True, text=True, timeout=120,
            )

            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            config = json.loads((output / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(ModelArgs.from_dict(config).rope_theta, 500000.0)
            self.assertNotIn("quantization_config", config)
            self.assertTrue((output / gguf_runner.PROVENANCE_NAME).is_file())
            self.assertTrue(any(output.glob("*.safetensors")))

    @staticmethod
    def write_tiny_llama(path):
        import gguf
        import numpy as np

        writer = gguf.GGUFWriter(path, "llama")
        hidden = 64
        intermediate = 128
        tokens = ["<unk>", "<s>", "</s>", "▁", "a", "b", "c", "d"]
        writer.add_name("tiny-llama")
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
            "blk.0.ffn_gate.weight": (intermediate, hidden),
            "blk.0.ffn_up.weight": (intermediate, hidden),
            "blk.0.ffn_down.weight": (hidden, intermediate),
        }
        for name, shape in shapes.items():
            weights = np.ones(shape, dtype=np.float32)
            if len(shape) == 2:
                quantization = gguf.GGMLQuantizationType.Q8_0
                writer.add_tensor(name, gguf.quantize(weights, quantization), raw_dtype=quantization)
            else:
                writer.add_tensor(name, weights)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
