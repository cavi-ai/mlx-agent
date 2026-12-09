"""Unit tests for stdlib zero-copy SafeTensors expert index and tier planner."""

from __future__ import annotations

import ast
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

from mlx_agent.ssd_moe_index import (
    MAX_HEADER_BYTES,
    VALID_TIERS,
    ExpertSlice,
    SafeTensorsExpertIndex,
    SsdMoeIndexError,
    SsdMoeTierPlan,
    TensorSlice,
    plan_ssd_moe_budget,
    read_safetensors_header,
    validate_shard_path,
)

QWEN3_VL_SNAPSHOT = os.environ.get("MLX_AGENT_SSD_MOE_TEST_SNAPSHOT", "")


def _write_safetensors(
    path: str,
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]],
    *,
    metadata: dict[str, str] | None = None,
) -> int:
    """Write a valid .safetensors file and return data_base byte offset."""
    header: dict[str, object] = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    offset = 0
    payloads: list[bytes] = []
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
        payloads.append(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for chunk in payloads:
            fh.write(chunk)
    return 8 + len(header_bytes)


def _pread_slice(tslice: TensorSlice) -> bytes:
    fd = os.open(tslice.shard_path, os.O_RDONLY)
    try:
        return os.pread(fd, tslice.nbytes, tslice.file_offset)
    finally:
        os.close(fd)


def _make_synthetic_index(
    *,
    pinned_dense_bytes: int,
    expert_pool_bytes: int,
    num_layers: int = 4,
    num_experts: int = 8,
    num_experts_per_tok: int | None = 2,
) -> SafeTensorsExpertIndex:
    """Construct a deterministic SafeTensorsExpertIndex for pure tier-plan tests."""
    total_slots = num_layers * num_experts
    per_expert = expert_pool_bytes // total_slots if total_slots > 0 else 0
    unpacked: dict[tuple[int, int], dict[str, dict[str, TensorSlice]]] = {}
    layer_counts: dict[int, int] = {}
    layer_ids: dict[int, tuple[int, ...]] = {}
    if expert_pool_bytes > 0 and total_slots > 0:
        for lidx in range(num_layers):
            layer_counts[lidx] = num_experts
            layer_ids[lidx] = tuple(range(num_experts))
            for eid in range(num_experts):
                unpacked[(lidx, eid)] = {
                    "gate_proj": {
                        "weight": TensorSlice(
                            shard_path="/synthetic/shard.safetensors",
                            tensor_name=f"model.layers.{lidx}.mlp.experts.{eid}.gate_proj.weight",
                            dtype="U8",
                            shape=(per_expert,),
                            file_offset=0,
                            nbytes=per_expert,
                            is_packed_slice=False,
                        )
                    }
                }
    return SafeTensorsExpertIndex(
        model_dir="/synthetic/model",
        shard_paths=["/synthetic/shard.safetensors"],
        index_time_ms=0.5,
        total_checkpoint_bytes=pinned_dense_bytes + expert_pool_bytes,
        pinned_dense_bytes=pinned_dense_bytes,
        expert_pool_bytes=expert_pool_bytes,
        layout="unpacked_per_expert" if expert_pool_bytes > 0 else "none",
        num_experts_per_tok=num_experts_per_tok,
        _unpacked_experts=unpacked,
        _layer_expert_counts=layer_counts,
        _unpacked_layer_ids=layer_ids,
    )


class TestStdlibPurity(unittest.TestCase):
    """Verify ssd_moe_index.py imports strictly from Python stdlib."""

    def test_only_stdlib_imports(self) -> None:
        src_path = Path(__file__).resolve().parents[2] / "src" / "mlx_agent" / "ssd_moe_index.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        imported_roots: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_roots.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_roots.add(node.module.split(".")[0])
        allowed = sys.stdlib_module_names | {"__future__"}
        non_stdlib = imported_roots - allowed
        self.assertEqual(non_stdlib, set(), f"Unexpected non-stdlib imports: {non_stdlib}")


class TestPacked3DSlicingAndUnpackedLayouts(unittest.TestCase):
    """Test packed 3D switch_mlp slicing math and unpacked experts.{e}.* parsing."""

    def test_packed_3d_sharded_axis0_slicing_exact_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            num_experts = 4
            # Layer 0 in shard 1 with gate_proj/up_proj/down_proj + dense embed/shared_expert
            w_gate_experts = [bytes([0x10 + e]) * 32 for e in range(num_experts)]  # [4, 2, 4] U32 -> 32B/expert
            s_gate_experts = [bytes([0x20 + e]) * 4 for e in range(num_experts)]   # [4, 2, 1] BF16 -> 4B/expert
            b_gate_experts = [bytes([0x30 + e]) * 4 for e in range(num_experts)]   # [4, 2, 1] BF16 -> 4B/expert
            w_up_experts = [bytes([0x40 + e]) * 32 for e in range(num_experts)]
            w_down_experts = [bytes([0x50 + e]) * 32 for e in range(num_experts)]
            dense_embed = b"\xaa" * 64
            shared_expert = b"\xbb" * 48

            shard1 = os.path.join(tmpdir, "model-00001-of-00002.safetensors")
            _write_safetensors(
                shard1,
                {
                    "model.embed_tokens.weight": ("BF16", (4, 8), dense_embed),
                    "model.layers.0.mlp.shared_expert.gate_proj.weight": ("U32", (3, 4), shared_expert),
                    "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight": (
                        "U32",
                        (num_experts, 2, 4),
                        b"".join(w_gate_experts),
                    ),
                    "language_model.model.layers.0.mlp.switch_mlp.gate_proj.scales": (
                        "BF16",
                        (num_experts, 2, 1),
                        b"".join(s_gate_experts),
                    ),
                    "language_model.model.layers.0.mlp.switch_mlp.gate_proj.biases": (
                        "BF16",
                        (num_experts, 2, 1),
                        b"".join(b_gate_experts),
                    ),
                    "language_model.model.layers.0.mlp.switch_mlp.up_proj.weight": (
                        "U32",
                        (num_experts, 2, 4),
                        b"".join(w_up_experts),
                    ),
                    "language_model.model.layers.0.mlp.switch_mlp.down_proj.weight": (
                        "U32",
                        (num_experts, 2, 4),
                        b"".join(w_down_experts),
                    ),
                },
                metadata={"format": "mlx"},
            )

            # Layer 1 in shard 2 using w1/w2/w3 aliases under block_sparse_moe.experts
            l1_w1 = [bytes([0x60 + e]) * 32 for e in range(num_experts)]
            l1_w2 = [bytes([0x70 + e]) * 32 for e in range(num_experts)]
            l1_w3 = [bytes([0x80 + e]) * 32 for e in range(num_experts)]
            shard2 = os.path.join(tmpdir, "model-00002-of-00002.safetensors")
            _write_safetensors(
                shard2,
                {
                    "model.layers.1.block_sparse_moe.experts.w1.weight": ("U32", (num_experts, 2, 4), b"".join(l1_w1)),
                    "model.layers.1.block_sparse_moe.experts.w2.weight": ("U32", (num_experts, 2, 4), b"".join(l1_w2)),
                    "model.layers.1.block_sparse_moe.experts.w3.weight": ("U32", (num_experts, 2, 4), b"".join(l1_w3)),
                },
            )
            with open(os.path.join(tmpdir, "config.json"), "w", encoding="utf-8") as cf:
                json.dump(
                    {
                        "quantization": {"bits": 4, "group_size": 64, "mode": "affine"},
                        "text_config": {
                            "hidden_size": 2048,
                            "moe_intermediate_size": 768,
                            "num_experts_per_tok": 2,
                        },
                    },
                    cf,
                )

            index = SafeTensorsExpertIndex.from_directory(tmpdir)
            self.assertEqual(index.layout, "packed_3d_switch_mlp")
            self.assertEqual(index.shard_count, 2)
            self.assertEqual(index.num_layers, 2)
            self.assertEqual(index.layer_indices, [0, 1])
            self.assertEqual(index.num_experts_per_layer, 4)
            self.assertEqual(index.total_expert_slots, 8)
            self.assertEqual(index.extra_disk_bytes, 0)
            self.assertEqual(index.pinned_dense_bytes, len(dense_embed) + len(shared_expert))
            self.assertEqual(index.non_expert_bytes, index.pinned_dense_bytes)
            expected_l0_expert = 32 + 4 + 4 + 32 + 32
            expected_l1_expert = 32 + 32 + 32
            self.assertEqual(index.per_expert_bytes, expected_l0_expert)
            self.assertEqual(index.expert_pool_bytes, num_experts * (expected_l0_expert + expected_l1_expert))
            self.assertEqual(index.total_expert_bytes, index.expert_pool_bytes)
            self.assertEqual(index.num_experts_per_tok, 2)
            self.assertEqual(index.hidden_size, 2048)
            self.assertEqual(index.moe_intermediate_size, 768)

            # Verify exact stride arithmetic & pread bytes for every expert in layer 0
            prev_gate_off = None
            for eid in range(num_experts):
                self.assertTrue(index.has_expert(0, eid))
                exp = index.get_expert(0, eid)
                self.assertIsInstance(exp, ExpertSlice)
                self.assertEqual(exp.nbytes, expected_l0_expert)
                self.assertIsNotNone(exp.gate_proj)
                self.assertIsNotNone(exp.up_proj)
                self.assertIsNotNone(exp.down_proj)
                assert exp.gate_proj is not None and exp.up_proj is not None and exp.down_proj is not None
                self.assertTrue(exp.gate_proj.weight.is_packed_slice)
                self.assertEqual(exp.gate_proj.weight.shape, (2, 4))
                if prev_gate_off is not None:
                    self.assertEqual(exp.gate_proj.weight.file_offset - prev_gate_off, 32)
                prev_gate_off = exp.gate_proj.weight.file_offset
                self.assertEqual(_pread_slice(exp.gate_proj.weight), w_gate_experts[eid])
                assert exp.gate_proj.scales is not None and exp.gate_proj.biases is not None
                self.assertEqual(_pread_slice(exp.gate_proj.scales), s_gate_experts[eid])
                self.assertEqual(_pread_slice(exp.gate_proj.biases), b_gate_experts[eid])
                self.assertEqual(_pread_slice(exp.up_proj.weight), w_up_experts[eid])
                self.assertEqual(_pread_slice(exp.down_proj.weight), w_down_experts[eid])
                self.assertEqual(len(exp.iter_slices()), 5)

            # Verify layer 1 w1/w2/w3 alias mapping -> gate_proj/down_proj/up_proj
            exp_l1 = index.get_expert(1, 3)
            assert exp_l1.gate_proj is not None and exp_l1.down_proj is not None and exp_l1.up_proj is not None
            self.assertEqual(_pread_slice(exp_l1.gate_proj.weight), l1_w1[3])
            self.assertEqual(_pread_slice(exp_l1.down_proj.weight), l1_w2[3])
            self.assertEqual(_pread_slice(exp_l1.up_proj.weight), l1_w3[3])

            # Out-of-range expert and unknown layer errors
            self.assertFalse(index.has_expert(0, 4))
            self.assertFalse(index.has_expert(99, 0))
            with self.assertRaises(IndexError):
                index.get_expert(0, 4)
            with self.assertRaises(IndexError):
                index.get_expert(0, -1)
            with self.assertRaises(KeyError):
                index.get_expert(99, 0)

            # Deterministic serialization
            d = exp_l1.to_dict()
            self.assertEqual(d["layer_idx"], 1)
            self.assertEqual(d["expert_id"], 3)
            self.assertEqual(d["nbytes"], expected_l1_expert)

    def test_unpacked_per_expert_layout_and_non_zero_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {
                "model.norm.weight": ("F16", (8,), b"\x01\x02" * 8),
            }
            payload_map: dict[tuple[int, str], bytes] = {}
            for eid in (2, 5):
                for proj, alias in (("gate_proj", "w1"), ("up_proj", "w3"), ("down_proj", "w2")):
                    raw_w = bytes([eid * 10 + len(proj)]) * 24  # [3, 2] U32
                    raw_s = bytes([eid + 1]) * 6                # [3, 1] BF16
                    tensors[f"model.layers.3.feed_forward.experts.{eid}.{alias}.weight"] = ("U32", (3, 2), raw_w)
                    tensors[f"model.layers.3.feed_forward.experts.{eid}.{alias}.scales"] = ("BF16", (3, 1), raw_s)
                    payload_map[(eid, proj)] = raw_w

            shard = os.path.join(tmpdir, "model-00001-of-00001.safetensors")
            _write_safetensors(shard, tensors)

            index = SafeTensorsExpertIndex.from_directory(tmpdir)
            self.assertEqual(index.layout, "unpacked_per_expert")
            self.assertEqual(index.num_layers, 1)
            self.assertEqual(index.layer_indices, [3])
            self.assertEqual(index.expert_ids_for_layer(3), (2, 5))
            self.assertEqual(index.num_experts_per_layer, 2)
            self.assertEqual(index.pinned_dense_bytes, 16)
            self.assertEqual(index.per_expert_bytes, 3 * (24 + 6))
            self.assertEqual(index.expert_pool_bytes, 2 * 3 * (24 + 6))

            exp5 = index.get_expert(3, 5)
            assert exp5.gate_proj is not None and exp5.up_proj is not None and exp5.down_proj is not None
            self.assertFalse(exp5.gate_proj.weight.is_packed_slice)
            self.assertEqual(_pread_slice(exp5.gate_proj.weight), payload_map[(5, "gate_proj")])
            self.assertEqual(_pread_slice(exp5.up_proj.weight), payload_map[(5, "up_proj")])
            self.assertEqual(_pread_slice(exp5.down_proj.weight), payload_map[(5, "down_proj")])

    def test_dense_only_checkpoint_layout_none(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            shard = os.path.join(tmpdir, "model.safetensors")
            _write_safetensors(shard, {"model.embed_tokens.weight": ("F16", (4, 4), b"\x00" * 32)})
            index = SafeTensorsExpertIndex.from_directory(tmpdir)
            self.assertEqual(index.layout, "none")
            self.assertEqual(index.num_layers, 0)
            self.assertEqual(index.expert_pool_bytes, 0)
            self.assertEqual(index.per_expert_bytes, 0)
            self.assertEqual(index.pinned_dense_bytes, 32)


class TestHeaderValidationAndBoundsHardening(unittest.TestCase):
    """Verify header size cap (100 MiB), overflow checks, and corrupt header rejection."""

    def test_truncated_and_empty_header_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            short_file = os.path.join(tmpdir, "short.safetensors")
            with open(short_file, "wb") as fh:
                fh.write(b"1234")
            with self.assertRaises(SsdMoeIndexError):
                read_safetensors_header(short_file)

            zero_hdr = os.path.join(tmpdir, "zero.safetensors")
            with open(zero_hdr, "wb") as fh:
                fh.write(struct.pack("<Q", 0))
            with self.assertRaises(SsdMoeIndexError):
                read_safetensors_header(zero_hdr)

    def test_oversized_header_over_100_mib_rejected(self) -> None:
        self.assertEqual(MAX_HEADER_BYTES, 100 * 1024 * 1024)
        with tempfile.TemporaryDirectory() as tmpdir:
            # Claim header_len = MAX_HEADER_BYTES + 1
            over_cap = os.path.join(tmpdir, "overcap.safetensors")
            with open(over_cap, "wb") as fh:
                fh.write(struct.pack("<Q", MAX_HEADER_BYTES + 1))
                fh.write(b"{}")
            with self.assertRaises(SsdMoeIndexError) as ctx:
                read_safetensors_header(over_cap)
            self.assertIn("exceeds", str(ctx.exception))

            # Claim uint64 max (2**64 - 1) to test overflow safety
            u64_max = os.path.join(tmpdir, "u64max.safetensors")
            with open(u64_max, "wb") as fh:
                fh.write(struct.pack("<Q", (1 << 64) - 1))
                fh.write(b"{}")
            with self.assertRaises(SsdMoeIndexError):
                read_safetensors_header(u64_max)

            # Claim header_len > st_size - 8 even when under 100 MiB
            beyond_eof = os.path.join(tmpdir, "beyondeof.safetensors")
            with open(beyond_eof, "wb") as fh:
                fh.write(struct.pack("<Q", 1024))
                fh.write(b"{}")
            with self.assertRaises(SsdMoeIndexError):
                read_safetensors_header(beyond_eof)

    def test_corrupt_utf8_json_non_object_and_nan_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cases = {
                "bad_utf8.safetensors": b"\xff\xfe\xfd",
                "bad_json.safetensors": b"{not valid json",
                "json_list.safetensors": b"[1, 2, 3]",
                "json_nan.safetensors": b'{"a": NaN}',
            }
            for fn, raw_hdr in cases.items():
                p = os.path.join(tmpdir, fn)
                with open(p, "wb") as fh:
                    fh.write(struct.pack("<Q", len(raw_hdr)))
                    fh.write(raw_hdr)
                with self.assertRaises(SsdMoeIndexError, msg=f"Failed to reject {fn}"):
                    read_safetensors_header(p)

    def test_out_of_bounds_and_overflow_data_offsets_rejected(self) -> None:
        bad_headers = [
            # end_off past st_size
            {"t": {"dtype": "U8", "shape": [16], "data_offsets": [0, 16]}},
            # negative start_off
            {"t": {"dtype": "U8", "shape": [4], "data_offsets": [-4, 0]}},
            # end_off < start_off
            {"t": {"dtype": "U8", "shape": [0], "data_offsets": [4, 2]}},
            # off_t 64-bit signed overflow
            {"t": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1 << 63]}},
            # shape product overflow
            {"t": {"dtype": "U32", "shape": [10**18, 10**18], "data_offsets": [0, 4]}},
            # byte length mismatch vs shape*dtype
            {"t": {"dtype": "U32", "shape": [4], "data_offsets": [0, 4]}},
            # boolean offset rejected
            {"t": {"dtype": "U8", "shape": [1], "data_offsets": [False, True]}},
            # negative shape dimension rejected
            {"t": {"dtype": "U8", "shape": [-1, 4], "data_offsets": [0, 4]}},
        ]
        for idx, hdr in enumerate(bad_headers):
            with tempfile.TemporaryDirectory() as tmpdir:
                shard = os.path.join(tmpdir, f"bad-{idx}.safetensors")
                hdr_bytes = json.dumps(hdr).encode("utf-8")
                with open(shard, "wb") as fh:
                    fh.write(struct.pack("<Q", len(hdr_bytes)))
                    fh.write(hdr_bytes)
                    fh.write(b"\x00" * 8)  # 8 payload bytes total
                with self.assertRaises(SsdMoeIndexError, msg=f"Case {idx} not rejected: {hdr}"):
                    SafeTensorsExpertIndex.from_directory(tmpdir)

    def test_inconsistent_packed_expert_count_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            shard = os.path.join(tmpdir, "mismatch.safetensors")
            _write_safetensors(
                shard,
                {
                    "model.layers.0.mlp.switch_mlp.gate_proj.weight": ("U32", (2, 2, 2), b"\x00" * 32),
                    "model.layers.0.mlp.switch_mlp.up_proj.weight": ("U32", (4, 2, 2), b"\x00" * 64),
                },
            )
            with self.assertRaises(SsdMoeIndexError):
                SafeTensorsExpertIndex.from_directory(tmpdir)

    def test_missing_weight_with_scales_or_biases_rejected_at_index_time(self) -> None:
        cases = {
            "packed_scales_only": {
                "model.layers.0.mlp.switch_mlp.gate_proj.scales": ("BF16", (2, 2, 1), b"\x00" * 8),
            },
            "packed_partial_biases_without_weight": {
                "model.layers.0.mlp.switch_mlp.gate_proj.weight": ("U32", (2, 2, 2), b"\x00" * 32),
                "model.layers.0.mlp.switch_mlp.up_proj.biases": ("BF16", (2, 2, 1), b"\x00" * 8),
            },
            "unpacked_scales_only": {
                "model.layers.0.mlp.experts.0.gate_proj.scales": ("BF16", (2, 1), b"\x00" * 4),
            },
            "unpacked_second_expert_biases_only": {
                "model.layers.0.mlp.experts.0.gate_proj.weight": ("U32", (2, 2), b"\x00" * 16),
                "model.layers.0.mlp.experts.1.gate_proj.biases": ("BF16", (2, 1), b"\x00" * 4),
            },
        }
        for label, tensors in cases.items():
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmpdir:
                shard = os.path.join(tmpdir, "missing_weight.safetensors")
                _write_safetensors(shard, tensors)
                with self.assertRaises(SsdMoeIndexError) as ctx:
                    SafeTensorsExpertIndex.from_directory(tmpdir)
                self.assertIn("Missing weight tensor", str(ctx.exception))

    def test_mixed_packed_and_unpacked_on_same_layer_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            shard = os.path.join(tmpdir, "mixed_same_layer.safetensors")
            _write_safetensors(
                shard,
                {
                    "model.layers.0.mlp.switch_mlp.gate_proj.weight": ("U32", (2, 2, 2), b"\x00" * 32),
                    "model.layers.0.mlp.experts.0.up_proj.weight": ("U32", (2, 2), b"\x01" * 16),
                    "model.layers.0.mlp.experts.1.up_proj.weight": ("U32", (2, 2), b"\x02" * 16),
                    "model.layers.0.mlp.experts.2.up_proj.weight": ("U32", (2, 2), b"\x03" * 16),
                },
            )
            with self.assertRaises(SsdMoeIndexError) as ctx:
                SafeTensorsExpertIndex.from_directory(tmpdir)
            self.assertIn("same layer", str(ctx.exception))

    def test_mixed_packed_and_unpacked_on_distinct_layers_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            shard = os.path.join(tmpdir, "mixed_distinct_layers.safetensors")
            _write_safetensors(
                shard,
                {
                    "model.layers.0.mlp.switch_mlp.gate_proj.weight": ("U32", (2, 2, 2), b"\x00" * 32),
                    "model.layers.1.mlp.experts.0.gate_proj.weight": ("U32", (2, 2), b"\x01" * 16),
                    "model.layers.1.mlp.experts.1.gate_proj.weight": ("U32", (2, 2), b"\x02" * 16),
                    "model.layers.1.mlp.experts.2.gate_proj.weight": ("U32", (2, 2), b"\x03" * 16),
                },
            )
            index = SafeTensorsExpertIndex.from_directory(tmpdir)
            self.assertEqual(index.layout, "mixed")
            self.assertEqual(index.expert_ids_for_layer(0), (0, 1))
            self.assertEqual(index.expert_ids_for_layer(1), (0, 1, 2))
            self.assertEqual(index.total_expert_slots, 5)
            self.assertEqual(index.get_expert(0, 1).nbytes, 16)
            self.assertEqual(index.get_expert(1, 2).nbytes, 16)

    def test_to_dict_gb_fields_use_binary_gib(self) -> None:
        gib = 1024 ** 3
        idx = _make_synthetic_index(
            pinned_dense_bytes=2 * gib,
            expert_pool_bytes=20 * gib,
            num_layers=2,
            num_experts=4,
        )
        summary = idx.to_dict()
        self.assertEqual(summary["pinned_dense_gb"], 2.0)
        self.assertEqual(summary["expert_pool_gb"], 20.0)
        self.assertEqual(summary["total_checkpoint_gb"], 22.0)


class TestPathSecurityAndHfCacheConfinement(unittest.TestCase):
    """Verify lstat regular-file/FIFO/symlink checks and HF snapshots/ -> blobs/ confinement."""

    def test_symlink_rejected_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            real_shard = os.path.join(tmpdir, "real.bin")
            _write_safetensors(real_shard, {"a": ("U8", (4,), b"1234")})
            link_shard = os.path.join(tmpdir, "model-00001-of-00001.safetensors")
            os.symlink(real_shard, link_shard)

            with self.assertRaises(SsdMoeIndexError):
                SafeTensorsExpertIndex.from_directory(tmpdir)
            with self.assertRaises(SsdMoeIndexError):
                SafeTensorsExpertIndex.from_directory(tmpdir, allow_symlinks=False)

    def test_non_regular_files_fifo_and_dir_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_dir = os.path.join(tmpdir, "dir.safetensors")
            os.mkdir(fake_dir)
            with self.assertRaises(SsdMoeIndexError):
                validate_shard_path(fake_dir)

            fifo_path = os.path.join(tmpdir, "pipe.safetensors")
            os.mkfifo(fifo_path)
            with self.assertRaises(SsdMoeIndexError):
                validate_shard_path(fifo_path)
            with self.assertRaises(SsdMoeIndexError):
                SafeTensorsExpertIndex.from_directory(tmpdir, shard_files=["pipe.safetensors"])

    def test_relative_traversal_and_symlink_escape_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as outside_dir, tempfile.TemporaryDirectory() as model_dir:
            outside_shard = os.path.join(outside_dir, "outside.safetensors")
            _write_safetensors(outside_shard, {"a": ("U8", (4,), b"abcd")})

            # Relative traversal via shard_files
            rel_escape = os.path.relpath(outside_shard, model_dir)
            with self.assertRaises(SsdMoeIndexError):
                SafeTensorsExpertIndex.from_directory(model_dir, shard_files=[rel_escape])

            # Symlink escape rejected even with allow_symlinks=True
            escaped_link = os.path.join(model_dir, "model-00001-of-00001.safetensors")
            os.symlink(outside_shard, escaped_link)
            with self.assertRaises(SsdMoeIndexError):
                SafeTensorsExpertIndex.from_directory(
                    model_dir, allow_symlinks=True, allowed_root=model_dir
                )

    def test_hf_cache_snapshots_to_blobs_accepted_and_outside_blobs_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as root_tmp, tempfile.TemporaryDirectory() as outside_tmp:
            hf_repo = os.path.join(root_tmp, "models--org--demo-moe")
            blobs_dir = os.path.join(hf_repo, "blobs")
            snap_dir = os.path.join(hf_repo, "snapshots", "rev1")
            other_snap = os.path.join(hf_repo, "snapshots", "rev2")
            refs_dir = os.path.join(hf_repo, "refs")
            for d in (blobs_dir, snap_dir, other_snap, refs_dir):
                os.makedirs(d)

            # Valid blob target + config blob
            blob_shard = os.path.join(blobs_dir, "sha256-shard-001")
            e0_raw = b"\x11" * 16
            e1_raw = b"\x22" * 16
            _write_safetensors(
                blob_shard,
                {"model.layers.0.mlp.switch_mlp.gate_proj.weight": ("U32", (2, 2, 2), e0_raw + e1_raw)},
            )
            blob_cfg = os.path.join(blobs_dir, "sha256-cfg")
            with open(blob_cfg, "w", encoding="utf-8") as cf:
                json.dump({"num_experts_per_tok": 2}, cf)

            snap_shard = os.path.join(snap_dir, "model-00001-of-00001.safetensors")
            snap_cfg = os.path.join(snap_dir, "config.json")
            os.symlink("../../blobs/sha256-shard-001", snap_shard)
            os.symlink("../../blobs/sha256-cfg", snap_cfg)

            # Rejected by default (allow_hf_cache_symlinks=False)
            with self.assertRaises(SsdMoeIndexError):
                SafeTensorsExpertIndex.from_directory(snap_dir)

            # Accepted when allow_hf_cache_symlinks=True
            index = SafeTensorsExpertIndex.from_directory(snap_dir, allow_hf_cache_symlinks=True)
            self.assertEqual(index.layout, "packed_3d_switch_mlp")
            self.assertEqual(index.num_experts_per_tok, 2)
            self.assertEqual(index.shard_paths, [os.path.realpath(blob_shard)])
            exp1 = index.get_expert(0, 1)
            assert exp1.gate_proj is not None
            self.assertEqual(_pread_slice(exp1.gate_proj.weight), e1_raw)

            # 1. Symlink to sibling refs/ (inside hf_repo, OUTSIDE blobs/) -> REJECTED
            refs_shard = os.path.join(refs_dir, "not_a_blob.safetensors")
            _write_safetensors(refs_shard, {"a": ("U8", (4,), b"1234")})
            bad_refs_link = os.path.join(snap_dir, "bad_refs.safetensors")
            os.symlink("../../refs/not_a_blob.safetensors", bad_refs_link)
            with self.assertRaises(SsdMoeIndexError):
                validate_shard_path(bad_refs_link, allow_hf_cache_symlinks=True, model_dir=snap_dir)

            # 2. Symlink to sibling snapshot rev2/ (OUTSIDE blobs/) -> REJECTED
            other_rev_shard = os.path.join(other_snap, "sibling.safetensors")
            _write_safetensors(other_rev_shard, {"a": ("U8", (4,), b"1234")})
            bad_sib_link = os.path.join(snap_dir, "bad_sib.safetensors")
            os.symlink("../rev2/sibling.safetensors", bad_sib_link)
            with self.assertRaises(SsdMoeIndexError):
                validate_shard_path(bad_sib_link, allow_hf_cache_symlinks=True, model_dir=snap_dir)

            # 3. Symlink directly outside hf_repo -> REJECTED
            outside_shard = os.path.join(outside_tmp, "secret.safetensors")
            _write_safetensors(outside_shard, {"a": ("U8", (4,), b"1234")})
            bad_out_link = os.path.join(snap_dir, "bad_out.safetensors")
            os.symlink(outside_shard, bad_out_link)
            with self.assertRaises(SsdMoeIndexError):
                validate_shard_path(bad_out_link, allow_hf_cache_symlinks=True, model_dir=snap_dir)

            # 4. Two-hop symlink chain through blobs/ escaping outside -> REJECTED
            blob_escape = os.path.join(blobs_dir, "sha256-chain-escape")
            os.symlink(outside_shard, blob_escape)
            bad_chain_link = os.path.join(snap_dir, "bad_chain.safetensors")
            os.symlink("../../blobs/sha256-chain-escape", bad_chain_link)
            with self.assertRaises(SsdMoeIndexError):
                validate_shard_path(bad_chain_link, allow_hf_cache_symlinks=True, model_dir=snap_dir)

            # 5. Symlink to FIFO inside blobs/ -> REJECTED
            blob_fifo = os.path.join(blobs_dir, "sha256-fifo")
            os.mkfifo(blob_fifo)
            bad_fifo_link = os.path.join(snap_dir, "bad_fifo.safetensors")
            os.symlink("../../blobs/sha256-fifo", bad_fifo_link)
            with self.assertRaises(SsdMoeIndexError):
                validate_shard_path(bad_fifo_link, allow_hf_cache_symlinks=True, model_dir=snap_dir)

    def test_hf_cache_symlinked_blobs_dir_and_non_snapshot_dir_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as root_tmp, tempfile.TemporaryDirectory() as outside_tmp:
            # Case A: blobs/ itself is a symlink pointing outside
            hf_repo = os.path.join(root_tmp, "models--org--evil")
            snap_dir = os.path.join(hf_repo, "snapshots", "rev1")
            os.makedirs(snap_dir)
            outside_blob = os.path.join(outside_tmp, "blob1")
            _write_safetensors(outside_blob, {"a": ("U8", (4,), b"1234")})
            os.symlink(outside_tmp, os.path.join(hf_repo, "blobs"))
            link = os.path.join(snap_dir, "model.safetensors")
            os.symlink("../../blobs/blob1", link)
            with self.assertRaises(SsdMoeIndexError):
                SafeTensorsExpertIndex.from_directory(snap_dir, allow_hf_cache_symlinks=True)

            # Case B: non-snapshots directory cannot use allow_hf_cache_symlinks
            plain_repo = os.path.join(root_tmp, "plain")
            plain_model = os.path.join(plain_repo, "not_snapshots", "rev1")
            plain_blobs = os.path.join(plain_repo, "blobs")
            os.makedirs(plain_model)
            os.makedirs(plain_blobs)
            p_blob = os.path.join(plain_blobs, "b1")
            _write_safetensors(p_blob, {"a": ("U8", (4,), b"1234")})
            p_link = os.path.join(plain_model, "model.safetensors")
            os.symlink("../../blobs/b1", p_link)
            with self.assertRaises(SsdMoeIndexError):
                SafeTensorsExpertIndex.from_directory(plain_model, allow_hf_cache_symlinks=True)

    def test_missing_and_empty_directories_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(SsdMoeIndexError):
                SafeTensorsExpertIndex.from_directory(os.path.join(tmpdir, "does-not-exist"))
            with self.assertRaises(SsdMoeIndexError):
                SafeTensorsExpertIndex.from_directory(tmpdir)
            with self.assertRaises(SsdMoeIndexError):
                validate_shard_path("bad\x00path")


class TestPlanSsdMoeBudget(unittest.TestCase):
    def test_active_route_must_fit_in_every_layer(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tensors = {}
            for layer, width in ((0, 2), (1, 8)):
                for projection in ("gate_proj", "up_proj", "down_proj"):
                    name = f"model.layers.{layer}.mlp.switch_mlp.{projection}.weight"
                    tensors[name] = ("F16", (2, width, width), bytes(4 * width * width))
            _write_safetensors(os.path.join(tmpdir, "model.safetensors"), tensors)
            Path(tmpdir, "config.json").write_text('{"num_experts_per_tok": 2}', encoding="utf-8")
            index = SafeTensorsExpertIndex.from_directory(tmpdir)

            self.assertEqual(plan_ssd_moe_budget(index, 767, 0, 0).tier, "insufficient_ram")
            self.assertEqual(plan_ssd_moe_budget(index, 768, 0, 0).tier, "interactive_tiered")

    def test_unpacked_active_route_uses_the_largest_experts_in_a_layer(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tensors = {}
            for expert, width in enumerate((2, 8, 6)):
                for projection in ("gate_proj", "up_proj", "down_proj"):
                    name = f"model.layers.0.mlp.experts.{expert}.{projection}.weight"
                    tensors[name] = ("F16", (width, width), bytes(2 * width * width))
            _write_safetensors(os.path.join(tmpdir, "model.safetensors"), tensors)
            Path(tmpdir, "config.json").write_text('{"num_experts_per_tok": 2}', encoding="utf-8")
            index = SafeTensorsExpertIndex.from_directory(tmpdir)

            self.assertEqual(plan_ssd_moe_budget(index, 599, 0, 0).tier, "insufficient_ram")
            self.assertEqual(plan_ssd_moe_budget(index, 600, 0, 0).tier, "interactive_tiered")

    """Verify all 4 memory tier classifications and deterministic to_dict()."""

    def test_all_four_budget_tiers(self) -> None:
        gib = 1024 ** 3
        # Model with 16 GiB pinned dense, 368 GiB expert pool (58*256=14848 -> simplified 4*256=1024 slots)
        # 368 GiB / 1024 = 368 MiB/expert; 8 active experts = 2.875 GiB
        idx = _make_synthetic_index(
            pinned_dense_bytes=16 * gib,
            expert_pool_bytes=368 * gib,
            num_layers=4,
            num_experts=256,
            num_experts_per_tok=8,
        )

        # 1. resident: entire expert pool + pinned + reserves fit
        p_res = plan_ssd_moe_budget(
            idx,
            usable_ram_bytes=400 * gib,
            kv_reserve_bytes=4 * gib,
            safety_headroom_bytes=2 * gib,
        )
        self.assertIsInstance(p_res, SsdMoeTierPlan)
        self.assertEqual(p_res.tier, "resident")
        self.assertIn(p_res.tier, VALID_TIERS)
        self.assertEqual(p_res.ram_budget_bytes, 378 * gib)
        self.assertEqual(p_res.coverage_ratio, 1.0)
        self.assertEqual(p_res.max_resident_experts, idx.total_expert_slots)

        # 2. interactive_tiered: >= 20% expert pool coverage (DeepSeek-V3 on 128 GB M5 Max profile)
        p_int = plan_ssd_moe_budget(
            idx,
            usable_ram_bytes=102 * gib,
            kv_reserve_bytes=4 * gib,
            safety_headroom_bytes=2 * gib,
        )
        self.assertEqual(p_int.tier, "interactive_tiered")
        self.assertEqual(p_int.ram_budget_bytes, 80 * gib)
        self.assertAlmostEqual(p_int.coverage_ratio, 80.0 / 368.0, places=6)

        # 3. async_task_tiered: < 20% coverage, >= min active experts (8 experts = 2.875 GiB)
        p_async = plan_ssd_moe_budget(
            idx,
            usable_ram_bytes=42 * gib,
            kv_reserve_bytes=4 * gib,
            safety_headroom_bytes=2 * gib,
        )
        self.assertEqual(p_async.tier, "async_task_tiered")
        self.assertEqual(p_async.ram_budget_bytes, 20 * gib)
        self.assertAlmostEqual(p_async.coverage_ratio, 20.0 / 368.0, places=6)

        # 4a. insufficient_ram: pinned + reserves exceed usable RAM
        p_insuff_pinned = plan_ssd_moe_budget(
            idx,
            usable_ram_bytes=20 * gib,
            kv_reserve_bytes=4 * gib,
            safety_headroom_bytes=2 * gib,
        )
        self.assertEqual(p_insuff_pinned.tier, "insufficient_ram")
        self.assertEqual(p_insuff_pinned.ram_budget_bytes, 0)
        self.assertEqual(p_insuff_pinned.coverage_ratio, 0.0)
        self.assertEqual(p_insuff_pinned.max_resident_experts, 0)

        # 4b. insufficient_ram: pinned fits, but remaining budget holds < 8 active experts
        p_insuff_active = plan_ssd_moe_budget(
            idx,
            usable_ram_bytes=23 * gib,
            kv_reserve_bytes=4 * gib,
            safety_headroom_bytes=2 * gib,
        )
        self.assertEqual(p_insuff_active.tier, "insufficient_ram")
        self.assertEqual(p_insuff_active.ram_budget_bytes, 1 * gib)
        self.assertLess(p_insuff_active.max_resident_experts, 8)

    def test_dense_only_model_and_deterministic_to_dict(self) -> None:
        dense_idx = _make_synthetic_index(pinned_dense_bytes=1024, expert_pool_bytes=0, num_layers=0, num_experts=0)
        p1 = plan_ssd_moe_budget(dense_idx, usable_ram_bytes=4096, kv_reserve_bytes=512, safety_headroom_bytes=512)
        p2 = plan_ssd_moe_budget(dense_idx, 4096, 512, 512)
        self.assertEqual(p1.tier, "resident")
        self.assertEqual(p1.coverage_ratio, 1.0)
        self.assertEqual(json.dumps(p1.to_dict(), sort_keys=True), json.dumps(p2.to_dict(), sort_keys=True))

    def test_invalid_budget_arguments_rejected(self) -> None:
        idx = _make_synthetic_index(pinned_dense_bytes=100, expert_pool_bytes=400, num_layers=1, num_experts=4)
        with self.assertRaises(SsdMoeIndexError):
            plan_ssd_moe_budget(idx, usable_ram_bytes=-1)
        with self.assertRaises(SsdMoeIndexError):
            plan_ssd_moe_budget(idx, usable_ram_bytes=True)  # type: ignore[arg-type]
        with self.assertRaises(SsdMoeIndexError):
            plan_ssd_moe_budget(idx, usable_ram_bytes=1000, kv_reserve_bytes=-5)
        with self.assertRaises(SsdMoeIndexError):
            plan_ssd_moe_budget(idx, usable_ram_bytes=1000, safety_headroom_bytes=-5)
        with self.assertRaises(SsdMoeIndexError):
            plan_ssd_moe_budget(idx, usable_ram_bytes=1000, interactive_min_coverage=0.0)
        with self.assertRaises(SsdMoeIndexError):
            plan_ssd_moe_budget(idx, usable_ram_bytes=1000, interactive_min_coverage=float("nan"))


class TestCachedQwen3VLCheckpoint(unittest.TestCase):
    """Validate real cached Qwen3-VL-30B-A3B-Instruct-4bit indexing speed and tiering."""

    @unittest.skipUnless(
        os.path.isdir(QWEN3_VL_SNAPSHOT),
        "Set MLX_AGENT_SSD_MOE_TEST_SNAPSHOT to a cached Qwen3-VL-30B-A3B-Instruct-4bit snapshot",
    )
    def test_qwen3_vl_hf_cache_index_under_20ms_and_tier_plans(self) -> None:
        # Default strict mode rejects HF snapshot symlinks
        with self.assertRaises(SsdMoeIndexError):
            SafeTensorsExpertIndex.from_directory(QWEN3_VL_SNAPSHOT)

        # HF cache mode accepts snapshots/ -> blobs/ symlinks and indexes in <20 ms
        index = SafeTensorsExpertIndex.from_directory(
            QWEN3_VL_SNAPSHOT, allow_hf_cache_symlinks=True
        )
        self.assertLess(index.index_time_ms, 20.0, f"Indexing took {index.index_time_ms:.2f} ms")
        self.assertEqual(index.layout, "packed_3d_switch_mlp")
        self.assertEqual(index.shard_count, 4)
        self.assertEqual(index.num_layers, 48)
        self.assertEqual(index.num_experts_per_layer, 128)
        self.assertEqual(index.num_experts_per_tok, 8)
        self.assertEqual(index.extra_disk_bytes, 0)
        self.assertGreater(index.expert_pool_bytes, index.pinned_dense_bytes)
        self.assertGreater(index.per_expert_bytes, 0)

        # Verify tier plans across host RAM profiles
        gib = 1024 ** 3
        self.assertEqual(plan_ssd_moe_budget(index, 96 * gib).tier, "resident")
        self.assertEqual(plan_ssd_moe_budget(index, 14 * gib, 2 * gib, 1 * gib).tier, "interactive_tiered")
        self.assertEqual(plan_ssd_moe_budget(index, 7 * gib, 2 * gib, 1 * gib).tier, "async_task_tiered")
        self.assertEqual(plan_ssd_moe_budget(index, 4 * gib, 2 * gib, 1 * gib).tier, "insufficient_ram")


if __name__ == "__main__":
    unittest.main()
