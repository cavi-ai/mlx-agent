"""Unit tests for scan-resistant 2Q Unified-RAM expert streamer and lazy MLX SwitchGLU."""

from __future__ import annotations

import ast
import errno
import json
import os
import random
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from unittest import mock

from mlx_agent.ssd_moe_index import SafeTensorsExpertIndex
from mlx_agent.ssd_moe_streamer import (
    DEFAULT_IO_WORKERS,
    DEFAULT_PROBATION_RATIO,
    F_NOCACHE,
    ExpertStreamer,
    LoadedExpert,
    LoadedProjection,
    SsdMoeStreamerError,
    StreamedSwitchGLU,
    TwoQueueExpertCache,
    forward_swiglu_layer,
    load_expert_tensors,
    pread_exact,
    run_expert_swiglu,
)

try:
    import mlx.core as mx  # type: ignore[import-not-found]

    _HAS_MLX = True
except ImportError:
    mx = None
    _HAS_MLX = False

QWEN3_VL_SNAPSHOT = os.environ.get("MLX_AGENT_SSD_MOE_TEST_SNAPSHOT", "")


def _write_safetensors(
    path: str,
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]],
) -> int:
    """Write a valid .safetensors file and return data_base offset."""
    header: dict[str, object] = {}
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


@dataclass(frozen=True)
class _DummyExpert:
    key: tuple[int, int]
    nbytes: int


class _PureLRUCache:
    """Pure byte-budget LRU baseline for 2Q scan-resistance comparison."""

    def __init__(self, budget_bytes: int) -> None:
        self.budget_bytes = budget_bytes
        self._entries: "OrderedDict[tuple[int, int], _DummyExpert]" = OrderedDict()
        self.bytes_resident = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return (self.hits / total) if total > 0 else 0.0

    def get(self, key: tuple[int, int]) -> _DummyExpert | None:
        val = self._entries.get(key)
        if val is not None:
            self._entries.move_to_end(key)
            self.hits += 1
            return val
        self.misses += 1
        return None

    def put(self, key: tuple[int, int], val: _DummyExpert) -> None:
        if self.budget_bytes == 0 or val.nbytes > self.budget_bytes:
            return
        old = self._entries.pop(key, None)
        if old is not None:
            self.bytes_resident -= old.nbytes
        while self._entries and self.bytes_resident + val.nbytes > self.budget_bytes:
            _, vic = self._entries.popitem(last=False)
            self.bytes_resident -= vic.nbytes
            self.evictions += 1
        self._entries[key] = val
        self.bytes_resident += val.nbytes


def _make_packed_synthetic_checkpoint(
    tmpdir: str,
    *,
    num_layers: int = 2,
    num_experts: int = 8,
) -> tuple[SafeTensorsExpertIndex, dict[tuple[int, int, str], bytes]]:
    """Create a multi-shard synthetic packed 3D safetensors checkpoint for stdlib tests."""
    expected: dict[tuple[int, int, str], bytes] = {}
    for lidx in range(num_layers):
        tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
        for proj_i, proj in enumerate(("gate_proj", "up_proj", "down_proj")):
            chunks = []
            for eid in range(num_experts):
                # 16 bytes per expert (U32 shape (2, 2)) with deterministic unique pattern
                pattern = bytes([(lidx * 37 + proj_i * 17 + eid * 7 + k) & 0xFF for k in range(16)])
                expected[(lidx, eid, proj)] = pattern
                chunks.append(pattern)
            tensors[f"model.layers.{lidx}.mlp.switch_mlp.{proj}.weight"] = (
                "U32",
                (num_experts, 2, 2),
                b"".join(chunks),
            )
        shard = os.path.join(tmpdir, f"model-{lidx + 1:05d}-of-{num_layers:05d}.safetensors")
        _write_safetensors(shard, tensors)
    index = SafeTensorsExpertIndex.from_directory(tmpdir, allow_symlinks=False)
    return index, expected


class TestLazyMlxImportAndStdlibPurity(unittest.TestCase):
    """Ensure ssd_moe_streamer imports cleanly in stdlib-only Python without mlx."""

    def test_no_top_level_third_party_imports(self) -> None:
        src_path = Path(__file__).resolve().parents[2] / "src" / "mlx_agent" / "ssd_moe_streamer.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        stdlib_names = set(sys.stdlib_module_names)
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    self.assertIn(top, stdlib_names, f"Non-stdlib top-level import: {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    continue
                top = (node.module or "").split(".")[0]
                self.assertIn(top, stdlib_names, f"Non-stdlib top-level from-import: {node.module}")

    def test_import_succeeds_with_mlx_blocked(self) -> None:
        src_dir = str(Path(__file__).resolve().parents[2] / "src")
        code = (
            "import sys; "
            "sys.modules['mlx'] = None; sys.modules['mlx.core'] = None; "
            "import mlx_agent.ssd_moe_streamer as s; "
            "assert 'mlx.core' not in sys.modules or sys.modules['mlx.core'] is None; "
            "c = s.TwoQueueExpertCache(1024); "
            "assert c.budget_bytes == 1024; "
            "print('OK')"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = src_dir
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}")
        self.assertEqual(proc.stdout.strip(), "OK")


class TestTwoQueueExpertCache(unittest.TestCase):
    """Verify 2Q scan resistance, promotion semantics, and strict byte-budget enforcement."""

    def test_promotion_and_scan_protection_of_hot_experts(self) -> None:
        # 8 slots total: 2 probation FIFO (25%), 6 protected LRU (75%)
        expert_sz = 1000
        cache = TwoQueueExpertCache(8 * expert_sz, probation_ratio=0.25)
        self.assertEqual(cache.probation_budget_bytes, 2000)
        self.assertEqual(cache.protected_budget_bytes, 6000)

        # Promote 6 hot experts from probation -> protected via 2nd access
        hot_keys = [(0, i) for i in range(6)]
        for k in hot_keys:
            self.assertIsNone(cache.get(k))
            cache.put(k, _DummyExpert(k, expert_sz))
            self.assertTrue(cache.in_probation(k))
            self.assertIsNotNone(cache.get(k))  # 2nd access promotes to protected
            self.assertTrue(cache.in_protected(k))

        self.assertEqual(cache.promotions, 6)
        self.assertEqual(cache.protected_count, 6)
        self.assertEqual(cache.probation_count, 0)
        self.assertEqual(cache.bytes_resident, 6000)

        # Blast 100 one-off cold tail experts (simulating K=8 tail scan bursts)
        for cold_id in range(100, 200):
            ck = (0, cold_id)
            self.assertIsNone(cache.get(ck))
            cache.put(ck, _DummyExpert(ck, expert_sz))
            self.assertLessEqual(cache.bytes_resident, cache.budget_bytes)

        # Every single hot expert must remain resident in protected LRU
        for k in hot_keys:
            self.assertTrue(cache.in_protected(k), f"Hot expert {k} was evicted by cold scan!")
            self.assertIsNotNone(cache.get(k))
        self.assertEqual(cache.probation_count, 2)
        self.assertEqual(cache.protected_count, 6)
        self.assertEqual(cache.bytes_resident, 8000)
        self.assertGreater(cache.evictions, 90)

    def test_2q_strictly_beats_pure_lru_under_k8_zipfian_burst_workload(self) -> None:
        """Prove TwoQueueExpertCache achieves strictly higher hit rate than pure LRU under K=8 Zipf bursts."""
        rng = random.Random(20261209)
        expert_sz = 1024
        # 32-slot cache (~25% of 128 experts): 2Q splits 8 probation FIFO + 24 protected LRU
        budget_bytes = 32 * expert_sz
        cache_2q = TwoQueueExpertCache(budget_bytes, probation_ratio=DEFAULT_PROBATION_RATIO)
        cache_lru = _PureLRUCache(budget_bytes)

        # Zipfian weights over 20 hot core experts + 108 long-tail cold experts (128 total)
        hot_experts = list(range(20))
        hot_weights = [1.0 / ((rank + 1) ** 1.15) for rank in range(len(hot_experts))]
        cold_pool = list(range(20, 128))

        # Simulate 250 K=8 batched steps with Zipfian hot selections + periodic K=8 tail scan bursts
        cold_cursor = 0
        for step in range(250):
            batch_unique: list[int] = []
            seen: set[int] = set()
            # Each K=8 step selects hot experts plus a burst of cold tail experts
            for _tok in range(8):
                # 5 hot picks + 3 tail picks per token (K=8 burst scan pressure)
                for _ in range(5):
                    eid = rng.choices(hot_experts, weights=hot_weights, k=1)[0]
                    if eid not in seen:
                        seen.add(eid)
                        batch_unique.append(eid)
                # Every 3rd step produces a wider cold scan burst (tail misses across K=8 tokens)
                tail_per_tok = 4 if (step % 3 == 0) else 2
                for _ in range(tail_per_tok):
                    eid = cold_pool[cold_cursor % len(cold_pool)]
                    cold_cursor += 1
                    if eid not in seen:
                        seen.add(eid)
                        batch_unique.append(eid)

            for eid in batch_unique:
                key = (0, eid)
                if cache_2q.get(key) is None:
                    cache_2q.put(key, _DummyExpert(key, expert_sz))
                if cache_lru.get(key) is None:
                    cache_lru.put(key, _DummyExpert(key, expert_sz))

        self.assertGreater(
            cache_2q.hit_rate,
            cache_lru.hit_rate + 0.05,
            f"Expected 2Q ({cache_2q.hit_rate:.4f}) to beat LRU ({cache_lru.hit_rate:.4f}) by >5%",
        )
        self.assertGreater(cache_2q.promotions, 0)
        self.assertLessEqual(cache_2q.peak_bytes_resident, budget_bytes)

    def test_ghost_queue_promotes_warm_expert_evicted_from_probation(self) -> None:
        # 4 slots: 1 probation, 3 protected
        sz = 100
        cache = TwoQueueExpertCache(400, probation_ratio=0.25)
        # Fill protected with 3 hot keys
        for eid in (0, 1, 2):
            cache.put((0, eid), _DummyExpert((0, eid), sz))
            cache.get((0, eid))
        self.assertEqual(cache.protected_count, 3)

        # Warm key 10 enters probation, then gets evicted to ghost by cold key 11
        cache.put((0, 10), _DummyExpert((0, 10), sz))
        self.assertTrue(cache.in_probation((0, 10)))
        cache.put((0, 11), _DummyExpert((0, 11), sz))
        self.assertFalse(cache.contains((0, 10)))
        self.assertGreaterEqual(cache.ghost_count, 1)

        # 2nd access to warm key 10 misses RAM, then put() promotes directly into protected
        prom_before = cache.promotions
        self.assertIsNone(cache.get((0, 10)))
        cache.put((0, 10), _DummyExpert((0, 10), sz))
        self.assertTrue(cache.in_protected((0, 10)))
        self.assertEqual(cache.promotions, prom_before + 1)
        self.assertLessEqual(cache.bytes_resident, 400)

    def test_strict_byte_budget_enforcement_and_edge_cases(self) -> None:
        # Zero budget never caches anything
        zero = TwoQueueExpertCache(0)
        self.assertEqual(zero.put((0, 0), _DummyExpert((0, 0), 64)), 0)
        self.assertEqual(zero.bytes_resident, 0)
        self.assertIsNone(zero.get((0, 0)))
        self.assertEqual(zero.hit_rate, 0.0)

        # Validation errors
        with self.assertRaises(ValueError):
            TwoQueueExpertCache(-1)
        with self.assertRaises(ValueError):
            TwoQueueExpertCache(100, probation_ratio=0.0)
        with self.assertRaises(ValueError):
            TwoQueueExpertCache(100, probation_ratio=1.0)
        with self.assertRaises(ValueError):
            TwoQueueExpertCache(100, probation_ratio=float("nan"))

        # Variable-sized entries + oversized entries + updates never violate budget_bytes
        rng = random.Random(42)
        budget = 1000
        cache = TwoQueueExpertCache(budget, probation_ratio=0.30)
        # Oversized single entry rejected cleanly
        cache.put((0, 999), _DummyExpert((0, 999), budget + 1))
        self.assertEqual(cache.bytes_resident, 0)

        for step in range(400):
            eid = rng.randint(0, 40)
            sz = rng.choice([50, 120, 210, 350, 700, 1001])
            key = (0, eid)
            if cache.get(key) is None:
                cache.put(key, _DummyExpert(key, sz))
            elif step % 11 == 0:
                # Exercise in-place replacement with changed size
                cache.put(key, _DummyExpert(key, rng.choice([80, 300, 800])))
            self.assertEqual(cache.bytes_resident, cache.probation_bytes + cache.protected_bytes)
            self.assertLessEqual(cache.bytes_resident, budget)
            self.assertLessEqual(cache.peak_bytes_resident, budget)

        snap = cache.to_dict()
        self.assertEqual(snap["bytes_resident"], cache.bytes_resident)
        self.assertEqual(snap["hits"], cache.hits)
        self.assertEqual(snap["misses"], cache.misses)
        self.assertEqual(snap["promotions"], cache.promotions)
        self.assertEqual(snap["evictions"], cache.evictions)

        # Tiny budget where 1 entry fits in protected and 0 slack remains for probation
        tiny = TwoQueueExpertCache(100, probation_ratio=0.25)
        tiny.put((0, 1), _DummyExpert((0, 1), 60))
        self.assertIsNotNone(tiny.get((0, 1)))  # promotes to protected (60 <= 75)
        self.assertTrue(tiny.in_protected((0, 1)))
        # One-off cold miss must NOT evict protected hot entry
        tiny.put((0, 2), _DummyExpert((0, 2), 60))
        self.assertTrue(tiny.in_protected((0, 1)))
        self.assertLessEqual(tiny.bytes_resident, 100)
        # 2nd access to (0, 2) hits ghost -> promotes and displaces (0, 1)
        tiny.put((0, 2), _DummyExpert((0, 2), 60))
        self.assertTrue(tiny.in_protected((0, 2)))
        self.assertLessEqual(tiny.bytes_resident, 100)

    def test_protected_update_exceeding_protected_budget_demotes_without_evicting_hot_entries(
        self,
    ) -> None:
        # Case 1: updated protected key exceeds protected_budget_bytes (750) but fits
        # alongside remaining hot protected entry (150 + 800 <= 1000).
        cache = TwoQueueExpertCache(1000, probation_ratio=0.25)
        self.assertEqual(cache.protected_budget_bytes, 750)
        for key, sz in (((0, 1), 150), ((0, 2), 100)):
            cache.put(key, _DummyExpert(key, sz))
            self.assertIsNotNone(cache.get(key))
        # Also populate probation so we verify only probation yields room, never protected.
        cache.put((0, 3), _DummyExpert((0, 3), 100))
        self.assertTrue(cache.in_protected((0, 1)))
        self.assertTrue(cache.in_protected((0, 2)))
        self.assertTrue(cache.in_probation((0, 3)))

        updated_val = _DummyExpert((0, 2), 800)
        evicted = cache.put((0, 2), updated_val)
        self.assertTrue(cache.in_protected((0, 1)))
        self.assertFalse(cache.in_protected((0, 2)))
        self.assertTrue(cache.in_probation((0, 2)))
        self.assertFalse(cache.contains((0, 3)))
        self.assertEqual(evicted, 1)
        self.assertEqual(cache.protected_bytes, 150)
        self.assertEqual(cache.probation_bytes, 800)
        self.assertEqual(cache.bytes_resident, 950)

        # Case 2: updated protected key exceeds remaining budget alongside hot protected
        # entries (600 + 800 > 1000) -> old key removed, hot protected entries untouched.
        cache2 = TwoQueueExpertCache(1000, probation_ratio=0.25)
        for key, sz in (((0, 10), 300), ((0, 11), 300), ((0, 12), 100)):
            cache2.put(key, _DummyExpert(key, sz))
            self.assertIsNotNone(cache2.get(key))
        evicted2 = cache2.put((0, 12), _DummyExpert((0, 12), 800))
        self.assertEqual(evicted2, 0)
        self.assertTrue(cache2.in_protected((0, 10)))
        self.assertTrue(cache2.in_protected((0, 11)))
        self.assertFalse(cache2.contains((0, 12)))
        self.assertEqual(cache2.protected_bytes, 600)
        self.assertEqual(cache2.bytes_resident, 600)

    def test_thread_safety_under_concurrent_access(self) -> None:
        cache = TwoQueueExpertCache(16 * 128, probation_ratio=0.25)
        errors: list[BaseException] = []

        def worker(tid: int) -> None:
            try:
                r = random.Random(1000 + tid)
                for _ in range(300):
                    k = (0, r.randint(0, 48))
                    if cache.get(k) is None:
                        cache.put(k, _DummyExpert(k, 128))
                    if cache.bytes_resident > cache.budget_bytes:
                        raise AssertionError("Budget exceeded concurrently")
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertLessEqual(cache.bytes_resident, cache.budget_bytes)


class TestPreadExactAndShortReadRejection(unittest.TestCase):
    """Verify os.pread bounds checking, partial-read reassembly, and short-read rejection."""

    def test_pread_exact_real_file_and_eof_rejection(self) -> None:
        payload = bytes(range(64))
        with tempfile.TemporaryDirectory() as tmpdir:
            fpath = os.path.join(tmpdir, "blob.bin")
            with open(fpath, "wb") as fh:
                fh.write(payload)
            fd = os.open(fpath, os.O_RDONLY)
            try:
                self.assertEqual(pread_exact(fd, 0, 0), b"")
                self.assertEqual(pread_exact(fd, 16, 8), payload[8:24])
                self.assertEqual(pread_exact(fd, 64, 0), payload)
                # Short read past EOF (partial bytes available, then EOF)
                with self.assertRaises(EOFError):
                    pread_exact(fd, 16, 56)
                # Immediate EOF at file boundary
                with self.assertRaises(EOFError):
                    pread_exact(fd, 4, 64)
                # Negative bounds rejected
                with self.assertRaises(ValueError):
                    pread_exact(fd, -1, 0)
                with self.assertRaises(ValueError):
                    pread_exact(fd, 4, -1)
            finally:
                os.close(fd)

    def test_pread_exact_reassembles_partial_reads_and_rejects_midstream_eof(self) -> None:
        # Valid POSIX partial read across 3 chunks
        with mock.patch("os.pread", side_effect=[b"abc", b"defg", b"hij"]) as m_pread:
            data = pread_exact(99, 10, 100)
            self.assertEqual(data, b"abcdefghij")
            self.assertEqual(m_pread.call_count, 3)
            self.assertEqual(m_pread.call_args_list[0].args, (99, 10, 100))
            self.assertEqual(m_pread.call_args_list[1].args, (99, 7, 103))
            self.assertEqual(m_pread.call_args_list[2].args, (99, 3, 107))

        # Short read followed by empty EOF must raise EOFError
        with mock.patch("os.pread", side_effect=[b"abc", b""]):
            with self.assertRaises(EOFError):
                pread_exact(99, 10, 0)

        # Over-read from broken driver/mock must raise SsdMoeStreamerError
        with mock.patch("os.pread", return_value=b"0123456789EXTRA"):
            with self.assertRaises(SsdMoeStreamerError):
                pread_exact(99, 10, 0)


class TestExpertStreamerLifecycleAndIO(unittest.TestCase):
    """Verify FD management, init-failure cleanup, idempotent close, and async prefetching."""

    def test_context_manager_closes_fds_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            index, expected = _make_packed_synthetic_checkpoint(tmpdir, num_layers=2, num_experts=4)
            streamer = ExpertStreamer(
                index,
                ram_budget_bytes=4 * index.per_expert_bytes,
                io_workers=DEFAULT_IO_WORKERS,
                direct_io=True,
            )
            captured_fds = list(streamer._fds.values())
            self.assertEqual(streamer.open_fd_count, 2)
            self.assertEqual(len(captured_fds), 2)

            with streamer:
                # Verify real raw pread + QD=4 async prefetching in pure stdlib mode
                submitted = streamer.prefetch_layer(1, [0, 1, 2, 3], raw=True)
                self.assertEqual(submitted, 4)
                loaded_l0 = streamer.get_experts(0, [0, 2], raw=True)
                self.assertEqual(loaded_l0[0].gate_proj.weight, expected[(0, 0, "gate_proj")])
                self.assertEqual(loaded_l0[2].down_proj.weight, expected[(0, 2, "down_proj")])
                loaded_l1 = streamer.get_experts(1, [0, 1, 2, 3], raw=True)
                for eid in range(4):
                    self.assertEqual(loaded_l1[eid].up_proj.weight, expected[(1, eid, "up_proj")])
                # Second fetch of cached experts hits 2Q cache and promotes to protected
                _ = streamer.get_experts(1, [0, 1], raw=True)
                self.assertGreaterEqual(streamer.cache.hits, 2)
                self.assertGreaterEqual(streamer.cache.promotions, 2)
                self.assertGreaterEqual(streamer.stats.cache_hits, 2)
                self.assertGreaterEqual(streamer.stats.cache_promotions, 2)

            # After context exit: closed, 0 open FDs, actual OS FDs are EBADF
            self.assertTrue(streamer.is_closed)
            self.assertEqual(streamer.open_fd_count, 0)
            for fd in captured_fds:
                with self.assertRaises(OSError) as ctx:
                    os.fstat(fd)
                self.assertEqual(ctx.exception.errno, errno.EBADF)

            # Idempotent close() does not raise
            streamer.close()
            streamer.close()

            # Operations on closed streamer raise SsdMoeStreamerError
            with self.assertRaises(SsdMoeStreamerError):
                streamer.read_expert_raw(0, 0)
            with self.assertRaises(SsdMoeStreamerError):
                streamer.prefetch_layer(0, [0], raw=True)
            with self.assertRaises(SsdMoeStreamerError):
                streamer.get_experts(0, [0], raw=True)

    def test_completed_predictions_count_once_even_if_the_route_changes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            index, expected = _make_packed_synthetic_checkpoint(tmpdir, num_layers=1, num_experts=4)
            size = index.per_expert_bytes
            with ExpertStreamer(index, ram_budget_bytes=4 * size, io_workers=2, direct_io=False) as streamer:
                streamer.prefetch_layer(0, [0, 1], raw=True)
                for future in streamer._inflight.values():
                    future.result(timeout=2)
                result = streamer.get_experts(0, [0, 2], raw=True)
                for eid in result:
                    self.assertEqual(result[eid].gate_proj.weight, expected[(0, eid, "gate_proj")])
                self.assertEqual(streamer.stats.bytes_read_ssd, 3 * size)
                streamer.get_experts(0, [0, 2], raw=True)
                stats = streamer.stats.to_dict()
                self.assertEqual(stats["bytes_read_ssd"], 3 * size)
                self.assertEqual(stats["prefetch_useful_bytes"], size)
                self.assertEqual(stats["prefetch_discarded_bytes"], size)
                self.assertEqual(stats["demand_read_bytes"], size)
                self.assertEqual(stats["io_wait_ms"], 0)
                self.assertGreaterEqual(stats["fetch_ms"], stats["io_wait_ms"])
                streamer.prefetch_layer(0, [3], raw=True)
                streamer.wait_all_prefetches()
                self.assertEqual(streamer.stats.prefetch_discarded_bytes, 2 * size)

    def test_prefetch_does_not_buffer_more_experts_than_io_depth(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            index, _ = _make_packed_synthetic_checkpoint(tmpdir, num_layers=2, num_experts=4)
            with ExpertStreamer(index, io_workers=2, direct_io=False) as streamer:
                self.assertEqual(streamer.prefetch_layer(0, [0, 1, 2, 3]), 2)
                self.assertEqual(streamer.prefetch_layer(1, [0, 1]), 0)
                streamer.get_experts(0, [0], raw=True)
                self.assertEqual(streamer.prefetch_layer(1, [0, 1]), 2)

    def test_close_releases_cached_expert_buffers(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            index, _ = _make_packed_synthetic_checkpoint(tmpdir, num_layers=1)
            with ExpertStreamer(index, ram_budget_bytes=1024, direct_io=False) as streamer:
                streamer.get_experts(0, [0], raw=True)
                self.assertGreater(streamer.cache.bytes_resident, 0)
            self.assertEqual(streamer.cache.bytes_resident, 0)

    def test_init_failure_cleans_up_previously_opened_fds(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            index, _ = _make_packed_synthetic_checkpoint(tmpdir, num_layers=3, num_experts=2)
            opened_fds: list[int] = []
            closed_fds: list[int] = []
            real_open = os.open
            real_close = os.close

            def failing_open(path: str, flags: int, *args: object, **kwargs: object) -> int:
                if len(opened_fds) == 2:
                    raise OSError(errno.EMFILE, "Simulated open failure on 3rd shard")
                fd = real_open(path, flags, *args, **kwargs)
                opened_fds.append(fd)
                return fd

            def tracking_close(fd: int) -> None:
                closed_fds.append(fd)
                real_close(fd)

            with (
                mock.patch("os.open", side_effect=failing_open),
                mock.patch("os.close", side_effect=tracking_close),
            ):
                with self.assertRaises(OSError):
                    ExpertStreamer(index, ram_budget_bytes=1024, direct_io=False)

            self.assertEqual(len(opened_fds), 2)
            self.assertEqual(set(opened_fds), set(closed_fds))
            for fd in opened_fds:
                with self.assertRaises(OSError) as ctx:
                    os.fstat(fd)
                self.assertEqual(ctx.exception.errno, errno.EBADF)

    def test_init_failure_in_executor_closes_all_opened_fds(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            index, _ = _make_packed_synthetic_checkpoint(tmpdir, num_layers=2, num_experts=2)
            opened_fds: list[int] = []
            real_open = os.open

            def tracking_open(path: str, flags: int, *args: object, **kwargs: object) -> int:
                fd = real_open(path, flags, *args, **kwargs)
                opened_fds.append(fd)
                return fd

            with (
                mock.patch("os.open", side_effect=tracking_open),
                mock.patch(
                    "mlx_agent.ssd_moe_streamer.ThreadPoolExecutor",
                    side_effect=RuntimeError("executor init boom"),
                ),
            ):
                with self.assertRaises(RuntimeError):
                    ExpertStreamer(index, ram_budget_bytes=1024, direct_io=False)

            self.assertEqual(len(opened_fds), 2)
            for fd in opened_fds:
                with self.assertRaises(OSError) as ctx:
                    os.fstat(fd)
                self.assertEqual(ctx.exception.errno, errno.EBADF)

    def test_truncated_shard_rejected_on_read_expert_raw(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            index, _ = _make_packed_synthetic_checkpoint(tmpdir, num_layers=1, num_experts=4)
            shard_path = index.shard_paths[0]
            with ExpertStreamer(index, ram_budget_bytes=0, direct_io=False) as streamer:
                # Truncate shard underneath the open FD so the last expert hits EOF mid-slice
                os.truncate(shard_path, os.path.getsize(shard_path) - 8)
                with self.assertRaises(EOFError):
                    streamer.read_expert_raw(0, 3)

    def test_replaced_regular_shard_requires_a_fresh_index(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            index, _ = _make_packed_synthetic_checkpoint(tmpdir, num_layers=1)
            original = Path(index.shard_paths[0])
            replacement = original.with_suffix(".replacement")
            data = original.read_bytes()
            replacement.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
            replacement.replace(original)

            with self.assertRaisesRegex(SsdMoeStreamerError, "changed since indexing"):
                with ExpertStreamer(index, direct_io=False):
                    pass

            index = SafeTensorsExpertIndex.from_directory(tmpdir)
            with ExpertStreamer(index, direct_io=False) as streamer:
                expert = streamer.read_expert_raw(0, 7)
                self.assertEqual(expert.down_proj.weight[-1], data[-1] ^ 1)

    @unittest.skipUnless(sys.platform == "darwin" and F_NOCACHE is not None, "macOS F_NOCACHE only")
    def test_f_nocache_applied_on_macos_when_direct_io_enabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            index, _ = _make_packed_synthetic_checkpoint(tmpdir, num_layers=1, num_experts=2)
            with mock.patch("mlx_agent.ssd_moe_streamer._fcntl.fcntl") as m_fcntl:
                with ExpertStreamer(index, ram_budget_bytes=0, direct_io=True):
                    pass
                self.assertEqual(m_fcntl.call_count, 1)
                _, cmd, arg = m_fcntl.call_args.args
                self.assertEqual(cmd, F_NOCACHE)
                self.assertEqual(arg, 1)

            with mock.patch("mlx_agent.ssd_moe_streamer._fcntl.fcntl") as m_fcntl:
                with ExpertStreamer(index, ram_budget_bytes=0, direct_io=False):
                    pass
                self.assertEqual(m_fcntl.call_count, 0)

    @unittest.skipUnless(hasattr(os, "mkfifo") and hasattr(os, "symlink"), "POSIX mkfifo/symlink required")
    def test_toctou_fifo_and_symlink_swap_rejected_and_cleans_up_fds(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            index, _ = _make_packed_synthetic_checkpoint(tmpdir, num_layers=2, num_experts=2)
            shard1 = index.shard_paths[1]
            real_target = os.path.join(tmpdir, "backup_shard.safetensors")
            os.replace(shard1, real_target)

            # 1) TOCTOU swap to FIFO: must not block, must reject non-regular FD, and close all FDs.
            os.mkfifo(shard1)
            opened_fds: list[int] = []
            seen_flags: list[int] = []
            real_open = os.open

            def tracking_open(path: str, flags: int, *args: object, **kwargs: object) -> int:
                seen_flags.append(flags)
                fd = real_open(path, flags, *args, **kwargs)
                opened_fds.append(fd)
                return fd

            with mock.patch("os.open", side_effect=tracking_open):
                with self.assertRaises((OSError, ValueError)):
                    ExpertStreamer(index, ram_budget_bytes=1024, direct_io=False)

            expected_flags = (
                os.O_RDONLY
                | getattr(os, "O_NONBLOCK", 0)
                | getattr(os, "O_NOFOLLOW", 0)
            )
            self.assertGreaterEqual(len(seen_flags), 2)
            for fl in seen_flags:
                self.assertEqual(fl & expected_flags, expected_flags)
            self.assertEqual(len(opened_fds), 2)
            for fd in opened_fds:
                with self.assertRaises(OSError) as ctx:
                    os.fstat(fd)
                self.assertEqual(ctx.exception.errno, errno.EBADF)

            # 2) TOCTOU swap to symlink: O_NOFOLLOW rejects with ELOOP and cleans up shard0 FD.
            os.unlink(shard1)
            os.symlink(real_target, shard1)
            opened_fds_sym: list[int] = []

            def tracking_open_sym(path: str, flags: int, *args: object, **kwargs: object) -> int:
                fd = real_open(path, flags, *args, **kwargs)
                opened_fds_sym.append(fd)
                return fd

            with mock.patch("os.open", side_effect=tracking_open_sym):
                with self.assertRaises(OSError) as sym_ctx:
                    ExpertStreamer(index, ram_budget_bytes=1024, direct_io=False)
            if hasattr(os, "O_NOFOLLOW") and hasattr(errno, "ELOOP"):
                self.assertEqual(sym_ctx.exception.errno, errno.ELOOP)
            self.assertEqual(len(opened_fds_sym), 1)
            with self.assertRaises(OSError) as fd_ctx:
                os.fstat(opened_fds_sym[0])
            self.assertEqual(fd_ctx.exception.errno, errno.EBADF)

    def test_streamed_switch_glu_accepts_and_validates_prefetch_predictor_and_next_layer_idx(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            index, _ = _make_packed_synthetic_checkpoint(tmpdir, num_layers=2, num_experts=4)
            with ExpertStreamer(index, direct_io=False) as streamer:
                predictor = object()
                sw = StreamedSwitchGLU(
                    streamer,
                    layer_idx=0,
                    prefetch_predictor=predictor,
                    next_layer_idx=1,
                )
                self.assertIs(sw.prefetch_predictor, predictor)
                self.assertEqual(sw.next_layer_idx, 1)
                for bad_next in (-1, True, "1"):
                    with self.subTest(bad_next=bad_next):
                        with self.assertRaises(ValueError):
                            StreamedSwitchGLU(
                                streamer,
                                layer_idx=0,
                                next_layer_idx=bad_next,  # type: ignore[arg-type]
                            )


@unittest.skipUnless(_HAS_MLX, "mlx.core not installed in this Python environment")
class TestMlxBitExactParityAndStreamedSwitchGLU(unittest.TestCase):
    """Verify lazy MLX materialization, quantized matmul parity, and SwitchGLU."""

    def test_cached_raw_and_mlx_reads_keep_their_requested_types(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            index, expected = _make_packed_synthetic_checkpoint(tmpdir, num_layers=1)
            with ExpertStreamer(index, ram_budget_bytes=1024, direct_io=False) as streamer:
                self.assertEqual(streamer.prefetch_layer(0, [0, 1]), 2)
                for eid, raw_first in ((0, True), (1, False)):
                    for raw in (raw_first, not raw_first, raw_first):
                        expert = streamer.get_experts(0, [eid], raw=raw)[eid]
                        weight = expert.gate_proj.weight
                        if raw:
                            self.assertIsInstance(weight, bytes)
                        else:
                            self.assertIsInstance(weight, mx.array)
                            weight = bytes(memoryview(weight.view(mx.uint8)))
                        self.assertEqual(weight, expected[(0, eid, "gate_proj")])

    def test_switch_glu_accepts_empty_python_route_rows(self) -> None:
        script = """
import tempfile
from tests.unit.test_ssd_moe_streamer import _make_packed_synthetic_checkpoint, mx
from mlx_agent.ssd_moe_streamer import ExpertStreamer, StreamedSwitchGLU

with tempfile.TemporaryDirectory() as tmpdir:
    index, _ = _make_packed_synthetic_checkpoint(tmpdir, num_layers=1)
    with ExpertStreamer(index, direct_io=False) as streamer:
        switch = StreamedSwitchGLU(streamer, layer_idx=0)
        output = switch(mx.ones((2, 2)), [[], []])
        assert output.shape == (2, 0, 2), output.shape
        output = switch(mx.ones((2,)), [])
        assert output.shape == (0, 2), output.shape
"""
        subprocess.run([sys.executable, "-c", script], check=True, timeout=5)

    def test_synthetic_unpacked_4bit_bit_exact_and_streamed_switch_glu(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mx.random.seed(1234)
            tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
            # hidden=64, inter=64, 4-bit group_size=64 -> weight U32 [64, 8], scales/biases BF16 [64, 1]
            for eid in (0, 1, 2):
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    w_fp = mx.random.normal((64, 64), dtype=mx.bfloat16) * 0.05
                    wq, sq, bq = mx.quantize(w_fp, group_size=64, bits=4, mode="affine")
                    mx.eval(wq, sq, bq)
                    base_k = f"model.layers.0.mlp.experts.{eid}.{proj}"
                    tensors[f"{base_k}.weight"] = ("U32", tuple(wq.shape), bytes(memoryview(wq.view(mx.uint8))))
                    tensors[f"{base_k}.scales"] = ("BF16", tuple(sq.shape), bytes(memoryview(sq.view(mx.uint8))))
                    tensors[f"{base_k}.biases"] = ("BF16", tuple(bq.shape), bytes(memoryview(bq.view(mx.uint8))))
            shard_path = os.path.join(tmpdir, "model-00001-of-00001.safetensors")
            _write_safetensors(shard_path, tensors)
            with open(os.path.join(tmpdir, "config.json"), "w", encoding="utf-8") as cf:
                json.dump({"quantization": {"bits": 4, "group_size": 64, "mode": "affine"}}, cf)

            index = SafeTensorsExpertIndex.from_directory(tmpdir, allow_symlinks=False)
            ref = mx.load(shard_path, format="safetensors")
            x_k1 = mx.random.normal((1, 64), dtype=mx.bfloat16)
            mx.eval(x_k1)

            with ExpertStreamer(index, ram_budget_bytes=4 * 1024 * 1024, direct_io=False) as streamer:
                for eid in (0, 1, 2):
                    loaded = load_expert_tensors(streamer, 0, eid)
                    ref_exp = LoadedExpert(
                        layer_idx=0,
                        expert_id=eid,
                        gate_proj=LoadedProjection(
                            ref[f"model.layers.0.mlp.experts.{eid}.gate_proj.weight"],
                            ref[f"model.layers.0.mlp.experts.{eid}.gate_proj.scales"],
                            ref[f"model.layers.0.mlp.experts.{eid}.gate_proj.biases"],
                        ),
                        up_proj=LoadedProjection(
                            ref[f"model.layers.0.mlp.experts.{eid}.up_proj.weight"],
                            ref[f"model.layers.0.mlp.experts.{eid}.up_proj.scales"],
                            ref[f"model.layers.0.mlp.experts.{eid}.up_proj.biases"],
                        ),
                        down_proj=LoadedProjection(
                            ref[f"model.layers.0.mlp.experts.{eid}.down_proj.weight"],
                            ref[f"model.layers.0.mlp.experts.{eid}.down_proj.scales"],
                            ref[f"model.layers.0.mlp.experts.{eid}.down_proj.biases"],
                        ),
                        nbytes=loaded.nbytes,
                    )
                    self.assertTrue(bool(mx.array_equal(loaded.gate_proj.weight, ref_exp.gate_proj.weight).item()))
                    self.assertTrue(bool(mx.array_equal(loaded.up_proj.scales, ref_exp.up_proj.scales).item()))
                    self.assertTrue(bool(mx.array_equal(loaded.down_proj.biases, ref_exp.down_proj.biases).item()))

                    y_stream = run_expert_swiglu(x_k1, loaded, bits=4, group_size=64, mode="affine")
                    y_ref = run_expert_swiglu(x_k1, ref_exp, bits=4, group_size=64, mode="affine")
                    mx.eval(y_stream, y_ref)
                    max_diff = float(mx.max(mx.abs(y_stream.astype(mx.float32) - y_ref.astype(mx.float32))).item())
                    self.assertEqual(max_diff, 0.0)
                    self.assertTrue(bool(mx.array_equal(y_stream, y_ref).item()))

                # Verify StreamedSwitchGLU output shape & exact parity for 2D and 3D inputs
                switch_glu = StreamedSwitchGLU(streamer, layer_idx=0)
                idx_k1 = mx.array([[0, 2]], dtype=mx.int32)
                y_sw = switch_glu(x_k1, idx_k1, sync_eval=True)
                self.assertEqual(tuple(y_sw.shape), (1, 2, 64))
                y_e0 = run_expert_swiglu(x_k1, streamer.load_expert_tensors(0, 0), bits=4, group_size=64, mode="affine")
                y_e2 = run_expert_swiglu(x_k1, streamer.load_expert_tensors(0, 2), bits=4, group_size=64, mode="affine")
                y_sw_ref = mx.stack([y_e0[0], y_e2[0]], axis=0)[None, ...]
                mx.eval(y_sw, y_sw_ref)
                self.assertTrue(bool(mx.array_equal(y_sw, y_sw_ref).item()))

                # Weighted StreamedSwitchGLU matches forward_swiglu_layer
                w_k1 = mx.array([[0.6, 0.4]], dtype=mx.bfloat16)
                y_sw_w = switch_glu(x_k1, idx_k1, routing_weights=w_k1, sync_eval=True)
                self.assertEqual(tuple(y_sw_w.shape), (1, 64))
                y_fwd = forward_swiglu_layer(x_k1, streamer, 0, [[0, 2]], [[0.6, 0.4]], sync_eval=True)
                max_w_diff = float(mx.max(mx.abs(y_sw_w.astype(mx.float32) - y_fwd.astype(mx.float32))).item())
                self.assertLessEqual(max_w_diff, 1e-3)

                # 3D (B=2, L=2, D=64) shape check
                x_3d = mx.random.normal((2, 2, 64), dtype=mx.bfloat16)
                idx_3d = mx.array([[[0, 1], [1, 2]], [[2, 0], [0, 2]]], dtype=mx.int32)
                y_3d = switch_glu(x_3d, idx_3d, sync_eval=True)
                self.assertEqual(tuple(y_3d.shape), (2, 2, 2, 64))

    def test_forward_swiglu_layer_empty_per_token_routes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mx.random.seed(5678)
            tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
            for eid in (0, 1, 2):
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    w_fp = mx.random.normal((64, 64), dtype=mx.bfloat16) * 0.05
                    wq, sq, bq = mx.quantize(w_fp, group_size=64, bits=4, mode="affine")
                    mx.eval(wq, sq, bq)
                    base_k = f"model.layers.0.mlp.experts.{eid}.{proj}"
                    tensors[f"{base_k}.weight"] = ("U32", tuple(wq.shape), bytes(memoryview(wq.view(mx.uint8))))
                    tensors[f"{base_k}.scales"] = ("BF16", tuple(sq.shape), bytes(memoryview(sq.view(mx.uint8))))
                    tensors[f"{base_k}.biases"] = ("BF16", tuple(bq.shape), bytes(memoryview(bq.view(mx.uint8))))
            shard_path = os.path.join(tmpdir, "model-00001-of-00001.safetensors")
            _write_safetensors(shard_path, tensors)
            with open(os.path.join(tmpdir, "config.json"), "w", encoding="utf-8") as cf:
                json.dump({"quantization": {"bits": 4, "group_size": 64, "mode": "affine"}}, cf)

            index = SafeTensorsExpertIndex.from_directory(tmpdir, allow_symlinks=False)
            x_k1 = mx.random.normal((1, 64), dtype=mx.bfloat16)
            x_k3 = mx.random.normal((3, 64), dtype=mx.bfloat16)
            mx.eval(x_k1, x_k3)

            with ExpertStreamer(index, ram_budget_bytes=4 * 1024 * 1024, direct_io=False) as streamer:
                # 1) Single-token empty route returns zero tensor of shape (1, 64)
                y_empty_k1 = forward_swiglu_layer(x_k1, streamer, 0, [[]], [[]], sync_eval=True)
                self.assertEqual(tuple(y_empty_k1.shape), (1, 64))
                self.assertEqual(y_empty_k1.dtype, x_k1.dtype)
                self.assertTrue(bool(mx.all(y_empty_k1 == 0).item()))

                # 2) Multi-token mixed empty/non-empty routes preserve batch length with zero row
                y_mixed = forward_swiglu_layer(
                    x_k3,
                    streamer,
                    0,
                    [[0], [], [2]],
                    [[0.5], [], [0.75]],
                    sync_eval=True,
                )
                self.assertEqual(tuple(y_mixed.shape), (3, 64))
                self.assertTrue(bool(mx.all(y_mixed[1] == 0).item()))
                ref0 = (
                    run_expert_swiglu(
                        x_k3[0:1], streamer.load_expert_tensors(0, 0), bits=4, group_size=64, mode="affine"
                    )[0]
                    * 0.5
                )
                ref2 = (
                    run_expert_swiglu(
                        x_k3[2:3], streamer.load_expert_tensors(0, 2), bits=4, group_size=64, mode="affine"
                    )[0]
                    * 0.75
                )
                mx.eval(ref0, ref2)
                self.assertTrue(bool(mx.array_equal(y_mixed[0], ref0).item()))
                self.assertTrue(bool(mx.array_equal(y_mixed[2], ref2).item()))

                # 3) Multi-token all-empty routes return zero tensor of shape (3, 64)
                y_all_empty = forward_swiglu_layer(x_k3, streamer, 0, [[], [], []], sync_eval=True)
                self.assertEqual(tuple(y_all_empty.shape), (3, 64))
                self.assertEqual(y_all_empty.dtype, x_k3.dtype)
                self.assertTrue(bool(mx.all(y_all_empty == 0).item()))

    @unittest.skipUnless(
        os.path.isdir(QWEN3_VL_SNAPSHOT),
        "Set MLX_AGENT_SSD_MOE_TEST_SNAPSHOT to a cached Qwen3-VL-30B-A3B-Instruct-4bit snapshot",
    )
    def test_qwen3_vl_30b_bit_exact_parity_and_streamed_switch_glu(self) -> None:
        index = SafeTensorsExpertIndex.from_directory(
            QWEN3_VL_SNAPSHOT,
            allow_hf_cache_symlinks=True,
        )
        self.assertEqual(index.layout, "packed_3d_switch_mlp")
        self.assertEqual(index.quant_bits, 4)
        self.assertEqual(index.quant_group_size, 64)

        entry0 = index.get_expert(0, 0)
        shard_path = entry0.projections["gate_proj"].weight.shard_path
        ref_tensors = mx.load(shard_path, format="safetensors")
        prefix = "language_model.model.layers.0.mlp.switch_mlp"

        mx.random.seed(2026)
        x_k1 = mx.random.normal((1, 2048), dtype=mx.bfloat16)
        x_k4 = mx.random.normal((4, 2048), dtype=mx.bfloat16)
        mx.eval(x_k1, x_k4)

        with ExpertStreamer(
            index,
            ram_budget_bytes=64 * 1024 * 1024,
            probation_ratio=0.25,
            io_workers=4,
            direct_io=False,
        ) as streamer:
            ref_experts: dict[int, LoadedExpert] = {}
            for eid in (0, 42, 127):
                streamed = load_expert_tensors(streamer, 0, eid)
                for proj_name, loaded_proj in (
                    ("gate_proj", streamed.gate_proj),
                    ("up_proj", streamed.up_proj),
                    ("down_proj", streamed.down_proj),
                ):
                    ref_w = ref_tensors[f"{prefix}.{proj_name}.weight"][eid]
                    ref_s = ref_tensors[f"{prefix}.{proj_name}.scales"][eid]
                    ref_b = ref_tensors[f"{prefix}.{proj_name}.biases"][eid]
                    self.assertTrue(bool(mx.array_equal(loaded_proj.weight, ref_w).item()))
                    self.assertTrue(bool(mx.array_equal(loaded_proj.scales, ref_s).item()))
                    self.assertTrue(bool(mx.array_equal(loaded_proj.biases, ref_b).item()))

                ref_exp = LoadedExpert(
                    layer_idx=0,
                    expert_id=eid,
                    gate_proj=LoadedProjection(
                        weight=ref_tensors[f"{prefix}.gate_proj.weight"][eid],
                        scales=ref_tensors[f"{prefix}.gate_proj.scales"][eid],
                        biases=ref_tensors[f"{prefix}.gate_proj.biases"][eid],
                    ),
                    up_proj=LoadedProjection(
                        weight=ref_tensors[f"{prefix}.up_proj.weight"][eid],
                        scales=ref_tensors[f"{prefix}.up_proj.scales"][eid],
                        biases=ref_tensors[f"{prefix}.up_proj.biases"][eid],
                    ),
                    down_proj=LoadedProjection(
                        weight=ref_tensors[f"{prefix}.down_proj.weight"][eid],
                        scales=ref_tensors[f"{prefix}.down_proj.scales"][eid],
                        biases=ref_tensors[f"{prefix}.down_proj.biases"][eid],
                    ),
                    nbytes=streamed.nbytes,
                )
                ref_experts[eid] = ref_exp

                y_stream = run_expert_swiglu(
                    x_k1,
                    streamed,
                    bits=index.quant_bits,
                    group_size=index.quant_group_size,
                    mode=index.quant_mode,
                )
                y_ref = run_expert_swiglu(
                    x_k1,
                    ref_exp,
                    bits=index.quant_bits,
                    group_size=index.quant_group_size,
                    mode=index.quant_mode,
                )
                mx.eval(y_stream, y_ref)
                max_diff = float(
                    mx.max(mx.abs(y_stream.astype(mx.float32) - y_ref.astype(mx.float32))).item()
                )
                self.assertEqual(max_diff, 0.0, f"Bit-exact mismatch on expert {eid}: {max_diff}")
                self.assertTrue(bool(mx.array_equal(y_stream, y_ref).item()))

            # StreamedSwitchGLU bit-exact forward check on Qwen3-VL layer 0
            switch_glu = StreamedSwitchGLU(streamer, layer_idx=0)
            indices_k1 = mx.array([[0, 42, 127]], dtype=mx.int32)
            y_sw = switch_glu(
                x_k1,
                indices_k1,
                next_layer_prefetch=(1, [0, 1]),
                sync_eval=True,
            )
            self.assertEqual(tuple(y_sw.shape), (1, 3, 2048))
            ref_parts = [
                run_expert_swiglu(
                    x_k1,
                    ref_experts[eid],
                    bits=index.quant_bits,
                    group_size=index.quant_group_size,
                    mode=index.quant_mode,
                )[0]
                for eid in (0, 42, 127)
            ]
            y_sw_ref = mx.stack(ref_parts, axis=0)[None, ...]
            mx.eval(y_sw, y_sw_ref)
            sw_max_diff = float(
                mx.max(mx.abs(y_sw.astype(mx.float32) - y_sw_ref.astype(mx.float32))).item()
            )
            self.assertEqual(sw_max_diff, 0.0)
            self.assertTrue(bool(mx.array_equal(y_sw, y_sw_ref).item()))

            # Repeat call promotes layer-0 experts in 2Q cache + forward_swiglu_layer K=4 check
            routes = [[0, 42], [42, 127], [0, 127], [0, 42]]
            weights = [[0.6, 0.4], [0.7, 0.3], [0.5, 0.5], [0.25, 0.75]]
            y_k4 = streamer.forward_swiglu_layer(x_k4, 0, routes, weights, sync_eval=True)
            self.assertEqual(tuple(y_k4.shape), (4, 2048))
            self.assertGreaterEqual(streamer.cache.hits, 3)
            self.assertGreaterEqual(streamer.cache.promotions, 3)
            streamer.wait_all_prefetches()

    def _make_multilayer_4bit_checkpoint(
        self,
        tmpdir: str,
        *,
        num_layers: int = 2,
        num_experts: int = 6,
        seed: int = 4242,
    ) -> SafeTensorsExpertIndex:
        mx.random.seed(seed)
        tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
        for lidx in range(num_layers):
            for eid in range(num_experts):
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    w_fp = mx.random.normal((64, 64), dtype=mx.bfloat16) * 0.05
                    wq, sq, bq = mx.quantize(w_fp, group_size=64, bits=4, mode="affine")
                    mx.eval(wq, sq, bq)
                    base_k = f"model.layers.{lidx}.mlp.experts.{eid}.{proj}"
                    tensors[f"{base_k}.weight"] = ("U32", tuple(wq.shape), bytes(memoryview(wq.view(mx.uint8))))
                    tensors[f"{base_k}.scales"] = ("BF16", tuple(sq.shape), bytes(memoryview(sq.view(mx.uint8))))
                    tensors[f"{base_k}.biases"] = ("BF16", tuple(bq.shape), bytes(memoryview(bq.view(mx.uint8))))
        shard_path = os.path.join(tmpdir, "model-00001-of-00001.safetensors")
        _write_safetensors(shard_path, tensors)
        with open(os.path.join(tmpdir, "config.json"), "w", encoding="utf-8") as cf:
            json.dump({"quantization": {"bits": 4, "group_size": 64, "mode": "affine"}}, cf)
        return SafeTensorsExpertIndex.from_directory(tmpdir, allow_symlinks=False)

    def test_intra_layer_prefetches_only_immediately_following_batch_before_compute(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            index = self._make_multilayer_4bit_checkpoint(tmpdir, num_layers=1, num_experts=6, seed=101)
            mx.random.seed(102)
            x = mx.random.normal((6, 64), dtype=mx.bfloat16)
            indices = mx.array([[0], [1], [2], [3], [4], [5]], dtype=mx.int32)
            mx.eval(x, indices)

            # io_workers=4 > max_experts_per_batch=2 proves staging never exceeds 1 batch ahead
            with ExpertStreamer(index, ram_budget_bytes=0, io_workers=4, direct_io=False) as streamer:
                sw = StreamedSwitchGLU(streamer, layer_idx=0, max_experts_per_batch=2)
                events: list[tuple[str, object]] = []
                max_inflight_seen = 0

                orig_prefetch = streamer.prefetch_layer
                orig_run = run_expert_swiglu

                def tracking_prefetch(layer_idx: int, expert_ids: object, **kwargs: object) -> int:
                    nonlocal max_inflight_seen
                    ids_list = list(expert_ids)  # type: ignore[arg-type]
                    events.append(("prefetch", (layer_idx, ids_list)))
                    submitted = orig_prefetch(layer_idx, ids_list, **kwargs)
                    with streamer._inflight_lock:
                        max_inflight_seen = max(max_inflight_seen, len(streamer._inflight))
                    return submitted

                def tracking_run(x_sub: object, expert: LoadedExpert, **kwargs: object) -> object:
                    events.append(("compute", (expert.layer_idx, expert.expert_id)))
                    return orig_run(x_sub, expert, **kwargs)

                with (
                    mock.patch.object(streamer, "prefetch_layer", side_effect=tracking_prefetch),
                    mock.patch("mlx_agent.ssd_moe_streamer.run_expert_swiglu", side_effect=tracking_run),
                ):
                    y_stream = sw(x, indices, sync_eval=True)

                # Reference bit-exact check
                ref_rows = [
                    run_expert_swiglu(
                        x[i : i + 1],
                        streamer.load_expert_tensors(0, i),
                        bits=4,
                        group_size=64,
                        mode="affine",
                    )[0]
                    for i in range(6)
                ]
                y_ref = mx.stack(ref_rows, axis=0)[:, None, :]
                mx.eval(y_stream, y_ref)
                max_diff = float(
                    mx.max(mx.abs(y_stream.astype(mx.float32) - y_ref.astype(mx.float32))).item()
                )
                self.assertEqual(max_diff, 0.0)
                self.assertTrue(bool(mx.array_equal(y_stream, y_ref).item()))

                # Prefetch of next batch must happen BEFORE compute of current batch
                self.assertEqual(
                    events,
                    [
                        ("prefetch", (0, [2, 3])),
                        ("compute", (0, 0)),
                        ("compute", (0, 1)),
                        ("prefetch", (0, [4, 5])),
                        ("compute", (0, 2)),
                        ("compute", (0, 3)),
                        ("compute", (0, 4)),
                        ("compute", (0, 5)),
                    ],
                )
                self.assertLessEqual(max_inflight_seen, 2)
                self.assertEqual(streamer.stats.prefetch_submitted, 4)
                self.assertEqual(
                    streamer.stats.prefetch_ready_on_use + streamer.stats.prefetch_waited_on_use,
                    4,
                )

    def test_inter_layer_prefetch_predictor_runs_on_final_batch_and_respects_explicit_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            index = self._make_multilayer_4bit_checkpoint(tmpdir, num_layers=2, num_experts=6, seed=202)
            mx.random.seed(203)
            x = mx.random.normal((4, 64), dtype=mx.bfloat16)
            routes_l0 = mx.array([[0], [1], [2], [3]], dtype=mx.int32)
            routes_l1 = mx.array([[4], [5], [0], [1]], dtype=mx.int32)
            mx.eval(x, routes_l0, routes_l1)

            class _StubPredictor:
                def __init__(self) -> None:
                    self.recorded: list[tuple[int, list[int]]] = []
                    self.predict_calls: list[tuple[int, int]] = []

                def record(self, layer_idx: int, expert_ids: object) -> None:
                    self.recorded.append((layer_idx, list(expert_ids)))  # type: ignore[arg-type]

                def predict(self, layer_idx: int, limit: int, *, is_cached: object = None) -> list[int]:
                    self.predict_calls.append((layer_idx, limit))
                    candidates = [4, 5, 0, 1]
                    if callable(is_cached):
                        candidates = [e for e in candidates if not is_cached(e)]
                    return candidates[:limit]

            predictor = _StubPredictor()
            with ExpertStreamer(
                index,
                ram_budget_bytes=2 * index.per_expert_bytes,
                io_workers=2,
                direct_io=False,
            ) as streamer:
                sw0 = StreamedSwitchGLU(
                    streamer,
                    layer_idx=0,
                    max_experts_per_batch=2,
                    prefetch_predictor=predictor,
                    next_layer_idx=1,
                )
                sw1 = StreamedSwitchGLU(
                    streamer,
                    layer_idx=1,
                    max_experts_per_batch=2,
                    prefetch_predictor=predictor,
                    next_layer_idx=None,
                )

                prefetch_calls: list[tuple[int, list[int]]] = []
                orig_prefetch = streamer.prefetch_layer

                def record_prefetch(layer_idx: int, expert_ids: object, **kwargs: object) -> int:
                    ids_list = list(expert_ids)  # type: ignore[arg-type]
                    prefetch_calls.append((layer_idx, ids_list))
                    return orig_prefetch(layer_idx, ids_list, **kwargs)

                with mock.patch.object(streamer, "prefetch_layer", side_effect=record_prefetch):
                    y0 = sw0(x, routes_l0, sync_eval=True)
                    y1 = sw1(x, routes_l1, sync_eval=True)

                # Layer 0 batch 0 prefetched intra-layer [2, 3]; final batch prefetched predicted layer 1 [4, 5].
                # Layer 1 batch 0 prefetched intra-layer [0, 1]; final batch has next_layer_idx=None so no inter-layer prefetch.
                self.assertEqual(
                    prefetch_calls,
                    [
                        (0, [2, 3]),
                        (1, [4, 5]),
                        (1, [0, 1]),
                    ],
                )
                self.assertEqual(predictor.recorded, [(0, [0, 1, 2, 3]), (1, [4, 5, 0, 1])])
                self.assertEqual(predictor.predict_calls, [(1, 2)])
                self.assertGreaterEqual(streamer.stats.prefetch_submitted, 6)

                # Promote layer 1 expert 4 into 2Q protected cache (fresh ghost history so layer-0
                # first-touch misses stay in probation and do not displace protected (1, 4)), so
                # predictor must skip cached 4 and prefetch up to batch_size=2 uncached experts ([5, 0]).
                streamer.cache.clear()
                streamer.get_experts(1, [4])
                streamer.get_experts(1, [4])
                self.assertTrue(streamer.cache.in_protected((1, 4, False)))
                prefetch_calls.clear()
                with mock.patch.object(streamer, "prefetch_layer", side_effect=record_prefetch):
                    _ = sw0(x, routes_l0, sync_eval=True)
                self.assertEqual(prefetch_calls, [(0, [2, 3]), (1, [5, 0])])
                streamer.wait_all_prefetches()

                # Explicit next_layer_prefetch must override predictor on final batch while still recording layer 0
                prefetch_calls.clear()
                predictor.predict_calls.clear()
                with mock.patch.object(streamer, "prefetch_layer", side_effect=record_prefetch):
                    y0_override = sw0(
                        x,
                        routes_l0,
                        next_layer_prefetch=(1, [2, 3]),
                        sync_eval=True,
                    )
                self.assertEqual(prefetch_calls, [(0, [2, 3]), (1, [2, 3])])
                self.assertEqual(predictor.predict_calls, [])
                self.assertEqual(predictor.recorded[-1], (0, [0, 1, 2, 3]))
                self.assertTrue(bool(mx.array_equal(y0, y0_override).item()))
                self.assertEqual(tuple(y1.shape), (4, 1, 64))
                streamer.wait_all_prefetches()


if __name__ == "__main__":
    unittest.main()
