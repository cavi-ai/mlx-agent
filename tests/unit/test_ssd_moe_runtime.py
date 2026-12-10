"""Unit tests for source-bound MLX-LM SSD-MoE worker runtime and pinned-only loader."""

from __future__ import annotations

import ast
import errno
import importlib.util
import json
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from mlx_agent.prefill_runtime import can_wrap_runtime as prefill_can_wrap_runtime
from mlx_agent.ssd_moe_index import SafeTensorsExpertIndex, SsdMoeIndexError
from mlx_agent.ssd_moe_runtime import (
    SOURCE_FILES,
    LayerPrefetchPredictor,
    SsdMoeRuntimeError,
    _drain_pending_futures,
    _load_pinned_weights,
    can_wrap_runtime,
    identity,
    is_routed_expert_tensor_name,
    load_ssd_moe_model,
    main,
    patch_mlx_lm_moe_model,
)
from mlx_agent.ssd_moe_streamer import ExpertStreamer, StreamedSwitchGLU

try:
    import mlx.core as mx  # type: ignore[import-not-found]
    import mlx.nn as nn  # type: ignore[import-not-found]

    _HAS_MLX = True
except ImportError:
    mx = None
    nn = None
    _HAS_MLX = False


def _probe_mlx_lm_safe() -> bool:
    """Return True iff mlx_lm imports cleanly in this interpreter without crashing."""
    if not _HAS_MLX or importlib.util.find_spec("mlx_lm") is None:
        return False
    proc = subprocess.run(
        [sys.executable, "-c", "import mlx_lm.models.qwen3_moe, mlx_lm.models.switch_layers"],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    return proc.returncode == 0


_HAS_MLX_LM = _probe_mlx_lm_safe()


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


def _make_synthetic_packed_index(tmpdir: str, *, layer_indices: tuple[int, ...] = (0, 2)) -> SafeTensorsExpertIndex:
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    for lidx in layer_indices:
        for proj in ("gate_proj", "up_proj", "down_proj"):
            tensors[f"model.layers.{lidx}.mlp.switch_mlp.{proj}.weight"] = (
                "U32",
                (4, 2, 2),
                bytes(4 * 16),
            )
    shard = os.path.join(tmpdir, "model-00001-of-00001.safetensors")
    _write_safetensors(shard, tensors)
    return SafeTensorsExpertIndex.from_directory(tmpdir, allow_symlinks=False)


class TestStdlibPurityAndIdentity(unittest.TestCase):
    """Verify ssd_moe_runtime has zero top-level MLX imports and deterministic identity()."""

    def test_no_top_level_third_party_imports(self) -> None:
        src_path = Path(__file__).resolve().parents[2] / "src" / "mlx_agent" / "ssd_moe_runtime.py"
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

    def test_import_and_identity_succeed_with_mlx_blocked(self) -> None:
        src_dir = str(Path(__file__).resolve().parents[2] / "src")
        code = (
            "import json, sys; "
            "sys.modules['mlx'] = None; sys.modules['mlx.core'] = None; "
            "sys.modules['mlx_lm'] = None; "
            "import mlx_agent.ssd_moe_runtime as rt; "
            "info = rt.identity(); "
            "assert set(info.keys()) == {'name', 'versions', 'sources', 'fingerprint'}; "
            "assert len(info['fingerprint']) == 64; "
            "print(json.dumps(info, sort_keys=True))"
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
        parsed = json.loads(proc.stdout)
        self.assertEqual(parsed, identity())

    def test_identity_shape_determinism_and_reexports(self) -> None:
        first = identity()
        second = identity()
        self.assertEqual(first, second)
        self.assertEqual(set(first.keys()), {"name", "versions", "sources", "fingerprint"})
        self.assertEqual(tuple(first["sources"].keys()), SOURCE_FILES)
        self.assertEqual(len(first["fingerprint"]), 64)
        self.assertIs(can_wrap_runtime, prefill_can_wrap_runtime)

    def test_standalone_script_launch_without_pythonpath(self) -> None:
        script_path = Path(__file__).resolve().parents[2] / "src" / "mlx_agent" / "ssd_moe_runtime.py"
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        with tempfile.TemporaryDirectory() as cwd:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(script_path),
                    "--expected-ssd-moe-fingerprint",
                    "0" * 64,
                    "--ssd-moe-expert-memory-bytes",
                    "1024",
                ],
                env=env,
                cwd=cwd,
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
        self.assertEqual(proc.returncode, 2, f"stdout={proc.stdout!r} stderr={proc.stderr!r}")
        self.assertNotIn("ImportError", proc.stderr)
        self.assertNotIn("ModuleNotFoundError", proc.stderr)
        self.assertIn("SSD-MoE runtime source or dependencies changed", proc.stderr)

    def test_standalone_script_launch_isolated_mode_dash_I(self) -> None:
        script_path = Path(__file__).resolve().parents[2] / "src" / "mlx_agent" / "ssd_moe_runtime.py"
        with tempfile.TemporaryDirectory() as cwd:
            proc_fp = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(script_path),
                    "--expected-ssd-moe-fingerprint",
                    "0" * 64,
                    "--ssd-moe-expert-memory-bytes",
                    "1024",
                ],
                cwd=cwd,
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
            proc_args = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=cwd,
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
        self.assertEqual(proc_fp.returncode, 2, f"stdout={proc_fp.stdout!r} stderr={proc_fp.stderr!r}")
        self.assertNotIn("ImportError", proc_fp.stderr)
        self.assertNotIn("ModuleNotFoundError", proc_fp.stderr)
        self.assertIn("SSD-MoE runtime source or dependencies changed", proc_fp.stderr)

        self.assertEqual(proc_args.returncode, 2, f"stdout={proc_args.stdout!r} stderr={proc_args.stderr!r}")
        self.assertNotIn("ImportError", proc_args.stderr)
        self.assertNotIn("ModuleNotFoundError", proc_args.stderr)
        self.assertIn("--expected-ssd-moe-fingerprint", proc_args.stderr)


class TestPinnedWeightsSecurityAndInvariants(unittest.TestCase):
    """Verify _load_pinned_weights enforces pinned-only pread, O_NOFOLLOW, and TOCTOU checks."""

    def _make_mixed_shard(self, tmpdir: str, *, pinned_dtype: str = "F32", pinned_nbytes: int = 8) -> tuple[str, SafeTensorsExpertIndex]:
        tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {
            "model.layers.0.mlp.switch_mlp.gate_proj.weight": ("U32", (4, 2, 2), bytes(4 * 16)),
            "model.layers.0.mlp.switch_mlp.up_proj.weight": ("U32", (4, 2, 2), bytes(4 * 16)),
            "model.layers.0.mlp.switch_mlp.down_proj.weight": ("U32", (4, 2, 2), bytes(4 * 16)),
            "model.norm.weight": (pinned_dtype, (2,), bytes(range(pinned_nbytes))),
        }
        shard = os.path.join(tmpdir, "model-00001-of-00001.safetensors")
        _write_safetensors(shard, tensors)
        index = SafeTensorsExpertIndex.from_directory(tmpdir, allow_symlinks=False)
        return shard, index

    def test_unsupported_dtype_fails_closed_without_calling_mx_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            _, index = self._make_mixed_shard(tmpdir, pinned_dtype="F64", pinned_nbytes=16)
            mx_load_spy = mock.MagicMock(side_effect=AssertionError("mx.load must never be called"))
            if _HAS_MLX:
                ctx = mock.patch.object(mx, "load", mx_load_spy)
            else:
                fake_mx = SimpleNamespace(load=mx_load_spy)
                ctx = mock.patch.dict(sys.modules, {"mlx": SimpleNamespace(core=fake_mx), "mlx.core": fake_mx})
            with ctx:
                with self.assertRaisesRegex(SsdMoeRuntimeError, "Unsupported safetensors dtype"):
                    _load_pinned_weights(index)
            mx_load_spy.assert_not_called()

    def test_bytes_to_mlx_value_error_fails_closed_without_calling_mx_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            _, index = self._make_mixed_shard(tmpdir, pinned_dtype="F32", pinned_nbytes=8)
            mx_load_spy = mock.MagicMock(side_effect=AssertionError("mx.load must never be called"))
            if _HAS_MLX:
                mx_ctx = mock.patch.object(mx, "load", mx_load_spy)
            else:
                fake_mx = SimpleNamespace(load=mx_load_spy)
                mx_ctx = mock.patch.dict(sys.modules, {"mlx": SimpleNamespace(core=fake_mx), "mlx.core": fake_mx})
            with (
                mx_ctx,
                mock.patch(
                    "mlx_agent.ssd_moe_runtime._bytes_to_mlx_tensor",
                    side_effect=ValueError("bad tensor conversion"),
                ),
            ):
                with self.assertRaisesRegex(SsdMoeRuntimeError, "Unsupported dtype or corrupt pinned tensor"):
                    _load_pinned_weights(index)
            mx_load_spy.assert_not_called()

    def test_shard_swap_toctou_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            shard, index = self._make_mixed_shard(tmpdir)
            replacement = os.path.join(tmpdir, "replacement.tmp")
            _write_safetensors(
                replacement,
                {"model.norm.weight": ("F32", (2,), b"\xff" * 8)},
            )
            os.replace(replacement, shard)
            with self.assertRaisesRegex(SsdMoeRuntimeError, "Shard changed since indexing"):
                _load_pinned_weights(index)

    def test_shard_symlink_replacement_rejected_with_o_nofollow(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            shard, index = self._make_mixed_shard(tmpdir)
            target = os.path.join(tmpdir, "moved.bin")
            os.replace(shard, target)
            os.symlink(target, shard)
            with self.assertRaises(SsdMoeIndexError):
                _load_pinned_weights(index)

    def test_shard_replaced_with_directory_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            shard, index = self._make_mixed_shard(tmpdir)
            os.unlink(shard)
            os.mkdir(shard)
            with self.assertRaises(SsdMoeIndexError):
                _load_pinned_weights(index)

    def test_corrupt_shard_header_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            shard, index = self._make_mixed_shard(tmpdir)
            with open(shard, "wb") as fh:
                fh.write(struct.pack("<Q", 12) + b"{not-json!!!")
            # Bypass fingerprint check to specifically test corrupt header rejection
            index._shard_fingerprints.clear()
            with self.assertRaises(SsdMoeIndexError):
                _load_pinned_weights(index)

    def test_uses_safe_open_flags_closes_fds_and_skips_routed_experts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            _, index = self._make_mixed_shard(tmpdir)
            observed_flags: list[int] = []
            opened_fds: list[int] = []
            real_open = os.open

            def tracking_open(path: str, flags: int, *args: object, **kwargs: object) -> int:
                fd = real_open(path, flags, *args, **kwargs)
                if str(path).endswith(".safetensors"):
                    observed_flags.append(flags)
                    opened_fds.append(fd)
                return fd

            with (
                mock.patch("os.open", side_effect=tracking_open),
                mock.patch(
                    "mlx_agent.ssd_moe_runtime._bytes_to_mlx_tensor",
                    side_effect=lambda raw, ts: (ts.tensor_name, ts.dtype, ts.shape, raw),
                ),
            ):
                weights = _load_pinned_weights(index)

            self.assertEqual(set(weights.keys()), {"model.norm.weight"})
            self.assertEqual(weights["model.norm.weight"], ("model.norm.weight", "F32", (2,), bytes(range(8))))
            expected_flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
            self.assertEqual(len(observed_flags), 1)
            self.assertEqual(observed_flags[0] & expected_flags, expected_flags)
            for fd in opened_fds:
                with self.assertRaises(OSError) as fd_ctx:
                    os.fstat(fd)
                self.assertEqual(fd_ctx.exception.errno, errno.EBADF)

    def _make_multi_pinned_shard(
        self, tmpdir: str, *, num_pinned: int = 8
    ) -> tuple[str, SafeTensorsExpertIndex, dict[str, bytes]]:
        tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {
            "model.layers.0.mlp.switch_mlp.gate_proj.weight": ("U32", (4, 2, 2), bytes(4 * 16)),
            "model.layers.0.mlp.switch_mlp.up_proj.weight": ("U32", (4, 2, 2), bytes(4 * 16)),
            "model.layers.0.mlp.switch_mlp.down_proj.weight": ("U32", (4, 2, 2), bytes(4 * 16)),
        }
        expected_pinned: dict[str, bytes] = {}
        for i in range(num_pinned):
            name = f"model.layers.{i}.input_layernorm.weight"
            payload = bytes([(i * 17 + b) & 0xFF for b in range(16)])
            tensors[name] = ("F32", (4,), payload)
            expected_pinned[name] = payload
        shard = os.path.join(tmpdir, "model-00001-of-00001.safetensors")
        _write_safetensors(shard, tensors)
        index = SafeTensorsExpertIndex.from_directory(tmpdir, allow_symlinks=False)
        return shard, index, expected_pinned

    def test_parallel_pinned_weights_uses_worker_threads_for_pread_and_main_thread_for_mlx(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            _, index, expected_pinned = self._make_multi_pinned_shard(tmpdir, num_pinned=8)
            main_tid = threading.get_ident()
            pread_tids: list[int] = []
            mlx_tids: list[int] = []
            inflight_lock = threading.Lock()
            active_reads = 0
            peak_active_reads = 0
            barrier = threading.Barrier(2, timeout=2.0)
            barrier_used = False

            from mlx_agent import ssd_moe_runtime as rt

            real_pread_exact = rt.pread_exact

            def tracking_pread(fd: int, nbytes: int, offset: int) -> bytes:
                nonlocal active_reads, peak_active_reads, barrier_used
                tid = threading.get_ident()
                if tid != main_tid:
                    with inflight_lock:
                        pread_tids.append(tid)
                        active_reads += 1
                        if active_reads > peak_active_reads:
                            peak_active_reads = active_reads
                        use_barrier = not barrier_used
                    if use_barrier:
                        try:
                            barrier.wait()
                            with inflight_lock:
                                barrier_used = True
                        except threading.BrokenBarrierError:
                            pass
                    try:
                        return real_pread_exact(fd, nbytes, offset)
                    finally:
                        with inflight_lock:
                            active_reads -= 1
                return real_pread_exact(fd, nbytes, offset)

            def tracking_bytes_to_mlx(raw: bytes, ts: object) -> tuple[str, bytes]:
                mlx_tids.append(threading.get_ident())
                return (ts.tensor_name, raw)  # type: ignore[attr-defined]

            with ExpertStreamer(index, io_workers=4, direct_io=False) as streamer:
                with (
                    mock.patch("mlx_agent.ssd_moe_runtime.pread_exact", side_effect=tracking_pread),
                    mock.patch("mlx_agent.ssd_moe_runtime._bytes_to_mlx_tensor", side_effect=tracking_bytes_to_mlx),
                ):
                    weights = _load_pinned_weights(index, streamer)

            self.assertEqual(set(weights.keys()), set(expected_pinned.keys()))
            for name, raw_expected in expected_pinned.items():
                self.assertEqual(weights[name], (name, raw_expected))
            # Raw pread_exact ran across worker threads, bounded by io_workers=4
            self.assertEqual(len(pread_tids), len(expected_pinned))
            self.assertGreaterEqual(len(set(pread_tids)), 2)
            self.assertGreaterEqual(peak_active_reads, 2)
            self.assertLessEqual(peak_active_reads, 4)
            # _bytes_to_mlx_tensor ran strictly on the calling thread
            self.assertEqual(len(mlx_tids), len(expected_pinned))
            self.assertTrue(all(tid == main_tid for tid in mlx_tids))

    def test_parallel_pinned_weights_drains_futures_before_fstat_and_close_on_error_and_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            _, index, _ = self._make_multi_pinned_shard(tmpdir, num_pinned=4)
            from mlx_agent import ssd_moe_runtime as rt

            real_pread_exact = rt.pread_exact
            real_close = os.close
            real_fstat = os.fstat
            real_open = os.open

            # 1) On error in _bytes_to_mlx_tensor for tensor 0, a slow worker reading tensor 1
            # must finish BEFORE os.close(fd) is invoked.
            events_err: list[str] = []
            events_lock = threading.Lock()
            shard_fds_err: set[int] = set()
            slow_started = threading.Event()
            read_counter = [0]

            def tracking_open_err(path: str, flags: int, *args: object, **kwargs: object) -> int:
                fd = real_open(path, flags, *args, **kwargs)
                if str(path).endswith(".safetensors"):
                    shard_fds_err.add(fd)
                return fd

            def slow_pread_err(fd: int, nbytes: int, offset: int) -> bytes:
                if fd in shard_fds_err and offset > 8 and nbytes == 16:
                    with events_lock:
                        idx = read_counter[0]
                        read_counter[0] += 1
                    if idx == 1:
                        slow_started.set()
                        time.sleep(0.05)
                    data = real_pread_exact(fd, nbytes, offset)
                    with events_lock:
                        events_err.append(f"pread_done_{idx}")
                    return data
                return real_pread_exact(fd, nbytes, offset)

            def failing_convert(raw: bytes, ts: object) -> object:
                slow_started.wait(timeout=1.0)
                raise ValueError("simulated conversion failure")

            def tracking_close_err(fd: int) -> None:
                if fd in shard_fds_err:
                    with events_lock:
                        events_err.append("close_fd")
                real_close(fd)

            with ExpertStreamer(index, io_workers=4, direct_io=False) as streamer:
                with (
                    mock.patch("os.open", side_effect=tracking_open_err),
                    mock.patch("os.close", side_effect=tracking_close_err),
                    mock.patch("mlx_agent.ssd_moe_runtime.pread_exact", side_effect=slow_pread_err),
                    mock.patch("mlx_agent.ssd_moe_runtime._bytes_to_mlx_tensor", side_effect=failing_convert),
                ):
                    with self.assertRaisesRegex(SsdMoeRuntimeError, "Unsupported dtype or corrupt pinned tensor"):
                        _load_pinned_weights(index, streamer)

            self.assertIn("close_fd", events_err)
            self.assertIn("pread_done_1", events_err)
            self.assertLess(events_err.index("pread_done_1"), events_err.index("close_fd"))
            for fd in shard_fds_err:
                with self.assertRaises(OSError) as fd_ctx:
                    real_fstat(fd)
                self.assertEqual(fd_ctx.exception.errno, errno.EBADF)

            # 2) On normal completion, ALL worker pread_exact calls complete BEFORE post-load fstat and close
            events_ok: list[str] = []
            shard_fds_ok: set[int] = set()

            def tracking_open_ok(path: str, flags: int, *args: object, **kwargs: object) -> int:
                fd = real_open(path, flags, *args, **kwargs)
                if str(path).endswith(".safetensors"):
                    shard_fds_ok.add(fd)
                return fd

            def tracking_fstat_ok(fd: int) -> os.stat_result:
                res = real_fstat(fd)
                if fd in shard_fds_ok:
                    with events_lock:
                        events_ok.append("fstat_fd")
                return res

            def tracking_pread_ok(fd: int, nbytes: int, offset: int) -> bytes:
                data = real_pread_exact(fd, nbytes, offset)
                if fd in shard_fds_ok and offset > 8 and nbytes == 16:
                    with events_lock:
                        events_ok.append("pread_done")
                return data

            def tracking_close_ok(fd: int) -> None:
                if fd in shard_fds_ok:
                    with events_lock:
                        events_ok.append("close_fd")
                real_close(fd)

            with ExpertStreamer(index, io_workers=4, direct_io=False) as streamer:
                with (
                    mock.patch("os.open", side_effect=tracking_open_ok),
                    mock.patch("os.fstat", side_effect=tracking_fstat_ok),
                    mock.patch("os.close", side_effect=tracking_close_ok),
                    mock.patch("mlx_agent.ssd_moe_runtime.pread_exact", side_effect=tracking_pread_ok),
                    mock.patch(
                        "mlx_agent.ssd_moe_runtime._bytes_to_mlx_tensor",
                        side_effect=lambda raw, ts: raw,
                    ),
                ):
                    _load_pinned_weights(index, streamer)

            fstat_indices = [i for i, e in enumerate(events_ok) if e == "fstat_fd"]
            pread_indices = [i for i, e in enumerate(events_ok) if e == "pread_done"]
            close_idx = events_ok.index("close_fd")
            self.assertEqual(len(fstat_indices), 2)
            self.assertEqual(len(pread_indices), 4)
            self.assertLess(max(pread_indices), fstat_indices[-1])
            self.assertLess(fstat_indices[-1], close_idx)

    def test_pinned_read_cleanup_returns_after_executor_cancels_queued_read(self) -> None:
        release_worker = threading.Event()
        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(release_worker.wait, 5)
            queued = executor.submit(bytes)
            executor.shutdown(wait=False, cancel_futures=True)
            release_worker.set()
        self.assertTrue(queued.cancelled())

        pending = [(None, queued)]
        cleanup = threading.Thread(target=_drain_pending_futures, args=(pending,), daemon=True)
        cleanup.start()
        cleanup.join(timeout=1)
        stalled = cleanup.is_alive()
        if stalled:
            # Release a regressed wait() so it doesn't leave a test thread behind.
            queued.set_running_or_notify_cancel()
            cleanup.join(timeout=1)
        self.assertFalse(stalled, "Cleanup waited for an already cancelled read")
        self.assertEqual(pending, [])

    def test_parallel_pinned_weights_post_load_toctou_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            _, index, _ = self._make_multi_pinned_shard(tmpdir, num_pinned=4)
            match_calls = [0]
            orig_matches = index._shard_matches

            def fail_on_post_check(path: str, st: os.stat_result) -> bool:
                match_calls[0] += 1
                if match_calls[0] >= 2:
                    return False
                return orig_matches(path, st)

            with ExpertStreamer(index, io_workers=4, direct_io=False) as streamer:
                with (
                    mock.patch.object(index, "_shard_matches", side_effect=fail_on_post_check),
                    mock.patch(
                        "mlx_agent.ssd_moe_runtime._bytes_to_mlx_tensor",
                        side_effect=lambda raw, ts: raw,
                    ),
                ):
                    with self.assertRaisesRegex(SsdMoeRuntimeError, "Shard changed while loading pinned weights"):
                        _load_pinned_weights(index, streamer)
            self.assertEqual(match_calls[0], 2)


class TestLayerPrefetchPredictor(unittest.TestCase):
    """Verify pure-stdlib thread-safe LayerPrefetchPredictor ranking, filtering, and window decay."""

    def test_cold_start_ranking_uncached_filter_and_window_decay(self) -> None:
        pred = LayerPrefetchPredictor(window_size=3)
        self.assertEqual(pred.predict(1, 4), [])
        self.assertEqual(pred.predict(1, 0), [])

        pred.record(1, [2, 5])
        self.assertEqual(pred.predict(1, 4), [2, 5])

        # Increase frequency of [0, 1] and recency of 3
        pred.record(1, [0, 1])
        pred.record(1, [0, 1, 3])
        # Window has ([2,5], [0,1], [0,1,3]) -> counts: 0:2, 1:2, 3:1(step3), 2:1(step1), 5:1(step1)
        self.assertEqual(pred.predict(1, 4), [0, 1, 3, 2])
        # Skip cached [0, 1] and still fill up to limit=2 uncached experts
        self.assertEqual(pred.predict(1, 2, is_cached=lambda eid: eid in {0, 1}), [3, 2])

        # Sliding window evicts oldest entry [2, 5] once 4th record arrives
        pred.record(1, [7])
        self.assertNotIn(2, pred.predict(1, 10))
        self.assertNotIn(5, pred.predict(1, 10))
        self.assertIn(7, pred.predict(1, 10))

    def test_thread_safety_under_concurrent_record_and_predict(self) -> None:
        pred = LayerPrefetchPredictor(window_size=16)
        errors: list[BaseException] = []

        def writer(tid: int) -> None:
            try:
                for step in range(50):
                    pred.record(step % 4, [(tid + step) % 8, (tid + step + 1) % 8])
            except BaseException as exc:  # pragma: no cover - failure capture
                errors.append(exc)

        def reader() -> None:
            try:
                for step in range(50):
                    out = pred.predict(step % 4, 4, is_cached=lambda e: e % 2 == 0)
                    assert len(out) <= 4
                    assert all(e % 2 == 1 for e in out)
            except BaseException as exc:  # pragma: no cover - failure capture
                errors.append(exc)

        threads = [threading.Thread(target=writer, args=(i,)) for i in range(4)] + [
            threading.Thread(target=reader) for _ in range(4)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
        self.assertEqual(errors, [])


class TestRoutedExpertTensorFiltering(unittest.TestCase):
    """Verify routed MoE tensors are excluded while shared_expert and dense tensors stay pinned."""

    def test_routed_expert_keys_match(self) -> None:
        routed_keys = [
            "model.layers.0.mlp.switch_mlp.gate_proj.weight",
            "model.layers.0.mlp.switch_mlp.up_proj.scales",
            "model.layers.0.mlp.switch_mlp.down_proj.biases",
            "language_model.model.layers.47.mlp.switch_mlp.gate_proj.weight",
            "layers.3.mlp.switch_mlp.down_proj.scales",
            "model.layers.0.mlp.experts.0.gate_proj.weight",
            "model.layers.12.mlp.experts.127.up_proj.scales",
            "model.layers.12.mlp.experts.5.down_proj.biases",
            "model.layers.0.block_sparse_moe.switch_mlp.gate_proj.weight",
            "model.layers.0.block_sparse_moe.experts.3.w1.weight",
            "model.layers.0.block_sparse_moe.experts.3.w2.scales",
            "model.layers.0.block_sparse_moe.experts.3.w3.biases",
            "language_model.model.layers.1.feed_forward.experts.gate_proj.weight",
            "model.layers.2.feed_forward.experts.7.down_proj.scales",
        ]
        for key in routed_keys:
            with self.subTest(key=key):
                self.assertTrue(is_routed_expert_tensor_name(key))

    def test_shared_expert_and_dense_keys_never_filtered(self) -> None:
        pinned_keys = [
            "model.layers.0.mlp.shared_expert.gate_proj.weight",
            "model.layers.0.mlp.shared_expert.up_proj.scales",
            "model.layers.0.mlp.shared_expert.down_proj.biases",
            "model.layers.0.mlp.shared_experts.gate_proj.weight",
            "model.layers.0.mlp.shared_experts.up_proj.scales",
            "model.layers.0.mlp.shared_experts.0.gate_proj.weight",
            "model.layers.0.mlp.shared_expert_gate.weight",
            "model.layers.0.feed_forward.shared_expert.gate_proj.weight",
            "model.layers.0.mlp.gate.weight",
            "model.layers.0.mlp.gate.scales",
            "model.layers.0.mlp.gate.e_score_correction_bias",
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.mlp.up_proj.scales",
            "model.layers.0.mlp.down_proj.biases",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.input_layernorm.weight",
            "model.embed_tokens.weight",
            "model.norm.weight",
            "lm_head.weight",
            "",
        ]
        for key in pinned_keys:
            with self.subTest(key=key):
                self.assertFalse(is_routed_expert_tensor_name(key))


class TestPatchMlxLmMoeModelStdlib(unittest.TestCase):
    """Verify patch_mlx_lm_moe_model patches MoE layers and preserves dense & shared_expert layers."""

    def test_patches_only_indexed_moe_layers_and_preserves_non_moe_and_shared_experts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            index = _make_synthetic_packed_index(tmpdir, layer_indices=(0, 2))
            with ExpertStreamer(index, ram_budget_bytes=4096, direct_io=False) as streamer:
                shared_exp = SimpleNamespace(tag="shared_expert")
                shared_gate = SimpleNamespace(tag="shared_expert_gate")
                router0 = SimpleNamespace(tag="router0")
                dense_mlp = SimpleNamespace(gate_proj=object(), up_proj=object(), down_proj=object())
                unindexed_switch = SimpleNamespace(tag="unindexed")

                layer0 = SimpleNamespace(
                    mlp=SimpleNamespace(
                        gate=router0,
                        switch_mlp=SimpleNamespace(tag="orig0"),
                        shared_expert=shared_exp,
                        shared_expert_gate=shared_gate,
                    )
                )
                layer1 = SimpleNamespace(mlp=dense_mlp)
                layer2 = SimpleNamespace(
                    block_sparse_moe=SimpleNamespace(switch_mlp=SimpleNamespace(tag="orig2"))
                )
                layer3 = SimpleNamespace(mlp=SimpleNamespace(switch_mlp=unindexed_switch))

                model = SimpleNamespace(layers=[layer0, layer1, layer2, layer3])
                count = patch_mlx_lm_moe_model(model, streamer, bits=4, group_size=64, mode="affine")

                self.assertEqual(count, 2)
                self.assertIsInstance(layer0.mlp.switch_mlp, StreamedSwitchGLU)
                self.assertEqual(layer0.mlp.switch_mlp.layer_idx, 0)
                self.assertIs(layer0.mlp.switch_mlp.streamer, streamer)
                self.assertIs(layer0.mlp.shared_expert, shared_exp)
                self.assertIs(layer0.mlp.shared_expert_gate, shared_gate)
                self.assertIs(layer0.mlp.gate, router0)
                self.assertIs(layer1.mlp, dense_mlp)
                self.assertIsInstance(layer2.block_sparse_moe.switch_mlp, StreamedSwitchGLU)
                self.assertEqual(layer2.block_sparse_moe.switch_mlp.layer_idx, 2)
                self.assertIs(layer3.mlp.switch_mlp, unindexed_switch)
                # Shared LayerPrefetchPredictor wired across sparse MoE layers: 0 -> 2 -> None
                self.assertIsInstance(layer0.mlp.switch_mlp.prefetch_predictor, LayerPrefetchPredictor)
                self.assertIs(
                    layer0.mlp.switch_mlp.prefetch_predictor,
                    layer2.block_sparse_moe.switch_mlp.prefetch_predictor,
                )
                self.assertEqual(layer0.mlp.switch_mlp.next_layer_idx, 2)
                self.assertIsNone(layer2.block_sparse_moe.switch_mlp.next_layer_idx)

    def test_rejects_non_streamer(self) -> None:
        with self.assertRaises(TypeError):
            patch_mlx_lm_moe_model(SimpleNamespace(layers=[]), object())  # type: ignore[arg-type]


class TestMainLifecycleAndSecurity(unittest.TestCase):
    """Verify fingerprint validation, server.load restore, and streamer.close() guarantees."""

    def test_fingerprint_mismatch_rejected_before_importing_mlx_lm(self) -> None:
        with mock.patch.dict(sys.modules, {"mlx_lm": None}):
            with self.assertRaises(SystemExit) as ctx:
                main([
                    "--expected-ssd-moe-fingerprint", "0" * 64,
                    "--ssd-moe-expert-memory-bytes", "1048576",
                    "--model", "/tmp/model",
                ])
        self.assertEqual(ctx.exception.code, 2)

    def test_negative_expert_memory_bytes_rejected(self) -> None:
        with mock.patch.dict(sys.modules, {"mlx_lm": None}):
            with self.assertRaises(SystemExit) as ctx:
                main([
                    "--expected-ssd-moe-fingerprint", identity()["fingerprint"],
                    "--ssd-moe-expert-memory-bytes", "-1",
                ])
        self.assertEqual(ctx.exception.code, 2)

    def test_main_wraps_load_forwards_args_and_closes_streamer_on_normal_exit(self) -> None:
        observed_argv: list[list[str]] = []
        load_calls: list[dict[str, object]] = []
        closed_flags: list[bool] = []

        class _FakeStreamer:
            index = SimpleNamespace(num_layers=2, num_experts_per_layer=8)

            def close(self) -> None:
                closed_flags.append(True)

        def fake_load_ssd_moe_model(model_path: str, **kwargs: object) -> tuple[object, object, _FakeStreamer]:
            load_calls.append({"model_path": model_path, **kwargs})
            return ("fake-model", "fake-tokenizer", _FakeStreamer())

        original_load = object()

        def fake_server_main() -> None:
            observed_argv.append(list(sys.argv[1:]))
            model, tok = fake_server.load(
                "/tmp/moe-model", tokenizer_config={"trust_remote_code": False},
                trust_remote_code=False,
            )
            self.assertEqual((model, tok), ("fake-model", "fake-tokenizer"))
            with self.assertRaisesRegex(SsdMoeRuntimeError, "built-in MLX-LM model code"):
                fake_server.load("/tmp/moe-model", trust_remote_code=True)
            self.assertEqual(closed_flags, [])

        fake_server = SimpleNamespace(load=original_load, main=fake_server_main)
        fake_mlx_lm = SimpleNamespace(server=fake_server)
        prev_argv = list(sys.argv)

        with (
            mock.patch.dict(sys.modules, {"mlx_lm": fake_mlx_lm}),
            mock.patch("mlx_agent.ssd_moe_runtime.load_ssd_moe_model", side_effect=fake_load_ssd_moe_model),
        ):
            main([
                "--expected-ssd-moe-fingerprint", identity()["fingerprint"],
                "--ssd-moe-expert-memory-bytes", "8388608",
                "--ssd-moe-allow-hf-cache-symlinks",
                "--model", "/tmp/moe-model",
                "--port", "8080",
            ])

        self.assertEqual(observed_argv, [["--model", "/tmp/moe-model", "--port", "8080"]])
        self.assertEqual(len(load_calls), 1)
        self.assertEqual(load_calls[0]["expert_memory_bytes"], 8388608)
        self.assertTrue(load_calls[0]["allow_hf_cache_symlinks"])
        self.assertEqual(closed_flags, [True])
        self.assertIs(fake_server.load, original_load)
        self.assertEqual(sys.argv, prev_argv)

    def test_main_restores_server_load_and_closes_streamer_on_exception_and_system_exit(self) -> None:
        for exc in (RuntimeError("server crashed"), SystemExit(1)):
            with self.subTest(exc=type(exc).__name__):
                closed: list[int] = []
                counter = [0]

                def make_streamer(*_args: object, **_kwargs: object) -> tuple[object, object, object]:
                    counter[0] += 1
                    sid = counter[0]
                    return ("m", "t", SimpleNamespace(index=None, close=lambda s=sid: closed.append(s)))

                original_load = object()

                def crashing_main() -> None:
                    fake_server.load("/tmp/first")
                    fake_server.load("/tmp/second")
                    raise exc

                fake_server = SimpleNamespace(load=original_load, main=crashing_main)
                fake_mlx_lm = SimpleNamespace(server=fake_server)
                prev_argv = list(sys.argv)

                with (
                    mock.patch.dict(sys.modules, {"mlx_lm": fake_mlx_lm}),
                    mock.patch("mlx_agent.ssd_moe_runtime.load_ssd_moe_model", side_effect=make_streamer),
                ):
                    with self.assertRaises(type(exc)):
                        main([
                            "--expected-ssd-moe-fingerprint", identity()["fingerprint"],
                            "--ssd-moe-expert-memory-bytes", "4096",
                            "--model", "/tmp/first",
                        ])

                self.assertEqual(closed, [1, 2])
                self.assertIs(fake_server.load, original_load)
                self.assertEqual(sys.argv, prev_argv)


if _HAS_MLX:
    class _RefQuantizedSwitchLinear(nn.Module):
        """Quantized SwitchLinear matching mlx_lm.models.switch_layers.QuantizedSwitchLinear."""

        def __init__(self, weight, scales, biases, *, bits: int = 4, group_size: int = 64, mode: str = "affine"):
            super().__init__()
            self.weight = weight
            self.scales = scales
            self.biases = biases
            self.bits = bits
            self.group_size = group_size
            self.mode = mode

        def __call__(self, x, indices):
            return mx.gather_qmm(
                x,
                self.weight,
                self.scales,
                self.biases,
                rhs_indices=indices,
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
                mode=self.mode,
            )

    class _RefSwitchGLU(nn.Module):
        """Quantized SwitchGLU matching mlx_lm.models.switch_layers.SwitchGLU."""

        def __init__(self, gate_proj, up_proj, down_proj):
            super().__init__()
            self.gate_proj = gate_proj
            self.up_proj = up_proj
            self.down_proj = down_proj

        def __call__(self, x, indices):
            x = mx.expand_dims(x, (-2, -3))
            x_up = self.up_proj(x, indices)
            x_gate = self.gate_proj(x, indices)
            y = self.down_proj(nn.silu(x_gate) * x_up, indices)
            return y.squeeze(-2)

    class _DenseMLP(nn.Module):
        def __init__(self, dim: int, hidden: int):
            super().__init__()
            self.gate_proj = nn.Linear(dim, hidden, bias=False)
            self.up_proj = nn.Linear(dim, hidden, bias=False)
            self.down_proj = nn.Linear(hidden, dim, bias=False)

        def __call__(self, x):
            return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))

    class _HybridMoEBlock(nn.Module):
        def __init__(self, dim: int, hidden: int, num_experts: int, top_k: int, switch_mlp):
            super().__init__()
            self.top_k = top_k
            self.gate = nn.Linear(dim, num_experts, bias=False)
            self.switch_mlp = switch_mlp
            self.shared_expert = _DenseMLP(dim, hidden)

        def __call__(self, x):
            gates = mx.softmax(self.gate(x), axis=-1, precise=True)
            inds = mx.argpartition(gates, kth=-self.top_k, axis=-1)[..., -self.top_k :]
            scores = mx.take_along_axis(gates, inds, axis=-1)
            scores = scores / mx.sum(scores, axis=-1, keepdims=True)
            y = (self.switch_mlp(x, inds) * scores[..., None]).sum(axis=-2)
            return y + self.shared_expert(x)

    class _HybridLayer(nn.Module):
        def __init__(self, mlp):
            super().__init__()
            self.mlp = mlp

        def __call__(self, x):
            return x + self.mlp(x)

    class _HybridMoEModel(nn.Module):
        """2-layer hybrid model: layer 0 = MoE + shared_expert, layer 1 = dense MLP."""

        def __init__(self, args):
            super().__init__()
            dim = args.hidden_size
            hidden = args.moe_intermediate_size
            num_experts = args.num_experts
            top_k = args.num_experts_per_tok
            placeholder = _RefSwitchGLU(
                _RefQuantizedSwitchLinear(mx.zeros((1,)), mx.zeros((1,)), mx.zeros((1,))),
                _RefQuantizedSwitchLinear(mx.zeros((1,)), mx.zeros((1,)), mx.zeros((1,))),
                _RefQuantizedSwitchLinear(mx.zeros((1,)), mx.zeros((1,)), mx.zeros((1,))),
            )
            self.model = SimpleNamespace(
                layers=[
                    _HybridLayer(_HybridMoEBlock(dim, hidden, num_experts, top_k, placeholder)),
                    _HybridLayer(_DenseMLP(dim, hidden)),
                ]
            )
            self.layers_list = self.model.layers

        @property
        def layers(self):
            return self.layers_list

        def __call__(self, x):
            for layer in self.layers_list:
                x = layer(x)
            return x


def _serialize_mx_array(arr) -> tuple[str, tuple[int, ...], bytes]:
    mx.eval(arr)
    dtype_map = {
        mx.uint32: "U32",
        mx.bfloat16: "BF16",
        mx.float16: "F16",
        mx.float32: "F32",
    }
    return (dtype_map[arr.dtype], tuple(arr.shape), bytes(memoryview(arr.view(mx.uint8))))


def _build_hybrid_checkpoint(tmpdir: str, *, seed: int = 123):
    """Build a quantized 2-layer hybrid MoE+shared_expert+dense checkpoint and reference model."""
    mx.random.seed(seed)
    dim, hidden, num_experts, top_k = 64, 128, 4, 2
    config = {
        "model_type": "synthetic_hybrid_moe",
        "hidden_size": dim,
        "moe_intermediate_size": hidden,
        "num_experts": num_experts,
        "num_experts_per_tok": top_k,
        "quantization": {"bits": 4, "group_size": 64, "mode": "affine"},
    }
    with open(os.path.join(tmpdir, "config.json"), "w", encoding="utf-8") as cf:
        json.dump(config, cf)

    ref_projs = {}
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    for proj_name, shape in (
        ("gate_proj", (num_experts, hidden, dim)),
        ("up_proj", (num_experts, hidden, dim)),
        ("down_proj", (num_experts, dim, hidden)),
    ):
        w_fp = mx.random.normal(shape, dtype=mx.bfloat16) * 0.05
        wq, sq, bq = mx.quantize(w_fp, group_size=64, bits=4, mode="affine")
        mx.eval(wq, sq, bq)
        ref_projs[proj_name] = _RefQuantizedSwitchLinear(wq, sq, bq, bits=4, group_size=64, mode="affine")
        base = f"layers_list.0.mlp.switch_mlp.{proj_name}"
        tensors[f"{base}.weight"] = _serialize_mx_array(wq)
        tensors[f"{base}.scales"] = _serialize_mx_array(sq)
        tensors[f"{base}.biases"] = _serialize_mx_array(bq)

    # Also export standard model.layers.0 prefix so SafeTensorsExpertIndex indexes layer 0
    indexed_tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    for proj_name, mod in ref_projs.items():
        base = f"model.layers.0.mlp.switch_mlp.{proj_name}"
        indexed_tensors[f"{base}.weight"] = _serialize_mx_array(mod.weight)
        indexed_tensors[f"{base}.scales"] = _serialize_mx_array(mod.scales)
        indexed_tensors[f"{base}.biases"] = _serialize_mx_array(mod.biases)

    ref_model = _HybridMoEModel(SimpleNamespace(**config))
    ref_model.layers_list[0].mlp.switch_mlp = _RefSwitchGLU(
        ref_projs["gate_proj"], ref_projs["up_proj"], ref_projs["down_proj"]
    )
    # Quantize pinned dense/shared_expert linears; keep router unquantized in bf16
    ref_model.layers_list[0].mlp.gate.weight = (
        mx.random.normal((num_experts, dim), dtype=mx.bfloat16) * 0.1
    )
    for mlp_mod in (ref_model.layers_list[0].mlp.shared_expert, ref_model.layers_list[1].mlp):
        for p_name, shape in (("gate_proj", (hidden, dim)), ("up_proj", (hidden, dim)), ("down_proj", (dim, hidden))):
            getattr(mlp_mod, p_name).weight = mx.random.normal(shape, dtype=mx.bfloat16) * 0.05
    nn.quantize(
        ref_model,
        group_size=64,
        bits=4,
        mode="affine",
        class_predicate=lambda p, m: hasattr(m, "to_quantized") and not p.endswith(".gate"),
    )
    mx.eval(ref_model.parameters())

    # Serialize all pinned parameters (everything except routed switch_mlp)
    from mlx.utils import tree_flatten  # type: ignore[import-not-found]

    for key, arr in tree_flatten(ref_model.parameters()):
        if ".switch_mlp." in key:
            continue
        indexed_tensors[key] = _serialize_mx_array(arr)

    shard_path = os.path.join(tmpdir, "model-00001-of-00001.safetensors")
    _write_safetensors(shard_path, indexed_tensors)
    return ref_model, config


@unittest.skipUnless(_HAS_MLX, "mlx.core not installed in this Python environment")
class TestMlxBitExactParityAndPinnedLoader(unittest.TestCase):
    """Bit-exact MLX parity tests for patch_mlx_lm_moe_model and load_ssd_moe_model."""

    def test_patched_switch_evaluates_prefill_in_io_sized_expert_batches(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            model, _ = _build_hybrid_checkpoint(tmpdir)
            index = SafeTensorsExpertIndex.from_directory(tmpdir)
            x = mx.ones((4, 64), dtype=mx.bfloat16)
            routes = mx.arange(4).reshape((4, 1))
            expected = model.layers[0].mlp.switch_mlp(x, routes)
            mx.eval(expected)

            with ExpertStreamer(index, ram_budget_bytes=index.per_expert_bytes,
                                io_workers=2, direct_io=False) as streamer:
                patch_mlx_lm_moe_model(model, streamer)
                with mock.patch.object(streamer, "get_experts", wraps=streamer.get_experts) as fetch:
                    actual = model.layers[0].mlp.switch_mlp(x, routes)
                    mx.eval(actual)
                self.assertTrue(mx.array_equal(actual, expected).item())
                self.assertEqual([call.args[1] for call in fetch.call_args_list], [[0, 1], [2, 3]])

    def test_multilayer_patched_model_triggers_intra_and_inter_layer_prefetch_bit_exact(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mx.random.seed(777)
            dim, hidden, num_experts = 64, 128, 6
            tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
            ref_switches: list[_RefSwitchGLU] = []
            for lidx in (0, 1):
                projs = {}
                for proj_name, shape in (
                    ("gate_proj", (num_experts, hidden, dim)),
                    ("up_proj", (num_experts, hidden, dim)),
                    ("down_proj", (num_experts, dim, hidden)),
                ):
                    w_fp = mx.random.normal(shape, dtype=mx.bfloat16) * 0.05
                    wq, sq, bq = mx.quantize(w_fp, group_size=64, bits=4, mode="affine")
                    mx.eval(wq, sq, bq)
                    projs[proj_name] = _RefQuantizedSwitchLinear(wq, sq, bq, bits=4, group_size=64, mode="affine")
                    base = f"model.layers.{lidx}.mlp.switch_mlp.{proj_name}"
                    tensors[f"{base}.weight"] = _serialize_mx_array(wq)
                    tensors[f"{base}.scales"] = _serialize_mx_array(sq)
                    tensors[f"{base}.biases"] = _serialize_mx_array(bq)
                ref_switches.append(_RefSwitchGLU(projs["gate_proj"], projs["up_proj"], projs["down_proj"]))

            with open(os.path.join(tmpdir, "config.json"), "w", encoding="utf-8") as cf:
                json.dump({"quantization": {"bits": 4, "group_size": 64, "mode": "affine"}}, cf)
            _write_safetensors(os.path.join(tmpdir, "model-00001-of-00001.safetensors"), tensors)
            index = SafeTensorsExpertIndex.from_directory(tmpdir, allow_symlinks=False)

            model = SimpleNamespace(
                layers=[
                    SimpleNamespace(mlp=SimpleNamespace(switch_mlp=ref_switches[0])),
                    SimpleNamespace(mlp=SimpleNamespace(switch_mlp=ref_switches[1])),
                ]
            )
            x_multi = mx.random.normal((4, dim), dtype=mx.bfloat16)
            routes_multi_l0 = mx.array([[0], [1], [2], [3]], dtype=mx.int32)
            routes_multi_l1 = mx.array([[2], [3], [4], [5]], dtype=mx.int32)
            x_single = mx.random.normal((2, dim), dtype=mx.bfloat16)
            routes_single_l0 = mx.array([[0], [1]], dtype=mx.int32)
            routes_single_l1 = mx.array([[2], [3]], dtype=mx.int32)
            mx.eval(x_multi, routes_multi_l0, routes_multi_l1, x_single, routes_single_l0, routes_single_l1)

            ref_multi_0 = ref_switches[0](x_multi, routes_multi_l0)
            ref_multi_1 = ref_switches[1](ref_multi_0.squeeze(-2), routes_multi_l1)
            ref_single_0 = ref_switches[0](x_single, routes_single_l0)
            ref_single_1 = ref_switches[1](ref_single_0.squeeze(-2), routes_single_l1)
            mx.eval(ref_multi_0, ref_multi_1, ref_single_0, ref_single_1)

            with ExpertStreamer(index, ram_budget_bytes=0, io_workers=2, direct_io=False) as streamer:
                patched = patch_mlx_lm_moe_model(model, streamer, bits=4, group_size=64, mode="affine")
                self.assertEqual(patched, 2)
                sw0 = model.layers[0].mlp.switch_mlp
                sw1 = model.layers[1].mlp.switch_mlp
                self.assertEqual(sw0.next_layer_idx, 1)
                self.assertIsNone(sw1.next_layer_idx)

                # Pass 1 (multi-batch): intra-layer next-batch prefetch activates and predictor records layer 1
                out_m0 = sw0(x_multi, routes_multi_l0, sync_eval=True)
                out_m1 = sw1(out_m0.squeeze(-2), routes_multi_l1, sync_eval=True)
                self.assertGreater(streamer.stats.prefetch_submitted, 0)
                self.assertEqual(
                    float(mx.max(mx.abs(out_m1.astype(mx.float32) - ref_multi_1.astype(mx.float32))).item()),
                    0.0,
                )
                self.assertTrue(bool(mx.array_equal(out_m1, ref_multi_1).item()))

                # Pass 2 (single-batch per layer): pure inter-layer predictor prefetch (layer 0 -> layer 1)
                streamer.reset_stats()
                out_s0 = sw0(x_single, routes_single_l0, sync_eval=True)
                out_s1 = sw1(out_s0.squeeze(-2), routes_single_l1, sync_eval=True)
                self.assertGreater(streamer.stats.prefetch_submitted, 0)
                self.assertGreater(
                    streamer.stats.prefetch_ready_on_use + streamer.stats.prefetch_waited_on_use,
                    0,
                )
                self.assertEqual(
                    float(mx.max(mx.abs(out_s1.astype(mx.float32) - ref_single_1.astype(mx.float32))).item()),
                    0.0,
                )
                self.assertTrue(bool(mx.array_equal(out_s1, ref_single_1).item()))

    def test_patch_mlx_lm_moe_model_bit_exact_parity_and_shared_expert_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ref_model, _ = _build_hybrid_checkpoint(tmpdir)
            index = SafeTensorsExpertIndex.from_directory(tmpdir, allow_symlinks=False)
            self.assertEqual(index.layer_indices, [0])

            x_decode = mx.random.normal((1, 1, 64), dtype=mx.bfloat16)
            x_prefill = mx.random.normal((2, 4, 64), dtype=mx.bfloat16)
            mx.eval(x_decode, x_prefill)

            y_ref_decode = ref_model(x_decode)
            y_ref_prefill = ref_model(x_prefill)
            mx.eval(y_ref_decode, y_ref_prefill)

            orig_shared = ref_model.layers[0].mlp.shared_expert
            orig_dense = ref_model.layers[1].mlp

            with ExpertStreamer(index, ram_budget_bytes=4 * 1024 * 1024, direct_io=False) as streamer:
                patched = patch_mlx_lm_moe_model(
                    ref_model, streamer, bits=4, group_size=64, mode="affine"
                )
                self.assertEqual(patched, 1)
                self.assertIsInstance(ref_model.layers[0].mlp.switch_mlp, StreamedSwitchGLU)
                self.assertIs(ref_model.layers[0].mlp.shared_expert, orig_shared)
                self.assertIs(ref_model.layers[1].mlp, orig_dense)

                from mlx.utils import tree_flatten  # type: ignore[import-not-found]

                param_keys = {k for k, _ in tree_flatten(ref_model.parameters())}
                self.assertFalse(any("switch_mlp" in k for k in param_keys))
                self.assertTrue(any("shared_expert" in k for k in param_keys))

                for label, x_in, y_ref in (
                    ("decode", x_decode, y_ref_decode),
                    ("prefill", x_prefill, y_ref_prefill),
                ):
                    with self.subTest(label=label):
                        y_stream = ref_model(x_in)
                        mx.eval(y_stream)
                        max_abs_diff = float(
                            mx.max(mx.abs(y_stream.astype(mx.float32) - y_ref.astype(mx.float32))).item()
                        )
                        self.assertEqual(max_abs_diff, 0.0)
                        self.assertTrue(bool(mx.array_equal(y_stream, y_ref).item()))

    def test_load_ssd_moe_model_loads_pinned_only_and_matches_reference_bit_exact(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ref_model, config = _build_hybrid_checkpoint(tmpdir, seed=456)
            x = mx.random.normal((1, 3, 64), dtype=mx.bfloat16)
            mx.eval(x)
            y_ref = ref_model(x)
            mx.eval(y_ref)

            seen_loaded_keys: list[str] = []

            class _RecordingHybridModel(_HybridMoEModel):
                def load_weights(self, weights, strict=True):
                    seen_loaded_keys.extend(k for k, _ in weights)
                    return super().load_weights(weights, strict=strict)

            class _ArgsFactory:
                @staticmethod
                def from_dict(cfg):
                    return SimpleNamespace(**cfg)

            fake_utils = SimpleNamespace(
                load_config=lambda p: json.loads((Path(p) / "config.json").read_text(encoding="utf-8")),
                _get_classes=lambda config: (_RecordingHybridModel, _ArgsFactory),
                load_tokenizer=lambda p, tc, eos_token_ids=None: {"tokenizer_dir": str(p)},
                _download=lambda repo_id, revision=None: Path(repo_id),
            )
            fake_mlx_lm = SimpleNamespace(utils=fake_utils)

            mx_load_spy = mock.MagicMock(side_effect=AssertionError("mx.load must never be called"))
            with (
                mock.patch.dict(sys.modules, {"mlx_lm": fake_mlx_lm, "mlx_lm.utils": fake_utils}),
                mock.patch.object(mx, "load", mx_load_spy),
            ):
                model, tokenizer, streamer = load_ssd_moe_model(
                    tmpdir,
                    expert_memory_bytes=4 * 1024 * 1024,
                    io_workers=2,
                )
            mx_load_spy.assert_not_called()
            try:
                self.assertEqual(tokenizer, {"tokenizer_dir": tmpdir})
                self.assertTrue(seen_loaded_keys)
                self.assertFalse(any(is_routed_expert_tensor_name(k) for k in seen_loaded_keys))
                self.assertTrue(any("shared_expert" in k for k in seen_loaded_keys))
                self.assertGreater(streamer.open_fd_count, 0)

                y_stream = model(x)
                mx.eval(y_stream)
                max_abs_diff = float(
                    mx.max(mx.abs(y_stream.astype(mx.float32) - y_ref.astype(mx.float32))).item()
                )
                self.assertEqual(max_abs_diff, 0.0)
                self.assertTrue(bool(mx.array_equal(y_stream, y_ref).item()))
            finally:
                streamer.close()
            self.assertTrue(streamer.is_closed)
            self.assertEqual(streamer.open_fd_count, 0)

    def test_load_ssd_moe_model_closes_streamer_fds_on_init_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            _build_hybrid_checkpoint(tmpdir, seed=789)
            opened_fds: list[int] = []
            real_open = os.open

            def tracking_open(path: str, flags: int, *args: object, **kwargs: object) -> int:
                fd = real_open(path, flags, *args, **kwargs)
                if str(path).endswith(".safetensors"):
                    opened_fds.append(fd)
                return fd

            class _ArgsFactory:
                @staticmethod
                def from_dict(cfg):
                    return SimpleNamespace(**cfg)

            def failing_tokenizer(*_args: object, **_kwargs: object) -> None:
                raise RuntimeError("simulated tokenizer failure")

            fake_utils = SimpleNamespace(
                load_config=lambda p: json.loads((Path(p) / "config.json").read_text(encoding="utf-8")),
                _get_classes=lambda config: (_HybridMoEModel, _ArgsFactory),
                load_tokenizer=failing_tokenizer,
                _download=lambda repo_id, revision=None: Path(repo_id),
            )
            fake_mlx_lm = SimpleNamespace(utils=fake_utils)

            with (
                mock.patch.dict(sys.modules, {"mlx_lm": fake_mlx_lm, "mlx_lm.utils": fake_utils}),
                mock.patch("os.open", side_effect=tracking_open),
            ):
                with self.assertRaisesRegex(RuntimeError, "simulated tokenizer failure"):
                    load_ssd_moe_model(tmpdir, expert_memory_bytes=4 * 1024 * 1024)

            self.assertGreaterEqual(len(opened_fds), 1)
            for fd in opened_fds:
                with self.assertRaises(OSError) as fd_ctx:
                    os.fstat(fd)
                self.assertEqual(fd_ctx.exception.errno, errno.EBADF)

    def test_load_ssd_moe_model_unsupported_pinned_dtype_never_calls_mx_load_and_closes_fds(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            _, config = _build_hybrid_checkpoint(tmpdir, seed=901)
            extra_shard = os.path.join(tmpdir, "model-00002-of-00002.safetensors")
            _write_safetensors(
                extra_shard,
                {"extra.unsupported.weight": ("F64", (2,), bytes(16))},
            )
            opened_fds: list[int] = []
            real_open = os.open

            def tracking_open(path: str, flags: int, *args: object, **kwargs: object) -> int:
                fd = real_open(path, flags, *args, **kwargs)
                if str(path).endswith(".safetensors"):
                    opened_fds.append(fd)
                return fd

            class _ArgsFactory:
                @staticmethod
                def from_dict(cfg):
                    return SimpleNamespace(**cfg)

            fake_utils = SimpleNamespace(
                load_config=lambda _p: dict(config),
                _get_classes=lambda config: (_HybridMoEModel, _ArgsFactory),
                load_tokenizer=lambda p, tc, eos_token_ids=None: {"tokenizer_dir": str(p)},
                _download=lambda repo_id, revision=None: Path(repo_id),
            )
            fake_mlx_lm = SimpleNamespace(utils=fake_utils)
            mx_load_spy = mock.MagicMock(side_effect=AssertionError("mx.load must never be called"))

            with (
                mock.patch.dict(sys.modules, {"mlx_lm": fake_mlx_lm, "mlx_lm.utils": fake_utils}),
                mock.patch.object(mx, "load", mx_load_spy),
                mock.patch("os.open", side_effect=tracking_open),
            ):
                with self.assertRaisesRegex(SsdMoeRuntimeError, "Unsupported safetensors dtype"):
                    load_ssd_moe_model(tmpdir, expert_memory_bytes=4 * 1024 * 1024)

            mx_load_spy.assert_not_called()
            self.assertGreaterEqual(len(opened_fds), 1)
            for fd in opened_fds:
                with self.assertRaises(OSError) as fd_ctx:
                    os.fstat(fd)
                self.assertEqual(fd_ctx.exception.errno, errno.EBADF)

    def test_load_ssd_moe_model_shard_swap_before_pinned_load_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            _, config = _build_hybrid_checkpoint(tmpdir, seed=902)
            shard_path = os.path.join(tmpdir, "model-00001-of-00001.safetensors")
            opened_fds: list[int] = []
            real_open = os.open

            def tracking_open(path: str, flags: int, *args: object, **kwargs: object) -> int:
                fd = real_open(path, flags, *args, **kwargs)
                if str(path).endswith(".safetensors"):
                    opened_fds.append(fd)
                return fd

            def swapping_load_config(_p: object) -> dict[str, object]:
                # Simulate a TOCTOU shard swap after ExpertStreamer init and before _load_pinned_weights
                replacement = os.path.join(tmpdir, "swapped.tmp")
                _write_safetensors(replacement, {"model.norm.weight": ("F32", (2,), bytes(8))})
                os.replace(replacement, shard_path)
                return dict(config)

            class _ArgsFactory:
                @staticmethod
                def from_dict(cfg):
                    return SimpleNamespace(**cfg)

            fake_utils = SimpleNamespace(
                load_config=swapping_load_config,
                _get_classes=lambda config: (_HybridMoEModel, _ArgsFactory),
                load_tokenizer=lambda p, tc, eos_token_ids=None: {"tokenizer_dir": str(p)},
                _download=lambda repo_id, revision=None: Path(repo_id),
            )
            fake_mlx_lm = SimpleNamespace(utils=fake_utils)
            mx_load_spy = mock.MagicMock(side_effect=AssertionError("mx.load must never be called"))

            with (
                mock.patch.dict(sys.modules, {"mlx_lm": fake_mlx_lm, "mlx_lm.utils": fake_utils}),
                mock.patch.object(mx, "load", mx_load_spy),
                mock.patch("os.open", side_effect=tracking_open),
            ):
                with self.assertRaisesRegex(SsdMoeRuntimeError, "Shard changed since indexing"):
                    load_ssd_moe_model(tmpdir, expert_memory_bytes=4 * 1024 * 1024)

            mx_load_spy.assert_not_called()
            self.assertGreaterEqual(len(opened_fds), 1)
            for fd in opened_fds:
                with self.assertRaises(OSError) as fd_ctx:
                    os.fstat(fd)
                self.assertEqual(fd_ctx.exception.errno, errno.EBADF)


@unittest.skipUnless(_HAS_MLX_LM, "mlx_lm not safely importable in this Python environment")
class TestRealMlxLmQwen3MoeBitExactParity(unittest.TestCase):
    """End-to-end bit-exact parity against real mlx_lm.models.qwen3_moe.Model + SwitchGLU."""

    def test_server_loads_qwen3_moe_with_mixed_quantization(self) -> None:
        from mlx.utils import tree_flatten  # type: ignore[import-not-found]
        from mlx_lm import server
        from mlx_lm.models import qwen3_moe  # type: ignore[import-not-found]

        mx.random.seed(2026)
        config = {
            "model_type": "qwen3_moe",
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "intermediate_size": 128,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "mlp_only_layers": [],
            "rms_norm_eps": 1e-6,
            "vocab_size": 128,
            "rope_theta": 10000.0,
            "max_position_embeddings": 256,
            "tie_word_embeddings": False,
            "decoder_sparse_step": 1,
            "moe_intermediate_size": 128,
            "num_experts_per_tok": 2,
            "num_experts": 4,
            "norm_topk_prob": True,
            "quantization": {"bits": 4, "group_size": 64, "mode": "affine"},
        }

        gate_projection = "model.layers.0.mlp.switch_mlp.gate_proj"
        gate_settings = {"bits": 8, "group_size": 64, "mode": "affine"}
        config["quantization"][gate_projection] = gate_settings
        ref_model = qwen3_moe.Model(qwen3_moe.ModelArgs.from_dict(config))
        nn.quantize(
            ref_model, group_size=64, bits=4, mode="affine",
            class_predicate=lambda path, module: (
                gate_settings if path == gate_projection else hasattr(module, "to_quantized")
            ),
        )
        # Cast float32 parameters/scales/biases to bf16 to match real MLX checkpoints
        ref_model.set_dtype(mx.bfloat16)
        mx.eval(ref_model.parameters())
        ref_model.eval()

        tokens = mx.array([[1, 7, 42]], dtype=mx.int32)
        logits_ref = ref_model(tokens)
        mx.eval(logits_ref)

        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "config.json"), "w", encoding="utf-8") as cf:
                json.dump(config, cf)

            tensors = {k: _serialize_mx_array(v) for k, v in tree_flatten(ref_model.parameters())}
            _write_safetensors(os.path.join(tmpdir, "model-00001-of-00001.safetensors"), tensors)

            args = SimpleNamespace(
                model=tmpdir, adapter_path=None, draft_model=None, pipeline=False,
                trust_remote_code=False, chat_template=None, use_default_chat_template=False,
            )
            loaded_streamers = []

            def load_default():
                provider = server.ModelProvider(args)
                if hasattr(provider, "load_default"):
                    provider.load_default()
                model = provider.model
                self.assertEqual(provider.tokenizer, "fake-tok")
                self.assertEqual(len(model.layers), 2)
                for lidx, layer in enumerate(model.layers):
                    self.assertIsInstance(layer.mlp.switch_mlp, StreamedSwitchGLU)
                    self.assertEqual(layer.mlp.switch_mlp.layer_idx, lidx)
                loaded_streamers.append(model.layers[0].mlp.switch_mlp.streamer)

                param_keys = {k for k, _ in tree_flatten(model.parameters())}
                self.assertFalse(any(is_routed_expert_tensor_name(k) for k in param_keys))

                logits_stream = model(tokens)
                mx.eval(logits_stream)
                max_abs_diff = float(
                    mx.max(mx.abs(logits_stream.astype(mx.float32) - logits_ref.astype(mx.float32))).item()
                )
                self.assertEqual(max_abs_diff, 0.0)
                self.assertTrue(bool(mx.array_equal(logits_stream, logits_ref).item()))
            with (
                mock.patch.object(server, "main", load_default),
                mock.patch("mlx_lm.utils.load_tokenizer", return_value="fake-tok"),
            ):
                main([
                    "--expected-ssd-moe-fingerprint", identity()["fingerprint"],
                    "--ssd-moe-expert-memory-bytes", str(4 * 1024 * 1024),
                ])
            self.assertEqual(len(loaded_streamers), 1)
            streamer = loaded_streamers[0]
            self.assertTrue(streamer.is_closed)
            self.assertEqual(streamer.open_fd_count, 0)


if __name__ == "__main__":
    unittest.main()
