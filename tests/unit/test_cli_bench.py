import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from mlx_agent import __version__, bench_cli, cli
from mlx_agent.bench import BenchError
from mlx_agent.host import HostInventory
from tests.unit.test_bench import FakeStreamingRuntime


def run(argv, inspect=None):
    output = io.StringIO()
    with redirect_stdout(output), patch("mlx_agent.host.HostInventory.inspect", side_effect=inspect,
                                        return_value=(HostInventory(chip="Apple M4"), [])):
        code = cli.main(argv)
    return code, output.getvalue()


class _Evidence:
    def to_dict(self):
        return {"strength": "runtime_measured"}


class _Measurement:
    repo, runtime, runs, decode_toks, spread_pct = "org/model", "mlx_lm", 3, 41.5, 2.0

    def __init__(self, ttft_ms=None, prefill_toks=None, end_to_end_toks=None):
        self.ttft_ms, self.prefill_toks = ttft_ms, prefill_toks
        self.end_to_end_toks = end_to_end_toks
        self.measurement_method = "server_timings"

    def to_dict(self):
        return {"repo": self.repo, "decode_toks": self.decode_toks}

    def to_evidence(self, role):
        self.role = role
        return _Evidence()


class BenchCliTests(unittest.TestCase):
    def test_key_is_bound_to_an_explicit_loopback_origin(self):
        from mlx_agent.serving_access import create_access_key
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "key"
            create_access_key(path)
            for origin in (None, "https://example.org", "http://127.0.0.1:9999/path"):
                with self.assertRaises(ValueError):
                    bench_cli._bench_runtime_client("mlx_lm", origin, api_key_file=path)
            client = bench_cli._bench_runtime_client("mlx_lm", "http://127.0.0.1:9999", api_key_file=path)
            self.assertNotIn(path.read_text().strip(), repr(client))
            path.chmod(0o644)
            with self.assertRaises(ValueError):
                bench_cli._bench_runtime_client("mlx_lm", "http://127.0.0.1:9999", api_key_file=path)

    def test_mlx_lm_default_measures_only_the_selected_repo(self):
        primary = "mlx-community/Qwen3-0.6B-4bit"
        for args, selected in (([], primary), (["--repo", "org/other"], "org/other")):
            runtime = FakeStreamingRuntime(["org/other", primary], include_openai_usage=True)
            with self.subTest(args=args), patch("mlx_agent.bench_cli._bench_runtime_client", return_value=runtime):
                code, text = run(["bench", "run", "--runtime", "mlx_lm", "--runs", "1", "--json"] + args)
                self.assertEqual(code, 0, text)
                self.assertEqual(json.loads(text)["data"]["measurement"]["repo"], selected)

    def test_missing_primary_never_falls_back_to_another_model(self):
        runtime = FakeStreamingRuntime(["org/other"])
        with patch("mlx_agent.bench_cli._bench_runtime_client", return_value=runtime):
            code, text = run(["bench", "run", "--runtime", "mlx_lm", "--json"])
        self.assertNotEqual(code, 0)
        error = json.loads(text)["error"]
        self.assertEqual(error["code"], "model_not_serving")
        self.assertIn("mlx-community/Qwen3-0.6B-4bit", error["message"])
        self.assertIn("--repo", error["remediation"])
        self.assertEqual(runtime.calls, 0)

    def test_missing_repo_for_other_runtimes_stops_before_inventory(self):
        with patch("mlx_agent.bench_cli._bench_runtime_client") as client:
            for name in bench_cli._BENCH_RUNTIMES:
                if name == "mlx_lm":
                    continue
                with self.subTest(runtime=name):
                    code, text = run(["bench", "run", "--runtime", name, "--json"])
                    self.assertNotEqual(code, 0)
                    self.assertIn("--repo", json.loads(text)["error"]["message"])
            client.assert_not_called()

    def test_real_host_inventory_contract_reaches_the_exported_chip(self):
        def sysctl(command, **kwargs):
            return "Apple M4" if command[-1] == "machdep.cpu.brand_string" else b"8589934592"

        runtime = FakeStreamingRuntime(["org/model"], include_ollama_usage=True)
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(output), \
                patch("mlx_agent.host.subprocess.check_output", side_effect=sysctl), \
                patch("mlx_agent.verification._http_json_get", return_value={}), \
                patch("mlx_agent.bench_cli._bench_runtime_client", return_value=runtime):
            destination = Path(directory) / "export.jsonl"
            code = cli.main(["bench", "run", "--repo", "org/model", "--runtime", "ollama",
                             "--runs", "1", "--export", str(destination), "--json"])
            self.assertEqual(code, 0, output.getvalue())
            self.assertEqual(json.loads(output.getvalue())["data"]["measurement"]["chip"], "Apple M4")
            self.assertEqual(json.loads(destination.read_text())["chip"], "Apple M4")

    def test_runtime_clients_cover_every_supported_runtime(self):
        for name in bench_cli._BENCH_RUNTIMES:
            with self.subTest(name=name):
                self.assertIsNotNone(bench_cli._bench_runtime_client(name))
        with self.assertRaisesRegex(ValueError, "unsupported bench runtime: vllm"):
            bench_cli._bench_runtime_client("vllm")

    def test_run_reports_measurement_and_evidence(self):
        measurement = _Measurement(ttft_ms=120, prefill_toks=900.0)
        with patch("mlx_agent.bench.measure_runtime", return_value=measurement) as measure:
            code, text = run(["bench", "run", "--repo", "org/model", "--runtime", "mlx_lm", "--role", "coding", "--json"],
                             inspect=RuntimeError("no host"))
            self.assertEqual(0, code)
            self.assertIsNone(measure.call_args.kwargs["chip"])
            self.assertEqual({"measurement": {"repo": "org/model", "decode_toks": 41.5},
                              "evidence": {"strength": "runtime_measured"}}, json.loads(text)["data"])
            self.assertEqual("coding", measurement.role)
            code, text = run(["bench", "run", "--repo", "org/model", "--runtime", "mlx_lm"])
        self.assertEqual(["Bench: org/model on mlx_lm (3 runs)", "  decode:  41.5 tok/s (spread 2.0%)",
                          "  ttft:    120 ms", "  prefill: 900.0 tok/s", "  end-to-end: n/a",
                          "  method:  server_timings"], text.strip().splitlines())
        with patch("mlx_agent.bench.measure_runtime", return_value=_Measurement()):
            text = run(["bench", "run", "--repo", "org/model", "--runtime", "ollama"])[1]
        self.assertIn("  ttft:    n/a", text)
        self.assertIn("  prefill: n/a", text)

    def test_run_distinguishes_wall_clock_throughput_from_unavailable_decode(self):
        measurement = _Measurement(ttft_ms=250, end_to_end_toks=12.5)
        measurement.decode_toks = measurement.spread_pct = None
        measurement.measurement_method = "client_wall_clock"
        with patch("mlx_agent.bench.measure_runtime", return_value=measurement):
            code, text = run(["bench", "run", "--repo", "org/model", "--runtime", "mlx_lm"])
        self.assertEqual(code, 0)
        self.assertIn("  decode:  n/a", text)
        self.assertIn("  end-to-end: 12.5 tok/s", text)
        self.assertIn("  method:  client_wall_clock", text)
        self.assertNotIn("None tok/s", text)

    def test_run_can_export_an_anonymized_record(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch("mlx_agent.bench.measure_runtime", return_value=_Measurement()), \
                patch("mlx_agent.bench.export_record", return_value={"row": 1}) as record, \
                patch("mlx_agent.bench.append_export", return_value=Path(directory) / "bench.jsonl") as append:
            code, text = run(["bench", "run", "--repo", "org/model", "--runtime", "mlx_lm",
                              "--export", str(Path(directory) / "bench.jsonl"), "--json"])
        self.assertEqual(0, code)
        self.assertTrue(json.loads(text)["data"]["exported"].endswith("bench.jsonl"))
        self.assertEqual({"row": 1}, append.call_args.args[1])
        self.assertEqual(__version__, record.call_args.args[1])

    def test_run_failures_are_classified(self):
        for error, code in ((BenchError("runtime_unreachable", "no server", "Start it."), "runtime_unreachable"),
                            (ValueError("bad runs"), "invalid_arguments")):
            with self.subTest(code=code), patch("mlx_agent.bench.measure_runtime", side_effect=error):
                status, text = run(["bench", "run", "--repo", "org/model", "--runtime", "mlx_lm", "--json"])
                self.assertEqual((2, code), (status, json.loads(text)["error"]["code"]))
                status, text = run(["bench", "run", "--repo", "org/model", "--runtime", "mlx_lm"])
                self.assertTrue(text.startswith("bench failed [{0}]".format(code)))

    def test_aggregate_reads_export_files_and_can_write_the_result(self):
        with tempfile.TemporaryDirectory() as directory:
            exports = Path(directory) / "exports"
            exports.mkdir()
            out = Path(directory) / "aggregate.json"
            code, text = run(["bench", "aggregate", "--exports", str(exports), "--out", str(out)])
            self.assertEqual((0, "Aggregate: 0 entries from 0 export file(s) -> {0}".format(out)), (code, text.strip()))
            self.assertEqual([], json.loads(out.read_text())["entries"])
            code, text = run(["bench", "aggregate", "--exports", str(exports), "--json"])
            self.assertEqual({"entries": [], "sources": 0, "written": None}, json.loads(text)["data"])
            code, text = run(["bench", "aggregate", "--exports", str(exports / "missing"), "--json"])
        self.assertEqual((2, "invalid_arguments"), (code, json.loads(text)["error"]["code"]))


if __name__ == "__main__":
    unittest.main()


class ReplayCliTests(unittest.TestCase):
    def test_replay_has_samples_without_chat_evidence(self):
        args = ["bench", "run", "--repo", "org/model", "--runtime", "mlx_lm", "--workload", "replay",
                "--concurrency", "2", "--turns", "2", "--seed", "41", "--runs", "1",
                "--ttft-budget-ms", "200", "--latency-budget-ms", "1000", "--json"]
        with patch.object(bench_cli, "_bench_runtime_client", return_value=FakeStreamingRuntime(["org/model"])):
            code, raw = run(args)
        self.assertEqual(code, 0)
        data = json.loads(raw)["data"]
        self.assertIsNone(data["evidence"])
        self.assertEqual(data["measurement"]["replay"]["sample_count"], 4)
        self.assertEqual(data["measurement"]["replay"]["seed"], 41)
        self.assertEqual(run(args + ["--export", "unexpected.jsonl"])[0], 2)
