import io
import json
import threading
import time
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from socketserver import TCPServer
from unittest.mock import patch

from mlx_agent import cli
from mlx_agent.bench import (
    BENCH_PROBE_ID,
    BENCH_PROMPT,
    BenchError,
    _timed_run,
    measure_runtime,
    validate_bench_bounds,
)
from mlx_agent.verification import EvidenceStrength, VerificationStatus


class FakeClock:
    def __init__(self, step=0.05):
        self.value = 1000.0
        self.step = step

    def __call__(self):
        self.value += self.step
        return self.value


class FakeStreamingRuntime:
    name = "fake-stream"

    def __init__(self, installed, events=None, include_ollama_usage=False,
                 include_openai_usage=False):
        self.installed = list(installed)
        self.events = events if events is not None else [
            {"choices": [{"delta": {"content": "word"}}]} for _ in range(10)
        ]
        self.include_ollama_usage = include_ollama_usage
        self.include_openai_usage = include_openai_usage
        self.calls = 0

    def list_models(self):
        return list(self.installed)

    def stream_generate(self, model, prompt, max_tokens, timeout=120.0):
        self.calls += 1
        for event in self.events:
            yield event
        if self.include_ollama_usage:
            yield {
                "message": {"content": ""},
                "done": True,
                "eval_count": 100,
                "eval_duration": int(2e9),
                "prompt_eval_count": 96,
                "prompt_eval_duration": int(0.5e9),
            }
        if self.include_openai_usage:
            yield {
                "choices": [{"delta": {}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 10},
            }


class NonStreamingRuntime:
    name = "no-stream"

    def list_models(self):
        return ["pub/model"]


class BenchBoundsTests(unittest.TestCase):
    def test_defaults_are_valid(self):
        validate_bench_bounds(3, 128, 120.0)

    def test_runs_out_of_range(self):
        with self.assertRaises(ValueError):
            validate_bench_bounds(0, 128, 120.0)
        with self.assertRaises(ValueError):
            validate_bench_bounds(11, 128, 120.0)

    def test_gen_tokens_out_of_range(self):
        with self.assertRaises(ValueError):
            validate_bench_bounds(3, 8, 120.0)

    def test_timeout_out_of_range(self):
        with self.assertRaises(ValueError):
            validate_bench_bounds(3, 128, 0.1)


class BenchMeasurementTests(unittest.TestCase):
    def test_system_workloads_share_only_instruction_segments_and_allow_batching(self):
        from mlx_agent.bench import mixed_messages, workload_prompt
        from mlx_agent.shared_prefix_cache import eligible_prefix
        from mlx_agent.verification import _chat_request_payload
        first, second = (workload_prompt("system-prefix", i, "a") for i in (0, 1))
        self.assertEqual(first[0], second[0])
        self.assertNotEqual(first[1], second[1])
        self.assertNotEqual(first[0], workload_prompt("system-prefix", 0, "b")[0])
        self.assertEqual(eligible_prefix([1, 2, 3], [[1, 2], [3]], ["system", "user"], [1, 2, 4], first), (1, 2))
        self.assertNotIn("seed", _chat_request_payload("model", first, 16, seed=None))
        self.assertEqual(_chat_request_payload("model", first, 16)["seed"], 0)
        for category in ("shared", "short", "unique"):
            a, b = (mixed_messages("a", category, index, 1, str(index)) for index in (1, 2))
            self.assertEqual(a[0] == b[0], category == "shared")
            self.assertEqual(len(a), 1 if category == "short" else 2)

    def test_model_not_serving_is_classified(self):
        runtime = FakeStreamingRuntime(["other/model"])
        with self.assertRaises(BenchError) as caught:
            measure_runtime("pub/model", runtime)
        self.assertEqual(caught.exception.code, "model_not_serving")

    def test_unsupported_runtime_is_classified(self):
        with self.assertRaises(BenchError) as caught:
            measure_runtime("pub/model", NonStreamingRuntime())
        self.assertEqual(caught.exception.code, "unsupported_runtime")

    def test_invalid_repo_is_classified(self):
        with self.assertRaises(BenchError) as caught:
            measure_runtime("  ", FakeStreamingRuntime(["pub/model"]))
        self.assertEqual(caught.exception.code, "invalid_repo")

    def test_stream_without_token_usage_reports_latency_only(self):
        clock = FakeClock(step=0.05)
        runtime = FakeStreamingRuntime(["pub/model"])
        measurement = measure_runtime(
            "pub/model", runtime, runs=2, gen_tokens=64, timeout=120.0,
            chip="Apple M5 Max", clock=clock,
        )
        self.assertEqual(measurement.runs, 2)
        self.assertEqual(measurement.runtime, "fake-stream")
        self.assertIsNone(measurement.decode_toks)
        self.assertIsNone(measurement.end_to_end_toks)
        self.assertIsNone(measurement.prompt_tokens)
        self.assertEqual(measurement.measurement_method, "latency_only")
        self.assertIsNotNone(measurement.ttft_ms)
        self.assertEqual(measurement.chip, "Apple M5 Max")
        self.assertEqual(len(measurement.samples), 2)
        self.assertEqual(runtime.calls, 3)

    def test_ollama_usage_fields_drive_measurement(self):
        clock = FakeClock(step=0.01)
        runtime = FakeStreamingRuntime(["pub/model"], include_ollama_usage=True)
        measurement = measure_runtime(
            "pub/model", runtime, runs=1, gen_tokens=128, timeout=120.0, clock=clock
        )
        self.assertEqual(measurement.decode_toks, 50.0)
        self.assertEqual(measurement.prefill_toks, 192.0)

    def test_openai_usage_does_not_turn_ttft_into_prefill_speed(self):
        clock = FakeClock(step=0.05)
        runtime = FakeStreamingRuntime(["pub/model"], include_openai_usage=True)
        measurement = measure_runtime(
            "pub/model", runtime, runs=1, gen_tokens=64, timeout=120.0, clock=clock
        )
        self.assertEqual(measurement.prompt_tokens, 120)
        self.assertEqual(measurement.samples[0]["prompt_tokens"], 120)
        self.assertIsNone(measurement.decode_toks)
        self.assertIsNone(measurement.prefill_toks)
        self.assertGreater(measurement.end_to_end_toks, 0)
        self.assertEqual(measurement.measurement_method, "client_wall_clock")

    def test_empty_stream_is_classified(self):
        runtime = FakeStreamingRuntime(["pub/model"], events=[])
        with self.assertRaises(BenchError) as caught:
            measure_runtime("pub/model", runtime, runs=1, timeout=120.0)
        self.assertEqual(caught.exception.code, "empty_stream")

    def test_evidence_uses_runtime_measured_strength(self):
        clock = FakeClock()
        runtime = FakeStreamingRuntime(["pub/model"])
        measurement = measure_runtime(
            "pub/model", runtime, runs=1, timeout=120.0, clock=clock
        )
        evidence = measurement.to_evidence(role="coding")
        self.assertEqual(evidence.strength, EvidenceStrength.RUNTIME_MEASURED)
        self.assertEqual(evidence.status, VerificationStatus.VERIFIED)
        self.assertEqual(evidence.details["probe_id"], BENCH_PROBE_ID)
        record = evidence.to_dict()
        self.assertEqual(record["strength"], "runtime_measured")
        self.assertEqual(record["details"]["outcome"], "measured")

    def test_spread_is_unknown_without_decode_timing(self):
        clock = FakeClock()
        runtime = FakeStreamingRuntime(["pub/model"])
        measurement = measure_runtime(
            "pub/model", runtime, runs=1, timeout=120.0, clock=clock
        )
        self.assertIsNone(measurement.spread_pct)


class ManualClock:
    value = 0.0

    def __call__(self):
        return self.value


class TimedRuntime:
    name = "timed-runtime"

    def __init__(self, clock, events, elapsed=2.0):
        self.clock, self.events, self.elapsed = clock, events, elapsed
        self.timeouts = []

    def list_models(self):
        return ["pub/model"]

    def stream_generate(self, model, prompt, max_tokens, timeout):
        self.timeouts.append(timeout)
        started = self.clock.value
        for offset, event in self.events:
            self.clock.value = started + offset
            yield event
        self.clock.value = started + self.elapsed


class MetricIntegrityTests(unittest.TestCase):
    def sample(self, events, elapsed=2.0):
        clock = ManualClock()
        runtime = TimedRuntime(clock, events, elapsed)
        return _timed_run(runtime.stream_generate, "pub/model", 128, 10.0, clock)

    def test_multi_token_chunks_use_reported_completion_count_and_full_elapsed(self):
        sample = self.sample([
            (0.5, {"choices": [{"delta": {"content": "many tokens in this chunk"}}]}),
            (1.5, {"choices": [{"delta": {"content": " and more"}}]}),
            (2.0, {"choices": [], "usage": {"completion_tokens": 20, "prompt_tokens": 120}}),
        ])
        self.assertIsNone(sample["decode_toks"])
        self.assertIsNone(sample["prefill_toks"])
        self.assertEqual(sample["end_to_end_toks"], 10.0)
        self.assertEqual(sample["ttft_ms"], 500.0)
        self.assertEqual(sample["elapsed_ms"], 2000.0)
        self.assertEqual(sample["completion_tokens"], 20)

    def test_partial_usage_is_merged_without_losing_counts(self):
        sample = self.sample([
            (0.5, {"choices": [{"delta": {"content": "reply"}}], "usage": {"completion_tokens": 8}}),
            (1.0, {"choices": [], "usage": {"prompt_tokens": 80}}),
        ])
        self.assertEqual(sample["end_to_end_toks"], 4.0)
        self.assertEqual(sample["prompt_tokens"], 80)

    def test_invalid_counts_never_manufacture_token_rates(self):
        for value in (True, -1, 1.5, float("nan"), float("inf"), "12", 10 ** 1000):
            with self.subTest(value=value):
                sample = self.sample([(0.5, {
                    "choices": [{"delta": {"content": "reply"}}],
                    "usage": {"completion_tokens": value, "prompt_tokens": value},
                    "eval_count": value, "eval_duration": 1e9,
                })])
                self.assertIsNone(sample["decode_toks"])
                self.assertIsNone(sample["end_to_end_toks"])
                self.assertIsNone(sample["prompt_tokens"])

    def test_stage_timings_are_separate_from_client_elapsed(self):
        sample = self.sample([(0.5, {
            "message": {"content": "reply"}, "eval_count": 20, "eval_duration": 1e9,
            "prompt_eval_count": 100, "prompt_eval_duration": 0.25e9,
        })])
        self.assertEqual(sample["decode_toks"], 20.0)
        self.assertEqual(sample["prefill_toks"], 400.0)
        self.assertEqual(sample["end_to_end_toks"], 10.0)
        self.assertEqual(sample["measurement_method"], "server_timings")

    def test_invalid_stage_durations_remain_unknown(self):
        for value in (True, 0, -1, float("nan"), float("inf"), 10 ** 1000, 1e-300):
            with self.subTest(value=value):
                sample = self.sample([(0.5, {"message": {"content": "reply"},
                    "eval_count": 20, "eval_duration": value,
                    "prompt_eval_count": 100, "prompt_eval_duration": value})])
                self.assertIsNone(sample["decode_toks"])
                self.assertIsNone(sample["prefill_toks"])
                self.assertEqual(sample["end_to_end_toks"], 10.0)

    def test_prompt_usage_without_output_is_an_empty_stream(self):
        with self.assertRaises(BenchError) as caught:
            self.sample([(0.5, {"choices": [], "usage": {"prompt_tokens": 80}})])
        self.assertEqual(caught.exception.code, "empty_stream")

    def test_cached_prompt_tokens_are_excluded_from_uncached_prefill_rate(self):
        sample = self.sample([(0.5, {"message": {"content": "reply"},
            "prompt_eval_count": 100, "prompt_eval_cached_count": 80,
            "prompt_eval_duration": 0.25e9})])
        self.assertEqual(sample["prompt_tokens"], 100)
        self.assertEqual(sample["prefill_toks"], 80.0)
        self.assertEqual(sample["usage"]["prompt_eval_cached_count"], 80)

    def test_inconsistent_cached_prompt_count_has_no_prefill_rate(self):
        sample = self.sample([(0.5, {"message": {"content": "reply"},
            "prompt_eval_count": 100, "prompt_eval_cached_count": 120,
            "prompt_eval_duration": 0.25e9})])
        self.assertIsNone(sample["prefill_toks"])
        self.assertIsNone(sample["cached_tokens"])

    def test_malformed_cached_count_does_not_become_an_uncached_prompt(self):
        for cached in (True, -1, "80", 1.5, float("nan")):
            with self.subTest(cached=cached):
                sample = self.sample([(0.5, {"message": {"content": "reply"},
                    "prompt_eval_count": 100, "prompt_eval_cached_count": cached,
                    "prompt_eval_duration": 0.25e9})])
                self.assertIsNone(sample["cached_tokens"])
                self.assertIsNone(sample["prefill_toks"])

    def test_zero_completion_is_distinct_from_missing_usage(self):
        sample = self.sample([(0.5, {"choices": [], "usage": {"completion_tokens": 0, "prompt_tokens": 80}})])
        self.assertEqual(sample["completion_tokens"], 0)
        self.assertEqual(sample["end_to_end_toks"], 0.0)
        self.assertIsNone(sample["ttft_ms"])
        self.assertIsNone(sample["decode_toks"])

    def test_complementary_stage_samples_export_as_mixed_measurement(self):
        from mlx_agent.bench import export_record

        class PartialStages(TimedRuntime):
            calls = 0

            def stream_generate(self, *args, **kwargs):
                self.calls += 1
                usage = ({"prompt_eval_count": 80, "prompt_eval_duration": 1e9}
                         if self.calls == 3 else {"eval_count": 20, "eval_duration": 1e9})
                self.events = [(0.5, {"message": {"content": "reply"}, **usage})]
                yield from super().stream_generate(*args, **kwargs)

        clock = ManualClock()
        result = measure_runtime("pub/model", PartialStages(clock, [], elapsed=1), runs=2,
                                 timeout=10, clock=clock, chip="Apple M5 Max")
        self.assertIsNone(result.decode_toks)
        self.assertIsNone(result.prefill_toks)
        self.assertEqual(result.measurement_method, "mixed")
        self.assertEqual(export_record(result, "0.11.1")["measurement_method"], "mixed")

    def test_warmup_and_samples_share_one_total_deadline(self):
        clock = ManualClock()
        runtime = TimedRuntime(clock, [(0.1, {"message": {"content": "reply"}})], elapsed=0.2)
        measure_runtime("pub/model", runtime, runs=3, timeout=1.0, clock=clock)
        self.assertEqual(len(runtime.timeouts), 4)
        self.assertAlmostEqual(runtime.timeouts[0], 0.25)
        self.assertAlmostEqual(runtime.timeouts[1], 0.8 / 3)
        self.assertAlmostEqual(runtime.timeouts[2], 0.3)
        self.assertAlmostEqual(runtime.timeouts[3], 0.4)

    def test_stream_exceeding_its_deadline_fails_without_more_runs(self):
        clock = ManualClock()
        runtime = TimedRuntime(clock, [(2.0, {"message": {"content": "late"}})], elapsed=2.0)
        with self.assertRaises(BenchError) as caught:
            measure_runtime("pub/model", runtime, runs=1, timeout=1.0, clock=clock)
        self.assertEqual(caught.exception.code, "measurement_timeout")
        self.assertEqual(len(runtime.timeouts), 1)


def _shared_prefix(left, right):
    length = 0
    for a, b in zip(left, right):
        if a != b:
            break
        length += 1
    return length


class _LoopbackRuntime(ThreadingHTTPServer):
    """An OpenAI-compatible server that records each prompt and the peak number of open streams."""

    daemon_threads = True

    def __init__(self, delay=0.0, report_usage=True):
        super().__init__(("127.0.0.1", 0), _LoopbackHandler)
        self.prompts, self.lock, self.active, self.peak, self.delay = [], threading.Lock(), 0, 0, delay
        self.report_usage = report_usage

    def server_bind(self):
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


class _LoopbackHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        body = json.dumps({"data": [{"id": "org/model"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        prompt = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["messages"][-1]["content"]
        server = self.server
        with server.lock:
            # Like a prompt cache: reuse the longest prefix shared with an earlier prompt, at 4 characters a token.
            cached = max((_shared_prefix(prompt, seen) for seen in server.prompts), default=0) // 4
            server.prompts.append(prompt)
            server.active += 1
            server.peak = max(server.peak, server.active)
        try:
            time.sleep(server.delay)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for _ in range(4):
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"tok"}}]}\n\n')
                self.wfile.flush()
                time.sleep(0.01)
            usage = {"prompt_tokens": len(prompt) // 4, "completion_tokens": 4,
                     "prompt_tokens_details": {"cached_tokens": cached}}
            if server.report_usage:
                self.wfile.write(b"data: " + json.dumps({"choices": [], "usage": usage}).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")
        finally:
            with server.lock:
                server.active -= 1


class BenchWorkloadTests(unittest.TestCase):
    def start(self, delay=0.0, report_usage=True):
        self.runtime = _LoopbackRuntime(delay, report_usage)
        thread = threading.Thread(target=self.runtime.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(self.runtime.server_close)
        self.addCleanup(self.runtime.shutdown)

    def bench(self, *extra):
        output = io.StringIO()
        base = "http://127.0.0.1:{0}".format(self.runtime.server_address[1])
        with redirect_stdout(output), patch("mlx_agent.host.HostInventory.inspect", side_effect=RuntimeError("no host")):
            code = cli.main(["bench", "run", "--repo", "org/model", "--runtime", "mlx_lm", "--base-url", base,
                             "--runs", "2", "--json", *extra])
        return code, json.loads(output.getvalue())

    def test_base_url_measures_the_runtime_at_that_origin(self):
        self.start()
        code, result = self.bench()
        self.assertEqual(code, 0, result)
        self.assertEqual(self.runtime.prompts, [BENCH_PROMPT] * 3)
        self.assertEqual(result["data"]["measurement"]["workload"], "chat")
        self.assertEqual(result["data"]["evidence"]["strength"], "runtime_measured")

    def test_prefix_workload_repeats_a_long_shared_prefix_and_reports_cached_tokens(self):
        self.start()
        code, result = self.bench("--workload", "prefix")
        self.assertEqual(code, 0, result)
        first, *timed = self.runtime.prompts
        self.assertEqual(len(timed), 2)
        shared = min(_shared_prefix(first, prompt) for prompt in timed)
        self.assertGreater(shared, 60000)
        self.assertTrue(all(len(prompt) - shared < 100 for prompt in self.runtime.prompts))
        self.assertEqual(len(set(self.runtime.prompts)), 3)
        measurement = result["data"]["measurement"]
        self.assertGreater(measurement["prompt_tokens"], 15000)
        self.assertGreater(measurement["cached_tokens"], 15000)
        self.assertIsNotNone(measurement["first_ttft_ms"])
        self.assertIsNone(result["data"]["evidence"])
        # A later invocation starts from a prefix the server has not seen.
        self.bench("--workload", "prefix")
        self.assertLess(_shared_prefix(first, self.runtime.prompts[3]), 100)

    def test_prefill_workload_sends_long_prompts_without_a_shared_prefix(self):
        self.start()
        code, result = self.bench("--workload", "prefill")
        self.assertEqual(code, 0, result)
        prompts = self.runtime.prompts
        self.assertEqual(len(prompts), 3)
        self.assertTrue(all(_shared_prefix(a, b) < 100 for a in prompts for b in prompts if a is not b))
        measurement = result["data"]["measurement"]
        self.assertGreater(measurement["prompt_tokens"], 30000)
        self.assertLess(measurement["cached_tokens"], 30)

    def test_concurrent_workload_keeps_the_requested_streams_open_together(self):
        self.start(delay=0.3)
        code, result = self.bench("--workload", "concurrent", "--concurrency", "4")
        self.assertEqual(code, 0, result)
        self.assertEqual(self.runtime.peak, 4)
        self.assertEqual(len(self.runtime.prompts), 12)
        measurement = result["data"]["measurement"]
        self.assertEqual(measurement["concurrency"], 4)
        self.assertEqual([len(round_["streams"]) for round_ in measurement["samples"]], [4, 4])
        for round_ in measurement["samples"]:
            # Four streams of four tokens each over the round's wall time.
            self.assertAlmostEqual(round_["aggregate_end_to_end_toks"], 16 / (round_["elapsed_ms"] / 1000), delta=1)
            self.assertIsNone(round_["aggregate_decode_toks"])
        self.assertGreater(measurement["aggregate_end_to_end_toks"], 0)
        self.assertIsNone(measurement["aggregate_decode_toks"])

    def test_concurrent_streams_without_usage_have_no_token_throughput(self):
        self.start(report_usage=False)
        code, result = self.bench("--workload", "concurrent", "--concurrency", "2")
        self.assertEqual(code, 0, result)
        measurement = result["data"]["measurement"]
        self.assertIsNone(measurement["decode_toks"])
        self.assertIsNone(measurement["aggregate_end_to_end_toks"])
        self.assertIsNone(measurement["aggregate_decode_toks"])

    def test_workload_arguments_are_refused_where_they_do_not_apply(self):
        self.start()
        for extra in (("--workload", "prefix", "--export", "out.jsonl"), ("--workload", "cold"),
                      ("--workload", "concurrent", "--concurrency", "9")):
            code, result = self.bench(*extra)
            self.assertEqual(code, 2, extra)
            self.assertEqual(result["error"]["code"], "invalid_arguments")
        self.assertEqual(self.runtime.prompts, [])


if __name__ == "__main__":
    unittest.main()


class ReplayTests(unittest.TestCase):
    def test_system_prefix_measures_initial_repeat_and_changed_instruction(self):
        class Runtime:
            def __init__(self):
                self.prompts = []

            def list_models(self):
                return [{"id": "pub/model"}]

            def stream_chat(self, model, prompt, tokens, *, timeout, seed, include_progress):
                self.prompts.append(prompt)
                assert seed is None and include_progress
                total = 6 if len(self.prompts) == 2 else 10
                for processed in (0, total):
                    yield {"prompt_progress": {"processed": processed, "total": total, "source": "mlx_lm_keepalive"}}
                yield {"queue_wait_ms": 5}
                yield {"message": {"content": "reply"}, "usage": {"prompt_tokens": 10, "completion_tokens": 1}}

        runtime = Runtime()
        result = measure_runtime("pub/model", runtime, runs=3, workload="system-prefix", clock=FakeClock())
        self.assertEqual(len(runtime.prompts), 3)
        self.assertEqual(runtime.prompts[0][0], runtime.prompts[1][0])
        self.assertNotEqual(runtime.prompts[0][0], runtime.prompts[2][0])
        self.assertEqual(result.replay["instruction"]["changed"]["planned"], 1)
        self.assertEqual(result.replay["cache"]["hit"]["successes"], 1)
        self.assertEqual(result.replay["cache"]["miss"]["successes"], 2)
        self.assertEqual(result.replay["queue_wait_p50_ms"], 5)

    def test_mixed_rates_keep_timeouts_in_the_planned_count(self):
        from mlx_agent.bench import mixed_summary
        rows = [dict(category="short", status="success", ttft_ms=5, elapsed_ms=25),
                dict(category="unique", status="timeout")]
        report = mixed_summary(rows, 2, 10, 100)
        self.assertEqual(report["within_budget_fraction"], 0.5)
        self.assertEqual(report["categories"]["short"]["within_budget_fraction"], 1)
        self.assertEqual(report["categories"]["unique"]["within_budget_fraction"], 0)
        self.assertEqual(report["categories"]["unique"]["timeouts"], 1)

    def test_replay_counts_only_in_budget_successes(self):
        from mlx_agent.bench import replay_summary
        rows = [dict(status="success", ttft_ms=4, elapsed_ms=10),
                dict(status="success", ttft_ms=6, elapsed_ms=10),
                dict(status="success", ttft_ms=1, elapsed_ms=30),
                dict(status="timeout"), dict(status="failed"), dict(status="skipped")]
        result = replay_summary(rows, 2.0, 5, 20)
        self.assertEqual(result["sample_count"], 5)
        self.assertEqual(result["failures"], 2)
        self.assertEqual(result["timeouts"], 1)
        self.assertEqual(result["within_budget"], 1)
        self.assertEqual(result["goodput_requests_per_second"], .5)
        self.assertIsNone(result["p95_ms"])
        self.assertEqual(replay_summary(rows * 10, 10, 5, 20)["p95_ms"], 30)

    def test_repeatable_sessions_have_private_history_and_bounded_failure(self):
        from mlx_agent.bench import measure_runtime
        import json
        prompts = []
        class Runtime(FakeStreamingRuntime):
            def stream_generate(self, model, prompt, max_tokens, timeout):
                prompts.append(prompt)
                if len(prompts) == 3:
                    raise TimeoutError
                yield {"message": {"content": "synthetic answer"}}
        def replay():
            return measure_runtime("org/model", Runtime(["org/model"]), runs=2, workload="replay",
                                   concurrency=1, seed=7, turns=2, ttft_budget_ms=20, latency_budget_ms=100)
        first = replay().to_dict()
        seen = list(prompts)
        prompts.clear()
        self.assertEqual(replay().to_dict()["replay"]["sample_count"], 3)
        self.assertEqual(prompts, seen)
        self.assertIn("synthetic answer", seen[1])
        self.assertNotIn("synthetic answer", json.dumps(first))
        self.assertEqual(first["replay"]["timeouts"], 1)
        self.assertEqual(first["replay"]["skipped"], 1)
        self.assertIsNone(first["peak_mem_gb"])
        self.assertIsNone(first["replay"]["host_ram_gib"])
