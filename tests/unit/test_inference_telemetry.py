import concurrent.futures
import json
import unittest
from unittest import mock

from mlx_agent.inference_telemetry import InferenceTelemetry


class InferenceTelemetryTests(unittest.TestCase):
    def test_reported_prompt_cache_reuse_and_processed_rate(self):
        telemetry = InferenceTelemetry(clock=iter([0, 1, 3, 4, 5, 6]).__next__)
        request = telemetry.begin()
        request.mark_ready()
        request.feed(b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n')
        usage = {'prompt_tokens': 100, 'completion_tokens': 4, 'prompt_tokens_details': {'cached_tokens': 80}}
        line = b'data: ' + json.dumps({'usage': usage}).encode() + b'\n\n'
        for chunk in (line[:13], line[13:], line):
            request.feed(chunk)
        request.finish(success=True)
        snapshot = telemetry.snapshot()
        self.assertEqual((snapshot['cache_measured_requests'], snapshot['cache_hits']), (1, 1))
        last = snapshot['last_request']
        self.assertEqual((last['cached_tokens'], last['uncached_tokens']), (80, 20))
        self.assertEqual((last['prompt_tokens_per_second'], last['uncached_tokens_per_second']), (50, 10))
        self.assertEqual(snapshot['ewma']['prefill_tps'], 10)

        miss = telemetry.begin()
        miss.observe({'usage': dict(usage, prompt_tokens_details={'cached_tokens': 0})})
        miss.finish(success=True)
        snapshot = telemetry.snapshot()
        self.assertEqual((snapshot['cache_measured_requests'], snapshot['cache_hits']), (2, 1))
        self.assertEqual((snapshot['cached_tokens'], snapshot['uncached_tokens']), (80, 120))
        self.assertEqual(snapshot['last_request']['cached_tokens'], 0)
        self.assertIsNone(snapshot['last_request']['uncached_tokens_per_second'])

    def test_missing_invalid_and_failed_cache_reports_do_not_create_hits(self):
        telemetry = InferenceTelemetry()
        usage = {'prompt_tokens': 8, 'completion_tokens': 2}
        for value in (True, -1, 9, 2.0, '3', None, 8):
            request = telemetry.begin()
            request.observe({'usage': dict(usage, prompt_tokens_details={'cached_tokens': value})})
            request.finish(success=value != 8)
        request = telemetry.begin()
        request.observe({'usage': dict(usage, prompt_tokens_details={'cached_tokens': 4})})
        request.observe({'usage': usage})
        request.finish(success=True)
        snapshot = telemetry.snapshot()
        self.assertEqual((snapshot['measured_requests'], snapshot['cache_measured_requests']), (7, 0))
        for field in ('cached_tokens', 'uncached_tokens'):
            self.assertIsNone(snapshot[field])
            self.assertIsNone(snapshot['last_request'][field])
        self.assertIsNone(snapshot['cache_hits'])

    def test_totals_distinguish_missing_usage_from_reported_zero(self):
        telemetry = InferenceTelemetry(clock=mock.Mock(side_effect=[10, 12, 20, 24]))
        first = telemetry.begin()
        first.finish(success=True)
        snapshot = telemetry.snapshot()
        self.assertEqual(snapshot['completed_requests'], 1)
        self.assertEqual(snapshot['measured_requests'], 0)
        self.assertIsNone(snapshot['input_tokens'])
        second = telemetry.begin()
        second.observe({'usage': {'prompt_tokens': 8, 'completion_tokens': 0}})
        second.finish(success=True)
        snapshot = telemetry.snapshot()
        self.assertEqual(snapshot['requests'], 2)
        self.assertEqual(snapshot['measured_requests'], 1)
        self.assertEqual((snapshot['input_tokens'], snapshot['output_tokens']), (8, 0))
        self.assertEqual(snapshot['last_request']['response_seconds'], 4)
        self.assertEqual(snapshot['last_request']['output_tokens_per_second'], 0)

    def test_repeated_usage_and_finish_do_not_double_count(self):
        telemetry = InferenceTelemetry(clock=mock.Mock(side_effect=[1, 3]))
        request = telemetry.begin()
        for count in (1, 4, 4):
            request.observe({'usage': {'prompt_tokens': 6, 'completion_tokens': count}})
        request.finish(success=True)
        request.finish(success=True)
        snapshot = telemetry.snapshot()
        self.assertEqual(snapshot['completed_requests'], 1)
        self.assertEqual(snapshot['output_tokens'], 4)
        self.assertEqual(snapshot['last_request']['output_tokens_per_second'], 2)

    def test_invalid_usage_and_failed_requests_do_not_enter_totals(self):
        telemetry = InferenceTelemetry()
        for value in (-1, True, '5', 1.5, 2**53):
            request = telemetry.begin()
            request.observe({'usage': {'prompt_tokens': 3, 'completion_tokens': value}})
            request.finish(success=True)
        request = telemetry.begin()
        request.observe({'usage': {'prompt_tokens': 3, 'completion_tokens': 5}})
        request.finish(success=False)
        snapshot = telemetry.snapshot()
        self.assertEqual(snapshot['requests'], 6)
        self.assertEqual(snapshot['failed_requests'], 1)
        self.assertEqual(snapshot['measured_requests'], 0)
        self.assertIsNone(snapshot['output_tokens'])

    def test_stream_parser_handles_chunk_boundaries_and_bounded_lines(self):
        telemetry = InferenceTelemetry()
        request = telemetry.begin()
        line = b'data: ' + json.dumps({'usage': {'prompt_tokens': 7, 'completion_tokens': 2}}).encode() + b'\n\n'
        request.feed(b'data: ' + b'x' * 100_000 + b'\n')
        for index in range(0, len(line), 3):
            request.feed(line[index:index + 3])
        request.finish(success=True)
        self.assertEqual(telemetry.snapshot()['input_tokens'], 7)
        self.assertEqual(telemetry.snapshot()['output_tokens'], 2)
        self.assertNotIn('usage', json.dumps(telemetry.snapshot()))

    def test_concurrent_requests_and_snapshot_copies_are_independent(self):
        telemetry = InferenceTelemetry()
        def complete(_):
            request = telemetry.begin()
            request.observe({'usage': {'prompt_tokens': 2, 'completion_tokens': 3}})
            request.finish(success=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(complete, range(40)))
        snapshot = telemetry.snapshot()
        self.assertEqual((snapshot['measured_requests'], snapshot['input_tokens'], snapshot['output_tokens']), (40, 80, 120))
        snapshot['last_request']['input_tokens'] = 999
        self.assertEqual(telemetry.snapshot()['last_request']['input_tokens'], 2)
        self.assertIsNone(InferenceTelemetry().snapshot()['input_tokens'])

    def test_queued_latency_starts_at_enqueue_without_inflating_service_time(self):
        from mlx_agent.admission_queue import FairAdmissionQueue

        now = 0
        queue = FairAdmissionQueue(max_active=1, clock=lambda: now)
        telemetry = InferenceTelemetry(clock=lambda: now)
        active = queue.enqueue()
        queued = queue.enqueue()
        now = 6
        active.release()
        queued.wait()
        request = telemetry.begin(enqueued_at=queued.enqueued_at)
        now = 7
        request.mark_ready()
        now = 9
        request.feed(b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n')
        request.observe({'usage': {'prompt_tokens': 40, 'completion_tokens': 6}})
        now = 12
        request.finish(success=True)
        queued.release()

        snapshot = telemetry.snapshot()
        last = snapshot['last_request']
        self.assertEqual((last['wait_seconds'], last['first_token_seconds'], last['response_seconds']), (7, 9, 12))
        self.assertEqual(last['output_tokens_per_second'], 0.5)
        self.assertEqual(last['prompt_tokens_per_second'], 20)
        self.assertEqual(last['decode_tokens_per_second'], 5 / 3)
        self.assertEqual(snapshot['ewma']['request_duration_seconds'], 5)

    def test_streamed_request_reports_wait_prompt_and_decode_stages(self):
        telemetry = InferenceTelemetry(clock=mock.Mock(side_effect=[10, 13, 15, 19, 30, 31, 35]))
        streamed = telemetry.begin()
        streamed.mark_ready()
        for value in ({'choices': [{'delta': {'role': 'assistant'}}]}, {'choices': [{'delta': {'content': 'Hi'}}]},
                      {'choices': [], 'usage': {'prompt_tokens': 40, 'completion_tokens': 9}}):
            streamed.feed(b'data: ' + json.dumps(value).encode() + b'\n\n')
        streamed.feed(b'data: [DONE]\n\n')
        streamed.finish(success=True)
        last = telemetry.snapshot()['last_request']
        self.assertEqual((last['wait_seconds'], last['first_token_seconds'], last['response_seconds']), (3, 5, 9))
        self.assertEqual((last['prompt_tokens_per_second'], last['decode_tokens_per_second']), (20, 2))
        unstreamed = telemetry.begin()
        unstreamed.mark_ready()
        unstreamed.observe({'usage': {'prompt_tokens': 40, 'completion_tokens': 9}})
        unstreamed.finish(success=True)
        last = telemetry.snapshot()['last_request']
        self.assertEqual(last['wait_seconds'], 1)
        self.assertIsNone(last['first_token_seconds'])
        self.assertIsNone(last['prompt_tokens_per_second'])
        self.assertIsNone(last['decode_tokens_per_second'])
