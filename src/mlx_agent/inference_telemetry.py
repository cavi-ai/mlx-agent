"""Bounded numeric observations for one inference gateway process."""
import datetime
import json
import math
import threading
import time

MAX_LINE = 65536
MAX_TOKENS = 2**53 - 1
EWMA_ALPHA = 0.2
DEFAULT_ESTIMATED_DURATION_SECONDS = 5.0
DEFAULT_COLD_LOAD_SECONDS = 3.0


def _timestamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='milliseconds').replace('+00:00', 'Z')


def _span(start, end):
    if start is None or end is None:
        return None
    seconds = end - start
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


def _rate(count, seconds):
    return count / seconds if count is not None and seconds else None


def _ewma(current, sample, alpha):
    if sample is None or not math.isfinite(sample) or sample < 0:
        return current
    value = float(sample)
    if current is None:
        return value
    return alpha * value + (1.0 - alpha) * current


class InferenceTelemetry:
    def __init__(self, clock=time.monotonic, ewma_alpha=EWMA_ALPHA):
        if not math.isfinite(ewma_alpha) or not 0 < ewma_alpha <= 1:
            raise ValueError('ewma_alpha must be in (0, 1].')
        self.clock = clock
        self.ewma_alpha = float(ewma_alpha)
        self.started_at = _timestamp()
        self.lock = threading.Lock()
        self.requests = self.completed = self.failed = self.measured = 0
        self.input_tokens = self.output_tokens = 0
        self.cache_measured_requests = self.cache_hits = 0
        self.cached_tokens = self.uncached_tokens = 0
        self.last = None
        self.ewma_prefill_tps = None
        self.ewma_decode_tps = None
        self.ewma_cold_load_seconds = None
        self.ewma_request_duration_seconds = None
        self._ewma_samples = {'prefill_tps': 0, 'decode_tps': 0, 'cold_load_seconds': 0, 'request_duration_seconds': 0}

    def begin(self, *, enqueued_at=None):
        """Count admitted work and include any earlier queue wait in its latency."""
        request = RequestMeasurement(self, self.clock() if enqueued_at is None else enqueued_at)
        with self.lock:
            self.requests += 1
        return request

    def record_cold_load(self, seconds):
        if seconds is None or not math.isfinite(seconds) or seconds < 0:
            return
        with self.lock:
            self.ewma_cold_load_seconds = _ewma(self.ewma_cold_load_seconds, seconds, self.ewma_alpha)
            self._ewma_samples['cold_load_seconds'] += 1

    def record_duration(self, seconds):
        if seconds is None or not math.isfinite(seconds) or seconds < 0:
            return
        with self.lock:
            self.ewma_request_duration_seconds = _ewma(self.ewma_request_duration_seconds, seconds, self.ewma_alpha)
            self._ewma_samples['request_duration_seconds'] += 1

    def _ewma_snapshot_locked(self):
        return {
            'alpha': self.ewma_alpha,
            'prefill_tps': self.ewma_prefill_tps,
            'decode_tps': self.ewma_decode_tps,
            'cold_load_seconds': self.ewma_cold_load_seconds,
            'request_duration_seconds': self.ewma_request_duration_seconds,
            'samples': dict(self._ewma_samples),
        }

    def ewma_snapshot(self):
        with self.lock:
            return self._ewma_snapshot_locked()

    def estimate_wait_ms(self, position=0, *, active_requests=0, max_active=1,
                         prompt_tokens=None, max_tokens=None, cold_load=False,
                         default_duration_seconds=DEFAULT_ESTIMATED_DURATION_SECONDS,
                         default_cold_load_seconds=DEFAULT_COLD_LOAD_SECONDS):
        if position <= 0 and not cold_load:
            return 0
        with self.lock:
            duration = self.ewma_request_duration_seconds
            prefill = self.ewma_prefill_tps
            decode = self.ewma_decode_tps
            cold = self.ewma_cold_load_seconds
        prefill_part = (prompt_tokens / prefill) if (prompt_tokens and prompt_tokens > 0 and prefill and prefill > 0) else 0.0
        decode_part = (max_tokens / decode) if (max_tokens and max_tokens > 0 and decode and decode > 0) else 0.0
        if prefill_part + decode_part > 0:
            per_request = prefill_part + decode_part
        elif duration is not None and duration > 0:
            per_request = duration
        else:
            per_request = float(default_duration_seconds)
        concurrency = max(1, int(max_active))
        wait_seconds = (max(0, int(position)) / float(concurrency)) * per_request
        if cold_load:
            wait_seconds += cold if (cold is not None and cold > 0) else float(default_cold_load_seconds)
        return max(0, int(round(wait_seconds * 1000.0)))

    def snapshot(self):
        with self.lock:
            return {'schema': 1, 'scope': 'gateway-process', 'started_at': self.started_at,
                    'captured_at': _timestamp(), 'requests': self.requests,
                    'completed_requests': self.completed, 'failed_requests': self.failed,
                    'measured_requests': self.measured,
                    'input_tokens': self.input_tokens if self.measured else None,
                    'output_tokens': self.output_tokens if self.measured else None,
                    'cache_measured_requests': self.cache_measured_requests,
                    'cache_hits': self.cache_hits if self.cache_measured_requests else None,
                    'cached_tokens': self.cached_tokens if self.cache_measured_requests else None,
                    'uncached_tokens': self.uncached_tokens if self.cache_measured_requests else None,
                    'last_request': dict(self.last) if self.last else None,
                    'ewma': self._ewma_snapshot_locked()}

    def finish(self, request, success):
        with self.lock:
            if request.finished:
                return
            request.finished = True
            ended = self.clock()
            elapsed = _span(request.started, ended)
            measured = success and request.tokens is not None
            cached = request.cached_tokens if measured else None
            uncached = request.tokens[0] - cached if cached is not None else None
            prompt_seconds = _span(request.ready_at, request.first_token_at)
            decode_seconds = _span(request.first_token_at, ended)
            decoded = request.tokens[1] - 1 if measured and request.tokens[1] > 1 else None
            if success:
                self.completed += 1
            else:
                self.failed += 1
            if measured:
                self.measured += 1
                self.input_tokens += request.tokens[0]
                self.output_tokens += request.tokens[1]
            if cached is not None:
                self.cache_measured_requests += 1
                self.cache_hits += int(cached > 0)
                self.cached_tokens += cached
                self.uncached_tokens += uncached
            prompt_tps = _rate(request.tokens[0] if measured else None, prompt_seconds)
            uncached_tps = _rate(uncached, prompt_seconds)
            # Preserve the legacy estimate for workers without prompt cache counts.
            prefill_tps = uncached_tps if cached is not None else prompt_tps
            decode_tps = _rate(decoded, decode_seconds)
            service_seconds = _span(request.ready_at, ended) if request.ready_at is not None else elapsed
            if success:
                if service_seconds is not None:
                    self.ewma_request_duration_seconds = _ewma(self.ewma_request_duration_seconds, service_seconds, self.ewma_alpha)
                    self._ewma_samples['request_duration_seconds'] += 1
                if prefill_tps is not None and prefill_tps > 0:
                    self.ewma_prefill_tps = _ewma(self.ewma_prefill_tps, prefill_tps, self.ewma_alpha)
                    self._ewma_samples['prefill_tps'] += 1
                if decode_tps is not None and decode_tps > 0:
                    self.ewma_decode_tps = _ewma(self.ewma_decode_tps, decode_tps, self.ewma_alpha)
                    self._ewma_samples['decode_tps'] += 1
            self.last = {'completed_at': _timestamp(), 'outcome': 'completed' if success else 'failed',
                         'input_tokens': request.tokens[0] if measured else None,
                         'output_tokens': request.tokens[1] if measured else None,
                         'cached_tokens': cached, 'uncached_tokens': uncached,
                         'uncached_tokens_per_second': uncached_tps,
                         'response_seconds': elapsed,
                         'output_tokens_per_second': request.tokens[1] / elapsed if measured and elapsed else None,
                         'wait_seconds': _span(request.started, request.ready_at),
                         'first_token_seconds': _span(request.started, request.first_token_at),
                         'prompt_tokens_per_second': prompt_tps,
                         'decode_tokens_per_second': decode_tps}
            request.buffer.clear()


class RequestMeasurement:
    def __init__(self, owner, started):
        self.owner, self.started = owner, started
        self.tokens = None
        self.cached_tokens = None
        self.ready_at = self.first_token_at = None
        self.finished = False
        self.buffer = bytearray()
        self.discarding_line = False
        self.stream_done = False

    def mark_ready(self):
        """Record when a model worker accepts the request, after any load or queue wait."""
        if self.ready_at is None:
            self.ready_at = self.owner.clock()

    def _first_token(self, value):
        choices = value.get('choices') if isinstance(value, dict) else None
        if self.first_token_at is not None or not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return
        choice = choices[0]
        delta = choice.get('delta') if isinstance(choice.get('delta'), dict) else {}
        if choice.get('text') or delta.get('tool_calls') or any(delta.get(key) for key in ('content', 'reasoning', 'reasoning_content')):
            self.first_token_at = self.owner.clock()

    def observe(self, value):
        usage = value.get('usage') if isinstance(value, dict) else None
        if not isinstance(usage, dict):
            return
        pair = usage.get('prompt_tokens'), usage.get('completion_tokens')
        if all(type(value) is int and 0 <= value <= MAX_TOKENS for value in pair):
            self.tokens = pair
            details = usage.get('prompt_tokens_details')
            cached = details.get('cached_tokens') if isinstance(details, dict) else None
            self.cached_tokens = cached if type(cached) is int and 0 <= cached <= pair[0] else None

    def observe_json(self, payload):
        """Read a streamed chunk: its first generated text marks the end of prompt processing."""
        if self.first_token_at is not None and b'"usage"' not in payload:
            return
        try:
            value = json.loads(payload)
        except (ValueError, TypeError, UnicodeError):
            return
        self._first_token(value)
        self.observe(value)

    def feed(self, chunk):
        """Inspect SSE usage without retaining an unbounded line or changing the relay."""
        offset = 0
        while offset < len(chunk):
            end = chunk.find(b'\n', offset)
            boundary = len(chunk) if end < 0 else end
            length = boundary - offset
            if len(self.buffer) + length > MAX_LINE:
                self.buffer.clear()
                self.discarding_line = True
            elif not self.discarding_line:
                self.buffer.extend(chunk[offset:boundary])
            if end < 0:
                return
            if not self.discarding_line and self.buffer.startswith(b'data: '):
                payload = bytes(self.buffer[6:]).strip()
                if payload == b'[DONE]':
                    self.stream_done = True
                else:
                    self.observe_json(payload)
            self.buffer.clear()
            self.discarding_line = False
            offset = end + 1

    def finish(self, success):
        self.owner.finish(self, success)
