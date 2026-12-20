"""Tests for FairAdmissionQueue, EWMA wait estimates, FrontDoor headers/retiring filter, and 32-slot task queue."""
import concurrent.futures
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from mlx_agent import served
from mlx_agent.front_door import FrontDoorServer, route_table
from mlx_agent.inference_runner import InferenceError
from mlx_agent.inference_telemetry import InferenceTelemetry
from mlx_agent.task_contracts import validate_record


AUTH_PROBE = "queue-test-" + "k" * 40
DIGEST = hashlib.sha256(AUTH_PROBE.encode()).hexdigest()


class FairAdmissionQueueUnitTests(unittest.TestCase):
    def test_capacity_refills_a_ready_match_while_the_other_leader_runs(self):
        from mlx_agent.admission_queue import FairAdmissionQueue

        queue = FairAdmissionQueue(auto_prefix=True, prefix_budget=10, clock=lambda: 0.0)
        a, b, c, d, again_a, again_b, again_c, again_d = [
            queue.enqueue(prefix_key=key, prefix_size=4) for key in "ABCDABCD"
        ]
        self.assertIs(a.release(successful=True), again_a)
        self.assertEqual((queue.active_count, b.state, again_b.state), (2, "active", "queued"))
        self.assertIs(b.release(successful=True), again_b)
        self.assertEqual((c.state, d.state), ("queued", "queued"))
        self.assertEqual(queue.snapshot()["prefix_promotions"], 2)
        for ticket in (again_a, again_b, c, d, again_c, again_d):
            self.assertEqual(ticket.state, "active")
            self.assertLessEqual(queue.active_count, 2)
            ticket.release(successful=True)
        self.assertEqual((queue.depth, queue.active_count), (0, 0))

    def test_capacity_keeps_the_peer_first_when_its_repeat_is_next(self):
        from mlx_agent.admission_queue import FairAdmissionQueue

        queue = FairAdmissionQueue(auto_prefix=True, prefix_budget=10, clock=lambda: 0.0)
        a, b, c, again_b, again_a = [queue.enqueue(prefix_key=key, prefix_size=4) for key in "ABCBA"]
        a.release(successful=True)
        self.assertEqual((queue.active_count, again_b.state, again_a.state), (1, "queued", "queued"))
        b.release(successful=True)
        self.assertEqual((again_b.state, again_a.state, c.state), ("active", "active", "queued"))

    def test_capacity_pairs_only_when_repeats_compete_for_space(self):
        from mlx_agent.jit_serve import ModelWorker

        with tempfile.TemporaryDirectory() as root:
            # 16 KiB per token. The small cache holds about two of these instructions.
            config = Path(root, "config.json")
            for mib, mode, known, width in ((32, "capacity", True, 2), (128, "capacity", True, 4),
                                             (32, "capacity", False, 4), (32, "auto", True, 4)):
                with self.subTest(mib=mib, mode=mode, known=known):
                    config.write_text(json.dumps({"num_hidden_layers": 16, "num_key_value_heads": 2,
                                                  "head_dim": 128} if known else {}))
                    worker = ModelWorker(dict(local_path=root, runtime="mlx_lm",
                                              shared_prefix_cache={"mib": mib, "scheduling": mode}))
                    q = worker.admission_queue
                    q._clock = lambda: 0.0
                    tickets = []
                    for key in "ABCDABCD":
                        body = {"messages": [{"role": "system", "content": key * 3800},
                                             {"role": "user", "content": "query"}]}
                        tickets.append(worker.enqueue_inference({}, body, chat=True, request_bytes=4000))
                    self.assertEqual(worker.status()["queue"]["prefix_scheduling"], mode)
                    self.assertEqual(q.active_count, width)
                    if width == 2:
                        for index in (1, 0, 4, 5, 3, 2, 6, 7):
                            self.assertEqual(tickets[index].state, "active")
                            self.assertLessEqual(q.active_count, 2)
                            tickets[index].release(successful=True)
                        self.assertEqual((q.active_count, q.depth), (0, 0))
                        self.assertEqual(q.snapshot()["prefix_promotions"], 2)
                        self.assertEqual(q.snapshot()["capacity_groups"], 1)

    def test_capacity_probe_releases_independent_work(self):
        from mlx_agent.admission_queue import FairAdmissionQueue

        for case in ("arrival", "timeout", "complete", "competing", "pressure", "cancel", "weighted"):
            with self.subTest(case=case):
                now = 0.0
                q = FairAdmissionQueue(auto_prefix=True, prefix_budget=10, clock=lambda: now,
                                       max_queued=2 if case == "pressure" else 8)
                a, b, c, d = [q.enqueue(prefix_key=k, prefix_size=4) for k in "ABCD"]
                self.assertEqual((q.active_count, q.depth), (2, 2))
                if case == "arrival":
                    q.enqueue(prefix_key="E", prefix_size=4)
                elif case == "timeout":
                    now += 0.010
                    q.check_capacity()
                elif case == "complete":
                    a.release(successful=True)
                elif case == "pressure":
                    q.check_capacity()
                elif case == "cancel":
                    d.cancel()
                else:
                    q.enqueue("other" if case == "competing" else "default",
                              prefix_key="A", prefix_size=4, cost=2 if case == "weighted" else 1)
                self.assertEqual(c.state, "active")
                self.assertEqual(q.snapshot()["capacity_groups"], 0)

    def test_capacity_probe_expires_for_waiters_and_pollers(self):
        from mlx_agent.admission_queue import FairAdmissionQueue

        for polling in (False, True):
            now = 0.0
            q = FairAdmissionQueue(auto_prefix=True, prefix_budget=10, clock=lambda: now,
                                   track_admitted=polling)
            a, b, c = [q.enqueue(prefix_key=k, prefix_size=4) for k in "ABC"]
            self.assertEqual(c.state, "queued")
            if polling:
                self.assertIs(q.next_admitted(), a)
                self.assertIs(q.next_admitted(), b)
                self.assertIsNone(q.next_admitted())
            now += 0.004
            d = q.enqueue(prefix_key="D", prefix_size=4)
            self.assertEqual(d.state, "queued")
            now += 0.002
            if polling:
                self.assertIs(q.next_admitted(), c)
                self.assertIs(q.next_admitted(), d)
            else:
                self.assertIs(c.wait(timeout=1, cancelled=lambda: True), c)
                self.assertEqual(d.state, "active")
            a.release(successful=True)
            b.release(successful=True)
            self.assertEqual(q.enqueue(prefix_key="E", prefix_size=4).state, "active")
            self.assertEqual(q.snapshot()["prefix_holds"], 1)

    def test_capacity_respects_explicit_limits_and_unusable_estimates(self):
        from mlx_agent.admission_queue import FairAdmissionQueue

        for slots, size, budget, expected in ((1, 4, 10, 1), (2, 4, 10, 2), (4, 4, 12, 4),
                                              (4, 0, 10, 4), (4, 11, 10, 4)):
            q = FairAdmissionQueue(auto_prefix=True, prefix_budget=budget, max_active=slots)
            for key in "ABCDA":
                q.enqueue(prefix_key=key, prefix_size=size)
            self.assertEqual(q.active_count, expected)
            self.assertEqual(q.snapshot()["capacity_groups"], 0)

    def test_capacity_group_restores_slots_on_interruption(self):
        from mlx_agent.admission_queue import FairAdmissionQueue

        for case in ("caller", "cancel", "failed", "expiry", "full", "unkeyed"):
            with self.subTest(case=case):
                now = 0.0
                q = FairAdmissionQueue(auto_prefix=True, prefix_budget=10, clock=lambda: now,
                                       max_queued=3 if case == "full" else 8)
                a, b, c, d, repeat = [q.enqueue(prefix_key=k, prefix_size=4) for k in "ABCDA"]
                self.assertEqual(q.snapshot()["capacity_groups"], 1)
                if case == "caller":
                    q.enqueue("other", prefix_key="B", prefix_size=4)
                elif case == "cancel":
                    repeat.cancel()
                elif case == "failed":
                    b.release()
                elif case == "expiry":
                    a.release(successful=True)
                    now += 0.26
                    q.check_capacity()
                elif case == "unkeyed":
                    q.enqueue()
                else:
                    q.check_capacity()
                self.assertEqual((c.state, d.state), ("active", "active"))
                self.assertEqual(q.snapshot()["prefix_promotions"], 0)

    def test_auto_selects_width_from_active_prefixes(self):
        from mlx_agent.admission_queue import FairAdmissionQueue

        for keys, width in ((b"AAAAAAAA", 1), (b"ABABABAB", 2), (b"ABCDEFGH", 4)):
            with self.subTest(keys=keys):
                queue = FairAdmissionQueue(max_active=4, auto_prefix=True)
                jobs = [queue.enqueue(prefix_key=key) for key in keys]
                self.assertEqual(queue.active_count, width)
                self.assertEqual(queue.snapshot()["prefix_holds"], int(width < 4))
                self.assertEqual([t.position for t in jobs[width:]], list(range(1, 9 - width)))
                for ticket in jobs[:width]:
                    ticket.release(successful=True)
                self.assertTrue(all(t.state == "active" for t in jobs[width:width + 4]))
                for ticket in jobs[width:]:
                    self.assertEqual(ticket.state, "active")
                    ticket.release(successful=True)
                self.assertEqual((queue.depth, queue.active_count, queue.snapshot()["prefix_promotions"]), (0, 0, 0))

    def test_auto_ends_wait_for_unrelated_work_or_pressure(self):
        from mlx_agent.admission_queue import FairAdmissionQueue

        for case in ("caller", "different", "ineligible", "pressure", "cancel", "failure"):
            with self.subTest(case=case):
                queue = FairAdmissionQueue(max_active=4, max_queued=1 if case == "pressure" else 4,
                                           auto_prefix=True)
                first = queue.enqueue(prefix_key=b"A")
                waiting = queue.enqueue(prefix_key=b"A")
                self.assertEqual(waiting.state, "queued")
                if case == "failure":
                    first.release(successful=False)
                elif case == "cancel":
                    other = queue.enqueue(prefix_key=b"A")
                    self.assertTrue(other.cancel())
                else:
                    key = {"different": b"B", "ineligible": None}.get(case, b"A")
                    incoming = queue.enqueue("other" if case == "caller" else "default", prefix_key=key)
                    self.assertEqual(incoming.state, "active")
                self.assertEqual(waiting.state, "active")
                self.assertEqual(queue.depth, 0)

    def test_auto_repeat_wait_is_bounded_and_resets_when_idle(self):
        from mlx_agent.admission_queue import FairAdmissionQueue

        offset = 0.0
        queue = FairAdmissionQueue(max_active=4, auto_prefix=True, clock=lambda: time.monotonic() + offset)
        a = queue.enqueue(prefix_key=b"A")
        b = queue.enqueue(prefix_key=b"A")
        offset += 0.20
        c = queue.enqueue(prefix_key=b"A")
        self.assertEqual(queue.active_count, 1)
        offset += 0.06
        self.assertIs(b.wait(timeout=1), b)
        d = queue.enqueue(prefix_key=b"A")
        self.assertEqual(queue.active_count, 4)
        for ticket in (a, b, c, d):
            ticket.release(successful=True)
        queue.enqueue(prefix_key=b"A")
        self.assertEqual(queue.enqueue(prefix_key=b"A").state, "queued")
        self.assertEqual(queue.snapshot()["prefix_holds"], 2)

    def test_auto_excludes_unsupported_requests_and_preserves_explicit_limits(self):
        from mlx_agent.jit_serve import ModelWorker

        config = dict(local_path="/unused", runtime="mlx_lm", shared_prefix_cache={"mib": 25, "scheduling": "auto"})
        single = ModelWorker(dict(config, max_active_requests=1))
        self.assertEqual(single.status()["queue"]["prefix_scheduling"], "auto")
        self.assertEqual(single.admission_queue.max_active, 1)
        body = {"messages": [{"role": "system", "content": "instruction"}, {"role": "user", "content": "a"}]}
        first = single.enqueue_inference({}, body, chat=True, request_bytes=100)
        second = single.enqueue_inference({}, {**body, "tools": []}, chat=True, request_bytes=100)
        single.enqueue_inference({}, body, chat=True, request_bytes=100)
        first.release(successful=True)
        self.assertEqual(second.state, "active")
        for case in ("eligible", "large", "completion", "weighted", "no_queue"):
            worker = ModelWorker(dict(config, max_active_requests=3, max_queued_requests=0 if case == "no_queue" else 4))
            self.assertEqual(worker.admission_queue.max_active, 3)
            first = worker.enqueue_inference({}, body, chat=True, request_bytes=100)
            if case == "weighted":
                first.cost = 2
            next_job = worker.enqueue_inference({}, body, chat=case != "completion",
                                                request_bytes=300000 if case == "large" else 100)
            self.assertEqual(next_job.state, "queued" if case == "eligible" else "active")
            self.assertNotIn("instruction", json.dumps(worker.admission_queue.snapshot()))

    def test_auto_capacity_probe_releases_a_full_waiting_queue(self):
        from mlx_agent.admission_queue import FairAdmissionQueue

        queue = FairAdmissionQueue(max_active=4, max_queued=1, auto_prefix=True)
        queue.enqueue(prefix_key=b"A")
        waiting = queue.enqueue(prefix_key=b"A")
        self.assertEqual(waiting.state, "queued")
        queue.check_capacity()
        self.assertEqual(waiting.state, "active")

    def test_adaptive_prefix_pairs_avoid_mixing_and_bound_bypass(self):
        from mlx_agent.admission_queue import FairAdmissionQueue

        for first, second in ((0, 1), (1, 0)):
            with self.subTest(first=first):
                queue = FairAdmissionQueue(max_active=2, adaptive_prefix=True)
                active = [queue.enqueue(prefix_key=k) for k in (b"A", b"B")]
                left, right, a, b, repeat = [queue.enqueue(prefix_key=k)
                                             for k in (b"C", b"D", b"A", b"B", b"A")]
                self.assertEqual((left.position, a.position), (1, 3))
                active[first].release(successful=True)
                self.assertEqual((queue.active_count, queue.depth), (1, 5))
                active[second].release(successful=True)
                self.assertEqual((a.state, b.state), ("active", "active"))
                self.assertEqual((left.position, right.position, repeat.position), (1, 2, 3))
                b.release(successful=True)
                a.release(successful=True)
                self.assertEqual((left.state, right.state, repeat.position), ("active", "active", 1))
                self.assertEqual(queue.snapshot()["prefix_promotions"], 2)

    def test_adaptive_single_match_limits_admission_until_release(self):
        from mlx_agent.admission_queue import FairAdmissionQueue, QueueFullError

        queue = FairAdmissionQueue(max_active=2, max_queued=2, adaptive_prefix=True)
        first, second, cold, warm = [queue.enqueue(prefix_key=k) for k in (b"A", b"B", b"C", b"B")]
        first.release(successful=True)
        with self.assertRaises(QueueFullError):
            queue.check_capacity()
        second.release(successful=True)
        self.assertEqual((warm.state, cold.position), ("active", 1))
        self.assertGreater(queue.snapshot()["estimated_wait_ms"], 0)
        self.assertGreater(queue.snapshot()["prefix_holds"], 0)
        another = queue.enqueue(prefix_key=b"D")
        self.assertTrue(another.cancel())
        warm.release()
        self.assertEqual(cold.state, "active")
        self.assertEqual(queue.enqueue(prefix_key=b"E").state, "active")

    def test_adaptive_prefix_falls_back_on_contention_or_failure(self):
        from mlx_agent.admission_queue import FairAdmissionQueue

        for case in ("caller", "failure", "cancel", "ineligible", "weight", "window"):
            with self.subTest(case=case):
                queue = FairAdmissionQueue(max_active=2, adaptive_prefix=True)
                a, b = [queue.enqueue(prefix_key=k) for k in (b"A", b"B")]
                first = queue.enqueue(prefix_key=None if case == "ineligible" else b"C",
                                      cost=2 if case == "weight" else 1)
                if case == "window":
                    for _ in range(3):
                        queue.enqueue(prefix_key=b"D")
                match = queue.enqueue(prefix_key=b"A")
                if case == "caller":
                    other = queue.enqueue("other", prefix_key=b"A")
                a.release(successful=True)
                if case == "cancel":
                    self.assertTrue(match.cancel())
                b.release(successful=case != "failure")
                self.assertEqual(first.state, "active")
                if case == "caller":
                    self.assertEqual((other.state, match.position), ("active", 1))
                self.assertEqual(queue.snapshot()["prefix_promotions"], 0)

    def test_adaptive_hold_ends_on_deadline_cancellation_or_new_caller(self):
        from mlx_agent.admission_queue import FairAdmissionQueue

        for case in ("timeout", "cancel", "arrival", "close"):
            with self.subTest(case=case):
                offset = 0.0
                queue = FairAdmissionQueue(max_active=2, max_queued=2, adaptive_prefix=True,
                                           clock=lambda: time.monotonic() + offset)
                a, slow, first, match = [queue.enqueue(prefix_key=k) for k in (b"A", b"B", b"C", b"A")]
                a.release(successful=True)
                self.assertEqual((slow.state, first.state), ("active", "queued"))
                if case == "timeout":
                    offset += 0.25
                    self.assertIs(first.wait(timeout=1), first)
                elif case == "cancel":
                    self.assertTrue(match.cancel())
                elif case == "arrival":
                    self.assertEqual(queue.enqueue("other").state, "queued")
                else:
                    self.assertEqual(queue.close(), [first, match])
                    slow.release(successful=True)
                    self.assertEqual(queue.active_count, 0)
                    continue
                self.assertEqual(first.state, "active")
                self.assertEqual(queue.snapshot()["prefix_promotions"], 0)

    def test_adaptive_worker_respects_limits_and_chat_eligibility(self):
        from mlx_agent.jit_serve import ModelWorker

        config = dict(local_path="/unused", runtime="mlx_lm",
                      shared_prefix_cache={"mib": 25, "scheduling": "adaptive"})
        self.assertEqual(ModelWorker(dict(config, max_active_requests=1)).admission_queue.max_active, 1)
        worker = ModelWorker(config)
        self.assertEqual(worker.admission_queue.max_active, 2)
        body = {"messages": [{"role": "system", "content": "system"}, {"role": "user", "content": "input"}]}
        active, peer, first, later = [worker.enqueue_inference({}, body, chat=chat, request_bytes=123)
                                     for chat in (True, True, False, True)]
        active.release(successful=True)
        self.assertEqual((first.state, later.position), ("active", 1))
        peer.release(successful=True)
        self.assertEqual(later.state, "active")

    def test_prefix_preference_respects_caller_turns_and_bounds_delay(self):
        from mlx_agent.admission_queue import FairAdmissionQueue

        queue = FairAdmissionQueue(max_active=1)
        active = queue.enqueue("a", prefix_key=b"A")
        first = queue.enqueue("a", prefix_key=b"B")
        second = queue.enqueue("a", prefix_key=b"C")
        match = queue.enqueue("a", prefix_key=b"A")
        repeat = queue.enqueue("a", prefix_key=b"A")
        other = queue.enqueue("b", prefix_key=b"D")
        self.assertEqual((first.position, other.position, match.position), (1, 2, 4))
        active.release(successful=True)
        self.assertEqual(match.state, "active")
        self.assertEqual((other.position, first.position, second.position, repeat.position), (1, 2, 3, 4))
        match.release(successful=True)
        self.assertEqual(other.state, "active")
        other.release(successful=True)
        self.assertEqual(first.state, "active")
        self.assertEqual((second.position, repeat.position), (1, 2))
        self.assertEqual(queue.snapshot()["prefix_promotions"], 1)

        queue = FairAdmissionQueue(max_active=1)
        active = queue.enqueue(prefix_key=b"A")
        oldest = queue.enqueue(prefix_key=b"B")
        one, two = [queue.enqueue(prefix_key=b"A") for _ in range(2)]
        active.release(successful=True)
        self.assertEqual(one.state, "active")
        one.release(successful=True)
        self.assertEqual((oldest.state, two.position), ("active", 1))

    def test_prefix_preference_stops_at_cancellation_failure_and_window(self):
        from mlx_agent.admission_queue import FairAdmissionQueue

        for case in ("cancel", "failed", "fifth", "unrelated", "weighted", "no_hint"):
            with self.subTest(case=case):
                queue = FairAdmissionQueue(max_active=1)
                running = queue.enqueue("a", prefix_key=b"A")
                first = queue.enqueue("a", prefix_key=None if case == "no_hint" else b"B")
                if case == "fifth":
                    for _ in range(3):
                        queue.enqueue("a", prefix_key=b"C")
                match = queue.enqueue("b" if case == "unrelated" else "a", prefix_key=b"A",
                                      cost=2 if case == "weighted" else 1)
                if case == "cancel":
                    self.assertTrue(match.cancel())
                running.release(successful=case != "failed")
                self.assertEqual(first.state, "active")
                self.assertEqual(queue.snapshot()["prefix_promotions"], 0)

    def test_parallel_queues_keep_dispatch_order_even_with_matching_prefixes(self):
        from mlx_agent.admission_queue import FairAdmissionQueue

        queue = FairAdmissionQueue(max_active=2)
        active = queue.enqueue(prefix_key=b"A")
        queue.enqueue(prefix_key=b"C")
        first = queue.enqueue(prefix_key=b"B")
        match = queue.enqueue(prefix_key=b"A")
        active.release(successful=True)
        self.assertEqual((first.state, match.position), ("active", 1))
        self.assertEqual(queue.snapshot()["prefix_promotions"], 0)

    def test_shared_prefix_scheduling_is_scoped_to_eligible_chat_requests(self):
        from mlx_agent.jit_serve import ModelWorker

        def enqueue(worker, instruction, text="user", *, chat=True, **options):
            body = {"messages": [{"role": "system", "content": instruction},
                                 {"role": "user", "content": text}], **options}
            return worker.enqueue_inference({}, body, chat=chat, request_bytes=len(json.dumps(body)))

        config = dict(local_path="/unused", runtime="mlx_lm")
        for case in ("match", "off", "legacy", "tools", "template", "completion", "boundary", "large"):
            with self.subTest(case=case):
                cache = {"mib": 16, "scheduling": "serial"}
                if case in ("off", "legacy"):
                    cache = None if case == "off" else {"mib": 16}
                    original = ModelWorker(dict(config, shared_prefix_cache=cache))
                    self.assertEqual(original.admission_queue.max_active, 4)
                    worker = ModelWorker(dict(config, max_active_requests=1, shared_prefix_cache=cache))
                else:
                    worker = ModelWorker(dict(config, shared_prefix_cache=cache))
                self.assertEqual(worker.admission_queue.max_active, 1)
                active = enqueue(worker, "repeated instruction")
                first = enqueue(worker, "other")
                options = {"tools": [{"type": "function"}]} if case == "tools" else {}
                if case == "template":
                    options["chat_template_kwargs"] = {"current_date": "different"}
                if case == "boundary":
                    options["messages"] = [{"role": "system", "content": "repeated instruction"}]
                candidate = enqueue(worker, "repeated instruction", "z" * 300000 if case == "large" else "new",
                                    chat=case != "completion", **options)
                active.release(successful=True)
                self.assertEqual((candidate if case == "match" else first).state, "active")
                self.assertIsNone(candidate.payload)
                self.assertNotIn("repeated instruction", json.dumps(worker.admission_queue.snapshot()))

    def test_immediate_admission_queueing_and_cap_rejection(self):
        from mlx_agent.admission_queue import FairAdmissionQueue, QueueFullError

        queue = FairAdmissionQueue(max_active=2, max_queued=2)
        t1 = queue.enqueue("agent-a")
        t2 = queue.enqueue("agent-b")
        self.assertEqual(t1.state, "active")
        self.assertEqual(t2.state, "active")
        self.assertEqual(queue.position(t1), 0)
        self.assertEqual(queue.depth, 0)
        self.assertEqual(queue.active_count, 2)

        t3 = queue.enqueue("agent-a")
        t4 = queue.enqueue("agent-b")
        self.assertEqual(t3.state, "queued")
        self.assertEqual(t4.state, "queued")
        self.assertEqual(queue.position(t3), 1)
        self.assertEqual(queue.position(t4), 2)
        self.assertEqual(queue.depth, 2)

        with self.assertRaises(QueueFullError) as ctx:
            queue.enqueue("agent-c")
        self.assertGreaterEqual(ctx.exception.retry_after_seconds, 1)

        snap = queue.snapshot()
        self.assertEqual(snap["active"], 2)
        self.assertEqual(snap["queued"], 2)
        self.assertEqual(snap["max_active"], 2)
        self.assertEqual(snap["max_queued"], 2)
        self.assertEqual(snap["rejected_total"], 1)

        queue.release(t1)
        self.assertEqual(t3.state, "active")
        self.assertEqual(queue.position(t3), 0)
        self.assertEqual(queue.position(t4), 1)
        self.assertEqual(queue.depth, 1)
        queue.release(t2)
        queue.release(t3)
        queue.release(t4)
        self.assertEqual(queue.active_count, 0)
        self.assertEqual(queue.depth, 0)

    def test_deficit_round_robin_interleaves_callers_fairly(self):
        from mlx_agent.admission_queue import FairAdmissionQueue

        queue = FairAdmissionQueue(max_active=1, max_queued=16)
        blocker = queue.enqueue("setup")
        # Caller A bursts 4 requests, then Caller B submits 2 requests.
        tickets = [
            ("A1", queue.enqueue("agent-a", payload="A1")),
            ("A2", queue.enqueue("agent-a", payload="A2")),
            ("A3", queue.enqueue("agent-a", payload="A3")),
            ("A4", queue.enqueue("agent-a", payload="A4")),
            ("B1", queue.enqueue("agent-b", payload="B1")),
            ("B2", queue.enqueue("agent-b", payload="B2")),
        ]
        # DRR positions should interleave B1 right behind A1.
        pos_map = {name: queue.position(t) for name, t in tickets}
        self.assertEqual(pos_map, {"A1": 1, "B1": 2, "A2": 3, "B2": 4, "A3": 5, "A4": 6})

        admitted = []
        current = blocker
        while current is not None:
            queue.release(current)
            next_active = [t for _, t in tickets if t.state == "active" and t.payload not in admitted]
            if not next_active:
                break
            current = next_active[0]
            admitted.append(current.payload)
        self.assertEqual(admitted, ["A1", "B1", "A2", "B2", "A3", "A4"])

    def test_deficit_round_robin_respects_weighted_cost(self):
        from mlx_agent.admission_queue import FairAdmissionQueue

        queue = FairAdmissionQueue(max_active=1, max_queued=16, quantum=1.0)
        blocker = queue.enqueue("setup")
        a1 = queue.enqueue("heavy", cost=2.0, payload="A1")
        b1 = queue.enqueue("light", cost=0.5, payload="B1")
        b2 = queue.enqueue("light", cost=0.5, payload="B2")
        b3 = queue.enqueue("light", cost=0.5, payload="B3")
        order = []
        current = blocker
        while current is not None:
            queue.release(current)
            ready = [t for t in (a1, b1, b2, b3) if t.state == "active" and t.payload not in order]
            if not ready:
                break
            current = ready[0]
            order.append(current.payload)
        self.assertEqual(order, ["B1", "B2", "A1", "B3"])

    def test_queue_polling_reuses_order_until_a_scheduling_change(self):
        from mlx_agent.admission_queue import FairAdmissionQueue

        unit_ms = 50
        queue = FairAdmissionQueue(max_active=1, estimator=lambda **kw: kw["position"] * unit_ms)
        blocker = queue.enqueue()
        first = queue.enqueue("a")
        second = queue.enqueue("a")
        self.assertEqual(second.position, 2)
        with mock.patch.object(queue, "_drr_order_locked", wraps=queue._drr_order_locked) as order:
            other = queue.enqueue("b")
            self.assertEqual(other.initial_position, 2)
            self.assertEqual(queue.ticket_info(second.id)["position"], 3)
            unit_ms = 100
            self.assertEqual(second.estimated_wait_ms, 300)
            self.assertEqual(first.position, 1)
            self.assertEqual(order.call_count, 1)

        self.assertIs(blocker.release(), first)
        self.assertEqual((other.position, second.position), (1, 2))
        self.assertTrue(other.cancel())
        self.assertEqual((other.position, second.position), (0, 1))
        self.assertIs(first.release(), second)
        self.assertEqual(second.position, 0)

    def test_waiting_positions_follow_cost_and_quantum_changes(self):
        from mlx_agent.admission_queue import FairAdmissionQueue

        queue = FairAdmissionQueue(max_active=1)
        blocker = queue.enqueue()
        first = queue.enqueue("a")
        second = queue.enqueue("b")
        self.assertEqual(first.position, 1)
        first.cost = 2
        self.assertEqual(second.position, 1)
        queue.quantum = 2
        self.assertEqual(second.position, 2)
        self.assertIs(blocker.release(), first)
        self.assertEqual(queue.close(), [second])
        self.assertEqual(second.position, 0)

    def test_cancel_on_disconnect_immediately_frees_slot(self):
        from mlx_agent.admission_queue import FairAdmissionQueue, QueueCancelledError

        queue = FairAdmissionQueue(max_active=1, max_queued=4)
        active = queue.enqueue("a")
        t1 = queue.enqueue("b")
        t2 = queue.enqueue("c")
        self.assertEqual(queue.position(t2), 2)

        disconnected = threading.Event()
        errors = []

        def waiter():
            try:
                t1.wait(poll_interval=0.02, cancelled=disconnected.is_set)
            except QueueCancelledError as err:
                errors.append(err)

        thread = threading.Thread(target=waiter, daemon=True)
        thread.start()
        time.sleep(0.05)
        disconnected.set()
        thread.join(timeout=2)
        self.assertFalse(thread.is_alive())
        self.assertEqual(len(errors), 1)
        self.assertEqual(t1.state, "cancelled")
        self.assertEqual(queue.depth, 1)
        self.assertEqual(queue.position(t2), 1)
        queue.release(active)
        self.assertEqual(t2.state, "active")
        queue.release(t2)

    def test_caller_key_extraction(self):
        from mlx_agent.admission_queue import caller_key

        self.assertEqual(caller_key({"X-MLX-Agent-Id": "coder-1"}), "agent:coder-1")
        auth_key = caller_key({"Authorization": "Bearer secret-token-123"})
        self.assertTrue(auth_key.startswith("auth:"))
        self.assertNotIn("secret-token-123", auth_key)
        self.assertEqual(caller_key({}), "default")

    def test_concurrent_multithreaded_fair_admission(self):
        from mlx_agent.admission_queue import FairAdmissionQueue

        queue = FairAdmissionQueue(max_active=2, max_queued=32)
        max_observed = 0
        lock = threading.Lock()
        completed = []

        def run_one(idx):
            caller = f"agent-{idx % 3}"
            ticket = queue.enqueue(caller, payload=idx)
            try:
                ticket.wait(timeout=5.0, poll_interval=0.01)
                with lock:
                    nonlocal max_observed
                    max_observed = max(max_observed, queue.active_count)
                time.sleep(0.01)
                with lock:
                    completed.append(idx)
            finally:
                queue.release(ticket)

        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
            list(pool.map(run_one, range(12)))
        self.assertEqual(len(completed), 12)
        self.assertLessEqual(max_observed, 2)
        self.assertEqual(queue.active_count, 0)
        self.assertEqual(queue.depth, 0)


class TelemetryEwmaTests(unittest.TestCase):
    def test_ewma_updates_with_alpha_0_2_and_estimates_wait(self):
        # Clock ticks:
        # req1: begin=0, ready=0, first_token=1 (prompt=1s -> 100 tps), end=5 (decode=4s, 40-1=39? use 41 tokens -> 10 tps, service=5s)
        # req2: begin=10, ready=10, first_token=12 (prompt=2s -> 50 tps), end=14 (decode=2s, 41 tokens -> 20 tps, service=4s)
        ticks = [0.0, 0.0, 1.0, 5.0, 10.0, 10.0, 12.0, 14.0]
        tel = InferenceTelemetry(clock=mock.Mock(side_effect=ticks))

        r1 = tel.begin()
        r1.mark_ready()
        r1.feed(b'data: ' + json.dumps({'choices': [{'delta': {'content': 'hi'}}]}).encode() + b'\n\n')
        r1.feed(b'data: ' + json.dumps({'choices': [], 'usage': {'prompt_tokens': 100, 'completion_tokens': 41}}).encode() + b'\n\n')
        r1.finish(success=True)

        ewma = tel.ewma_snapshot()
        self.assertAlmostEqual(ewma["alpha"], 0.2)
        self.assertAlmostEqual(ewma["prefill_tps"], 100.0)
        self.assertAlmostEqual(ewma["decode_tps"], 10.0)
        self.assertAlmostEqual(ewma["request_duration_seconds"], 5.0)

        r2 = tel.begin()
        r2.mark_ready()
        r2.feed(b'data: ' + json.dumps({'choices': [{'delta': {'content': 'ok'}}]}).encode() + b'\n\n')
        r2.feed(b'data: ' + json.dumps({'choices': [], 'usage': {'prompt_tokens': 100, 'completion_tokens': 41}}).encode() + b'\n\n')
        r2.finish(success=True)

        ewma = tel.ewma_snapshot()
        self.assertAlmostEqual(ewma["prefill_tps"], 0.2 * 50.0 + 0.8 * 100.0)
        self.assertAlmostEqual(ewma["decode_tps"], 0.2 * 20.0 + 0.8 * 10.0)
        self.assertAlmostEqual(ewma["request_duration_seconds"], 0.2 * 4.0 + 0.8 * 5.0)

        tel.record_cold_load(2.0)
        tel.record_cold_load(7.0)
        ewma = tel.ewma_snapshot()
        self.assertAlmostEqual(ewma["cold_load_seconds"], 0.2 * 7.0 + 0.8 * 2.0)

        # estimate_wait_ms scales with position and max_active
        self.assertEqual(tel.estimate_wait_ms(position=0), 0)
        wait_pos1 = tel.estimate_wait_ms(position=1, max_active=1)
        wait_pos2 = tel.estimate_wait_ms(position=2, max_active=1)
        wait_conc = tel.estimate_wait_ms(position=2, max_active=2)
        self.assertAlmostEqual(wait_pos1, 4800, delta=10)
        self.assertAlmostEqual(wait_pos2, 9600, delta=10)
        self.assertAlmostEqual(wait_conc, 4800, delta=10)
        wait_cold = tel.estimate_wait_ms(position=1, max_active=1, cold_load=True)
        self.assertAlmostEqual(wait_cold, 4800 + 3000, delta=10)

        # Failed request must not alter EWMA
        r_fail = InferenceTelemetry(clock=mock.Mock(side_effect=[0.0, 100.0]))
        req = r_fail.begin()
        req.finish(success=False)
        self.assertIsNone(r_fail.ewma_snapshot()["request_duration_seconds"])


class PrivateServeBacklogTests(unittest.TestCase):
    def test_private_endpoint_listens_with_backlog_64(self):
        from mlx_agent.private_serve import PrivateEndpoint

        fake_sock = mock.MagicMock()
        with mock.patch("mlx_agent.private_serve.socket.socket", return_value=fake_sock),              mock.patch("mlx_agent.private_serve.os.chmod"):
            ep = PrivateEndpoint()
            try:
                fake_sock.listen.assert_called_once_with(64)
            finally:
                ep.close()


class FrontDoorHeadersAndRetiringTests(unittest.TestCase):
    def test_route_table_ignores_retiring_claims(self):
        active = {
            "path": "/models/Qwen-7B", "runtime": "mlx_lm", "jit": True,
            "port": 8101, "alive": True, "argv_match": True, "api_key_sha256": DIGEST,
        }
        retiring_direct = dict(active, port=8102, retiring=True)
        retiring_claim = dict(active, port=8103, claim={"retiring": True})
        retiring_endpoint = dict(active, port=8104, endpoint={"retiring": True})
        table = route_table([active, retiring_direct, retiring_claim, retiring_endpoint], DIGEST)
        self.assertIn("Qwen-7B", table)
        self.assertIsNotNone(table["Qwen-7B"])
        self.assertEqual(table["Qwen-7B"]["port"], 8101)

    def test_forward_preserves_x_mlx_and_retry_after_headers(self):
        seen_agent_ids = []

        class HeaderUpstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                seen_agent_ids.append(self.headers.get("X-MLX-Agent-Id"))
                if body.get("busy"):
                    raw = json.dumps({"error": {"code": "queue_full", "message": "busy"}}).encode()
                    self.send_response(429)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Retry-After", "7")
                    self.send_header("X-MLX-Queue-Position", "64")
                    self.send_header("X-MLX-Estimated-Wait-Ms", "7000")
                    self.send_header("X-MLX-Active-Requests", "4")
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                raw = json.dumps({"ok": True}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("X-MLX-Queue-Position", "2")
                self.send_header("X-MLX-Estimated-Wait-Ms", "1500")
                self.send_header("X-MLX-Active-Requests", "3")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), HeaderUpstream)
        t_up = threading.Thread(target=upstream.serve_forever, daemon=True)
        t_up.start()
        self.addCleanup(upstream.server_close)
        self.addCleanup(upstream.shutdown)

        services = [{
            "path": "/models/Chat-7B", "runtime": "mlx_lm", "jit": True,
            "port": upstream.server_port, "alive": True, "argv_match": True,
            "api_key_sha256": DIGEST,
        }]
        front = FrontDoorServer(("127.0.0.1", 0), {"api_key_sha256": DIGEST},
                                lambda: {"services": services, "errors": []})
        t_fd = threading.Thread(target=front.serve_forever, daemon=True)
        t_fd.start()
        self.addCleanup(front.server_close)
        self.addCleanup(front.shutdown)

        conn = http.client.HTTPConnection("127.0.0.1", front.server_port, timeout=5)
        try:
            conn.request(
                "POST", "/v1/chat/completions",
                json.dumps({"model": "Chat-7B", "messages": []}),
                {"Authorization": "Bearer " + AUTH_PROBE, "X-MLX-Agent-Id": "agent-alpha"},
            )
            resp = conn.getresponse()
            resp.read()
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.getheader("X-MLX-Queue-Position"), "2")
            self.assertEqual(resp.getheader("X-MLX-Estimated-Wait-Ms"), "1500")
            self.assertEqual(resp.getheader("X-MLX-Active-Requests"), "3")
        finally:
            conn.close()

        conn = http.client.HTTPConnection("127.0.0.1", front.server_port, timeout=5)
        try:
            conn.request(
                "POST", "/v1/chat/completions",
                json.dumps({"model": "Chat-7B", "messages": [], "busy": True}),
                {"Authorization": "Bearer " + AUTH_PROBE, "X-MLX-Agent-Id": "agent-beta"},
            )
            resp = conn.getresponse()
            resp.read()
            self.assertEqual(resp.status, 429)
            self.assertEqual(resp.getheader("Retry-After"), "7")
            self.assertEqual(resp.getheader("X-MLX-Queue-Position"), "64")
            self.assertEqual(resp.getheader("X-MLX-Estimated-Wait-Ms"), "7000")
            self.assertEqual(resp.getheader("X-MLX-Active-Requests"), "4")
        finally:
            conn.close()

        self.assertEqual(seen_agent_ids, ["agent-alpha", "agent-beta"])

    def test_route_table_filters_retiring_repo_and_path_services_via_locked_live_claims(self):
        from mlx_agent import model_serving
        from mlx_agent.compute import process_birth_identity

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            model_dir = root / "models--org--RepoModel" / "snapshots" / "abc123"
            model_dir.mkdir(parents=True)
            (model_dir / "config.json").write_text('{"model_type":"qwen2"}')
            resolved_model = str(model_dir.resolve())
            key = hashlib.sha256(resolved_model.encode()).hexdigest()
            state_dir = root / "state" / "mlx-agent" / "model-serving"
            state_dir.mkdir(parents=True, mode=0o700)
            os.chmod(state_dir, 0o700)
            pid = os.getpid()
            birth = process_birth_identity(pid)
            self.assertTrue(birth)
            rows = [
                {
                    "generation": "1" * 64,
                    "pid": pid,
                    "birth": birth,
                    "state": "active",
                    "kind": "service",
                    "service": {"port": 8101, "runtime": "mlx_lm", "auth_required": True},
                    "pgid": os.getpgrp(),
                    "jit": True,
                    "ready": True,
                    "retiring": False,
                },
                {
                    "generation": "2" * 64,
                    "pid": pid,
                    "birth": birth,
                    "state": "active",
                    "kind": "service",
                    "service": {"port": 8102, "runtime": "mlx_lm", "auth_required": True},
                    "pgid": os.getpgrp(),
                    "jit": True,
                    "ready": True,
                    "retiring": True,
                },
            ]
            (state_dir / f"{key}.json").write_text(json.dumps(rows))
            os.chmod(state_dir / f"{key}.json", 0o600)

            active_repo = {
                "path": None, "repo": "org/RepoModel", "model_artifact": resolved_model,
                "runtime": "mlx_lm", "jit": True, "port": 8101, "pid": pid,
                "process_started_at": birth, "alive": True, "argv_match": True, "api_key_sha256": DIGEST,
            }
            retiring_repo = dict(active_repo, port=8102)
            retiring_repo_no_artifact = dict(retiring_repo, model_artifact=None)
            active_path = dict(active_repo, path=resolved_model, repo=None, model_artifact=None)
            retiring_path = dict(active_path, port=8102)

            with mock.patch.dict(os.environ, {"XDG_STATE_HOME": str(root / "state")}), \
                 mock.patch.object(model_serving, "live_claims", wraps=model_serving.live_claims) as spy_live, \
                 mock.patch("mlx_agent.compute.process_birth_identity", wraps=process_birth_identity) as birth_checks:
                # 1. --repo with model_artifact: retiring port 8102 filtered out -> no 409 ambiguity
                table = route_table([active_repo, retiring_repo], DIGEST)
                self.assertIn("org/RepoModel", table)
                self.assertIsNotNone(table["org/RepoModel"])
                self.assertEqual(table["org/RepoModel"]["port"], 8101)
                self.assertEqual(spy_live.call_count, 1)
                birth_checks.assert_called_once_with(pid)

                # 2. --repo without model_artifact (resolved via repo selector / port match)
                with mock.patch.object(model_serving, "resolve_model", return_value=resolved_model):
                    table2 = route_table([active_repo, retiring_repo_no_artifact], DIGEST)
                    self.assertEqual(table2["org/RepoModel"]["port"], 8101)

                # 3. --path service also uses locked live_claims
                table3 = route_table([active_path, retiring_path], DIGEST)
                self.assertEqual(table3["org/RepoModel"]["port"], 8101)

                # Cancelling retirement restores the name collision on the next refresh.
                claim = model_serving.Claim(state_dir, key, rows[1]["generation"])
                claim.update(retiring=False)
                birth_checks.reset_mock()
                self.assertIsNone(route_table([active_path, retiring_path], DIGEST)["org/RepoModel"])
                birth_checks.assert_not_called()
                self.assertEqual(len(model_serving.live_claims(state_dir, key)), 2)

                # A stale reservation must not hide a new service that reused its port.
                claim.update(retiring=True, state="reserved", birth="previous owner")
                reused = dict(retiring_path, process_started_at=None)
                self.assertEqual(route_table([reused], DIGEST), {"org/RepoModel": reused})

    def test_forward_strict_header_allowlist_and_crlf_rejection(self):
        from mlx_agent.front_door import FrontDoorHandler
        from mlx_agent.jit_serve import GatewayError

        class StrictHeaderUpstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                raw = json.dumps({"ok": True}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("X-MLX-Queue-Position", "1")
                self.send_header("X-MLX-Estimated-Wait-Ms", "250")
                self.send_header("X-MLX-Active-Requests", "2")
                self.send_header("Retry-After", "3")
                self.send_header("X-MLX-Agent-Transport", "private-secret")
                self.send_header("X-MLX-Internal-Debug", "leak-me")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), StrictHeaderUpstream)
        t_up = threading.Thread(target=upstream.serve_forever, daemon=True)
        t_up.start()
        self.addCleanup(upstream.server_close)
        self.addCleanup(upstream.shutdown)

        services = [{
            "path": "/models/Chat-7B", "runtime": "mlx_lm", "jit": True,
            "port": upstream.server_port, "alive": True, "argv_match": True,
            "api_key_sha256": DIGEST,
        }]
        front = FrontDoorServer(("127.0.0.1", 0), {"api_key_sha256": DIGEST},
                                lambda: {"services": services, "errors": []})
        t_fd = threading.Thread(target=front.serve_forever, daemon=True)
        t_fd.start()
        self.addCleanup(front.server_close)
        self.addCleanup(front.shutdown)

        # Strict response allowlist: only the 4 allowlisted headers are forwarded
        conn = http.client.HTTPConnection("127.0.0.1", front.server_port, timeout=5)
        try:
            conn.request(
                "POST", "/v1/chat/completions",
                json.dumps({"model": "Chat-7B", "messages": []}),
                {"Authorization": "Bearer " + AUTH_PROBE, "X-MLX-Agent-Id": "agent-ok"},
            )
            resp = conn.getresponse()
            resp.read()
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.getheader("X-MLX-Queue-Position"), "1")
            self.assertEqual(resp.getheader("X-MLX-Estimated-Wait-Ms"), "250")
            self.assertEqual(resp.getheader("X-MLX-Active-Requests"), "2")
            self.assertEqual(resp.getheader("Retry-After"), "3")
            self.assertIsNone(resp.getheader("X-MLX-Agent-Transport"))
            self.assertIsNone(resp.getheader("X-MLX-Internal-Debug"))
        finally:
            conn.close()

        # CR/LF in X-MLX-Agent-Id is rejected with 400 invalid_header before connecting upstream
        handler = FrontDoorHandler.__new__(FrontDoorHandler)
        handler.server = front
        handler.headers = {"Authorization": "Bearer " + AUTH_PROBE, "X-MLX-Agent-Id": "evil\r\nX-Injected: 1"}
        handler.path = "/v1/chat/completions"
        with self.assertRaises(GatewayError) as ctx:
            handler._forwarded_headers()
        self.assertEqual(ctx.exception.status, 400)
        self.assertEqual(ctx.exception.code, "invalid_header")

        # CR/LF in upstream allowlisted response header is rejected and not emitted
        sent_headers = []

        class FakeResponse:
            status = 200

            def getheader(self, name, default=None):
                return "application/json" if name.lower() == "content-type" else default

            def getheaders(self):
                return [
                    ("X-MLX-Queue-Position", "2\r\nX-Injected: evil"),
                    ("X-MLX-Estimated-Wait-Ms", "500"),
                    ("X-MLX-Internal", "nope"),
                    ("Retry-After", "4\nBad: 1"),
                ]

            def read1(self, n):
                return b""

            def close(self):
                pass

        handler2 = FrontDoorHandler.__new__(FrontDoorHandler)
        handler2.headers = {"Authorization": "Bearer " + AUTH_PROBE, "X-MLX-Agent-Id": "clean-agent"}
        handler2.path = "/v1/chat/completions"
        handler2.connection = mock.MagicMock()
        handler2.server = mock.MagicMock(relay_limits=mock.MagicMock())
        handler2.wfile = mock.MagicMock()
        handler2._client_gone = lambda: False
        handler2._connect_port = lambda port: mock.MagicMock()
        handler2.send_response = mock.MagicMock()
        handler2.send_header = lambda k, v: sent_headers.append((k, v))
        handler2.end_headers = mock.MagicMock()
        fake_reply = mock.MagicMock()
        fake_reply.getresponse.return_value = FakeResponse()
        with mock.patch("mlx_agent.front_door.Reply", return_value=fake_reply):
            payload = b'{"model":"Chat-7B"}'
            handler2._forward_route(services[0], payload, {"model": "Chat-7B"}, payload)
        header_dict = dict(sent_headers)
        self.assertEqual(header_dict.get("X-MLX-Estimated-Wait-Ms"), "500")
        self.assertNotIn("X-MLX-Queue-Position", header_dict)
        self.assertNotIn("Retry-After", header_dict)
        self.assertNotIn("X-MLX-Internal", header_dict)


class JitServeQueueTests(unittest.TestCase):
    def setUp(self):
        from mlx_agent.jit_serve import GatewayServer, model_fingerprint

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.model = self.root / "model"
        self.model.mkdir()
        (self.model / "config.json").write_text('{"model_type":"qwen2"}')
        (self.model / "weights.safetensors").write_bytes(b"weights")
        self.worker = self.root / "worker.py"
        self.worker.write_text(
            "import argparse, json, time\n"
            "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n"
            "from socketserver import TCPServer\n"
            "parser = argparse.ArgumentParser()\n"
            "parser.add_argument('--model')\n"
            "parser.add_argument('--port', type=int)\n"
            "parser.add_argument('--delay', type=float, default=0.35)\n"
            "args = parser.parse_args()\n"
            "class H(BaseHTTPRequestHandler):\n"
            "    protocol_version = 'HTTP/1.1'\n"
            "    def log_message(self, *a): pass\n"
            "    def do_GET(self):\n"
            "        raw = json.dumps({'data': [{'id': args.model}]}).encode()\n"
            "        self.send_response(200)\n"
            "        self.send_header('Content-Type', 'application/json')\n"
            "        self.send_header('Content-Length', str(len(raw)))\n"
            "        self.end_headers()\n"
            "        self.wfile.write(raw)\n"
            "    def do_POST(self):\n"
            "        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))\n"
            "        time.sleep(args.delay)\n"
            "        if body.get('stream'):\n"
            "            self.send_response(200)\n"
            "            self.send_header('Content-Type', 'text/event-stream')\n"
            "            self.send_header('Connection', 'close')\n"
            "            self.end_headers()\n"
            "            self.wfile.write(b'data: ' + json.dumps({'choices':[{'delta':{'content':'ok'}}]}).encode() + b'\\n\\n')\n"
            "            usage = {'prompt_tokens':10,'completion_tokens':4,'prompt_tokens_details':{'cached_tokens':6}}\n"
            "            self.wfile.write(b'data: ' + json.dumps({'choices':[],'usage':usage}).encode() + b'\\n\\n')\n"
            "            self.wfile.write(b'data: [DONE]\\n\\n')\n"
            "            self.wfile.flush()\n"
            "            return\n"
            "        raw = json.dumps({'choices':[{'message':{'content':'ok'}}],'usage':{'prompt_tokens':10,'completion_tokens':4}}).encode()\n"
            "        self.send_response(200)\n"
            "        self.send_header('Content-Type', 'application/json')\n"
            "        self.send_header('Content-Length', str(len(raw)))\n"
            "        self.send_header('Connection', 'close')\n"
            "        self.end_headers()\n"
            "        self.wfile.write(raw)\n"
            # HTTPServer.server_bind performs reverse DNS, which can outlast the request timeout.
            "class Server(ThreadingHTTPServer):\n"
            "    def server_bind(self):\n"
            "        TCPServer.server_bind(self)\n"
            "        self.server_name, self.server_port = self.server_address[:2]\n"
            "Server(('127.0.0.1', args.port), H).serve_forever()\n"
        )
        self.config = {
            "model": str(self.model),
            "local_path": str(self.model),
            "fingerprint": model_fingerprint(self.model),
            "max_tokens": 128,
            "control_token": "ctrl-secret",
            "worker_argv": [sys.executable, str(self.worker), "--model", str(self.model), "--port", "{worker_port}"],
            "memory_policy": {"keep_loaded": True, "minimum_headroom_gb": 0},
            "memory_state_dir": str(self.root / "memory"),
            "compute_state_dir": str(self.root / "compute"),
            "max_active_requests": 1,
            "max_queued_requests": 2,
            "queue_keepalive_seconds": 0.05,
        }
        self.server = GatewayServer(("127.0.0.1", 0), self.config)
        self.server.controller.memory_probe = lambda: 100_000_000_000
        self.port = self.server.server_port
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self.thread.start()
        self.addCleanup(self._close)

    def _close(self):
        self.server.shutdown()
        self.thread.join(timeout=5)
        self.server.controller.close()
        self.server.server_close()

    def _post(self, body, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(body), headers or {})
            resp = conn.getresponse()
            raw = resp.read()
            return resp.status, dict(resp.getheaders()), raw
        finally:
            conn.close()

    def _wait_for_depth(self, depth):
        queue = self.server.controller.admission_queue
        deadline = time.monotonic() + 5
        while queue.depth != depth and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(queue.depth, depth)

    def test_queue_headers_429_sse_keepalive_and_status_exposure(self):
        # Warm the worker first so timings are deterministic
        status, headers, raw = self._post({"messages": [{"role": "user", "content": "warm"}]})
        self.assertEqual(status, 200, raw)
        lower_headers = {k.lower(): v for k, v in headers.items()}
        self.assertEqual(lower_headers["x-mlx-queue-position"], "0")
        self.assertIn("x-mlx-estimated-wait-ms", lower_headers)
        self.assertIn("x-mlx-active-requests", lower_headers)

        # Keep admission full until the gateway responds to the excess request.
        queue = self.server.controller.admission_queue
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            hold = queue.enqueue("hold-for-full-queue")
            try:
                hold.wait(timeout=5)
                f_stream = pool.submit(self._post, {"messages": [{"role": "user", "content": "2"}], "stream": True}, {"X-MLX-Agent-Id": "a2"})
                self._wait_for_depth(1)
                f_queued = pool.submit(self._post, {"messages": [{"role": "user", "content": "3"}]}, {"X-MLX-Agent-Id": "a3"})
                self._wait_for_depth(2)
                r_reject = self._post({"messages": [{"role": "user", "content": "4"}]}, {"X-MLX-Agent-Id": "a4"})
            finally:
                hold.release()
            r_stream = f_stream.result()
            r_queued = f_queued.result()

        self.assertEqual(r_reject[0], 429, r_reject[2])
        rej_headers = {k.lower(): v for k, v in r_reject[1].items()}
        self.assertIn("retry-after", rej_headers)
        self.assertEqual(json.loads(r_reject[2])["error"]["code"], "queue_full")

        self.assertEqual(r_stream[0], 200)
        self.assertIn(b": mlx-queue pos=", r_stream[2])
        self.assertIn(b"eta_ms=", r_stream[2])
        self.assertIn(b"data: [DONE]", r_stream[2])

        self.assertEqual(r_queued[0], 200)
        q_headers = {k.lower(): v for k, v in r_queued[1].items()}
        self.assertGreaterEqual(int(q_headers["x-mlx-queue-position"]), 1)

        # Queued client disconnecting immediately cancels its slot
        hold = queue.enqueue("hold-for-disconnect")
        try:
            hold.wait(timeout=5)
            raw_conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
            try:
                raw_conn.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": "drop"}]}), {"X-MLX-Agent-Id": "drop"})
                self._wait_for_depth(1)
            finally:
                raw_conn.close()
            self._wait_for_depth(0)
        finally:
            hold.release()

        # Hold a slot until two queue events arrive. Their interval is a lower
        # bound on queue time, independent of worker speed or thread scheduling.
        hold = self.server.controller.admission_queue.enqueue("hold")
        stream = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        self.addCleanup(stream.close)
        try:
            hold.wait(timeout=5)
            stream.request("POST", "/v1/chat/completions",
                           json.dumps({"messages": [{"role": "user", "content": "timing"}], "stream": True}))
            reply = stream.getresponse()
            self.assertEqual(reply.status, 200)
            self.assertTrue(reply.readline().startswith(b": mlx-queue "))
            first = time.monotonic()
            self.assertEqual(reply.readline().strip(), b"")
            self.assertTrue(reply.readline().startswith(b": mlx-queue "))
            queued_seconds = time.monotonic() - first
        finally:
            hold.release()
        self.assertIn(b"data: [DONE]", reply.read())

        # Check /_mlx/status exposes queue and ewma
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request("GET", "/_mlx/status", headers={"Authorization": "Bearer ctrl-secret"})
            resp = conn.getresponse()
            snap = json.loads(resp.read())
            self.assertEqual(resp.status, 200)
            self.assertIn("queue", snap)
            self.assertIn("ewma", snap)
            self.assertEqual(snap["queue"]["max_active"], 1)
            self.assertEqual(snap["queue"]["max_queued"], 2)
            last = snap["inference_telemetry"]["last_request"]
            self.assertEqual((last["cached_tokens"], last["uncached_tokens"]), (6, 4))
            self.assertEqual(snap["inference_telemetry"]["cache_hits"], 2)
            self.assertGreaterEqual(last["wait_seconds"], queued_seconds)
            self.assertGreaterEqual(last["first_token_seconds"], last["wait_seconds"])
            self.assertGreaterEqual(last["response_seconds"], last["first_token_seconds"])
            self.assertIsNotNone(snap["ewma"]["request_duration_seconds"])
            self.assertIsNotNone(snap["ewma"]["cold_load_seconds"])
        finally:
            conn.close()


class TaskQueueTests(unittest.TestCase):
    def setUp(self):
        from mlx_agent import task_serving
        from mlx_agent.backends import load_manifests
        from mlx_agent.compute import ComputeLease, process_birth_identity
        from mlx_agent.jit_serve import model_fingerprint
        from mlx_agent.model_serving import acquire
        from mlx_agent.task_identity import capture_identity
        from mlx_agent.task_serve import TaskServer

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.model = self.root / "model"
        self.model.mkdir()
        (self.model / "config.json").write_text('{"model_type":"laya"}')
        (self.model / "model.safetensors").write_bytes(b"fixture")
        self.gate = self.root / "release-job"
        self.order_log = self.root / "order.log"
        (self.root / "fixture_port.py").write_text(
            "import time\n"
            "from pathlib import Path\n"
            "def load(path, **options): return object(), object()\n"
            "def predict(model, tokenizer, state, questions):\n"
            f"    order_log = Path({str(self.order_log)!r})\n"
            "    with order_log.open('a') as f: f.write(state + '\\n')\n"
            "    if state.startswith('hold'):\n"
            f"        marker = Path({str(self.gate)!r})\n"
            "        deadline = time.monotonic() + 60\n"
            "        while not marker.exists():\n"
            "            if time.monotonic() >= deadline:\n"
            "                raise TimeoutError('Test did not release the held task')\n"
            "            time.sleep(0.01)\n"
            "    return {'answers': {'route': state}}\n"
        )
        identity = capture_identity(self.model, load_manifests()["mlx-embeddings"], Path(sys.executable))
        config = {
            "local_path": str(self.model),
            "model": str(self.model),
            "runtime": "tasks",
            "fingerprint": model_fingerprint(self.model),
            "jit": True,
            "task_runtime_fingerprint": task_serving.runtime_fingerprint(identity["backend"]),
            "port": 0,
            "task_identity": identity,
            "task_kinds": ["classification"],
            "task_state_dir": str(self.root / "tasks"),
            "max_tokens": 0,
            "worker_argv": [sys.executable],
            "control_token": "a" * 32,
            "memory_state_dir": str(self.root / "memory"),
            "compute_state_dir": str(self.root / "compute"),
            "memory_policy": {"keep_loaded": True},
            "max_queued_tasks": 4,
        }
        self.env_patch = mock.patch.dict(os.environ, {"XDG_STATE_HOME": str(self.root / "state")})
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)
        self.disc_patch = mock.patch("mlx_agent.service_registry.discover_services", return_value={"services": [], "errors": []})
        self.disc_patch.start()
        self.addCleanup(self.disc_patch.stop)

        self.server = TaskServer(("127.0.0.1", 0), config)
        service = {"port": self.server.server_port, "runtime": "tasks", "auth_required": False}
        claim = acquire(str(self.model), kind="service", service=service, root=self.root / "state" / "mlx-agent/model-serving")
        claim.update(state="active", pid=os.getpid(), birth=process_birth_identity(os.getpid()), pgid=os.getpgrp(), jit=False, ready=True)
        self.server.controller.resident.model_serving_claim = claim
        self.server.controller.config["port"] = self.server.server_port
        self.server.controller.resident.environment = dict(os.environ, PYTHONPATH=str(self.root))
        self.port = self.server.server_port

        def planner(model, request):
            return {
                "backend": "mlx-embeddings",
                "model": model,
                "request": request,
                "argv": [
                    sys.executable,
                    str(Path(task_serving.__file__).with_name("decide_runner.py")),
                    "--module", "fixture_port",
                    "--model", model,
                    "--request", request,
                ],
            }

        for ctx in (
            mock.patch("mlx_agent.task_kinds.plan_decide", side_effect=planner),
            mock.patch("mlx_agent.inference_runner.sync_ports"),
            mock.patch(
                "mlx_agent.task_serving.ComputeLease",
                side_effect=lambda op, root=None, **kw: ComputeLease(op, self.root / "compute", **kw),
            ),
        ):
            ctx.start()
            self.addCleanup(ctx.stop)

        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self.thread.start()
        self.addCleanup(self._close)

    def _close(self):
        self.gate.touch()
        self.server.shutdown()
        self.thread.join(timeout=5)
        self.server.controller.close()
        self.server.server_close()

    def _req(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        try:
            conn.request(method, path, json.dumps(body) if body is not None else None, headers or {})
            resp = conn.getresponse()
            raw = resp.read()
            return resp.status, {k.lower(): v for k, v in resp.getheaders()}, json.loads(raw)
        finally:
            conn.close()

    def _submit(self, state, agent=None):
        headers = {"X-MLX-Agent-Id": agent} if agent else {}
        return self._req(
            "POST",
            "/v1/tasks",
            {"kind": "classification", "parameters": {"state": state, "questions": {"route": {"type": "choice", "instructions": "c"}}}},
            headers,
        )

    def _wait_for_hold(self, identifier, state):
        # The worker records its input just before waiting for the release file.
        deadline = time.monotonic() + 15
        while not self.order_log.exists() or not self.order_log.stat().st_size:
            record = self.server.controller.store.get(identifier)
            self.assertIn(record["state"], ("starting", "running"), record)
            if time.monotonic() >= deadline:
                self.fail(f"Worker never reached {state}: {record}")
            time.sleep(0.02)
        self.assertEqual(self.order_log.read_text().splitlines(), [state])
        self.assertEqual(self.server.controller.store.get(identifier)["state"], "running")

    def test_concurrent_tasks_queue_fairly_expose_eta_keep_schema_valid_and_cap_with_429(self):
        # 1st task starts active and holds
        s1, h1, r1 = self._submit("hold-1", agent="setup")
        self.assertEqual(s1, 202, r1)
        self.assertEqual(r1["state"], "starting")
        self.assertEqual(r1["queue"]["position"], 0)
        self.assertEqual(h1["x-mlx-queue-position"], "0")
        self.assertIn("x-mlx-estimated-wait-ms", h1)
        self.assertIn("x-mlx-active-requests", h1)

        self._wait_for_hold(r1["id"], "hold-1")

        # Submit 4 queued tasks (fills max_queued_tasks=4): 3 from agent-a, 1 from agent-b
        s2, h2, r2 = self._submit("A1", agent="agent-a")
        s3, h3, r3 = self._submit("A2", agent="agent-a")
        s4, h4, r4 = self._submit("A3", agent="agent-a")
        s5, h5, r5 = self._submit("B1", agent="agent-b")
        for s, h, r in ((s2, h2, r2), (s3, h3, r3), (s4, h4, r4), (s5, h5, r5)):
            self.assertEqual(s, 202, r)
            self.assertEqual(r["state"], "starting")
            self.assertIn("queue", r)
            self.assertGreaterEqual(r["queue"]["position"], 1)
            self.assertGreaterEqual(r["queue"]["depth"], 1)
            self.assertGreaterEqual(r["queue"]["estimated_wait_seconds"], 0)
            self.assertIn("x-mlx-queue-position", h)
            # On-disk TaskStore record stays strictly schema-compatible (no extra 'queue' key!)
            stored = self.server.controller.store.get(r["id"])
            validate_record(stored)
            self.assertNotIn("queue", stored)

        # DRR places B1 at position 2 (behind A1, ahead of A2 and A3)!
        sg, hg, rg = self._req("GET", f"/v1/tasks/{r5['id']}")
        self.assertEqual(sg, 200)
        self.assertEqual(rg["state"], "starting")
        self.assertEqual(rg["queue"]["position"], 2)
        self.assertEqual(rg["queue"]["depth"], 4)
        self.assertEqual(hg["x-mlx-queue-position"], "2")

        # 5th queued task exceeds cap -> HTTP 429 + Retry-After!
        s_full, h_full, r_full = self._submit("overflow", agent="agent-c")
        self.assertEqual(s_full, 429, r_full)
        self.assertEqual(r_full["error"]["code"], "queue_full")
        self.assertIn("retry-after", h_full)

        # Cancel A3 while still queued -> immediately cancelled, frees queue slot!
        sc, _, rc = self._req("POST", f"/v1/tasks/{r4['id']}/cancel", {})
        self.assertEqual(sc, 200, rc)
        _, _, r4_after = self._req("GET", f"/v1/tasks/{r4['id']}")
        self.assertEqual(r4_after["state"], "cancelled")

        # Release hold-1 -> remaining tasks drain in DRR order: hold-1, A1, B1, A2
        self.gate.touch()
        for tid in (r1["id"], r2["id"], r3["id"], r5["id"]):
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                _, _, rec = self._req("GET", f"/v1/tasks/{tid}")
                if rec["state"] == "succeeded":
                    break
                self.assertNotEqual(rec["state"], "failed", rec)
                time.sleep(0.02)
            self.assertEqual(rec["state"], "succeeded", rec)

        order = self.order_log.read_text().splitlines()
        self.assertEqual(order, ["hold-1", "A1", "B1", "A2"])

    def test_worker_start_error_does_not_strand_the_next_task(self):
        controller = self.server.controller
        body = {"kind": "classification", "parameters": {
            "state": "retry", "questions": {"route": {"type": "choice", "instructions": "c"}}}}
        with mock.patch.object(threading.Thread, "start", side_effect=RuntimeError("thread unavailable")):
            with self.assertRaisesRegex(RuntimeError, "thread unavailable"):
                controller.submit(body)
        self.assertFalse(controller._worker_running)
        self.assertFalse(controller._task_events)
        self.assertEqual(controller.admission_queue.active_count, 0)
        records = [controller.submit(body) for _ in range(2)]
        with controller.condition:
            self.assertTrue(controller.condition.wait_for(
                lambda: not controller._task_events, timeout=5))
        for record in records:
            self.assertEqual(controller.store.get(record["id"])["state"], "succeeded")
        self.assertEqual(controller.admission_queue.active_count, 0)

    def test_maintenance_timeout_does_not_dispatch(self):
        controller = self.server.controller
        with controller.condition:
            controller.cache_control_active = True
        original = controller.condition.wait_for
        expired = threading.Event()

        def short_wait(predicate, timeout=None):
            if threading.current_thread() is controller.job_thread:
                timeout = .02
                expired.set()
            return original(predicate, timeout)

        try:
            with mock.patch.object(controller.condition, "wait_for", side_effect=short_wait):
                status, _, task = self._submit("maintenance")
                self.assertEqual(status, 202)
                self.assertTrue(expired.wait(2))
                with controller.condition:
                    self.assertTrue(original(lambda: task["id"] not in controller._task_events, timeout=3))
            self.assertFalse(self.order_log.exists())
            self.assertEqual(controller.store.get(task["id"])["error"]["code"], "maintenance_timeout")
            self.assertEqual(controller.active_requests, 0)
        finally:
            with controller.condition:
                controller.cache_control_active = False
                controller.condition.notify_all()

    def test_submit_starts_a_worker_as_previous_drain_exits(self):
        controller = self.server.controller
        queue = controller.admission_queue
        drain_found_empty = threading.Event()
        let_drain_exit = threading.Event()
        paused = False

        class DrainCondition(threading.Condition):
            def __exit__(self, *args):
                nonlocal paused
                pause = threading.current_thread() is empty_drain[0] and not paused
                if pause:
                    paused = True
                super().__exit__(*args)
                if pause:
                    drain_found_empty.set()
                    let_drain_exit.wait(5)

        empty_drain = [None]
        controller.condition = DrainCondition()
        next_admitted = queue.next_admitted

        def track_empty_check():
            ticket = next_admitted()
            if ticket is None and controller.condition._is_owned() and empty_drain[0] is None:
                empty_drain[0] = threading.current_thread()
            return ticket

        with mock.patch.object(queue, "next_admitted", side_effect=track_empty_check):
            try:
                status, _, first = self._submit("first")
                self.assertEqual(status, 202, first)
                self.assertTrue(drain_found_empty.wait(5))

                status, _, second = self._submit("second")
                self.assertEqual(status, 202, second)
            finally:
                let_drain_exit.set()

            with controller.condition:
                finished = controller.condition.wait_for(
                    lambda: controller.store.get(second["id"])["state"] == "succeeded", timeout=3,
                )
            self.assertTrue(finished, controller.store.get(second["id"]))
            self.assertEqual(self.order_log.read_text().splitlines(), ["first", "second"])

    def test_systemone_coordinates_cleanly_with_active_task_without_409(self):
        s1, _, r1 = self._submit("hold-sys", agent="task-caller")
        self.assertEqual(s1, 202)
        self._wait_for_hold(r1["id"], "hold-sys")

        def call_systemone():
            return self._req(
                "POST",
                "/v1/systemone",
                {"model": self.model.name, "state": "sys-decision",
                 "questions": {"route": {"type": "choice", "instructions": "c"}}},
                {"X-MLX-Agent-Id": "sys-caller"},
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(call_systemone)
            time.sleep(0.1)
            self.gate.touch()
            status, _, body = fut.result(timeout=10)
        self.assertEqual(status, 200, body)
        self.assertEqual(body["answers"], {"route": "sys-decision"})

    def test_submit_registers_task_event_before_enqueue_and_cleans_up_on_failure(self):
        from mlx_agent.admission_queue import QueueFullError
        from mlx_agent.jit_serve import GatewayError

        controller = self.server.controller
        original_enqueue = controller.admission_queue.enqueue
        event_present_during_enqueue = []

        def spy_enqueue(caller="default", *, ticket_id=None, cost=1.0, payload=None):
            with controller.condition:
                event_present_during_enqueue.append(ticket_id in controller._task_events)
            ticket = original_enqueue(caller, ticket_id=ticket_id, cost=cost, payload=payload)
            # Simulate ultra-fast _drain_loop finishing & signaling before submit() returns
            controller._signal_task_done(ticket_id)
            return ticket

        with mock.patch.object(controller.admission_queue, "enqueue", side_effect=spy_enqueue):
            rec = controller.submit(
                {"kind": "classification", "parameters": {"state": "fast", "questions": {"route": {"type": "choice", "instructions": "c"}}}},
                caller="fast-agent",
            )
        self.assertEqual(event_present_during_enqueue, [True])
        # wait_task must return immediately without hanging even though _signal_task_done ran inside enqueue
        done = threading.Event()

        def waiter():
            controller.wait_task(rec["id"])
            done.set()

        t = threading.Thread(target=waiter, daemon=True)
        t.start()
        self.assertTrue(done.wait(timeout=5), "wait_task hung after fast completion during submit")
        t.join(timeout=2)

        # Enqueue failure (QueueFullError) must clean up pre-registered _task_events entry
        def fail_enqueue(*args, **kwargs):
            raise QueueFullError("full", retry_after_seconds=2, depth=4, max_queued=4, estimated_wait_ms=1000, active=1)

        before_keys = set(controller._task_events)
        with mock.patch.object(controller.admission_queue, "enqueue", side_effect=fail_enqueue):
            with self.assertRaises(GatewayError) as ctx:
                controller.submit(
                    {"kind": "classification", "parameters": {"state": "reject", "questions": {"route": {"type": "choice", "instructions": "c"}}}},
                    caller="reject-agent",
                )
        self.assertEqual(ctx.exception.status, 429)
        self.assertEqual(set(controller._task_events), before_keys)

    def test_close_drains_admitted_tickets_fails_unfinished_tasks_and_unblocks_wait_task(self):
        from mlx_agent.compute import process_identity
        from mlx_agent.task_contracts import validate_request

        controller = self.server.controller
        request = validate_request({
            "schema": "task-request/1",
            "kind": "classification",
            "model_path": controller.config["local_path"],
            "parameters": {"state": "stuck-admitted", "questions": {"route": {"type": "choice", "instructions": "c"}}},
        })
        rec = controller.store.create(request, controller.config["task_identity"])
        owner = process_identity(os.getpid())
        controller.store.transition(rec["id"], ("starting",), {"supervisor": {"pid": os.getpid(), "identity": owner}})
        with controller.condition:
            controller._task_events[rec["id"]] = threading.Event()
        ticket = controller.admission_queue.enqueue("agent-admitted", ticket_id=rec["id"], payload=rec["id"])
        self.assertEqual(ticket.state, "active")

        wait_done = threading.Event()

        def run_wait():
            controller.wait_task(rec["id"])
            wait_done.set()

        waiter = threading.Thread(target=run_wait, daemon=True)
        waiter.start()
        time.sleep(0.05)
        self.assertFalse(wait_done.is_set())

        controller.close()
        self.assertTrue(wait_done.wait(timeout=5), "wait_task hung on close() with an admitted ticket")
        waiter.join(timeout=2)
        self.assertEqual(controller.admission_queue.active_count, 0)
        self.assertIsNone(controller.admission_queue.next_admitted())
        final_rec = controller.store.get(rec["id"])
        self.assertEqual(final_rec["state"], "failed")
        self.assertEqual(final_rec["error"]["code"], "endpoint_stopped")

    def test_release_after_request_keeps_task_worker_warm_across_queued_tasks_then_unloads(self):
        controller = self.server.controller
        with controller.condition:
            controller.memory_policy = dict(controller.memory_policy, keep_loaded=False, release_after_request=True)

        start_calls = []
        orig_start = controller.resident._start

        def counted_start(*args, **kwargs):
            start_calls.append(1)
            return orig_start(*args, **kwargs)

        with mock.patch.object(controller.resident, "_start", side_effect=counted_start):
            s1, _, r1 = self._submit("hold-warm", agent="agent-1")
            self.assertEqual(s1, 202, r1)
            self._wait_for_hold(r1["id"], "hold-warm")

            # Queue a second task while the first is running
            s2, _, r2 = self._submit("after-warm", agent="agent-2")
            self.assertEqual(s2, 202, r2)
            self.assertEqual(controller.admission_queue.queued_count, 1)

            # Release the first task; resident worker must stay warm across queued task #2
            self.gate.touch()
            for tid in (r1["id"], r2["id"]):
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    rec = controller.store.get(tid)
                    if rec["state"] in ("succeeded", "failed", "cancelled"):
                        break
                    time.sleep(0.02)
                self.assertEqual(controller.store.get(tid)["state"], "succeeded")

            # Wait for drain loop to finish unloading after the last task
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                if controller.model_state == "unloaded":
                    break
                time.sleep(0.02)

        self.assertEqual(len(start_calls), 1, "Resident worker unloaded and cold-reloaded between queued tasks!")
        self.assertEqual(controller.model_state, "unloaded")
        self.assertIsNone(controller.resident.process)


class ServedRunQueueSeparationTests(unittest.TestCase):
    def test_queue_wait_does_not_consume_active_execution_timeout(self):
        # Task spends 30s queued (position 2 -> position 1) while active timeout is only 15s,
        # then transitions to running and finishes 10s later -> MUST succeed!
        now = [0.0]

        def clock():
            return now[0]

        def sleep(dt):
            now[0] += 15.0  # simulate 15s passing per poll

        responses = [
            # POST /v1/tasks at t=0 -> queued at pos 2
            {"id": "task-1", "state": "starting", "queue": {"position": 2, "depth": 2, "estimated_wait_seconds": 30.0}},
            # GET poll 1 at t=15 -> still queued at pos 1
            {"id": "task-1", "state": "starting", "queue": {"position": 1, "depth": 1, "estimated_wait_seconds": 15.0}},
            # GET poll 2 at t=30 -> now running! Active deadline starts at t=30 + 15 = 45
            {"id": "task-1", "state": "running", "queue": {"position": 0, "depth": 0, "estimated_wait_seconds": 0.0}},
            # GET poll 3 at t=45 -> wait: make step 10s so t=40 < 45 -> succeeded!
            {"id": "task-1", "state": "succeeded"},
            # GET /v1/tasks/task-1/result
            {"result": {"answers": {"route": "ok"}}},
        ]

        def sleep_10(dt):
            now[0] += 10.0

        with mock.patch.object(served, "execution_limit", return_value=60),              mock.patch.object(served, "_key", return_value=None),              mock.patch.object(served, "_json", side_effect=responses):
            # t=0 POST (queued), t=10 poll1 (queued), t=20 poll2 (running -> deadline=20+15=35), t=30 poll3 (succeeded)
            result = served.run({"port": 8085}, "speak", {"text": "hi"}, None, 15, clock=clock, sleep=sleep_10)
        self.assertEqual(result["answers"], {"route": "ok"})
        self.assertEqual(result["served"]["task_id"], "task-1")

    def test_active_execution_still_enforces_timeout_after_queue_wait(self):
        now = [0.0]
        calls = []

        def fake_json(port, key, method, path, body=None):
            calls.append((method, path))
            if method == "POST" and path == "/v1/tasks":
                return {"id": "task-2", "state": "starting", "queue": {"position": 1, "depth": 1, "estimated_wait_seconds": 20.0}}
            if method == "POST" and path.endswith("/cancel"):
                return {"id": "task-2", "cancel_requested": True}
            if now[0] < 20.0:
                return {"id": "task-2", "state": "starting", "queue": {"position": 1, "depth": 1, "estimated_wait_seconds": 10.0}}
            return {"id": "task-2", "state": "running", "queue": {"position": 0, "depth": 0, "estimated_wait_seconds": 0.0}}

        def sleep_10(dt):
            now[0] += 10.0

        with mock.patch.object(served, "execution_limit", return_value=60),              mock.patch.object(served, "_key", return_value=None),              mock.patch.object(served, "_json", side_effect=fake_json):
            with self.assertRaises(InferenceError) as ctx:
                served.run({"port": 8085}, "speak", {"text": "hi"}, None, 15, clock=lambda: now[0], sleep=sleep_10)
        self.assertEqual(ctx.exception.code, "served_timeout")
        # Should have waited past t=20 (queue), then timed out after t>=35 (active execution > 15s)
        self.assertGreaterEqual(now[0], 35.0)
        self.assertIn(("POST", "/v1/tasks/task-2/cancel"), calls)

    def test_queue_timeout_cancels_task_when_queue_budget_exceeded(self):
        now = [0.0]
        calls = []

        def fake_json(port, key, method, path, body=None):
            calls.append((method, path))
            if method == "POST" and path == "/v1/tasks":
                return {"id": "task-3", "state": "starting", "queue": {"position": 5, "depth": 5, "estimated_wait_seconds": 100.0}}
            if method == "POST" and path.endswith("/cancel"):
                return {"id": "task-3", "cancel_requested": True}
            return {"id": "task-3", "state": "starting", "queue": {"position": 5, "depth": 5, "estimated_wait_seconds": 100.0}}

        def sleep_10(dt):
            now[0] += 10.0

        with mock.patch.object(served, "execution_limit", return_value=60), \
             mock.patch.object(served, "_key", return_value=None), \
             mock.patch.object(served, "_json", side_effect=fake_json):
            with self.assertRaises(InferenceError) as ctx:
                served.run({"port": 8085}, "speak", {"text": "hi"}, None, 15, clock=lambda: now[0], sleep=sleep_10, queue_timeout=25)
        self.assertEqual(ctx.exception.code, "served_queue_timeout")
        self.assertIn(("POST", "/v1/tasks/task-3/cancel"), calls)

    def test_release_after_request_and_lifecycle_guards_respect_admission_queue_counts(self):
        from mlx_agent.jit_serve import GatewayError, ModelWorker, model_fingerprint

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            model = root / "model"
            model.mkdir()
            (model / "config.json").write_text('{"model_type":"qwen2"}')
            (model / "weights.safetensors").write_bytes(b"weights")
            worker = ModelWorker({
                "model": str(model),
                "local_path": str(model),
                "runtime": "splash",
                "fingerprint": model_fingerprint(model),
                "max_tokens": 64,
                "worker_argv": [sys.executable],
                "memory_policy": {"keep_loaded": False, "release_after_request": True, "minimum_headroom_gb": 0},
                "memory_state_dir": str(root / "memory"),
                "compute_state_dir": str(root / "compute"),
                "max_active_requests": 1,
                "max_queued_requests": 2,
            })
            worker.model_state = "loaded"
            worker.process = mock.MagicMock()
            worker.process.poll.return_value = None
            worker.last_activity = 0.0

            t1 = worker.admission_queue.enqueue("a1")
            t2 = worker.admission_queue.enqueue("a2")
            self.assertEqual(worker.admission_queue.active_count, 1)
            self.assertEqual(worker.admission_queue.queued_count, 1)

            with mock.patch.object(worker, "_finish_unload") as spy_unload:
                # Guarded while active_count > 0 and queued_count > 0
                self.assertFalse(worker.unload_if_idle())
                with self.assertRaises(GatewayError) as c1:
                    worker.unload()
                self.assertEqual((c1.exception.status, c1.exception.code), (409, "model_busy"))
                with self.assertRaises(GatewayError) as c2:
                    worker.begin_idle_stop()
                self.assertEqual((c2.exception.status, c2.exception.code), (409, "model_busy"))

                # Release t1 -> t2 becomes active (active_count=1, queued_count=0): STILL guarded!
                worker.admission_queue.release(t1)
                self.assertEqual(worker.admission_queue.active_count, 1)
                self.assertEqual(worker.admission_queue.queued_count, 0)
                worker.active_requests = 1
                worker._release_request()
                self.assertEqual(worker.model_state, "loaded")
                spy_unload.assert_not_called()
                self.assertFalse(worker.unload_if_idle())
                with self.assertRaises(GatewayError) as c3:
                    worker.unload()
                self.assertEqual((c3.exception.status, c3.exception.code), (409, "model_busy"))
                with self.assertRaises(GatewayError) as c4:
                    worker.begin_idle_stop()
                self.assertEqual((c4.exception.status, c4.exception.code), (409, "model_busy"))

                # Release final ticket (active_count=0, queued_count=0): now release_after_request unloads!
                worker.admission_queue.release(t2)
                self.assertEqual(worker.admission_queue.active_count, 0)
                self.assertEqual(worker.admission_queue.queued_count, 0)
                worker.active_requests = 1
                worker._release_request()
                spy_unload.assert_called_once_with("request_complete")

    def test_default_workers_wire_expected_queue_capacities_behaviorally(self):
        from mlx_agent.admission_queue import QueueFullError
        from mlx_agent.jit_serve import ModelWorker, model_fingerprint
        from mlx_agent.task_serving import TaskModelWorker

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            model = root / "model"
            model.mkdir()
            (model / "config.json").write_text('{"model_type":"qwen2"}')
            (model / "weights.safetensors").write_bytes(b"weights")
            base_cfg = {
                "model": str(model),
                "local_path": str(model),
                "fingerprint": model_fingerprint(model),
                "max_tokens": 64,
                "port": 8085,
                "worker_argv": [sys.executable],
                "memory_policy": {"keep_loaded": True, "minimum_headroom_gb": 0},
                "memory_state_dir": str(root / "memory"),
                "compute_state_dir": str(root / "compute"),
                "task_state_dir": str(root / "tasks"),
            }
            mw = ModelWorker(dict(base_cfg))
            mw_tickets = [mw.admission_queue.enqueue(f"c{i}") for i in range(4 + 64)]
            self.assertEqual(mw.admission_queue.active_count, 4)
            self.assertEqual(mw.admission_queue.queued_count, 64)
            with self.assertRaises(QueueFullError):
                mw.admission_queue.enqueue("overflow")
            mw.admission_queue.close()
            for t in mw_tickets[:4]:
                mw.admission_queue.release(t)

            tw = TaskModelWorker(dict(base_cfg))
            tw_tickets = [tw.admission_queue.enqueue(f"t{i}", payload=f"id-{i}") for i in range(1 + 32)]
            self.assertEqual(tw.admission_queue.active_count, 1)
            self.assertEqual(tw.admission_queue.queued_count, 32)
            with self.assertRaises(QueueFullError):
                tw.admission_queue.enqueue("overflow")
            admitted = tw.admission_queue.next_admitted()
            self.assertIsNotNone(admitted)
            self.assertEqual(admitted.payload, "id-0")
            tw.admission_queue.close()
            tw.admission_queue.release(tw_tickets[0])


if __name__ == "__main__":
    unittest.main()
