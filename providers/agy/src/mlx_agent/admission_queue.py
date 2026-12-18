"""Thread-safe bounded Deficit Round-Robin admission queue with EWMA wait estimates."""
from __future__ import annotations

import collections
import hashlib
import math
import threading
import time
from uuid import uuid4

DEFAULT_WAIT_PER_SLOT_MS = 5000.0
PREFIX_HOLD_SECONDS = 0.25
CAPACITY_PROBE_SECONDS = 0.005


class QueueFullError(RuntimeError):
    """Raised when a bounded admission queue cannot accept another waiting request."""

    def __init__(self, message="The admission queue is full.", *, retry_after_seconds=1,
                 depth=0, max_queued=0, estimated_wait_ms=0, active=0):
        super().__init__(message)
        self.retry_after_seconds = max(1, int(retry_after_seconds))
        self.depth = int(depth)
        self.max_queued = int(max_queued)
        self.estimated_wait_ms = max(0, int(estimated_wait_ms))
        self.active = int(active)


class QueueCancelledError(InterruptedError):
    """Raised when a queued ticket is cancelled before admission."""


class QueueClosedError(RuntimeError):
    """Raised when the admission queue is closed."""


def _header_value(headers, name):
    if headers is None:
        return None
    if hasattr(headers, "get"):
        value = headers.get(name)
        if value is not None:
            return value
    lower = name.lower()
    items = headers.items() if hasattr(headers, "items") else ()
    for key, value in items:
        if isinstance(key, str) and key.lower() == lower:
            return value
    return None


def caller_key(headers):
    """Derive a stable, non-secret fairness key from request headers."""
    agent_id = _header_value(headers, "X-MLX-Agent-Id")
    if isinstance(agent_id, str):
        cleaned = agent_id.strip()
        if cleaned:
            return "agent:" + cleaned[:128]
    for name in ("Authorization", "x-api-key"):
        raw = _header_value(headers, name)
        if isinstance(raw, str) and raw.strip():
            token = raw.strip()
            if name == "Authorization" and token.lower().startswith("bearer "):
                token = token[7:].strip()
            if token:
                return "auth:" + hashlib.sha256(token.encode("utf-8", "replace")).hexdigest()[:16]
    return "default"


class QueueTicket:
    """Handle for one enqueued or admitted request."""

    def __init__(self, queue, ticket_id, caller, cost, payload, enqueued_at, prefix_key=None, prefix_size=0):
        self._queue = queue
        self.id = ticket_id
        self.caller = caller
        self._cost = cost
        self.payload = payload
        self._prefix_key = prefix_key
        self._prefix_size = prefix_size
        self._bypassed = False
        self.enqueued_at = enqueued_at
        self.admitted_at = None
        self.finished_at = None
        self.state = "queued"
        self.initial_position = 0
        self.initial_depth = 0
        self.initial_estimated_wait_ms = 0

    @property
    def cost(self):
        return self._cost

    @cost.setter
    def cost(self, value):
        cost = float(value)
        if not math.isfinite(cost) or cost <= 0:
            raise ValueError("cost must be a positive finite number.")
        with self._queue._lock:
            self._cost = cost
            self._queue._positions = None

    @property
    def position(self):
        return self._queue.position(self)

    @property
    def depth(self):
        return self._queue.depth

    @property
    def estimated_wait_ms(self):
        return self._queue.estimated_wait_ms(self)

    def wait(self, *, timeout=None, poll_interval=0.1, cancelled=None, on_wait=None, keepalive_interval=1.0):
        return self._queue.wait(
            self,
            timeout=timeout,
            poll_interval=poll_interval,
            cancelled=cancelled,
            on_wait=on_wait,
            keepalive_interval=keepalive_interval,
        )

    def cancel(self):
        return self._queue.cancel(self)

    def release(self, *, successful=False):
        return self._queue.release(self, successful=successful)


class FairAdmissionQueue:
    """Bounded Deficit Round-Robin queue gating concurrent model dispatch.

    Supports both blocking waiter threads (enqueue + ticket.wait + release)
    and pull-based worker loops (track_admitted=True + next_admitted + release).
    """

    def __init__(self, *, max_active=4, max_queued=64, quantum=1.0, estimator=None,
                 clock=time.monotonic, track_admitted=False, adaptive_prefix=False, auto_prefix=False,
                 prefix_budget=0):
        if type(max_active) is not int or max_active < 1:
            raise ValueError("max_active must be a positive integer.")
        if type(max_queued) is not int or max_queued < 0:
            raise ValueError("max_queued must be a non-negative integer.")
        if not math.isfinite(quantum) or quantum <= 0:
            raise ValueError("quantum must be a positive finite number.")
        if auto_prefix and adaptive_prefix:
            raise ValueError("Choose one prefix scheduling mode.")
        self.max_active = min(max_active, 2) if adaptive_prefix else max_active
        self._adaptive_prefix = adaptive_prefix and self.max_active == 2
        self._auto_prefix = auto_prefix
        self._auto_waited = False
        self._prefix_budget = prefix_budget
        self._capacity_state = None
        self._capacity_groups = 0
        self._prefix_leaders = set()
        self.max_queued = max_queued
        self._quantum = float(quantum)
        self._estimator = estimator
        self._clock = clock
        self._track_admitted = bool(track_admitted)
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._active = {}
        self._queues = collections.OrderedDict()
        self._deficits = {}
        self._positions = None
        self._tickets = {}
        self._admitted_queue = collections.deque()
        self._queued_count = 0
        self._closed = False
        self._total_enqueued = 0
        self._total_admitted = 0
        self._total_cancelled = 0
        self._total_rejected = 0
        self._prefix_promotions = 0
        self._prefix_holds = 0
        self._prefix_deadline = None
        self._partner_prefix = None

    @property
    def quantum(self):
        return self._quantum

    @quantum.setter
    def quantum(self, value):
        if not math.isfinite(value) or value <= 0:
            raise ValueError("quantum must be a positive finite number.")
        with self._lock:
            self._quantum = float(value)
            self._positions = None

    @property
    def active_count(self):
        with self._lock:
            return len(self._active)

    @property
    def depth(self):
        with self._lock:
            return self._queued_count

    @property
    def queued_count(self):
        with self._lock:
            return self._queued_count

    @property
    def closed(self):
        with self._lock:
            return self._closed

    def _resolve_locked(self, ticket_or_id):
        if isinstance(ticket_or_id, QueueTicket):
            return ticket_or_id
        return self._tickets.get(ticket_or_id)

    def _estimate_ms_locked(self, position):
        if position <= 0:
            return 0
        active = len(self._active)
        if callable(self._estimator):
            try:
                value = self._estimator(position=position, active_requests=active, max_active=self.max_active)
                if value is not None and math.isfinite(value) and value >= 0:
                    return int(round(value))
            except TypeError:
                value = self._estimator(position)
                if value is not None and math.isfinite(value) and value >= 0:
                    return int(round(value))
        return int(round((position / float(self.max_active)) * DEFAULT_WAIT_PER_SLOT_MS))

    def _drr_order_locked(self):
        """Simulate dispatch once for all queued tickets without spending deficits."""
        # The lock keeps caller queues stable. Rotate cursors instead of copying them.
        pending = collections.deque()
        for caller, items in self._queues.items():
            if items:
                tickets = iter(items)
                pending.append((tickets, next(tickets), self._deficits[caller]))
        order = {}
        while pending:
            tickets, ticket, deficit = pending.popleft()
            if deficit < ticket.cost:
                deficit += self._quantum
            while ticket is not None and deficit >= ticket.cost:
                deficit -= ticket.cost
                order[ticket] = len(order) + 1
                ticket = next(tickets, None)
            if ticket is not None:
                pending.append((tickets, ticket, deficit))
        return order

    @staticmethod
    def _prefix_window(items, *, for_promotion=True):
        """A previous bypass bars further promotion, but still counts toward reuse."""
        for index, ticket in enumerate(items):
            if index == 4 or (for_promotion and ticket._bypassed) or ticket.cost != 1 or ticket._prefix_key is None:
                break
            yield index, ticket

    def _prefer_prefix_locked(self, items, key):
        """Within one caller's turn, let each ticket be passed at most once."""
        for index, ticket in self._prefix_window(items):
            if ticket._prefix_key == key:
                if index:
                    for skipped in range(index):
                        items[skipped]._bypassed = True
                    del items[index]
                    items.appendleft(ticket)
                    self._prefix_promotions += 1
                break

    def _pop_drr_locked(self, completed=None):
        while self._queues:
            caller, items = next(iter(self._queues.items()))
            if not items:
                del self._queues[caller]
                self._deficits.pop(caller, None)
                continue
            cost = items[0].cost
            deficit = self._deficits.get(caller, 0.0)
            if deficit < cost:
                deficit += self._quantum
            if deficit >= cost:
                # Select the caller and charge its normal cost before considering locality.
                if completed is not None and completed.caller == caller:
                    self._prefer_prefix_locked(items, completed._prefix_key)
                ticket = items.popleft()
                deficit -= cost
                self._queued_count -= 1
                self._positions = None
                if not items:
                    del self._queues[caller]
                    self._deficits.pop(caller, None)
                else:
                    self._deficits[caller] = deficit
                    if deficit < items[0].cost:
                        self._queues.move_to_end(caller)
                return ticket
            self._deficits[caller] = deficit
            self._queues.move_to_end(caller)
        return None

    def _position_locked(self, ticket):
        if ticket is None or ticket.state != "queued":
            return 0
        if self._positions is None:
            self._positions = self._drr_order_locked()
        return self._positions.get(ticket, 0)

    def _prefix_width_locked(self, completed):
        """Group likely hits without sending a long prefill alongside a lone match."""
        if completed.cost != 1 or len(self._queues) != 1:
            return self.max_active
        items = self._queues.get(completed.caller)
        if not items:
            return self.max_active

        peer = next(iter(self._active.values()), None)
        if peer and (peer.caller != completed.caller or peer.cost != 1 or peer._prefix_key is None):
            return self.max_active
        keys = (completed._prefix_key, peer._prefix_key if peer else self._partner_prefix)
        matches = []
        for index, ticket in self._prefix_window(items):
            if ticket._prefix_key in keys:
                matches.append(index)
                if len(matches) == 2:
                    break
        if not matches:
            return self.max_active
        if peer:
            # Only refill from a ready pair or the queue head. A lone repeat
            # behind other work still gets the bounded peer wait.
            if (self._capacity_state != "paired" or (len(matches) == 1 and matches[0] != 0)
                    or items[matches[0]]._prefix_key != completed._prefix_key):
                return 1

        # Stable partition of at most four unit-cost jobs from one caller.
        # A skipped job becomes a barrier to every subsequent group.
        window = [items.popleft() for _ in range(matches[-1] + 1)]
        skipped = [ticket for i, ticket in enumerate(window) if i not in matches]
        for ticket in skipped:
            ticket._bypassed = True
        items.extendleft(reversed(skipped))
        items.extendleft(window[i] for i in reversed(matches))
        self._prefix_promotions += sum(old != new for new, old in enumerate(matches))
        # A completed prefix can refill its slot without waiting for the other
        # leader. Move the whole pair together so skipped work is bypassed once.
        if peer:
            return 2
        return len(matches)

    def _has_queued_repeat_locked(self, completed):
        """Only keep two slots while the next eligible window still has reuse."""
        if completed.cost != 1 or len(self._queues) != 1:
            return False
        seen = {completed._prefix_key, self._partner_prefix}
        seen.update(t._prefix_key for t in self._active.values())
        for _, ticket in self._prefix_window(self._queues.get(completed.caller, ()), for_promotion=False):
            if ticket._prefix_key in seen:
                return True
            seen.add(ticket._prefix_key)
        return False

    def _promote_locked(self, completed=None):
        promoted = []
        limit = self.max_active
        if self._capacity_state:
            if (self._capacity_state == "probe" or completed is None
                    or (self._prefix_deadline is not None and self._clock() >= self._prefix_deadline)
                    or not self._has_queued_repeat_locked(completed)):
                self._capacity_state = self._prefix_deadline = self._partner_prefix = None
        elif self._auto_prefix and self._prefix_deadline is not None:
            if completed is not None and self._clock() < self._prefix_deadline:
                self._prefix_leaders.discard(completed.id)
                if self._prefix_leaders:
                    return promoted
            self._prefix_leaders.clear()
            self._prefix_deadline = None
        if self._adaptive_prefix or self._capacity_state == "paired":
            if completed is not None and (self._prefix_deadline is None or self._clock() < self._prefix_deadline):
                limit = min(2, self._prefix_width_locked(completed))
            self._prefix_deadline = self._partner_prefix = None
            if limit == 1 and self._queued_count + len(self._active) > 1:
                self._prefix_holds += 1
                self._prefix_deadline = self._clock() + PREFIX_HOLD_SECONDS
                if self._active:
                    self._partner_prefix = completed._prefix_key
        if self.max_active != 1 or self._auto_prefix:
            completed = None
        while not self._closed and len(self._active) < limit and self._queued_count > 0:
            nxt = self._pop_drr_locked(completed)
            completed = None
            if nxt is None:
                break
            nxt.state = "active"
            nxt.admitted_at = self._clock()
            self._active[nxt.id] = nxt
            if self._track_admitted:
                self._admitted_queue.append(nxt)
            self._total_admitted += 1
            promoted.append(nxt)
        if not self._queued_count:
            self._capacity_state = None
        return promoted

    def _resume_if_due_locked(self, now, caller=None):
        if self._prefix_deadline is not None and (now >= self._prefix_deadline
                                                  or (caller is not None and caller not in self._queues)):
            self._promote_locked()
            self._cond.notify_all()

    def _probe_capacity_locked(self, ticket, now):
        """Check for a third competing prefix, then give a repeat one short window to arrive."""
        if (not self._prefix_budget or self._auto_waited or len(self._active) != 2
                or self.max_queued < 2 or self._queued_count):
            return False
        first, second = self._active.values()
        sizes = (first._prefix_size, second._prefix_size, ticket._prefix_size)
        if (first._prefix_key == second._prefix_key or min(sizes) <= 0
                or max(sizes) > self._prefix_budget or sum(sizes) <= self._prefix_budget):
            return False
        self._capacity_state = "probe"
        self._auto_waited = True
        self._prefix_deadline = now + CAPACITY_PROBE_SECONDS
        self._prefix_holds += 1
        return True

    def _wait_for_prefix_locked(self, ticket, now):
        """Give one or two active requests a head start, at most once per burst."""
        if not self._active:
            self._auto_waited = False
            return False
        if self._auto_waited and self._prefix_deadline is None and not self._capacity_state:
            return False
        if (len(self._active) <= 2 and len(self._active) < self.max_active
                and self._queued_count < self.max_queued and ticket.cost == 1
                and ticket._prefix_key is not None
                and all(t.caller == ticket.caller and t.cost == 1 and t._prefix_key is not None
                        for t in self._active.values())):
            if self._capacity_state == "paired":
                return True
            leader = next((t for t in self._active.values() if t._prefix_key == ticket._prefix_key), None)
            if self._capacity_state == "probe":
                if leader:
                    self._capacity_state = "paired"
                    self._capacity_groups += 1
                    self._prefix_deadline = None
                    return True
                if self._queued_count < 2:
                    return True
            elif leader:
                self._prefix_leaders.add(leader.id)
                if self._prefix_deadline is None:
                    self._auto_waited = True
                    self._prefix_holds += 1
                    self._prefix_deadline = now + PREFIX_HOLD_SECONDS
                return True
            elif self._probe_capacity_locked(ticket, now):
                return True
        # Release the queue before checking capacity for independent arrivals.
        if self._prefix_deadline is not None or self._capacity_state:
            self._promote_locked()
            self._cond.notify_all()
        return False

    def check_capacity(self):
        """Fail fast before expensive staging if the queue is closed or full."""
        with self._lock:
            if self._closed:
                raise QueueClosedError("Admission queue is closed.")
            if (self._auto_prefix and self._queued_count >= self.max_queued
                    and (self._prefix_deadline is not None or self._capacity_state)):
                self._promote_locked()
                self._cond.notify_all()
            elif self._prefix_deadline is not None:
                self._resume_if_due_locked(self._clock())
            if (self._queued_count or len(self._active) >= self.max_active) and self._queued_count >= self.max_queued:
                eta_ms = self._estimate_ms_locked(self._queued_count + 1)
                retry_after = max(1, int(math.ceil(eta_ms / 1000.0)))
                raise QueueFullError(
                    "The model inference queue is full; retry later.",
                    retry_after_seconds=retry_after,
                    depth=self._queued_count,
                    max_queued=self.max_queued,
                    estimated_wait_ms=eta_ms,
                    active=len(self._active),
                )

    def enqueue(self, caller="default", *, ticket_id=None, cost=1.0, payload=None, prefix_key=None, prefix_size=0):
        cleaned_caller = (str(caller).strip()[:128] if caller is not None else "") or "default"
        unit_cost = float(cost)
        if not math.isfinite(unit_cost) or unit_cost <= 0:
            raise ValueError("cost must be a positive finite number.")
        tid = str(ticket_id) if ticket_id is not None else uuid4().hex
        with self._lock:
            if self._closed:
                raise QueueClosedError("Admission queue is closed.")
            now = self._clock()
            self._resume_if_due_locked(now, cleaned_caller)
            ticket = QueueTicket(self, tid, cleaned_caller, unit_cost, payload, now, prefix_key, prefix_size)
            waiting = self._auto_prefix and self._wait_for_prefix_locked(ticket, now)
            if not waiting and len(self._active) < self.max_active and self._queued_count == 0:
                ticket.state = "active"
                ticket.admitted_at = now
                ticket.initial_position = 0
                ticket.initial_depth = 0
                ticket.initial_estimated_wait_ms = 0
                self._active[tid] = ticket
                self._tickets[tid] = ticket
                if self._track_admitted:
                    self._admitted_queue.append(ticket)
                self._total_enqueued += 1
                self._total_admitted += 1
                self._cond.notify_all()
                return ticket
            if self._queued_count >= self.max_queued:
                self._total_rejected += 1
                eta_ms = self._estimate_ms_locked(self._queued_count + 1)
                retry_after = max(1, int(math.ceil(eta_ms / 1000.0)))
                raise QueueFullError(
                    "The model inference queue is full; retry later.",
                    retry_after_seconds=retry_after,
                    depth=self._queued_count,
                    max_queued=self.max_queued,
                    estimated_wait_ms=eta_ms,
                    active=len(self._active),
                )
            queue = self._queues.get(cleaned_caller)
            if queue is None:
                queue = collections.deque()
                self._queues[cleaned_caller] = queue
                self._deficits.setdefault(cleaned_caller, 0.0)
            queue.append(ticket)
            self._queued_count += 1
            self._positions = None
            self._tickets[tid] = ticket
            self._total_enqueued += 1
            ticket.initial_position = self._position_locked(ticket)
            ticket.initial_depth = self._queued_count
            ticket.initial_estimated_wait_ms = self._estimate_ms_locked(ticket.initial_position)
            self._cond.notify_all()
            return ticket

    def wait(self, ticket, *, timeout=None, poll_interval=0.1, cancelled=None,
             on_wait=None, keepalive_interval=1.0):
        deadline = None if timeout is None else self._clock() + timeout
        poll = max(0.005, float(poll_interval))
        keepalive = max(0.01, float(keepalive_interval)) if keepalive_interval is not None else 1.0
        next_keepalive = 0.0
        while True:
            emit_state = None
            with self._lock:
                if ticket.state == "active":
                    return ticket
                if ticket.state == "cancelled":
                    raise QueueCancelledError("Queued request was cancelled.")
                if ticket.state == "done":
                    return ticket
                if self._closed:
                    self.cancel(ticket)
                    raise QueueClosedError("Admission queue is closed.")
                now = self._clock()
                if deadline is not None and now >= deadline:
                    self.cancel(ticket)
                    raise TimeoutError("Timed out waiting in the admission queue.")
                if self._prefix_deadline is not None:
                    self._resume_if_due_locked(now)
                    if ticket.state == "active":
                        return ticket
                if on_wait is not None and now >= next_keepalive:
                    pos = self._position_locked(ticket)
                    emit_state = (pos, self._queued_count, self._estimate_ms_locked(pos), len(self._active))
                    next_keepalive = now + keepalive
            if cancelled is not None and cancelled():
                self.cancel(ticket)
                raise QueueCancelledError("Client disconnected while queued.")
            if emit_state is not None:
                try:
                    on_wait(*emit_state)
                except BaseException:
                    self.cancel(ticket)
                    raise
            with self._lock:
                if ticket.state != "queued":
                    continue
                if self._closed:
                    continue
                wait_for = poll
                now = self._clock()
                if self._prefix_deadline is not None:
                    wait_for = min(wait_for, self._prefix_deadline - now)
                if deadline is not None:
                    wait_for = min(wait_for, max(0.0, deadline - now))
                if on_wait is not None:
                    wait_for = min(wait_for, max(0.0, next_keepalive - now))
                if wait_for > 0:
                    self._cond.wait(timeout=wait_for)

    def next_admitted(self):
        """Pop the next admitted ticket for pull-based worker loops."""
        with self._lock:
            if self._prefix_deadline is not None:
                self._resume_if_due_locked(self._clock())
            while self._admitted_queue:
                ticket = self._admitted_queue.popleft()
                if ticket.state == "active":
                    return ticket
            return None

    def release(self, ticket_or_id, *, successful=False):
        """Release an active slot and promote the next DRR queued ticket if any."""
        with self._lock:
            ticket = self._resolve_locked(ticket_or_id)
            if ticket is None or ticket.id not in self._active:
                return None
            del self._active[ticket.id]
            self._tickets.pop(ticket.id, None)
            ticket.state = "done"
            ticket.finished_at = self._clock()
            completed = ticket if successful and ticket._prefix_key is not None else None
            promoted = self._promote_locked(completed)
            self._cond.notify_all()
            return promoted[0] if promoted else None

    def cancel(self, ticket_or_id):
        """Immediately remove a queued ticket without consuming an active slot."""
        with self._lock:
            ticket = self._resolve_locked(ticket_or_id)
            if ticket is None or ticket.state != "queued":
                return False
            queue = self._queues.get(ticket.caller)
            removed = False
            if queue is not None:
                try:
                    queue.remove(ticket)
                    removed = True
                except ValueError:
                    removed = False
                if not queue:
                    del self._queues[ticket.caller]
                    self._deficits.pop(ticket.caller, None)
            if removed:
                self._queued_count -= 1
                self._positions = None
            ticket.state = "cancelled"
            ticket.finished_at = self._clock()
            self._tickets.pop(ticket.id, None)
            self._total_cancelled += 1
            if self._prefix_deadline is not None or self._capacity_state:
                self._promote_locked()
            self._cond.notify_all()
            return True

    def close(self):
        """Close the queue and cancel all waiting tickets; returns cancelled tickets."""
        cancelled = []
        with self._lock:
            self._closed = True
            for queue in list(self._queues.values()):
                while queue:
                    ticket = queue.popleft()
                    ticket.state = "cancelled"
                    ticket.finished_at = self._clock()
                    self._tickets.pop(ticket.id, None)
                    self._total_cancelled += 1
                    cancelled.append(ticket)
            self._queues.clear()
            self._deficits.clear()
            self._prefix_leaders.clear()
            self._capacity_state = None
            self._prefix_deadline = self._partner_prefix = None
            self._positions = None
            self._queued_count = 0
            self._cond.notify_all()
        return cancelled

    def position(self, ticket_or_id):
        with self._lock:
            return self._position_locked(self._resolve_locked(ticket_or_id))

    def estimated_wait_ms(self, ticket_or_id=None, *, position=None):
        with self._lock:
            if position is not None:
                pos = int(position)
            else:
                pos = self._position_locked(self._resolve_locked(ticket_or_id))
            return self._estimate_ms_locked(pos)

    def ticket_info(self, ticket_or_id):
        """Live queue metadata for one ticket/task id."""
        with self._lock:
            ticket = self._resolve_locked(ticket_or_id)
            pos = self._position_locked(ticket)
            eta_ms = self._estimate_ms_locked(pos)
            return {
                "position": pos,
                "depth": self._queued_count,
                "estimated_wait_ms": eta_ms,
                "estimated_wait_seconds": round(eta_ms / 1000.0, 3),
                "active_requests": len(self._active),
                "state": ticket.state if ticket is not None else "done",
            }

    def snapshot(self):
        with self._lock:
            next_pos = self._queued_count + 1 if self._queued_count or len(self._active) >= self.max_active else 0
            return {
                "active": len(self._active),
                "queued": self._queued_count,
                "max_active": self.max_active,
                "max_queued": self.max_queued,
                "callers": len(self._queues),
                "estimated_wait_ms": self._estimate_ms_locked(next_pos),
                "enqueued_total": self._total_enqueued,
                "admitted_total": self._total_admitted,
                "cancelled_total": self._total_cancelled,
                "rejected_total": self._total_rejected,
                "prefix_promotions": self._prefix_promotions,
                "prefix_holds": self._prefix_holds,
                **({"capacity_groups": self._capacity_groups} if self._prefix_budget else {}),
                "closed": self._closed,
            }
