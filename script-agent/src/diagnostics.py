"""Bounded process-local diagnostics containing only operational metadata."""

import asyncio
import os
import threading
import time
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone


_current_trace = ContextVar("diagnostic_trace", default=None)
_PROVIDER_KINDS = {"gemma", "api", "chatgpt", "local", "wyoming", "hassil"}
_ISSUE_CODES = {
    "clock-unavailable", "unsupported-home-extra", "shopping-item-not-found", "shopping-item-ambiguous",
    "incomplete-batch", "unreviewed-actions",
    "stt-disagreement", "target-unavailable", "script-unavailable", "service-not-sent", "service-rejected",
    "partial-availability",
    "confirm-value-revision", "invalid-value-revision", "no-pending-confirmation",
    "alias-not-allowed", "clarification-conflict", "unsupported-value",
    "action-mismatch", "ambiguous-target", "approved-action-changed", "chat-unavailable",
    "client-disconnected", "configuration-changed", "conflicting-actions", "conflicting-location",
    "conflicting-overlap", "group-cycle", "ineligible-target", "missing-action",
    "missing-after-dedup", "missing-reference", "missing-target", "missing-unit",
    "model-rebuilding", "negated-or-conditional", "no-pending-command", "no-tool-match",
    "partial-group-overlap", "recognition-error", "service-error", "stt-fallback-missing-audio",
    "stt-fallback-unavailable", "stt-fallback-unresolved", "target-granularity", "target-mismatch",
    "too-many-calls", "tool-domain-mismatch", "unconfirmed-parameter", "unit-mismatch",
    "unknown-tool", "unproven-scope-overlap", "unrecognized-words", "unresolved-clarification",
}


def _elapsed(start):
    return round((time.monotonic() - start) * 1000)


class Diagnostics:
    def __init__(self, maximum=128, ttl=900, clock=time.monotonic):
        self.maximum = maximum
        self.ttl = ttl
        self.clock = clock
        self.events = deque(maxlen=maximum)
        self.lock = threading.Lock()

    @classmethod
    def from_env(cls):
        maximum = int(os.environ.get("SCRIPT_AGENT_DIAGNOSTICS_MAX_EVENTS", "128"))
        ttl = int(os.environ.get("SCRIPT_AGENT_DIAGNOSTICS_TTL", "900"))
        if not (0 <= maximum <= 1024 and 1 <= ttl <= 86400):
            raise ValueError("Invalid diagnostics limits")
        return cls(maximum, ttl)

    def _expire(self, now):
        while self.events and now - self.events[0][0] >= self.ttl:
            self.events.popleft()

    def append(self, event):
        with self.lock:
            now = self.clock()
            self._expire(now)
            self.events.append((now, {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                      **event}))

    def snapshot(self):
        with self.lock:
            self._expire(self.clock())
            return [event for _, event in reversed(self.events)]

    def stt(self, event):
        self.append({"source": "stt", "outcome": "success" if event["success"] else "error",
                     "latency_ms": event["latency_ms"], "stages": [event]})


def _record(state, source, started, trace, plan=None, outcome="error"):
    event = {"source": source, "outcome": outcome, "stages": list(trace),
             "latency_ms": _elapsed(started), "issues": [], "calls": [], "corrections": 0}
    if plan is not None:
        event.update(
            outcome=plan.kind,
            issues=list(dict.fromkeys(code if code in _ISSUE_CODES else "other"
                                      for code in (issue.partition(":")[0] for issue in plan.issues))),
            calls=[result["status"] for result in plan.results],
            corrections=len(plan.stt.get("corrected", ())),
        )
    state.diagnostics.append(event)


async def trace_turn(state, source, operation):
    diagnostics = getattr(state, "diagnostics", None)
    if not diagnostics or not diagnostics.maximum:
        return await operation()
    started = time.monotonic()
    stages = []
    token = _current_trace.set(stages)
    try:
        plan = await operation()
    except asyncio.CancelledError:
        _record(state, source, started, stages, outcome="cancelled")
        raise
    except Exception:
        _record(state, source, started, stages)
        raise
    finally:
        _current_trace.reset(token)
    _record(state, source, started, stages, plan=plan)
    return plan


@contextmanager
def measure(stage, provider=None):
    stages = _current_trace.get()
    if stages is None:
        yield
        return
    start = time.monotonic()
    success = False
    try:
        yield
        success = True
    finally:
        stages.append({"stage": stage, "provider": provider if provider in _PROVIDER_KINDS else None,
                       "latency_ms": _elapsed(start), "success": success})
