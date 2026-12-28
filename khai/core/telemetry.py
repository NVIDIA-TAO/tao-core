# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicitly injected diagnostic helpers, correlation and scoped model usage."""

import logging
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import Lock
from time import monotonic
from typing import Any
from uuid import uuid4

from khai.core.contracts.scope import AccessScope
from khai.core.contracts.telemetry import CORRELATION_FIELDS, TelemetryEvent, utc_now
from khai.core.interfaces.telemetry import TelemetrySink
from khai.core.tracing import NO_TRACER, Tracer

_LOG = logging.getLogger(__name__)


class TelemetryRecorder:
    """Bind an explicitly supplied sink to a partition and source instance.

    Context variables contain correlation labels and turn-local usage counters.
    No provider, store, application configuration or global sink is installed.
    """

    def __init__(self, sink: TelemetrySink | None, scope: AccessScope, source_id: str = "host") -> None:
        self.sink = sink
        self.scope = scope
        self.source_id = source_id
        self._correlation: ContextVar[Mapping[str, str]] = ContextVar(f"telemetry-{uuid4()}", default={})
        self._attributes: ContextVar[Mapping[str, Any]] = ContextVar(f"telemetry-attrs-{uuid4()}", default={})
        self._model_usage: ContextVar[ModelUsageTotals | None] = ContextVar(
            f"telemetry-usage-{uuid4()}", default=None
        )
        self.failed_events = 0
        # The tracer apps attach (khai.core.tracing); NO_TRACER runs the work untraced.
        self.tracer: Tracer = NO_TRACER

    @contextmanager
    def bind(self, **ids: str | None) -> Iterator[None]:
        """Propagate correlation through nested async work, resetting on exit."""
        if set(ids) - CORRELATION_FIELDS:
            raise ValueError("Unknown telemetry correlation field")
        token = self._correlation.set(
            {**self._correlation.get(), **{k: v for k, v in ids.items() if v is not None}}
        )
        try:
            yield
        finally:
            self._correlation.reset(token)

    @contextmanager
    def bind_attributes(self, **attributes: Any) -> Iterator[None]:
        """Bind safe categorical labels for nested operations, then restore them."""
        token = self._attributes.set({**self._attributes.get(), **attributes})
        try:
            yield
        finally:
            self._attributes.reset(token)

    def context(self) -> tuple[dict[str, str], dict[str, Any]]:
        """Copies of the correlation IDs and contextual labels bound for the current task.

        The labels are the safe categorical attributes ``bind_attributes`` set (``purpose``,
        ``agent_name``, ``agent_version``, ``task_name`` from ``observe``). Neither copy contains
        content, and changing a copy changes nothing bound.
        """
        return dict(self._correlation.get()), dict(self._attributes.get())

    @contextmanager
    def collect_model_usage(self) -> Iterator["ModelUsageTotals"]:
        """Collect provider ``llm.call`` facts for the current turn and its awaited work.

        Async child tasks and ``to_thread`` inherit this scope. Closing it freezes
        totals, so detached work completing later cannot amend a finished turn.
        Calls outside this scope are still recorded but are not charged to it.
        """
        totals = ModelUsageTotals()
        token = self._model_usage.set(totals)
        try:
            yield totals
        finally:
            totals.finish()
            self._model_usage.reset(token)

    @contextmanager
    def without_model_usage(self) -> Iterator[None]:
        """Detach independently scheduled work from any inherited chat-turn total."""
        token = self._model_usage.set(None)
        try:
            yield
        finally:
            self._model_usage.reset(token)

    def record(
        self,
        event_name: str,
        *,
        component: str,
        category: str,
        outcome: str | None = None,
        measurements: Mapping[str, Any] | None = None,
        attributes: Mapping[str, Any] | None = None,
        event_id: str | None = None,
        occurred_at: str | None = None,
        **ids: str | None,
    ) -> str | None:
        """Emit safe diagnostics without changing the observed operation's result."""
        try:
            # Count measured usage before queue admission: diagnostic loss must not
            # turn a known provider charge into zero in the turn's own summary.
            if event_name == "llm.call" and category == "llm":
                totals = self._model_usage.get()
                if totals is not None:
                    totals.add(measurements or {})
            if self.sink is None:
                return None
            event = TelemetryEvent(
                event_id=event_id or str(uuid4()),
                occurred_at=occurred_at or utc_now(),
                scope=self.scope,
                source_id=self.source_id,
                component=component,
                category=category,
                event_name=event_name,
                outcome=outcome,
                measurements=measurements or {},
                attributes={**self._attributes.get(), **(attributes or {})},
                **{
                    **self._correlation.get(),
                    **{key: value for key, value in ids.items() if value is not None},
                },
            )
            self.sink.emit(event)
            return event.event_id
        except Exception as error:
            # Never include messages, values or payloads in this failure report.
            self.failed_events += 1
            report = getattr(self.sink, "record_rejection", None)
            if report is not None:
                try:
                    report(type(error).__name__)
                except Exception:
                    _LOG.warning("Telemetry health reporting failed")
            if self.failed_events == 1 or self.failed_events % 100 == 0:
                _LOG.warning(
                    "Telemetry collection failed; rejected_events=%d error_type=%s",
                    self.failed_events,
                    type(error).__name__,
                )
            return None


class ModelUsageTotals:
    """In-memory usage for one chat turn, independent of telemetry delivery.

    Every provider call counts once, including failed/cancelled attempts. Missing
    input or output counts make only that total unknown; known subtotals and
    missing-call counts remain available. Cache/reasoning counts are subsets and
    are never added again. The lock supports callbacks from inherited threads.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._closed = False
        self._calls = 0
        self._known = {"input_tokens": 0, "output_tokens": 0}
        self._missing = {"input_tokens": 0, "output_tokens": 0}

    def add(self, measurements: Mapping[str, Any]) -> None:
        """Accept one completed call observation while the owning turn is open."""
        with self._lock:
            if self._closed:
                return
            self._calls += 1
            for name in self._known:
                count = measurements.get(name) if isinstance(measurements, Mapping) else None
                if type(count) is int and count >= 0:
                    self._known[name] += count
                else:
                    self._missing[name] += 1

    def finish(self) -> tuple[dict[str, int | None], bool]:
        """Freeze and return a copy of measurements plus overall completeness.

        Safe to call repeatedly. A turn with no model calls has known zero usage.
        """
        with self._lock:
            self._closed = True
            measurements: dict[str, int | None] = {"llm_calls": self._calls}
            for name, known in self._known.items():
                measurements[name] = None if self._missing[name] else known
                measurements[f"known_{name}"] = known
                measurements[f"llm_calls_missing_{name}"] = self._missing[name]
            return measurements, not any(self._missing.values())


@dataclass
class Observation:
    """Mutable accumulation local to one measured operation."""

    measurements: dict[str, Any] = field(default_factory=dict)
    attributes: dict[str, Any] = field(default_factory=dict)
    outcome: str = "success"


@contextmanager
def observe(
    recorder: TelemetryRecorder | None,
    event_name: str,
    *,
    component: str,
    category: str,
    attributes: Mapping[str, Any] | None = None,
    **ids: str | None,
) -> Iterator[Observation]:
    """Measure a sync or async body using monotonic time, including failed exits."""
    observation = Observation(attributes=dict(attributes or {}))
    started = monotonic()
    bindings = ExitStack()
    if recorder is not None:
        bindings.enter_context(recorder.bind(**ids))
        contextual = {
            key: value
            for key, value in (attributes or {}).items()
            if key in {"purpose", "agent_name", "agent_version", "task_name"}
        }
        bindings.enter_context(recorder.bind_attributes(**contextual))
    try:
        yield observation
    except BaseException as error:
        observation.outcome = (
            "cancelled" if type(error).__name__ in {"CancelledError", "KeyboardInterrupt"} else "error"
        )
        info = getattr(error, "info", None)
        code = getattr(info, "code", None)
        if code:
            observation.attributes["error_code"] = code
        raise
    finally:
        observation.measurements["duration_ms"] = (monotonic() - started) * 1000
        if recorder is not None:
            recorder.record(
                event_name,
                component=component,
                category=category,
                outcome=observation.outcome,
                measurements=observation.measurements,
                attributes=observation.attributes,
                **ids,
            )
        bindings.close()


def tracer_of(recorder: "TelemetryRecorder | None") -> Tracer:
    """The tracer attached to ``recorder``; NO_TRACER without one."""
    return recorder.tracer if recorder is not None else NO_TRACER
