# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Diagnostic contracts remain immutable, bounded and free of arbitrary payloads."""

import asyncio
import logging

import pytest

from khai.core.contracts.scope import AccessScope
from khai.core.contracts.telemetry import TelemetryEvent, normalize_timestamp
from khai.core.errors import SchemaVersionError, ValidationError
from khai.core.telemetry import TelemetryRecorder, observe


def event(**changes):
    values = dict(
        event_id="event-1",
        occurred_at="2026-11-13T08:00:00+07:00",
        scope=AccessScope(user_id="u", workspace_id="w"),
        source_id="host-a",
        component="tool_dispatcher",
        category="tool",
        event_name="tool.finished",
        measurements={"duration_ms": 12, "ttft_ms": None},
        attributes={"tool_name": "catalog"},
    )
    return TelemetryEvent(**(values | changes))


def test_round_trip_normalizes_utc_and_freezes_measurements():
    record = event()
    assert record.occurred_at == "2026-11-13T01:00:00.000000Z"
    assert TelemetryEvent.from_dict(record.to_dict()) == record
    with pytest.raises(TypeError):
        record.measurements["duration_ms"] = 99
    data = record.to_dict()
    data["schema_version"] = 99
    with pytest.raises(SchemaVersionError):
        TelemetryEvent.from_dict(data)


@pytest.mark.parametrize(
    "change",
    [
        {"occurred_at": "2026-11-13T01:00:00"},
        {"measurements": {"tokens": True}},
        {"measurements": {"tokens": float("inf")}},
        {"attributes": {"prompt": "private"}},
        {"attributes": {"tool_name": {"args": "private"}}},
        {"attributes": {"tool_name": "line1\nline2"}},
        {"component": "not a component"},
    ],
)
def test_rejects_invalid_or_payload_fields(change):
    with pytest.raises(ValidationError):
        event(**change)


def test_observe_propagates_and_resets_nested_correlation_and_purpose():
    events = []

    class Sink:
        def emit(self, value):
            events.append(value)

    recorder = TelemetryRecorder(Sink(), AccessScope(user_id="u", workspace_id="w"))
    with observe(
        recorder,
        "agent.turn",
        component="runtime",
        category="agent",
        session_id="s",
        attributes={"purpose": "agent", "agent_name": "intake"},
    ):
        recorder.record("llm.call", component="llm", category="llm", attributes={"model": "test"})
    recorder.record("unbound", component="runtime", category="agent")
    assert events[0].session_id == "s"
    assert events[0].attributes["purpose"] == "agent"
    assert events[2].session_id is None
    assert not events[2].attributes
    assert events[1].measurements["duration_ms"] >= 0


def test_failed_sink_does_not_replace_cancellation_or_tool_result():
    class Sink:
        def emit(self, value):
            raise OSError("secret-path")

    recorder = TelemetryRecorder(Sink(), AccessScope(user_id="u", workspace_id="w"))
    with pytest.raises(asyncio.CancelledError):
        with observe(recorder, "call", component="runtime", category="agent"):
            raise asyncio.CancelledError()
    assert recorder.failed_events == 1


def test_a_rejected_event_warning_names_the_event(caplog):
    """A drop is traceable to its emitter: the warning names the event, its component and its
    category — identifiers only, never values or payloads."""
    class Sink:
        def emit(self, value):
            pass

    recorder = TelemetryRecorder(Sink(), AccessScope(user_id="u", workspace_id="w"))
    with caplog.at_level(logging.WARNING, logger="khai.core.telemetry"):
        recorder.record(
            "deft.run_event",
            component="deft_runner",
            category="deft",
            measurements={"sequence": float("nan")},
        )
    assert recorder.failed_events == 1
    message = caplog.records[-1].getMessage()
    assert "rejected_events=1" in message
    assert "event_name=deft.run_event" in message
    assert "component=deft_runner" in message
    assert "category=deft" in message


def test_offsets_are_normalized_before_date_comparison():
    assert normalize_timestamp("2026-11-13T01:00:00+01:00") == "2026-11-13T00:00:00.000000Z"


def test_unbounded_integer_measurement_rejected_as_typed_error():
    with pytest.raises(ValidationError):
        event(measurements={"tokens": 10**1000})


def test_broken_rejection_reporting_still_preserves_operation_outcome():
    class Sink:
        def emit(self, value):
            raise OSError("unavailable")

        def record_rejection(self, reason):
            raise RuntimeError("also unavailable")

    recorder = TelemetryRecorder(Sink(), AccessScope(user_id="u", workspace_id="w"))
    with observe(recorder, "call", component="runtime", category="agent"):
        result = "completed"
    assert result == "completed"
    assert recorder.failed_events == 1


def test_missing_nested_identity_preserves_parent_correlation():
    events = []

    class Sink:
        def emit(self, value):
            events.append(value)

    recorder = TelemetryRecorder(Sink(), AccessScope(user_id="u", workspace_id="w"))
    with recorder.bind(session_id="parent-session", request_id="parent-request"):
        with observe(recorder, "context.built", component="context", category="context", session_id=None):
            recorder.record("llm.call", component="llm", category="llm", session_id=None, request_id=None)
        recorder.record("child.call", component="runtime", category="agent", request_id="child-request")
    assert [value.session_id for value in events] == ["parent-session"] * 3
    assert [value.request_id for value in events] == ["parent-request", "parent-request", "child-request"]


def test_turn_usage_counts_each_attempt_once_without_cache_or_reasoning_double_count():
    recorder = TelemetryRecorder(None, AccessScope(user_id="u", workspace_id="w"))
    with recorder.collect_model_usage() as usage:
        for inputs, outputs in ((100, 20), (30, 5)):
            recorder.record(
                "llm.call", component="model_provider", category="llm",
                measurements={
                    "input_tokens": inputs, "output_tokens": outputs,
                    "cached_input_tokens": 15, "reasoning_output_tokens": 4,
                },
                attributes={"model_request_id": "same-request-id"},
            )
        recorder.record(
            "agent.invocation", component="runtime", category="harness",
            measurements={"input_tokens": 999, "output_tokens": 999},
        )
    values, complete = usage.finish()
    assert values == {
        "llm_calls": 2, "input_tokens": 130, "output_tokens": 25,
        "known_input_tokens": 130, "known_output_tokens": 25,
        "llm_calls_missing_input_tokens": 0, "llm_calls_missing_output_tokens": 0,
    }
    assert complete


def test_unknown_usage_keeps_known_subtotals_and_per_direction_completeness():
    recorder = TelemetryRecorder(None, AccessScope(user_id="u", workspace_id="w"))
    with recorder.collect_model_usage() as usage:
        for measures in (
            {"input_tokens": 20, "output_tokens": 5},
            {"input_tokens": 10, "output_tokens": None},
            {"input_tokens": 0, "output_tokens": -1},
        ):
            recorder.record("llm.call", component="model_provider", category="llm", measurements=measures)
    values, complete = usage.finish()
    assert values["input_tokens"] == 30
    assert values["output_tokens"] is None
    assert values["known_output_tokens"] == 5
    assert values["llm_calls_missing_input_tokens"] == 0
    assert values["llm_calls_missing_output_tokens"] == 2
    assert not complete


def test_turn_usage_survives_sink_failure_and_is_zero_for_no_calls():
    class BrokenSink:
        def emit(self, event):
            raise OSError("database unavailable")

    recorder = TelemetryRecorder(BrokenSink(), AccessScope(user_id="u", workspace_id="w"))
    with recorder.collect_model_usage() as usage:
        recorder.record(
            "llm.call", component="model_provider", category="llm",
            measurements={"input_tokens": 4, "output_tokens": 2},
        )
    assert usage.finish()[0]["input_tokens"] == 4
    assert recorder.failed_events == 1
    with recorder.collect_model_usage() as empty:
        pass
    values, complete = empty.finish()
    assert values["input_tokens"] == values["output_tokens"] == values["llm_calls"] == 0
    assert complete


def test_concurrent_turns_inherit_usage_into_children_and_threads_without_cross_counting():
    async def scenario():
        recorder = TelemetryRecorder(None, AccessScope(user_id="u", workspace_id="w"))
        release = asyncio.Event()
        entered = 0

        async def turn(inputs):
            nonlocal entered
            with recorder.collect_model_usage() as usage:
                entered += 1
                if entered == 2:
                    release.set()
                await release.wait()

                async def child():
                    await asyncio.to_thread(
                        recorder.record, "llm.call", component="model_provider", category="llm",
                        measurements={"input_tokens": inputs, "output_tokens": 1},
                    )

                await asyncio.create_task(child())
                await child()
            return usage.finish()[0]

        first, second = await asyncio.gather(turn(5), turn(50))
        assert (first["input_tokens"], second["input_tokens"]) == (10, 100)
        assert first["llm_calls"] == second["llm_calls"] == 2

    asyncio.run(scenario())


def test_late_detached_work_cannot_change_finished_turn_but_keeps_its_own_event():
    async def scenario():
        events = []

        class Sink:
            def emit(self, event):
                events.append(event)

        recorder = TelemetryRecorder(Sink(), AccessScope(user_id="u", workspace_id="w"))
        release = asyncio.Event()

        async def detached():
            await release.wait()
            recorder.record(
                "llm.call", component="model_provider", category="llm",
                measurements={"input_tokens": 999, "output_tokens": 50},
            )

        with recorder.collect_model_usage() as usage:
            pending = asyncio.create_task(detached())
            recorder.record(
                "llm.call", component="model_provider", category="llm",
                measurements={"input_tokens": 8, "output_tokens": 3},
            )
        before = usage.finish()
        release.set()
        await pending
        assert usage.finish() == before
        assert before[0]["input_tokens"] == 8
        assert len(events) == 2

    asyncio.run(scenario())


def test_external_work_can_explicitly_detach_from_an_inherited_turn():
    recorder = TelemetryRecorder(None, AccessScope(user_id="u", workspace_id="w"))
    with recorder.collect_model_usage() as usage:
        recorder.record(
            "llm.call", component="model_provider", category="llm",
            measurements={"input_tokens": 4, "output_tokens": 1},
        )
        with recorder.without_model_usage():
            recorder.record(
                "llm.call", component="model_provider", category="llm",
                measurements={"input_tokens": 900, "output_tokens": 900},
            )
        recorder.record(
            "llm.call", component="model_provider", category="llm",
            measurements={"input_tokens": 6, "output_tokens": 2},
        )
    values, complete = usage.finish()
    assert values["input_tokens"] == 10 and values["output_tokens"] == 3
    assert values["llm_calls"] == 2 and complete


def test_malformed_usage_observation_cannot_break_the_observed_operation():
    class Sink:
        def emit(self, event):
            pytest.fail("Invalid event must not reach the sink")

    recorder = TelemetryRecorder(Sink(), AccessScope(user_id="u", workspace_id="w"))
    with recorder.collect_model_usage() as usage:
        assert recorder.record(
            "llm.call", component="model_provider", category="llm", measurements=["invalid"]
        ) is None
    assert recorder.failed_events == 1
    values, complete = usage.finish()
    assert values["input_tokens"] is None and values["output_tokens"] is None
    assert not complete
