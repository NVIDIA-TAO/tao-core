# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dispatcher validates before effects and never hides uncertain execution."""

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from khai.core.contracts.scope import AccessScope, SessionKey
from khai.core.contracts.tools import ToolCall, ToolDefinition, ToolFailure, ToolFailureKind, ToolResult
from khai.core.errors import NotFoundError, ProviderError, ValidationError
from khai.core.telemetry import TelemetryRecorder
from khai.harness.tools.dispatcher import SUMMARY_CHARS, DispatchContext, ToolDispatcher, call_summary
from khai.harness.tools.registry import (
    BoundTool,
    ToolContext,
    ToolEffect,
    ToolRef,
    ToolRegistry,
    execution_owner,
)


def context():
    return DispatchContext(
        allowed_tools=(ToolRef(name="echo", version="1"),),
        tool_timeout_seconds=0.02,
        tool_context=ToolContext(owner="s"),
    )


def dispatcher(handler, *, output_schema=None, **policy):
    definition = ToolDefinition(
        name="echo",
        version="1",
        description="Echo",
        input_schema={
            "type": "object",
            "properties": {"x": {"type": "integer"}},
            "required": ["x"],
            "additionalProperties": False,
        },
        output_schema=output_schema,
    )
    return ToolDispatcher(ToolRegistry((BoundTool(definition=definition, handler=handler, **policy),)))


def invoke(tool, call=None):
    return asyncio.run(
        tool.invoke(call or ToolCall(call_id="c", name="echo", arguments={"x": 2}), context())
    )


def test_a_long_call_id_is_logged_short_and_returned_whole(caplog):
    async def echo(args, ctx):
        return {"answer": args["x"]}

    signed = "call_310204__thought__" + "A" * 1500
    caplog.set_level("INFO", logger="khai.harness.tools.dispatcher")

    result = invoke(dispatcher(echo), ToolCall(call_id=signed, name="echo", arguments={"x": 2}))

    assert result.call_id == signed  # the model gets its own id back
    [record] = [r for r in caplog.records if r.getMessage() == "tool.call"]
    logged = record.khai_event_fields["call_id"]
    assert logged.startswith("call_310204__thought__") and len(logged) == 40 + 1 + 12
    invoke(dispatcher(echo), ToolCall(call_id=signed + "B", name="echo", arguments={"x": 2}))
    assert caplog.records[-1].khai_event_fields["call_id"] != logged


def test_valid_result_gets_the_turn_context():
    async def echo(args, ctx):
        assert ctx.owner == "s"
        assert args == {"x": 2}
        return {"answer": args["x"]}

    result = invoke(dispatcher(echo, output_schema={"type": "object", "required": ["answer"]}))
    assert result.ok and result.call_id == "c" and result.output == {"answer": 2}


def test_configuration_exposes_exact_dispatch_bindings_without_execution():
    async def unused(arguments, trusted):
        pytest.fail("Reading a definition must not execute its implementation")

    tool = dispatcher(unused)
    definitions = tool.definitions_for(context().allowed_tools)
    assert len(definitions) == 1
    assert definitions[0].name == "echo" and definitions[0].version == "1"


@pytest.mark.parametrize(
    "call,kind",
    [
        (ToolCall(call_id="c", name="forbidden"), ToolFailureKind.NOT_ALLOWED),
        (ToolCall(call_id="c", name="echo", arguments={}), ToolFailureKind.INVALID_ARGUMENTS),
        (ToolCall(call_id="c", name="echo", arguments={"x": True}), ToolFailureKind.INVALID_ARGUMENTS),
        (ToolCall.from_raw_arguments("c", "echo", '{"secret":'), ToolFailureKind.INVALID_ARGUMENTS),
    ],
)
def test_rejected_calls_never_execute(call, kind):
    async def never(args, ctx):
        pytest.fail("Rejected tool must not execute")

    result = invoke(dispatcher(never), call)
    assert result.failure.kind is kind and result.call_id == "c"
    assert "secret" not in str(result.to_dict())


def test_unregistered_exact_allowed_version():
    result = invoke(ToolDispatcher(ToolRegistry()))
    assert result.failure.kind is ToolFailureKind.UNKNOWN_TOOL


def test_timeout_cancels_owned_handler_without_retry():
    calls = []

    async def slow(args, ctx):
        try:
            calls.append("started")
            await asyncio.sleep(60)
        finally:
            calls.append("cleaned")

    result = invoke(dispatcher(slow))
    assert result.failure.kind is ToolFailureKind.TIMEOUT
    assert result.failure.details["outcome"] == "unknown"
    assert calls == ["started", "cleaned"]


def test_caller_cancellation_is_propagated_and_drained():
    async def exercise():
        entered, stopped = asyncio.Event(), asyncio.Event()

        async def slow(args, ctx):
            entered.set()
            try:
                await asyncio.sleep(60)
            finally:
                stopped.set()

        task = asyncio.create_task(
            dispatcher(slow).invoke(ToolCall(call_id="c", name="echo", arguments={"x": 1}), context())
        )
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert stopped.is_set()

    asyncio.run(exercise())


@pytest.mark.parametrize("output", [None, [1], {"x": float("nan")}, {"unexpected": 1}])
def test_invalid_outputs_report_failure_not_success(output):
    async def wrong(args, ctx):
        return output

    result = invoke(dispatcher(wrong, output_schema={"type": "object", "required": ["answer"]}))
    assert result.failure.kind is ToolFailureKind.TOOL_ERROR
    assert result.failure.details["outcome"] == "unknown"


def test_provider_exception_content_never_leaks():
    async def bad(args, ctx):
        raise RuntimeError("secret credential")

    result = invoke(dispatcher(bad))
    assert result.failure.kind is ToolFailureKind.INTERNAL
    assert "secret" not in str(result.to_dict())


def test_read_only_typed_error_is_correlated_safe_and_preserves_retryability():
    async def missing(args, ctx):
        raise ProviderError(
            "catalog_busy", "Catalog is temporarily unavailable", {"retry_after": 2}, retryable=True
        )

    result = invoke(dispatcher(missing, effect=ToolEffect.READ_ONLY))
    assert result.call_id == "c" and not result.ok
    assert result.failure.retryable
    assert result.failure.details == {"code": "catalog_busy", "retry_after": 2}
    assert result.failure.message == "Catalog is temporarily unavailable"


@pytest.mark.parametrize("effect", [ToolEffect.UNKNOWN, ToolEffect.SIDE_EFFECTING])
def test_mutating_or_unknown_exception_never_claims_effect_was_rejected(effect):
    async def uncertain(args, ctx):
        raise NotFoundError("missing_dataset", "Dataset was not found")

    result = invoke(dispatcher(uncertain, effect=effect))
    assert result.failure.details == {"code": "missing_dataset", "outcome": "unknown"}


def test_handler_can_return_typed_definite_failure_without_reconciliation():
    failure = ToolFailure(
        kind=ToolFailureKind.TOOL_ERROR,
        message="Rejected before submission",
        details={"code": "not_ready"},
    )

    async def rejected(args, ctx):
        return failure

    result = invoke(dispatcher(rejected, effect=ToolEffect.SIDE_EFFECTING))
    assert result.failure == failure and result.call_id == "c"


def test_dispatcher_preserves_schema_path_and_safe_parse_code():
    async def never(args, ctx):
        pytest.fail("Validation must occur before execution")

    result = invoke(dispatcher(never), ToolCall(call_id="c", name="echo", arguments={"x": "wrong"}))
    assert result.failure.details == {"code": "schema_violation"}
    assert result.failure.message.startswith("x: ")
    malformed = ToolCall.from_raw_arguments("c", "echo", "{secret")
    result = invoke(dispatcher(never), malformed)
    assert result.failure.details == {"code": "invalid_arguments_json"}
    assert "secret" not in json.dumps(result.to_dict())


def test_handler_arguments_are_detached_json_trees():
    async def inspect_input(args, ctx):
        assert json.loads(json.dumps(args)) == args
        args["x"] = 99
        return {"answer": 1}

    call = ToolCall(call_id="c", name="echo", arguments={"x": 2})
    assert invoke(dispatcher(inspect_input), call).ok
    assert call.arguments["x"] == 2


@pytest.mark.parametrize("effect,unknown", [(ToolEffect.READ_ONLY, False), (ToolEffect.UNKNOWN, True)])
def test_output_bound_returns_small_correlated_failure(effect, unknown):
    async def huge(args, ctx):
        return {"text": "sensitive content" * 1000}

    result = invoke(dispatcher(huge, effect=effect, max_output_bytes=512))
    assert result.failure.details["code"] == "tool_output_too_large"
    assert (result.failure.details.get("outcome") == "unknown") is unknown
    assert len(json.dumps(result.to_dict()).encode()) < 512
    assert "sensitive content" not in json.dumps(result.to_dict())


def test_inner_timeout_is_distinct_from_dispatch_deadline():
    async def inner(args, ctx):
        raise asyncio.TimeoutError("secret remote failure")

    result = invoke(dispatcher(inner, effect=ToolEffect.READ_ONLY))
    assert result.failure.kind is ToolFailureKind.TIMEOUT
    assert result.failure.details == {"code": "tool_reported_timeout"}
    assert "secret" not in result.failure.message


def test_handler_self_cancellation_is_a_typed_unknown_outcome():
    async def self_cancel(args, ctx):
        raise asyncio.CancelledError

    result = invoke(dispatcher(self_cancel))
    assert result.failure.kind is ToolFailureKind.CANCELLED
    assert result.failure.details == {"outcome": "unknown"}


def test_external_cancellation_survives_handler_cleanup_error():
    async def exercise():
        started = asyncio.Event()

        async def bad_cleanup(args, ctx):
            started.set()
            try:
                await asyncio.Future()
            finally:
                raise RuntimeError("secret cleanup error")

        task = asyncio.create_task(
            dispatcher(bad_cleanup).invoke(
                ToolCall(call_id="c", name="echo", arguments={"x": 1}), context()
            )
        )
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(exercise())


def test_registered_but_not_allowlisted_tool_never_executes():
    async def never(args, ctx):
        pytest.fail("A registered implementation is not automatically authorized")

    tool = dispatcher(never)
    ctx = replace(context(), allowed_tools=())
    result = asyncio.run(tool.invoke(ToolCall(call_id="c", name="echo", arguments={"x": 1}), ctx))
    assert result.failure.kind is ToolFailureKind.NOT_ALLOWED


def test_nested_handler_arguments_use_plain_json_and_cannot_mutate_call():
    async def nested(args, ctx):
        assert json.loads(json.dumps(args)) == {"nested": [{"value": 1}]}
        args["nested"][0]["value"] = 2
        return {"answer": 1}

    definition = ToolDefinition(
        name="echo", version="1", description="Nested", input_schema={"type": "object"}
    )
    tool = ToolDispatcher(ToolRegistry((BoundTool(definition=definition, handler=nested),)))
    call = ToolCall(call_id="c", name="echo", arguments={"nested": [{"value": 1}]})
    result = invoke(tool, call)
    assert result.ok and call.to_dict()["arguments"] == {"nested": [{"value": 1}]}


def test_authoritative_result_validation_reuses_schema_and_byte_limit_without_classification():
    async def never(args, trusted):
        pytest.fail("Recovered result validation must perform no effect")

    tool = dispatcher(
        never, output_schema={"type": "object", "required": ["answer"]}, max_output_bytes=512
    )
    binding = tool.registry.select(context().allowed_tools)[0]
    tool.require_result(ToolResult.succeeded("c", {"answer": 1}), binding)
    with pytest.raises(ValidationError) as schema:
        tool.require_result(ToolResult.succeeded("c", {"wrong": 1}), binding)
    assert schema.value.code == "schema_violation"
    with pytest.raises(ValidationError) as size:
        tool.require_result(ToolResult.succeeded("c", {"answer": "sensitive" * 1000}), binding)
    assert size.value.code == "tool_output_too_large"
    assert size.value.detail == {"max_output_bytes": 512}
    assert "sensitive" not in str(size.value)
    assert "outcome" not in size.value.detail


def test_saved_result_contract_validates_without_the_original_handler():
    async def never(args, trusted):
        pytest.fail("Recovery must not call a handler")

    original = dispatcher(
        never, output_schema={"type": "object", "required": ["answer"]}, max_output_bytes=512
    )
    saved = original.result_contract(context().allowed_tools, "echo")
    assert saved["definition"]["version"] == "1"
    assert original.result_contract(context().allowed_tools, "not_allowed") is None
    changed = dispatcher(never, output_schema={"type": "object", "required": ["different"]})
    changed.require_saved_result(ToolResult.succeeded("c", {"answer": 1}), saved)
    with pytest.raises(ValidationError):
        changed.require_saved_result(ToolResult.succeeded("c", {"different": 1}), saved)
    with pytest.raises(ValidationError) as oversized:
        changed.require_saved_result(ToolResult.succeeded("c", {"answer": "x" * 1000}), saved)
    assert oversized.value.code == "tool_output_too_large"


def test_telemetry_covers_denials_and_cancellation_without_arguments_or_signed_ids():
    events = []
    recorder = TelemetryRecorder(
        SimpleNamespace(emit=events.append), AccessScope(user_id="u", workspace_id="w")
    )

    async def scenario():
        entered = asyncio.Event()

        async def slow(args, ctx):
            entered.set()
            await asyncio.sleep(60)

        configured = dispatcher(slow)
        observed = ToolDispatcher(configured.registry, telemetry=recorder)
        result = await observed.invoke(
            ToolCall(call_id="PRIVATE_SIGNATURE", name="echo", arguments={"bad": "PRIVATE_ARGUMENT"}),
            context(),
        )
        assert result.failure.kind is ToolFailureKind.INVALID_ARGUMENTS
        denied = await observed.invoke(
            ToolCall(call_id="invalid", name="PRIVATE_MODEL_TEXT\n" * 50, arguments={}), context()
        )
        assert denied.failure.kind is ToolFailureKind.NOT_ALLOWED
        task = asyncio.create_task(
            observed.invoke(ToolCall(call_id="c", name="echo", arguments={"x": 1}), context())
        )
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    assert recorder.failed_events == 0 and len(events) == 3
    assert events[0].outcome == "failure" and events[0].attributes["failure_kind"] == "invalid_arguments"
    assert events[1].attributes["tool_name"] == "invalid"
    assert events[2].outcome == "cancelled"
    serialized = json.dumps([event.to_dict() for event in events])
    assert all(
        value not in serialized for value in ("PRIVATE_SIGNATURE", "PRIVATE_ARGUMENT", "PRIVATE_MODEL_TEXT")
    )


def test_a_call_about_to_run_is_announced_with_a_snippet_of_its_arguments():
    told = []

    async def echo(args, ctx):
        return {"answer": args["x"]}

    announced = DispatchContext(
        allowed_tools=(ToolRef(name="echo", version="1"),),
        tool_timeout_seconds=1,
        tool_context=ToolContext(owner="s", on_tool=lambda name, summary: told.append((name, summary))),
    )
    tool = dispatcher(echo)

    assert asyncio.run(tool.invoke(ToolCall(call_id="c", name="echo", arguments={"x": 2}), announced)).ok
    assert told == [("echo", '{"x":2}')]
    # a call that is refused before it runs is not announced
    asyncio.run(tool.invoke(ToolCall(call_id="c", name="echo", arguments={"x": "no"}), announced))
    asyncio.run(tool.invoke(ToolCall(call_id="c", name="other", arguments={}), announced))
    assert len(told) == 1


def test_the_snippet_is_the_most_telling_argument_on_one_short_line():
    assert call_summary({"script": "ls -la\n  /data", "timeout_seconds": 5}) == "script (14 characters)"
    assert call_summary({"instruction": "propose", "intent": "Train a model"}) == "Train a model"
    assert call_summary({"plan_id": "plan-1", "idempotency_key": "k"}) == "plan-1"
    assert call_summary({"limit": 3, "kind": {"a": 1}}) == '{"limit":3,"kind":{"a":1}}'
    long = call_summary({"intent": "x" * 500})
    assert len(long) == SUMMARY_CHARS and long.endswith("…")


def _write_tool(handler, *, keyed: bool):
    """A side-effecting ``echo`` that requires an ``idempotency_key`` when ``keyed``."""
    properties = {"x": {"type": "integer"}, "idempotency_key": {"type": "string"}}
    definition = ToolDefinition(
        name="echo",
        version="1",
        description="Echo",
        input_schema={
            "type": "object",
            "properties": properties,
            "required": ["x", "idempotency_key"] if keyed else ["x"],
            "additionalProperties": False,
        },
    )
    binding = BoundTool(definition=definition, handler=handler, effect=ToolEffect.SIDE_EFFECTING)
    return ToolDispatcher(ToolRegistry((binding,)))


def test_reconciling_a_keyed_write_repeats_the_identical_call_without_a_second_effect():
    effects, responses = [], {}

    async def write(args, ctx):
        key = args["idempotency_key"]
        if key not in responses:  # a repeat returns the first response
            effects.append(args["x"])
            responses[key] = {"answer": len(effects)}
        return responses[key]

    tool = _write_tool(write, keyed=True)
    call = ToolCall(call_id="c", name="echo", arguments={"x": 2, "idempotency_key": "k-1"})
    first = asyncio.run(tool.invoke(call, context()))  # had its effect; its result was lost
    reconciled = asyncio.run(tool.reconcile(call, context()))
    assert reconciled == first and effects == [2]
    unsent = ToolCall(call_id="d", name="echo", arguments={"x": 3, "idempotency_key": "k-2"})
    assert asyncio.run(tool.reconcile(unsent, context())).output == {"answer": 2}  # never ran: runs once
    assert effects == [2, 3]


def test_a_write_without_an_idempotency_key_or_with_an_unknown_repeat_is_not_reconciled():
    calls = []

    async def write(args, ctx):
        calls.append(args)
        raise ProviderError("backend_down", "Backend unavailable")

    call = ToolCall(call_id="c", name="echo", arguments={"x": 2})
    assert asyncio.run(_write_tool(write, keyed=False).reconcile(call, context())) is None
    assert calls == []
    keyed = ToolCall(call_id="c", name="echo", arguments={"x": 2, "idempotency_key": "k"})
    assert asyncio.run(_write_tool(write, keyed=True).reconcile(keyed, context())) is None
    assert len(calls) == 1  # run once, and its outcome is again unknown


def test_a_call_that_cannot_outlive_the_gateway_is_reconciled_as_cut_off_without_a_repeat():
    calls = []

    async def write(args, ctx):
        calls.append(args)
        return {}

    cut_off = ToolFailure(kind=ToolFailureKind.CANCELLED, message="The gateway stopped while it ran")
    tool = dispatcher(write, effect=ToolEffect.SIDE_EFFECTING, interrupted=cut_off)
    call = ToolCall(call_id="c", name="echo", arguments={"x": 2})
    assert asyncio.run(tool.reconcile(call, context())) == ToolResult.failed("c", cut_off)
    assert calls == []


def test_reconciling_a_read_or_a_refused_call_gives_its_definite_result():
    async def echo(args, ctx):
        return {"answer": args["x"]}

    tool = dispatcher(echo, effect=ToolEffect.READ_ONLY)
    assert asyncio.run(tool.reconcile(ToolCall(call_id="c", name="echo", arguments={"x": 2}), context())).ok
    other = ToolCall(call_id="c", name="other", arguments={})
    refused = asyncio.run(tool.reconcile(other, context()))
    assert refused.failure.kind is ToolFailureKind.NOT_ALLOWED


def test_progress_never_previews_commands_or_inputs():
    assert call_summary({"argv": ["echo", "PRIVATE"], "name": "PRIVATE"}) == "private arguments"
    assert call_summary({"stdin": "PRIVATE"}) == "private arguments"
    assert call_summary({"command": "PRIVATE"}) == "private arguments"


def test_an_unexpected_provider_error_does_not_log_command_output(caplog):
    async def failed(args, ctx):
        raise RuntimeError("PRIVATE_OUTPUT")

    result = invoke(dispatcher(failed))
    assert result.failure.kind is ToolFailureKind.INTERNAL
    assert "RuntimeError" in caplog.text and "PRIVATE_OUTPUT" not in caplog.text


def test_session_scratch_is_shared_across_invocations_only_within_the_same_full_session_key():
    key = SessionKey(session_id="s", scope=AccessScope(user_id="user", workspace_id="workspace"))
    first = ToolContext(owner="s", session=key)
    second = ToolContext(owner="s", session=key)
    assert first.invocation_id != second.invocation_id
    assert first.execution_owner == second.execution_owner == execution_owner(key)
    for other in (
        replace(key, session_id="another"),
        replace(key, scope=replace(key.scope, user_id="another")),
        replace(key, scope=replace(key.scope, workspace_id="another")),
    ):
        assert execution_owner(other) != first.execution_owner
    assert ToolContext(owner=first.execution_owner).execution_owner != first.execution_owner


def test_script_progress_logs_and_telemetry_exclude_script_and_output(caplog):
    events, progress = [], []
    recorder = TelemetryRecorder(
        SimpleNamespace(emit=events.append), AccessScope(user_id="u", workspace_id="w")
    )
    caplog.set_level("INFO", logger="khai.harness.tools.dispatcher")

    async def script(args, ctx):
        assert args["script"] == "PRIVATE_INPUT"
        return {"stdout": "PRIVATE_OUTPUT"}

    binding = BoundTool(
        definition=ToolDefinition(
            name="echo", version="1", description="Run a script", input_schema={"type": "object"}
        ),
        handler=script,
    )
    tool = ToolDispatcher(ToolRegistry((binding,)), telemetry=recorder)
    turn = context()
    turn.tool_context.on_tool = lambda name, summary: progress.append((name, summary))
    call = ToolCall(call_id="c", name="echo", arguments={"script": "PRIVATE_INPUT"})
    result = asyncio.run(tool.invoke(call, turn))

    assert result.output["stdout"] == "PRIVATE_OUTPUT"
    assert progress == [("echo", "script (13 characters)")]
    assert len(events) == 1
    assert "PRIVATE" not in json.dumps([event.to_dict() for event in events])
    assert "PRIVATE" not in caplog.text
    assert "PRIVATE" not in json.dumps([r.khai_event_fields for r in caplog.records])
