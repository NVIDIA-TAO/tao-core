# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Permission/schema gates and bounded async execution of the registered tool bindings."""

import asyncio
import hashlib
import json
import logging
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from khai.core.contracts.tools import ToolCall, ToolDefinition, ToolFailure, ToolFailureKind, ToolResult
from khai.core.errors import KhaiError, NotFoundError, ValidationError
from khai.core.telemetry import TelemetryRecorder, observe
from khai.core.validation import schema_issues, validate_json
from khai.harness.agents.definitions import ToolRef
from khai.harness.context.checkpoints import CheckpointPersistenceError
from khai.harness.logs import elapsed_ms, log_event
from khai.harness.tools.registry import BoundTool, ToolContext, ToolEffect, ToolRegistry

_LOGGER = logging.getLogger(__name__)
# A provider's call id can carry the model's reasoning signature (kilobytes); the log keeps its
# start and a digest of the whole, which still tells calls apart.
LOGGED_CALL_ID_CHARS = 40
LOGGED_CALL_ID_DIGEST_CHARS = 12
SUMMARY_CHARS = 80
# Script source and command inputs must never reach the public progress stream.
SUMMARY_ARGUMENTS = ("intent", "instruction", "text", "query", "task", "name", "plan_id")
PRIVATE_ARGUMENTS = frozenset({
    "files", "modules", "actual_record_id", "reference_record_id", "handle", "request_id",
    "actual", "reference", "tolerances",
    "script", "command", "argv", "stdin", "input", "env", "password", "token", "api_key", "credentials",
})


def call_summary(call_arguments: Mapping[str, Any]) -> str:
    """A one-line snippet of a call's arguments for the user to follow, at most ``SUMMARY_CHARS``."""
    if isinstance(script := call_arguments.get("script"), str):
        return f"script ({len(script)} characters)"
    if not PRIVATE_ARGUMENTS.isdisjoint(call_arguments):
        return "private arguments"
    for name in SUMMARY_ARGUMENTS:
        if isinstance(call_arguments.get(name), str):
            text = call_arguments[name]
            break
    else:
        text = json.dumps(call_arguments, separators=(",", ":"), default=str)
    text = " ".join(text.split())
    return text if len(text) <= SUMMARY_CHARS else text[: SUMMARY_CHARS - 1] + "…"
# The argument of a write tool that makes a repeat of the identical call return its first response.
IDEMPOTENCY_ARGUMENT = "idempotency_key"


def logged_call_id(call_id: str) -> str:
    """``call_id`` as logged: whole when short, else its start and a digest of the whole."""
    if len(call_id) <= LOGGED_CALL_ID_CHARS:
        return call_id
    digest = hashlib.sha256(call_id.encode()).hexdigest()[:LOGGED_CALL_ID_DIGEST_CHARS]
    return f"{call_id[:LOGGED_CALL_ID_CHARS]}~{digest}"


@dataclass(frozen=True, kw_only=True)
class DispatchContext:
    """One agent turn's view of the registry: the tools it may call, their default deadline and
    the turn's ``ToolContext`` handed to every handler."""

    allowed_tools: tuple[ToolRef, ...]
    tool_timeout_seconds: float
    tool_context: ToolContext


def failed_result(
    call: ToolCall, kind: ToolFailureKind, message: str, details: dict[str, Any] | None = None
) -> ToolResult:
    """A failed tool result for ``call``."""
    return ToolResult.failed(
        call.call_id, ToolFailure(kind=kind, message=message, details=details or {})
    )


def arguments(call: ToolCall) -> dict[str, Any]:
    """The call's arguments as plain JSON values (not frozen views)."""
    return call.to_dict()["arguments"]


def _execution_failure(binding: BoundTool, failure: ToolFailure) -> ToolFailure:
    """Only an explicitly read-only binding proves that no mutation is uncertain."""
    if binding.effect is ToolEffect.READ_ONLY:
        return failure
    return ToolFailure(
        kind=failure.kind,
        message=failure.message,
        retryable=failure.retryable,
        details={**failure.details, "outcome": "unknown"},
    )


def _typed_failure(error: KhaiError, kind: ToolFailureKind) -> ToolFailure:
    return ToolFailure(
        kind=kind,
        message=error.message,
        retryable=error.info.retryable,
        details={**error.detail, "code": error.code},
    )


class ToolDispatcher:
    """Execute once, never retry; propagate external cancellation.

    A timeout/exception can occur after an effect. Such failures carry unknown
    outcome evidence and require reconciliation; cancellation is not termination
    proof. Write tools therefore take a caller-chosen idempotency key, so that
    retrying the identical call after an unknown outcome cannot repeat the effect.
    """

    def __init__(self, registry: ToolRegistry, telemetry: TelemetryRecorder | None = None) -> None:
        self._registry = registry
        self._telemetry = telemetry

    @property
    def registry(self) -> ToolRegistry:
        """Expose composition identity without exposing handler execution to models."""
        return self._registry

    def binding_fingerprint(self, allowed_tools: tuple[ToolRef, ...]) -> str:
        """Hash the resolved execution policies and schemas, not only tool references."""
        return self._registry.fingerprint(allowed_tools)

    def definitions_for(self, allowed_tools: tuple[ToolRef, ...]) -> tuple[ToolDefinition, ...]:
        """The model-visible definitions of the allowed tools (all must be registered)."""
        return self._registry.definitions(allowed_tools)

    def result_contract(self, allowed_tools: tuple[ToolRef, ...], name: str) -> Mapping[str, Any] | None:
        """Snapshot output validation before an effect; recovery needs no live handler."""
        binding = next(
            (item for item in self._registry.select(allowed_tools) if item.ref.name == name), None
        )
        if binding is None:
            return None
        return {
            "definition": binding.definition.to_dict(),
            "max_output_bytes": binding.max_output_bytes,
            "implementation_version": binding.implementation_version,
        }

    @staticmethod
    def require_result(result: ToolResult, binding: BoundTool) -> None:
        """Validate output against the bound implementation's declared contract."""
        if not isinstance(binding, BoundTool):
            raise ValidationError("invalid_tool_output", "Expected typed tool binding")
        ToolDispatcher.require_saved_result(
            result,
            {"definition": binding.definition.to_dict(), "max_output_bytes": binding.max_output_bytes},
        )

    @staticmethod
    def require_saved_result(result: ToolResult, contract: Mapping[str, Any]) -> None:
        """Validate authoritative recovery with the persisted original output contract."""
        if not isinstance(result, ToolResult):
            raise ValidationError("invalid_tool_output", "Expected typed tool result")
        definition = ToolDefinition.from_dict(contract["definition"])
        limit = contract["max_output_bytes"]
        if type(limit) is not int or limit <= 0:
            raise ValidationError("invalid_tool_output_limit", "Expected positive output byte limit")
        if result.ok and definition.output_schema is not None:
            validate_json(result.output, definition.output_schema)
        failure = None
        try:
            encoded = json.dumps(result.to_dict(), ensure_ascii=False, allow_nan=False).encode("utf-8")
        except (ValueError, TypeError, RecursionError):
            failure = ValidationError("invalid_tool_output", "Tool result is not serializable JSON")
        if failure is not None:
            raise failure
        if len(encoded) > limit:
            raise ValidationError(
                "tool_output_too_large",
                "Tool result exceeds its configured byte limit",
                {"max_output_bytes": limit},
            )

    async def invoke(self, call: ToolCall, context: DispatchContext) -> ToolResult:
        """Run one model tool call; every outcome, including a failure, is a tool result.

        A refusal the handler returns stays definite. A timeout, a raised error or invalid output
        of a tool that is not read-only carries ``details.outcome: "unknown"``: the effect may have
        happened. A caller's cancellation cancels the handler and propagates. Each call is logged
        as ``tool.call`` with its duration and outcome, never its arguments or result.
        """
        started = time.monotonic()
        with observe(
            self._telemetry,
            "tool.call",
            component="tool_dispatcher",
            category="tool",
            attributes={
                "tool_name": call.name if re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", call.name) else "invalid"
            },
            tool_call_id=hashlib.sha256(call.call_id.encode()).hexdigest(),
            invocation_id=context.tool_context.invocation_id,
            session_id=context.tool_context.session.session_id if context.tool_context.session else None,
        ) as observation:
            result = await self._invoke(call, context)
            observation.outcome = "success" if result.ok else "failure"
            if result.failure is not None:
                observation.attributes["failure_kind"] = result.failure.kind.value
                if result.failure.details.get("outcome") == "unknown":
                    observation.outcome = "unknown"
        failure = result.failure
        details = failure.details if failure is not None else {}
        error = details.get("error")
        log_event(
            _LOGGER,
            "tool.call",
            tool=call.name,
            call_id=logged_call_id(call.call_id),
            duration_ms=elapsed_ms(started),
            ok=result.ok,
            failure=failure.kind.value if failure is not None else None,
            error_code=error.get("code") if isinstance(error, Mapping) else details.get("code"),
            outcome=details.get("outcome"),
        )
        return result

    async def reconcile(self, call: ToolCall, context: DispatchContext) -> ToolResult | None:
        """The outcome of ``call``, a call a run left pending when it stopped (its gateway stopped)
        before the call's result was recorded; None when that outcome cannot be known without
        risking a repeated effect.

        The call is run again only where a repeat cannot add an effect: a call the dispatcher
        refuses before any handler runs (a tool not allowed or not registered), a read-only tool, or a
        tool whose schema requires an ``idempotency_key`` (the identical call returns its first
        response when it had its effect, and has it once otherwise). A repeat whose outcome is
        again unknown gives None, as does any other tool, unless its binding says how such a call
        ended (``BoundTool.interrupted``): then that is the outcome, and nothing runs.
        """
        refs = [ref for ref in context.allowed_tools if ref.name == call.name]
        binding = None
        if refs:
            try:
                binding = self._registry.resolve(refs[0])
            except NotFoundError:
                binding = None
        if binding is not None and binding.interrupted is not None:
            return ToolResult.failed(call.call_id, binding.interrupted)
        if binding is not None and binding.effect is not ToolEffect.READ_ONLY:
            required = binding.definition.input_schema.get("required") or ()
            if IDEMPOTENCY_ARGUMENT not in required:
                return None
        result = await self.invoke(call, context)
        if result.failure is not None and result.failure.details.get("outcome") == "unknown":
            return None
        return result

    async def _invoke(self, call: ToolCall, context: DispatchContext) -> ToolResult:
        refs = [ref for ref in context.allowed_tools if ref.name == call.name]
        if not refs:
            return failed_result(
                call, ToolFailureKind.NOT_ALLOWED, f"Tool {call.name} is not allowed for this agent"
            )
        try:
            binding = self._registry.resolve(refs[0])
        except NotFoundError:
            return failed_result(
                call, ToolFailureKind.UNKNOWN_TOOL, "Allowed tool version is not registered"
            )
        if call.arguments is None:
            return failed_result(
                call,
                ToolFailureKind.INVALID_ARGUMENTS,
                "Tool arguments could not be parsed",
                {"code": call.parse_error},
            )
        issues = schema_issues(binding.definition.input_schema, arguments(call))
        if issues:
            return failed_result(
                call, ToolFailureKind.INVALID_ARGUMENTS, "; ".join(issues), {"code": "schema_violation"}
            )
        if context.tool_context.on_tool is not None:
            summary = "private arguments" if binding.private_arguments else call_summary(arguments(call))
            context.tool_context.on_tool(call.name, summary)
        activity = context.tool_context.on_tool_activity
        if activity is not None:
            activity(call, None)
        result = await self._execute(call, context, binding)
        if activity is not None:
            activity(call, result)
        return result

    async def _execute(self, call: ToolCall, context: DispatchContext, binding: BoundTool) -> ToolResult:
        timeout = context.tool_timeout_seconds
        if binding.timeout_seconds is not None:
            timeout = min(timeout, binding.timeout_seconds)
        # Handlers get a detached ordinary JSON tree, not frozen wire containers.
        operation = asyncio.create_task(binding.handler(arguments(call), context.tool_context))
        try:
            done, _ = await asyncio.wait((operation,), timeout=timeout)
        except asyncio.CancelledError:
            operation.cancel()
            await asyncio.gather(operation, return_exceptions=True)
            raise
        if not done:
            operation.cancel()
            await asyncio.gather(operation, return_exceptions=True)
            return ToolResult.failed(
                call.call_id,
                _execution_failure(
                    binding,
                    ToolFailure(kind=ToolFailureKind.TIMEOUT, message="Tool exceeded its deadline"),
                ),
            )
        try:
            output = operation.result()
        except asyncio.CancelledError:
            # A handler cancelling itself is an implementation outcome, not
            # proof that its caller requested cancellation.
            return ToolResult.failed(
                call.call_id,
                _execution_failure(
                    binding,
                    ToolFailure(kind=ToolFailureKind.CANCELLED, message="Tool cancelled itself"),
                ),
            )
        except asyncio.TimeoutError:
            return ToolResult.failed(
                call.call_id,
                _execution_failure(
                    binding,
                    ToolFailure(
                        kind=ToolFailureKind.TIMEOUT,
                        message="Tool implementation reported a timeout",
                        details={"code": "tool_reported_timeout"},
                    ),
                ),
            )
        except CheckpointPersistenceError:
            raise
        except KhaiError as error:
            return ToolResult.failed(
                call.call_id,
                _execution_failure(binding, _typed_failure(error, ToolFailureKind.TOOL_ERROR)),
            )
        except Exception as error:
            # Provider exceptions can contain command input, output or credentials.
            _LOGGER.error("tool %s failed unexpectedly (%s)", call.name, type(error).__name__)
            return ToolResult.failed(
                call.call_id,
                _execution_failure(
                    binding,
                    ToolFailure(kind=ToolFailureKind.INTERNAL, message="Tool implementation failed"),
                ),
            )
        try:
            if isinstance(output, ToolFailure):
                result = ToolResult.failed(call.call_id, output)
            elif isinstance(output, Mapping):
                result = ToolResult.succeeded(call.call_id, output)
            else:
                raise ValidationError("invalid_tool_output", "Tool output must be an object")
            self.require_result(result, binding)
            return result
        except (ValidationError, ValueError, TypeError, RecursionError) as error:
            failure = (
                _typed_failure(error, ToolFailureKind.TOOL_ERROR)
                if isinstance(error, KhaiError)
                else ToolFailure(kind=ToolFailureKind.TOOL_ERROR, message="Tool returned invalid output")
            )
            return ToolResult.failed(call.call_id, _execution_failure(binding, failure))
