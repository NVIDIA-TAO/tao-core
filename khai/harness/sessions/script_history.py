# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Script history projected from the same private checkpoints used for recovery."""

import hashlib
import re
from collections.abc import Iterator
from typing import Any

from khai.core.contracts.invocations import InvocationState
from khai.core.contracts.tools import ToolFailureKind, ToolResult
from khai.core.errors import ProviderError, ValidationError
from khai.harness.cv.schema import digest
from khai.harness.masking import mask_secrets
from khai.harness.sessions.lifecycle import SessionLifecycle
from khai.harness.tools.sandbox import DEFAULT_TIMEOUT_SECONDS, EXEC_BASH, EXEC_PYTHON


def _outcome(result: ToolResult | None) -> tuple[str, dict[str, Any]]:
    """Only report known metadata. An interrupted call is never evidence of a safe retry."""
    if result is None:
        return "pending", {}
    if failure := result.failure:
        rejected = failure.details.get("outcome") != "unknown" and failure.kind in (
            ToolFailureKind.NOT_ALLOWED, ToolFailureKind.INVALID_ARGUMENTS, ToolFailureKind.UNKNOWN_TOOL,
        )
        return ("rejected" if rejected else "unknown"), {"failure_kind": failure.kind.value}
    output = result.output or {}
    facts: dict[str, Any] = {
        k: output[k] for k in ("exit_code", "duration_ms", "device") if type(output.get(k)) is int
    }
    worker = output.get("worker")
    if isinstance(worker, str) and re.fullmatch(r"[\w.-]{1,128}", worker):
        facts["worker"] = mask_secrets(worker)
    if type(output.get("truncated")) is bool:
        facts["truncated"] = output["truncated"]
    if output.get("stopped") in ("timeout", "output_limit", "cancelled"):
        return "stopped", {**facts, "stopped": output["stopped"]}
    if "exit_code" not in facts or output.get("stopped"):
        return "unknown", facts
    return ("succeeded" if facts["exit_code"] == 0 else "failed"), facts


def _records(invocation: InvocationState, index: int) -> Iterator[dict[str, Any]]:
    """Pair each call with its own result, even if another turn reuses a provider call ID."""
    results = {}
    for position in reversed(range(len(invocation.messages))):
        message = invocation.messages[position]
        if message.tool_result is not None:
            results[message.tool_result.call_id] = message.tool_result
        for call in reversed(message.tool_calls):
            result = results.pop(call.call_id, None)
            if call.name not in (EXEC_BASH, EXEC_PYTHON):
                continue
            args = call.arguments or {}
            request: dict[str, Any] = {
                "invocation_id": invocation.key.invocation_id,
                "invocation_created_at": invocation.created_at,
                "tool": call.name,
            }
            if isinstance(script := args.get("script"), str):
                request["script_sha256"] = hashlib.sha256(script.encode()).hexdigest()
            timeout = args.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS)
            if type(timeout) is int:
                request["requested_timeout_seconds"] = timeout
            identity = digest([invocation.key.to_dict(), position, call.call_id])
            state, facts = _outcome(result)
            yield {
                "record_id": f"{index:020d}-{identity[:32]}",
                "request": request,
                "state": state,
                "result": facts,
            }


async def script_history(
    sessions: SessionLifecycle, session_id: str, limit: int, before: str | None
) -> tuple[list[dict[str, Any]], str | None]:
    """Newest invocations first. Resume at a scoped record, unaffected by newly appended calls."""
    session = await sessions.restore(session_id)
    start = len(session.invocations) - 1
    if before is not None:
        if not re.fullmatch(r"[0-9]{20}-[0-9a-f]{32}", before) or int(before[:20]) > start:
            raise ValidationError("invalid_cursor", "Invalid script history cursor")
        start = int(before[:20])
    records = []
    for index in reversed(range(start + 1)):
        key = session.invocations[index]
        invocation = await sessions.stores.invocations.load(key)
        if invocation is None or invocation.key != key:
            raise ProviderError("invalid_invocation_snapshot", "Script history is unavailable")
        for record in _records(invocation, index):
            if before is not None:
                if record["record_id"] == before:
                    before = None
                continue
            if len(records) == limit:
                return records, records[-1]["record_id"]
            records.append(record)
        if before is not None:
            raise ValidationError("invalid_cursor", "Invalid script history cursor")
    return records, None
