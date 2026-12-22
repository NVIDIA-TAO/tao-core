# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ``exec_bash`` and ``exec_python`` tools: an agent runs a script it wrote in its owner's
sandbox (``khai.core.interfaces.sandbox.CodeSandbox``).

An agent that has them also has the ``run-code`` skill (``SANDBOX_SKILL``), which says what the
sandbox holds and how to work in it. Each result is small (the sandbox keeps only the start and end
of a long output), and the tool-result window clears it, and the script in its call, once newer
results come (``khai.harness.context.tool_results``).
"""

import asyncio
import json
import logging
import re
import shlex
from collections.abc import Mapping
from dataclasses import replace
from functools import partial
from typing import Any

from khai.core.contracts.script_provenance import valid_record_id
from khai.core.contracts.tools import ToolCall, ToolDefinition, ToolFailure, ToolFailureKind, ToolResult
from khai.core.errors import KhaiError
from khai.core.interfaces.sandbox import CodeSandbox, GpuSandbox, ScriptProvenanceStore
from khai.harness.agents.definitions import ToolRef
from khai.harness.logs import log_event, mask_secrets
from khai.harness.tools.files import file_bindings
from khai.harness.tools.processes import READ_PROCESS, START_PROCESS, STOP_PROCESS, process_bindings
from khai.harness.tools.reference import INSPECT_REFERENCE, reference_binding
from khai.harness.tools.registry import BoundTool, ToolContext, ToolEffect
from khai.harness.tools.script_policy import (
    DEFAULT_TIMEOUT_SECONDS,
    MAX_TIMEOUT_SECONDS,
    POLICY_FIELDS,
    resolve_script,
)
from khai.harness.tools.script_provenance import recorded_script

_LOGGER = logging.getLogger(__name__)
EXEC_BASH = "exec_bash"
EXEC_PYTHON = "exec_python"
SANDBOX_TOOL_REFS = (ToolRef(name=EXEC_BASH, version="1"), ToolRef(name=EXEC_PYTHON, version="1"))
SANDBOX_SKILL = "run-code"
MAX_SCRIPT_CHARS = 200_000
_PREVIEW_CHARS = 4096
_PREVIEW_LINES = 40
_SENSITIVE = re.compile(
    r"(?i)(?:api[_-]?key|token|secret|passw(?:or)?d|authorization|credential)[\"']?\s*(?:[=:]|\s)"
    r"|://[^/\s]+@|-----BEGIN .*PRIVATE KEY-----"
)
TRUNCATED = (
    "Only the start and end of the output are shown. Write long output to a file in your working "
    "folder and print just what you need from it (head, tail, grep, counts)."
)
STOPPED = {
    "cancelled": "This command was cancelled. Do not retry it.",
    "timeout": "The script passed its timeout and was stopped; what it printed before is shown.",
    "output_limit": (
        "The script printed too much and was stopped. Write long output to a file in your working "
        "folder and print just what you need from it."
    ),
}


def _preview(text: str) -> str:
    """Keep only a bounded, best-effort redacted preview for the requesting terminal."""
    # Include context past the cut so a key or signed URL crossing it can still be recognized.
    sample = text[:_PREVIEW_CHARS * 2]
    if _SENSITIVE.search(sample):
        return "[redacted]"
    masked = mask_secrets(sample)
    preview = "\n".join(masked[:_PREVIEW_CHARS].split("\n")[:_PREVIEW_LINES])
    return preview if sample == text and preview == masked else preview + "\n[preview clipped]"


def _status(output: Mapping[str, Any]) -> dict[str, Any]:
    """Select content-free, typed fields for logs and the command result."""
    fields = {key: output[key] for key in ("exit_code", "duration_ms") if type(output.get(key)) is int}
    if isinstance(output.get("stopped"), str) and output["stopped"] in STOPPED:
        fields["stopped"] = output["stopped"]
    if output.get("cleanup") in ("confirmed", "uncertain"):
        fields["cleanup"] = output["cleanup"]
    for key in ("workspace_reset", "truncated"):
        if output.get(key) is True:
            fields[key] = True
    return fields


def command_preview(call: ToolCall, result: ToolResult | None) -> dict[str, Any] | None:
    """Select display fields for an opted-in chat. Never forward arbitrary arguments or errors."""
    commands = (EXEC_BASH, EXEC_PYTHON, INSPECT_REFERENCE, START_PROCESS, READ_PROCESS, STOP_PROCESS)
    verification = call.name == "workspace_diff" and (call.arguments or {}).get("verify_argv")
    if call.name not in commands and not verification:
        return None
    if result is None:
        args = call.arguments or {}
        if verification:
            script = shlex.join(verification)
        elif call.name == INSPECT_REFERENCE:
            script = "Static inspection of selected reference files and modules"
        elif call.name in (READ_PROCESS, STOP_PROCESS):
            script = "Read process output" if call.name == READ_PROCESS else "Request process termination"
        elif not isinstance(script := args.get("script"), str):
            return None
        data = {"tool": call.name, "script": _preview(script)}
        if args.get("environment") == "pytorch":
            data["environment"] = "pytorch"
        return data
    if result.failure is not None:
        details = result.failure.details
        return {
            "tool": call.name, "failure": result.failure.kind.value,
            "unknown": details.get("outcome") == "unknown",
            "cleanup": "uncertain" if details.get("code") == "cleanup_uncertain" else None,
        }
    output = result.output or {}
    data = {"tool": call.name, **_status(output)}
    if verification and type(output.get("verification_exit_code")) is int:
        data["exit_code"] = output["verification_exit_code"]
    if valid_record_id(output.get("provenance_id")):
        data["provenance_id"] = output["provenance_id"]
        if output.get("provenance_error"):
            data["provenance_error"] = True
    if valid_record_id(output.get("handle")):
        data["handle"] = output["handle"]
        if output.get("state") in ("running", "stopped", "unknown", "rejected", "succeeded", "failed"):
            data["state"] = output["state"]
        if type(output.get("next_cursor")) is int:
            data["next_cursor"] = output["next_cursor"]
    for stream in ("stdout", "stderr"):
        text = output.get(stream)
        if "handle" in data and not text:
            text = "".join(e["text"] for e in output.get("events", ()) if e["stream"] == stream)
        if isinstance(text, str) and text:
            data[stream] = _preview(text)
    return data


def _definition(name: str, language: str, writable: tuple[str, ...] = ()) -> ToolDefinition:
    extra = ""
    if writable:
        extra = f" Also writable: {', '.join(writable)}."
    return ToolDefinition(
        name=name,
        version="1",
        description=(
            f"Run a {language} script without network access (load the `{SANDBOX_SKILL}` skill first). "
            f"Your private working folder persists between calls in this session.{extra} "
            "Check KHAI_INPUTS_JSON for any read-only input directories. "
            "Returns its exit code and the start and end of its stdout and stderr."
        ),
        input_schema={
            "type": "object",
            "additionalProperties": False,
            "required": ["script"],
            "properties": {
                "script": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": MAX_SCRIPT_CHARS,
                    "description": f"The whole {language} script; it starts in your working folder",
                },
                "timeout_seconds": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_TIMEOUT_SECONDS,
                    "description": (
                        f"Seconds before the script is stopped (default {DEFAULT_TIMEOUT_SECONDS})"
                    ),
                },
            },
        },
    )


def _gpu_definition(definition: ToolDefinition) -> ToolDefinition:
    schema = definition.input_schema
    properties = {
        **schema["properties"],
        "environment": {"type": "string", "enum": ["scratch", "pytorch"],
                        "description": "Default scratch. Check execution_environments before pytorch."},
        "artifacts": {
            "type": "array", "minItems": 1, "maxItems": 16,
            "items": {"type": "string", "minLength": 1, "maxLength": 256},
            "description": "PyTorch only. Relative files to retain after successful exit, e.g. metrics.json.",
        },
    }
    return replace(
        definition, version="2", input_schema={**schema, "properties": properties},
        description=definition.description + " Scratch and PyTorch use separate private working folders.",
    )


def sandbox_bindings(
    sandbox: CodeSandbox, gpu: GpuSandbox | None = None, *, provenance: ScriptProvenanceStore | None = None,
    managed: bool = False,
) -> tuple[BoundTool, ...]:
    """Bind script tools and the static reference inspector for the owner of each agent turn."""

    async def run(
        name: str, interpreter: str, arguments: Mapping[str, Any], context: ToolContext,
    ) -> Mapping[str, Any] | ToolFailure:
        process = arguments.get("_process")
        if process is not None:
            interpreter = arguments["interpreter"]
        timeout = arguments.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS)
        environment = arguments.get("environment", "scratch")
        artifacts = tuple(arguments.get("artifacts", ()))

        def progress(event: dict[str, Any]) -> None:
            if context.on_script_progress:
                fields = {k: event[k] for k in ("job_id", "state") if isinstance(event.get(k), str)}
                if isinstance(event.get("output"), str):
                    fields["output"] = _preview(event["output"])
                context.on_script_progress(fields)

        try:
            if environment == "pytorch" and gpu is not None:
                params = (
                    context.execution_owner, interpreter, arguments["script"], timeout, artifacts, progress,
                )
                if process is None:
                    result = await gpu.run(*params)
                else:
                    result = await gpu.run_process(*params, process.stop)
            elif environment == "scratch" and not artifacts:
                params = (context.execution_owner, interpreter, arguments["script"], timeout)
                if "_output" in arguments:
                    result = dict(await sandbox.run_process(*params, arguments["_output"], asyncio.Event()))
                elif process is None:
                    result = dict(await sandbox.run(*params))
                else:
                    result = dict(await sandbox.run_process(*params, process.journal.append, process.stop))
                reset = result.get("workspace_reset") or result.get("cleanup") == "uncertain"
                if gpu is not None and reset:
                    await gpu.release(context.execution_owner)
            else:
                return ToolFailure(
                    kind=ToolFailureKind.TOOL_ERROR,
                    message="Choose an available environment. Artifact export requires PyTorch.",
                )
        except KhaiError as error:
            if error.code not in (
                "invalid_interpreter", "script_too_large", "sandbox_unavailable", "sandbox_quarantined",
                "sandbox_policy_failed", "sandbox_input_permission_denied",
                "gpu_unavailable", "gpu_busy", "invalid_gpu_script", "invalid_host_inputs",
            ):
                raise  # The dispatcher records an unknown outcome after a possible effect.
            return ToolFailure(
                kind=ToolFailureKind.TOOL_ERROR, message=error.info.message, details={"code": error.code}
            )
        if name in (EXEC_BASH, EXEC_PYTHON):
            # JSON can expand one control byte to six. Keep the complete result under 64 KiB
            # including both streams, metadata and any artifact records.
            for stream in ("stdout", "stderr"):
                text = result.get(stream, "")
                if len(text) > 4096 and len(json.dumps(text, ensure_ascii=False).encode()) > 24 * 1024:
                    result[stream] = text[:2048] + "\n[... preview clipped ...]\n" + text[-2048:]
                    result["truncated"] = True
        log_event(_LOGGER, "script.finished", tool=name, environment=environment, **_status(result))
        if result.get("cleanup") == "uncertain":
            return ToolFailure(
                kind=ToolFailureKind.TOOL_ERROR,
                message="Script termination is unconfirmed. The workspace is quarantined. Do not retry.",
                details={
                    "code": "cleanup_uncertain", "outcome": "unknown", "stopped": result.get("stopped"),
                },
            )
        stopped = result.get("stopped")
        if stopped:
            result["note"] = STOPPED.get(stopped, f"The script was stopped ({stopped}).")
        elif result.get("truncated"):
            result["note"] = TRUNCATED
        if result.get("workspace_reset"):
            result["note"] = (result.get("note", "") + " The private workspace was reset.").strip()
        return result

    def bind(name: str, interpreter: str) -> BoundTool:
        handler = partial(run, name, interpreter)
        if provenance is not None:
            handler = recorded_script(handler, name, provenance, sandbox, gpu, DEFAULT_TIMEOUT_SECONDS)
        overhead = 90 if gpu is not None else 60

        async def execute(args: Mapping[str, Any], context: ToolContext):
            if context.processes and context.processes.active:
                return ToolFailure(
                    kind=ToolFailureKind.TOOL_ERROR,
                    message="Read or stop the active process before running code.",
                )
            if managed and name != INSPECT_REFERENCE:
                args = resolve_script(args, interpreter, context, gpu)
            return await handler(args, context)

        if name == INSPECT_REFERENCE:
            return reference_binding(execute, gpu=gpu is not None, overhead=overhead)
        definition = _definition(name, "Python 3" if interpreter == "python" else "bash", sandbox.writable)
        if gpu is not None:
            definition = _gpu_definition(definition)
        if managed:
            schema = definition.input_schema
            fields = {**schema["properties"], **POLICY_FIELDS}
            fields["timeout_seconds"] = {
                **fields["timeout_seconds"], "description": "Explicit time limit. Omit for adaptive timing.",
            }
            definition = replace(
                definition, version="4" if gpu is not None else "3",
                input_schema={**schema, "properties": fields},
            )

        return BoundTool(
            definition=definition,
            handler=execute,
            effect=ToolEffect.SIDE_EFFECTING,
            timeout_seconds=MAX_TIMEOUT_SECONDS + overhead,
        )

    scripts = (
        bind(EXEC_BASH, "bash"), bind(EXEC_PYTHON, "python"), bind(INSPECT_REFERENCE, "bash"),
    )
    if managed and provenance is not None and hasattr(sandbox, "run_process"):
        scripts += file_bindings(run, sandbox, provenance)
        fields = scripts[1].definition.input_schema["properties"]
        scripts += process_bindings(partial(run, START_PROCESS, ""), fields, sandbox, gpu, provenance)
    if gpu is None:
        return scripts

    async def discover(arguments: Mapping[str, Any], context: ToolContext) -> Mapping[str, Any]:
        return {"scratch": {"available": True}, "pytorch": gpu.describe(context.execution_owner)}

    return (*scripts, BoundTool(
        definition=ToolDefinition(
            name="execution_environments", version="1",
            description="Inspect GPU approval, CUDA, packages and local model indexes for this session.",
            input_schema={"type": "object", "properties": {}, "additionalProperties": False},
        ), handler=discover, effect=ToolEffect.READ_ONLY,
    ))
