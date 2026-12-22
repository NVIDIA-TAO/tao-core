# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bind script and literal command tools to the configured execution providers.

OpenShell sessions and scratch providers can manage processes through the execution tools.
Disposable CPU workers receive one command per sandbox and expose no files or process controls.
The tool-result window clears old commands and their bounded results.
"""

import asyncio
import json
import logging
import re
import shlex
from collections.abc import Mapping
from dataclasses import replace
from functools import partial
from typing import Any, cast

from khai.core.contracts.script_provenance import valid_record_id
from khai.core.contracts.targets import TARGET_PAGE_SIZE
from khai.core.contracts.tools import ToolCall, ToolDefinition, ToolFailure, ToolFailureKind, ToolResult
from khai.core.errors import KhaiError
from khai.core.interfaces.sandbox import (
    MAX_CPU_PAYLOAD_BYTES,
    MAX_SESSION_ARGV_BYTES,
    MAX_SESSION_COMMAND_BYTES,
    MAX_SESSION_SCRIPT_BYTES,
    CodeSandbox,
    DisposableSandbox,
    GpuSandbox,
    ScriptProvenanceStore,
    SessionSandbox,
)
from khai.core.interfaces.targets import TargetExecutor
from khai.harness.agents.definitions import ToolRef
from khai.harness.logs import log_event, mask_secrets
from khai.harness.tools.files import PROJECT_SCHEMA, WorkspaceTools
from khai.harness.tools.processes import MANAGED_FIELDS, PROCESS_SCHEMA, managed_handler
from khai.harness.tools.registry import BoundTool, ToolContext, ToolEffect
from khai.harness.tools.script_policy import (
    DEFAULT_TIMEOUT_SECONDS,
    MAX_TIMEOUT_SECONDS,
    POLICY_FIELDS,
    resolve_script,
    session_program_fits,
)
from khai.harness.tools.script_provenance import recorded_script
from khai.harness.tools.target_tools import (
    TargetSchema,
    approved_job,
    argv_schema,
    request_review,
    target_arguments,
    targeted_script,
)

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
# A script ends with the gateway that started it, so an agent's run does not have to wait for it.
CUT_OFF = ToolFailure(
    kind=ToolFailureKind.CANCELLED,
    message=(
        "The gateway stopped while this script ran, and the script with it. What it printed is lost, and "
        "the working folder is empty again."
    ),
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


def _needs_review(args: Mapping[str, Any]) -> bool:
    return "target" in args and "approval_id" not in args


def command_preview(call: ToolCall, result: ToolResult | None) -> dict[str, Any] | None:
    """Select display fields for an opted-in chat. Never forward arbitrary arguments or errors."""
    args = call.arguments or {}
    if call.name not in (EXEC_BASH, EXEC_PYTHON) or _needs_review(args):
        return None  # A pending review has no command output or exit status.
    control = args.get("process") if call.name == EXEC_BASH else None
    if control == {}:
        return None
    verification = None
    if call.name == EXEC_BASH and "project" in args:
        verification = args["project"].get("verify_argv")
        if not verification:
            return None
    if result is None:
        if verification:
            script = shlex.join(verification)
        elif call.name == EXEC_BASH and args.get("argv"):
            script = shlex.join(args["argv"])
        elif call.name == EXEC_BASH and "approval_id" in args and "script" not in args:
            script = "Launch the approved worker job"
        elif control is not None:
            script = "Request process termination" if "stop_request_id" in control else "Read process output"
        elif not isinstance(script := args.get("script"), str):
            return None
        data = {"tool": call.name, "script": _preview(script)}
        if "target" in args:
            data["target"] = args["target"]
            if "environment" in args:
                data["environment"] = args["environment"]
        elif args.get("environment") == "pytorch":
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


def _cpu_definition(name: str, *, session: bool = False) -> ToolDefinition:
    """Build the common script fields for session and disposable workers."""
    # The worker rechecks the complete encoded request, including metadata and JSON escaping.
    limit = MAX_SESSION_ARGV_BYTES if session else MAX_CPU_PAYLOAD_BYTES
    text = {"type": "string", "maxLength": limit}
    language = "Python 3" if name == EXEC_PYTHON else "Bash"
    timeout = {"type": "integer", "minimum": 1, "maximum": MAX_TIMEOUT_SECONDS}
    if session:
        scope = f"Load `{SANDBOX_SKILL}` first. The working folder persists across this session's calls."
        timeout["description"] = "Explicit time limit. Omit for adaptive timing."
    else:
        scope = (
            "Each call has a fresh offline sandbox and loses all files at exit. "
            f"Keep the request under {limit // 1024} KiB including JSON."
        )
        timeout["default"] = DEFAULT_TIMEOUT_SECONDS
    return ToolDefinition(
        name=name, version="openshell-session-v1" if session else "openshell-cpu-v1",
        description=(
            f"Run a complete {language} script on the OpenShell CPU worker. {scope} "
            "Returns the exit code and bounded stdout and stderr."
        ),
        input_schema={
            "type": "object", "additionalProperties": False, "required": ["script"],
            "properties": {
                "script": {**text, "minLength": 1}, "timeout_seconds": timeout,
                **(POLICY_FIELDS if session else {}),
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


def _session_definition(
    name: str, routes: TargetSchema, *, scratch: bool, gpu: bool,
) -> ToolDefinition:
    """One local command schema with an optional, disjoint route for approved jobs."""
    definition = _cpu_definition(name, session=True)
    if gpu:
        definition = _gpu_definition(definition)
    local = [key for key, enabled in (("scratch", scratch), ("pytorch", gpu)) if enabled]
    default = local[0]
    fields = {
        **definition.input_schema["properties"],
        "environment": {"type": "string", "enum": local},
    }
    action = "Run a Python 3 script" if name == EXEC_PYTHON else "Run a Bash script"
    fields["script"] = {"type": "string", "minLength": 1, "maxLength": MAX_SCRIPT_CHARS}
    description = (
        f"{action} in a private offline session. Check execution_environments first. "
        f"The default environment is {default}."
    )
    if gpu:
        description += " PyTorch requires a session GPU grant and has its own private working folder."
    definition = replace(
        definition, description=description, input_schema={**definition.input_schema, "properties": fields},
    )
    if routes.named:
        definition = targeted_script(definition, routes, gpu=gpu, target_only=False)
    if scratch and gpu:
        # Target profiles may also be called "scratch" or "pytorch".
        schema = definition.input_schema
        check = {
            "if": {"required": ["artifacts"], "not": {"required": ["target"]}},
            "then": {"required": ["environment"], "properties": {"environment": {"const": "pytorch"}}},
        }
        definition = replace(
            definition, input_schema={**schema, "allOf": [*schema.get("allOf", ()), check]},
        )
    return replace(definition, version="openshell-unified-v3" if routes.named else "openshell-unified-v1")


def _command_options(
    definition: ToolDefinition, *, local_limit: int | None, targets: bool, project: bool, processes: bool,
) -> ToolDefinition:
    """Share launch rules across foreground and managed runs. Controls are separate from programs."""
    bash = definition.name == EXEC_BASH
    rules = dict(definition.input_schema)
    fields = dict(rules.pop("properties"))
    schema = {"type": rules.pop("type"), "additionalProperties": rules.pop("additionalProperties")}
    description = definition.description
    version = definition.version
    standalone = []
    local_argv = argv_schema(local_limit) if local_limit is not None else False
    if bash and (local_limit is not None or targets):
        fields["argv"] = argv_schema() if targets else local_argv
        rules["required"] = [key for key in rules["required"] if key != "script"]
        rules["oneOf"] = [{"required": ["script"]}, {"required": ["argv"]}]
        description += " Supply script for Bash or argv to run an executable directly."
        if not targets:
            version = version.removesuffix("-v1") + "-v2"
    if bash and local_limit == MAX_SESSION_ARGV_BYTES:
        description += f" Session argv is limited to {local_limit // 1024} KiB including terminators."
    if bash and targets:
        # Only the original host sandbox lacks a literal command route. For OpenShell, use
        # the session's smaller byte limit on local calls, even when targets are configured.
        if local_limit is None:
            description += " Direct argv requires a target."
        rules["dependentSchemas"] = {"argv": {
            "if": {"required": ["target"]},
            "then": {"properties": {"mode": False, "expected_settings": False}},
            "else": {"properties": {"argv": local_argv}},
        }}
        # A stored approval may add scheduling options, never a second program or worker selection.
        rules = {
            "if": {"required": ["approval_id"], "not": {"required": ["target"]}},
            "then": {"propertyNames": {"enum": ["approval_id", *MANAGED_FIELDS]}},
            "else": rules,
        }
    if bash and project:
        fields["project"] = PROJECT_SCHEMA
        standalone.append({"required": ["project"]})
        description += " Use project alone for a private copy or a reviewable diff in scratch."
        version += "-project-v1"
    if processes:
        fields.update(MANAGED_FIELDS)
        schema["dependentRequired"] = {"yield_ms": ["request_id"]}
        version += "-managed-v1"
        description += " Add request_id for a managed run in this turn. Monitor it with exec_bash process."
        if bash:
            fields["process"] = PROCESS_SCHEMA
            standalone.append({"required": ["process"]})
    if standalone:
        condition = standalone[0] if len(standalone) == 1 else {"anyOf": standalone}
        rules = {"if": condition, "then": {"maxProperties": 1}, "else": rules}
    return replace(
        definition, version=version,
        description=description, input_schema={**schema, "properties": fields, **rules},
    )


def _own_sandbox(writable: tuple[str, ...]) -> str:
    """The sandbox of an agent that talks with a user, in the words of its tools."""
    kept = "the datasets read-only, "
    if writable:
        kept = f"the datasets read-only except {', '.join(writable)}, which the script may change, "
    return (
        f"your sandbox (load the `{SANDBOX_SKILL}` skill first): no network, {kept}the files in your working "
        "folder kept between calls"
    )


def _plan_definition(name: str, language: str, place: str) -> ToolDefinition:
    return ToolDefinition(
        name=name,
        version="1",
        description=(
            f"Run a {language} script in {place}. "
            "Returns its exit code and the start and end of its stdout and stderr. "
            "A program that it leaves running in the background ends with it."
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


def sandbox_bindings(sandbox: CodeSandbox, place: str | None = None) -> tuple[BoundTool, ...]:
    """``exec_bash`` and ``exec_python`` over ``sandbox``, for the owner of each agent turn. ``place``: what
    the agent hears about the sandbox, when it is not the one of a user."""

    def bind(name: str, language: str, interpreter: str) -> BoundTool:
        async def run(
            arguments: Mapping[str, Any], context: ToolContext
        ) -> Mapping[str, Any] | ToolFailure:
            timeout = arguments.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS)
            try:
                result = dict(await sandbox.run(context.owner, interpreter, arguments["script"], timeout))
            except KhaiError as error:
                return ToolFailure(kind=ToolFailureKind.TOOL_ERROR, message=error.info.message)
            stopped = result.get("stopped")
            if stopped:
                result["note"] = STOPPED.get(stopped, f"The script was stopped ({stopped}).")
            elif result.get("truncated"):
                result["note"] = TRUNCATED
            return result

        return BoundTool(
            definition=_plan_definition(name, language, place or _own_sandbox(sandbox.writable)),
            handler=run,
            effect=ToolEffect.SIDE_EFFECTING,
            timeout_seconds=MAX_TIMEOUT_SECONDS + 60,  # the script's own timeout, then the kill
            interrupted=CUT_OFF,
        )

    return bind(EXEC_BASH, "bash", "bash"), bind(EXEC_PYTHON, "Python 3", "python")


def execution_bindings(
    sandbox: CodeSandbox | None, gpu: GpuSandbox | None = None, *,
    provenance: ScriptProvenanceStore | None = None, managed: bool = False,
    targets: TargetExecutor | None = None, unified: bool = False,
) -> tuple[BoundTool, ...]:
    """Bind tools to the session workspace. Plan sandboxes have a separate owner and restart policy."""

    gpu_only = sandbox is None and gpu is not None and targets is None
    if gpu_only and (not managed or provenance is None):
        raise ValueError("OpenShell GPU jobs require managed execution and provenance")
    if sandbox is None and not gpu_only and (targets is None or (gpu is not None and not unified)):
        raise ValueError("Target-only execution requires targets without a local GPU provider")
    if targets is not None and (not managed or provenance is None):
        raise ValueError("Worker targets require managed execution with provenance")
    cpu = cast(DisposableSandbox, sandbox) if getattr(sandbox, "disposable", False) is True else None
    workspace = (
        cast(SessionSandbox, sandbox) if getattr(sandbox, "session_workspace", False) is True else None
    )
    worker = workspace if workspace is not None else cpu
    session_commands = workspace is not None or (sandbox is None and gpu is not None)
    if not unified and worker is not None and (gpu is not None or targets is not None or provenance is None):
        raise ValueError("OpenShell CPU jobs require provenance and a dedicated worker")
    if workspace is not None and (
        cpu is not None or not managed or not callable(getattr(workspace, "run_process", None))
        or not callable(getattr(workspace, "run_argv", None))
    ):
        raise ValueError("OpenShell session workspaces require managed scripts, processes and literal argv")

    routes = TargetSchema.for_executor(targets)
    if unified and (
        not managed or provenance is None or cpu is not None
        or (sandbox is not None and workspace is None)
        or (targets is not None and (not routes.named or getattr(targets, "registered", False) is not True))
    ):
        raise ValueError("Unified execution requires managed OpenShell sessions or registered targets")

    async def run(
        name: str, interpreter: str, arguments: Mapping[str, Any], context: ToolContext,
    ) -> Mapping[str, Any] | ToolFailure:
        process = arguments.get("_process")
        interpreter = arguments.get("interpreter", interpreter)
        timeout = arguments.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS)
        environment = arguments.get("target", arguments.get("environment", "scratch"))
        artifacts = tuple(arguments.get("artifacts", ()))

        def progress(event: dict[str, Any]) -> None:
            if context.on_script_progress:
                fields = {k: event[k] for k in ("job_id", "state") if isinstance(event.get(k), str)}
                if isinstance(event.get("output"), str):
                    fields["output"] = _preview(event["output"])
                context.on_script_progress(fields)

        try:
            owner = context.execution_owner
            if "target" in arguments:
                if targets is None or context.session is None:
                    return ToolFailure(
                        kind=ToolFailureKind.TOOL_ERROR, message="Target execution needs a session.",
                    )
                result = await targets.execute(
                    owner, arguments["interpreter"], target_arguments(arguments), progress,
                    process.stop if process is not None else asyncio.Event(),
                )
            elif environment == "pytorch" and gpu is not None:
                source = json.dumps(arguments["argv"]) if interpreter == "argv" else arguments["script"]
                params = (owner, interpreter, source, timeout, artifacts, progress)
                if process is None:
                    result = await gpu.run(*params)
                else:
                    result = await gpu.run_process(*params, process.stop)
            elif worker is not None and interpreter == "argv" and environment in ("openshell-cpu", "scratch"):
                argv = tuple(arguments["argv"])
                if process is not None and workspace is not None:
                    result = dict(await workspace.run_argv(
                        owner, argv, timeout, output=process.journal.append, stop=process.stop,
                    ))
                else:
                    result = dict(await worker.run_argv(owner, argv, timeout))
            elif cpu is not None:
                result = dict(await cpu.run(owner, interpreter, arguments["script"], timeout))
            elif sandbox is not None and environment == "scratch" and not artifacts:
                params = (owner, interpreter, arguments["script"], timeout)
                if "_output" in arguments:
                    result = dict(await sandbox.run_process(*params, arguments["_output"], asyncio.Event()))
                elif process is None:
                    result = dict(await sandbox.run(*params))
                else:
                    result = dict(await sandbox.run_process(*params, process.journal.append, process.stop))
                reset = result.get("workspace_reset") or result.get("cleanup") == "uncertain"
                if gpu is not None and reset and not unified:
                    await gpu.release(owner)
            else:
                return ToolFailure(
                    kind=ToolFailureKind.TOOL_ERROR,
                    message="Choose an available environment. Artifact export requires PyTorch.",
                )
        except KhaiError as error:
            if workspace is not None and environment == "scratch" and error.code in (
                "cleanup_uncertain", "cpu_execution_unknown",
            ):
                # Even a read-only file query runs in a fresh Project. Losing the worker
                # can revoke the session's inputs or leave termination unconfirmed.
                reset = error.code == "cpu_execution_unknown"
                return ToolFailure(
                    kind=ToolFailureKind.TOOL_ERROR,
                    message=(
                        "CPU execution unconfirmed. Workspace and inputs reset. Do not retry." if reset else
                        "Script termination is unconfirmed. The workspace is quarantined. Do not retry."
                    ),
                    details={
                        "code": error.code, "outcome": "unknown",
                        **({"workspace_reset": True} if reset else {}),
                    },
                )
            if error.code not in (
                "invalid_interpreter", "script_too_large", "sandbox_unavailable", "sandbox_quarantined",
                "sandbox_policy_failed", "sandbox_input_permission_denied",
                "invalid_cpu_command", "invalid_cpu_profile",
                "gpu_unavailable", "gpu_busy", "invalid_gpu_script", "invalid_host_inputs", "target_rejected",
            ):
                raise  # The dispatcher records an unknown outcome after a possible effect.
            return ToolFailure(
                kind=ToolFailureKind.TOOL_ERROR, message=error.info.message, details={"code": error.code}
            )
        if process is None and name in (EXEC_BASH, EXEC_PYTHON):
            # JSON can expand one control byte to six. Keep the complete result under 64 KiB
            # including both streams, metadata and any artifact records.
            # Target responses also include toolchain metadata and up to 16 artifact paths.
            half = 1024 if "target" in arguments else 2048
            for stream in ("stdout", "stderr"):
                text = result.get(stream, "")
                if len(text) > 2 * half and len(json.dumps(text, ensure_ascii=False).encode()) > 12 * half:
                    result[stream] = text[:half] + "\n[... preview clipped ...]\n" + text[-half:]
                    result["truncated"] = True
        log_event(_LOGGER, "script.finished", tool=name, environment=environment, **_status(result))
        if result.get("cleanup") == "uncertain" or (
            (unified or worker is not None) and result.get("cleanup") != "confirmed"
        ):
            return ToolFailure(
                kind=ToolFailureKind.TOOL_ERROR,
                message=(
                    "CPU sandbox termination is unconfirmed. Do not retry." if cpu is not None else
                    "Target cleanup unconfirmed. Check history. Do not retry." if "target" in arguments else
                    "Script termination is unconfirmed. The workspace is quarantined. Do not retry."
                ),
                details={
                    "code": "cleanup_uncertain", "outcome": "unknown", "stopped": result.get("stopped"),
                },
            )
        stopped = result.get("stopped")
        if cpu is not None and (stopped == "output_limit" or (not stopped and result.get("truncated"))):
            result["note"] = (
                "The command stopped at the output limit." if stopped else "Output was truncated."
            ) + " This sandbox has been discarded."
        elif stopped:
            result["note"] = STOPPED.get(stopped, f"The script was stopped ({stopped}).")
        elif result.get("truncated"):
            result["note"] = TRUNCATED
        if result.get("workspace_reset"):
            result["note"] = (result.get("note", "") + " The private workspace was reset.").strip()
        return result

    files = None
    if (
        managed and provenance is not None and cpu is None
        and sandbox is not None and callable(getattr(sandbox, "run_process", None))
    ):
        files = WorkspaceTools(run, sandbox, provenance)

    def bind(name: str, interpreter: str) -> BoundTool:
        workspace_tools = files if name == EXEC_BASH else None
        launch = partial(run, name, interpreter)
        handler = launch
        if provenance is not None:
            handler = recorded_script(launch, name, provenance, sandbox, gpu, DEFAULT_TIMEOUT_SECONDS)
        overhead = 90 if worker is not None or gpu is not None or targets is not None else 60
        if getattr(targets, "registered", False) is True:
            # Allow for the fixed preflight, staging both ways and verified sandbox removal.
            overhead = 3900

        async def prepare(args: Mapping[str, Any], context: ToolContext):
            """Resolve the same approved job, size limits and timing policy for both launch modes."""
            language = "argv" if "argv" in args else interpreter
            if name == EXEC_BASH and "approval_id" in args and "target" not in args:
                stored = await approved_job(targets, context, args["approval_id"])
                if isinstance(stored, ToolFailure):
                    return stored
                language, args = stored["interpreter"], stored
            # Target arguments have a separate size limit and immutable deadline.
            if "target" not in args and session_commands:
                if context.session is None or not session_program_fits(args):
                    return ToolFailure(
                        kind=ToolFailureKind.INVALID_ARGUMENTS,
                        message="Invalid or oversized session command.",
                    )
                if workspace is None:
                    if args.get("environment", "pytorch") != "pytorch":
                        return ToolFailure(
                            kind=ToolFailureKind.INVALID_ARGUMENTS, message="Invalid GPU environment.",
                        )
                    args = {**args, "environment": "pytorch"}
            if managed:
                args = resolve_script(routes.with_profile(args), language, context, gpu)
            return args

        manage = None
        if (
            managed and provenance is not None and cpu is None
            and (sandbox is None or files is not None)
        ):
            manage = managed_handler(name, prepare, launch, sandbox, gpu, provenance)

        async def execute(args: Mapping[str, Any], context: ToolContext):
            if (unified or worker is not None) and context.session is None:
                return ToolFailure(
                    kind=ToolFailureKind.TOOL_ERROR, message="OpenShell execution requires a session."
                )
            if workspace_tools is not None and "project" in args:
                return await workspace_tools.project(args["project"], context)
            language = "argv" if "argv" in args else interpreter
            if cpu is not None:
                return await handler(
                    {**args, "environment": "openshell-cpu", "interpreter": language}, context
                )
            if targets is not None and _needs_review(args):
                return await request_review(targets, context, language, args)
            if manage is not None and ("process" in args or "request_id" in args):
                return await manage(args, context)
            if context.processes and context.processes.active:
                return ToolFailure(
                    kind=ToolFailureKind.TOOL_ERROR,
                    message="Read or stop the active process before running code.",
                )
            resolved = await prepare(args, context)
            if isinstance(resolved, ToolFailure):
                return resolved
            return await handler(resolved, context)

        if cpu is not None:
            definition = _cpu_definition(name)
        elif unified and session_commands:
            definition = _session_definition(
                name, routes, scratch=workspace is not None, gpu=gpu is not None,
            )
        elif gpu_only:
            base = _gpu_definition(_cpu_definition(name, session=True))
            props = {**base.input_schema["properties"], "environment": {"type": "string", "const": "pytorch"}}
            language = "Python 3" if name == EXEC_PYTHON else "Bash"
            definition = replace(
                base, version="openshell-gpu-v1", input_schema={**base.input_schema, "properties": props},
                description=(
                    f"Run a {language} script in the approved offline PyTorch session. "
                    "Check execution_environments first. The private folder persists between Jobs. "
                    "Select relative artifact paths to keep on success."
                ),
            )
        else:
            language = "Python 3" if interpreter == "python" else "bash"
            definition = _definition(name, language, sandbox.writable if sandbox is not None else ())
            if gpu is not None:
                definition = _gpu_definition(definition)
            if managed:
                schema = definition.input_schema
                fields = {**schema["properties"], **POLICY_FIELDS}
                fields["timeout_seconds"] = {
                    **fields["timeout_seconds"],
                    "description": "Explicit time limit. Omit for adaptive timing.",
                }
                definition = replace(
                    definition, version="4" if gpu is not None else "3",
                    input_schema={**schema, "properties": fields},
                )
                if workspace is not None:
                    definition = replace(
                        definition, version="openshell-session-v1",
                        description=(
                            f"{definition.description} Limit UTF-8 source to "
                            f"{MAX_SESSION_SCRIPT_BYTES // 1024} KiB "
                            f"and the complete encoded request to {MAX_SESSION_COMMAND_BYTES // 1024} KiB."
                        ),
                    )
                if targets is not None:
                    definition = targeted_script(
                        definition, routes, gpu=gpu is not None, target_only=sandbox is None,
                    )

        limit = MAX_SESSION_ARGV_BYTES if session_commands else None
        if cpu is not None:
            limit = MAX_CPU_PAYLOAD_BYTES
        extended = manage is not None or (name == EXEC_BASH and (limit is not None or targets is not None))
        if extended:
            definition = _command_options(
                definition, local_limit=limit, targets=targets is not None,
                project=workspace_tools is not None, processes=manage is not None,
            )
        return BoundTool(
            definition=definition,
            handler=execute,
            effect=ToolEffect.SIDE_EFFECTING,
            private_arguments=unified or cpu is not None or gpu_only or targets is not None or extended,
            implementation_version=workspace_tools.implementation_version if workspace_tools else None,
            timeout_seconds=MAX_TIMEOUT_SECONDS + overhead,
        )

    scripts = (bind(EXEC_BASH, "bash"), bind(EXEC_PYTHON, "python"))
    if cpu is not None:
        return scripts
    if files is not None:
        scripts += files.read_bindings()
    if gpu is None and targets is None and not unified:
        return scripts

    async def discover(arguments: Mapping[str, Any], context: ToolContext) -> Mapping[str, Any] | ToolFailure:
        if unified and context.session is None:
            return ToolFailure(kind=ToolFailureKind.TOOL_ERROR, message="Discovery requires a session.")
        environments: dict[str, Any] = {"scratch": {"available": True}} if sandbox is not None else {}
        if unified and workspace is not None:
            info = workspace.describe(context.execution_owner)
            environments["scratch"].update({
                key: info[key] for key in ("available", "backend", "image", "persistent") if key in info
            })
        if gpu is not None:
            environments["pytorch"] = gpu.describe(context.execution_owner)
        if targets is not None and context.session is not None:
            environments["owner"] = context.execution_owner
            if not routes.named:
                environments["targets"] = await targets.describe(context.execution_owner)
            elif "target" in arguments:
                environments["targets"] = await targets.describe(
                    context.execution_owner, target=arguments["target"],
                    environment=arguments.get("environment"), refresh=arguments.get("refresh", False),
                )
            else:
                cursor = arguments.get("cursor", 0)
                environments["targets"] = await targets.describe(context.execution_owner, cursor=cursor)
                if cursor + TARGET_PAGE_SIZE < len(routes.defaults):
                    environments["next_cursor"] = cursor + TARGET_PAGE_SIZE
        return environments

    version = "1" if targets is None else ("3" if gpu else "2")
    if sandbox is None:
        version = "openshell-gpu-v1" if gpu_only else "4"
    if routes.named:
        version = "10" if sandbox is None else ("9" if gpu else "8")
    if unified:
        version = "openshell-unified-v2" if routes.named else "openshell-unified-v1"
    return (*scripts, BoundTool(
        definition=ToolDefinition(
            name="execution_environments", version=version,
            description=(
                "Inspect the available OpenShell session environments before running scripts."
                if unified and targets is None else
                "Inspect GPU approval, CUDA, packages and local model indexes for this session."
                if targets is None else "Discover session environments and worker targets before asking"
                " for approval. Check worker capabilities, readiness and time limits."
            ) + (
                " Named targets use inventory and cached runtime details. Pass next_cursor as cursor"
                " for more devices. For unknown readiness or a fresh check, set refresh=true with"
                " one target and optional environment." if routes.named else ""
            ),
            input_schema=routes.discovery(),
        ), handler=discover, effect=ToolEffect.READ_ONLY,
        timeout_seconds=180 if getattr(targets, "registered", False) is True else None,
    ))
