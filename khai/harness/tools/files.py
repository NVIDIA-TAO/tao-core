# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded file tools for Intake. Only the scratch provider resolves paths or reads user files."""

import hashlib
import json
import re
import time
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import Any

from khai.core.contracts.script_provenance import (
    MAX_PATCH_BYTES,
    PROJECT_POLICY_VERSION,
    patch_sha256,
    valid_record_id,
)
from khai.core.contracts.tools import ToolDefinition, ToolFailure, ToolFailureKind
from khai.core.interfaces.sandbox import CodeSandbox, ScriptProvenanceStore
from khai.harness.tools.registry import BoundTool, ToolContext, ToolEffect
from khai.harness.tools.script_provenance import recorded_script

_TIMEOUT = 30
_REVIEW_SECONDS = 24 * 60 * 60
_PATH = {"type": "string", "minLength": 1, "maxLength": 512, "description": "Relative path, no links."}
_INDEX = {"type": "integer", "minimum": 0, "maximum": 65535, "description": "Zero-based input index."}
_PAGE = {
    "path": _PATH,
    "input_index": _INDEX,
    "limit": {"type": "integer", "minimum": 1, "maximum": 100},
}
_SCAN = {**_PAGE, "cursor": {"type": "integer", "minimum": 0, "maximum": 2**31 - 1}}
_CHANGE = {
    "type": "object",
    "required": ["op", "path"],
    "additionalProperties": False,
    "properties": {
        "op": {"type": "string", "enum": ["create", "edit", "delete"]},
        "path": _PATH,
        "sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
        "old_text": {"type": "string", "minLength": 1, "maxLength": 200_000},
        "new_text": {"type": "string", "maxLength": 200_000},
    },
}
_TOOLS = {
    "list_files": (
        "List UTF-8 files recursively with sizes and hashes. Default scratch root or select input_index. "
        "Continue with next_cursor.",
        _SCAN,
        [],
    ),
    "search_files": (
        "Find literal lines in scratch or a read-only input recursively. Continue with next_cursor.",
        {**_SCAN, "query": {"type": "string", "minLength": 1, "maxLength": 240}},
        ["query"],
    ),
    "read_file": (
        "Read numbered lines and SHA-256 from scratch or a read-only input. Continue with next_line.",
        {**_PAGE, "start_line": {"type": "integer", "minimum": 1, "maximum": 2**31 - 1}},
        ["path"],
    ),
    "copy_project": (
        "Import a granted text project once into private scratch project/. Report exclusions. "
        "Save provenance_id as the base_id for workspace_diff.",
        {"input_index": _INDEX},
        ["input_index"],
    ),
    "apply_patch": (
        "Change distinct scratch files, including project/ paths. Create requires new_text. "
        "Edit requires sha256, unique literal old_text and replacement new_text. Delete requires sha256. "
        "Read current hashes first. Never edits an input.",
        {"changes": {"type": "array", "items": _CHANGE, "minItems": 1, "maxItems": 16}},
        ["changes"],
    ),
    "workspace_diff": (
        "Export all text changes under project/ against copy_project's provenance_id. "
        "Return preview, digest and provenance_id for khai session diff. Optionally run verify_argv in a "
        "fresh copy of the exported files. Check verification_exit_code. Never edits the original.",
        {
            "base_id": {"type": "string", "pattern": "^[0-9]{20}-[0-9a-f]{32}$"},
            "verify_argv": {
                "type": "array",
                "minItems": 1,
                "maxItems": 32,
                "items": {"type": "string", "minLength": 1, "maxLength": 1024},
                "description": "Optional test argv, no implicit shell, e.g. ['python3','-B','check.py'].",
            },
        },
        ["base_id"],
    ),
}
_READS = {"list_files", "search_files", "read_file"}


def _failure(message: str, *, unknown: bool = False) -> ToolFailure:
    return ToolFailure(
        kind=ToolFailureKind.TOOL_ERROR,
        message=message,
        details={"outcome": "unknown"} if unknown else {},
    )


def _digest(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _decode(name, status, data, args):
    """Validate the complete stream before attributing a result or persisting an artifact."""
    unknown = name in ("apply_patch", "copy_project") or "verification_sha256" in args
    if status.get("workspace_reset"):
        return _failure("Scratch was reset. The private copy and input grants are gone.", unknown=unknown)
    if (
        status.get("cleanup") != "confirmed"
        or status.get("stopped")
        or status.get("stdout_bytes") != len(data)
        or status.get("exit_code") not in (0, 2)
    ):
        return _failure("File operation interrupted. Inspect the workspace before retrying.", unknown=unknown)
    line, separator, body = data.partition(b"\n")
    try:
        result = json.loads(line)
        if not separator or not isinstance(result, dict) or len(line) > 48 * 1024:
            raise ValueError
        if status["exit_code"] == 2:
            message = result.get("error")
            if isinstance(message, str) and message.isprintable() and len(message) <= 256:
                return _failure(message)
            raise ValueError
        if name != "workspace_diff" and body:
            raise ValueError
        if name == "copy_project" and not _digest(result.get("base_sha256")):
            raise ValueError
        if name == "workspace_diff":
            if "verification_sha256" in args:
                code = result.get("verification_exit_code")
                if type(code) is not int or not -255 <= code <= 255:
                    raise ValueError
            elif "verification_exit_code" in result:
                raise ValueError
            patch = body.decode()
            if (
                result.get("base_sha256") != args["base_sha256"]
                or not _digest(result.get("workspace_sha256"))
                or not _digest(result.get("patch_sha256"))
                or result["patch_sha256"] != patch_sha256(patch)
            ):
                raise ValueError
            result.update(preview=patch[:3000], preview_truncated=len(patch) > 3000, patch_bytes=len(body))
            return {"file_result": result, "_patch": patch}
        return {"file_result": result}
    except (ValueError, RecursionError):
        return _failure("Invalid file tool response. Inspect the workspace before retrying.", unknown=unknown)


def file_bindings(launch, sandbox: CodeSandbox, store: ScriptProvenanceStore) -> tuple[BoundTool, ...]:
    """Reuse scratch confinement, stream limits, cleanup and execution history. No shell interpolation."""
    source = "exec python3 -I -S -B -u - <<'KHAI_FILES'\n"
    for module in ("_file_inspect.py", "_file_patch.py", "_workspace.py"):
        source += Path(__file__).with_name(module).read_text(encoding="utf-8") + "\n"

    async def run(name, args, context):
        # The ordinary stdout preview omits the middle of a large patch.
        data = bytearray()

        def collect(stream: str, chunk: bytes) -> None:
            if stream == "stdout":
                data.extend(chunk[: max(0, MAX_PATCH_BYTES + 48 * 1024 - len(data))])

        status = await launch(name, "bash", {**args, "_output": collect}, context)
        if isinstance(status, ToolFailure):
            return status
        decoded = _decode(name, status, data, args["_project"])
        if isinstance(decoded, ToolFailure):
            return decoded
        return {**decoded, "exit_code": 0, "cleanup": "confirmed", "duration_ms": status.get("duration_ms")}

    def bind(name: str) -> BoundTool:
        description, fields, required = _TOOLS[name]
        handler = partial(run, name)
        if name not in _READS:
            handler = recorded_script(handler, name, store, sandbox, None, _TIMEOUT)

        async def execute(arguments: Mapping[str, Any], context: ToolContext):
            if context.session is None:
                return _failure("A session is required for file access.")
            if context.processes and context.processes.active:
                return _failure("Read or stop the active process before accessing files.")
            args = dict(arguments)
            for field in ("input_index", "cursor", "start_line", "limit"):
                if field in args:
                    args[field] = int(args[field])
            base = None
            if name == "workspace_diff":
                # An empty or failed re-export must not advertise an earlier patch in the final reply.
                context.reply_notices.pop("project_review", None)
                key = args["base_id"]
                base = await store.get(context.session, key) if valid_record_id(key) else None
                if (
                    not base
                    or base.record_id != key
                    or base.state != "succeeded"
                    or base.request.get("tool") != "copy_project"
                    or not _digest(base.result.get("base_sha256"))
                    or type(base.request.get("input_index")) is not int
                    or base.request["input_index"] < 0
                ):
                    return _failure("Select a successful copy_project provenance_id in this session.")
                args.update(input_index=base.request["input_index"], base_sha256=base.result["base_sha256"])
            # JSON round-trip ensures only primitive data enters the fixed here-document.
            literal = ascii(json.loads(json.dumps(args, allow_nan=False)))
            if len(literal) > 450 * 1024:
                return _failure("File request is too large. Split it into smaller edits.")
            script = source + (
                f"workspace_main({name!r}, {literal}, inspect_files, apply_patch, walk_text, "
                f"{MAX_PATCH_BYTES})\n"
                "KHAI_FILES\n"
            )
            project = {k: args[k] for k in ("input_index", "base_id", "base_sha256") if k in args}
            # Bind only a selected live mount. Never trust identities from script output or
            # retroactively make a legacy copy eligible for host changes.
            if name in ("copy_project", "workspace_diff"):
                scratch = sandbox.describe(context.execution_owner)
                ids = scratch.get("project_ids", ()) if scratch.get("backend") == "openshell" else ()
                index = args["input_index"]
                grant = {
                    "project_id": ids[index] if 0 <= index < len(ids) else None,
                    "work_id": scratch.get("work_id"),
                }
                if base is None:
                    if all(_digest(value) for value in grant.values()):
                        project.update(grant)
                else:
                    for key, value in grant.items():
                        if key in base.request and (not _digest(value) or value != base.request[key]):
                            return _failure("The original project grant changed or is no longer available.")
                    if grant.keys() <= base.request.keys():
                        project.update(
                            work_id=grant["work_id"], policy_version=PROJECT_POLICY_VERSION,
                            expires_at=int(time.time()) + _REVIEW_SECONDS,
                        )
            if "verify_argv" in args:
                if any("\0" in arg for arg in args["verify_argv"]):
                    return _failure("Verification arguments cannot contain NUL.")
                project["verification_sha256"] = hashlib.sha256(
                    json.dumps(args["verify_argv"]).encode()
                ).hexdigest()
            output = await handler(
                {"script": script, "timeout_seconds": _TIMEOUT, "_project": project}, context
            )
            if isinstance(output, ToolFailure):
                return output
            if name == "workspace_diff" and output.get("provenance_error"):
                return _failure("Patch export was not confirmed. Check session provenance.", unknown=True)
            review = {}
            if "expires_at" in project and output["file_result"].get("patch_bytes"):
                review["review_expires_at"] = project["expires_at"]
                # Keep the local decision discoverable even if the model omits the command.
                session_id = context.session.session_id
                if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", session_id):
                    session_id = "SESSION_ID"
                context.reply_notices["project_review"] = (
                    "The original is unchanged. For terminal review within 24 hours, replace "
                    "`/absolute/original` with the granted folder and run "
                    f"`khai session apply {session_id} {output['provenance_id']} "
                    "--project /absolute/original`."
                )
            return {
                **output["file_result"], **review,
                **{k: output[k] for k in ("provenance_id", "provenance_error") if k in output},
            }

        return BoundTool(
            definition=ToolDefinition(
                name=name,
                version="scratch-1",
                description=description,
                input_schema={
                    "type": "object",
                    "properties": fields,
                    "required": required,
                    "additionalProperties": False,
                },
            ),
            handler=execute,
            timeout_seconds=_TIMEOUT + 60,
            private_arguments=True,
            effect=ToolEffect.READ_ONLY if name in _READS else ToolEffect.SIDE_EFFECTING,
            implementation_version=hashlib.sha256(source.encode()).hexdigest(),
        )

    return tuple(bind(name) for name in _TOOLS)
