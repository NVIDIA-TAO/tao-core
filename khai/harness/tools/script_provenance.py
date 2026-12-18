# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private, session-scoped script history. Never copy script bodies, paths or streams into it."""

import asyncio
import hashlib
import json
import logging
import re
import time
import uuid
from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any

from khai.core.contracts.script_provenance import ScriptRecord
from khai.core.contracts.tools import ToolFailure, ToolFailureKind
from khai.core.errors import KhaiError
from khai.core.interfaces.sandbox import CodeSandbox, GpuSandbox, ScriptProvenanceStore
from khai.core.validation import digest
from khai.harness.tools.comparison import reported_metrics
from khai.harness.tools.reference import INSPECT_REFERENCE, reference_hashes
from khai.harness.tools.registry import ToolContext, ToolHandler
from khai.harness.tools.script_policy import PRECISIONS, observe_script

_LOGGER = logging.getLogger(__name__)
_MARKER = "KHAI_SETTINGS="
_GPU_FIELDS = (
    "image", "worker", "device", "gpu_name", "memory_bytes", "packages", "model_inputs",
    "python_version", "torch_cuda_version",
)
_JOB_ID = re.compile(r"script-[0-9a-f]{32}")
_IMAGE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,254}(?:@sha256:[0-9a-f]{64})?")


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("Ambiguous script settings")
    return values


def _settings(stdout: str) -> dict[str, Any]:
    """Recognize only a small, explicitly reported first line. Never infer settings from source."""
    if not stdout.startswith(_MARKER):
        return {}
    line = stdout[len(_MARKER):].partition("\n")[0]
    if len(line) <= 512:
        try:
            values = json.loads(line, object_pairs_hook=_unique_fields)
        except (ValueError, RecursionError):
            values = None
        if isinstance(values, dict) and values and all(_valid_setting(k, v) for k, v in values.items()):
            return {"script_reported": values}
    return {"settings_invalid": True}


def _valid_setting(name: str, value: Any) -> bool:
    if name in ("precision", "scoring_precision"):
        return value in PRECISIONS
    if name in ("batch_size", "image_batch_size", "text_batch_size"):
        return type(value) is int and 1 <= value < 2**31
    if name == "seed":
        return type(value) is int and 0 <= value < 2**64
    return name in ("matmul_tf32", "cudnn_tf32") and type(value) is bool


def _outcome(output: Mapping[str, Any] | ToolFailure) -> tuple[str, dict[str, Any]]:
    """Separate provider facts from untrusted, optional script observations."""
    if isinstance(output, ToolFailure):
        if output.details.get("outcome") == "unknown":
            uncertain = output.details.get("code") == "cleanup_uncertain"
            return "unknown", {"cleanup": "uncertain"} if uncertain else {}
        return "rejected", {}
    result = {key: output[key] for key in ("exit_code", "duration_ms", "stdout_bytes", "stderr_bytes")
              if type(output.get(key)) is int}
    for key in ("workspace_reset", "truncated"):
        if type(output.get(key)) is bool:
            result[key] = output[key]
    if output.get("cleanup") in ("confirmed", "uncertain"):
        result["cleanup"] = output["cleanup"]
    if isinstance(output.get("job_id"), str) and _JOB_ID.fullmatch(output["job_id"]):
        result["job_id"] = output["job_id"]
    if output.get("artifact_error"):
        result["artifact_error"] = True
    if output.get("artifacts"):
        result["artifacts"] = [
            {k: item[k] for k in ("id", "sha256", "size_bytes")} for item in output["artifacts"]
        ]
    if isinstance(output.get("stdout"), str):
        result.update(_settings(output["stdout"]))
    if output.get("stopped") in ("timeout", "output_limit", "cancelled"):
        result["stopped"] = output["stopped"]
        return "stopped", result
    if "exit_code" not in result or output.get("stopped") or output.get("cleanup") == "uncertain":
        return "unknown", result
    return ("succeeded" if result["exit_code"] == 0 else "failed"), result


def script_intent(
    tool: str, args: Mapping[str, Any], context: ToolContext,
    sandbox: CodeSandbox, gpu: GpuSandbox | None, default_timeout: int,
) -> ScriptRecord:
    owner = context.execution_owner
    environment = args.get("environment", "scratch")
    timeout = args.get("timeout_seconds", default_timeout)
    scratch = sandbox.describe(owner)
    if environment == "pytorch" and gpu is not None:
        info = gpu.describe(owner)
        runtime = {key: info[key] for key in _GPU_FIELDS if key in info}
        runtime["timeout_seconds"] = min(timeout, info.get("seconds_remaining", timeout))
    else:
        runtime = {k: scratch[k] for k in ("backend", "image") if k in scratch}
        runtime["timeout_seconds"] = timeout
    if "image" in runtime and not _IMAGE.fullmatch(runtime["image"]):
        del runtime["image"]
    request = {
        "invocation_id": context.invocation_id, "tool": tool, "environment": environment,
        "script_sha256": hashlib.sha256(args["script"].encode()).hexdigest(),
        "started_at": datetime.now(timezone.utc).isoformat(), "requested_timeout_seconds": timeout,
        "runtime": runtime, "requested_artifacts": len(args.get("artifacts", ())),
    }
    if "_project" in args:
        request.update(args["_project"])
    if "_policy" in args:
        request["execution"] = args["_policy"]
        if args.get("expected_settings"):
            request["expected_settings"] = args["expected_settings"]
    if "interpreter" in args:
        request["interpreter"] = args["interpreter"]
    if "inputs_at_grant" in scratch:
        request["inputs_at_grant"] = scratch["inputs_at_grant"]
    record_id = f"{time.time_ns():020d}-{uuid.uuid4().hex}"
    return ScriptRecord(record_id=record_id, state="pending", request=request)


def recorded_script(
    handler: ToolHandler, tool: str, store: ScriptProvenanceStore,
    sandbox: CodeSandbox, gpu: GpuSandbox | None, default_timeout: int,
    *, reserved: ScriptRecord | None = None,
) -> ToolHandler:
    """Reserve an attempt before launch. An interrupted invocation never implies a safe retry."""

    async def run(args: Mapping[str, Any], context: ToolContext) -> Mapping[str, Any] | ToolFailure:
        session = context.session
        if session is None:
            return await handler(args, context)
        pending = reserved or script_intent(tool, args, context, sandbox, gpu, default_timeout)
        try:
            if reserved is None:
                await store.start(session, pending)
        except KhaiError:
            return ToolFailure(
                kind=ToolFailureKind.TOOL_ERROR,
                message="Script did not run because KHAI could not record its execution request.",
            )

        # Capture only the current Job, even when its final response is lost.
        job_id = None

        def progress(event: dict[str, Any]) -> None:
            nonlocal job_id
            if isinstance(event.get("job_id"), str) and _JOB_ID.fullmatch(event["job_id"]):
                job_id = event["job_id"]
            if context.on_script_progress:
                context.on_script_progress(event)

        state, result = "unknown", {}
        started = time.monotonic()
        saved = False
        metrics = None
        patch = None
        try:
            target = context
            if args.get("environment") == "pytorch":
                target = replace(context, on_script_progress=progress)
            output = await handler(args, target)
            state, result = _outcome(output)
            if "_project" in args and state == "succeeded":
                patch = output.get("_patch")
                report = output["file_result"]
                if tool == "copy_project":
                    result["base_sha256"] = report["base_sha256"]
                elif tool == "workspace_diff":
                    result.update({k: report[k] for k in ("workspace_sha256", "patch_sha256")})
                    if "verification_exit_code" in report:
                        result["verification_exit_code"] = report["verification_exit_code"]
            if reserved and state != "rejected" and result.get("cleanup") != "confirmed":
                state = "unknown"
            if "_policy" in args:
                result["execution"] = observe_script(args, result, state, context)
                complete = not result.get("truncated") and result.get("cleanup") == "confirmed"
                if state == "succeeded" and complete:
                    metrics = reported_metrics(output.get("stdout", ""))
                    if metrics:
                        result["metrics_sha256"] = digest(metrics)
            if tool == INSPECT_REFERENCE and state == "succeeded" and not result.get("truncated"):
                if hashes := reference_hashes(output.get("stdout", "")):
                    result["reference_sha256"] = hashes
        except asyncio.CancelledError:
            result["interrupted"] = True
            raise
        except KhaiError as error:
            if error.code == "cleanup_uncertain":
                result["cleanup"] = "uncertain"
            raise
        finally:
            if job_id:
                result.setdefault("job_id", job_id)
            result["wall_ms"] = int((time.monotonic() - started) * 1000)
            result["finished_at"] = datetime.now(timezone.utc).isoformat()
            try:
                record = replace(pending, state=state, result=result)
                if patch is None:
                    await store.finish(session, record)
                else:
                    await store.finish(session, record, patch=patch)
                saved = True
            except KhaiError:
                # Preserve the actual outcome or cancellation. Never repeat the effect to repair history.
                _LOGGER.warning("Script history finalization failed for %s", pending.record_id)
        if isinstance(output, ToolFailure):
            return output
        response = {**output, "provenance_id": pending.record_id}
        response.pop("_patch", None)
        if "execution" in result:
            policy = response["execution"] = result["execution"]
            if policy["mode"] == "reproduce" and policy.get("settings_check") != "matched":
                context.reply_notices[pending.record_id] = (
                    f"Run {pending.record_id[-8:]} did not verify all reference settings."
                )
            elif policy["mode"] == "optimized":
                response["note"] = (
                    output.get("note", "") + " Compare this optimization with the baseline before using it."
                ).strip()
        if saved and metrics:
            context.script_metrics[pending.record_id] = metrics
            response["metrics_sha256"] = result["metrics_sha256"]
        if not saved:
            response["provenance_error"] = "Outcome not saved. Do not rerun the script to repair history."
        return response

    return run
