# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select a bounded script deadline and describe the evidence for a requested execution mode."""

import hashlib
import json
import math
from collections.abc import Mapping
from typing import Any

from khai.core.contracts.targets import DEFAULT_TIMEOUT
from khai.core.interfaces.sandbox import (
    MAX_SESSION_ARGV_BYTES,
    MAX_SESSION_COMMAND_BYTES,
    MAX_SESSION_SCRIPT_BYTES,
    GpuSandbox,
)
from khai.core.validation import digest
from khai.harness.tools.registry import ToolContext

DEFAULT_TIMEOUT_SECONDS = 120
MAX_TIMEOUT_SECONDS = 600
PRECISIONS = ("float64", "float32", "float16", "bfloat16", "float8", "int8", "int4", "mixed")
_SIZE = {"type": "integer", "minimum": 1, "maximum": 2**31 - 1}
_PRECISION = {"type": "string", "enum": list(PRECISIONS)}
SETTINGS = {
    "precision": _PRECISION, "scoring_precision": _PRECISION,
    "batch_size": _SIZE, "image_batch_size": _SIZE, "text_batch_size": _SIZE,
    "seed": {"type": "integer", "minimum": 0, "maximum": 2**64 - 1},
    "matmul_tf32": {"type": "boolean"}, "cudnn_tf32": {"type": "boolean"},
}
POLICY_FIELDS = {
    "mode": {
        "type": "string", "enum": ["balanced", "reproduce", "optimized"],
        "description": "Default balanced. Reproduce checks baseline settings. Optimized reports differences.",
    },
    "expected_settings": {
        "type": "object", "properties": SETTINGS, "additionalProperties": False, "minProperties": 1,
        "description": "Known baseline fields to compare with the script's KHAI_SETTINGS line.",
    },
    "estimated_seconds": {
        "type": "integer", "minimum": 1, "maximum": MAX_TIMEOUT_SECONDS,
        "description": "Estimated duration. KHAI adds headroom unless timeout_seconds is explicit.",
    },
}


def session_program_fits(args: Mapping[str, Any]) -> bool:
    """Reject invalid UTF-8 or oversized programs before recording an intent or timing key.

    The worker validates the final encoded request, including the protocol envelope.
    """
    try:
        if "argv" in args:
            argv = args["argv"]
            return (
                bool(argv[0].strip()) and all("\0" not in item for item in argv)
                and sum(len(item.encode()) + 1 for item in argv) <= MAX_SESSION_ARGV_BYTES
            )
        script = args["script"]
        return (
            "\0" not in script and len(script.encode()) <= MAX_SESSION_SCRIPT_BYTES
            and len(json.dumps(script, ensure_ascii=False).encode()) <= MAX_SESSION_COMMAND_BYTES
        )
    except UnicodeEncodeError:
        return False


def source_digest(args: Mapping[str, Any]) -> str:
    """Preserve argument boundaries in the timing key and the content-free execution record."""
    if "argv" in args:
        return digest(args["argv"])
    return hashlib.sha256(args["script"].encode()).hexdigest()


def resolve_script(
    args: Mapping[str, Any], interpreter: str, context: ToolContext, gpu: GpuSandbox | None,
) -> dict[str, Any]:
    """An explicit timeout wins. Automatic estimates never initiate a retry or enlarge a grant."""
    mode = args.get("mode", "balanced")
    if "target" in args:
        # An approved timeout is part of the immutable job. Never adapt it from prior observations.
        timeout = args.get("timeout_seconds", DEFAULT_TIMEOUT)
        source = "explicit" if "timeout_seconds" in args else "default"
        return {
            **args, "interpreter": interpreter, "timeout_seconds": timeout,
            "_policy": {"mode": mode, "timeout_source": source, "timeout_seconds": timeout},
        }
    environment = args.get("environment", "scratch")
    key = (environment, interpreter, source_digest(args))
    if "timeout_seconds" in args:
        timeout = int(args["timeout_seconds"])
        source = "explicit"
    else:
        timeout = 300 if environment == "pytorch" or mode == "reproduce" else DEFAULT_TIMEOUT_SECONDS
        source = "default"
        if "estimated_seconds" in args:
            timeout = math.ceil(args["estimated_seconds"] * 1.25)
            source = "estimate"
        previous = context.script_timeouts.get(key, 0)
        if previous > timeout:
            timeout, source = previous, "observed"
        timeout = min(MAX_TIMEOUT_SECONDS, timeout)
    policy = {"mode": mode, "timeout_source": source, "timeout_seconds": timeout}
    if environment == "pytorch" and gpu is not None:
        remaining = gpu.describe(context.execution_owner).get("seconds_remaining")
        if type(remaining) is int and 0 <= remaining < timeout:
            policy["timeout_seconds"] = remaining
            policy["grant_limited"] = True
    return {
        **args, "interpreter": interpreter, "timeout_seconds": timeout, "_policy": policy, "_timing_key": key,
    }


def observe_script(
    args: Mapping[str, Any], result: Mapping[str, Any], state: str, context: ToolContext,
) -> dict[str, Any]:
    """Use provider timing for future estimates. Treat reported settings only as script claims."""
    policy = dict(args["_policy"])
    if result.get("stopped") == "timeout" and "_timing_key" in args:
        context.script_timeouts[args["_timing_key"]] = policy["timeout_seconds"] * 2
    elif state == "succeeded":
        if "duration_ms" in result and "_timing_key" in args:
            seconds = result["duration_ms"] / 1000
            context.script_timeouts[args["_timing_key"]] = math.ceil(seconds * 1.25)
        expected = args.get("expected_settings", {})
        reported = result.get("script_reported", {})
        missing = sorted(expected.keys() - reported.keys())
        different = sorted(k for k in expected.keys() & reported.keys() if expected[k] != reported[k])
        if expected or policy["mode"] != "balanced":
            policy["settings_check"] = (
                "different" if different else "unverified" if missing or not expected else "matched"
            )
            policy["missing"] = missing
            policy["different"] = different
    return policy
