# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded static inspection using the session's existing Python sandbox and script accounting."""

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from khai.core.contracts.tools import ToolDefinition, ToolFailure, ToolFailureKind
from khai.harness.tools.registry import BoundTool, ToolContext, ToolEffect, ToolHandler

INSPECT_REFERENCE = "inspect_reference"
_MAX_TARGETS = 4
_TIMEOUT = 30


def _validate(args: Mapping[str, Any]) -> str | None:
    files, modules = args.get("files", ()), args.get("modules", ())
    if not 1 <= len(files) + len(modules) <= _MAX_TARGETS:
        return "Select one to four files or modules in total."
    if bool(files) != ("input_index" in args):
        return "Provide a zero-based input_index exactly when selecting files."
    for name in files:
        if (not name.endswith((".py", ".json")) or "\\" in name or not name.isprintable()
                or any(part in ("", ".", "..") for part in name.split("/"))):
            return "Select relative .py or .json files below the granted input directory."
    if any(not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", name) for name in modules):
        return "Use dotted Python module names without extensions."
    return None


def _reported_hash(item: object) -> str | None:
    if not isinstance(item, dict) or item.get("status") != "inspected":
        return None
    digest = item.get("sha256")
    return digest if isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest) else None


def reference_hashes(stdout: str) -> dict[str, list[str | None]]:
    """Keep positional content hashes only. Sandbox output is never a trusted metadata source."""
    try:
        data = json.loads(stdout)
    except (ValueError, RecursionError, TypeError):
        return {}
    if not isinstance(data, dict):
        return {}
    files, modules = data.get("files"), data.get("modules")
    if not isinstance(files, list) or not isinstance(modules, list):
        return {}
    if len(files) + len(modules) > _MAX_TARGETS:
        return {}
    return {
        key: [_reported_hash(item) for item in reports]
        for key, reports in (("files", files), ("modules", modules)) if reports
    }


def reference_binding(launch: ToolHandler, *, gpu: bool, overhead: int) -> BoundTool:
    """Build the inspection program once. Only the selected sandbox resolves user input names."""
    # Isolate startup too. A previous script could have left usercustomize.py or .pth in scratch.
    source = "exec python3 -I -B -u - <<'KHAI_INSPECT'\n"
    source += Path(__file__).with_name("_reference_probe.py").read_text(encoding="utf-8") + "\n"

    async def inspect(args: Mapping[str, Any], context: ToolContext) -> Mapping[str, Any] | ToolFailure:
        if error := _validate(args):
            return ToolFailure(kind=ToolFailureKind.TOOL_ERROR, message=error)
        # The schema permits only strings and an integer. Serialize literals, never inline expressions.
        targets = {k: list(args[k]) for k in ("files", "modules") if k in args}
        if "input_index" in args:
            targets["input_index"] = int(args["input_index"])
        return await launch({
            "script": source + f"probe({ascii(targets)})\nKHAI_INSPECT\n",
            "environment": args.get("environment", "scratch"),
            "timeout_seconds": _TIMEOUT,
        }, context)

    names = {
        "type": "array", "minItems": 1, "maxItems": _MAX_TARGETS,
        "items": {"type": "string", "minLength": 1, "maxLength": 256},
    }
    properties = {
        "files": {**names, "description": "Relative .json or .py files under one granted input."},
        "input_index": {"type": "integer", "minimum": 0, "description": "KHAI_INPUTS_JSON index for files."},
        "modules": {**names, "description": "Dotted names of installed Python source modules."},
    }
    if gpu:
        properties["environment"] = {
            "type": "string", "enum": ["scratch", "pytorch"],
            "description": "Default scratch. Check execution_environments before pytorch.",
        }
    return BoundTool(
        definition=ToolDefinition(
            name=INSPECT_REFERENCE, version="2" if gpu else "1",
            description=(
                "Before reproducing a reference, load run-code and inspect up to four selected files "
                "or modules without importing them. Returns static numerical hints and hashes on stdout "
                "in input order. These are not verified runtime settings."
            ),
            input_schema={"type": "object", "properties": properties, "additionalProperties": False},
        ),
        handler=inspect, effect=ToolEffect.SIDE_EFFECTING, timeout_seconds=_TIMEOUT + overhead,
        implementation_version=hashlib.sha256(source.encode()).hexdigest(),
    )
