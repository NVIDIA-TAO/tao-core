# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare supplied numerical results without launching code or reading session files."""

import json
import sys
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

from khai.core.contracts.script_provenance import valid_record_id
from khai.core.contracts.tools import ToolDefinition, ToolFailure, ToolFailureKind
from khai.harness.tools.registry import BoundTool, ToolContext, ToolEffect

COMPARE_RESULTS = "compare_results"
_MARKER = "KHAI_METRICS="
_MAX_METRICS = 16
_MAX_NAME = 64
_METRICS = {
    "type": "object", "maxProperties": _MAX_METRICS,
    "propertyNames": {"minLength": 1, "maxLength": _MAX_NAME},
}
_NUMBER = {"type": "number", "minimum": -sys.float_info.max, "maximum": sys.float_info.max}
_TOLERANCE = {
    "type": "object", "minProperties": 1, "additionalProperties": False,
    "properties": {
        "absolute": {**_NUMBER, "minimum": 0},
        "relative": {**_NUMBER, "minimum": 0},
    },
}


def _valid_name(key: str) -> bool:
    return 1 <= len(key) <= _MAX_NAME and key.isprintable() and key == key.strip()


def _metric_map(pairs: list[tuple[str, Any]]) -> dict[str, int | float]:
    values = dict(pairs)
    if not 1 <= len(values) <= _MAX_METRICS or len(values) != len(pairs):
        raise ValueError("Expected distinct metrics")
    for key, value in pairs:
        if not _valid_name(key) or type(value) not in (int, float) or not abs(value) <= sys.float_info.max:
            raise ValueError("Invalid metric")
    return values


def reported_metrics(stdout: str) -> dict[str, int | float] | None:
    """Read a single bounded metric report at the start of a completed script's stdout."""
    if stdout.startswith("KHAI_SETTINGS="):
        stdout = stdout.partition("\n")[2]
    if not stdout.startswith(_MARKER) or "\n" + _MARKER in stdout:
        return None
    line = stdout.partition("\n")[0][len(_MARKER):]
    if len(line) > 2048:
        return None
    try:
        values = json.loads(line, object_pairs_hook=_metric_map)
    except (ValueError, RecursionError):
        return None
    return values if isinstance(values, dict) else None


def _number(value: Fraction) -> int | float:
    """Keep integral errors exact and reject out-of-range results instead of returning infinity or zero."""
    rounded = float(value)
    if value and not rounded:
        raise OverflowError
    return value.numerator if value.denominator == 1 else rounded


def _compare(reference: int | float, actual: int | float, tolerance: Mapping[str, Any]) -> dict:
    # Compare the parsed numbers' decimal forms exactly, including inclusive boundaries like 0.4 - 0.3.
    baseline = Fraction(str(reference))
    error = abs(Fraction(str(actual)) - baseline)
    absolute = Fraction(str(tolerance.get("absolute", 0)))
    relative = Fraction(str(tolerance.get("relative", 0)))
    allowed = max(absolute, relative * abs(baseline))
    return {
        "match": error <= allowed, "reference": reference, "actual": actual,
        "absolute_error": _number(error), "allowed_error": _number(allowed),
    }


async def _compare_results(
    arguments: Mapping[str, Any], context: ToolContext,
) -> Mapping[str, Any] | ToolFailure:
    measures, sources = {}, {}
    for side in ("reference", "actual"):
        link = f"{side}_record_id"
        if (side in arguments) == (link in arguments):
            return ToolFailure(
                kind=ToolFailureKind.INVALID_ARGUMENTS, message=f"Supply exactly one of {side} or {link}.",
            )
        if side in arguments:
            measures[side] = arguments[side]
            continue
        identifier = arguments[link]
        if not valid_record_id(identifier) or identifier not in context.script_metrics:
            return ToolFailure(
                kind=ToolFailureKind.INVALID_ARGUMENTS,
                message=f"No reported metrics available for {link}. Use a full record ID from this turn.",
            )
        measures[side] = context.script_metrics[identifier]
        sources[link] = identifier
    reference, actual = measures["reference"], measures["actual"]
    tolerances = arguments.get("tolerances", {})
    if tolerances.keys() - reference.keys():
        return ToolFailure(
            kind=ToolFailureKind.INVALID_ARGUMENTS, message="Each tolerance must name a reference metric.",
        )
    if any(not _valid_name(key) for key in reference.keys() | actual.keys()):
        return ToolFailure(
            kind=ToolFailureKind.INVALID_ARGUMENTS,
            message="Use printable metric names without leading or trailing whitespace.",
        )
    missing = sorted(reference.keys() - actual.keys())
    unexpected = sorted(actual.keys() - reference.keys())
    try:
        metrics = {
            key: _compare(reference[key], actual[key], tolerances.get(key, {}))
            for key in sorted(reference.keys() & actual.keys())
        }
    except OverflowError:
        return ToolFailure(
            kind=ToolFailureKind.INVALID_ARGUMENTS,
            message="A difference or tolerance is outside the numeric range. Rescale the inputs.",
        )
    return {
        "match": not missing and not unexpected and all(metric["match"] for metric in metrics.values()),
        "metrics": metrics, "missing": missing, "unexpected": unexpected, **sources,
    }


def comparison_binding(*, linked: bool = False) -> BoundTool:
    """Enable same-turn script record references in v2, retaining explicit metric maps."""
    description = (
        "Compare measured numbers with reference results. Use the same metric names and units. "
        "Exact by default. Each absolute error must be <= max(absolute, relative * abs(reference)). "
        "Missing or extra metrics fail the comparison. Check match even when the tool succeeds."
    )
    properties = {
        "reference": {**_METRICS, "minProperties": 1, "additionalProperties": _NUMBER},
        "actual": {**_METRICS, "additionalProperties": _NUMBER},
        "tolerances": {
            **_METRICS, "additionalProperties": _TOLERANCE,
            "description": "Per-metric bounds. Use a fraction for relative, e.g. 0.01 for 1%.",
        },
    }
    schema = {"type": "object", "additionalProperties": False, "properties": properties}
    if linked:
        description += (
            " For each side give exactly one source. Prefer reference_record_id or actual_record_id "
            "for KHAI_METRICS from this turn. Otherwise supply reference or actual as a numeric map."
        )
        for side in ("reference", "actual"):
            properties[f"{side}_record_id"] = {
                "type": "string", "description": f"Full provenance_id of the {side} script.",
            }
    else:
        schema["required"] = ["reference", "actual"]
    return BoundTool(
        definition=ToolDefinition(
            name=COMPARE_RESULTS, version="2" if linked else "1",
            description=description, input_schema=schema,
        ),
        handler=_compare_results, effect=ToolEffect.READ_ONLY,
    )
