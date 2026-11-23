# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Versioned gear-answer provenance and deterministic fallback disclosure."""

from collections.abc import Mapping, Sequence
from typing import Any

from khai.core.llm.diagnostics import FAILURE_CODES, SAFE_DETAIL_VALUES

_MODEL_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["provider", "name"],
    "properties": {key: {"type": "string", "minLength": 1} for key in ("provider", "name")},
}
PROVENANCE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["schema_version", "source", "fallback_policy"],
    "properties": {
        "schema_version": {"const": 1},
        "source": {"enum": ["llm", "default"]},
        "fallback_policy": {"const": "use_default"},
        "requested_model": _MODEL_SCHEMA,
        "effective_model": _MODEL_SCHEMA,
        "reason": {
            "type": "object",
            "additionalProperties": False,
            "required": ["code"],
            "properties": {
                "code": {"enum": sorted(FAILURE_CODES)},
                "status_code": {"type": "integer", "minimum": 100, "maximum": 599},
                "retryable": {"type": "boolean"},
                **{key: {"enum": sorted(values)} for key, values in SAFE_DETAIL_VALUES.items()},
            },
        },
    },
    "if": {"properties": {"source": {"const": "default"}}},
    "then": {"required": ["reason"]},
}


def summarize(decisions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Count recorded answers; legacy records retain their source even without a reason."""
    return {
        "schema_version": 1,
        "llm_decisions": sum(item.get("answered_by") == "agent" for item in decisions),
        "default_decisions": sum(item.get("answered_by") == "default" for item in decisions),
        "decisions": [dict(item) for item in decisions],
    }


def disclosure(summary: Mapping[str, Any]) -> str:
    """Explain every default answer from saved provenance; never imply the model supplied it."""
    count = summary.get("default_decisions", 0)
    if not count:
        return ""
    details = []
    for item in summary.get("decisions", []):
        if item.get("answered_by") != "default":
            continue
        provenance = item.get("provenance") or {}
        reason = provenance.get("reason") or {}
        label = "/".join(str(item[key]) for key in ("attempt", "stage", "step") if key in item)
        fields = [reason.get("code", "reason not recorded")]
        if reason.get("status_code") is not None:
            fields.append(f"HTTP {reason['status_code']}")
        fields += [
            str(reason[key])
            for key in ("provider_code", "provider_type", "provider_parameter")
            if key in reason
        ]
        model = provenance.get("requested_model")
        if model:
            fields.append(f"configured model {model['provider']}/{model['name']}")
        fields.append(f"policy {provenance.get('fallback_policy', 'not recorded')}")
        details.append(f"{label} ({'; '.join(fields)})")
    return (
        f"Decision provenance: {count} gear decision(s) used deterministic defaults; "
        f"{summary.get('llm_decisions', 0)} used LLM answers. " + "; ".join(details) + "."
    )
