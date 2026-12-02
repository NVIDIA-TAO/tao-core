# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Partial tool input derived from the canonical request, before site completion.

Request validation remains authoritative after completion. Only object fields that site defaults
can merge become optional; list entries and whole data/model blocks keep their canonical shape.
"""

from typing import Any

from khai.core.cv.kpi import Direction
from khai.core.cv.schema.request import Request
from khai.core.cv.validation import inline_refs
from khai.harness.cv.defaults import WHOLE_BLOCKS
from khai.harness.cv.registries.workflows import default_workflows


def _partial_object(schema: dict[str, Any]) -> None:
    if schema.get("type") == "object":
        schema.pop("required", None)
        for child in schema.get("properties", {}).values():
            _partial_object(child)
        if isinstance(schema.get("additionalProperties"), dict):
            _partial_object(schema["additionalProperties"])
    for alternative in schema.get("anyOf", []):
        _partial_object(alternative)


def draft_input_schema() -> dict[str, Any]:
    """A fresh schema for what the agent supplies, including data_root and workflow settings."""
    schema = inline_refs(Request.model_json_schema())
    schema.pop("required", None)
    schema["title"] = "Partial TaskSpec"
    for name, child in schema["properties"].items():
        if name not in WHOLE_BLOCKS:
            _partial_object(child)
    # The planner returns normalized objectives with their catalog direction. Its validator
    # strips and checks those directions before Request validation; redrafting must accept them.
    # An objective may leave out its metric: the site defaults fill the task's primary metric.
    for alternative in schema["properties"]["kpi"].get("anyOf", []):
        properties = alternative.get("properties", {})
        objective = properties.get("objectives", {}).get("items", alternative)
        if "metric" in objective.get("properties", {}):
            objective["properties"]["direction"] = {"enum": [item.value for item in Direction]}
            objective.pop("required", None)
    schema["properties"]["data_root"] = {
        "type": "string",
        "minLength": 1,
        "description": "User's exact dataset root path or URI; do not invent or prepend a scheme.",
    }
    workflows = default_workflows()
    for name in workflows.ids():
        workflow = workflows.get(name)
        for key in (name, *workflow.aliases):
            settings = workflow.settings_schema()
            _partial_object(settings)
            schema["properties"][key] = settings
    schema["description"] = (
        "Partial CV request. catalog.planning shows workflow/deployment/budget defaults and required "
        "fields. Completion preserves explicit values; it cannot invent a missing deployment device "
        "or dataset location. Returned completed task and digest are used unchanged for approval."
    )
    return schema
