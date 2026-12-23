# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run-local method configuration, validated from image metadata without importing a gear."""

from collections.abc import Mapping
from typing import Any

from khai.core.cv.resolved import bound_levels, default_method, method_choices, method_levels
from khai.core.cv.schema.methods import MethodSpec
from khai.core.cv.validation import json_schema
from khai.core.validation import validate_json
from khai.harness.cv.context import CvContext
from khai.harness.cv.schema import merged

METHODS_FIELD = "methods"
CONFIG_FIELD = "config"  # the binding's configuration overrides, stored beside the stage's settings
METHODS_SCHEMA = {
    "type": "object",
    "propertyNames": {"minLength": 1},
    "additionalProperties": json_schema(MethodSpec),
}


def resolved_methods(context: CvContext, requested: Any) -> dict[str, Any]:
    """Validate explicit overrides during revision drafting."""
    if requested is None:
        return {}
    validate_json(requested, METHODS_SCHEMA)
    if not requested:
        return {}
    offers = context.planning_offers()
    return method_choices(context.method_defaults(), requested, offers.methods() if offers else {})


def effective_methods(context: CvContext, requested: Any, host: Any) -> dict[str, Any]:
    """Resolve the choices a plan or stage carries for its bound model ``host`` (``None``: the
    request names none yet), including offered site defaults and the model-level rules (the
    manifest's own ``methods``, then a described method's ``default_for``)."""
    if requested is not None:
        validate_json(requested, METHODS_SCHEMA)
    offers = context.planning_offers()
    contracts = offers.methods() if offers is not None else {}
    manifest = host.binding.spec.manifest if host is not None else {}
    levels = method_levels(context.defaults)
    modules = list(levels) + sorted(
        {key.partition(".")[0] for key in contracts} - set(levels)
    )
    selected = {}
    for module in modules:
        name, _ = default_method(
            module, bound_levels(manifest, module, levels.get(module) or {}), contracts
        )
        if name and f"{module}.{name}" in contracts:
            selected[module] = {"name": name}
    selected.update(requested or {})
    return method_choices(context.method_defaults(), selected, contracts)


def merge_stage_settings(
    base: Mapping[str, Any], override: Mapping[str, Any]
) -> dict[str, Any]:
    """Merge stage settings without carrying parameters from one method into a different method."""
    for source in (base, override):
        if METHODS_FIELD in source:
            validate_json(source[METHODS_FIELD], METHODS_SCHEMA)
    settings = merged(base, override)
    if METHODS_FIELD not in base and METHODS_FIELD not in override:
        return settings
    methods = dict(base.get(METHODS_FIELD) or {})
    for module, spec in (override.get(METHODS_FIELD) or {}).items():
        previous = methods.get(module) or {}
        methods[module] = (
            merged(previous, spec) if previous.get("name") == spec.get("name") else dict(spec)
        )
    settings[METHODS_FIELD] = methods
    return settings
