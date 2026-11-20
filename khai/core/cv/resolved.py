# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decision values a Job carries, resolved once from the CV defaults; the worker decides nothing itself.

When the host builds a Job (a component Job or a dataset service), it resolves every value the Job's work
decides with, once, from the defaults its composition root loaded
(``khai.core.cv.defaults.load(overrides)``),
and puts them in the PackJob. The worker (``khai.op.resolved``) reads them only from the Job and
fails it (``invalid_arguments``) when one it needs is missing. So the host and the worker cannot disagree,
and changing a value needs no image rebuild. The mapping lives here because both sides use it: the host to
build Jobs, the worker's tools to run a pack's scripts by hand with the same values.

PackJob key and value, and where it is resolved from:

- ``options.methods.<module>``: ``{name, params}``, the method with complete params, from
  ``methods.<module>`` with the request's ``method`` (``MethodSpec``) and ``configuration`` on top.
- ``options.embedding_space``: ``{name, version}``, from ``packs.embedding_space``.
- ``options.pool``: ``{identity_policy}``, from ``planner.plan.reuse_identity``.
- ``options.datasets``: ``{image_extensions}``, from ``planner.datasets.image_extensions``.
- ``scoring.tolerance``: ``{relative, absolute}``, from ``packs.scoring.tolerance``.
- ``scoring.coco``: ``{iou_thresholds, recall_points, area_ranges}``, from ``packs.scoring.coco``.
- ``scoring.retrieval``: ``{block_scores}``, from ``packs.scoring.retrieval``.

A Job carries only what its work uses (``Uses``: the gear modules whose method it runs and the value groups);
``job_values`` resolves everything, for running a pack's scripts by hand.
"""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from khai.core.cv.schema.methods import params_model
from khai.core.cv.vocab import ErrorCode, Module
from khai.core.errors import ValidationError

# PackJob.options keys
METHODS, EMBEDDING_SPACE, POOL, DATASETS = ("methods", "embedding_space", "pool", "datasets")
SCORING = "scoring"  # the PackJob field
TOLERANCE, COCO, RETRIEVAL = "tolerance", "coco", "retrieval"  # PackJob.scoring keys
# Request fields that override a method: MethodSpec, a policy
METHOD, CONFIGURATION = ("method", "configuration")


@dataclass(frozen=True)
class Uses:
    """What a Job's work decides with: the gear modules whose method it runs (``modules``) and the value
    groups it reads (``values``: ``EMBEDDING_SPACE``, ``POOL``, ``DATASETS``, ``SCORING``).
    """

    modules: tuple = ()
    values: tuple = ()


def _merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """``base`` with ``override`` on top (nested mappings merge, other values replace)."""
    merged = deepcopy(dict(base))
    for key, value in override.items():
        nested = isinstance(value, Mapping) and isinstance(merged.get(key), Mapping)
        merged[key] = _merge(merged[key], value) if nested else deepcopy(value)
    return merged


def method_choice(
    defaults: Mapping[str, Any], module: Module | str, request: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """``{name, params}`` of ``module`` for one Job: the request's ``method`` (``MethodSpec``) or the
    module's default method. Its params are the defaults' values, with the request's ``configuration`` keys
    that name a param and the ``MethodSpec`` params on top, validated against the method's params model.
    """
    module, request = Module(module), request or {}
    entry, spec = defaults[METHODS][module.value], request.get(METHOD) or {}
    name = spec.get("name") or entry["default"]
    model = params_model(module, name)
    if model is None or name not in entry:
        raise ValidationError(
            ErrorCode.UNKNOWN_METHOD.value, f"No method {name!r} for module {module.value} in the CV defaults"
        )
    configuration = request.get(CONFIGURATION) or {}
    chosen = {key: configuration[key] for key in model.model_fields if key in configuration}
    params = _merge(_merge(entry[name], chosen), spec.get("params") or {})
    try:
        return {"name": name, "params": model.check(params, f"params of {module.value}.{name}")}
    except ValueError as error:
        raise ValidationError(
            ErrorCode.INVALID_ARGUMENTS.value, str(error), {"path": [METHODS, module.value, name]}
        ) from None


def _value_group(defaults: Mapping[str, Any], group: str) -> Any:
    """One value group's resolved value (a PackJob ``options`` entry, or the ``scoring`` block)."""
    if group == EMBEDDING_SPACE:
        return dict(defaults["packs"]["embedding_space"])
    if group == POOL:
        return {"identity_policy": defaults["planner"]["plan"]["reuse_identity"]}
    if group == DATASETS:
        return {"image_extensions": list(defaults["planner"]["datasets"]["image_extensions"])}
    if group == SCORING:
        scoring = defaults["packs"]["scoring"]
        return {TOLERANCE: dict(scoring[TOLERANCE]), COCO: deepcopy(scoring[COCO]),
                RETRIEVAL: dict(scoring[RETRIEVAL])}
    raise ValueError(f"Unknown decision value group {group!r}")


def resolve(
    defaults: Mapping[str, Any], uses: Uses, request: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """``{options, scoring}``: the decision values a Job that ``uses`` them carries, resolved from
    ``defaults`` (the composition root's) with ``request``'s method overrides (``method_choice``). Empty
    groups are left out.
    """
    options: dict[str, Any] = {}
    if uses.modules:
        options[METHODS] = {
            Module(module).value: method_choice(defaults, module, request) for module in uses.modules
        }
    options.update({group: _value_group(defaults, group) for group in uses.values if group != SCORING})
    values = {"options": options} if options else {}
    if SCORING in uses.values:
        values[SCORING] = _value_group(defaults, SCORING)
    return values


def with_values(payload: Mapping[str, Any], values: Mapping[str, Any]) -> dict[str, Any]:
    """``payload`` (a PackJob) with the resolved ``values`` merged into its ``options`` and ``scoring``."""
    merged = dict(payload)
    for field, value in values.items():
        merged[field] = {**(payload.get(field) or {}), **value}
    return merged


ALL_VALUES = Uses(tuple(Module), (EMBEDDING_SPACE, POOL, DATASETS, SCORING))


def job_values(defaults: Mapping[str, Any]) -> dict[str, Any]:
    """Every decision value (each module's default method), as ``{options, scoring}``: what a pack's scripts
    take as ``--values`` when they run by hand.
    """
    return resolve(defaults, ALL_VALUES)


__all__ = [
    "ALL_VALUES",
    "COCO",
    "DATASETS",
    "EMBEDDING_SPACE",
    "METHODS",
    "POOL",
    "RETRIEVAL",
    "SCORING",
    "TOLERANCE",
    "Uses",
    "job_values",
    "method_choice",
    "resolve",
    "with_values",
]
