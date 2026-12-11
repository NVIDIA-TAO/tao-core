# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The CV catalog: a generated view of the site's bindings and the model, task and workflow registries.

``entries``: one row per site binding, model spec, task profile and workflow (what the planner's
``CvModelCatalog`` summarizes).

Metadata only: it loads no model, probes no GPU and creates no state. Registered support is separate from
environment readiness and from accuracy on customer data.
"""

from collections.abc import Iterable, Mapping
from copy import deepcopy
from typing import Any

from khai.core.cv.knowledge import FactKind, plain
from khai.core.cv.vocab import CatalogKind, Operation
from khai.core.errors import ValidationError
from khai.harness.cv.context import CvContext
from khai.harness.cv.registries.bindings import HostBinding, by_priority

Row = dict[str, Any]


# --- The rows: one per binding, model spec, task profile and workflow
# ----------------------------------------------


def _workflows_for(context: CvContext, operations: Iterable[str]) -> list[str]:
    """The ids of the workflows whose model operations are all among ``operations``."""
    return [
        key
        for key in context.workflows.ids()
        if set(context.workflows.get(key).operations) <= set(operations)
    ]


def _task_kind(context: CvContext, profile: str) -> str:
    return context.tasks.describe(profile)["category"]


def _model_row(context: CvContext, key: str, host: HostBinding) -> Row:
    """The row of site binding ``key``; it lists its metric only when the binding may evaluate."""
    binding = host.binding
    evaluates = Operation.EVALUATE in host.operations
    return {
        "kind": CatalogKind.MODELS.value,
        "id": key,
        "name": host.name,
        "model": binding.model,
        "task_profiles": [binding.profile],
        "task_kinds": [_task_kind(context, binding.profile)],
        "format": binding.format,
        "binding_digest": host.digest,
        "component_binding_digest": binding.fingerprint,
        "capabilities": list(host.operations),
        "metrics": [deepcopy(binding.spec.metric)] if evaluates else [],
        "workflows": _workflows_for(context, host.operations),
        "requirements": deepcopy(host.requirements),
        "options": deepcopy(binding.options),
        "simulation": host.simulation,
        "priority": host.priority,
        "fit_evidence": context.defaults["planner"]["catalog"]["fit_evidence"],
        **_registry_rows(context, binding.model),
    }


def _registry_rows(context: CvContext, model: str) -> Row:
    """The row's registry facts; an invalid site registry leaves them out with its error
    (``knowledge_error``) instead of failing the whole catalog, so the catalog stays available and
    recovers once the file is fixed."""
    try:
        return {
            "performance_evidence": performance_evidence(context, model),
            "licence": licence(context, model),
        }
    except ValidationError as error:
        return {"performance_evidence": [], "licence": None, "knowledge_error": error.info.message}


# What a row says about a measured result: enough to quote it with its conditions and to cite its fact id.
EVIDENCE_FIELDS = (
    "id",
    "preset",
    "variant",
    "dataset",
    "split",
    "metric",
    "value",
    "baseline",
    "hardware",
    "latency_ms",
    "conditions",
    "verified_at",
)


def performance_evidence(context: CvContext, model: str) -> list[Row]:
    """The knowledge registry's measured results of ``model`` (benchmark facts), each with its fact id."""
    return [
        {name: plain(fact.entry[name]) for name in EVIDENCE_FIELDS if fact.entry.get(name) is not None}
        for fact in context.registry().facts(FactKind.BENCHMARK, model=model)
    ]


def licence(context: CvContext, model: str) -> Row | None:
    """The registry's licence of ``model`` (with its fact id), or None when the registry has none."""
    entry = context.registry().licence(model)
    if entry is None:
        return None
    return {
        name: plain(entry[name])
        for name in ("id", "licence_id", "url", "commercial_use", "derivatives", "attribution", "upstream")
        if entry.get(name) is not None
    }


def _spec_row(context: CvContext, key: str, models: list[Row]) -> Row:
    """The row of model spec ``key``, with the bindings (``models`` rows) of that model."""
    spec = context.models.describe(key)
    return {
        "kind": CatalogKind.MODEL_SPECS.value,
        "id": key,
        "name": spec["title"],
        "task_profiles": [spec["task_profile"]],
        "task_kinds": [_task_kind(context, spec["task_profile"])],
        "format": spec["data_format"],
        "capabilities": spec["operations"],
        "metrics": [spec["metric"]],
        "workflows": _workflows_for(context, spec["operations"]),
        "failure_kinds": spec["failure_kinds"],
        "analyzer": spec["analyzer"],
        "models": [m["id"] for m in models if m["model"] == key],
    }


def _task_row(task: Mapping[str, Any], models: list[Row]) -> Row:
    """The row of one task profile description, with the bindings (``models`` rows) that serve it."""
    return {
        "kind": CatalogKind.TASKS.value,
        "id": task["id"],
        "name": task["title"],
        "task_profiles": [task["id"]],
        "task_kinds": [task["category"]],
        "capabilities": [Operation.ANALYZE.value],
        "metrics": deepcopy(task["metrics"]),
        "workflows": [],
        "models": [m["id"] for m in models if task["id"] in m["task_profiles"]],
    }


def _workflow_row(context: CvContext, key: str, models: list[Row]) -> Row:
    """The row of workflow ``key``, with the bindings (``models`` rows) that permit all its operations
    and their task profiles and kinds.
    """
    workflow = context.workflows.describe(key)
    eligible = [m for m in models if key in m["workflows"]]
    return {
        "kind": CatalogKind.WORKFLOWS.value,
        "id": key,
        "name": workflow["title"],
        "description": workflow["description"],
        "task_profiles": sorted({p for m in eligible for p in m["task_profiles"]}),
        "task_kinds": sorted({k for m in eligible for k in m["task_kinds"]}),
        "capabilities": workflow["operations"],
        "component_kinds": workflow["component_kinds"],
        "dataset_roles": workflow["dataset_roles"],
        "settings": workflow["settings"],
        "required_settings": workflow["required_settings"],
        "metrics": [],
        "workflows": [key],
        "models": [m["id"] for m in eligible],
    }


def entries(context: CvContext) -> list[Row]:
    """Every catalog row, sorted by kind, then id; the site bindings in the order they are tried as
    teachers (``by_priority``).
    """
    models = [_model_row(context, host.id, host) for host in by_priority(context.bindings)]
    specs = [_spec_row(context, key, models) for key in context.models.ids()]
    tasks = [_task_row(task, models) for task in context.tasks.list()]
    workflows = [_workflow_row(context, key, models) for key in context.workflows.ids()]
    others = sorted(specs + tasks + workflows, key=lambda entry: (entry["kind"], entry["id"]))
    return sorted(models + others, key=lambda entry: entry["kind"])
