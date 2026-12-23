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

from khai.core.cv.vocab import CatalogKind
from khai.core.cv.workflows.steps import NOT_BUILT, steps
from khai.harness.cv.context import CvContext
from khai.harness.cv.registries.bindings import HostBinding, by_priority
from khai.harness.cv.registries.models import EVALUATE_OPERATION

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
    evaluates = EVALUATE_OPERATION in host.operations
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
        "performance_evidence": [],
        "fit_evidence": context.defaults["planner"]["catalog"]["fit_evidence"],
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


def _task_row(context: CvContext, task: Mapping[str, Any], models: list[Row]) -> Row:
    """The row of one task profile description, with the bindings (``models`` rows) that serve it."""
    return {
        "kind": CatalogKind.TASKS.value,
        "id": task["id"],
        "name": task["title"],
        "task_profiles": [task["id"]],
        "task_kinds": [task["category"]],
        "capabilities": [context.tasks.analyzer_operation()],
        "metrics": deepcopy(task["metrics"]),
        "workflows": [],
        "models": [m["id"] for m in models if task["id"] in m["task_profiles"]],
    }


def _workflow_row(context: CvContext, key: str, models: list[Row]) -> Row:
    """The row of workflow ``key``, with the bindings (``models`` rows) that permit all its operations
    and their task profiles and kinds, and the gears it needs (``gears``: the gears its step types
    are part of — a model's base steps are part of none). A workflow has a row only when every
    step type it uses is offered (``registries.workflows.default_workflows``).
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
        "gears": workflow["gears"],
        "dataset_roles": workflow["dataset_roles"],
        "settings": workflow["settings"],
        "required_settings": workflow["required_settings"],
        # the settings an agent composes a request's workflow block against (the ``settings``
        # defaults fill it) and the loop's plan: ``catalog``'s one place to show both
        "settings_schema": context.workflows.get(key).settings_schema(),
        "plan": workflow["plan"],
        "metrics": [],
        "workflows": [key],
        "models": [m["id"] for m in eligible],
        **_buildable(context.workflows.get(key)),
    }


def _not_built(spec: Any) -> str | None:
    """What a step type still needs when it is not built: a step type whose declaration has neither
    a build list nor a layout compiles to a ``not_built`` builder (``runner.steps``), which fails
    ``not_implemented`` before any Job runs. None for a built step type or an undeclared one."""
    return None if spec is None or spec.build or spec.layout else NOT_BUILT


def _buildable(workflow) -> Row:
    """Whether every step of ``workflow`` is built (``built``) and, when not, its ``not_built_steps``:
    a plan whose workflow uses an unbuilt step fails before any Job runs."""
    declared = steps()
    missing = sorted(
        {
            step["step"]
            for step in workflow.steps()
            if step["step"] not in declared or _not_built(declared[step["step"]]) is not None
        }
    )
    return {"built": not missing, **({"not_built_steps": missing} if missing else {})}


def _step_row(name: str, described: Mapping[str, Any], spec: Any) -> Row:
    """The row of step type ``name``: a ``StepType.describe`` entry under the ``steps`` kind (its
    display ``kind`` renamed ``component_kind``), with whether a plan can run it (``built``) and,
    when it cannot, what it still needs (``not_built``)."""
    reason = _not_built(spec)
    return {
        **{key: deepcopy(value) for key, value in described.items() if key not in ("kind", "roles")},
        "kind": CatalogKind.STEPS.value,
        "component_kind": described["kind"],
        "dataset_roles": described["roles"],
        "built": reason is None,
        **({"not_built": reason} if reason else {}),
    }


def _step_rows(context: CvContext) -> list[Row]:
    """One row per offered step type: every step type the installed declarations declare whose
    operation a configured, described image offers, and every one spending no operation — plus every
    declared step type that is not built, whose ``built: false`` says a plan cannot run it yet. A
    site without a describe store lists every declared step type."""
    offered = context.offers.offered_operations() if context.offers is not None else None
    return [
        _step_row(name, spec.describe(name), spec)
        for name, spec in steps().items()
        if spec.operation is None
        or offered is None
        or str(spec.operation) in offered
        or _not_built(spec) is not None
    ]


def entries(context: CvContext) -> list[Row]:
    """Every catalog row, sorted by kind, then id; the site bindings in the order they are tried as
    teachers (``by_priority``).
    """
    models = [_model_row(context, host.id, host) for host in by_priority(context.bindings)]
    specs = [_spec_row(context, key, models) for key in context.models.ids()]
    tasks = [_task_row(context, task, models) for task in context.tasks.list()]
    workflows = [_workflow_row(context, key, models) for key in context.workflows.ids()]
    steps_rows = _step_rows(context)
    others = sorted(
        specs + tasks + workflows + steps_rows, key=lambda entry: (entry["kind"], entry["id"])
    )
    return sorted(models + others, key=lambda entry: entry["kind"])
