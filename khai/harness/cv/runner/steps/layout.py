# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A step type laid out by its gear: ``steps.yaml`` names a ``layout`` component instead of a
``build`` list, and the gear's image answers with the list when the graph is built. No rule of the
gear runs here: the engine sends what the plan holds and lays out what comes back with the same
generic builder as a declared list (``runner.steps.build``).

    builder(name, declared)(plan, step_id, options)
      1. the decide ``input``: ``{"schema_version": 1, "step_id", "options", "state"}`` —
         ``options`` are the step's resolved options, ``state`` is the table below
      2. one ``decide`` Job (``ask: false``) in the home image of the step's gear
         (``Offers.decision``), run while the graph is built like the dataset checks
         (``RevisionOperations.decisions``). The run's ``RunContext`` document travels in its
         inputs; the request's ``context`` names it and the run-scoped ``state`` members travel
         as ``{$context:}`` markers the image resolves. The Job is keyed by the step id and the
         request, so the same step with the same options and state re-attaches the Job that
         answered it
      3. the ``decision``: ``{"schema_version": 1, "build": [<build entries>], "state": {...},
         "prepare": [{"operation": <a dataset service>, "options": {...}}]}``
         (``declarations.Layout``). A ``pending`` is refused: a layout never asks. ``state`` may
         set only names a gear declares in ``gear.yaml`` ``state:``; it is stored BEFORE the
         entries are resolved, so they read it back as ``{$state: name}``. Each ``prepare`` Job
         runs first, as a dataset-service Job of the build's scope (once per build for the same
         payload), before the entries are laid out.
      4. the entries pass the grammar check of a declared list and are laid out by ``build_step``

A decide Job or a ``prepare`` Job that fails stops the build with the Job's own error (its code,
category and details), its message naming the step, the layout component and what failed
(``_job_failure``); an input the layout's schema refuses also names where the first schema issue
is (the error's ``path`` and ``validator`` details). The engine reads nothing else of the error.

**The decide input's** ``state``

====================  ============================================================================
``model``             the bound model's id
``configuration``     the bound model's configuration entry ``{schema, defaults, tunable}``, or null
``binding``           the binding facts builders read: ``model``, ``pack``, ``config``,
                      ``options``, ``task_profile``, ``data_format``, ``operations``, ``metric``,
                      ``metrics``, ``analyzer``, ``failure_kinds``, ``supports_epochs`` and
                      ``family`` (the model's ``variants``, then the catalog's other models of its
                      family). ``model``, ``configuration`` and ``binding`` are the run's own: a
                      request names them by a ``{$context:}`` marker resolved in the image
                      (``schema.decisions.RunContext``)
``round``/``rounds``  the round being laid out (0 outside the rounds) and the round count
``part``              the workflow section being laid out (``vocab.Part``)
``kpi``/``scoring``   the run's resolved KPI and the task's scoring options, or null
``answerer``          the run's answerer (``vocab.Answerer``)
``settings``          the run's workflow settings
``slots``             slot -> the reference it holds
``sources``           slot -> the id of the step that last gave it
``steps``             every step of the workflow, in order: ``{"step": <type>, "options": {...}}``
``datasets``          dataset role -> its snapshot reference
``defaults``          the ``gear.yaml`` ``defaults.values`` of the step's gear with the site's
                      overrides of them (``gears.<gear name>`` of the CV defaults), and under
                      ``methods`` each module's default method with its resolved default params
                      (``{<module>: {"default": <method>, <method>: {...}}}``)
``trained``/``kept``  the engine's lists: sample ids trained so far, each keep-best's flag
*<a gear's name>*     every name an installed gear declares in ``gear.yaml`` ``state:``; null
                      until a layout sets it or a build entry records to it
====================  ============================================================================
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any

from khai.core.cv.defaults import GEARS
from khai.core.cv.document import SCHEMA_VERSION
from khai.core.cv.resolved import (
    METHODS,
    bound_levels,
    default_method,
    method_choice,
    method_levels,
)
from khai.core.cv.vocab import ArtifactSchema
from khai.core.cv.workflows.declarations import LAYOUT_STATE, Layout, StepNames, check_layout, declarations
from khai.harness.cv.registries.packaged import model_manifests
from khai.harness.cv.runner.operations import OperationFailed
from khai.harness.cv.runner.steps.build import Scope, build_step


@dataclass(frozen=True)
class LaidOut:
    """The step a layout lays out: its step type as declared (``StepType``) and name, its id in
    the graph and its resolved options.
    """

    type: str
    declared: Any
    id: str
    options: Mapping[str, Any]

    @property
    def name(self) -> str:
        """The step as errors name it: ``type (id)``."""
        return f"{self.type} ({self.id})"


def _plain(value: Any) -> Any:
    """``value`` as plain JSON data: mappings as dicts, tuples as lists, names as their values."""
    if isinstance(value, Mapping):
        return {str(_plain(key)): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value.value if isinstance(value, Enum) else value


def _family(binding: Any) -> list[str]:
    """The bound model's family, in catalog order: its manifest's ``variants``, then the other
    models of the catalog whose ``family`` is its own.
    """
    own = binding.spec.manifest
    family = own.get("family")
    others = [
        manifest["id"]
        for manifest in model_manifests().values()
        if family and manifest.get("family") == family and manifest["id"] != binding.model
    ]
    return [*(own.get("variants") or []), *others]


def binding_facts(binding: Any) -> dict[str, Any]:
    """The model binding as a layout reads it (the ``binding`` row of the module's table)."""
    spec = binding.spec
    return {
        "model": binding.model,
        "pack": str(binding.pack),
        "config": binding.config,
        "options": binding.options,
        "task_profile": spec.task_profile,
        "data_format": spec.data_format,
        "operations": spec.operations,
        "metric": spec.metric,
        "metrics": spec.metrics,
        "analyzer": spec.analyzer,
        "failure_kinds": spec.failure_kinds,
        "supports_epochs": spec.supports_epochs,
        "family": _family(binding),
    }


def method_defaults(plan: Any) -> dict[str, Any]:
    """Each module's default method resolved for the bound model (the order
    ``resolved.default_method`` applies: the run's own choice, the site's, the model manifest's
    ``methods``, a described method's ``default_for``, the gear's, a ``module_default`` mark):
    ``{<module>: {"default": <method>, <method>: <its default params>}}``; the params are left
    out for a method no described contract declares.
    """
    resolved = {}
    levels = method_levels(plan.defaults)
    choices = getattr(plan, "choices", {})
    manifest = plan.binding.spec.manifest if plan.binding is not None else {}
    modules = levels.keys() | choices.keys() | {
        key.partition(".")[0] for key in plan.methods
    }
    for module in sorted(modules):
        name = choices.get(module, {}).get("name")
        if name is None:
            name, _ = default_method(
                module, bound_levels(manifest, module, levels.get(module) or {}), plan.methods
            )
        if not name:
            continue
        resolved[module] = {"default": name}
        if f"{module}.{name}" in plan.methods:
            selected = choices.get(module) or {"name": name}
            choice = method_choice(
                plan.defaults, module, methods=plan.methods, selected=selected,
            )
            if choice["name"] != name:
                raise ValueError(
                    f"module {module}: resolved {name!r} but method_choice returned"
                    f" {choice['name']!r}"
                )
            resolved[module][name] = choice["params"]
    return resolved


def step_defaults(plan: Any, step: LaidOut) -> dict[str, Any]:
    """The ``defaults`` a layout receives: the ``gear.yaml`` defaults of the step's gear (the
    gear document it is filed under for a step type of no gear) with the site's overrides of
    them (``Declarations.gear_defaults``), and the resolved method defaults.
    """
    declared = declarations()
    gear = step.declared.gear or declared.step_home(step.type)
    return {**declared.gear_defaults(gear, plan.defaults.get(GEARS)), METHODS: method_defaults(plan)}


def layout_state(plan: Any, step: LaidOut) -> dict[str, Any]:
    """The ``state`` of the step's decide input (the module's table), as plain JSON."""
    binding = plan.binding
    engine = {
        "model": binding.model,
        "configuration": binding.spec.configuration or None,
        "binding": binding_facts(binding),
        "round": plan.round,
        "rounds": plan.rounds,
        "part": plan.part,
        "kpi": plan.kpi,
        "scoring": plan.scoring,
        "answerer": plan.answerer,
        "settings": plan.settings,
        "slots": plan.slots,
        "sources": plan.sources,
        "steps": [{"step": name, "options": options} for name, options in plan.step_options],
        "datasets": plan.datasets,
        "snapshots": plan.snapshots,
        "defaults": step_defaults(plan, step),
        "trained": plan.trained,
        "kept": plan.kept,
        "evidence": [dict(item) for item in plan.evidence],
    }
    if set(engine) != LAYOUT_STATE:
        raise ValueError(f"The layout state differs from LAYOUT_STATE: {sorted(set(engine) ^ LAYOUT_STATE)}")
    gears = {name: plan.state.get(name) for name in sorted(plan.state_names)}
    state = {**engine, **gears}
    if not state["evidence"]:
        # the run gathered no bundle-run evidence: the member stays out of the request
        del state["evidence"]
    return _plain(state)


def run_context_document(plan: Any) -> dict[str, Any]:
    """The run's ``RunContext`` document: the members of a decide input that are the same for
    every request of the run — the bound model's id and configuration entry, the binding facts
    and the resolved method defaults — plus its ``schema``. ``None`` for a model-free run.
    """
    if plan.binding is None:
        return {}
    document = {
        "schema": ArtifactSchema.RUN_CONTEXT.value,
        "model": plan.binding.model,
        "configuration": plan.binding.spec.configuration or None,
        "binding": binding_facts(plan.binding),
        "methods": method_defaults(plan),
    }
    if plan.evidence:
        # the bundle runs the plan already did, by reference, marked evidence_only: the
        # decide requests carry them as ``{$context: "evidence"}``
        document["evidence"] = _plain([dict(item) for item in plan.evidence])
    return _plain(document)


# The ``state`` members a decide request reads from the run context instead of carrying inline.
CONTEXT_STATE = frozenset({"model", "configuration", "binding", "evidence"})


def _context_marks(state: Mapping[str, Any]) -> dict[str, Any]:
    """``state`` with every run-context member as its ``{$context: name}`` marker."""
    marked = {name: {"$context": name} if name in CONTEXT_STATE else value
              for name, value in state.items()}
    defaults = dict(marked["defaults"])
    defaults[METHODS] = {"$context": "methods"}
    marked["defaults"] = defaults
    return marked


def decide_request(plan: Any, step: LaidOut) -> dict[str, Any]:
    """The decide request of the step's layout (a ``DecideRequest``): its component, the input
    of the module's table, and ``ask: false`` — a layout answers from the gear's rule. When the
    run has a context (``plan.context_ref``) the request names it and the state's run-scoped
    members travel as ``{$context:}`` markers it resolves.
    """
    state = layout_state(plan, step)
    request = {
        "component": step.declared.layout,
        "input": {
            "schema_version": SCHEMA_VERSION,
            "step_id": step.id,
            "options": _plain(step.options),
            "state": state,
        },
        "ask": False,
    }
    reference = getattr(plan, "context_ref", None)
    if reference is not None:
        request["input"]["state"] = _context_marks(state)
        request["context"] = {"sha256": reference["sha256"]}
    return request


def _refused(step: LaidOut, problem: str) -> ValueError:
    """The error of a layout decision that broke its contract, naming the step and the component."""
    return ValueError(f"Step {step.name}: layout {step.declared.layout} {problem}")


def _schema_issue(details: Mapping[str, Any]) -> str:
    """Where a refused value breaks its schema, from a schema violation's details (``path``: the
    place in the value, ``validator``: the schema keyword it breaks); empty for any other error.
    """
    if "validator" not in details:
        return ""
    place = ".".join(str(part) for part in details.get("path") or ()) or "the value itself"
    return f" (at {place}: {details['validator']})"


def _job_failure(step: LaidOut, job: str, error: OperationFailed) -> OperationFailed:
    """``error`` of a Job the step's layout needs (``job``: what the Job is), with a message that
    names the step, the layout component and the cause: the Job's own message and, for a schema
    violation, its first issue. The error's code, category and details are the Job's.
    """
    info = error.info
    cause = f"{info.message}{_schema_issue(info.details)}"
    message = f"Step {step.name}: {job} of layout {step.declared.layout} failed: {cause}"
    return OperationFailed(replace(info, message=message))


def decided_layout(plan: Any, step: LaidOut) -> Layout:
    """The step's layout, from one ``decide`` Job of the graph being built. ``ValueError`` when
    the runner has no Jobs, when the gear asks (``pending``) and when what it returned is not a
    layout: an undeclared state name, a build entry outside the grammar. ``OperationFailed``
    naming the step when the Job fails (the gear refuses the input or the step).
    """
    operations = getattr(plan.runner, "operations", None)
    if operations is None:
        raise ValueError(
            f"Step {step.name} is laid out by a decide Job: compose the runner with an ExecutionPort"
        )
    try:
        reference = getattr(plan, "context_ref", None)
        result = operations.decisions().decide(
            decide_request(plan, step), step.id, inputs=(reference,) if reference else ()
        )
    except OperationFailed as error:
        raise _job_failure(step, "the decide Job", error) from error
    if "pending" in result:
        raise _refused(step, "returned a pending question; a layout never asks")
    names = StepNames(frozenset(step.declared.options), frozenset(plan.state_names))
    try:
        return check_layout(result["decision"], names)
    except ValueError as error:
        raise _refused(step, f"returned {error}") from None


def _prepare(plan: Any, step: LaidOut, layout: Layout) -> None:
    """Run the layout's ``prepare`` Jobs, in order; ``OperationFailed`` naming the step and the
    Job's operation when one fails.
    """
    task_profiles = (plan.binding.profile,) if plan.binding is not None else ()
    for job in layout.prepare:
        try:
            plan.runner.operations.datasets().service(
                job.operation, job.options, task_profiles
            )
        except OperationFailed as error:
            raise _job_failure(step, f"prepare Job {job.operation}", error) from error


def builder(name: str, declared: Any):
    """The ``steps.builder`` callable for step type ``name`` whose declaration (``declared``: its
    ``StepType``) names a ``layout``: ask the gear, run the ``prepare`` Jobs it asks for, store
    the state it returned, then lay out its entries. As for a declared list, a declared option
    the step left unset reads as null.
    """
    unset = dict.fromkeys(declared.options)

    def build(plan, step_id, options):
        step = LaidOut(name, declared, step_id, options)
        layout = decided_layout(plan, step)
        _prepare(plan, step, layout)
        plan.state.update(layout.state)
        entries = [entry.model_dump() for entry in layout.build]
        build_step(entries, step_id, Scope(step.name, {**unset, **options}, plan, {}))

    return build


__all__ = [
    "LaidOut",
    "binding_facts",
    "builder",
    "decide_request",
    "decided_layout",
    "layout_state",
    "method_defaults",
    "run_context_document",
    "step_defaults",
]
