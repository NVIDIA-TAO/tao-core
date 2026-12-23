# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate a CV request (``khai.cv.request.v1``, the TaskSpec payload) against the contract, its
workflow and the task profiles. Metadata only: it never touches GPUs or data.
"""

import json
from collections.abc import Mapping, Sequence
from typing import Any

from khai.core.cv.config.paths import (
    config_override_issues,
    epochs_issues,
    space_issues,
)
from khai.core.cv.kinds import SLOT_KINDS, STAGEABLE_INPUTS, kind_accepted
from khai.core.cv.request import normalize
from khai.core.cv.vocab import ErrorCode, Measurement, Operation, Precision, Slot
from khai.core.cv.workflows.declarations import declarations
from khai.core.cv.workflows.steps import step_gives, step_needs, step_type
from khai.core.cv.workflows.validate import resolve
from khai.core.errors import KhaiError
from khai.core.validation import validate_json
from khai.harness.cv.context import ENDPOINT_PARAMS, CvContext
from khai.harness.cv.gears import Teachers
from khai.harness.cv.methods import effective_methods
from khai.harness.cv.offers import Offers
from khai.harness.cv.offers.offers import _WORKFLOW_SECTIONS, _step_names
from khai.harness.cv.registries.bindings import starting_checkpoint
from khai.harness.cv.registries.tasks import TaskRegistry
from khai.harness.cv.registries.workflows import Workflow, resolve_workflow, unoffered_reason

Issue = dict[str, Any]


def validate_request(request: Mapping[str, Any], context: CvContext) -> dict[str, Any]:
    """``{valid, workflow, issues, request}``: the normalized request (``None`` when it does not
    normalize; each KPI objective of a known metric gets its ``direction``, and a method that names one
    of the gateway's inference endpoints by its ``base_url`` that endpoint's key variable and, without a
    ``model``, its model: ``_check_endpoints_filling_keys``) and every issue found: the
    schema, the workflow, missing dataset roles, the settings and the task profiles. ``workflow`` is
    absent when the request stops at the schema or the workflow. An objective may already carry the
    ``direction`` a completed request has; it must match its metric's.
    """
    request, given_directions = _without_directions(request)
    try:
        request = normalize(request)
    except ValueError as error:
        return {
            "valid": False,
            "issues": [{"code": ErrorCode.SCHEMA, "message": str(error)}],
            "request": None,
        }
    try:
        workflow = resolve_workflow(
            request["workflow"], context.workflows, given=request.get("inputs") or {}
        )
        if request.get("workflow_version") is not None:
            workflow.check_version(request["workflow_version"])
    except KhaiError as error:
        return {
            "valid": False,
            "issues": [{"code": error.code, "message": error.message}],
            "request": request,
        }
    issues = []
    missing = set(workflow.required_roles) - set(request["data"])
    if missing:
        issues.append(
            {
                "code": ErrorCode.DATASET_REQUIRED,
                "message": f"Workflow {workflow.id} requires {sorted(missing)}",
            }
        )
    for role, dataset in request["data"].items():
        if (
            isinstance(dataset, Mapping)
            and dataset.get("if_present")
            and role not in workflow.optional_roles
        ):
            issues.append(
                {
                    "code": ErrorCode.SCHEMA,
                    "path": ["data", role],
                    "message": f"data.{role}: if_present is only allowed for an optional role",
                }
            )
    issues += _input_issues(request.get("inputs") or {}, workflow)
    if not request.get("model") and _needs_model(workflow):
        issues.append(
            {
                "code": ErrorCode.MODEL_REQUIRED,
                "message": (
                    f"Workflow {workflow.id} runs model-bound operations; "
                    "the request names no model"
                ),
            }
        )
    issues += workflow.settings_issues(request[workflow.id], [workflow.id])
    issues += _bound_model_issues(workflow, request, context)
    offers = context.planning_offers()
    staged = set(request["data"]).intersection((*workflow.dataset_roles, *workflow.optional_roles))
    issues += _unoffered_step_issues(workflow, offers, staged)
    issues += _scorer_bundle_issues(request, workflow, offers)
    issues += _override_issues(request, workflow, offers, context)
    issues += _capability_issues(workflow, offers)
    notes = []
    issues += _task_profile_issues(request, context.tasks, offers, notes)
    issues += _direction_issues(request, given_directions)
    issues += _check_endpoints_filling_keys(request, context)
    precision_issues, precision_notes = _precision_resolution(request, workflow, context)
    notes += precision_notes
    issues += precision_issues
    try:
        choices = effective_methods(context, request.get("methods"), _bound_host(request, context))
        if choices or "methods" in request:
            request["methods"] = choices
    except KhaiError as error:
        issues.append({"code": error.code, "path": ["methods"], "message": error.message})
    return {
        "valid": not issues,
        "workflow": workflow.id,
        "issues": issues,
        "request": request,
        "notes": notes,
    }


def _precision_resolution(
    request: Any, workflow: Workflow, context: CvContext
) -> tuple[list[Issue], list[str]]:
    """How the plan reaches ``deployment.precision``. The export carries the precision its checkpoint
    holds (``_export_precision``). A mismatch is reached by the one effective method that accepts
    exports and declares the conversion (``capabilities.methods`` ``converts``: from, to and the
    params that turn it on): its params are set and the ``precision_resolution`` note says so.
    Values the request gives are kept: a request param that contradicts the conversion's makes the
    mismatch a ``precision_unreachable`` refusal at that param, as is a mismatch no method converts
    (a quantized deployment needs a step that sets the precision). A ``precision`` option on a step
    that does not set the precision (``_step_precision``) is a check the operation makes against
    the export's own precision: one the export cannot carry is refused at planning, never at run.
    """
    host = _bound_host(request, context)
    produced = _export_precision(request, workflow, host)
    unholdable = _step_precision(request, workflow, produced)
    if unholdable is not None:
        return [unholdable], []
    wanted = (request.get("deployment") or {}).get("precision")
    if wanted is None or produced is None or produced == wanted:
        return [], []
    model = ((request.get("model") or {}).get("candidates") or ["the bound model"])[0]
    mismatch = (
        f"The export carries {produced} ({model} exports at the precision its checkpoint holds), "
        f"the deployment asks for {wanted}"
    )
    try:
        converters = _converters(request, context, host, produced, wanted)
    except KhaiError:
        return [], []  # invalid method choices: refused with their own issue
    if len(converters) != 1:
        return [{
            "code": ErrorCode.PRECISION_UNREACHABLE,
            "path": ["deployment", "precision"],
            "message": f"{mismatch}; no single method converts it: add a step that sets the precision",
        }], []
    module, name, params = converters[0]
    given = ((request.get("methods") or {}).get(module) or {}).get("params") or {}
    for key, value in params.items():
        if key in given and given[key] != value:
            return [{
                "code": ErrorCode.PRECISION_UNREACHABLE,
                "path": ["methods", module, "params", key],
                "message": f"{mismatch}, and {module}.{name} {key} is set to {given[key]!r}",
            }], []
    missing = {key: value for key, value in params.items() if key not in given}
    if not missing:
        return [], []  # the request already asks for the conversion
    choice = request.setdefault("methods", {}).setdefault(module, {"name": name})
    choice.setdefault("params", {}).update(missing)
    settings = ", ".join(f"{key} = {json.dumps(value)}" for key, value in missing.items())
    return [], [
        f"precision_resolution: {model} exports {produced}; "
        f"{module}.{name} converts it to {wanted} ({settings})"
    ]


def _converters(
    request: Any, context: CvContext, host: Any, produced: str, wanted: str
) -> list[tuple[str, str, dict[str, Any]]]:
    """``(module, method, params)`` of each effective method that accepts an export and declares a
    conversion from ``produced`` to ``wanted``."""
    offers = context.planning_offers()
    contracts = offers.methods() if offers is not None else {}
    found = []
    for module, choice in effective_methods(context, request.get("methods"), host).items():
        entry = contracts.get(f"{module}.{choice['name']}") or {}
        if not kind_accepted(SLOT_KINDS["exported"], (entry.get("accepts") or {}).get("kind")):
            continue
        for conversion in entry.get("converts") or ():
            if (conversion.get("from"), conversion.get("to")) == (produced, wanted):
                found.append((module, choice["name"], dict(conversion.get("params") or {})))
    return found


def _export_precision(request: Any, workflow: Workflow, host: Any) -> str | None:
    """The precision the workflow's exported checkpoint carries: the one a step that sets the
    precision (``StepType.sets_precision``) names in its ``precision`` option; ``None`` — the run
    decides — when such a step leaves it to the run (the fit ladder's rungs), several products
    could export, or no step gives an export (a slot of the ``exported`` kind; a staged export's own
    precision then constrains compile at run time); else the starting checkpoint's stated
    precision, fp32 when it states none.
    """
    kinds = declarations().slot_kinds()
    steps = workflow.steps()
    if not any(kinds.get(slot) == SLOT_KINDS["exported"] for step in steps for slot in step_gives(step)):
        return None
    setting = [step for step in steps if step_type(step["step"]).sets_precision]
    if setting:
        if len(setting) != 1 or step_type(setting[0]["step"]).sets_precision != "option":
            return None
        return resolve(setting[0].get("precision"), request.get(workflow.id) or {}, workflow.settings)
    checkpoint = starting_checkpoint(host) if host is not None else None
    if not checkpoint:
        return Precision.FP32.value
    return (
        checkpoint.get("precision")
        or (checkpoint.get("quantization") or {}).get("precision")
        or Precision.FP32.value
    )


def _step_precision(request: Any, workflow: Workflow, produced: str | None) -> Issue | None:
    """The ``precision_unreachable`` issue for a ``precision`` option on a step that does not set
    the precision (no ``sets_precision``): the option is a constraint the operation verifies
    against the export's own precision — the export carries what its checkpoint holds, so a value
    that differs from ``produced`` can never hold and the request is refused at planning instead
    of failing the step at run time. ``None`` when no option contradicts (or the run decides the
    precision, ``produced`` unknown)."""
    if produced is None:
        return None
    inputs = request.get(workflow.id) or {}
    for index, step in enumerate(workflow.steps()):
        declared = step_type(step["step"])
        if declared.sets_precision is not None or "precision" not in declared.options:
            continue
        required = resolve(step.get("precision"), inputs, workflow.settings)
        if required is not None and required != produced:
            return {
                "code": ErrorCode.PRECISION_UNREACHABLE,
                "path": [workflow.id, "steps", index, "precision"],
                "message": (
                    f"Step {step['step']} asks the export to carry {required}, but it carries "
                    f"{produced} (the option checks the export's own precision, it does not convert)"
                ),
            }
    return None


_ENGINE_OWNED = {
    Slot.CHECKPOINT.value,
    Slot.START.value,
    Slot.EVALUATION.value,
    Slot.ACCEPTED.value,
}


def _input_issues(inputs: Mapping[str, Any], workflow: Workflow) -> list[Issue]:
    """The issues of a request's ``inputs`` — artifacts staged into named slots before the first
    step: a slot the engine itself fills (``input_slot_engine_owned``), one no step of the
    resolved workflow needs (``input_slot_unused``), or an artifact whose kind is not the
    site's kind for that slot (``input_kind_mismatch``).
    """
    needed = {slot for step in workflow.steps() for slot in step_needs(step)}
    kinds = declarations().slot_kinds()
    issues = []
    for name, artifact in sorted(inputs.items()):
        if name in _ENGINE_OWNED:
            issues.append(
                {
                    "code": ErrorCode.INPUT_SLOT_ENGINE_OWNED,
                    "slot": name,
                    "message": f"input {name!r}: the engine fills this slot",
                }
            )
        elif name not in needed:
            issues.append(
                {
                    "code": ErrorCode.INPUT_SLOT_UNUSED,
                    "slot": name,
                    "message": f"input {name!r}: no step of workflow {workflow.id} needs this slot",
                }
            )
        else:
            expected = kinds.get(name)
            if expected is not None and not kind_accepted(artifact.get("kind"), expected):
                issues.append(
                    {
                        "code": ErrorCode.INPUT_KIND_MISMATCH,
                        "slot": name,
                        "message": (
                            f"input {name!r}: kind {artifact.get('kind')!r} is not "
                            f"the slot's kind {expected!r}"
                        ),
                    }
                )
            elif artifact.get("kind") not in STAGEABLE_INPUTS:
                issues.append(
                    {
                        "code": ErrorCode.INPUT_KIND_NOT_STAGEABLE,
                        "slot": name,
                        "message": (
                            f"input {name!r}: the runner stages only kinds "
                            f"{sorted(STAGEABLE_INPUTS)}"
                        ),
                        "details": {"stageable": sorted(STAGEABLE_INPUTS)},
                    }
                )
    return issues


def _needs_model(workflow: Workflow) -> bool:
    """The workflow spends a model-pack operation: one a described component runs bound to the
    model (``bound: model|binding`` in its ``components.yaml``, ``Declarations.bound_operations``
    — e.g. ``train``/``evaluate``/``export``, but not the deploy image's ``compile``/``measure``).
    A ``{$binding: ...}`` request field resolves to null without a binding and is not a use of
    the model.
    """
    return bool(set(workflow.operations) & declarations().bound_operations())


def _bound_host(request: Any, context: CvContext) -> Any:
    """The host the plan binds first for the request (``Teachers.first``: the named binding or the
    selected teacher); ``None`` when none binds (its issue is reported by the request's own
    checks, not here)."""
    try:
        key = Teachers(context).first(request)
        return context.host(key)
    except (KhaiError, KeyError, TypeError):
        return None


def _without_directions(request: Mapping[str, Any]) -> tuple[Any, dict[int, Any]]:
    """``request`` without its KPI objectives' ``direction`` (derived from the metric, not an input
    of the CV request contract), and the directions given, by objective index."""
    objectives = (request.get("kpi") or {}).get("objectives") if isinstance(request, Mapping) else None
    if not isinstance(objectives, list) or not any(
        isinstance(objective, Mapping) and "direction" in objective for objective in objectives
    ):
        return request, {}
    given = {
        index: objective["direction"]
        for index, objective in enumerate(objectives)
        if isinstance(objective, Mapping) and "direction" in objective
    }
    stripped = [
        {key: value for key, value in objective.items() if key != "direction"}
        if isinstance(objective, Mapping)
        else objective
        for objective in objectives
    ]
    return {**request, "kpi": {**request["kpi"], "objectives": stripped}}, given


def _direction_issues(request: Mapping[str, Any], given: Mapping[int, Any]) -> list[Issue]:
    """A given objective ``direction`` that differs from its metric's."""
    objectives = (request.get("kpi") or {}).get("objectives", [])
    return [
        {
            "code": ErrorCode.INVALID_KPI,
            "path": ["kpi", "objectives", index, "direction"],
            "message": f"{objectives[index]['metric']} is {objectives[index]['direction']}d, "
            f"not {direction}d",
        }
        for index, direction in given.items()
        if index < len(objectives) and objectives[index].get("direction") not in (None, direction)
    ]


def _scorer_bundle_issues(
    request: Mapping[str, Any], workflow: Workflow, offers: Offers | None
) -> list[Issue]:
    """A plan with an ``evaluate_predictions`` step needs a published scorer bundle for each of its
    tasks (``no_scorer``); nothing when the site has no describe store.
    """
    if offers is None or not offers.documents:
        return []
    if not _scores_predictions(workflow.config):
        return []
    scorers = offers.scorers()
    return [
        {
            "code": ErrorCode.NO_SCORER,
            "path": ["task"],
            "message": f"evaluate_predictions scores {task} with the task's published scorer "
            "bundle, which no described image publishes",
        }
        for task in request.get("task") or []
        if not (scorers.get(task) or {}).get("bundle")
    ]


def _override_issues(
    request: Mapping[str, Any], workflow: Workflow, offers: Offers | None, context: CvContext
) -> list[Issue]:
    """A step's ``overrides`` name only pack slots the bound model's stack publishes
    (``capabilities.slots``, joined over the images that offer the model); ``unknown_slot``
    otherwise. The bundle each entry names is checked when the plan is written
    (``code_bundle_not_approved``) and nothing is checked when the site has no describe store.
    """
    if offers is None or not offers.documents:
        return []
    entries = [
        entry
        for section in _WORKFLOW_SECTIONS
        for entry in workflow.config.get(section) or []
        if isinstance(entry.get("overrides"), Mapping) and entry["overrides"]
    ]
    if not entries:
        return []
    host = _bound_host(request, context)
    if host is None:
        return []
    slots = offers.slots(host.binding.model)
    return [
        {
            "code": ErrorCode.UNKNOWN_SLOT,
            "path": [entry["step"], "overrides", slot],
            "message": f"overrides.{slot}: the bound model {host.binding.model}'s stack "
            f"publishes no such pack slot",
        }
        for entry in entries
        for slot in entry["overrides"]
        if slot not in slots
    ]


def _scores_predictions(workflow: Mapping[str, Any]) -> bool:
    """Whether the workflow scores predictions: it uses the engine's ``evaluate_predictions`` step
    type, or a declared step type whose build entries ask for the ``evaluate_predictions``
    capability (``of: task``) — an ``engine_eval`` step.
    """
    names = set(_step_names(workflow))
    if Operation.EVALUATE_PREDICTIONS.value in names:
        return True
    types = declarations().step_types()
    return any(
        entry.get("capability") == Operation.EVALUATE_PREDICTIONS.value
        for name in names
        for entry in (types.get(name) or ({}, {}))[1].get("build") or ()
    )


def _unoffered_step_issues(workflow: Workflow, offers: Offers | None, staged: set[str]) -> list[Issue]:
    """The workflow's step types that are not offered — declared by no image, spending an
    operation no configured image offers, or calling a declared component whose operation its
    image does not offer (``Offers.unoffered`` of ``CvContext.planning_offers``, which first
    fetches the describe documents the store lacks); nothing when the site has no describe
    store. ``undescribed_image`` when a configured image still has no document.
    """
    if offers is None:
        return []
    lacking = offers.unoffered(workflow.config, staged)
    if not lacking:
        return []
    return [
        {
            "code": ErrorCode.NO_IMAGE_FOR_OPERATION,
            "message": unoffered_reason(workflow.id, lacking),
        }
    ]


def _bound_model_issues(
    workflow: Workflow, request: Mapping[str, Any], context: CvContext
) -> list[Issue]:
    """The model-settings issues of a request against the bound model's published configuration:
    the workflow's ``epochs`` setting must name and satisfy the manifest's ``epochs_path`` field,
    a ``space`` setting narrows the model's tunable domains only, and the request's
    ``settings.config`` overrides resolve leaf by leaf (``config_path_unknown``,
    ``config_value_invalid``, ``hpo_field_not_tunable``, ``hpo_domain_widened``).
    """
    host = _bound_host(request, context)
    if host is None:
        return []
    spec = host.binding.spec
    manifest, configuration = spec.manifest or {}, spec.configuration or {}
    schema = configuration.get("schema") or {}
    settings = request.get(workflow.id) or {}
    issues: list[Issue] = []
    epochs = settings.get("epochs")
    if epochs is not None:
        issues += [
            {**issue, "path": [workflow.id, "epochs"]}
            for issue in epochs_issues(epochs, manifest, schema)
        ]
    space = settings.get("space")
    if space is not None:
        issues += [
            {**issue, "path": [workflow.id, "space"]}
            for issue in space_issues(space, configuration)
        ]
    overrides = (request.get("settings") or {}).get("config")
    if isinstance(overrides, Mapping) and overrides:
        issues += [
            {**issue, "path": ["settings", *issue["path"]]}
            for issue in config_override_issues(schema, overrides, legacy=configuration.get("legacy"))
        ]
    return issues


def _capability_issues(workflow: Workflow, offers: Offers | None) -> list[Issue]:
    """``capability_not_offered`` for every declared ``build`` entry naming a capability no
    configured image provides (``Offers.unprovided_capabilities``); a capability a ``layout``
    decision returns is refused when the list is laid out.
    """
    if offers is None:
        return []
    lacking = offers.unprovided_capabilities(workflow.config)
    if not lacking:
        return []
    detail = ", ".join(f"{name} ({capability})" for name, capability in sorted(lacking.items()))
    return [
        {
            "code": ErrorCode.CAPABILITY_NOT_OFFERED,
            "message": f"Workflow {workflow.id} needs the capabilities of {detail}, "
            "which no configured image provides",
        }
    ]


def _task_profile_issues(
    request: Mapping[str, Any],
    tasks: TaskRegistry,
    offers: Offers | None = None,
    notes: list[str] | None = None,
) -> list[Issue]:
    """Every task is a known profile, scoring options match each profile's options schema, and each
    KPI objective is valid; fills each objective's direction from its metric's published definition
    (see ``_check_kpi_filling_directions``). ``offers`` joins the described images' published tasks
    and metrics — ``task_digest_conflict`` / ``metric_digest_conflict`` when two images publish one
    id under different digests.
    """
    published_metrics = offers.metrics() if offers is not None and offers.documents else {}
    scorers = offers.scorers() if offers is not None and offers.documents else None
    if offers is not None and offers.documents:
        offers.tasks()  # join now: a task_digest_conflict refuses planning at the first read
    issues = [
        {
            "code": ErrorCode.UNKNOWN_TASK,
            "path": ["task"],
            "message": f"Unknown task profile {task}; the CV catalog lists the known ones",
        }
        for task in request["task"]
        if task not in tasks.ids()
    ]
    return (
        issues
        + _scoring_issues(request, tasks)
        + _check_kpi_filling_directions(request, tasks, published_metrics, scorers, notes)
    )


def _scoring_issues(request: Mapping[str, Any], tasks: TaskRegistry) -> list[Issue]:
    """Each scoring entry names one of the request's tasks and matches its options schema."""
    issues = []
    for task, options in (request.get("scoring") or {}).items():
        if task not in request["task"]:
            issues.append(
                {
                    "code": ErrorCode.INVALID_SCORING,
                    "path": ["scoring", task],
                    "message": f"{task} is not one of the request's tasks",
                }
            )
        elif task in tasks.ids():
            try:
                validate_json(options, tasks.describe(task)["options_schema"])
            except ValueError as error:
                issues.append(
                    {"code": ErrorCode.INVALID_SCORING, "path": ["scoring", task], "message": str(error)}
                )
    return issues


def _check_endpoints_filling_keys(request: Mapping[str, Any], context: CvContext) -> list[Issue]:
    """A gateway plan inherits the DEFT profile (``context.vlm_endpoint``): a method that calls an
    endpoint may only override it with that profile's own values. Standalone legacy callers may
    still choose one of the site's endpoints (``context.endpoints``)."""
    endpoints = context.endpoints
    if not endpoints:
        return []
    issues = []
    for module, spec in (request.get("methods") or {}).items():
        given = spec.get("params") or {}
        params = {**context._method_params(module, spec["name"]), **given}
        if not set(ENDPOINT_PARAMS) <= set(params):
            continue
        path = ["methods", module, "params"]
        if context.vlm_endpoint is not None:
            endpoint = context.vlm_endpoint
            for key in ENDPOINT_PARAMS:
                if key not in given:
                    continue
                matches = given[key] == endpoint[key]
                if key == "base_url":
                    matches = str(given[key]).rstrip("/") == endpoint[key].rstrip("/")
                if not matches:
                    issues.append({
                        "code": ErrorCode.INVALID_ARGUMENTS,
                        "path": path + [key],
                        "message": (
                            "Astra uses the configured DEFT profile. Use /model in the CLI "
                            "to change deft vlm, then omit this override."
                        ),
                    })
            continue
        endpoint = context.endpoint(given["base_url"]) if "base_url" in given else endpoints[0]
        if endpoint is None:
            issues.append(
                {
                    "code": ErrorCode.INVALID_ARGUMENTS,
                    "path": path + ["base_url"],
                    "message": f"The VLM check failed: unknown inference endpoint {given['base_url']}. The"
                    f" gateway's endpoints are {_endpoint_names(context)}: choose one of them, or run"
                    " onboarding again to set this endpoint and its key",
                }
            )
        elif "api_key_env" in given and given["api_key_env"] != endpoint["api_key_env"]:
            issues.append(
                {
                    "code": ErrorCode.INVALID_ARGUMENTS,
                    "path": path + ["api_key_env"],
                    "message": f"{module}.{spec['name']} asks {endpoint['base_url']}, whose key the gateway"
                    f" holds in {endpoint['api_key_env']}: leave api_key_env out, the key follows the"
                    " endpoint (base_url)",
                }
            )
        elif "base_url" in given:
            spec["params"] = {"model": endpoint["model"], **given, "api_key_env": endpoint["api_key_env"]}
    return issues


def _endpoint_names(context: CvContext) -> str:
    """The gateway's endpoints in words, each with its model, for the user to choose from."""
    names = []
    if context.vlm_endpoint is not None:
        vlm = context.vlm_endpoint
        names.append(f"{vlm['base_url']} (the gap analysis' VLM endpoint, model {vlm['model']})")
    if context.llm_endpoint is not None:
        llm = context.llm_endpoint
        names.append(f"{llm['base_url']} (KHAI's chat model endpoint, model {llm['model']})")
    return " and ".join(names)


def _metric_of(
    entry: Mapping[str, Any], tasks: TaskRegistry, published: Mapping[str, Any]
) -> tuple[dict[str, Any] | None, bool]:
    """``(definition, is_task_metric)`` for a KPI objective: its task profile's own definition
    first, then a metric the described images publish (``offers.metrics()`` — a deployment metric
    a ``task: system`` objective names); ``(None, False)`` when neither knows it.
    """
    task, metric = entry.get("task"), entry.get("metric")
    declared = tasks.metric(task, metric) if task and task in tasks.ids() else None
    if declared is not None:
        return declared, True
    published_entry = (published.get(metric) or {}).get("definition")
    return (published_entry, False) if published_entry is not None else (None, False)


def _bounds_text(bounds: Sequence[float | None] | None) -> str:
    """A metric's bounds as the user reads them, ``[0, 1]``; an open end is ``none``."""
    low, high = bounds or (None, None)
    return "[" + ", ".join("none" if end is None else f"{end:g}" for end in (low, high)) + "]"


def _check_kpi_filling_directions(
    request: Mapping[str, Any],
    tasks: TaskRegistry,
    published_metrics: Mapping[str, Any] | None = None,
    scorers: Mapping[str, Any] | None = None,
    notes: list[str] | None = None,
) -> list[Issue]:
    """Each KPI objective names a metric of one of the request's tasks or one the described images
    publish (``unknown_metric`` otherwise), with a target inside the metric bounds. Sets each
    valid objective's ``direction`` (in ``request``) from the definition — a given direction that
    contradicts it is refused by ``_direction_issues``. A target on a task's own metric needs a
    described image that registers the task's scorer (``no_scorer``, checked once the site has
    describe documents — ``scorers`` is ``None`` without them); a published (deployment) metric is
    measured, not scored.
    """
    published_metrics = published_metrics or {}
    has_scorers = scorers is not None
    scorers = scorers or {}
    issues = []
    for index, objective in enumerate((request.get("kpi") or {}).get("objectives", [])):
        path = ["kpi", "objectives", index]
        if objective["task"] not in request["task"]:
            issues.append(
                {
                    "code": ErrorCode.INVALID_KPI,
                    "path": path,
                    "message": f"{objective['task']} is not one of the request's tasks",
                }
            )
            continue
        if objective["task"] not in tasks.ids():
            continue
        declared, task_metric = _metric_of(objective, tasks, published_metrics)
        if declared is None:
            task_metrics = tasks.describe(objective["task"])["metrics"]
            known = ", ".join(
                f"{m['id']} {_bounds_text(m.get('bounds'))}" for m in task_metrics
            )
            published = sorted(
                set(published_metrics) - {m["id"] for m in task_metrics}
            )
            issues.append(
                {
                    "code": ErrorCode.UNKNOWN_METRIC,
                    "path": path,
                    "message": f"{objective['task']} has no metric {objective['metric']} and no "
                    f"described image publishes it; its metrics (with bounds) are {known}"
                    + (f"; the described images also publish {published}" if published else ""),
                }
            )
            continue
        if task_metric and has_scorers and objective["task"] not in scorers:
            issues.append(
                {
                    "code": ErrorCode.NO_SCORER,
                    "path": path,
                    "message": f"{objective['metric']} is a metric of {objective['task']}, "
                    "which no described image registers a scorer for",
                }
            )
        objective["direction"] = declared["direction"]
        low, high = declared.get("bounds") or (None, None)
        target = objective.get("target")
        if (
            target is not None
            and declared.get("unit") == "fraction"
            and isinstance(target, (int, float))
            and target > 1
            and target <= 100
        ):
            objective["target"] = target / 100
            if notes is not None:
                notes.append(
                    f"kpi.objectives[{index}].target = {objective['target']} "
                    f"(percent of {objective['metric']})"
                )
            target = objective["target"]
        if target is not None and (
            (low is not None and target < low) or (high is not None and target > high)
        ):
            issues.append(
                {
                    "code": ErrorCode.KPI_OUT_OF_BOUNDS,
                    "path": path,
                    "message": f"Target {target} is outside {objective['metric']} bounds "
                    f"{_bounds_text(declared.get('bounds'))}",
                }
            )
    issues += _guard_issues(request, published_metrics)
    return issues


def _guard_issues(request: Mapping[str, Any], published: Mapping[str, Any]) -> list[Issue]:
    """Each KPI guard's metric is one of the system's ``Measurement`` names or one the described
    images publish (``unknown_metric`` naming them, never substituted), and a bound the
    definition declares must hold it (``kpi_out_of_bounds``)."""
    issues = []
    known = {m.value for m in Measurement} | set(published)
    for index, guard in enumerate((request.get("kpi") or {}).get("guards", [])):
        path = ["kpi", "guards", index]
        metric = guard.get("metric")
        if metric not in known:
            issues.append(
                {
                    "code": ErrorCode.UNKNOWN_METRIC,
                    "path": path,
                    "message": f"no metric {metric}; the guard metrics are {sorted(known)}",
                }
            )
            continue
        definition = (published.get(metric) or {}).get("definition") or {}
        low, high = definition.get("bounds") or (None, None)
        for field in ("max", "min"):
            value = guard.get(field)
            if value is not None and (
                (low is not None and value < low) or (high is not None and value > high)
            ):
                issues.append(
                    {
                        "code": ErrorCode.KPI_OUT_OF_BOUNDS,
                        "path": path + [field],
                        "message": f"Guard {field} {value} is outside {metric} bounds {[low, high]}",
                    }
                )
    return issues
