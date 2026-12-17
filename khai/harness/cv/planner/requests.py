# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate a CV request (``khai.cv.request.v1``, the TaskSpec payload) against the contract, its
workflow and the task profiles. Metadata only: it never touches GPUs or data.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from khai.core.cv.defaults import method_params
from khai.core.cv.request import normalize
from khai.core.cv.schema.request import Request
from khai.core.cv.vocab import ErrorCode
from khai.core.errors import KhaiError
from khai.core.validation import validate_json
from khai.harness.cv.context import ENDPOINT_PARAMS, CvContext
from khai.harness.cv.registries.tasks import TaskRegistry
from khai.harness.cv.registries.workflows import resolve_workflow

Issue = dict[str, Any]


def validate_request(request: Mapping[str, Any], context: CvContext) -> dict[str, Any]:
    """``{valid, workflow, issues, request}``: the normalized request (``None`` when it does not
    normalize; each KPI objective of a known metric gets its ``direction``, and a method that names one
    of the gateway's inference endpoints by its ``base_url`` that endpoint's key variable and, without a
    ``model``, its model: ``_check_endpoints_filling_keys``) and every issue found: the
    schema (each invalid field, all at once), the workflow, missing dataset roles, the settings and the
    task profiles. ``workflow`` is absent when the request stops at the schema or the workflow. An
    objective may already carry the ``direction`` a completed request has; it must match its metric's.
    """
    request, given_directions = _without_directions(request)
    try:
        request = normalize(request)
    except ValueError as error:
        problems = Request.problems(request, "request") or [str(error)]
        return {
            "valid": False,
            "issues": [{"code": ErrorCode.SCHEMA, "message": problem} for problem in problems],
            "request": None,
        }
    try:
        workflow = resolve_workflow(request["workflow"], context.workflows)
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
                "code": ErrorCode.MISSING_DATASETS,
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
                    "message": f"data.{role}: if_present is only allowed for an optional role",
                }
            )
    issues += workflow.settings_issues(request[workflow.id], [workflow.id])
    issues += _task_profile_issues(request, context.tasks)
    issues += _direction_issues(request, given_directions)
    issues += _check_endpoints_filling_keys(request, context)
    return {"valid": not issues, "workflow": workflow.id, "issues": issues, "request": request}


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


def _task_profile_issues(request: Mapping[str, Any], tasks: TaskRegistry) -> list[Issue]:
    """Every task is a known profile, scoring options match each profile's options schema, and each
    KPI objective is valid; fills each objective's direction from its task profile (see
    ``_check_kpi_filling_directions``).
    """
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
        + _method_issues(request)
        + _check_kpi_filling_directions(request, tasks)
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


def _method_issues(request: Mapping[str, Any]) -> list[Issue]:
    """Each method the request chooses is one khai.core knows, its params valid over its defaults
    (``khai.core.cv.defaults.method_params``)."""
    issues = []
    for module, spec in (request.get("methods") or {}).items():
        try:
            method_params(module, spec["name"], spec.get("params"))
        except ValueError as error:
            issues.append(
                {"code": ErrorCode.UNKNOWN_METHOD, "path": ["methods", module], "message": str(error)}
            )
    return issues


def _check_endpoints_filling_keys(request: Mapping[str, Any], context: CvContext) -> list[Issue]:
    """A gateway plan inherits the DEFT profile. Standalone legacy callers may supply a site endpoint."""
    endpoints = context.endpoints
    if not endpoints:
        return []
    issues = []
    for module, spec in (request.get("methods") or {}).items():
        given = spec.get("params") or {}
        params = {**context.defaults["methods"].get(module, {}).get(spec["name"], {}), **given}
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


def _bounds_text(bounds: Sequence[float | None] | None) -> str:
    """A metric's bounds as the user reads them, ``[0, 1]``; an open end is ``none``."""
    low, high = bounds or (None, None)
    return "[" + ", ".join("none" if end is None else f"{end:g}" for end in (low, high)) + "]"


def _check_kpi_filling_directions(request: Mapping[str, Any], tasks: TaskRegistry) -> list[Issue]:
    """Each KPI objective names a metric of one of the request's tasks, with a target inside the
    metric bounds. Sets each valid objective's ``direction`` (in ``request``) from the task profile.
    """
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
        declared = tasks.metric(objective["task"], objective["metric"])
        if declared is None:
            known = ", ".join(
                f"{m['id']} {_bounds_text(m.get('bounds'))}"
                for m in tasks.describe(objective["task"])["metrics"]
            )
            issues.append(
                {
                    "code": ErrorCode.INVALID_KPI,
                    "path": path,
                    "message": f"{objective['task']} has no metric {objective['metric']}; "
                    f"its metrics (with bounds) are {known}",
                }
            )
            continue
        objective["direction"] = declared["direction"]
        low, high = declared.get("bounds") or (None, None)
        target = objective.get("target")
        if target is not None and (
            (low is not None and target < low) or (high is not None and target > high)
        ):
            issues.append(
                {
                    "code": ErrorCode.INVALID_KPI,
                    "path": path,
                    "message": f"Target {target} is outside {objective['metric']} bounds "
                    f"{_bounds_text(declared.get('bounds'))}",
                }
            )
    return issues
