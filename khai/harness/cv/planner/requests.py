# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate a CV request (``khai.cv.request.v1``, the TaskSpec payload) against the contract, its
workflow and the task profiles. Metadata only: it never touches GPUs or data.
"""

from collections.abc import Mapping
from typing import Any

from khai.core.cv.defaults import method_params
from khai.core.cv.request import normalize
from khai.core.cv.vocab import ErrorCode, Role
from khai.core.errors import KhaiError
from khai.core.validation import validate_json
from khai.harness.cv.context import ENDPOINT_PARAMS, CvContext
from khai.harness.cv.registries.tasks import TaskRegistry
from khai.harness.cv.registries.workflows import resolve_workflow

Issue = dict[str, Any]


def validate_request(request: Mapping[str, Any], context: CvContext) -> dict[str, Any]:
    """``{valid, workflow, issues, request}``: the normalized request (``None`` when it does not
    normalize; each KPI objective of a known metric gets its ``direction``) and every issue found: the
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
        workflow = resolve_workflow(request["workflow"], context.workflows)
    except KhaiError as error:
        return {
            "valid": False,
            "issues": [{"code": error.code, "message": error.message}],
            "request": request,
        }
    issues = []
    missing = set(workflow.dataset_roles) - set(request["data"]) - {Role.BENCHMARK}
    if missing:
        issues.append(
            {
                "code": ErrorCode.MISSING_DATASETS,
                "message": f"Workflow {workflow.id} requires {sorted(missing)}",
            }
        )
    issues += workflow.settings_issues(request[workflow.id], [workflow.id])
    issues += _task_profile_issues(request, context.tasks)
    issues += _direction_issues(request, given_directions)
    issues += _endpoint_issues(request, context)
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


def _endpoint_issues(request: Mapping[str, Any], context: CvContext) -> list[Issue]:
    """With the gateway's own LLM endpoint (``CvContext.llm_endpoint``), each method the request
    chooses that calls one (its params name an endpoint, ``ENDPOINT_PARAMS``) leaves that endpoint's
    ``base_url`` and ``api_key_env`` as they are: the gateway gives a Job its key only for that base URL
    (``GearSite.credentials``), so the request chooses the method's model there, nothing else."""
    endpoint = context.llm_endpoint
    if endpoint is None:
        return []
    issues = []
    for module, spec in (request.get("methods") or {}).items():
        given = spec.get("params") or {}
        params = {**context.defaults["methods"].get(module, {}).get(spec["name"], {}), **given}
        if not set(ENDPOINT_PARAMS) <= set(params):
            continue
        for name in ("base_url", "api_key_env"):
            if name in given and str(given[name]).rstrip("/") != endpoint[name].rstrip("/"):
                issues.append(
                    {
                        "code": ErrorCode.INVALID_ARGUMENTS,
                        "path": ["methods", module, "params", name],
                        "message": f"{module}.{spec['name']} asks the gateway's model endpoint"
                        f" ({endpoint['base_url']}, key {endpoint['api_key_env']}): leave {name} out and"
                        " choose a model that endpoint serves with params.model",
                    }
                )
    return issues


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
            known = [m["id"] for m in tasks.describe(objective["task"])["metrics"]]
            issues.append(
                {
                    "code": ErrorCode.INVALID_KPI,
                    "path": path,
                    "message": f"{objective['task']} has no metric {objective['metric']}; "
                    f"use one of {known}",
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
                    "message": f"Target {target} is outside {objective['metric']} bounds {[low, high]}",
                }
            )
    return issues
