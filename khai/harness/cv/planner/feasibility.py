# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Feasibility before any Job: what the loop's teacher checks answer at once.

* ``serving_bindings``: the site bindings that serve the request's task (and the models it names);
* ``task_issues``: why no binding can start the request at all;
* ``teacher_issues``: why one binding cannot be the request's teacher.

The checks on staged data are the runner's (``runner.staging``). Worker readiness (runtime, devices) is
the image's ``khai-op check``.
"""

from collections.abc import Mapping
from typing import Any

from khai.core.cv.vocab import ErrorCode
from khai.core.errors import KhaiError
from khai.harness.cv.context import CvContext
from khai.harness.cv.registries.bindings import HostBinding
from khai.harness.cv.registries.workflows import resolve_workflow

Issue = dict[str, Any]


def serving_bindings(context: CvContext, request: Mapping[str, Any]) -> list[HostBinding]:
    """The site bindings that serve the normalized request's task, limited to the ones it names
    (``model.id`` or ``model.candidates``: a binding id or a model id), in binding-id order.
    """
    model = request.get("model") or {}
    named = {model["id"]} if model.get("id") else set(_candidate_ids(model.get("candidates")))
    return [
        host
        for _, host in sorted(context.bindings.items())
        if host.binding.profile in request["task"]
        and (not named or host.id in named or host.binding.model in named)
    ]


def _candidate_ids(candidates: Any) -> list[str]:
    """The model ids of ``model.candidates``: a list, or a mapping's ``ids``."""
    if isinstance(candidates, Mapping):
        return list(candidates.get("ids") or [])
    return list(candidates or [])


def task_issues(context: CvContext, request: Mapping[str, Any]) -> list[Issue]:
    """Why no binding can start the normalized request: none serves its task, the request names its own
    checkpoint (not supported yet), or the serving bindings read different data formats.
    """
    hosts = serving_bindings(context, request)
    if not hosts:
        return [
            {
                "code": ErrorCode.UNKNOWN_MODEL,
                "path": ["model"],
                "message": f"No site binding serves {request['task'][0]}",
            }
        ]
    issues = []
    if (request.get("model") or {}).get("checkpoint"):
        issues.append(
            {
                "code": ErrorCode.NOT_IMPLEMENTED,
                "path": ["model", "checkpoint"],
                "message": "A request cannot name its own checkpoint yet; leave it out to start from "
                "the site's",
            }
        )
    formats = sorted({host.binding.format for host in hosts})
    if len(formats) > 1:
        issues.append(
            {
                "code": ErrorCode.INCOMPATIBLE_DATASET,
                "path": ["model", "candidates"],
                "message": f"The candidates read different data formats {formats}; "
                "choose candidates of one",
            }
        )
    return issues


def teacher_issues(context: CvContext, key: str, request: Mapping[str, Any]) -> list[Issue]:
    """Why site binding ``key`` cannot be the normalized request's teacher, without staging anything:
    unknown or changed since it was registered, another task, no starting checkpoint, or the request's
    workflow needs an operation the binding does not permit.
    """
    if key not in context.bindings:
        return [
            {"code": ErrorCode.UNKNOWN_MODEL, "path": ["model"], "message": f"No site binding {key}"}
        ]
    host = context.host(key)
    try:
        context.check_fresh(host)
    except KhaiError as error:
        return [{"code": error.code, "path": ["model"], "message": error.message}]
    issues = []
    if host.binding.profile not in request["task"]:
        issues.append(
            {
                "code": ErrorCode.INCOMPATIBLE_OBJECTIVE,
                "path": ["task"],
                "message": f"{key} serves {host.binding.profile}, the task is {request['task'][0]}",
            }
        )
    if host.checkpoint is None:
        issues.append(
            {
                "code": ErrorCode.INVALID_CHECKPOINT,
                "path": ["model", "candidates"],
                "message": f"Site binding {key} declares no starting checkpoint "
                "(its binding's checkpoint)",
            }
        )
    workflow = resolve_workflow(request["workflow"], context.workflows)
    if not set(workflow.operations) <= set(host.operations):
        issues.append(
            {
                "code": ErrorCode.UNSUPPORTED_OPERATION,
                "path": ["workflow"],
                "message": f"{key} does not permit every operation {workflow.id} needs",
            }
        )
    return issues
