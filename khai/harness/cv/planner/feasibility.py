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
from khai.harness.cv.registries.bindings import HostBinding, starting_checkpoint, weight_source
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
    issues += dataset_location_issues(context, request.get("data") or {})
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
    if starting_checkpoint(host) is None:
        issues.append(
            {
                "code": ErrorCode.INVALID_CHECKPOINT,
                "path": ["model", "candidates"],
                "message": f"Site binding {key} declares no starting checkpoint "
                "(its binding's checkpoint or its catalog entry's checkpoint source)",
            }
        )
    issues.extend(_source_issues(context, host, request))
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


def _source_issues(context: CvContext, host: HostBinding, request: Mapping[str, Any]) -> list[Issue]:
    """No weight source for the request's variant, or a checkpoint to download without stores."""
    overrides = (request.get("data_gear") or {}).get("config")
    try:
        weight_source(host, overrides if isinstance(overrides, Mapping) else None)
    except KhaiError as error:
        return [{"code": error.code, "path": ["model"], "message": error.message}]
    checkpoint = starting_checkpoint(host) or {}
    if "source" in checkpoint and context.stores is None:
        return [
            {
                "code": ErrorCode.MODEL_SOURCE_MISSING,
                "path": ["model"],
                "message": f"The starting checkpoint of {host.id} is downloaded from {checkpoint['source']},"
                " but the site declares no stores to download it into",
            }
        ]
    return []


def dataset_location_issues(context: CvContext, data: Mapping[str, Any]) -> list[Issue]:
    """Each dataset outside the site's data store or holding an absolute symlink (none without stores)."""
    if context.stores is None:
        return []
    issues = []
    for path, location in _locations(data, ()):
        if not context.stores.holds_dataset(location):
            code = ErrorCode.DATASET_OUTSIDE_STORES
            message = f"{location} is outside the site's data store {context.stores.data}"
        elif links := context.stores.absolute_links(location):
            code = ErrorCode.DATASET_ABSOLUTE_LINK
            message = (
                f"{location} links by absolute path ({', '.join(links[:3])}); Jobs see the"
                " data store at another path, so make these links relative to targets inside it"
            )
        else:
            continue
        issues.append({"code": code, "path": ["data", *path], "message": message})
    return issues


def _locations(entry: Any, path: tuple[str, ...]) -> list[tuple[list[str], str]]:
    """The dataset locations (strings, ``uri`` values) of a request's ``data``, with their paths."""
    if isinstance(entry, str):
        return [(list(path), entry)]
    if not isinstance(entry, Mapping):
        return []
    if "uri" in entry:
        return [([*path, "uri"], entry["uri"])]
    found: list[tuple[list[str], str]] = []
    for key, value in entry.items():
        found += _locations(value, (*path, str(key)))
    return found
