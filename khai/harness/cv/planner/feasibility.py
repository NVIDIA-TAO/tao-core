# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Feasibility before any Job: what the loop's teacher checks answer at once.

* ``serving_bindings``: the site bindings that serve the request's task (and the models it names);
* ``task_issues``: why no binding can start the request at all;
* ``teacher_issues``: why one binding cannot be the request's teacher;
* ``checkpoint_issues`` and ``request_checkpoint``: the request's own starting checkpoint
  (``model.checkpoint``), a local file, and its artifact reference, which pins it by its sha256;
* ``dataset_folder_issues``: each dataset folder a plan stages that the gateway cannot read as a dataset;
  ``dataset_issues``: those, then the data store's for the folders that are there
  (``dataset_location_issues``).

The checks on staged data are the runner's (``runner.staging``). Worker readiness (runtime, devices) is
the image's ``khai-op check``.
"""

import os
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

from khai.core.cv.schema.packs import DATASET_MANIFEST_FILE, IMAGES_DIR
from khai.core.cv.vocab import ArtifactSchema, ErrorCode, Operation
from khai.core.errors import KhaiError
from khai.harness.cv.context import CvContext
from khai.harness.cv.errors import fail
from khai.harness.cv.plan.data import staged_role
from khai.harness.cv.registries.bindings import HostBinding, starting_checkpoint, weight_source
from khai.harness.cv.registries.workflows import Workflow, resolve_workflow
from khai.harness.cv.site_files import (
    FILE_URI_PREFIX,
    file_digest,
    folder_problem,
    into_store,
    is_readable,
    local_path,
)

Issue = dict[str, Any]
CHECKPOINT_PATH = ["model", "checkpoint"]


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
    """Why no binding can start the normalized request: none serves its task, the request's own
    checkpoint cannot start it (``checkpoint_issues``), a dataset it stages cannot be read or is outside
    the data store (``dataset_issues``), or the serving bindings read different data formats.
    """
    hosts = serving_bindings(context, request)
    if not hosts:
        message, waiting = f"No site binding serves {request['task'][0]}", context.models.waiting()
        if waiting:
            listed = ", ".join(f"{name} ({reason})" for name, reason in waiting.items())
            message += f". The site also has models that cannot be used yet: {listed}"
        return [{"code": ErrorCode.UNKNOWN_MODEL, "path": ["model"], "message": message}]
    issues = checkpoint_issues((request.get("model") or {}).get("checkpoint"), hosts)
    workflow = resolve_workflow(request["workflow"], context.workflows)
    issues += dataset_issues(context, request.get("data") or {}, workflow)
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


def checkpoint_issues(location: Any, hosts: Sequence[HostBinding]) -> list[Issue]:
    """Why the request's own starting checkpoint (``model.checkpoint``; nothing when it names none) cannot
    start it: more than one model serves the request (a checkpoint is one model's), or the file cannot be
    read (``_file_issues``). The file is not checked against the model's configuration: the plan must run
    with the settings the checkpoint was trained with.
    """
    if not location:
        return []
    if len(hosts) > 1:
        message = (
            f"A checkpoint starts one model, and {len(hosts)} serve this request; name the checkpoint's"
            " model with model.id"
        )
        return [_checkpoint_issue(ErrorCode.INVALID_CHECKPOINT, message)]
    return _file_issues(location)


def request_checkpoint(request: Mapping[str, Any]) -> dict[str, str] | None:
    """The artifact reference of the request's own checkpoint (``model.checkpoint``): its ``file://`` URI,
    its sha256 and the ``model-checkpoint`` schema; None when the request names none. The digest pins the
    file: a run reads exactly those bytes (the artifact store's copy, else the file while it matches) or
    fails its checks. The first of ``_file_issues`` is raised for a file that cannot be read.
    """
    location = (request.get("model") or {}).get("checkpoint")
    if not location:
        return None
    file, issues = local_path(location), _file_issues(location)
    if issues or file is None:  # no file: a source URI, which _file_issues refuses
        fail(issues[0]["code"], issues[0]["message"])
    return {
        "uri": file.as_uri(),
        "sha256": file_digest(file),
        "schema": ArtifactSchema.CHECKPOINT.value,
    }


def _file_issues(location: str) -> list[Issue]:
    """Why a checkpoint location cannot be read: a model source's URI (not supported yet), not an absolute
    path or ``file:///`` URI, or not a nonempty file the gateway can read on its machine."""
    file = local_path(location)
    if file is None:
        message = (
            "A request's checkpoint can only be a local file for now (an absolute path or a file:/// URI),"
            f" not {location}; leave it out to start from the site's"
        )
        return [_checkpoint_issue(ErrorCode.NOT_IMPLEMENTED, message)]
    if not file.is_absolute():
        message = f"The checkpoint {location} is not an absolute path or a file:/// URI"
        return [_checkpoint_issue(ErrorCode.INVALID_CHECKPOINT, message)]
    if not is_readable(file):
        message = f"The checkpoint {file} is not a nonempty file the gateway can read on its machine"
        return [_checkpoint_issue(ErrorCode.INVALID_CHECKPOINT, message)]
    return []


def _checkpoint_issue(code: ErrorCode, message: str) -> Issue:
    return {"code": code, "path": list(CHECKPOINT_PATH), "message": message}


def teacher_issues(context: CvContext, key: str, request: Mapping[str, Any]) -> list[Issue]:
    """Why site binding ``key`` cannot be the normalized request's teacher, without staging anything:
    unknown, not ready yet or changed since it was registered, another task, no starting checkpoint, or the
    request's workflow needs an operation the binding does not permit.
    """
    if key not in context.bindings:
        code, message = context.models.missing(key)
        return [{"code": code, "path": ["model"], "message": message}]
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
                "message": f"Binding {key} has no starting checkpoint: its catalog entry declares no"
                " checkpoint source",
            }
        )
    issues.extend(_source_issues(context, host, request))
    workflow = resolve_workflow(request["workflow"], context.workflows)
    needed, able = set(workflow.operations), set(host.operations)
    if any(step["step"] == Operation.MINE for step in workflow.steps()):  # it is not among the ``operations``
        needed.add(Operation.MINE.value)
        able |= {Operation.MINE.value} & set(host.binding.spec.manifest["operations"])
    if missing := sorted(needed - able):
        issues.append(
            {
                "code": ErrorCode.UNSUPPORTED_OPERATION,
                "path": ["workflow"],
                "message": f"{key} does not permit every operation {workflow.id} needs: it has no"
                f" {', '.join(missing)}",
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


def dataset_issues(context: CvContext, data: Mapping[str, Any], workflow: Workflow) -> list[Issue]:
    """The issues of a request's datasets (``data``, read by ``workflow``): each folder it stages that the
    gateway cannot read as a dataset (``dataset_folder_issues``), then the data store's
    (``dataset_location_issues``) for the other locations, so no command brings into the store a folder
    that is not there."""
    folders = dataset_folder_issues(data, workflow)
    unreadable = {tuple(issue["path"][1:]) for issue in folders}
    return folders + dataset_location_issues(context, data, unreadable)


def dataset_folder_issues(data: Mapping[str, Any], workflow: Workflow | None = None) -> list[Issue]:
    """Each dataset folder of ``data`` (a request's or a session's datasets by role) that a plan stages
    and the gateway cannot read, so the plan is refused before anything runs: not there, not a folder or
    not readable (``dataset_not_found``). Each issue names the role, the folder and the cause. What the
    folder holds is staging's check (``runner.staging``), as before.

    With ``workflow``, only the roles a Data Gear session of it stages are checked
    (``plan.data.staged_role``); every role without. An ``if_present`` role is left out (staging leaves it
    out when it is not there), and so is a location the gateway cannot look at: a relative path or a URI
    of another scheme than ``file://``. The gateway sees the dataset folders whichever way a worker gets
    them (mounted or transferred), so a folder it cannot read cannot be staged either."""
    issues = []
    for role, entry in data.items():
        if workflow is not None and not staged_role(workflow, role, entry):
            continue
        if isinstance(entry, Mapping) and entry.get("if_present"):
            continue
        for path, location in _locations(entry, (role,)):
            folder = _local_folder(location)
            problem = None if folder is None else _folder_problem(role, folder)
            if problem is not None:
                issues.append(
                    {"code": ErrorCode.DATASET_NOT_FOUND, "path": ["data", *path], "message": problem}
                )
    return issues


def dataset_folder_readable(role: str, location: str) -> bool:
    """Whether ``location`` (a path or a ``file://`` URI) names a folder the gateway can read now, the
    check ``dataset_folder_issues`` makes; False for a location the gateway cannot look at."""
    folder = _local_folder(location)
    return folder is not None and _folder_problem(role, folder) is None


def dataset_folder_facts(data: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """What each local dataset folder of ``data`` holds, by its location's path (``proxy``,
    ``mining_pool/real``): its ``source`` (``path``), ``location``, ``samples`` (the rows of its
    ``annotations.jsonl``), ``images`` (the files below ``images/``) and ``bytes`` (theirs and the
    manifest's). A folder the gateway cannot read, or a location it cannot look at, is left out."""
    facts = {}
    for role, entry in data.items():
        for path, location in _locations(entry, (role,)):
            folder = _local_folder(location)
            if folder is None or _folder_problem(role, folder) is not None:
                continue
            key = "/".join(part for part in path if part != "uri")
            facts[key] = {"source": "path", "location": str(folder), **_folder_contents(folder)}
    return facts


def _folder_contents(folder: Path) -> dict[str, int]:
    """The sample rows, image files and bytes of a dataset folder (0 for what it does not have)."""
    manifest, samples, images, size = folder / DATASET_MANIFEST_FILE, 0, 0, 0
    try:
        with manifest.open("rb") as rows:
            for block in iter(lambda: rows.read(1 << 20), b""):
                samples += block.count(b"\n")
                size += len(block)
    except OSError:
        pass
    for root, _, files in os.walk(folder / IMAGES_DIR):
        for name in files:
            try:
                size += os.stat(os.path.join(root, name)).st_size
            except OSError:
                continue
            images += 1
    return {"samples": samples, "images": images, "bytes": size}


def _local_folder(location: str) -> Path | None:
    """The absolute path a dataset location names (a path or a ``file://`` URI); None for a relative path
    or a URI of another scheme."""
    path = location.removeprefix(FILE_URI_PREFIX)
    if "://" in path or not Path(path).is_absolute():
        return None
    return Path(path)


def _folder_problem(role: str, folder: Path) -> str | None:
    """Why the gateway cannot read ``folder``, the ``role`` dataset; None when it is a folder it can
    list."""
    cause = folder_problem(folder)
    if cause is None:
        return None
    layout = f"{DATASET_MANIFEST_FILE} and {IMAGES_DIR}/"
    return f"The {role} dataset folder {folder} {cause}. Give the folder that holds the {role} {layout}"


def dataset_location_issues(
    context: CvContext, data: Mapping[str, Any], left_out: Collection[tuple[str, ...]] = ()
) -> list[Issue]:
    """Each dataset outside the site's data store or holding an absolute symlink (none without stores).
    A dataset outside the store says how to bring it in (``into_store``): the commands, in the message
    and as ``commands``, and the path to use then, ``suggested_location``. The locations at the paths of
    ``left_out`` (within ``data``: the folders ``dataset_folder_issues`` found unreadable) are not
    checked."""
    if context.stores is None:
        return []
    store = context.stores.data
    locations = [(path, location) for path, location in _locations(data, ()) if tuple(path) not in left_out]
    outside = [location for _, location in locations if not context.stores.holds_dataset(location)]
    moves = into_store(outside, store)
    issues = []
    for path, location in locations:
        if not context.stores.holds_dataset(location):
            code = ErrorCode.DATASET_OUTSIDE_STORES
            message = (
                f"{location} is outside the site's data store {store}: the gear containers see only the"
                " data store"
            )
            move = moves.get(location)
            if move is not None:
                issues.append(
                    {
                        "code": code,
                        "path": ["data", *path],
                        "message": f"{message}. {move}",
                        "commands": list(move.commands),
                        "suggested_location": move.location,
                    }
                )
                continue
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
