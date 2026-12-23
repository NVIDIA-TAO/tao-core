# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The deterministic request rules the plan compiler enforces before a TaskSpec can become a plan
(Intake's request validation, never the prompt's).

Hard rules refuse with their own ``ErrorCode`` (``data_path_issues``, ``overlap_issues``,
``kpi_issues``, ``resource_issues``, ``model_task_issues``); the first issue's
code is the refusal's and ``details.issues`` lists them all, so one call reports every contradiction.
Soft rules fill ``missing_fields``: the required values a request (and the defaults) did not give, so
the agent can ask for all of them in one reply; plan creation refuses while any is open. ``warnings``
carries what needs no refusal (``time_limit_below_estimate``), and ``remote_notes`` which dataset
locations only the worker preflight can check. The provided / inferred / defaulted field
classification of a completed task lives in ``task_provenance``.
"""

import json
import os
import posixpath
import re
from collections import deque
from collections.abc import Mapping, MutableMapping
from pathlib import Path, PurePosixPath
from typing import Any

from khai.core.cv.vocab import ComponentKind, ErrorCode, Measurement, Part, Role, Slot
from khai.core.cv.workflows.declarations import declarations
from khai.core.cv.workflows.steps import (
    step_gives,
    step_needs,
    step_roles,
    step_type,
)
from khai.core.cv.workflows.steps import (
    steps as catalog_steps,
)
from khai.core.errors import KhaiError
from khai.harness.cv.methods import effective_methods
from khai.harness.cv.registries.workflows import load_workflow

_SYSTEM_METRICS = {m.value for m in Measurement}
# Issue codes a refusal surfaces as its own ``ErrorCode`` (not folded into ``invalid_task``).
REFUSAL_CODES = {
    ErrorCode.DATASET_INVALID_LAYOUT.value,
    ErrorCode.DATASET_NOT_FOUND.value,
    ErrorCode.DATASET_UNREADABLE.value,
    ErrorCode.DATA_OVERLAP.value,
    ErrorCode.INVALID_REQUEST.value,
    ErrorCode.KPI_OUT_OF_BOUNDS.value,
    ErrorCode.MODEL_TASK_MISMATCH.value,
    ErrorCode.PRECISION_UNREACHABLE.value,
    ErrorCode.RESOURCES_UNAVAILABLE.value,
    ErrorCode.UNKNOWN_METRIC.value,
}

MANIFEST = "annotations.jsonl"
MAX_EXAMPLES = 5
# The method the data image's ``pas.native`` implements and the only one that selects PAS rows.
PAS_METHOD = "deterministic_v2"
_SYSTEM_TASK = "system"
# ``budget.gpu_hours`` and the loop's rounds when neither the request nor the task defaults give one.
PLANNER_DEFAULT_GPU_HOURS = 2.0
PLANNER_DEFAULT_ROUNDS = 1


def planner_gpu_hours(context: Any) -> float | None:
    """The planner's default ``budget.gpu_hours`` (``planner.budget`` of the CV defaults), or None
    when the configured value is unusable."""
    planner = context.defaults.get("planner", {}) if isinstance(context.defaults, Mapping) else {}
    hours = (planner.get("budget") or {}).get("gpu_hours", PLANNER_DEFAULT_GPU_HOURS)
    if isinstance(hours, (int, float)) and not isinstance(hours, bool) and hours > 0:
        return hours
    return None
# Fallback per-step-type seconds when no timing history or steps.yaml ``typical_seconds`` exists
# (gpu-1205 / qa-1205 ``timing.json`` evidence under ``_review/``).
TYPICAL_SECONDS = {
    "benchmark": 300,
    "checkpoint-measurer": 300,
    "deployment-checker": 300,
    "evaluator": 300,
    "exporter": 300,
    "gap-analyzer": 180,
    "kpi-checker": 30,
    "miner": 240,
    "profiler": 120,
    "scorer": 120,
    "teacher": 900,
    "trainer": 900,
}
FALLBACK_STEP_SECONDS = 300
# Keys naming a resource ask anywhere in a TaskSpec, and preference keys naming a node/GPU type.
_COUNT_KEYS = ("num_gpus", "gpus", "nodes", "workers")
_TYPE_KEYS = ("node", "instance", "gpu", "device", "worker", "host")


def role_entries(task: Mapping[str, Any]) -> list[tuple[str, str]]:
    """``(role_path, uri)`` for every dataset entry of the request (a pool split by source included)."""
    entries = []
    for role, dataset in (task.get("data") or {}).items():
        if isinstance(dataset, str):
            entries.append((role, dataset))
        elif isinstance(dataset, Mapping):
            if isinstance(dataset.get("uri"), str):
                entries.append((role, dataset["uri"]))
            else:
                for source, entry in dataset.items():
                    if isinstance(entry, str):
                        entries.append((f"{role}.{source}", entry))
                    elif isinstance(entry, Mapping) and isinstance(entry.get("uri"), str):
                        entries.append((f"{role}.{source}", entry["uri"]))
    return entries


def is_remote(uri: str) -> bool:
    """A location only the worker resolves (a scheme URI or a store-relative key): the host path
    check covers bare absolute paths only."""
    return "://" in uri or not uri.startswith("/")


def data_path_issues(
    task: Mapping[str, Any], host_check: bool = False
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Each host-visible data role's path must exist, be a readable directory and hold its manifest
    (``dataset_not_found`` / ``dataset_unreadable`` / ``dataset_invalid_layout``, naming the role,
    the path and the cause). Host checking runs only when the site's execution is real
    (``host_check``): remote URIs — and every URI on a scripted backend — skip it (``remote``
    notes; the worker preflight still checks)."""
    issues: list[dict[str, Any]] = []
    remote: list[dict[str, Any]] = []
    for role, uri in role_entries(task):
        if not host_check or is_remote(uri):
            remote.append({"role": role, "uri": uri, "checked": "worker_preflight"})
            continue
        path = Path(uri)
        if not path.exists():
            issues.append(
                _issue(
                    ErrorCode.DATASET_NOT_FOUND,
                    role,
                    f"data/{role}: no dataset at {uri}: the path does not exist",
                )
            )
        elif not path.is_dir() or not os.access(path, os.R_OK):
            issues.append(
                _issue(
                    ErrorCode.DATASET_UNREADABLE,
                    role,
                    f"data/{role}: dataset at {uri} is not a readable directory",
                )
            )
        elif not (path / MANIFEST).is_file():
            issues.append(
                _issue(
                    ErrorCode.DATASET_INVALID_LAYOUT,
                    role,
                    f"data/{role}: dataset at {uri} has no {MANIFEST} manifest",
                )
            )
    return issues, remote


def overlap_issues(task: Mapping[str, Any], host_check: bool = False) -> list[dict[str, Any]]:
    """Two roles must not share a folder or samples: ``data_overlap`` naming each role pair with an
    equal or nested location, or the count and up to ``MAX_EXAMPLES`` of the shared samples when
    both manifests read (a sample counts once, whatever keys it shares). Unreadable manifests —
    and all of them when the host does not check paths — defer to the
    worker's ``check_disjoint``."""
    issues = []
    locations = [(role, _data_path(uri)) for role, uri in role_entries(task)]
    for index, (left, first) in enumerate(locations):
        for right, second in locations[index + 1 :]:
            if first == second:
                issues.append(
                    _issue(
                        ErrorCode.DATA_OVERLAP,
                        left,
                        f"data: {left} and {right} overlap: both use {first}; "
                        "give each role its own dataset",
                    )
                )
            elif PurePosixPath(first).is_relative_to(second):
                issues.append(
                    _issue(
                        ErrorCode.DATA_OVERLAP,
                        left,
                        f"data: {left} and {right} overlap: {first} is inside {second}; "
                        "give each role its own dataset",
                    )
                )
            elif PurePosixPath(second).is_relative_to(first):
                issues.append(
                    _issue(
                        ErrorCode.DATA_OVERLAP,
                        right,
                        f"data: {left} and {right} overlap: {second} is inside {first}; "
                        "give each role its own dataset",
                    )
                )
    manifests = {}
    for role, uri in role_entries(task):
        if not host_check or is_remote(uri):
            continue
        path = Path(uri) / MANIFEST
        if path.is_file():
            try:
                manifests[role.split(".")[0]] = _manifest_rows(path)
            except (OSError, ValueError):
                continue  # unreadable: the worker's check_disjoint is the guard
    benchmark = manifests.get(Role.BENCHMARK.value)
    if benchmark:
        for role, rows in manifests.items():
            if role == Role.BENCHMARK.value:
                continue
            keys = {key for _, row_keys in rows for key in row_keys}
            shared = sorted(label for label, row_keys in benchmark if row_keys & keys)
            if shared:
                issues.append(
                    _issue(
                        ErrorCode.DATA_OVERLAP,
                        role,
                        f"data: the benchmark and {role} roles overlap — {len(shared)} shared "
                        f"sample(s): {', '.join(shared[:MAX_EXAMPLES])}",
                    )
                )
    return issues


def _data_path(uri: str) -> str:
    """A dataset location for the overlap check: a ``file://`` prefix stripped, the path normalized."""
    path = uri.removeprefix("file://")
    scheme, separator, rest = path.partition("://")
    return (
        f"{scheme}{separator}{posixpath.normpath(rest)}" if separator else posixpath.normpath(path)
    )


_SAMPLE_KEYS = ("sample_id", "id", "file_name", "filename", "image", "sha256", "digest")


def _manifest_rows(path: Path) -> list[tuple[str, set[str]]]:
    """A manifest's rows as ``(label, keys)``: the comparable identities of each row (sample ids,
    file names and image digests), its label the first of them in ``_SAMPLE_KEYS`` order, so a
    sample counts once however many keys it shares."""
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if not isinstance(row, Mapping):
            continue
        values = [
            value
            for key in _SAMPLE_KEYS
            if isinstance((value := row.get(key)), str) and value
        ]
        if values:
            rows.append((values[0], set(values)))
    return rows


def pas_method_issues(
    task: Mapping[str, Any], context: Any, host_check: bool = False
) -> list[dict[str, Any]]:
    """A pool or proxy manifest of PAS rows — ``dataset``, ``query_type``, ``caption`` and attribute
    ids in its first row, the same fields the data image's ``pas.native.applies`` checks — selects
    only under ``mining.deterministic_v2`` (the neighbour selector refuses them): refuse the draft
    whose resolved mining method is another one, naming it and the ``methods.mining`` fix. Remote
    or unreadable manifests defer to the worker's own guard; a request the method cannot resolve
    for reports it elsewhere."""
    if not host_check:
        return []
    pas_roles = []
    for role, uri in role_entries(task):
        if role.split(".")[0] in {Role.MINING_POOL.value, Role.PROXY.value} and not is_remote(uri):
            path = Path(uri) / MANIFEST
            try:
                if path.is_file() and _first_row_is_pas(path):
                    pas_roles.append(role)
            except (OSError, ValueError):
                continue  # unreadable: the worker's own PAS guard decides
    if not pas_roles:
        return []
    name = _resolved_mining(task, context)
    if name is None or name == PAS_METHOD:
        return []
    return [
        _issue(
            ErrorCode.INVALID_REQUEST,
            "methods.mining",
            f"data/{pas_roles[0]}: PAS rows select only under the deterministic_v2 mining method;"
            f" the request resolves mining to {name!r} — set methods.mining to deterministic_v2",
        )
    ]


def _first_row_is_pas(path: Path) -> bool:
    """``pas.native.applies``'s predicate on the manifest's first row."""
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if not isinstance(row, Mapping):
            return False
        return all(key in row for key in ("dataset", "query_type", "caption")) and (
            "image_attr_values" in row or "text_attr_values" in row
        )
    return False


def _resolved_mining(task: Mapping[str, Any], context: Any) -> str | None:
    """The mining method the request resolves for its bound model; ``None`` when it cannot be
    resolved here (the issue naming the reason is reported by the method resolution itself)."""
    model = task.get("model") or {}
    model_id = model.get("id")
    host = (
        context.host(model_id)
        if isinstance(model_id, str) and model_id in context.bindings
        else None
    )
    try:
        choices = effective_methods(context, task.get("methods"), host)
    except KhaiError:
        return None
    return (choices.get("mining") or {}).get("name")


def kpi_issues(task: Mapping[str, Any], context: Any, applied: list[str]) -> list[dict[str, Any]]:
    """Every KPI metric must be one its task profile publishes (``unknown_metric``, no substitution)
    and each threshold inside the definition's ``bounds`` (``kpi_out_of_bounds``). A fraction-unit
    metric's target written as a percentage is normalised (≤ 100%), never silently substituted."""
    kpi = task.get("kpi") or {}
    entries = [("objectives", e) for e in kpi.get("objectives") or []]
    entries += [("guards", e) for e in kpi.get("guards") or []]
    published = _published_metrics(context)
    issues = []
    for group, entry in entries:
        if not isinstance(entry, Mapping) or not isinstance(entry.get("metric"), str):
            continue
        metric = entry["metric"]
        task_id = entry.get("task") or _first(task.get("task"))
        definition = _metric_definition(context, task_id, metric, published)
        if definition is None:
            valid = sorted(_task_metrics(context, task_id, published))
            issues.append(
                _issue(
                    ErrorCode.UNKNOWN_METRIC,
                    f"kpi/{group}/metric",
                    f"kpi/{group}: unknown metric {metric}: {task_id} publishes "
                    f"{', '.join(valid) or 'none'}",
                )
            )
            continue
        bounds = definition.get("bounds")
        unit = definition.get("unit")
        for field in ("target", "max", "min"):
            value = entry.get(field)
            if not isinstance(value, (int, float)):
                continue
            if unit == "fraction" and value > 1:
                if value > 100:
                    issues.append(
                        _issue(
                            ErrorCode.KPI_OUT_OF_BOUNDS,
                            f"kpi/{group}/{field}",
                            f"kpi/{group}: {metric} {field} {value}% is out of bounds "
                            f"{bounds or [0, 1]}",
                        )
                    )
                else:
                    entry[field] = value / 100
                    applied.append(
                        f"kpi.{group}.{field} = {entry[field]} (percent of {metric})"
                    )
                continue
            bounded = (
                isinstance(bounds, list)
                and len(bounds) == 2
                and all(isinstance(bound, (int, float)) for bound in bounds)
            )
            if bounded and not bounds[0] <= value <= bounds[1]:
                issues.append(
                    _issue(
                        ErrorCode.KPI_OUT_OF_BOUNDS,
                        f"kpi/{group}/{field}",
                        f"kpi/{group}: {metric} {field} {value} is out of bounds {bounds}",
                    )
                )
    return issues


def _published_metrics(context: Any) -> Mapping[str, Any]:
    """The metric definitions the site's described images publish (``Offers.metrics()``); none when
    the site has no describe documents."""
    offers = context.planning_offers()
    return offers.metrics() if offers is not None else {}


def _metric_definition(
    context: Any, task_id: Any, metric: str, published: Mapping[str, Any]
) -> Mapping[str, Any] | None:
    """The definition planning gives ``metric``: the task profile's own first, then one the
    described images publish (``None``: unknown); the ``system`` task's metrics are the published
    ``Measurement`` names plus the site's published metrics."""
    if not isinstance(task_id, str):
        return None
    if task_id == _SYSTEM_TASK:
        if metric in _SYSTEM_METRICS:
            return {"id": metric}
    else:
        try:
            declared = context.tasks.metric(task_id, metric)
        except KhaiError:
            declared = None  # unknown task profile
        if declared is not None:
            return declared
    entry = published.get(metric)
    return entry["definition"] if entry is not None else None


def _task_metrics(context: Any, task_id: Any, published: Mapping[str, Any]) -> list[str]:
    if task_id == _SYSTEM_TASK:
        known = sorted(_SYSTEM_METRICS)
    else:
        try:
            known = [m["id"] for m in context.tasks.describe(task_id)["metrics"]]
        except KhaiError:
            known = []  # unknown task profile
    return known + sorted(set(published) - set(known))


def model_task_issues(task: Mapping[str, Any], context: Any) -> list[dict[str, Any]]:
    """The named model must serve the request's task (``model_task_mismatch``)."""
    model = task.get("model") or {}
    model_id = model.get("id")
    candidates = model.get("candidates")
    ids = [model_id] if isinstance(model_id, str) else []
    if isinstance(candidates, Mapping):
        ids += [i for i in candidates.get("ids") or [] if isinstance(i, str)]
    elif isinstance(candidates, list):
        ids += [i for i in candidates if isinstance(i, str)]
    wanted = set(task.get("task") if isinstance(task.get("task"), list) else [task.get("task")])
    issues = []
    for key in ids:
        if key not in context.bindings:
            continue  # unknown_model is reported by the binding resolution
        served = context.host(key).binding.profile
        profiles = {served} if isinstance(served, str) else set(served or [])
        if wanted - {None} and not (profiles & wanted):
            issues.append(
                _issue(
                    ErrorCode.MODEL_TASK_MISMATCH,
                    "model",
                    f"model {key} serves {sorted(profiles)}, not the task {sorted(wanted)}",
                )
            )
    return issues


def resource_issues(task: Mapping[str, Any], resources: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """The plan must fit the site's execution: ``resources`` holds ``workers``
    (``{gpus, gpu_model}`` each), ``max_gpus_per_instance`` and ``one_machine_per_plan``. An ask for
    more GPUs or several nodes, or a node/GPU type no worker has, refuses ``resources_unavailable``."""
    if not resources:
        return []
    maximum = resources.get("max_gpus_per_instance")
    issues = []
    asks = [
        (f"{block}.{path}", count)
        for block in ("preferences", "resources", "target")
        for path, count in _asks(task.get(block) or {})
    ]
    for path, count in asks:
        if isinstance(maximum, int) and maximum >= 0 and count > maximum:
            issues.append(
                _issue(
                    ErrorCode.RESOURCES_UNAVAILABLE,
                    path,
                    f"{path}: {count} GPUs exceeds the site's maximum of {maximum} "
                    f"GPU(s) per instance (one machine per plan)",
                )
            )
    kinds = sorted(
        {
            str(w.get("gpu_model"))
            for w in resources.get("workers") or []
            if w.get("gpu_model")
        }
        | {str(w.get("id")) for w in resources.get("workers") or [] if w.get("id")}
    )
    if kinds:
        for path, name in _type_asks(task):
            if not any(_matches(name, kind) for kind in kinds):
                issues.append(
                    _issue(
                        ErrorCode.RESOURCES_UNAVAILABLE,
                        path,
                        f"{path}: no configured worker provides {name}; available: "
                        f"{', '.join(kinds)}",
                    )
                )
    device = (task.get("deployment") or {}).get("device")
    if isinstance(device, str) and device.strip():
        kind = str((task.get("target") or {}).get("kind") or "local")
        models = sorted(
            {
                str(w.get("gpu_model"))
                for w in resources.get("workers") or []
                if w.get("gpu_model")
            }
        )
        if kind == "local":
            # the registered workers' GPU models; a generic device ("local GPU", "GPU") asks
            # for any worker, never a refusal — resolve_worker_device rewrites it to the
            # workers' model; unknown facts skip the check with a warning
            if (
                models
                and not generic_device(device)
                and not any(_matches(device, model) for model in models)
            ):
                issues.append(
                    _issue(
                        ErrorCode.RESOURCES_UNAVAILABLE,
                        "deployment.device",
                        f"deployment.device: no worker GPU matches '{device}'; available: "
                        f"{', '.join(models)}",
                    )
                )
        else:
            profiles = sorted(resources.get("hardware_profiles") or [])
            if profiles and not any(_matches(device, profile) for profile in profiles):
                issues.append(
                    _issue(
                        ErrorCode.RESOURCES_UNAVAILABLE,
                        "deployment.device",
                        f"deployment.device: no published hardware profile matches '{device}'; "
                        f"available: {', '.join(profiles)}",
                    )
                )
    return issues


def resource_warnings(
    task: Mapping[str, Any], resources: Mapping[str, Any] | None
) -> list[dict[str, Any]]:
    """``gpu_facts_unknown`` when the request names a device or GPU ask the resource facts cannot
    check (no worker reported an inventory, no image published a hardware profile): the draft warns
    rather than refusing on facts it does not have."""
    if not resources:
        return []
    device = (task.get("deployment") or {}).get("device")
    named = bool(_type_asks(task)) or (isinstance(device, str) and bool(device.strip()))
    counts = [
        count
        for block in ("preferences", "resources", "target", "deployment")
        for _, count in _asks(task.get(block) or {})
    ]
    if not named and not counts:
        return []
    kind = str((task.get("target") or {}).get("kind") or "local")
    if kind == "local":
        known = any(
            worker.get("gpu_model") for worker in resources.get("workers") or []
        ) and (not counts or resources.get("max_gpus_per_instance") is not None)
    else:
        known = bool(resources.get("hardware_profiles"))
    if known:
        return []
    return [
        {
            "code": "gpu_facts_unknown",
            "message": "no worker GPU inventory is known yet, so the requested device/GPU "
            "resources could not be checked",
        }
    ]


def _matches(asked: str, kind: str) -> bool:
    """A worker kind answers an asked node/GPU name (its own words may wrap it)."""
    return kind.lower() in asked.lower() or asked.lower() in kind.lower()


# Words that name no particular device: "local GPU", "GPU", "a node", "cuda" all mean "any
# registered worker" (the site's GPU workers are all CUDA). A device built only of them
# resolves to the workers' GPU model.
_GENERIC_DEVICE_WORDS = frozenset(
    "a an the any some local gpu gpus cuda machine node nodes host server worker workers "
    "device system on of".split()
)


def generic_device(device: Any) -> bool:
    """Whether ``device`` names no particular GPU: missing, empty, or built only of generic
    words ("local GPU", "GPU", "the local node") — the ask is "any registered worker"."""
    if not isinstance(device, str):
        return True
    tokens = re.findall(r"[a-z0-9]+", device.lower())
    return not tokens or all(token in _GENERIC_DEVICE_WORDS for token in tokens)


def resolve_worker_device(task: Mapping[str, Any], resources: Mapping[str, Any] | None) -> str | None:
    """A generic ``deployment.device`` on a ``local`` target means "any registered worker":
    resolve it to the workers' GPU model (the first sorted model when several differ) and
    return the ``applied`` line that records the resolution for the draft's ``defaulted``.
    ``None`` when nothing resolves: a named device, a non-local target, no deployment block,
    or unknown GPU facts (no worker model reported — the draft warns instead)."""
    if not resources:
        return None
    kind = str((task.get("target") or {}).get("kind") or "local")
    if kind != "local":
        return None
    deployment = task.get("deployment")
    if not isinstance(deployment, MutableMapping):
        return None
    device = deployment.get("device")
    if not generic_device(device):
        return None
    models = sorted(
        {
            str(worker.get("gpu_model"))
            for worker in resources.get("workers") or []
            if worker.get("gpu_model")
        }
    )
    if not models:
        return None
    deployment["device"] = models[0]
    return f"deployment.device = {models[0]} (resolved from the registered workers)"


def _asks(value: Any, path: str = "") -> list[tuple[str, int]]:
    """``(path, count)`` of every GPU/node-count ask in the request tree."""
    found = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            where = f"{path}.{key}" if path else str(key)
            if isinstance(item, int) and not isinstance(item, bool) and key in _COUNT_KEYS:
                found.append((where, item))
            else:
                found += _asks(item, where)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found += _asks(item, f"{path}[{index}]")
    return found


def _type_asks(task: Mapping[str, Any]) -> list[tuple[str, str]]:
    """``(path, name)`` of every node/GPU-type the request names in its placement fields."""
    found = []
    for block in ("preferences", "resources"):
        for key, item in (task.get(block) or {}).items():
            if isinstance(item, str) and any(word in key for word in _TYPE_KEYS):
                found.append((f"{block}.{key}", item))
    target = task.get("target") or {}
    if isinstance(target, Mapping) and isinstance(target.get("host"), str):
        found.append(("target.host", target["host"]))
    return found


def ask_user(
    missing: Any, issues: Any, suggestion: Any = None
) -> str | None:
    """One reply the requester sends the user when a task draft needs answers: every ``missing``
    field with what to give for it, every ``issue`` with the fields it affects, and a
    ``suggestion``'s data-free composition when the refusal carries one. Deterministic —
    the intake may rephrase it, but keeps every item and asks nothing else. ``None`` when all
    are empty."""
    lines = [
        f"- {entry['field']}: {entry.get('detail') or 'a value'}"
        for entry in missing or ()
        if isinstance(entry, Mapping) and entry.get("field")
    ]
    lines += [
        f"- {issue.get('message')}"
        + (f" (fields: {', '.join(str(p) for p in issue['path'])})" if issue.get("path") else "")
        for issue in issues or ()
        if isinstance(issue, Mapping)
    ]
    if isinstance(suggestion, Mapping) and suggestion.get("steps"):
        lines.append(
            "- suggestion: without data the plan can still run "
            + " -> ".join(suggestion["steps"])
            + ' — resubmit with the ready workflow value in this refusal\'s "suggestion"'
        )
    if not lines:
        return None
    return "Before I can draft the plan, I still need from you:\n" + "\n".join(lines)


def data_free_workflow(task: Mapping[str, Any], workflow: Any) -> dict[str, Any] | None:
    """A ready ``workflow`` value that reaches the refused workflow's outputs without data, for a
    ``dataset_required`` refusal on a request with no data; ``None`` when the catalog cannot.

    The output the request asked for is what the refused workflow produces: its terminal slot
    kinds (given but never consumed) and the operations of its sink steps (they give nothing —
    their product is the report). The suggestion is the shortest chain of catalog steps the
    bound model's checkpoint feeds — ``checkpoint``/``start`` and any staged ``inputs`` — whose
    gives reach those kinds and whose steps cover those operations, every step reading no
    dataset role. Breadth-first over the catalog in name order makes the chain deterministic.
    """
    steps = workflow.steps()
    kinds = declarations().slot_kinds()
    produced = {kinds.get(slot) for step in steps for slot in step_gives(step)}
    consumed = {kinds.get(slot) for step in steps for slot in step_needs(step)}
    goal_kinds = produced - consumed - {None}
    goal_ops = {
        step_type(step["step"]).operation for step in steps if not step_gives(step)
    } - {None}
    if not goal_kinds and not goal_ops:
        return None
    start = frozenset(
        {Slot.CHECKPOINT.value, Slot.START.value, *(task.get("inputs") or {})}
    )
    chain = data_free_chain(start, goal_kinds, goal_ops)
    if chain is None:
        return None
    config = {
        "id": "data_free",
        "version": 1,
        "title": "Data-free composition",
        "description": "Reach the refused workflow's outputs without data.",
        "baseline": chain,
        "round": [],
        "rounds": 0,
    }
    if any(
        spec.type == "deployment"
        for entry in chain
        for spec in step_type(entry["step"]).options.values()
    ):
        # the run's deployment fills a deployment-typed option or setting
        config["settings"] = {"deployment": {"$type": "deployment"}}
    try:
        load_workflow(config)  # the suggestion must load as a custom workflow
    except ValueError:
        return None
    return {"workflow": config, "steps": [entry["step"] for entry in chain]}


_MAX_SUGGESTION_STEPS = 8


def data_free_chain(
    start: frozenset, goal_kinds: set, goal_ops: set
) -> list[dict[str, Any]] | None:
    """The shortest data-free baseline reaching ``goal_kinds``/``goal_ops`` from ``start`` (slot
    names), or ``None``: breadth-first over the step catalog, each step type once, in name order."""
    kinds = declarations().slot_kinds()
    frontier: deque[tuple[frozenset, frozenset, list[dict[str, Any]]]] = deque(
        [(start, frozenset(), [])]
    )
    visited = {(start, frozenset())}
    while frontier:
        slots, ops, chain = frontier.popleft()
        have = {kinds.get(slot) for slot in slots}
        if goal_kinds <= have and goal_ops <= ops:
            return chain
        if len(chain) >= _MAX_SUGGESTION_STEPS:
            continue
        used = {entry["step"] for entry in chain}
        for name in sorted(catalog_steps()):
            if name in used:
                continue
            declared = step_type(name)
            if declared.sections is not None and Part.BASELINE.value not in declared.sections:
                continue
            entry = _wired_step(name, declared, slots)
            if entry is None or step_roles(entry):
                continue
            if not set(step_needs(entry)) <= set(slots):
                continue
            given = frozenset(slots | set(step_gives(entry)))
            done = frozenset(ops | ({declared.operation} if declared.operation else ()))
            key = (given, done)
            if key in visited:
                continue
            visited.add(key)
            frontier.append((given, done, [*chain, entry]))
    return None


def _wired_step(name: str, declared: Any, slots: frozenset) -> dict[str, Any] | None:
    """A ``{"step": name}`` entry wired to the available slots, or ``None`` when the step cannot
    run data-free: a ``{x}`` slot placeholder it cannot name, a required option that is not
    ``deployment``-typed (the run's deployment fills those), or a required dataset role."""
    entry: dict[str, Any] = {"step": name}
    placeholders = {
        key
        for key in declared.options
        if f"{{{key}}}" in declared.needs or f"{{{key}}}" in declared.gives
    }
    for key, spec in declared.options.items():
        if spec.type == "slot" and key in placeholders:
            chosen = next((choice for choice in (spec.choices or ()) if choice in slots), None)
            if chosen is None and spec.default in slots:
                chosen = spec.default
            if chosen is not None:
                entry[key] = chosen
            elif spec.required:
                return None
        elif spec.type in ("role", "roles"):
            if spec.required:
                return None
        elif spec.type != "deployment" and spec.required:
            return None
    return entry


def missing_fields(task: Mapping[str, Any], workflow: Any, texts: Any = None) -> list[dict[str, str]]:
    """Required fields the request (and the defaults) left open: the agent asks them all in one
    reply. For an optimize loop — the request's ``loop`` or a workflow whose ``round`` steps can
    judge the candidates (a KPI checker), since the ``loop`` field may only say "optimize" once a
    KPI target or guard exists, which the loop itself is asked for: data roles, the KPI metric
    and threshold, the deployment target and the latency limit; a task plan needs only what its
    workflow declares. ``texts`` (the user's
    messages) decide whether a ``preferences.latency_ms: "none"`` marker answers the latency field:
    it counts only when the user stated "no latency limit"."""
    missing = []
    if not (task.get("budget") or {}).get("gpu_hours"):
        missing.append({"field": "budget.gpu_hours", "detail": "a GPU-hour budget"})
    if "deployment" in workflow.settings and not task.get("deployment"):
        missing.append(
            {
                "field": "deployment",
                "detail": "a deployment target (device and runtime), or 'no deployment target'",
            }
        )
    objectives = (task.get("kpi") or {}).get("objectives", [])
    targeted = any(o.get("target") is not None for o in objectives)
    if ComponentKind.KPI_CHECKER in workflow.component_kinds and not targeted:
        missing.append({"field": "kpi.objectives", "detail": "at least one objective's target"})
    # Only a plan that can judge its candidates needs the loop's inputs: a training or
    # evaluation without the checker keeps no candidate, so it asks for no KPI target,
    # deployment target or dataset it never reads.
    if task.get("loop") == "optimize" or (
        workflow.round and ComponentKind.KPI_CHECKER in workflow.component_kinds
    ):
        for role in (Role.PROXY.value, Role.MINING_POOL.value):
            if role not in (task.get("data") or {}):
                missing.append({"field": f"data.{role}", "detail": f"the {role} dataset's location"})
        if not objectives or not any(o.get("metric") for o in objectives):
            missing.append({"field": "kpi.objectives", "detail": "the KPI metric"})
        elif not targeted:
            missing.append({"field": "kpi.objectives.target", "detail": "the KPI's threshold"})
        if not task.get("deployment"):
            missing.append(
                {
                    "field": "deployment",
                    "detail": "a deployment target (device, runtime, precision), or 'no deployment target'",
                }
            )
        guards = (task.get("kpi") or {}).get("guards") or []
        latency = any(
            g.get("metric") == "latency_ms" for g in guards if isinstance(g, Mapping)
        )
        # A guard needs max or min, so it cannot say "no limit": an explicit "no latency limit"
        # is recorded as preferences: {"latency_ms": "none"} — and counts only when the user's
        # messages state it; an unstated marker cannot stand in for the required answer.
        if not latency and not _latency_none_stated(task, texts):
            missing.append(
                {"field": "kpi.guards.latency_ms", "detail": "the latency limit, or 'none'"}
            )
    return _deduped(missing)


def _deduped(missing: list[dict[str, str]]) -> list[dict[str, str]]:
    """``missing`` without repeats: a field a generic and an optimize-detail check both list
    appears once, with the later, more specific wording; a field that only parents a kept one
    (``kpi.objectives`` for ``kpi.objectives.target``) drops out for it."""
    last = {item["field"]: index for index, item in enumerate(missing)}
    kept = [item for index, item in enumerate(missing) if last[item["field"]] == index]
    fields = [item["field"] for item in kept]
    return [
        item
        for item in kept
        if not any(other != item["field"] and other.startswith(item["field"] + ".") for other in fields)
    ]


_LATENCY_NONE_STATED = re.compile(
    r"(?:"
    r"no\s+latency\s+(?:limit|constraint|requirement|target|cap|bound|maximum)"
    r"|no\s+(?:limit|constraint|cap|bound|maximum|requirement|target)\s+on\s+latency"
    r"|latency\s+(?:limit|constraint|cap|bound|requirement|target)?\s*(?:is|:|=)\s*none\b"
    r"|without\s+(?:a\s+|an\s+|any\s+)?latency\s+(?:limit|constraint|cap|bound|requirement|target)"
    r")",
    re.IGNORECASE,
)


def _latency_none_stated(task: Mapping[str, Any], texts: Any) -> bool:
    """Whether the request's ``preferences.latency_ms: "none"`` marker records the user's own
    words (``texts``, their messages): true only when a message states "no latency limit"."""
    if (task.get("preferences") or {}).get("latency_ms") != "none":
        return False
    joined = "\n".join(str(text) for text in texts or () if text)
    return bool(_LATENCY_NONE_STATED.search(joined))


def estimate_seconds(task: Mapping[str, Any], workflow: Any) -> float | None:
    """The plan's minimum wall-clock: the baseline stage's steps plus one loop round, from each
    step type's declared ``typical_seconds`` (steps.yaml) or the table of observed timings."""
    declared = []
    for step in workflow.steps():
        spec = _step_spec(workflow, step)
        seconds = (spec or {}).get("typical_seconds") or TYPICAL_SECONDS.get(
            step.get("kind") or step.get("step")
        )
        declared.append(seconds if isinstance(seconds, (int, float)) else FALLBACK_STEP_SECONDS)
    if not declared:
        return None
    return float(sum(declared))


def _step_spec(workflow: Any, step: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The declared steps.yaml entry of ``step``'s type, or ``None`` when the type is undeclared."""
    return declarations().step_types().get(step.get("step") or step.get("kind") or "", (None, {}))[1]


def warnings(task: Mapping[str, Any], workflow: Any) -> list[dict[str, Any]]:
    """What the proposal must state before approval: ``no_benchmark`` when a step of the workflow
    reads the benchmark (a held-out role, which ``optional_roles`` leaves optional) and the task
    gives none, or ``benchmark_if_present`` when it is given conditionally; and
    ``time_limit_below_estimate`` when the wall-clock limit is under the plan's estimate."""
    found = []
    if Role.BENCHMARK.value in getattr(workflow, "dataset_roles", ()):
        benchmark = (task.get("data") or {}).get(Role.BENCHMARK.value)
        if benchmark is None:
            found.append(
                {
                    "code": "no_benchmark",
                    "message": (
                        "No benchmark (held-out test set) given: the plan is judged on the proxy "
                        "(validation) set only, and no samples are kept apart as a test set. Give "
                        "a benchmark location to add one, or approve to run without it."
                    ),
                }
            )
        elif isinstance(benchmark, Mapping) and benchmark.get("if_present"):
            found.append(
                {
                    "code": "benchmark_if_present",
                    "message": (
                        f"The benchmark is taken from {benchmark['uri']} if that folder exists "
                        "when the plan starts; without it the plan is judged on the proxy "
                        "(validation) set only and no samples are kept apart as a test set."
                    ),
                }
            )
    limit = (task.get("budget") or {}).get("wall_clock_s")
    estimate = estimate_seconds(task, workflow)
    if limit is not None and estimate is not None and limit < estimate:
        found.append(
            {
                "code": ErrorCode.TIME_LIMIT_BELOW_ESTIMATE.value,
                "message": f"budget/wall_clock_s {limit:g}s is below the plan's estimate of {estimate:g}s "
                "(baseline plus one round)",
                "limit": limit,
                "estimate": estimate,
            }
        )
    return found


def _first(value: Any) -> Any:
    return value[0] if isinstance(value, list) and value else value


def _issue(code: ErrorCode, path: str, message: str) -> dict[str, Any]:
    return {"code": code.value, "path": path.split("/"), "message": message}
