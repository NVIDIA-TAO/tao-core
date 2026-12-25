# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A CV plan that the user changes: the new request, and whether the user has to approve it again.

The user approves a plan once. A change that only makes it smaller goes on at once, such as fewer rounds or a
smaller budget. For everything else the user is asked again: what can cost more, and what does something that
the approved plan does not.
"""

from collections.abc import Iterator, Mapping
from copy import deepcopy
from typing import Any

from khai.core.cv.kpi import Direction
from khai.core.cv.schema import workflow_id
from khai.harness.cv.approval import duration_text
from khai.harness.cv.defaults import DATA_ROOT_FIELD
from khai.harness.cv.plan.spec import PATIENCE, SERVERS, PlannedWork
from khai.harness.cv.schema import merged, require_schema
from khai.harness.cv.targets import wanted

# A partial request: only the fields that the user has changed. The new request is checked in full later.
CHANGE_SCHEMA = {"type": "object", "minProperties": 1}
# A change that gives one of these blocks of a request replaces it whole; any other block is merged.
REPLACED_BLOCKS = ("data", "model", "task", "workflow")
# The parts of a request that have a rule of their own below
_RULED_BLOCKS = ("schema_version", "budget", "kpi", "workflow", "gpu_count")
_RULED_SETTINGS = ("iterations", "epochs")
_RULED_VALUES = ("model.max_candidates", f"decisions.{PATIENCE}")


def changed_task(task: Mapping[str, Any], change: Any, default_runtime: bool) -> dict[str, Any]:
    """The request ``task`` with a ``change`` in it. ``default_runtime``: KHAI has added its longest run time
    itself, so the new request gets the one that is the default then, unless the change names one."""
    require_schema(CHANGE_SCHEMA, change, "invalid_change", "The arguments do not match the tool schema")
    task, budget = deepcopy(dict(task)), change.get("budget")
    if default_runtime and not (isinstance(budget, Mapping) and "wall_clock_s" in budget):
        task["budget"].pop("wall_clock_s", None)
    if "workflow" in change:
        task.pop(workflow_id(task), None)  # the old workflow's settings go with it
    for block in REPLACED_BLOCKS:
        if block in change:
            task.pop(block, None)
    if DATA_ROOT_FIELD in change:
        task.pop("data", None)  # new data replaces every data set
    return merged(task, change)


def costs_more(before: PlannedWork, after: PlannedWork) -> list[str]:
    """Why the user has to approve the plan ``after``, which takes the place of the approved ``before``: what
    it may use more of, and everything that it does in another way. A change that has no rule here counts as
    one that the user has to see."""
    return [*_more_time(before, after), *_harder_targets(before, after), *_other_work(before, after)]


def _more_time(before: PlannedWork, after: PlannedWork) -> Iterator[str]:
    """Higher limits."""
    old, new = before.task["budget"], after.task["budget"]
    if new["gpu_hours"] > old["gpu_hours"]:
        yield f"the GPU budget goes from {old['gpu_hours']:g} to {new['gpu_hours']:g} GPU-hours"
    was, now = before.test_set_hours, after.test_set_hours
    if now > was:
        yield f"the GPU budget of the test set goes from {was:g} to {now:g} GPU-hours"
    was, now = old.get("wall_clock_s"), new.get("wall_clock_s")
    if was is not None and (now is None or now > was):
        limit = "no limit" if now is None else duration_text(now)
        yield f"the longest run time goes from {duration_text(was)} to {limit}"
    counts = {
        "rounds": (before.rounds, after.rounds),
        "models to try": (before.max_models, after.max_models),
        "rounds in a row that may bring no better model": (before.patience, after.patience),
        "GPUs for each step": (before.gpus, after.gpus),
    }
    for what, (was, now) in counts.items():
        if now > was:
            yield f"the number of {what} goes from {was} to {now}"
    was, now = before.epochs, after.epochs
    if after.trains and was != now and (was is None or now is None or now > was):
        said = ["as many as the model says" if one is None else str(one) for one in (was, now)]
        yield f"the number of epochs of each training goes from {said[0]} to {said[1]}"


def _harder_targets(before: PlannedWork, after: PlannedWork) -> Iterator[str]:
    """Targets that take longer to reach. An easier one, or one less, only lets the plan end earlier."""
    old = before.targets
    for name, target in after.targets.items():
        was, now = old.get(name) or {}, target["target"]
        if now is None:
            continue
        if was.get("target") is None or (was["metric"], was["direction"]) != (
            target["metric"],
            target["direction"],
        ):
            yield f"a new target: {target['metric']} has to be {wanted(target)}"
            continue
        harder = now > was["target"] if target["direction"] == Direction.MAXIMIZE else now < was["target"]
        if harder:
            yield f"the target for {target['metric']} goes from {was['target']:g} to {now:g}"


def _other_work(before: PlannedWork, after: PlannedWork) -> Iterator[str]:
    """Everything else that is not as it was."""
    same_work = before.workflow.sha256 == after.workflow.sha256
    if not same_work:
        yield f"the work changes from {before.workflow.title} to {after.workflow.title}"
    first, now = (work.gears["kpi"]["objectives"][0]["metric"] for work in (before, after))
    if first != now:
        yield f"the metric that says which model is better changes from {first} to {now}"
    old, new = _values(before), _values(after)
    for path in sorted({*old, *new}):
        if old.get(path) != new.get(path):
            yield f"{path} changes from {_shown(old.get(path))} to {_shown(new.get(path))}"
    old, new = (work.constraints.get(SERVERS) or {} for work in (before, after))
    for name in sorted({*old, *new} if same_work else new):  # other work may need fewer servers
        if old.get(name) != new.get(name):
            was, now = server_text(old.get(name)), server_text(new.get(name))
            yield f"the server {name} changes from {was} to {now}"


def _values(work: PlannedWork) -> dict[str, Any]:
    """Every value of a request that has no rule of its own, by its path."""
    own = workflow_id(work.task)
    task = {name: value for name, value in work.task.items() if name not in (*_RULED_BLOCKS, own)}
    task[own] = {name: value for name, value in work.settings.items() if name not in _RULED_SETTINGS}
    return {path: value for path, value in _by_path(task) if path not in _RULED_VALUES}


def _by_path(value: Any, path: str = "") -> Iterator[tuple[str, Any]]:
    if not isinstance(value, Mapping):
        yield path, value
        return
    for name, child in value.items():
        yield from _by_path(child, f"{path}.{name}" if path else str(name))


def _shown(value: Any) -> str:
    return "nothing" if value is None else str(value)


def server_text(server: Mapping[str, Any] | None) -> str:
    """A server in words: its model and its address."""
    if not server or not (server.get("model") or server.get("base_url")):
        return "none"
    address = server.get("base_url") or "no URL"
    return f"{server['model']} at {address}" if server.get("model") else address


__all__ = ["CHANGE_SCHEMA", "REPLACED_BLOCKS", "changed_task", "costs_more", "server_text"]
