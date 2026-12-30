# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A CV plan beside the one that it comes from: the new request, and what is different in it.

The user approves a plan once. A change of a running plan that only makes it smaller goes on at once, such as
fewer rounds or a smaller budget. For everything else the user is asked again: what can cost more, and what
does something that the approved plan does not. A new plan that goes on from an ended one is always approved,
and the user sees everything that is different in it.
"""

from collections.abc import Collection, Iterator, Mapping
from copy import deepcopy
from typing import TYPE_CHECKING, Any

from khai.core.cv.kpi import Direction
from khai.core.cv.schema import workflow_id
from khai.harness.cv.defaults import DATA_ROOT_FIELD
from khai.harness.cv.limits import budget_differences
from khai.harness.cv.plan.spec import (
    EXTRA_GEARS,
    EXTRA_STEPS,
    PATIENCE,
    SERVERS,
    PlannedWork,
)
from khai.harness.cv.schema import by_path, merged, require_schema
from khai.harness.cv.targets import wanted

if TYPE_CHECKING:
    from khai.harness.cv.plan.gear import Gears

# A partial request: only the fields that are different now. The new request is checked in full later.
CHANGE_SCHEMA = {"type": "object"}
# A change that gives one of these blocks of a request replaces it whole; any other block is merged.
REPLACED_BLOCKS = ("data", "model", "task", "workflow")
# A difference between two plans in words, after whether the user has to approve it: it can cost more, or it
# does something that the approved plan does not
Difference = tuple[bool, str]
# The parts of a request that have a rule of their own below
_RULED_BLOCKS = ("schema_version", "budget", "kpi", "workflow", "gpu_count", EXTRA_GEARS, EXTRA_STEPS)
_RULED_SETTINGS = ("iterations", "epochs")
_RULED_VALUES = ("model.max_candidates", f"decisions.{PATIENCE}")


def changed_task(
    task: Mapping[str, Any], change: Any, default_runtime: bool = False, default_gears: Collection[str] = ()
) -> dict[str, Any]:
    """The request ``task`` with a ``change`` in it, which may be empty. ``default_runtime``: KHAI has added
    its longest run time itself, so the new request gets the one that is the default then, unless the change
    names one. ``default_gears``: the same for the gears that KHAI has added, such as the Model Gear for a
    limit on speed."""
    require_schema(CHANGE_SCHEMA, change, "invalid_change", "The arguments do not match the tool schema")
    task, budget = deepcopy(dict(task)), change.get("budget")
    if default_runtime and not (isinstance(budget, Mapping) and "wall_clock_s" in budget):
        task["budget"].pop("wall_clock_s", None)
    for gear in default_gears:
        task[EXTRA_GEARS].pop(gear, None)
    if "workflow" in change:
        task.pop(workflow_id(task), None)  # the old workflow's settings go with it
    for block in REPLACED_BLOCKS:
        if block in change:
            task.pop(block, None)
    if DATA_ROOT_FIELD in change:
        task.pop("data", None)  # new data replaces every data set
    return merged(task, change)


def costs_more(before: PlannedWork, after: PlannedWork, gears: "Gears") -> list[str]:
    """Why the user has to approve the plan ``after``, which takes the place of the approved ``before``: what
    it may use more of, and everything that it does in another way. A change that has no rule here counts as
    one that the user has to see."""
    return [what for matters, what in _differences(before, after, gears) if matters]


def differences(before: PlannedWork, after: PlannedWork, gears: "Gears") -> list[str]:
    """Everything that is different in the plan ``after``, also what only makes it smaller."""
    return [what for _, what in _differences(before, after, gears)]


def same_steps(before: PlannedWork, after: PlannedWork) -> bool:
    """Whether the Data Gears of both plans do the same, however often, so that one can use what the steps of
    the other have made."""
    if (before.epochs, before.gpus) != (after.epochs, after.gpus):
        return False
    return next(_other_work(before, after), None) is None


def _differences(before: PlannedWork, after: PlannedWork, gears: "Gears") -> Iterator[Difference]:
    yield from _limits(before, after)
    yield from _targets(before, after)
    yield from _other_work(before, after)
    for gear in gears.extra:
        yield from gear.differences(before.extra_gears.get(gear.name), after.extra_gears.get(gear.name))


def _limits(before: PlannedWork, after: PlannedWork) -> Iterator[Difference]:
    """How much the plan may use, and how much it may do."""
    yield from budget_differences(before.task["budget"], after.task["budget"])
    was, now = before.test_set_hours, after.test_set_hours
    if was != now:
        yield now > was, f"the GPU budget of the test set goes from {was:g} to {now:g} GPU-hours"
    numbers = {
        "rounds": (before.rounds, after.rounds),
        "models to try": (before.max_models, after.max_models),
        "rounds in a row that may bring no better model": (before.patience, after.patience),
        "GPUs for each step": (before.gpus, after.gpus),
    }
    yield from counts(numbers)
    if after.trains:
        yield from epochs("training", before.epochs, after.epochs)


def counts(numbers: Mapping[str, tuple[int, int]]) -> Iterator[Difference]:
    """The numbers that are different, each by what it counts. More has to be approved."""
    for what, (was, now) in numbers.items():
        if was != now:
            yield now > was, f"the number of {what} goes from {was} to {now}"


def epochs(what: str, was: int | None, now: int | None) -> Iterator[Difference]:
    """Longer or shorter trainings. When the model decides how long one is (None), it may be longer."""
    if was != now:
        said = ["as many as the model says" if one is None else str(one) for one in (was, now)]
        longer = was is None or now is None or now > was
        yield longer, f"the number of epochs of each {what} goes from {said[0]} to {said[1]}"


def _targets(before: PlannedWork, after: PlannedWork) -> Iterator[Difference]:
    """A harder target takes longer to reach. An easier one, or one less, only lets the plan end earlier."""
    old, new = before.targets, after.targets
    for name, target in new.items():
        was, now = old.get(name) or {}, target["target"]
        if now is None:
            continue
        if was.get("target") is None or (was["metric"], was["direction"]) != (
            target["metric"],
            target["direction"],
        ):
            yield True, f"a new target: {target['metric']} has to be {wanted(target)}"
        elif now != was["target"]:
            harder = now > was["target"] if target["direction"] == Direction.MAXIMIZE else now < was["target"]
            yield harder, f"the target for {target['metric']} goes from {was['target']:g} to {now:g}"
    for name, was in old.items():
        if was["target"] is not None and (new.get(name) or {}).get("target") is None:
            yield False, f"{was['metric']} has no target any more"


def _other_work(before: PlannedWork, after: PlannedWork) -> Iterator[Difference]:
    """Everything else that is not as it was."""
    same_work = before.workflow.sha256 == after.workflow.sha256
    if not same_work:
        yield True, f"the work changes from {before.workflow.title} to {after.workflow.title}"
    first, now = (work.gears["kpi"]["objectives"][0]["metric"] for work in (before, after))
    if first != now:
        yield True, f"the metric that says which model is better changes from {first} to {now}"
    old, new = _values(before), _values(after)
    for path in sorted({*old, *new}):
        if old.get(path) != new.get(path):
            yield True, f"{path} changes from {_shown(old.get(path))} to {_shown(new.get(path))}"
    if before.mined_rows is None and after.mined_rows is not None:
        yield True, "an agent may limit how many rows a round mines"
    elif before.mined_rows is not None and after.mined_rows is None:
        yield False, "no agent limits how many rows a round mines any more"
    yield from _extra_steps(before.extra_steps, after.extra_steps)
    old, new = (work.constraints.get(SERVERS) or {} for work in (before, after))
    for name in sorted({*old, *new} if same_work else new):  # other work may need fewer servers
        if old.get(name) != new.get(name):
            was, now = server_text(old.get(name)), server_text(new.get(name))
            yield True, f"the server {name} changes from {was} to {now}"


def _extra_steps(before: Mapping[str, Any], after: Mapping[str, Any]) -> Iterator[Difference]:
    """The steps of the site's own skills, each with all that the user has seen of it. A plan that does
    without one only gets smaller."""
    for uses, now in after.items():
        was = before.get(uses)
        if was is None:
            yield True, f"the plan also runs the step {uses} of this site: {now['purpose']}"
            continue
        yield from counts({f"GPUs for the step {uses}": (was["gpus"], now["gpus"])})
        old, new = (
            {**one, **{f"setting {name}": value for name, value in one["settings"].items()}}
            for one in (was, now)
        )
        for name in sorted((old.keys() | new.keys()) - {"settings", "gpus"}):
            if old.get(name) != new.get(name):
                values = f"from {_shown(old.get(name))} to {_shown(new.get(name))}"
                yield True, f"the {name} of the step {uses} changes {values}"
    for uses in sorted(before.keys() - after.keys()):
        yield False, f"the plan does not run the step {uses} any more"


def _values(work: PlannedWork) -> dict[str, Any]:
    """Every value of a request that has no rule of its own, by its path."""
    own = workflow_id(work.task)
    task = {name: value for name, value in work.task.items() if name not in (*_RULED_BLOCKS, own)}
    task[own] = {name: value for name, value in work.settings.items() if name not in _RULED_SETTINGS}
    return {path: value for path, value in by_path(task) if path not in _RULED_VALUES}


def _shown(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return ", ".join(map(str, value)) or "an empty list"
    return "nothing" if value is None else str(value)


def server_text(server: Mapping[str, Any] | None) -> str:
    """A server in words: its model and its address."""
    if not server or not (server.get("model") or server.get("base_url")):
        return "none"
    address = server.get("base_url") or "no URL"
    return f"{server['model']} at {address}" if server.get("model") else address


__all__ = [
    "CHANGE_SCHEMA",
    "REPLACED_BLOCKS",
    "Difference",
    "changed_task",
    "costs_more",
    "counts",
    "differences",
    "epochs",
    "same_steps",
    "server_text",
]
