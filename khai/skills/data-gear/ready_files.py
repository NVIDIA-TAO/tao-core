# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which ready workflow file a Data Gear starts from, and what to change in it.

The plan supervisor writes the workflow file of a gear, but not from nothing: this skill has a ready file for
each kind of work. This module knows which file does what a request asks for, which of its steps the plan has
no use for, and what else has to change in it. Work that no ready file does is refused before the user sees a
proposal (``problems``), so nobody approves a plan that KHAI cannot run."""

from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from khai.core.cv.vocab import Role, Slot
from khai.core.cv.workflows.steps import options
from khai.core.workflow.names import READY_FILE
from khai.harness.cv.handed_on import BEST
from khai.harness.cv.plan.gear import TEST_SET_STEPS
from khai.harness.cv.plan.review import REVIEW_SKILL, REVIEW_STEP
from khai.harness.cv.plan.spec import PlannedWork
from khai.harness.cv.registries.workflows import MAKE_IMAGES

_TRAINED = "${steps.train.outputs.checkpoint}"


@dataclass(frozen=True)
class _Ready:
    """A ready file, and the work that it does. ``marks``: the kinds of step by which a request is known to be
    this work. ``needs``: what else it always has; ``may``: what it can have besides."""

    file: str
    marks: tuple[str, ...]
    needs: tuple[str, ...] = ()
    may: tuple[str, ...] = ()


LOOP, TRAINING = READY_FILE, "workflows/train-only.yaml"
MINING, GAPS = "workflows/mining-only.yaml", "workflows/gap-only.yaml"
GENERATING = "workflows/generate-only.yaml"
_READY = (
    _Ready(
        LOOP,
        ("mine", "train"),
        ("evaluate", "analyze", "route", "keep_best"),
        ("check", "check_pool", "generate"),
    ),
    _Ready(TRAINING, ("train",), may=("evaluate", "keep_best", "analyze")),
    _Ready(MINING, ("mine",), ("evaluate", "analyze", "route"), ("check_pool",)),
    _Ready(GAPS, ("analyze",), ("evaluate",)),
    _Ready("workflows/score-only.yaml", ("evaluate",)),
    _Ready(GENERATING, (MAKE_IMAGES,)),
)
# What the ready files do with an option of a step. A request that wants anything else is refused.
_FIXED: Mapping[str, Mapping[str, Any]] = {
    "evaluate": {"role": Role.PROXY.value},
    "check_pool": {"pool": Role.MINING_POOL.value},
    "mine": {"pool": Role.MINING_POOL.value, "query": Role.PROXY.value},
    "train": {"validate_on": Role.PROXY.value, "tuning": None},
    MAKE_IMAGES: {"vocabulary": Role.PROXY.value},
}


def _ready(work: PlannedWork) -> _Ready | None:
    """The ready file for a request; None when there is none."""
    return next((one for one in _READY if work.does(*one.marks)), None)


def problems(work: PlannedWork) -> list[str]:
    """Why KHAI cannot run what a request asks for; empty when a ready file does it."""
    kinds, ready = {step["step"] for step in work.workflow.steps()}, _ready(work)
    if ready is None:
        return [f"workflow: KHAI cannot run its steps yet: {', '.join(sorted(kinds))}"]
    known = {*ready.marks, *ready.needs, *ready.may}
    found = []
    if kinds - known:
        found.append(f"workflow: KHAI cannot run these steps of it yet: {', '.join(sorted(kinds - known))}")
    if missing := set(ready.needs) - kinds:
        what = "mines and trains" if ready.file == LOOP else f"has the step {ready.marks[0]}"
        found.append(f"workflow: work that {what} also needs the steps {', '.join(sorted(missing))}")
    if ready.file != LOOP and work.rounds > 1:
        found.append("workflow/rounds: only work that mines and trains can have more than one round")
    return found + list(_other_ways(work, ready, known))


def _other_ways(work: PlannedWork, ready: _Ready, known: set[str]) -> Iterator[str]:
    """Steps that a request wants done in another way than the ready file does them, or more than once."""
    steps = [step for step in work.workflow.steps() if step["step"] in known]
    times = Counter((step["step"], step.get("of")) for step in steps if step["step"] != "check")
    for (kind, _), count in times.items():
        if count > 1:
            yield f"workflow: KHAI runs the step {kind} only once{' a round' if ready.file == LOOP else ''}"
    for step in steps:
        chosen = options(step)
        for name, wanted in _fixed(step["step"], work, ready).items():
            if chosen.get(name) != wanted:
                yield (
                    f"workflow: the step {step['step']} has {name} {chosen.get(name)!r}, but KHAI only runs"
                    f" it with {wanted!r}"
                )


def _fixed(kind: str, work: PlannedWork, ready: _Ready) -> dict[str, Any]:
    """What the options of a step of this kind have to be."""
    fixed = dict(_FIXED.get(kind, {}))
    if kind == "train" and ready.file != LOOP:
        fixed["data"] = Role.TRAINING.value
    elif kind == "train":
        fixed.update(data="selection", pool=Role.MINING_POOL.value)
        if work.rounds > 1:  # in the first round the best model so far is the start model
            fixed["of"] = Slot.START.value
    return fixed


def ready_file(work: PlannedWork, *, test_set: bool, generates: bool, reviews: bool) -> dict[str, Any]:
    """Where the file of the gear starts from: ``start_from``, the steps to ``leave_out`` and what else to
    ``change``. ``test_set``: the plan has one; ``generates``: it can make
    synthetic data; ``reviews``: its rounds have a review, and it can run here now."""
    file = _ready(work).file
    leave_out, change = [], []
    if file == LOOP:
        leave_out += [step for step, used in ((REVIEW_STEP, reviews), ("generate", generates)) if not used]
    if not test_set:
        in_file = {LOOP: TEST_SET_STEPS, TRAINING: TEST_SET_STEPS, MINING: TEST_SET_STEPS[:1]}
        leave_out += in_file.get(file, ())
    if file == TRAINING:
        unused, change = _training(work, test_set)
        leave_out += unused
    return {"start_from": file, "leave_out": tuple(leave_out), "change": tuple(change)}


def _training(work: PlannedWork, test_set: bool) -> tuple[list[str], list[str]]:
    """What a request that trains once does not need of its ready file, and what it needs besides."""
    keeps, scores = work.does("keep_best"), work.scores_model
    needed = {"keep": keeps, "evaluate": scores, "baseline": work.scores_start}
    score = f"${{steps.{'keep.outputs.best' if keeps else 'evaluate.outputs.evaluation'}}}"
    change = []
    if not keeps:
        change.append(f"Under deliver, {BEST} is {score if scores else _TRAINED}")
        if test_set:
            change.append(f"Under final, the checkpoint of {TEST_SET_STEPS[1]} is {_TRAINED}")
    if work.does("analyze"):
        # it looks at the model that is handed on, as far as anybody has scored that one
        scored = score if scores else "${steps.baseline.outputs.evaluation}"
        change += [
            f"Add the step gap of {GAPS} after the last step. Its input evaluation is {scored}",
            "Under deliver, add the line  gaps: ${steps.gap.outputs.gaps}",
        ]
    return [step for step, wanted in needed.items() if not wanted], change


def allowed_skills(work: PlannedWork, *, test_set: bool, generates: bool, reviews: bool) -> frozenset[str]:
    """The skills whose steps a Data Gear may use: those of the work that the user has approved."""
    skills = {
        "data-gear/data": True,
        "data-gear/evaluate": work.does("evaluate") or (work.trains and test_set),
        "data-gear/keep-best": work.does("keep_best") or work.does("check"),
        "data-gear/analyze": work.does("analyze"),
        "data-gear/route": work.does("route"),
        REVIEW_SKILL: work.is_loop and reviews,
        "data-gear/mine": work.does("mine"),
        "data-gear/groups": work.does(MAKE_IMAGES),
        "data-gear/generate": (work.is_loop or work.does(MAKE_IMAGES)) and generates,
        "data-gear/train": work.does("train"),
    }
    return frozenset(name for name, used in skills.items() if used)


__all__ = ["allowed_skills", "problems", "ready_file"]
