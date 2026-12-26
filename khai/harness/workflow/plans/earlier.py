# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a plan takes over from the plans that it builds on.

A plan builds on the one whose place it took, or on the ended one that it goes on from (``Plan``,
``PlanStore.earlier``). What they have finished is not done again: when the engine meets a step with the same
work, it takes the saved result. This module says what that comes to, for people and agents.
"""

from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Any

from khai.core.workflow.files import REUSE_ALWAYS, parse_lock
from khai.core.workflow.names import StepState
from khai.harness.workflow.engine import round_hours
from khai.harness.workflow.plans.domain import GearChoice, PlanFacts
from khai.harness.workflow.plans.parts import PlanParts
from khai.harness.workflow.plans.records import Plan
from khai.harness.workflow.store import TryRecord, WorkflowStore


@dataclass(frozen=True)
class EarlierFile:
    """The workflow file (``source``) that the plan ``plan_id`` ran for a gear, in its last ``version``."""

    plan_id: str
    gear: str
    version: int
    source: str


def finished_work(parts: PlanParts, plan: Plan) -> dict[str, Any]:
    """What a new plan that goes on from ``plan`` does not have to do again, at most: how many finished steps
    there are, in ``plan`` and in those that it builds on, and their GPU-hours. A step in an image that the
    site has replaced since has to run again, so it is counted apart (``steps_in_old_images``)."""
    store, plans = parts.engine.store, [plan.plan_id, *parts.store.earlier(plan.plan_id)]
    images, old = set(parts.offer(plan.plan_id).images.values()), set()
    for run in (run for plan_id in plans for run in store.runs(plan_id)):
        for step in parse_lock(store.lock_document(run.run_id)).every_step:
            if "image" in step.task and step.task["image"] not in images:
                old.add((run.run_id, step.name))
    finished = store.finished(plans)
    usable = [one for one in finished if (one.key.run_id, one.key.step) not in old]
    return {
        "finished_steps": len(usable),
        "gpu_hours": round_hours(sum(one.gpu_seconds for one in usable)),
        **({"steps_in_old_images": len(finished) - len(usable)} if len(finished) > len(usable) else {}),
    }


def taken_over(store: WorkflowStore, plan_id: str) -> list[dict[str, Any]]:
    """What a plan did not have to do again: for each plan that had done it, how many finished steps, and the
    GPU-hours that they had taken there."""
    return [
        {
            "plan_id": other,
            "steps": len(tries),
            "gpu_hours": round_hours(sum(one.gpu_seconds for one in tries)),
        }
        for other, tries in store.taken_over(plan_id).items()
    ]


def taken_from(store: WorkflowStore, plan_id: str, tries: Iterable[TryRecord]) -> list[str]:
    """The other plans that some steps of the plan ``plan_id`` come from, such as those of one round. Empty
    when the plan has done at least one of them itself. Only the steps count that a plan can take over from
    another one."""
    steps = [one for one in tries if one.reuse == REUSE_ALWAYS and one.state is not StepState.SKIPPED]
    if any(one.reused_from is None for one in steps):
        return []
    runs = dict.fromkeys(one.reused_from["run_id"] for one in steps)
    done_by = dict.fromkeys(store.run(run_id).plan_id for run_id in runs)
    return [] if plan_id in done_by else list(done_by)


def earlier_file(parts: PlanParts, facts: PlanFacts, choice: GearChoice) -> EarlierFile | None:
    """The file that an earlier plan ran for the gear of ``choice``, if it was made in the same way: from the
    same ready file, with the same steps left out and the same changes. It also has what was repaired in that
    plan, so it is the better start for the new file."""
    store = parts.engine.store
    for plan_id in parts.store.earlier(facts.plan.plan_id):
        before = parts.facts(parts.store.plan(plan_id))
        run = next((one for one in before.runs if one.gear == choice.gear), None)
        if run is None:
            continue
        then = replace(before, runs=tuple(one for one in before.runs if one.number < run.number))
        made = [_how(one) for one in parts.domain(plan_id).choices(then) if one.gear == choice.gear]
        if _how(choice) in made:
            last = store.versions(run.run_id)[-1]
            return EarlierFile(plan_id, run.gear, last["version"], last["source"])
    return None


def _how(choice: GearChoice) -> tuple[Any, ...]:
    """How the file of a gear is made."""
    return choice.skill, choice.start_from, tuple(choice.leave_out), tuple(choice.change)


__all__ = ["EarlierFile", "earlier_file", "finished_work", "taken_from", "taken_over"]
