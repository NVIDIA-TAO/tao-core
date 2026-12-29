# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A new CV plan that goes on from one that has ended: what the user should know before they approve it.

The new plan does not repeat a finished step, so it does only what is new in its request. It is easy to ask
for nothing new by mistake: a loop that has stopped because its last round brought no better model stops there
again, however many more rounds it may run. So KHAI goes through the gears of the earlier plan with the new
request, and warns when the new plan would stop where the earlier one has stopped.
"""

from collections.abc import Iterator, Mapping
from dataclasses import replace
from typing import Any

from khai.core.workflow.names import PlanStatus
from khai.harness.cv.plan.changes import differences
from khai.harness.cv.plan.gear import Gears, complete_rounds
from khai.harness.cv.plan.offers import Offers
from khai.harness.cv.plan.results import judged_targets
from khai.harness.cv.plan.spec import PlannedWork
from khai.harness.cv.plan.texts import why
from khai.harness.cv.report.delivery import stop_name
from khai.harness.workflow.plans.domain import PlanFacts
from khai.harness.workflow.store import RunRecord
from khai.harness.workflow.words import how_many

NOTHING_NEW, OTHER_GPU_COUNT = "nothing_new", "gpu_count_changed"


class Continuation:
    """A new plan beside the ended one, ``before``, that it goes on from. ``old``, ``new``: the work of each.
    ``offers``: which gears a plan may run, on the site as it is now."""

    def __init__(self, offers: Offers, before: PlanFacts, old: PlannedWork, new: PlannedWork) -> None:
        self.offers, self.store, self.gears = offers, offers.store, offers.gears
        self.before, self.old, self.new = before, old, new

    def facts(self) -> dict[str, Any]:
        """How far the earlier plan has come: its ``gears``, each with the rounds that have run to their end,
        and the ``best`` scores on the proxy set. ``different``: what the new request changes, in words."""
        best = judged_targets(self.new.targets, self.offers.best(self.old, self.before.runs))
        return {
            "gears": [self._gear(run) for run in self.before.runs],
            "best": {one["metric"]: one["value"] for one in best.values() if one["value"] is not None},
            "different": differences(self.old, self.new, self.gears),
        }

    def _gear(self, run: RunRecord) -> dict[str, Any]:
        rounds, said = self.store.rounds(run.run_id), "a step of it has failed"
        if run.reason is not None:
            stop = stop_name(self.old, self.gears.of(run.gear), run.reason)
            said = why(stop, self.old, self.gears)
        ran = {"rounds": complete_rounds(rounds)} if rounds else {}
        return {"gear": run.gear, **ran, "reason": run.reason, "why": said}

    def warnings(self) -> Iterator[dict[str, Any]]:
        """What the user should know before they approve the new plan."""
        plan_id, was, now = self.before.plan.plan_id, self.old.gpus, self.new.gpus
        if was != now and self.before.runs:
            yield {
                "code": OTHER_GPU_COUNT,
                "message": f"Each step of {plan_id} had {how_many(was, 'GPU')}, and a step of the new plan"
                f" gets {how_many(now, 'GPU')}. So the new plan has to do every step on a GPU again. It can"
                f" use the finished ones with gpu_count {was}.",
                "details": {"before": was, "now": now},
            }
        if (needs := self._needs()) is not None:
            wanted = "; ".join(f"in the gear {gear}, {' and '.join(some)}" for gear, some in needs.items())
            yield {
                "code": NOTHING_NEW,
                "message": f"The new plan would stop where {plan_id} has stopped, without anything new,"
                f" unless the files in its data folders have changed. To get further, it needs: {wanted}.",
                "details": {"needs": needs},
            }

    # ---- would it get further? -----------------------------------------------------------------------------
    def _needs(self) -> dict[str, list[str]] | None:
        """What the new request would have to say to get further than the earlier plan, for each gear that it
        goes through again. None: it gets further as it is."""
        runs, found = self.before.runs, {}
        if self.before.plan.status is PlanStatus.FAILED or any(run.detail.get("final") for run in runs):
            return None  # a step that has failed or was cut off has its turn again
        for number, run in enumerate(runs):
            offered = self._offered(runs[:number])
            if run.gear not in offered:
                return None if offered else found
            found[run.gear] = self.gears.of(run.gear).needs(run, self.old, self.new, self.store)
            if not found[run.gear]:
                return None
        return None if self._offered(runs) else found

    def _offered(self, runs: tuple[RunRecord, ...]) -> list[str]:
        """The gears that the new plan may run after these ones of the earlier plan."""
        return [one.gear for one in self.offers.next(self.new, replace(self.before, runs=runs))]


def kept_settings(
    settings: Mapping[str, Mapping[str, Any]], old: PlannedWork, new: PlannedWork, gears: Gears
) -> dict[str, dict[str, Any]]:
    """The ``settings`` that the user has agreed to while the plan ``old`` ran, by step card, as far as they
    also hold for the plan ``new``, which takes its place or goes on from it. The newer request comes first: a
    setting for a model, a method, a deployment or a step of the site's own skills holds only while the
    request says the same about that (``Gear.keeps``)."""

    def same(*blocks: str) -> bool:
        return all(_block(old, name) == _block(new, name) for name in blocks)

    kept = {}
    for card, given in settings.items():
        if card in old.extra_steps:
            holds = given if new.extra_steps.get(card) == old.extra_steps[card] else {}
        else:
            owner = next((gear for gear in gears.extra if gear.owns(card)), None)
            has = owner is None or owner.name in new.extra_gears
            holds = (owner or gears.first).keeps(card, given, same) if has else {}
        if holds:
            kept[card] = dict(holds)
    return kept


# ---- helpers -----------------------------------------------------------------------------------------------
def _block(work: PlannedWork, name: str) -> Any:
    """A block of a request, or its ``epochs``. How many models it may try says nothing about the first
    one."""
    if name == "epochs":
        return work.epochs
    block = work.task.get(name) or {}
    return {key: value for key, value in block.items() if key != "max_candidates"}


__all__ = ["Continuation", "NOTHING_NEW", "OTHER_GPU_COUNT", "kept_settings"]
