# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which gears a CV plan may run next, on which model, and why.

KHAI offers, the plan supervisor decides. Each gear says itself whether there is something for it to do now
(``khai.harness.cv.plan.gear.Gear.offers``). This module asks them, before the first gear of a plan and after
each one. It makes sure only of what the user has approved: a plan runs no other gears, and tries no more
models than that.

It knows no first gear and no order of the gears. Which one runs first, which one comes after it and whether
it is worth its GPU-hours is what the skill ``next-gear`` tells the plan supervisor.

A gear that makes a model better has something to do as long as a better one could help: the best model misses
a target, or every small copy of it does. A copy loses some accuracy, so in the second case the gear has to
look for the best model that it can find (``beyond_target``).
"""

import itertools
from collections.abc import Sequence

from khai.harness.cv.context import CvContext
from khai.harness.cv.plan.gear import Gears, Offer, Standing
from khai.harness.cv.plan.models import PlanModels
from khai.harness.cv.plan.results import (
    GearResult,
    best_result,
    copies_run,
    missed,
    tried_copies,
)
from khai.harness.cv.plan.spec import PlannedWork
from khai.harness.cv.targets import own_kpi
from khai.harness.workflow.plans.domain import PlanFacts
from khai.harness.workflow.store import RunRecord, WorkflowStore


class Offers:
    """The gears that the plans of a site may run next."""

    def __init__(self, context: CvContext, store: WorkflowStore, models: PlanModels, gears: Gears) -> None:
        self.context, self.store, self.models, self.gears = context, store, models, gears

    def best(self, work: PlannedWork, runs: Sequence[RunRecord]) -> GearResult | None:
        """The best result of these gears. The metrics are those of the plan's first model, which every model
        for the same task also has."""
        kpi = own_kpi(self.context.host(self.models.first(work)).binding, work.gears["kpi"])
        return best_result(self.store, runs, kpi)

    def next(self, work: PlannedWork, facts: PlanFacts) -> list[Offer]:
        """The gears that may run now, in no order that means anything; none when the plan is done."""
        best = self.best(work, facts.runs)
        now = Standing(work, facts, best, _why_better(work, facts.runs, best))
        return [offer for gear in self.gears for offer in gear.offers(now) if self._is_approved(offer, now)]

    def source(self, work: PlannedWork, facts: PlanFacts, gear: str) -> str | None:
        """The gear whose best model ``gear`` goes on from (``Offer.after``). ``gear`` may have begun
        already."""
        return self.gears.of(gear).source(self.best(work, _before(facts, gear)))

    def beyond_target(self, work: PlannedWork, facts: PlanFacts, gear: str) -> bool:
        """Whether ``gear`` runs only because no small copy of a model meets every target, while the model
        itself is good enough. It must not end then with the first model that reaches the target. ``gear`` may
        have begun already."""
        before = _before(facts, gear)
        best = self.best(work, before)
        return not missed(work.targets, best) and _copies_miss(before, best)

    def _is_approved(self, offer: Offer, now: Standing) -> bool:
        """Whether the user has approved this, whatever the class of the gear says: the plan has the gear, and
        its own work runs once for each model that it may try."""
        gear = self.gears.of(offer.gear)
        if gear.takes_workflow:
            return len(now.ran(gear.name)) < now.work.max_models
        return gear.name in now.work.extra_gears


def _before(facts: PlanFacts, gear: str) -> list[RunRecord]:
    """The gears that have run before ``gear``; all of them when it has not begun."""
    return list(itertools.takewhile(lambda run: run.gear != gear, facts.runs))


def _why_better(work: PlannedWork, runs: Sequence[RunRecord], best: GearResult | None) -> str | None:
    """Why the plan could use a better model than the best one so far; None when it could not."""
    if not work.has_target:
        return None if best is not None and best.copy else "the plan has no target that says when to stop"
    if missed(work.targets, best):
        return "the target is missed"
    return "no small copy of the best model meets every target" if _copies_miss(runs, best) else None


def _copies_miss(runs: Sequence[RunRecord], best: GearResult | None) -> bool:
    """Whether KHAI has made small copies of the best model, and each of them misses something."""
    return best is not None and best.copy is None and bool(tried_copies(copies_run(runs, best)))


__all__ = ["Offers"]
