# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which gears a CV plan may run next, on which model, and why.

KHAI offers, the plan supervisor decides. An offer says three things: the approved plan has the gear, there is
something for it to work with, and it has not had its turn on the same best model. Whether it is worth its
GPU-hours is no question for this module: the skill ``next-gear`` is about that.

A gear that makes a model better is offered as long as a better one could help: the best model misses a
target, or every small copy of it does. A copy loses some accuracy, so in the second case the gear has to look
for the best model that it can find (``beyond_target``). The Model Gear is offered for each best model once,
also for one that is good enough: how fast a model is shows only an engine of its copy.
"""

import itertools
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from khai.harness.cv.context import CvContext
from khai.harness.cv.handed_on import COLLECTED
from khai.harness.cv.plan.extra_gears import ExtraGears
from khai.harness.cv.plan.models import PlanModels
from khai.harness.cv.plan.results import (
    GearResult,
    best_result,
    copies_run,
    judged_targets,
    missed,
    tried_copies,
)
from khai.harness.cv.plan.spec import DATA_GEAR, HPO_GEAR, MODEL_GEAR, PlannedWork, kind_of
from khai.harness.cv.targets import MEASURED, own_kpi
from khai.harness.workflow.plans.domain import PlanFacts
from khai.harness.workflow.store import RunRecord, WorkflowStore


@dataclass(frozen=True)
class Offer:
    """A gear that may run next. ``model``: the id of the model that it works on. ``after``: the gear whose
    best model it goes on from; None for a gear that begins with a start model. ``why``: in words."""

    gear: str
    model: str
    after: str | None
    why: str


class Offers:
    """The gears that the plans of a site may run next. ``extra``: those after the Data Gear."""

    def __init__(
        self, context: CvContext, store: WorkflowStore, models: PlanModels, extra: ExtraGears
    ) -> None:
        self.context, self.store, self.models, self.extra = context, store, models, extra

    def best(self, work: PlannedWork, runs: Sequence[RunRecord]) -> GearResult | None:
        """The best result of these gears. The metrics are those of the plan's first model, which every model
        for the same task also has."""
        kpi = own_kpi(self.context.host(self.models.first(work)).binding, work.gears["kpi"])
        return best_result(self.store, runs, kpi)

    def next(self, work: PlannedWork, facts: PlanFacts) -> list[Offer]:
        """The gears that may run now; none when the plan is done."""
        if not facts.runs:
            return [Offer(DATA_GEAR, self.models.first(work), None, "the plan starts with it")]
        best = self.best(work, facts.runs)
        why = _why_better(work, facts.runs, best)
        better = (
            []
            if why is None
            else [*self._other_model(work, facts, why), *self._search(work, facts, best, why)]
        )
        return [*better, *self._copies(work, facts, best)]

    def source(self, work: PlannedWork, facts: PlanFacts, gear: str) -> str | None:
        """The gear whose best model ``gear`` goes on from (``Offer.after``). ``gear`` may have begun
        already."""
        if kind_of(gear) == DATA_GEAR:
            return None
        return self.best(work, _before(facts, gear)).run.gear

    def beyond_target(self, work: PlannedWork, facts: PlanFacts, gear: str) -> bool:
        """Whether ``gear`` runs only because no small copy of a model meets every target, while the model
        itself is good enough. It must not end then with the first model that reaches the target. ``gear`` may
        have begun already."""
        before = _before(facts, gear)
        best = self.best(work, before)
        return not missed(work.targets, best) and _copies_miss(before, best)

    def _other_model(self, work: PlannedWork, facts: PlanFacts, why: str) -> Iterator[Offer]:
        """The DEFT loop with another model, as many as the user has approved."""
        tried = _of_kind(facts, DATA_GEAR)
        if not (work.is_loop and work.has_target and len(tried) < work.max_models):
            return
        gear = _name(DATA_GEAR, tried)
        model = self.models.another(work, facts, gear, [run.gear for run in tried])
        if model is not None:
            yield Offer(gear, model, None, f"{why}, and the plan may also try the model {model}")

    def _search(
        self, work: PlannedWork, facts: PlanFacts, best: GearResult | None, why: str
    ) -> Iterator[Offer]:
        """A search for better training settings, for the best model that a Data Gear has given."""
        if HPO_GEAR not in work.extra_gears or best is None or best.evaluation is None:
            return
        source, ran = best.run, _of_kind(facts, HPO_GEAR)
        if kind_of(source.gear) != DATA_GEAR or any(run.number > source.number for run in ran):
            return
        if work.is_loop and not (source.delivered or {}).get(COLLECTED):
            return  # no round has got any data, so there is nothing to train on
        model = self.models.of(work, facts, source.gear)
        if self.extra.space(work, self.context.host(model)) is None:
            return
        yield Offer(
            _name(HPO_GEAR, ran),
            model,
            source.gear,
            f"{why}, and with other training settings the best model of {source.gear} may get better",
        )

    def _copies(self, work: PlannedWork, facts: PlanFacts, best: GearResult | None) -> Iterator[Offer]:
        """Small copies of the best model, for the GPU that it will run on."""
        if not work.makes_copies or best is None or best.evaluation is None:
            return
        if copies_run(facts.runs, best) is not None:
            return
        source = best.run.gear
        goals = [one for one in judged_targets(work.targets, best).values() if one["target"] is not None]
        unknown = [one["metric"] for one in goals if one["value"] is None and one["metric"] in MEASURED]
        if unknown:
            why = f"only an engine of a small copy shows the {' and the '.join(dict.fromkeys(unknown))}"
        else:
            why = "the user wants a small copy of the best model"
        if missed(work.targets, best):
            why += ". But the best model misses a target, and a small copy is never more accurate"
        yield Offer(
            _name(MODEL_GEAR, _of_kind(facts, MODEL_GEAR)), self.models.of(work, facts, source), source, why
        )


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


def _of_kind(facts: PlanFacts, kind: str) -> list[RunRecord]:
    return [run for run in facts.runs if kind_of(run.gear) == kind]


def _name(kind: str, before: Sequence[RunRecord]) -> str:
    """The name of the next gear of this kind: ``data``, then ``data-2``."""
    return f"{kind}-{len(before) + 1}" if before else kind


__all__ = ["Offer", "Offers"]
