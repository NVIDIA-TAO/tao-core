# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which gears a CV plan may run next, on which model, and why.

KHAI offers, the plan supervisor decides. An offer says three things: the approved plan has the gear, there is
something for it to work with, and it has not had its turn on the same best model. Whether it is worth its
GPU-hours is no question for this module: the skill ``next-gear`` is about that.
"""

import itertools
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from khai.harness.cv.context import CvContext
from khai.harness.cv.kit import COLLECTED
from khai.harness.cv.plan.extra import ExtraGears
from khai.harness.cv.plan.models import PlanModels
from khai.harness.cv.plan.results import GearResult, best_result, missed
from khai.harness.cv.plan.spec import DATA_GEAR, HPO_GEAR, PlannedWork, kind_of
from khai.harness.cv.targets import own_kpi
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
        has_target = any(one["target"] is not None for one in work.targets.values())
        if has_target and not missed(work.targets, best):
            return []
        return [*self._other_model(work, facts, has_target), *self._search(work, facts, best, has_target)]

    def source(self, work: PlannedWork, facts: PlanFacts, gear: str) -> str | None:
        """The gear whose best model ``gear`` goes on from (``Offer.after``). ``gear`` may have begun
        already."""
        if kind_of(gear) == DATA_GEAR:
            return None
        before = itertools.takewhile(lambda run: run.gear != gear, facts.runs)
        return self.best(work, list(before)).run.gear

    def _other_model(self, work: PlannedWork, facts: PlanFacts, has_target: bool) -> Iterator[Offer]:
        """The DEFT loop with another model, as many as the user has approved."""
        tried = _of_kind(facts, DATA_GEAR)
        if not (work.is_loop and has_target and len(tried) < work.max_models):
            return
        gear = _name(DATA_GEAR, tried)
        model = self.models.another(work, facts, gear, [run.gear for run in tried])
        if model is not None:
            yield Offer(
                gear, model, None, f"the target is missed, and the plan may also try the model {model}"
            )

    def _search(
        self, work: PlannedWork, facts: PlanFacts, best: GearResult | None, has_target: bool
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
        why = "the target is missed" if has_target else "the plan has no target that says when to stop"
        yield Offer(
            _name(HPO_GEAR, ran),
            model,
            source.gear,
            f"{why}, and with other training settings the best model of {source.gear} may get better",
        )


def _of_kind(facts: PlanFacts, kind: str) -> list[RunRecord]:
    return [run for run in facts.runs if kind_of(run.gear) == kind]


def _name(kind: str, before: Sequence[RunRecord]) -> str:
    """The name of the next gear of this kind: ``data``, then ``data-2``."""
    return f"{kind}-{len(before) + 1}" if before else kind


__all__ = ["Offer", "Offers"]
