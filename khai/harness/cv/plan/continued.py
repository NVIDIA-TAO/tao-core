# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A new CV plan that goes on from one that has ended: what the user should know before they approve it.

The new plan does not repeat a finished step, so it does only what is new in its request. It is easy to ask
for nothing new by mistake: a loop that has stopped because its last round brought no better model stops there
again, however many more rounds it may run. So KHAI goes through the gears of the earlier plan with the new
request, and warns when the new plan would stop where the earlier one has stopped.
"""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from typing import Any

from khai.core.workflow.names import PlanStatus, Reason
from khai.harness.cv.handed_on import BEST
from khai.harness.cv.kit import HYPERPARAMETERS
from khai.harness.cv.plan.changes import differences, same_steps
from khai.harness.cv.plan.copies import PRECISIONS
from khai.harness.cv.plan.offers import Offers
from khai.harness.cv.plan.results import gear_result, judged_targets, missed, tried_copies
from khai.harness.cv.plan.spec import DATA_GEAR, HPO_GEAR, MODEL_GEAR, PATIENCE, PlannedWork, kind_of
from khai.harness.cv.plan.texts import why
from khai.harness.cv.plan.values import TRAINING_STEPS, TRIALS
from khai.harness.cv.report.delivery import stop_name
from khai.harness.cv.targets import MEASURED, meets
from khai.harness.workflow.plans.domain import PlanFacts
from khai.harness.workflow.store import OPEN, STOPPED_ROUND, RoundRecord, RunRecord

NOTHING_NEW, OTHER_GPU_COUNT = "nothing_new", "gpu_count_changed"
_COPY_STEPS = "model-"  # how the step cards begin that only the Model Gear uses
# What it takes to get further after a gear that had nothing left to do
_NOTHING_LEFT = {
    Reason.COMPLETED.value: "other work, data or settings",
    "no_failures": "other data, or another analysis of the failures",
    "needs_review": "deft_mining.routed_kinds with the kinds of failure that had no rule",
    "no_data_left": "other images in the data pool",
    "no_settings_left": "other settings for the search to try (gears.hpo.space)",
}


class Continuation:
    """A new plan beside the ended one, ``before``, that it goes on from. ``old``, ``new``: the work of each.
    ``offers``: which gears a plan may run, on the site as it is now."""

    def __init__(self, offers: Offers, before: PlanFacts, old: PlannedWork, new: PlannedWork) -> None:
        self.offers, self.store = offers, offers.store
        self.before, self.old, self.new = before, old, new

    def facts(self) -> dict[str, Any]:
        """How far the earlier plan has come: its ``gears``, each with the rounds that have run to their end,
        and the ``best`` scores on the proxy set. ``different``: what the new request changes, in words."""
        best = judged_targets(self.new.targets, self.offers.best(self.old, self.before.runs))
        return {
            "gears": [self._gear(run) for run in self.before.runs],
            "best": {one["metric"]: one["value"] for one in best.values() if one["value"] is not None},
            "different": differences(self.old, self.new),
        }

    def _gear(self, run: RunRecord) -> dict[str, Any]:
        rounds, said = self.store.rounds(run.run_id), "a step of it has failed"
        if run.reason is not None:
            said = why(stop_name(self.old, run.gear, run.reason), self.old)
        ran = {"rounds": _complete(rounds)} if rounds else {}
        return {"gear": run.gear, **ran, "reason": run.reason, "why": said}

    def warnings(self) -> Iterator[dict[str, Any]]:
        """What the user should know before they approve the new plan."""
        plan_id, was, now = self.before.plan.plan_id, self.old.gpus, self.new.gpus
        if was != now and self.before.runs:
            yield {
                "code": OTHER_GPU_COUNT,
                "message": f"Each step of {plan_id} had {_count(was, 'GPU')}, and a step of the new plan gets"
                f" {_count(now, 'GPU')}. So the new plan has to do every step on a GPU again. It can use the"
                f" finished ones with gpu_count {was}.",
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
            found[run.gear] = self._of_gear(run)
            if not found[run.gear]:
                return None
        return None if self._offered(runs) else found

    def _offered(self, runs: tuple[RunRecord, ...]) -> list[str]:
        """The gears that the new plan may run after these ones of the earlier plan."""
        return [one.gear for one in self.offers.next(self.new, replace(self.before, runs=runs))]

    def _of_gear(self, run: RunRecord) -> list[str]:
        """What the new request would have to say so that one gear gets further. Empty: it does."""
        kind = kind_of(run.gear)
        if kind == MODEL_GEAR:
            return self._of_copies(run)
        if not (same_steps(self.old, self.new) if kind == DATA_GEAR else self._same_search()):
            return []
        if run.reason in _NOTHING_LEFT:
            return [_NOTHING_LEFT[run.reason]]
        ran = _complete(self.store.rounds(run.run_id))
        most = self.new.rounds if kind == DATA_GEAR else self.new.extra_gears[HPO_GEAR][TRIALS]
        needs = [] if most > ran else [f"more than {_count(ran, 'round' if kind == DATA_GEAR else 'trial')}"]
        if run.reason == "no_gain" and self.new.patience <= self.old.patience:
            needs.append(f"decisions.{PATIENCE} above {self.old.patience}")
        met = not missed(self.new.targets, gear_result(self.store, run))
        if run.reason == "target_met" and self.new.has_target and met:
            needs.append("a harder target")
        return needs

    def _same_search(self) -> bool:
        """Whether a search for better training settings tries the same, however often."""
        old, new = (
            {name: value for name, value in work.extra_gears[HPO_GEAR].items() if name != TRIALS}
            for work in (self.old, self.new)
        )
        return old == new

    def _of_copies(self, run: RunRecord) -> list[str]:
        """The same for small copies of the model. The new plan goes through its precisions until a copy meets
        every target, or until one is not accurate enough (``khai.harness.cv.model.ladder``)."""
        tried, taken = {one["precision"]: one for one in tried_copies(run)}, None
        for precision in self.new.extra_gears[MODEL_GEAR][PRECISIONS]:
            if precision not in tried:
                return []
            numbers = {**tried[precision]["metrics"], **tried[precision]["measured"]}
            goals = [one for one in self.new.targets.values() if one["target"] is not None]
            misses = {one["metric"] for one in goals if not meets(numbers.get(one["metric"]), one)}
            if not misses:
                taken = precision
            if not misses or misses - set(MEASURED):
                break
        before = ((run.delivered or {}).get(BEST) or {}).get("precision")
        return ["other targets, or another precision"] if taken in (None, before) else []


def kept_settings(
    settings: Mapping[str, Mapping[str, Any]], old: PlannedWork, new: PlannedWork
) -> dict[str, dict[str, Any]]:
    """The ``settings`` that the user has agreed to while the plan ``old`` ran, by step card, as far as they
    also hold for the plan ``new``, which takes its place or goes on from it. The newer request comes first: a
    setting for a model, a method, a deployment or a step of the site's own skills holds only while the
    request says the same about that."""

    def same(*blocks: str) -> bool:
        return all(_block(old, name) == _block(new, name) for name in blocks)

    model, kept = same("model"), {}
    for card, given in settings.items():
        if card in old.extra_steps:
            if new.extra_steps.get(card) != old.extra_steps[card]:
                continue
        elif card in TRAINING_STEPS:
            holds = {"epochs": model and old.epochs == new.epochs, HYPERPARAMETERS: model}
            given = {name: value for name, value in given.items() if holds.get(name)}
        elif not (model and same("methods")):
            continue
        elif card.startswith(_COPY_STEPS) and not (new.makes_copies and same("deployment")):
            continue
        if given:
            kept[card] = dict(given)
    return kept


# ---- helpers -----------------------------------------------------------------------------------------------
def _block(work: PlannedWork, name: str) -> Any:
    """A block of a request; how many models it may try says nothing about the first one."""
    block = work.task.get(name) or {}
    return {key: value for key, value in block.items() if key != "max_candidates"}


def _complete(rounds: Sequence[RoundRecord]) -> int:
    """How many rounds have run to their end. The loop can stop in the middle of one, and then the ones that
    run beside it are cut off too."""
    for one in rounds:
        if one.state == STOPPED_ROUND:
            return one.round if one.stop["step"] else one.round - 1
    return sum(one.state != OPEN for one in rounds)


def _count(number: int, thing: str) -> str:
    return f"{number} {thing}{'' if number == 1 else 's'}"


__all__ = ["Continuation", "NOTHING_NEW", "OTHER_GPU_COUNT", "kept_settings"]
