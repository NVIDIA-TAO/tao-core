# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the gears of a CV plan have brought, and how the plan stands with it.

The numbers of the evaluations decide, never an agent. A plan has met its target only when every target of
the user is measured and reached. The score of the test set has no part in it.

A gear can also make small copies of the best model. Such a copy also has the numbers of its engine, such as
how fast it is. The gear hands on only a copy that meets every target, so such a copy takes the place of the
model that it was made of, although it is a little less accurate.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from khai.core.cv.comparison import is_better
from khai.core.cv.vocab import Operation
from khai.core.workflow.names import PlanStatus, Reason, RunState
from khai.harness.cv.handed_on import BASELINE, BEST, COPIES
from khai.harness.cv.plan.spec import PlannedWork
from khai.harness.cv.report.steps import Tries, run_steps, work_of
from khai.harness.cv.rules import JUDGE_PRECISION
from khai.harness.cv.targets import MEASURED, engine_numbers, meets, wanted
from khai.harness.workflow.objects import is_artifact
from khai.harness.workflow.plans.domain import Verdict
from khai.harness.workflow.plans.work import failures_text
from khai.harness.workflow.store import FINAL, RunRecord, WorkflowStore

# Why a run ends before its work is done
CUT_SHORT = {
    Reason.BUDGET.value: "the GPU budget was used up first",
    Reason.WALL_CLOCK.value: "its time was up first",
    Reason.SUPERVISOR.value: "the plan supervisor ended it",
    Reason.USER.value: "the user stopped it",
}


@dataclass(frozen=True)
class GearResult:
    """What one gear has made so far. ``model``: the file of its best model; None for work that trains
    nothing. ``evaluation``: how good that model is on the proxy set, or for work that trains nothing the
    model that it scored; None when nothing says it. ``copy``: for a small copy of a model, all that belongs
    to it (``khai.harness.cv.formats.COPY``)."""

    run: RunRecord
    model: Mapping[str, Any] | None
    evaluation: Mapping[str, Any] | None
    copy: Mapping[str, Any] | None = None

    @property
    def metrics(self) -> Mapping[str, Any]:
        """The numbers of the evaluation, and those of the engine of a small copy."""
        engine = {} if self.copy is None else engine_numbers(self.copy["measurement"])
        return {**((self.evaluation or {}).get("metrics") or {}), **engine}


def gear_result(store: WorkflowStore, run: RunRecord) -> GearResult | None:
    """What a gear has made so far; None when that is nothing. A gear that makes small copies has made
    nothing that the plan could use, as long as no copy meets every target. But when it was the first gear of
    the plan, it has the score of the model that it copied."""
    best = (run.delivered or {}).get(BEST)
    if (copy := delivered_copy(run)) is not None:
        return GearResult(run, copy["checkpoint"], copy["evaluation"], copy)
    if best is not None:
        return GearResult(run, best, None) if is_artifact(best) else GearResult(run, best["checkpoint"], best)
    if COPIES in (run.delivered or {}):
        start = run.delivered.get(BASELINE)
        return None if start is None else GearResult(run, None, start)
    tries = [one for one in store.tries(run.run_id) if one.part != FINAL]
    steps = run_steps(store, run)
    if any(work_of(step) == JUDGE_PRECISION for step in steps.values()):
        return None  # its scores are those of copies that nobody has judged yet
    scored = Tries(tries, steps).all(Operation.EVALUATE)
    # the first score is the one of the start model, which is all there is without a best one
    evaluation = next((one.outputs["evaluation"] for one in scored if one.outputs), None)
    return GearResult(run, None, evaluation) if evaluation is not None or run.delivered else None


def delivered_copy(run: RunRecord) -> Mapping[str, Any] | None:
    """The small copy that a gear hands on as its best model; None when it hands on none."""
    best = (run.delivered or {}).get(BEST)
    return best if isinstance(best, Mapping) and "precision" in best else None


def best_result(store: WorkflowStore, runs: Sequence[RunRecord], kpi: Mapping[str, Any]) -> GearResult | None:
    """The best of all gears under ``kpi``. A result that cannot be compared with an earlier one, because
    other data scored it, does not take its place."""
    best = None
    for run in runs:
        found = gear_result(store, run)
        if found is not None and (best is None or _beats(found, best, kpi)):
            best = found
    return best


def _beats(found: GearResult, best: GearResult, kpi: Mapping[str, Any]) -> bool:
    if found.copy is not None or best.copy is not None:
        return found.copy is not None  # it meets every target, and nothing else has been measured in full
    if (found.model is None) != (best.model is None):
        return best.model is None  # the score of the start model is there anyway, and no gear has made it
    if found.evaluation is None or best.evaluation is None:
        return best.evaluation is None and found.evaluation is not None
    try:
        return is_better(best.evaluation, found.evaluation, kpi, across_models=True)
    except ValueError:
        return False


def judged_targets(
    targets: Mapping[str, Mapping[str, Any]], result: GearResult | None
) -> dict[str, dict[str, Any]]:
    """Each target with its ``value``, None when nobody has measured it, and whether it is ``met``. A plan
    without a target says what was measured, and ``met`` is None."""
    metrics = {} if result is None else result.metrics
    return {
        name: {
            **target,
            "value": metrics.get(target["metric"]),
            "met": meets(metrics.get(target["metric"]), target) if target["target"] is not None else None,
        }
        for name, target in targets.items()
    }


def missed(targets: Mapping[str, Mapping[str, Any]], result: GearResult | None) -> bool:
    """Whether a better model could bring the plan closer to its targets: there is no result yet, or one that
    was measured and falls short. A limit that no step measures, such as how fast the model is, does not
    count: another model would not change that."""
    if result is None:
        return True
    judged = judged_targets(targets, result).values()
    return any(one["met"] is False and one["value"] is not None for one in judged)


def copies_run(runs: Sequence[RunRecord], result: GearResult | None) -> RunRecord | None:
    """The gear that has judged small copies of the best model of the plan (``best_result``); None when none
    has. It comes after the gear that has made that model, or has scored the start model itself."""
    if result is None or result.copy is not None:
        return None if result is None else result.run
    later = [run for run in runs if run.number >= result.run.number and tried_copies(run)]
    return later[-1] if later else None


def tried_copies(run: RunRecord | None) -> list[Mapping[str, Any]]:
    """Every small copy that a gear has judged, with its numbers and with what it misses."""
    return list((((run.delivered if run else None) or {}).get(COPIES) or {}).get("copies") or ())


def verdict(work: PlannedWork, runs: Sequence[RunRecord], result: GearResult | None) -> Verdict:
    """How the plan stands. ``result``: the best result of its gears (``best_result``)."""
    last, judged = (runs[-1] if runs else None), judged_targets(work.targets, result)
    if result is None:
        if last is not None and last.state is RunState.ATTENTION:
            said = f"the gear {last.gear} has failed before it made anything"
            return Verdict(PlanStatus.FAILED, f"{said}: {failures_text(last.detail['failures'])}")
        said = "no gear has run" if last is None else f"the gear {last.gear} has made nothing"
        return Verdict(PlanStatus.EXHAUSTED, said)
    shown = {
        "gear": result.run.gear,
        "metrics": dict(result.metrics),
        "targets": judged,
        **({} if result.model is None else {"model": dict(result.model)}),
        **({} if result.copy is None else {"precision": result.copy["precision"]}),
    }
    goals = [one for one in judged.values() if one["target"] is not None]
    if work.is_judged and goals:
        tried = [] if result.copy is not None else tried_copies(copies_run(runs, result))
        status, reason = _judgement(goals, [misses_text(one, work.targets) for one in tried])
    else:
        status, reason = _done(last, lacks_copy=work.makes_copies and result.copy is None)
    return Verdict(status, reason, result.run.run_id, shown, to_score=result.model is not None)


def _judgement(goals: Sequence[Mapping[str, Any]], copies: Sequence[str]) -> tuple[PlanStatus, str]:
    """Whether every target is met. ``copies``: what each small copy of the model misses, when none meets them
    all. That says more than that nobody has measured the model itself."""
    missed = [one for one in goals if not one["met"]]
    status = PlanStatus.EXHAUSTED if missed else PlanStatus.CANDIDATE_FOUND
    if copies:
        missed = [one for one in missed if one["value"] is not None or one["metric"] not in MEASURED]
        none_fits = f"no small copy meets every target: {'; '.join(copies)}"
        return status, "; ".join([*map(target_text, missed), none_fits])
    return status, "; ".join(map(target_text, missed or goals))


def misses_text(copy: Mapping[str, Any], targets: Mapping[str, Mapping[str, Any]]) -> str:
    """What a small copy of the model misses, in words. ``copy``: one of ``tried_copies``."""
    numbers = {**copy["metrics"], **copy["measured"]}
    told = [
        f"{one['metric']} {_value_text(numbers.get(one['metric']))} (target: {wanted(one)})"
        for one in targets.values()
        if one["metric"] in copy["misses"] and not meets(numbers.get(one["metric"]), one)
    ]
    return f"at {copy['precision']}, {' and '.join(told)}"


def target_text(judged: Mapping[str, Any]) -> str:
    """A judged target in words."""
    return f"{judged['metric']} {_value_text(judged['value'])}, and the target is {wanted(judged)}"


def _value_text(value: float | None) -> str:
    return "was not measured" if value is None else f"is {number_text(value)}"


def number_text(value: float) -> str:
    """A measured number, such as ``0.531``, ``8.000`` or ``1,240``."""
    return f"{value:,.0f}" if abs(value) >= 100 else f"{value:.3f}"


def _done(last: RunRecord, lacks_copy: bool) -> tuple[PlanStatus, str]:
    """Whether work without a target is done: every step of it has run. A failed step stays the reason when
    somebody ends the run because of it. ``lacks_copy``: the user also wants a small copy of the model, and
    there is none."""
    if failures := last.detail.get("failures"):
        return PlanStatus.EXHAUSTED, f"the work is not complete: {failures_text(failures)}"
    if last.reason in CUT_SHORT:
        return PlanStatus.EXHAUSTED, f"the work is not complete: {CUT_SHORT[last.reason]}"
    if lacks_copy:
        return PlanStatus.EXHAUSTED, "no small copy of the model was made"
    return PlanStatus.COMPLETED, "every step has run"


__all__ = [
    "CUT_SHORT",
    "GearResult",
    "best_result",
    "copies_run",
    "delivered_copy",
    "gear_result",
    "judged_targets",
    "missed",
    "misses_text",
    "number_text",
    "target_text",
    "tried_copies",
    "verdict",
]
