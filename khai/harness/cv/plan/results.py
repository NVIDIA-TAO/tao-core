# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the gears of a CV plan have brought, and how the plan stands with it.

The numbers of the evaluations decide, never an agent. A plan has met its target only when every target of
the user is measured and reached. The score of the test set has no part in it.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from khai.core.cv.comparison import is_better
from khai.core.cv.vocab import Operation
from khai.core.workflow.names import PlanStatus, Reason, RunState
from khai.harness.cv.handed_on import BEST
from khai.harness.cv.plan.spec import PlannedWork
from khai.harness.cv.report.steps import Tries, run_steps
from khai.harness.cv.targets import meets, wanted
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
    model that it scored; None when nothing says it."""

    run: RunRecord
    model: Mapping[str, Any] | None
    evaluation: Mapping[str, Any] | None

    @property
    def metrics(self) -> Mapping[str, Any]:
        """The numbers of the evaluation."""
        return dict((self.evaluation or {}).get("metrics") or {})


def gear_result(store: WorkflowStore, run: RunRecord) -> GearResult | None:
    """What a gear has made so far; None when that is nothing."""
    best = (run.delivered or {}).get(BEST)
    if best is not None:
        return GearResult(run, best, None) if is_artifact(best) else GearResult(run, best["checkpoint"], best)
    tries = [one for one in store.tries(run.run_id) if one.part != FINAL]
    scored = Tries(tries, run_steps(store, run)).all(Operation.EVALUATE)
    # the first score is the one of the start model, which is all there is without a best one
    evaluation = next((one.outputs["evaluation"] for one in scored if one.outputs), None)
    return GearResult(run, None, evaluation) if evaluation is not None or run.delivered else None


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
    }
    goals = [one for one in judged.values() if one["target"] is not None]
    if work.is_judged and goals:
        status, reason = _judgement(goals)
    else:
        status, reason = _done(last)
    return Verdict(status, reason, result.run.run_id, shown, to_score=result.model is not None)


def _judgement(goals: Sequence[Mapping[str, Any]]) -> tuple[PlanStatus, str]:
    """Whether every target is met."""
    missed = [one for one in goals if not one["met"]]
    status = PlanStatus.EXHAUSTED if missed else PlanStatus.CANDIDATE_FOUND
    return status, "; ".join(map(target_text, missed or goals))


def target_text(judged: Mapping[str, Any]) -> str:
    """A judged target in words."""
    return f"{judged['metric']} {_value_text(judged['value'])}, and the target is {wanted(judged)}"


def _value_text(value: float | None) -> str:
    return "was not measured" if value is None else f"is {number_text(value)}"


def number_text(value: float) -> str:
    """A measured number, such as ``0.531``, ``8.000`` or ``1,240``."""
    return f"{value:,.0f}" if abs(value) >= 100 else f"{value:.3f}"


def _done(last: RunRecord) -> tuple[PlanStatus, str]:
    """Whether work without a target is done: every step of it has run. A failed step stays the reason when
    somebody ends the run because of it."""
    if failures := last.detail.get("failures"):
        return PlanStatus.EXHAUSTED, f"the work is not complete: {failures_text(failures)}"
    if last.reason in CUT_SHORT:
        return PlanStatus.EXHAUSTED, f"the work is not complete: {CUT_SHORT[last.reason]}"
    return PlanStatus.COMPLETED, "every step has run"


__all__ = [
    "CUT_SHORT",
    "GearResult",
    "best_result",
    "gear_result",
    "judged_targets",
    "missed",
    "number_text",
    "target_text",
    "verdict",
]
