# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The KPI & Config checker (decision point ``next_branch``): after every evaluation, coded rules pick
the next branch; the last branch of a run is its outcome (``RunResult.outcome``, a ``vocab.Branch``).

The KPI part resolves the run's KPI against one model, orders values and stops a graph when the KPI is
met. A KPI has one or more objectives and optional guards (``khai.core.cv.kpi``); each objective is
resolved on the metrics the model's evaluator reports, taking direction and bounds from the task profile.

The checker (step ``check``, component kind ``kpi-checker``) merges the KPI stop on ``evaluate``, the
deployment limits (the KPI's ``system`` guards) and the pool check (``no data left``). Its rules, in
order (``next_branch``); a verdict with a ``cause`` ends the run's loop (the final steps still run):

* KPI met (every objective with a target reached, every in-task guard held): ``model_gear`` when the plan
  has a deployment with limits (the data gear never measures on the target; a model-gear run's fit
  ladder does), else ``stop`` (``target_met``); both end the loop
* budget: the run's wall time is used up -> ``stop`` (``budget``)
* rounds: the last allowed round ran, or the loop's time (``RunLimits.loop_seconds``, the teacher's
  wall time) is used up -> ``data_gear`` (``max_rounds``; the running round has finished)
* data: the round selected no sample -> ``data_gear`` (``no_data_left``)
* improvement: the last ``patience`` rounds (1 by default: this round) kept no candidate
  -> ``data_gear`` (``no_gain``)
* otherwise -> ``data_gear`` without a cause: the next round runs

A ``data_gear`` outcome lets the plan add another data-gear revision (the same teacher while it improves,
else the next candidate; the CV agent's loop decides); ``stop`` ends the plan. Astra
may answer the decision point with another branch (``bound``): ``stop`` always, ``data_gear`` while the
budget lasts, ``model_gear`` when the KPI is met and the plan has deployment limits. Keep-best stays the
checkpoint choice (``checkpoints``).
"""

import time
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from khai.core.cv import kpi as M
from khai.core.cv.kpi import SYSTEM_TASK, Direction
from khai.core.cv.schema import ComponentDescriptor
from khai.core.cv.schema.decisions import NextBranchDecision
from khai.core.cv.validation import json_schema
from khai.core.cv.vocab import (
    COMPONENT_VERSION,
    Branch,
    Comparison,
    ComponentId,
    ComponentKind,
    DecisionPoint,
    ErrorCode,
    StopCause,
)
from khai.harness.cv.documents import SCHEMA_VERSION, plain
from khai.harness.cv.errors import DecisionAsk, fail
from khai.harness.cv.registries import default_tasks
from khai.harness.cv.runner.gears.common.decisions.checkpoints import register_checkpoint_selector
from khai.harness.cv.runner.gears.common.decisions.parking import Question, decide

QUESTION = "After this evaluation, which gear runs next (or does the plan stop)?"

CHECKER = ComponentId.KPI_CHECKER
# The causes that end a run's loop: the KPI, the budget, then the data-gear loop's own ends (rounds,
# data, gain).
LOOP_ENDS = (StopCause.GRAPH_COMPLETED, StopCause.ANNOTATED_POOL_EXHAUSTED, StopCause.NO_IMPROVEMENT)
STOP_CAUSES = (StopCause.KPI_TARGET_REACHED, StopCause.BUDGET_EXHAUSTED, *LOOP_ENDS)


class Comparator:
    """Orders values of one metric (``{direction, ...}``; ``ValueError`` unless the direction is
    maximize or minimize). A tie is never an improvement, so earlier results win.
    """

    def __init__(self, metric):
        if metric.get("direction") not in set(Direction):
            raise ValueError("Metric direction must be maximize or minimize")
        self.metric = deepcopy(metric)
        self.maximize = metric["direction"] == Direction.MAXIMIZE

    def better(self, candidate, incumbent):
        """Whether ``candidate`` beats ``incumbent`` in the metric's direction."""
        return candidate > incumbent if self.maximize else candidate < incumbent

    def meets(self, value, target):
        """Whether ``value`` reaches ``target`` in the metric's direction."""
        return value >= target if self.maximize else value <= target

    def sort_key(self, value):
        """Ascending sort key that places the best value first."""
        return -value if self.maximize else value

    @property
    def stop_op(self):
        """Graph stop-condition operator that means "target reached"."""
        return Comparison.GTE if self.maximize else Comparison.LTE


def _number(value, bounds, what):
    """``ValueError`` naming ``what`` unless ``value`` is a number within ``bounds`` (``[low, high]``,
    ``None`` for an open end).
    """
    low, high = bounds or (None, None)
    if (
        type(value) not in (int, float)
        or (low is not None and value < low)
        or (high is not None and value > high)
    ):
        raise ValueError(
            f"{what} must be a number within the metric bounds {list(bounds or (None, None))}"
        )


def resolve_kpi(binding, kpi=None):
    """The run's KPI on this model: objectives with task, direction and checked targets, plus guards.

    Without a KPI the primary metric is the only objective (ranking only, no target). Objectives must
    name metrics of the model's task profile (``binding.profile``); in phase 1 the evaluator reports that
    task only. ``ValueError`` for an objective on another task, a metric the model does not report, a
    direction against the task profile, a target outside the metric's bounds or a repeated metric.
    """
    spec, profile, tasks = binding.spec, binding.profile, default_tasks()
    resolved = []
    for goal in M.objectives(kpi) or [{"metric": spec.metric["id"]}]:
        task = goal.get("task", profile)
        if task != profile:
            raise ValueError(
                f"KPI objective {task}/{goal['metric']}: model {binding.model} is evaluated on "
                f"{profile} "
                "(objectives on its other tasks need the multi-task evaluator output, manifest v2)"
            )
        declared = tasks.metric(profile, goal["metric"])
        if declared is None or goal["metric"] not in spec.metrics:
            raise ValueError(
                f"KPI metric {goal['metric']} is not reported for {profile}; "
                f"use one of {list(spec.metrics)}"
            )
        if goal.get("direction", declared["direction"]) != declared["direction"]:
            raise ValueError(
                f"KPI metric {goal['metric']} is {declared['direction']}d by the task profile"
            )
        objective = {"task": profile, "metric": goal["metric"], "direction": declared["direction"]}
        if goal.get("target") is not None:
            _number(goal["target"], declared.get("bounds"), f"KPI target for {goal['metric']}")
            objective["target"] = goal["target"]
        resolved.append(objective)
    if len({o["metric"] for o in resolved}) != len(resolved):
        raise ValueError("Each KPI metric may appear once")
    guards = deepcopy((kpi or {}).get("guards") or [])
    return {"objectives": resolved, **({"guards": guards} if guards else {})}


def kpi_stop(kpi):
    """The KPI checker as one graph ``stop_if`` entry: every target reached and every in-task guard held.

    ``kpi`` is a resolved KPI (``resolve_kpi``). No objective with a target: no stop condition.
    """
    conditions = [
        {"path": ["metrics", o["metric"]], "op": Comparator(o).stop_op, "value": o["target"]}
        for o in kpi["objectives"]
        if o.get("target") is not None
    ]
    if not conditions:
        return []
    task = kpi["objectives"][0]["task"]
    for guard in kpi.get("guards", ()):
        if guard.get("task", task) == task:
            conditions += [
                {"path": ["metrics", guard["metric"]], "op": op, "value": guard[key]}
                for key, op in (("max", Comparison.LTE), ("min", Comparison.GTE))
                if key in guard
            ]
    return [{"all": conditions, "reason": StopCause.KPI_TARGET_REACHED}]


# ---- the KPI & Config checker
# ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Progress:
    """Where the loop is when the checker runs: the round (0 = the baseline) of ``rounds``, each
    round's keep-best outcome (``kept``), the latest selection's sample count (``None``: no selection
    yet), the run's wall time left in seconds (``None``: no wall-time budget) and the loop's time
    left in seconds (``None``: no loop limit) and how many rounds in a row may end without a kept
    checkpoint before the loop stops (``patience``).
    """

    round: int
    rounds: int
    kept: Sequence[bool] = ()
    selected: int | None = None
    time_left_s: float | None = None
    loop_time_left_s: float | None = None
    patience: int = 1


@dataclass(frozen=True)
class Check:
    """What the checker reads: the resolved KPI, the evaluation's metrics, the plan's deployment
    (``None``: none) and the loop's progress.
    """

    kpi: Mapping[str, Any]
    metrics: Mapping[str, float]
    deployment: Mapping[str, Any] | None
    progress: Progress


def kpi_met(check):
    """Every objective with a target (at least one) reached and every in-task guard held on the
    evaluation.
    """
    task = check.kpi["objectives"][0]["task"]
    in_task = [
        dict(guard, task=guard.get("task", task))
        for guard in check.kpi.get("guards", ())
        if guard.get("task") != SYSTEM_TASK
    ]
    return M.meets(
        {task: dict(check.metrics)}, {"objectives": check.kpi["objectives"], "guards": in_task}
    )


def deployment_limits(check):
    """The deployment limits the model gear must meet: the KPI's ``system`` guards, when the plan has
    a deployment.
    """
    if check.deployment is None:
        return []
    return [guard for guard in check.kpi.get("guards", ()) if guard.get("task") == SYSTEM_TASK]


def _budget_spent(progress):
    """Whether the run's wall-time budget is used up (never without a budget)."""
    return progress.time_left_s is not None and progress.time_left_s <= 0


def _loop_end(progress):
    """``(cause, reason)`` when the data-gear loop cannot go on (rounds, loop time, data,
    improvement), else None. A used-up loop time ends the loop as its last round would: no StopCause
    names it, and the reason says it.
    """
    if progress.rounds and progress.round >= progress.rounds:
        return StopCause.GRAPH_COMPLETED, f"round {progress.round} was the last of {progress.rounds}"
    if progress.loop_time_left_s is not None and progress.loop_time_left_s <= 0:
        return StopCause.GRAPH_COMPLETED, f"the loop's time is used up after round {progress.round}"
    if progress.selected == 0:
        return StopCause.ANNOTATED_POOL_EXHAUSTED, "the round selected no sample: no data left"
    misses = _trailing_misses(progress.kept)
    if misses and misses >= progress.patience:
        rounds = (
            "the round's candidate was" if misses == 1 else f"the last {misses} rounds' candidates were"
        )
        return StopCause.NO_IMPROVEMENT, f"{rounds} not better than the kept checkpoint"
    return None


def _trailing_misses(kept):
    """How many of the latest rounds in a row kept no candidate."""
    misses = 0
    for accepted in reversed(kept):
        if accepted:
            break
        misses += 1
    return misses


def _verdict(branch, cause, reason):
    """A checker verdict ``{branch, cause, reasons}``."""
    return {"branch": branch, "cause": cause, "reasons": [reason]}


def next_branch(check):
    """The coded recommendation: ``{branch, cause, reasons}`` (``cause``: the stop cause that ends the
    loop, "" while another round runs).
    """
    if kpi_met(check):
        if deployment_limits(check):
            return _verdict(
                Branch.MODEL_GEAR,
                StopCause.KPI_TARGET_REACHED,
                "KPI met; the deployment limits are measured by a model-gear revision",
            )
        return _verdict(
            Branch.STOP, StopCause.KPI_TARGET_REACHED, "KPI met and no deployment limit to meet"
        )
    if _budget_spent(check.progress):
        return _verdict(Branch.STOP, StopCause.BUDGET_EXHAUSTED, "the run's wall-time budget is used up")
    end = _loop_end(check.progress)
    if end:
        return _verdict(Branch.DATA_GEAR, *end)
    return _verdict(Branch.DATA_GEAR, "", "KPI not met; another data-gear round is allowed")


def allowed_branches(check):
    """The branches an answer may choose: stop always; the data gear while the budget lasts; the model
    gear when the KPI is met and the plan has deployment limits.
    """
    allowed = {Branch.STOP}
    if not _budget_spent(check.progress):
        allowed.add(Branch.DATA_GEAR)
    if kpi_met(check) and deployment_limits(check):
        allowed.add(Branch.MODEL_GEAR)
    return allowed


def bound(check, answer):
    """An answer to ``next_branch`` (``NextBranchDecision``), validated against the coded rules: the
    coded verdict when the answer agrees with it, else a verdict on the answer's branch with its
    rationale and the cause the rules give that branch. Fails ``invalid_arguments`` for a branch
    ``allowed_branches`` rules out.
    """
    NextBranchDecision.check(answer, "next_branch answer")
    branch, recommended = Branch(answer["branch"]), next_branch(check)
    if branch not in allowed_branches(check):
        fail(
            ErrorCode.INVALID_ARGUMENTS,
            f"next_branch answer {branch.value} is not allowed here: {recommended['reasons'][0]}",
            remediation=f"Answer one of {sorted(b.value for b in allowed_branches(check))}",
        )
    if branch == recommended["branch"]:
        return recommended
    rationale = answer.get("rationale") or "answered"
    if branch == Branch.STOP:  # the answer ends the plan while the rules would go on
        return _verdict(
            branch,
            StopCause.KPI_TARGET_REACHED if kpi_met(check) else StopCause.NO_IMPROVEMENT,
            rationale,
        )
    # Another round, or another data-gear revision when the loop cannot go on
    if branch == Branch.DATA_GEAR:
        return _verdict(branch, (_loop_end(check.progress) or ("",))[0], rationale)
    return _verdict(branch, StopCause.KPI_TARGET_REACHED, rationale)


def branch_stops():
    """The checker's ``stop_if`` entries: a verdict with a cause ends the run's loop with that
    cause (its branch is the run's outcome).
    """
    return [
        {"path": ["cause"], "op": Comparison.EQ, "value": cause, "reason": cause}
        for cause in STOP_CAUSES
    ]


def _check(request, context):
    """The ``Check`` of a checker request; the wall time and loop time left come from the run's
    deadlines (``context.control``).
    """
    progress = request.get("progress", {})
    control = context.control
    deadline = control.deadline if control is not None else None
    loop_deadline = control.loop_deadline if control is not None else None
    return Check(
        request["kpi"],
        request["evaluation"]["metrics"],
        request.get("deployment"),
        Progress(
            progress.get("round", 0),
            progress.get("rounds", 0),
            tuple(progress.get("kept", ())),
            progress.get("selected"),
            None if deadline is None else deadline - time.time(),
            None if loop_deadline is None else loop_deadline - time.time(),
            progress.get("patience", 1),
        ),
    )


class KpiChecker:
    """The checker as a component: the coded recommendation, or a submitted answer bounded by the
    rules.
    """

    descriptor = ComponentDescriptor(
        id=CHECKER,
        version=COMPONENT_VERSION,
        kind=ComponentKind.KPI_CHECKER,
        description="KPI & Config checker: pick the next branch after an evaluation.",
    )

    def invoke_with_context(self, request, context):
        """The round's verdict: a parked decision's answer within the coded bounds, or the coded
        next branch (the recommendation when the request asks).
        """
        check = _check(request, context)
        verdict = decide(
            request,
            context,
            Question(
                QUESTION,
                DecisionAsk(
                    DecisionPoint.NEXT_BRANCH.value,
                    json_schema(NextBranchDecision),
                    # An answer under the schema: plain JSON with its schema version.
                    {"schema_version": SCHEMA_VERSION, **plain(next_branch(check))},
                    {"evaluation": request["evaluation"]},
                ),
                lambda answer: bound(check, answer),
            ),
        )
        return {"schema_version": SCHEMA_VERSION, **verdict}


def register_checkers(registry):
    """Register the gear-independent decisions: the KPI & Config checker and keep-best."""
    registry.register(KpiChecker())
    register_checkpoint_selector(registry)
