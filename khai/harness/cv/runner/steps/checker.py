# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The KPI & Config checker (decision point ``next_branch``): after every evaluation, coded rules say
what is still unmet; the last verdict of a run is its outcome (``RunResult.outcome``, a ``vocab.Branch``;
``RunResult.verdict`` carries the verdict whole). The checker never names a gear: which gear works on what
is unmet is the plan supervisor's choice among the gears whose ``gear.yaml`` ``addresses`` names it.

The KPI part resolves the run's KPI against one model, orders values and stops a graph when the KPI is
met. A KPI has one or more objectives and optional guards (``khai.core.cv.kpi``); each objective is
resolved on the metrics the model's evaluator reports, taking direction and bounds from the task profile.

The checker (component kind ``kpi-checker``; the step type that calls it is a declaration) merges
the KPI stop on ``evaluate``, the deployment limits (the KPI's ``system`` guards) and the pool
check (``no data left``). A verdict is
``{branch, cause, reasons, unmet}``: ``unmet`` lists, by metric, the objectives whose target the
evaluation does not reach and the guards that do not hold (``unmet``). Its rules, in order
(``next_branch``); a verdict with a ``cause`` ends the run's loop (the final steps still run):

* KPI met (every objective with a target reached, every in-task guard held): ``system_unmet`` when the
  plan has a deployment with limits (no evaluation measures on the target), else ``stop``
  (``target_met``); both end the loop
* budget: the run's wall time is used up -> ``stop`` (``budget``)
* rounds: the last allowed round ran, or the loop's time (``RunLimits.loop_seconds``) is used up
  -> ``task_unmet`` (``max_rounds``; the running round has finished)
* data: the round selected no sample -> ``task_unmet`` (``no_data_left``)
* improvement: the last ``patience`` rounds (1 by default: this round) kept no candidate
  -> ``task_unmet`` (``no_gain``)
* otherwise -> ``task_unmet`` without a cause: the next round runs

A ``task_unmet`` or ``system_unmet`` outcome leaves the plan something to work on (a next stage of a gear
that addresses it, or the next model; the plan supervisor decides); ``stop`` ends the plan. Astra may
answer the decision point with another branch (``bound``): ``stop`` always, ``task_unmet`` while the
budget lasts, ``system_unmet`` when the KPI is met and the plan has deployment limits. Keep-best stays
the checkpoint choice (``checkpoints``).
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
from khai.harness.cv.runner.steps.keep_best import register_checkpoint_selector
from khai.harness.cv.runner.steps.parking import Question, decide

QUESTION = "After this evaluation, what is still unmet: the task's KPI, a deployment limit, or nothing?"

# The causes that end a run's loop: the KPI, the budget, then the loop's own ends (rounds, data, gain).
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
    spec, profile = binding.spec, binding.profile
    tasks = getattr(binding, "tasks", None) or default_tasks()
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


def _in_task_guards(check):
    """The KPI's guards on the model's task (every guard that is not a ``system`` one), each with its
    task filled in.
    """
    task = check.kpi["objectives"][0]["task"]
    return [
        dict(guard, task=guard.get("task", task))
        for guard in check.kpi.get("guards", ())
        if guard.get("task") != SYSTEM_TASK
    ]


def kpi_met(check):
    """Every objective with a target (at least one) reached and every in-task guard held on the
    evaluation.
    """
    task = check.kpi["objectives"][0]["task"]
    return M.meets(
        {task: dict(check.metrics)},
        {"objectives": check.kpi["objectives"], "guards": _in_task_guards(check)},
    )


def deployment_limits(check):
    """The deployment limits still to meet: the KPI's ``system`` guards, when the plan has a
    deployment.
    """
    if check.deployment is None:
        return []
    return [guard for guard in check.kpi.get("guards", ()) if guard.get("task") == SYSTEM_TASK]


def unmet(check):
    """What the evaluation leaves unmet, by metric: ``objectives`` (the objectives with a target it
    does not reach) and ``guards`` (the in-task guards it breaks, then every deployment limit: no
    evaluation measures on the deployment target, so a limit is unmet until a stage measures it).
    """
    metrics = {check.kpi["objectives"][0]["task"]: dict(check.metrics)}
    objectives = [
        objective["metric"]
        for objective in check.kpi["objectives"]
        if objective.get("target") is not None and not M.reached(metrics, objective)
    ]
    broken = [guard for guard in _in_task_guards(check) if not M.guards_hold(metrics, [guard])]
    guards = [guard["metric"] for guard in (*broken, *deployment_limits(check))]
    return {"objectives": objectives, "guards": guards}


def _budget_spent(progress):
    """Whether the run's wall-time budget is used up (never without a budget)."""
    return progress.time_left_s is not None and progress.time_left_s <= 0


def _loop_end(progress):
    """``(cause, reason)`` when the run's loop cannot go on (rounds, loop time, data,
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


def _verdict(check, branch, why):
    """A checker verdict ``{branch, cause, reasons, unmet}``; ``why`` is ``(cause, reason)``."""
    cause, reason = why
    return {"branch": branch, "cause": cause, "reasons": [reason], "unmet": unmet(check)}


def next_branch(check):
    """The coded recommendation: ``{branch, cause, reasons, unmet}`` (``cause``: the stop cause that
    ends the loop, "" while another round runs).
    """
    met = StopCause.KPI_TARGET_REACHED
    if kpi_met(check):
        if deployment_limits(check):
            reason = "KPI met; the deployment limits are still to be measured and met"
            return _verdict(check, Branch.SYSTEM_UNMET, (met, reason))
        return _verdict(check, Branch.STOP, (met, "KPI met and no deployment limit to meet"))
    if _budget_spent(check.progress):
        spent = (StopCause.BUDGET_EXHAUSTED, "the run's wall-time budget is used up")
        return _verdict(check, Branch.STOP, spent)
    end = _loop_end(check.progress)
    if end:
        return _verdict(check, Branch.TASK_UNMET, end)
    return _verdict(check, Branch.TASK_UNMET, ("", "KPI not met; another round is allowed"))


def allowed_branches(check):
    """The branches an answer may choose: stop always; the task's KPI unmet while the budget lasts;
    a deployment limit unmet when the KPI is met and the plan has deployment limits.
    """
    allowed = {Branch.STOP}
    if not _budget_spent(check.progress):
        allowed.add(Branch.TASK_UNMET)
    if kpi_met(check) and deployment_limits(check):
        allowed.add(Branch.SYSTEM_UNMET)
    return allowed


def bound(check, answer):
    """An answer to ``next_branch`` (``NextBranchDecision``), validated against the coded rules: the
    coded verdict when the answer agrees with it, else a verdict on the answer's branch with its
    rationale and the cause the rules give that branch. An answer stored under an earlier branch
    name reads as the present one (``vocab.BRANCH_READ_AS``). Fails ``invalid_arguments`` for a
    branch ``allowed_branches`` rules out.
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
        cause = StopCause.KPI_TARGET_REACHED if kpi_met(check) else StopCause.NO_IMPROVEMENT
        return _verdict(check, branch, (cause, rationale))
    # Another round, or a task-unmet outcome when the loop cannot go on
    if branch == Branch.TASK_UNMET:
        return _verdict(check, branch, ((_loop_end(check.progress) or ("",))[0], rationale))
    return _verdict(check, branch, (StopCause.KPI_TARGET_REACHED, rationale))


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
        id=ComponentId.KPI_CHECKER,
        version=COMPONENT_VERSION,
        kind=ComponentKind.KPI_CHECKER,
        description="KPI & Config checker: say what is still unmet after an evaluation.",
    )

    def invoke_with_context(self, request, context):
        """The round's verdict: a parked decision's answer within the coded bounds, or the coded
        verdict (the recommendation when the request asks).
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
