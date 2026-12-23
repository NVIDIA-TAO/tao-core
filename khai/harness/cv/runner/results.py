# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Results: what the runner records about a run from its saved state (numbers and metadata only).

One definition for whatever reports a run (the gear session that ran it): the run's contract status,
its KPI status and its RunResult payload (``khai.core.cv.schema.RunResult``).
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from khai.core.cv import kpi as M
from khai.core.cv.kpi import SEALED_SYSTEM_METRICS, SYSTEM_TASK
from khai.core.cv.runs import RunStatus
from khai.core.cv.schema import RunResult
from khai.core.cv.schema.facets import envelope_of
from khai.core.cv.vocab import (
    Branch,
    KpiStatus,
    Part,
    Role,
    RunResultStatus,
    RunState,
    StepState,
    StopCause,
    StopReason,
    stop_reason,
)
from khai.core.cv.workflows.declarations import declarations
from khai.harness.cv.documents import SCHEMA_VERSION

# The engine status -> the khai.core RunStatus a host sees (a stopped run succeeded early).
RUN_STATUS = {
    RunState.READY: RunStatus.READY.value,
    RunState.RUNNING: RunStatus.RUNNING.value,
    RunState.PAUSED: RunStatus.PAUSED.value,
    RunState.AWAITING_REVIEW: RunStatus.AWAITING_DECISION.value,
    RunState.NEEDS_RECOVERY: RunStatus.FAILED.value,
    RunState.SUCCEEDED: RunStatus.SUCCEEDED.value,
    RunState.STOPPED: RunStatus.SUCCEEDED.value,
    RunState.CANCELLED: RunStatus.CANCELLED.value,
    RunState.FAILED: RunStatus.FAILED.value,
}


def contract_status(run):
    """The khai.core RunStatus of an engine run."""
    return RUN_STATUS[RunState(run["status"])]


def kpi_status(kpi, metrics, status):
    """``met`` when the best proxy metrics meet the KPI, ``unmet`` when a finished run with targets
    does not, ``not_evaluated`` otherwise (no targets, or the run did not succeed).
    """
    targets = any(objective.get("target") is not None for objective in M.objectives(kpi))
    if not targets or status != RunResultStatus.SUCCEEDED:
        return KpiStatus.NOT_EVALUATED.value
    return (KpiStatus.MET if M.meets(metrics, kpi) else KpiStatus.UNMET).value


def usage_by_part(run, defaults):
    """Seconds and completed / skipped steps per workflow part (``vocab.Part``), so each part of the
    loop is scored. Steps outside a workflow (a sealed benchmark graph) count under ``round``.
    """
    usage, decimals = {}, defaults["display"]["seconds_decimals"]
    for step in run["graph"]["steps"]:
        state = run["steps"][step["id"]]
        part = usage.setdefault(
            step.get("part", Part.ROUND.value),
            {"seconds": 0.0, "completed": 0, "skipped": 0, "failed": 0},
        )
        if state["status"] == StepState.COMPLETED:
            part["completed"] += 1
            part["seconds"] = round(part["seconds"] + (state.get("duration_seconds") or 0.0), decimals)
        elif state["status"] == StepState.SKIPPED:
            part["skipped"] += 1
        elif state["status"] == StepState.FAILED:
            part["failed"] += 1
    return usage


# The engine's stops that end the plan whatever the last checker verdict was: a resource ran out
# or the user stopped it.
PLAN_STOPS = frozenset(
    {
        StopCause.BUDGET_EXHAUSTED,
        StopCause.WALL_CLOCK_EXHAUSTED,
        StopCause.CANCEL_REQUESTED,
    }
)


@dataclass(frozen=True)
class Stop:
    """Why a run stopped: the ``cause`` the engine recorded (its own, ``vocab.StopCause``, or a
    gear's text) and the contract ``reason`` reported for it (``vocab.StopReason``; "" for none).
    """

    cause: str
    reason: str

    @classmethod
    def of(cls, run: Mapping[str, Any]) -> "Stop":
        """The stop of ``run``: an engine cause's reason is the engine's (``vocab.stop_reason``),
        a gear's the one its ``gear.yaml`` ``stops`` declares (the installed declarations).
        """
        cause = str(run.get("reason") or "")
        return cls(cause, stop_reason(cause) or declarations().stop_reasons().get(cause, ""))

    @property
    def ends_plan(self) -> bool:
        """Whether the stop ends the plan: an engine plan stop (``PLAN_STOPS``), or a gear's own
        stop whose declared reason is ``needs_review`` (a person must review).
        """
        if self.cause in PLAN_STOPS:
            return True
        own = self.cause not in StopCause.values()
        return own and self.reason == StopReason.NEEDS_REVIEW


def checker_verdict(results):
    """The KPI & Config checker's last verdict among the run's step ``results`` (in step order), as
    the checker gave it (``{branch, cause, reasons, unmet}``); None when no checker ran.
    """
    verdicts = [
        result
        for result in results
        if isinstance(result, dict)
        and "branch" in (envelope := envelope_of(result)).payload
        and "cause" in envelope.payload
    ]
    return verdicts[-1] if verdicts else None


def outcome(results, stop, met):
    """The run's outcome (``vocab.Branch``) from the run's step ``results`` (in step order), its
    ``stop`` (``Stop``) and its KPI status (``met``): ``stop`` after a stop that ends the plan
    (``Stop.ends_plan``), else the last KPI & Config checker verdict's branch; without a checker,
    ``stop`` when the KPI is met or nothing was evaluated (no stage or model can improve what was
    not measured), and ``task_unmet`` otherwise (another stage or model may still meet it).
    """
    if stop.ends_plan:
        return Branch.STOP.value
    verdict = checker_verdict(results)
    if verdict is not None:
        return Branch(envelope_of(verdict).payload["branch"]).value
    evaluated = any(isinstance(result, dict) and "metrics" in result for result in results)
    return (
        Branch.STOP if met == KpiStatus.MET or not evaluated else Branch.TASK_UNMET
    ).value


def deployment_measurement(results, checkpoint):
    """The ``system`` metrics a deployment check measured on ``checkpoint`` (the run's best; the
    latest such check), or None: a run reports latency / memory only for the checkpoint it reports
    metrics for. A check measured on another device than the deployment's (``target.estimated``)
    is not a measurement of the deployment, so its guards stay unjudged.
    """
    if checkpoint is None:
        return None
    checks = [
        envelope
        for result in results
        if isinstance(result, dict)
        and "holds" in (envelope := envelope_of(result)).payload
        and envelope.payload.get("measured")
        and (envelope.artifacts.get("checkpoint") or {}).get("sha256") == checkpoint["sha256"]
        and not (envelope.payload.get("target") or {}).get("estimated")
    ]
    return dict(checks[-1].payload["measured"]) if checks else None


@dataclass(frozen=True)
class ResultScope:
    """Whose result it is: the run spec, the model's task, the spec's KPI resolved on the model
    (``decisions.common.resolve_kpi``: each objective's task and direction filled in) and the role its
    evaluations score (the proxy set; the benchmark for the plan's sealed run).
    """

    spec: Mapping[str, Any]
    task: str
    kpi: Any
    defaults: Mapping[str, Any]
    role: str = Role.PROXY.value


TRAINER_PREFIX = "train."  # a graph step's component: a trainer's is ``train.<model>``
ANALYZER_PREFIX = "analyze."
MINER_PREFIX = "select.annotated."  # the mine step's selector: ``select.annotated.<method>``
ROUTER_PREFIX = "route."  # the failure router: ``route.failures``


def last_result(results, run, prefix):
    """The result of the last finished step of ``run`` whose component starts with ``prefix``
    (``TRAINER_PREFIX``, ``ANALYZER_PREFIX``, ``MINER_PREFIX``, ``ROUTER_PREFIX``), or None."""
    steps = [
        results[step["id"]]
        for step in run["graph"]["steps"]
        if step.get("component", "").startswith(prefix) and isinstance(results.get(step["id"]), dict)
    ]
    return steps[-1] if steps else None


KEEP_PREFIX = "select.checkpoint"  # the keep_best step's component


def training_of(results, run, checkpoint):
    """The result of the last training of ``run`` that made ``checkpoint`` (by sha256), or None (the
    run's checkpoint is the one it started from)."""
    if not isinstance(checkpoint, Mapping):
        return None
    return next(
        (
            results[step["id"]]
            for step in reversed(run["graph"]["steps"])
            if step.get("component", "").startswith(TRAINER_PREFIX)
            and isinstance(results.get(step["id"]), dict)
            and (results[step["id"]].get("checkpoint") or {}).get("sha256")
            == checkpoint.get("sha256")
        ),
        None,
    )


def _unjudged_training(results, run):
    """The last training's result of a run whose workflow trains but keeps no better checkpoint
    (training only: its trained checkpoint is the run's, judged or not); None for any other run."""
    if any(step.get("component", "").startswith(KEEP_PREFIX) for step in run["graph"]["steps"]):
        return None
    return last_result(results, run, TRAINER_PREFIX)


def _evaluation_of(evaluations, checkpoint):
    """The last evaluation of ``checkpoint`` (by sha256), or None."""
    return next(
        (
            result
            for result in reversed(evaluations)
            if result["provenance"]["checkpoint"]["sha256"] == checkpoint["sha256"]
        ),
        None,
    )


def _trial_hyperparameters(ordered, best, train_steps):
    """An HPO run's winning configuration: the ``hyperparameters`` in the provenance of the TRAIN
    result (``train_steps``: the graph's trainer steps) whose checkpoint is the run's best (None
    otherwise).
    """
    if best is None:
        return None
    winner = envelope_of(best).payload["provenance"]["checkpoint"]
    for step_id, result in reversed(ordered):
        if step_id not in train_steps:
            continue
        envelope = envelope_of(result)
        if (envelope.artifacts.get("checkpoint") or {}).get("sha256") == winner["sha256"]:
            return envelope.payload.get("provenance", {}).get("hyperparameters")
    return None


def run_result(results, run, scope):
    """The RunResult payload of a finished run: the best proxy evaluation, baseline vs best, KPI
    status, stop reason and cause, the run's outcome (succeeded runs only), the checker's last
    verdict as it gave it (``verdict``, when a checker ran) and usage. ``results``:
    the run's step results by step id. ``metrics`` hold the best evaluation's task metrics and, when
    the run measured its best checkpoint where it deploys (a deployment check step), those measurements
    as the ``system`` task, which the KPI's deployment guards read; the sealed benchmark carries its
    winner's.
    """
    spec, task, kpi = scope.spec, scope.task, scope.kpi
    ordered = [
        results[step["id"]]
        for step in run["graph"]["steps"]
        if isinstance(results.get(step["id"]), dict)
    ]
    pairs = [
        (step["id"], results[step["id"]])
        for step in run["graph"]["steps"]
        if isinstance(results.get(step["id"]), dict)
    ]
    train_steps = {
        step["id"]
        for step in run["graph"]["steps"]
        if step.get("component", "").startswith(TRAINER_PREFIX)
    }
    evaluations = [
        result
        for result in ordered
        if (envelope := envelope_of(result)).metrics
        and envelope.payload.get("provenance", {}).get("dataset_role") == scope.role
    ]
    stop = Stop.of(run)
    kept = next(
        (
            envelope.artifacts["evaluation"]
            for envelope in (envelope_of(result) for result in reversed(ordered))
            if "evaluation" in envelope.artifacts
        ),
        None,
    )
    # The KPI stop fires on the evaluation that reached it, before a keep step could accept it: that one
    # is the best.
    reached = stop.cause == StopCause.KPI_TARGET_REACHED and evaluations
    best = evaluations[-1] if reached else kept or (evaluations[-1] if evaluations else None)
    trained = _unjudged_training(results, run)
    if trained is not None:  # its metrics are the trained checkpoint's own evaluation, when it has one
        best = _evaluation_of(evaluations, trained["checkpoint"])
    status = contract_status(run)
    status = status if status in set(RunResultStatus) else RunResultStatus.FAILED.value
    metrics = (
        {task: {name: entry.value for name, entry in envelope_of(best).metrics.items()}}
        if best else {}
    )
    measured = deployment_measurement(
        ordered, envelope_of(best).payload["provenance"]["checkpoint"] if best else None
    )
    if measured:
        metrics[SYSTEM_TASK] = measured
    elif spec.get(SEALED_SYSTEM_METRICS):
        metrics[SYSTEM_TASK] = dict(spec[SEALED_SYSTEM_METRICS])
    met = kpi_status(kpi, metrics, status)
    document = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run["id"],
        **({"revision": spec["revision"]} if spec.get("revision") else {}),
        "status": status,
        "kpi_status": met,
        "stop_reason": stop.reason,
        "stop_cause": stop.cause,
        "metrics": metrics,
        "baseline_metrics": (
            {task: {name: entry.value for name, entry in envelope_of(evaluations[0]).metrics.items()}}
            if evaluations else {}
        ),
        **({"best_checkpoint": envelope_of(best).payload["provenance"]["checkpoint"]} if best else {}),
        **({"best_checkpoint": trained["checkpoint"]} if trained is not None else {}),
        **(
            {"hyperparameters": tuned}
            if (tuned := _trial_hyperparameters(pairs, best, train_steps))
            else {}
        ),
        **({"outcome": outcome(ordered, stop, met)} if status == RunResultStatus.SUCCEEDED else {}),
        **({"verdict": verdict} if (verdict := checker_verdict(ordered)) is not None else {}),
        "usage": {"parts": usage_by_part(run, scope.defaults)},
    }
    return RunResult.check(document, "run result")
