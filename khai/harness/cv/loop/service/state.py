# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What every part of the KHAI CV service shares.

``ServicePorts`` is what a service is built on and ``WriteCall`` one write call. ``ServiceState`` is
what the parts of one owner's service read (the store, the site, the catalog, the teachers, the
stage ports, the plan compiler, the stage runner, the workspace and the clock) with the lookups
several parts use: a plan of the owner, a plan waiting for a decision, an attempt, a stage, the
stages of an attempt and what a gears draft is checked against. The module functions read a
record the same way for every part.
"""

import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from khai.core.cv.schema.workflow import is_single_step
from khai.core.errors import ConflictError, NotFoundError
from khai.core.telemetry import TelemetryRecorder
from khai.harness.agents.decision_provenance import summarize
from khai.harness.cv.approval import execution_disclosure
from khai.harness.cv.context import CvContext
from khai.harness.cv.defaults import SiteDefaults
from khai.harness.cv.gears import GearsContext, Teachers
from khai.harness.cv.loop.records import (
    SECONDS_PER_HOUR,
    Attempt,
    LoopStatus,
    Plan,
    Stage,
    StagePorts,
)
from khai.harness.cv.loop.service.schemas import (
    DECISION_OVERDUE_SECONDS,
    MAX_AUTO_RESUMES,
    RATE_LIMIT_RESUME_SECONDS,
    WORKER_STOPPED_RESUME_SECONDS,
)
from khai.harness.cv.loop.store import LoopStore
from khai.harness.cv.planner.model_catalog import CvModelCatalog
from khai.harness.cv.schema import digest
from khai.harness.cv.task import PlanCompiler
from khai.harness.runs.bridge import StageRunner


def _new_plan_id() -> str:
    return f"plan-{uuid.uuid4().hex[:12]}"


@dataclass(frozen=True)
class ServicePorts:
    """``stages`` is what an attempt's stages run, by their place in the attempt (``StagePorts``:
    the recipe and the backends of the first stage and of every later one; the one session step
    of ``cv/recipes.py`` on the gear sessions, or its scripted recipe on the scripted backends).
    ``context`` is the site the plans are made against (its bindings are the models an attempt
    runs, its offers the gears a plan can choose) and ``defaults`` the site's task defaults."""

    store: LoopStore
    stages: StagePorts
    context: CvContext
    defaults: SiteDefaults = field(default_factory=SiteDefaults)
    clock: Callable[[], float] = time.time
    new_plan_id: Callable[[], str] = field(default=_new_plan_id)
    decision_overdue_seconds: float = DECISION_OVERDUE_SECONDS
    # A plan its rate-limited gap analysis failed resumes by itself this long after it failed, at
    # most ``max_auto_resumes`` times in a row (a resume by the user starts the count again).
    rate_limit_resume_seconds: float = RATE_LIMIT_RESUME_SECONDS
    # A plan whose Job its worker stopped (its accounting database was unavailable) resumes by itself
    # this long after it failed, counted against the same ``max_auto_resumes``.
    worker_stopped_resume_seconds: float = WORKER_STOPPED_RESUME_SECONDS
    max_auto_resumes: int = MAX_AUTO_RESUMES
    telemetry: TelemetryRecorder | None = field(default=None, compare=False, repr=False)
    # The site's execution facts the planner checks requests against and shows in the catalog:
    # ``{workers: [{id?, gpus, gpu_model?}], max_gpus_per_instance, one_machine_per_plan}``.
    execution: Mapping[str, Any] | None = None
    # What a diagnosis reads: the gateway's log folder, the gear sessions' records folder and the Job
    # folders (``<job id>``, named after their plan: None when this process keeps none).
    log_dir: Path | None = None
    session_records: Path | None = None
    job_folders: Path | None = None
    # The composition root's check of a VLM model a request chooses when it is drafted
    # (``PlanCompiler``); None: not checked.
    vlm_check: Callable[[str, str], None] | None = field(default=None, compare=False, repr=False)
    # The plan index file (``plan_index.index_path``), which plan searches read; None: no search.
    plan_index: Path | None = None


@dataclass(frozen=True)
class WriteCall:
    """One write call: the caller's idempotency key, the action and its arguments."""

    idempotency_key: str
    action: str
    arguments: Mapping[str, Any]

    @property
    def fingerprint(self) -> str:
        """Persisted format; changing these keys breaks retries of existing requests."""
        return digest({"tool": self.action, "arguments": self.arguments})

    def cached(self, store: LoopStore, owner: str) -> dict[str, Any] | None:
        """Read a matching response or reject reuse before performing expensive work."""
        stored = store.stored_response(owner, self.idempotency_key)
        if stored is None:
            return None
        if stored.fingerprint != self.fingerprint:
            raise ConflictError(
                "idempotency_key_reused",
                "This idempotency_key was already used for another call",
                {"idempotency_key": self.idempotency_key, "action": stored.action},
            )
        return stored.response


class ServiceState:
    """What the parts of one owner's service share: the ports with their store, site (``context``)
    and stage ports, the catalog, the teachers, the plan compiler and the stage runner made from
    them, the workspace and the clock; and the lookups several parts use."""

    def __init__(self, ports: ServicePorts, workspace: Path, owner: str) -> None:
        self.ports = ports
        self.owner = owner
        self.store = ports.store
        self.context = ports.context
        self.catalog = CvModelCatalog(ports.context)
        self.teachers = Teachers(
            ports.context, ports.defaults.gears, ports.defaults.teacher_wall_clock_s
        )
        self.stage_ports = ports.stages
        self.compiler = PlanCompiler(ports.context, ports.defaults, ports.vlm_check, ports.execution)
        self.runner = StageRunner(ports.store, ports.stages, telemetry=ports.telemetry)
        self.workspace = workspace
        self.clock = ports.clock

    def owned_plan(self, plan_id: str) -> Plan:
        """The plan, if it is this owner's; another owner's plan is reported as unknown."""
        plan = self.store.plan(plan_id)
        if plan.owner != self.owner:
            raise NotFoundError("unknown_plan", f"No plan {plan_id!r}", {"plan_id": plan_id})
        return plan

    def awaiting_decision(self, plan_id: str) -> Plan:
        """The owner's plan, if it waits for the plan supervisor's decision
        (``loop_not_awaiting_decision`` otherwise)."""
        plan = self.owned_plan(plan_id)
        if plan.status is not LoopStatus.AWAITING_DECISION:
            raise ConflictError(
                "loop_not_awaiting_decision",
                f"The loop is {plan.status.value}",
                {"status": plan.status.value},
            )
        return plan

    def attempt(self, plan_id: str, number: int) -> Attempt:
        """The plan's attempt ``number`` (``unknown_attempt`` when it has none)."""
        attempts = self.store.attempts(plan_id)
        if not 1 <= number <= len(attempts):
            raise NotFoundError(
                "unknown_attempt",
                f"Plan {plan_id} has no attempt {number}",
                {"plan_id": plan_id, "attempt": number},
            )
        return attempts[number - 1]

    def stage(self, plan_id: str, attempt: int, gear: str) -> Stage:
        """The stage of ``gear`` in the plan's attempt ``attempt`` — its latest when the attempt
        ran it more than once (a task plan's follow-ups may) — ``unknown_stage`` when it has
        none."""
        matches = [
            stage
            for stage in self.store.stages(plan_id)
            if (stage.attempt, stage.gear) == (attempt, gear)
        ]
        if matches:
            return max(matches, key=lambda stage: stage.position)
        raise NotFoundError(
            "unknown_stage",
            f"Attempt {attempt} has no {gear} stage",
            {"attempt": attempt, "stage": gear},
        )

    def attempt_stages(self, stage: Stage) -> list[Stage]:
        """The stages of ``stage``'s attempt, in the order they started."""
        return [own for own in self.store.stages(stage.plan_id) if own.attempt == stage.attempt]

    def gears_context(self, plan: Plan) -> GearsContext:
        """What a gears draft of the plan is checked and compiled against: the plan's task and the
        GPU hours it has left."""
        left = (plan.gpu_seconds - self.store.gpu_seconds(plan.plan_id)) / SECONDS_PER_HOUR
        return GearsContext(task=plan.spec["source_task"], gpu_hours_left=max(0.0, left))


def timestamp(seconds: float) -> str:
    """``seconds`` since the epoch as a UTC time to the second (``2026-01-01T00:00:00Z``)."""
    return (
        datetime.fromtimestamp(seconds, timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


RUN_CODE_WORKFLOW = "run_code"  # the workflow id of a code-bundle stage (``service/code.py``)
READ_SOURCE_WORKFLOW = "read_source"  # the workflow id of a source-read stage
# The engine code workflows a plan's own stages run: a bundle run or a source read between
# stages gives evidence, not a checkpoint, and is never the stage a loop decision judges.
CODE_STAGE_WORKFLOWS = frozenset({RUN_CODE_WORKFLOW, READ_SOURCE_WORKFLOW})


def is_code_stage(stage: Stage) -> bool:
    """The stage ran an engine code workflow (``service/code.py``) between the plan's stages."""
    return stage.workflow in CODE_STAGE_WORKFLOWS


def is_study_stage(store: LoopStore, plan_id: str, position: int) -> bool:
    """Whether the plan's stage at ``position`` is a study's trial (``experiments.py``): a
    prototype's outputs stay evidence and never feed a production stage's inputs."""
    for study in store.studies(plan_id):
        payload = study.payload or {}
        if any(trial.get("stage") == position for trial in payload.get("trials") or ()):
            return True
        if (payload.get("active_trial") or {}).get("stage") == position:
            return True
    return False


def loop_stage(stages: Sequence[Stage]) -> Stage | None:
    """The latest stage a loop decision reads: the last that is not a code stage (a code stage
    gives no checkpoint and judges nothing)."""
    return next((stage for stage in reversed(stages) if not is_code_stage(stage)), None)


def checkpoint(stage: Stage) -> Any:
    """The checkpoint an ended stage gave (what a next stage starts from), or None."""
    return ((stage.outcome or {}).get("artifacts") or {}).get("checkpoint")


def values(outcome: Mapping[str, Any] | None) -> dict[str, Any]:
    """Each target's extracted value from a stage outcome."""
    return {name: target["value"] for name, target in (outcome or {}).get("targets", {}).items()}


def step_names(context: CvContext, reference: Any) -> list[str]:
    """The step names a workflow reference names: a workflow id's declared steps, a single step's
    own, or every step of an inline config's parts — for a gate that runs before the workflow
    itself is validated.
    """
    if isinstance(reference, str):
        return [step["step"] for step in context.workflows.get(reference).steps()]
    if is_single_step(reference):
        return [reference["step"]]
    return [
        step["step"]
        for part in ("baseline", "round", "final")
        for step in (reference.get(part) or [])
    ]


def execution_facts(plan: Plan) -> dict[str, Any]:
    """The plan's saved approval conditions; old records never gain an invented enforcement claim."""
    constraints = plan.spec.get("execution_constraints") or {}
    return {
        "execution_constraints": constraints,
        "execution_disclosure": execution_disclosure(constraints),
    }


def decision_provenance(state: ServiceState, stages: list[Stage]) -> dict[str, Any]:
    """Count every accepted gear decision from durable session records, including ended stages."""
    return summarize(
        [
            {**item, "attempt": stage.attempt, "stage": stage.gear}
            for stage in stages
            for item in state.runner.decision_history(stage)
        ]
    )
