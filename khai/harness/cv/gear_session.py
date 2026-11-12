# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gear sessions on the workflow runner (``cv/runner``): what the Data Gear and the Model Gear
sessions share.

A gear's stage has one step whose job is the session request. ``GearSessions`` is the gear's
backend (an ``ExecutionPort``): ``submit`` records the request and starts a driver thread; the
driver builds the revision's run spec (the gear's ``spec``: staging its data first) and runs it
(``runner.run_spec.run_revision``), its Jobs on the session site's ``ComputeSite``
(``runner.operations``). ``status``
reads the session record; a session no driver of this process advances is resumed by a new one (the
run is saved, so it continues where it stopped). ``result`` is the gear's result document
(``finished``).
A driver error fails the session with its message (an unexpected one is also logged), so the stage
never waits on a dead driver. ``cancel`` during staging cancels the staging Job that runs
(``SessionCancel``); during the run, the run stops at its next safe point. An ended session releases
its plan's execution resources (``GearSite.release``).

Who answers a decision the run parks on is the request's ``decisions.answerer``: ``policy`` (the
scripted flow) never parks; ``agent`` parks, the session reports the decision
(``pending_decision``) and resumes when it is answered (``answer_decision``, by the plan executor
through an agent task).
"""

import fcntl
import json
import logging
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from khai.core.cv.container import JobState, JobStatus, Stage
from khai.core.cv.validation import atomic_json
from khai.core.cv.vocab import ErrorCode, Operation, RunState, StepState, StopCause, operation_component
from khai.core.errors import ConflictError, KhaiError, NotFoundError
from khai.harness.cv.context import CvContext
from khai.harness.cv.errors import RunCancelled, fail
from khai.harness.cv.gear_models import prepare_models
from khai.harness.cv.registries.models import BindingRequest
from khai.harness.cv.runner.compose import default_registry, register_model
from khai.harness.cv.runner.engine import Runner, RunnerOptions
from khai.harness.cv.runner.gears import BoundRunner
from khai.harness.cv.runner.operations import (
    ComputeSite,
    DatasetOperations,
    OperationClient,
    OperationScope,
    RevisionOperations,
    job_usage,
)
from khai.harness.cv.runner.run_spec import run_key, run_revision
from khai.harness.cv.runner.staging import StagingContext, check_datasets, stage_datasets
from khai.harness.cv.runner.workflows import round_of
from khai.harness.cv.runner.workspace import WorkspaceProviders
from khai.harness.cv.schema import merged, schema_issues
from khai.harness.logs import log_event

_LOGGER = logging.getLogger(__name__)
SESSIONS_DIR = "sessions"
RUNNER_DIR = "runner"  # the runner's workspace: the artifact cache, runs, work


class SessionState:
    SUBMITTED = "submitted"
    RUNNING = "running"
    AWAITING_DECISION = "awaiting_decision"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


_JOB_STATE = {
    SessionState.SUCCEEDED: JobState.SUCCEEDED,
    SessionState.FAILED: JobState.FAILED,
    SessionState.CANCELLED: JobState.CANCELLED,
}


@dataclass(frozen=True)
class GearSite:
    """Where gear sessions run: the CV ``context`` (the teachers' bindings), the ``root`` folder
    (``sessions/``, the runner workspace whose artifact cache holds the site's checkpoints and every
    model the gears produce, and the local Jobs), the ``compute`` the Jobs run on, the GPUs the Jobs
    can use (``gpus``; None: not configured) and the site's injected models ``model_store``.
    """

    context: CvContext
    root: Path
    compute: ComputeSite
    gpus: int | None = None
    model_store: Any = None

    @property
    def providers(self) -> WorkspaceProviders:
        return WorkspaceProviders(self.root / RUNNER_DIR, defaults=self.context.defaults)

    def client(self, providers: WorkspaceProviders) -> OperationClient:
        return OperationClient(self.compute, providers, self.context.defaults)

    def release(self, plan_id: str, session_state: str) -> None:
        """Close the plan's resources after a success, else stop them (a Job may still run)."""
        succeeded = session_state == SessionState.SUCCEEDED
        try:
            stop = "close_plan" if succeeded else "cancel_plan"
            self.compute.compute.call(lambda controller: getattr(controller, stop)(plan_id))
        except Exception:  # the session already ended: a provider error must not crash the driver
            _LOGGER.warning("could not release the execution resources of plan %s", plan_id, exc_info=True)


_DRIVERS: dict[str, threading.Thread] = {}
_DRIVERS_LOCK = threading.Lock()


class GearSessions:
    """A gear's backend: one session per job id on the workflow runner (see the module docstring).
    ``submit`` of a known job id is a no-op, so a retried submit never starts a second session. A gear
    gives its request schema (``request_schema``), its run spec (``spec``) and its result
    (``finished``).
    """

    part: str
    request_schema: Mapping[str, Any]

    def __init__(self, site: GearSite) -> None:
        self._site = site
        self._sessions = site.root / SESSIONS_DIR / self.part.lower().replace(" ", "_")

    def submit(self, job_id: str, job: Mapping[str, Any]) -> None:
        if self._path(job_id).is_file():
            return
        issues = schema_issues(self.request_schema, job)
        if issues:
            fail(ErrorCode.INVALID_ARGUMENTS, f"Invalid {self.part} session request: {issues[0]}")
        self._save(job_id, {"job": self.job(job), "state": SessionState.SUBMITTED})
        self._drive(job_id)

    def status(self, job_id: str) -> JobStatus | None:
        record = self._load(job_id)
        if record is None:
            return None
        state = record["state"]
        if state in _JOB_STATE:
            return JobStatus(_JOB_STATE[state], record.get("error"), record.get("gpu_seconds", 0.0))
        if state != SessionState.AWAITING_DECISION or _past_deadline(record["decision"]):
            self._drive(job_id)  # resume a session no driver of this process advances
        return JobStatus(JobState.RUNNING)

    def progress(self, job_id: str) -> dict[str, Any] | None:
        """Where the session's run is, for a status view: ``state``; before the run exists, its
        ``phase`` (staging the data, checking the run's inputs); once it exists, its ``run`` status,
        ``steps_done`` of ``steps_total``, the DEFT iteration being run (``round``; 0: the
        baseline), the ``running`` steps, the ``next`` step, the ``loop_ends_at`` time (the
        teacher's loop time) and each finished evaluation's ``metrics`` by step with its iteration
        (``evaluations``, in order). None for an unknown session.
        """
        record = self._load(job_id)
        if record is None:
            return None
        progress: dict[str, Any] = {"state": record["state"]}
        spec = record.get("spec")
        if spec is None:
            progress["phase"] = _preparation_phase(record)
            return progress
        providers = self._site.providers
        run = self._run_of(record)
        if run is None:
            progress["phase"] = "checking the run's inputs"
            return progress
        steps, states = run["graph"]["steps"], run["steps"]
        status = {step["id"]: states[step["id"]]["status"] for step in steps}
        settled = (StepState.COMPLETED, StepState.SKIPPED)
        running = [step for step, value in status.items() if value not in (StepState.PENDING, *settled)]
        pending = [step for step, value in status.items() if value == StepState.PENDING]
        progress.update(
            run=run["status"],
            steps_done=sum(value == StepState.COMPLETED for value in status.values()),
            steps_total=len(steps),
            round=round_of(running[0] if running else pending[0] if pending else steps[-1]["id"]) or 0,
            running=running,
            next=pending[0] if pending else None,
            evaluations=[
                {"step": step["id"], "round": round_of(step["id"]) or 0, "metrics": metrics}
                for step in steps
                if step["component"].startswith(EVALUATE_COMPONENT)
                and status[step["id"]] == StepState.COMPLETED
                and (metrics := _metrics(providers, states[step["id"]].get("result")))
            ],
        )
        if run.get("loop_deadline"):
            progress["loop_ends_at"] = _iso(run["loop_deadline"])
        return progress

    def _run_of(self, record: Mapping[str, Any]) -> dict[str, Any] | None:
        """The session's run: the one it recorded when the run ended, else the live run its revision's
        key created (a session learns its run id only when the run ends or parks), else None."""
        runs = self._site.providers.runs
        if record.get("run_id"):
            return runs.get(record["run_id"])
        spec = record.get("spec")
        return runs.find(run_key(spec)) if spec is not None else None

    def result(self, job_id: str) -> Mapping[str, Any]:
        record = self._load(job_id)
        if record is None or record["state"] != SessionState.SUCCEEDED:
            raise NotFoundError("no_result", f"Session {job_id} has no result", {"job_id": job_id})
        return record["result"]

    def cancel(self, job_id: str) -> None:
        record = self._load(job_id)
        if record is None or record["state"] in _JOB_STATE:
            return
        self._sessions.mkdir(parents=True, exist_ok=True)
        self._cancel_marker(job_id).touch()
        run = self._run_of(record)
        if run is not None:  # a live run stops at its next safe point, its running Job cancelled
            self._runner(record["job"])[0].runner.cancel(run["id"])
        if record["state"] in (SessionState.SUBMITTED, SessionState.AWAITING_DECISION):
            self._drive(job_id)

    def pending_decision(self, job_id: str) -> Mapping[str, Any] | None:
        """The decision the session's run is parked on (``point``, ``question``, ``answer_schema``,
        ``recommendation``, ``context``, ``step``, ``decision_deadline``), or None.
        """
        record = self._load(job_id)
        if record is None or record["state"] != SessionState.AWAITING_DECISION:
            return None
        return record["decision"]

    def answer_decision(
        self, job_id: str, step: str, answer: Mapping[str, Any], answered_by: str
    ) -> None:
        """Answer the parked decision of ``step`` and resume the session; ``decision_not_pending``
        when the session is not parked on it (a repeated answer included).
        """
        record = self._load(job_id)
        if (
            record is None
            or record["state"] != SessionState.AWAITING_DECISION
            or record["decision"]["step"] != step
        ):
            raise ConflictError(
                "decision_not_pending",
                f"Session {job_id} is not parked on a decision of {step}",
                {"job_id": job_id, "step": step},
            )
        try:
            self._runner(record["job"])[0].runner.answer_decision(record["run_id"], step, answer)
        except ValueError as error:
            fail(ErrorCode.INVALID_ARGUMENTS, str(error))
        answered = {"step": step, "point": record["decision"]["point"], "answered_by": answered_by}
        decisions = [*record.get("decisions", []), answered]
        self._save(job_id, {**record, "state": SessionState.RUNNING, "decisions": decisions})
        self._drive(job_id)

    # --- the driver

    def _drive(self, job_id: str) -> None:
        """Start the session's driver thread unless one of this process advances it."""
        with _DRIVERS_LOCK:
            running = _DRIVERS.get(job_id)
            if running is not None and running.is_alive():
                return
            thread = threading.Thread(
                target=self._advance, args=(job_id,), name=f"khai-gear-{job_id}", daemon=True
            )
            _DRIVERS[job_id] = thread
            thread.start()

    def _advance(self, job_id: str) -> None:
        """Advance the session until its run ends or parks; one driver at a time across processes."""
        with self._exclusive(job_id) as owned:
            if not owned:
                return
            record = self._load(job_id)
            try:
                record = self._run(job_id, record)
            except (KhaiError, ValueError, OSError, RuntimeError) as error:  # RecoveryRequired too
                if not isinstance(error, KhaiError):  # where a plain error came from is not in its text
                    _LOGGER.warning("gear session %s failed", job_id, exc_info=True)
                message = getattr(error, "message", None) or str(error)
                record = {**self._load(job_id), "state": SessionState.FAILED, "error": message}
            except Exception as error:  # a defect: the session fails visibly instead of hanging
                _LOGGER.exception("gear session %s failed unexpectedly", job_id)
                message = f"{type(error).__name__}: {error}"
                record = {**self._load(job_id), "state": SessionState.FAILED, "error": message}
            self._save(job_id, record)
            log_event(_LOGGER, "gear.session", gear=self.part, job_id=job_id, state=record["state"])
            if record["state"] in _JOB_STATE:
                self._site.release(record["job"]["plan_id"], record["state"])

    def _run(self, job_id: str, record: dict[str, Any]) -> dict[str, Any]:
        control = self._cancel_control(job_id)
        try:  # a cancel before the run re-attaches the staging Job that runs, and cancels it
            record = self._prepared(job_id, record, control)
            job = record["job"]
            bound, providers = self._runner(job)
            spec = record.get("spec") or self.spec(job, bound, providers, control)
        except RunCancelled as stopped:
            return {**self._load(job_id), "state": SessionState.CANCELLED, "error": stopped.message}
        if not record.get("run_id") and control.requested():
            return {**record, "state": SessionState.CANCELLED, "error": "cancel requested"}
        record = {**record, "state": SessionState.RUNNING, "spec": spec}
        self._save(job_id, record)
        run = run_revision(bound, spec)
        record = {**record, "run_id": run["id"]}
        record["gpu_seconds"] = sum(job_usage(providers.work, run["id"]).values())
        if run["status"] == RunState.AWAITING_REVIEW:
            return {
                **record,
                "state": SessionState.AWAITING_DECISION,
                "decision": dict(bound.runner.pending_decision(run["id"])),
            }
        if run["status"] == RunState.CANCELLED:
            return {**record, "state": SessionState.CANCELLED, "error": run.get("reason")}
        return self.finished(record, bound, run)

    def _prepared(self, job_id: str, record: dict[str, Any], control: "SessionCancel") -> dict[str, Any]:
        """The record with its job's model files prepared once (``gear_models``), saving ``preparing``."""
        if "prepared" in record:
            return record
        report = _prepare_report(
            lambda value: self._save(job_id, {**(self._load(job_id) or {}), "preparing": value}), control
        )
        job, prepared = prepare_models(
            self._site.context, self._site.model_store, self._site.providers, record["job"], report
        )
        record = {**self._load(job_id), "job": job, "prepared": prepared}
        record.pop("preparing", None)
        self._save(job_id, record)
        if prepared:
            models = sorted(prepared["models"])
            log_event(_LOGGER, "gear.models_prepared", gear=self.part, job_id=job_id, models=models)
        return record

    def job(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """The run's job from the submitted session request (as it is, unless a gear converts it)."""
        return dict(request)

    def spec(
        self,
        job: Mapping[str, Any],
        bound: BoundRunner,
        providers: WorkspaceProviders,
        control: "SessionCancel",
    ) -> dict[str, Any]:
        """The revision's run spec, from the run's job (``control``: a cancel of the session stops
        the staging Jobs)."""
        raise NotImplementedError

    def finished(
        self, record: dict[str, Any], bound: BoundRunner, run: Mapping[str, Any]
    ) -> dict[str, Any]:
        """The session record once its run ended: succeeded with the gear's ``result``, or failed."""
        raise NotImplementedError

    def staged(
        self,
        job: Mapping[str, Any],
        bound: BoundRunner,
        providers: WorkspaceProviders,
        control: "SessionCancel",
    ) -> tuple[StagingContext, dict[str, Any], dict[str, Any]]:
        """The request's data staged (snapshots by role) and checked (disjoint roles): the staging
        context, the dataset references and their profiles; ``dataset`` when a role cannot be staged.
        A cancel of the session cancels the staging Job that runs (``control``).
        """
        context = self._site.context
        host = context.host(job["binding"])
        scope = OperationScope(
            job["plan_id"],
            job["revision"],
            context.defaults["runner"]["default_run_id"],
            Stage.PLANNING,
        )
        services = DatasetOperations(self._site.client(providers), scope, control)
        staging = StagingContext(context, services, bound.runner.artifacts, self._site.gpus)
        datasets, issues = stage_datasets(staging, job["data"], host.binding.format)
        snapshots, found = check_datasets(staging, datasets) if not issues else ({}, [])
        issues += found
        if issues:
            fail(ErrorCode.DATASET, "; ".join(issue["message"] for issue in issues))
        return staging, datasets, snapshots

    def _runner(self, job: Mapping[str, Any]) -> tuple[BoundRunner, WorkspaceProviders]:
        """A runner of the session's revision with the teacher bound (its configuration overridden by
        the request's ``config``).
        """
        context = self._site.context
        host = context.host(job["binding"])
        model = host.binding
        registry = default_registry(context.models)
        pack = None if model.pack == model.model else model.pack
        config = merged(model.config, job["config"])
        binding = register_model(
            registry, BindingRequest(model.model, pack, config, timeout_seconds=model.timeout_seconds)
        )
        providers = self._site.providers
        operations = RevisionOperations(self._site.client(providers), job["plan_id"], job["revision"])
        runner = Runner(
            registry,
            providers,
            RunnerOptions(defaults=context.defaults, operations=operations),
        )
        return BoundRunner(runner, binding), providers

    # --- the session records

    def _path(self, job_id: str) -> Path:
        return self._sessions / f"{job_id}.json"

    def _cancel_control(self, job_id: str) -> "SessionCancel":
        """A cancel is the ``<job id>.cancel`` marker file, which record saves never overwrite (or an older
        record's ``cancel`` field)."""
        marker = self._cancel_marker(job_id)
        return SessionCancel(lambda: marker.is_file() or bool((self._load(job_id) or {}).get("cancel")))

    def _cancel_marker(self, job_id: str) -> Path:
        return self._sessions / f"{job_id}.cancel"

    def _load(self, job_id: str) -> dict[str, Any] | None:
        path = self._path(job_id)
        return json.loads(path.read_text()) if path.is_file() else None

    def _save(self, job_id: str, record: Mapping[str, Any]) -> None:
        atomic_json(self._path(job_id), record)

    @contextmanager
    def _exclusive(self, job_id: str) -> Iterator[bool]:
        """Whether this driver holds the session's lock (another process may be advancing it)."""
        self._sessions.mkdir(parents=True, exist_ok=True)
        with open(self._sessions / f"{job_id}.lock", "w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
                return
            yield True


PREPARE_REPORT_SECONDS = 2.0  # how often a download's progress is saved to the session record
GIGABYTE = 1e9


def _prepare_report(save: Callable[[dict[str, Any]], None], control: "SessionCancel") -> Callable[..., None]:
    """A download's progress callback: every ``PREPARE_REPORT_SECONDS``, check cancel and save progress."""
    saved_at = [0.0]

    def report(uri: str, done: int, total: int | None) -> None:
        now = time.monotonic()
        if now - saved_at[0] >= PREPARE_REPORT_SECONDS or (total is not None and done >= total):
            control.check_cancelled()
            saved_at[0] = now
            save({"uri": uri, "bytes": done, "total": total})

    return report


def _preparation_phase(record: Mapping[str, Any]) -> str:
    """What a session does before its run spec exists: downloading model files, else staging data."""
    if "prepared" in record:
        return "staging the data"
    preparing = record.get("preparing")
    if not preparing:
        return "preparing the model files"
    total = preparing.get("total")
    done = f"{preparing['bytes'] / GIGABYTE:.1f}"
    size = f" / {total / GIGABYTE:.1f} GB" if total else " GB"
    return f"downloading {preparing['uri']} ({done}{size})"


@dataclass(frozen=True)
class SessionCancel:
    """The run control of a session's staging Jobs: ``check_cancelled`` raises ``RunCancelled`` once
    the session's cancel was requested (``requested``), so the Job that runs is cancelled."""

    requested: Callable[[], bool]

    def check_cancelled(self) -> None:
        if self.requested():
            raise RunCancelled(StopCause.CANCEL_REQUESTED.value, "The gear session was asked to stop")


EVALUATE_COMPONENT = operation_component(Operation.EVALUATE, "")  # ``evaluate.<model>``


def _metrics(providers: WorkspaceProviders, result: Any) -> dict[str, float] | None:
    """The metrics an evaluation step's saved result reports, or None."""
    if not isinstance(result, Mapping):
        return None
    try:
        return dict(providers.artifacts.read_json(result).get("metrics") or {}) or None
    except (OSError, ValueError):
        return None


def _iso(seconds: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(seconds))


def _past_deadline(decision: Mapping[str, Any]) -> bool:
    """Whether a parked decision is past its deadline (the run then stops unanswered on resume)."""
    deadline = decision.get("decision_deadline")
    return deadline is not None and time.time() > deadline
