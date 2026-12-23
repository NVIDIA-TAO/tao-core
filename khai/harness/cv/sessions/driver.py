# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One session's driver: the thread that advances a session until its run ends or parks.

``drive`` starts the thread unless one of this process already advances the session; ``advance``
holds the session's lock, runs it and saves how it ended. ``run`` checks the worker and opens the
containers (``opened``), prepares the model files, builds the run spec and runs it. The steps a
sessions class may replace reach the driver as ``SessionSteps``.
"""

import logging
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from khai.core.cv.container import Stage, execution_project_id
from khai.core.cv.vocab import ErrorCode, RunState, StepState
from khai.core.errors import KhaiError, ProviderError
from khai.harness.cv.errors import RunCancelled
from khai.harness.cv.gear_models import prepare_models
from khai.harness.cv.gear_result import run_parts, session_result
from khai.harness.cv.runner.engine import RecoveryRequired, Runner
from khai.harness.cv.runner.job_client import RETRYABLE_JOB_CODES, killed_job
from khai.harness.cv.runner.operations import job_execution, job_usage
from khai.harness.cv.runner.run_spec import revision_run_id, run_revision
from khai.harness.cv.runner.steps import BoundRunner, EndedRun, NoResult
from khai.harness.cv.runner.workflows import WorkflowSources
from khai.harness.cv.runner.workspace import WorkspaceProviders
from khai.harness.cv.sessions.build import Driver, approved_workflow
from khai.harness.cv.sessions.records import (
    JOB_STATES,
    OPENING_CONTAINERS,
    OPENING_VLM,
    OPENING_WORKER,
    RETRY_ON_RESUME,
    SessionCancel,
    SessionRecords,
    SessionState,
    past_deadline,
)
from khai.harness.cv.site import warm
from khai.harness.cv.site.preflight import JOB_KILLED
from khai.harness.cv.site.site import ExecutionSite, budget_site, execution_usage
from khai.harness.logs import elapsed_ms, log_event

_LOGGER = logging.getLogger(__name__)
PREPARE_REPORT_SECONDS = 2.0  # how often a download's progress is saved to the session record
MAX_STEP_RECOVERIES = 3  # attempts of a step whose Job its worker lost (its first included)
MAX_RUN_RECOVERIES = 10  # automatic recoveries of one session drive

_DRIVERS: dict[str, threading.Thread] = {}
_DRIVERS_LOCK = threading.Lock()


@dataclass(frozen=True)
class SessionSteps:
    """The steps of a session's run that its sessions give the driver (``GearSessions``' own, which
    a sessions class may replace): ``opened`` (the record once the worker is checked and the
    containers are open), ``runner`` (the runner with the job's model bound), ``spec`` (the run
    spec of the job), ``sources`` (where the spec's workflow comes from) and ``finished`` (the
    record once the run ended)."""

    opened: Callable[[str, dict[str, Any]], dict[str, Any]]
    runner: Callable[[Mapping[str, Any]], tuple[BoundRunner, WorkspaceProviders]]
    spec: Callable[[Mapping[str, Any], Driver], dict[str, Any]]
    sources: Callable[[Mapping[str, Any]], WorkflowSources]
    finished: Callable[[dict[str, Any], BoundRunner, Mapping[str, Any]], dict[str, Any]]


def drive(job_id: str, advance: Callable[[], None]) -> None:
    """Start the session's driver thread (``advance``) unless one of this process advances it."""
    with _DRIVERS_LOCK:
        running = _DRIVERS.get(job_id)
        if running is not None and running.is_alive():
            return
        thread = threading.Thread(target=advance, name=f"khai-gear-{job_id}", daemon=True)
        _DRIVERS[job_id] = thread
        thread.start()


def advance(
    records: SessionRecords,
    site: ExecutionSite,
    job_id: str,
    run: Callable[[str, dict[str, Any]], dict[str, Any]],
) -> None:
    """Advance the session until its run ends or parks (``run``: the sessions' run of a record); one
    driver at a time across processes, and only for a session with work to do: one parked on an open
    decision waits for its answer, an ended one stays ended."""
    with records.exclusive(job_id) as owned:
        if not owned:
            return
        record = records.load(job_id)
        if record["state"] in JOB_STATES:  # a driver revived after the session's end re-runs nothing
            return
        if record["state"] == SessionState.AWAITING_DECISION and not (
            past_deadline(record["decision"])
            or records.cancel_control(job_id).requested()
        ):
            # A session parked on an open decision waits for its answer (``answer_decision`` saves it
            # running first): a ``status`` read that saw it running before its driver parked it would
            # otherwise run it again, saved running meanwhile, so the answer would be refused.
            return
        try:
            record = run(job_id, record)
        except (KhaiError, ValueError, OSError, RuntimeError) as error:  # RecoveryRequired too
            if not isinstance(error, KhaiError):  # where a plain error came from is not in its text
                _LOGGER.warning("gear session %s failed", job_id, exc_info=True)
            message = getattr(error, "message", None) or str(error)
            record = {**records.load(job_id), "state": SessionState.FAILED, "error": message}
            if isinstance(error, KhaiError):
                record["error_code"] = error.code
                details = error.info.to_dict().get("details")  # its evidence and remediation, as JSON
                if details:
                    record["error_details"] = details
        except Exception as error:  # a defect: the session fails visibly instead of hanging
            _LOGGER.exception("gear session %s failed unexpectedly", job_id)
            message = f"{type(error).__name__}: {error}"
            record = {**records.load(job_id), "state": SessionState.FAILED, "error": message}
        if record["state"] in JOB_STATES:
            site.release(record["job"]["plan_id"], record["state"])
        record["gpu_seconds"] = execution_usage(site, record)
        records.save(job_id, record)
        log_event(
            _LOGGER,
            "gear.session",
            gear=records.gear,
            job_id=job_id,
            state=record["state"],
            error_code=record.get("error_code"),
        )


def run(
    records: SessionRecords, site: ExecutionSite, job_id: str, record: dict[str, Any], steps: SessionSteps
) -> dict[str, Any]:
    """Run the session of ``record`` until its run ends or parks; the record as it is then."""
    control = records.cancel_control(job_id)
    phases, warmed = {}, False
    try:  # a cancel before the run re-attaches the staging Job that runs, and cancels it
        started = time.monotonic()
        if not control.requested():  # a cancelled session opens no container
            if "workflow" in record["job"]:
                approved_workflow(site.context, record["job"], record.get("spec") or {})
            record = steps.opened(job_id, record)
            warmed = record.pop("_warm", False)
        phases["opened_ms"] = elapsed_ms(started)
        started = time.monotonic()
        record = _prepared(records, site, job_id, record, control)
        phases["prepared_ms"] = elapsed_ms(started)
        job = record["job"]
        started = time.monotonic()
        bound, providers = steps.runner(job)
        phases["runner_ms"] = elapsed_ms(started)
        started = time.monotonic()
        spec = record.get("spec") or steps.spec(job, Driver(bound, providers, control))
        phases["spec_ms"] = elapsed_ms(started)
    except RunCancelled as stopped:
        return {**records.load(job_id), "state": SessionState.CANCELLED, "error": stopped.message}
    except OSError as error:  # an input the gateway cannot read before the run: the plan fails resumably
        if error.filename is None:  # a channel error (connection, timeout), not a filesystem one
            raise
        raise ProviderError(
            ErrorCode.SITE_INPUT_UNREADABLE.value,
            f"Cannot read {error.filename} before the run:"
            f" {error.strerror or error}. Make it readable by the gateway"
            " (its group must be able to read it) and resume the plan",
            {"path": error.filename, "errno": error.errno},
        ) from error
    log_event(
        _LOGGER, "gear.session_resumed", gear=records.gear, job_id=job_id, warm=warmed, **phases
    )
    if not record.get("run_id") and control.requested():
        return {**record, "state": SessionState.CANCELLED, "error": "cancel requested"}
    retry_code = record.get(RETRY_ON_RESUME)  # consumed by this drive
    record = {key: value for key, value in record.items() if key != RETRY_ON_RESUME}
    record = {**record, "state": SessionState.RUNNING, "spec": spec}
    records.save(job_id, record)
    run = _run_recovering(records, job_id, bound, spec, steps.sources(job), retry_code)
    record = {**record, "run_id": run["id"]}
    record["gpu_by_step"] = job_usage(providers.work, run["id"])
    record["execution_by_step"] = job_execution(providers.work, run["id"])
    record["gpu_seconds"] = (
        execution_usage(site, record)
        if getattr(site, "compute", None) is not None
        else sum(record["gpu_by_step"].values())
    )
    if run["status"] == RunState.AWAITING_REVIEW:
        return {
            **record,
            "state": SessionState.AWAITING_DECISION,
            "decision": dict(bound.runner.pending_decision(run["id"])),
        }
    if run["status"] == RunState.CANCELLED:
        return {**record, "state": SessionState.CANCELLED, "error": run.get("reason")}
    return steps.finished(record, bound, run)


def _run_recovering(
    records: SessionRecords,
    job_id: str,
    bound: BoundRunner,
    spec: Mapping[str, Any],
    sources: WorkflowSources,
    retry_code: str | None = None,
) -> dict[str, Any]:
    """``run_revision``, continuing a run that its host or its worker interrupted by itself: a step the
    gateway stopped while it ran (``UNCERTAIN``) re-attaches its Job in the same attempt; a step
    whose Job was lost with its worker (``RETRYABLE_JOB_CODES``) runs as a new attempt, at most
    ``MAX_STEP_RECOVERIES`` attempts; with ``retry_code`` (its plan was resumed after a step failed
    with that code: ``_resume``), that step runs as a new attempt, once. Any
    other failure stays the run's (re-raised)."""
    for _ in range(MAX_RUN_RECOVERIES):
        try:
            return run_revision(bound, spec, sources)
        except (RecoveryRequired, KhaiError):
            run_id = revision_run_id(bound, spec, sources)
            recovered = _recover(records, job_id, bound.runner, run_id, retry_code)
            retry_code = None  # a step that fails so again fails the session again
            if not recovered:
                raise
    return run_revision(bound, spec, sources)


def _recover(
    records: SessionRecords, job_id: str, runner: Runner, run_id: str, retry_code: str | None = None
) -> bool:
    """Re-arm the interrupted steps of a run that needs recovery (see ``_run_recovering``), and the
    steps that failed with ``retry_code`` (``RETRIED_ON_RESUME``); whether any was."""
    run = runner.runs.get(run_id)
    if run["status"] != RunState.NEEDS_RECOVERY:
        return False
    recovered = []
    for step, state in run["steps"].items():
        detail = state.get("error_detail") or {}
        if state["status"] == StepState.UNCERTAIN:
            runner.reattach_step(run_id, step)
            recovered.append(f"{step}: re-attached")
        elif (
            state["status"] == StepState.FAILED
            and detail.get("error_code") in RETRYABLE_JOB_CODES
            and state["attempt"] + 1 < MAX_STEP_RECOVERIES
        ):
            runner.retry_step(run_id, step)
            recovered.append(f"{step}: attempt {state['attempt'] + 1}")
        elif state["status"] == StepState.FAILED and retry_code is not None and _failed_with(
            detail, retry_code
        ):
            runner.retry_step(run_id, step)
            recovered.append(f"{step}: attempt {state['attempt'] + 1} after {retry_code}")
    if recovered:
        log_event(
            _LOGGER, "gear.run_recovered", gear=records.gear, job_id=job_id, run_id=run_id, steps=recovered
        )
    return bool(recovered)


def _failed_with(detail: Mapping[str, Any], code: str) -> bool:
    """Whether a failed step's ``error_detail`` is ``code`` (a killed Job also as recorded before
    ``job_killed``: ``killed_job``)."""
    if code == JOB_KILLED:
        return killed_job(detail.get("error_code"), detail.get("message"))
    return detail.get("error_code") == code


def opened(
    records: SessionRecords,
    site: ExecutionSite,
    job_id: str,
    record: dict[str, Any],
    vlm_endpoint: Callable[[Mapping[str, Any]], Mapping[str, str] | None] | None = None,
) -> dict[str, Any]:
    """The record once its worker passed the preflight check and the containers of its job's plan
    Project are open, saving ``opening`` meanwhile (``OPENING_WORKER`` during the check, then
    ``OPENING_CONTAINERS``, then ``OPENING_VLM`` while the gear's VLM endpoint is checked), except
    on a warm resume (below).

    Both run each time the session's driver starts: its start and every resume (a gateway
    restart, a resumed plan). The worker is checked again each time
    (``ExecutionSite.preflight``: nothing an earlier check found is kept) and the record keeps the last
    check that passed (``preflight``); a failed check raises ``worker_preflight_failed`` and no
    container opens. An open container is kept (``ExecutionSite.open``) and remembered
    (``warm.remember``); a failed ``opened`` forgets the plan's kept Projects. Once they are open,
    a gear that names a VLM endpoint (``vlm_endpoint``) checks it from inside them
    (``ExecutionSite.check_vlm``): it fails with ``worker_preflight_failed`` too.

    A resume after an answered decision (``resume`` in the record, popped always) skips both when
    the containers the session left open are still warm (``warm.warm``: same worker instance,
    within ``execution.warm_resume_seconds``, same images, every container still open), keeping
    the record's previous ``preflight`` and logging ``gear.resumed_warm``."""
    job = record["job"]
    plan_id, project_id = job["plan_id"], execution_project_id(job["revision"], Stage.RUN)
    record = {**records.load(job_id)}
    resuming = record.pop("resume", None) is not None  # the marker never survives into a later resume
    records.save(job_id, {**record, "opening": OPENING_WORKER})
    warmed = False
    try:
        now = warm._now()
        entry = warm.warm(site, plan_id, project_id, now) if resuming else None
        if entry is not None:  # the decision was answered while the containers stayed open
            warmed = True
            log_event(
                _LOGGER,
                "gear.resumed_warm",
                gear=records.gear,
                job_id=job_id,
                plan_id=plan_id,
                project_id=project_id,
                worker_id=entry.worker_id,
                age_s=round(now - entry.opened_at),
            )
        else:
            site.sweep_jobs()  # the retention sweep runs when a gear session starts here
            opened_site = budget_site(site, job)
            checked = opened_site.preflight(plan_id, project_id)
            records.save(
                job_id, {**records.load(job_id), "preflight": checked, "opening": OPENING_CONTAINERS}
            )
            opened = opened_site.open(plan_id, project_id)
            endpoint = vlm_endpoint(job) if vlm_endpoint is not None else None
            if endpoint is not None:
                records.save(job_id, {**records.load(job_id), "opening": OPENING_VLM})
                opened.check_vlm(plan_id, project_id, endpoint)
            _remember(site, plan_id, project_id, checked)
    except Exception:
        warm.forget(plan_id)
        raise
    finally:
        record = records.load(job_id)
        record.pop("opening", None)
        records.save(job_id, record)
    return {**record, "_warm": True} if warmed else record


def _remember(site: ExecutionSite, plan_id: str, project_id: str, checked: Mapping[str, Any]) -> None:
    """Keep the plan Project as warm for a resume after an answered decision (``warm.remember``),
    when the check told the worker's identity and the site knows its configured images."""
    worker_id, instance_id = checked.get("worker_id"), checked.get("instance_id")
    execution = getattr(site, "execution", None)
    if worker_id and instance_id and execution is not None:
        others = tuple(
            (report["worker_id"], report["instance_id"])
            for report in (checked.get("workers") or {}).values()
            if report.get("worker_id") and report.get("instance_id") and report["worker_id"] != worker_id
        )
        warm.remember(
            plan_id,
            project_id,
            worker_id,
            instance_id,
            tuple(sorted(execution.images)),
            dict(checked),
            others,
        )


def finished(
    site: ExecutionSite, record: dict[str, Any], bound: BoundRunner, run: Mapping[str, Any]
) -> dict[str, Any]:
    """The session record once its run ended: succeeded with its result
    (``gear_result.session_result``), or failed with the reason the run gives none.
    """
    context = site.context
    ended = EndedRun(record, run, bound.runner, lambda ended: run_parts(ended, bound, context))
    try:
        result = session_result(ended, bound, context, site.offers())
    except NoResult as none:
        return {**record, "state": SessionState.FAILED, "error": str(none)}
    return {**record, "state": SessionState.SUCCEEDED, "result": result}


def _prepared(
    records: SessionRecords, site: ExecutionSite, job_id: str, record: dict[str, Any], control: SessionCancel
) -> dict[str, Any]:
    """The record with its job's model files prepared once (``gear_models``), saving ``preparing``."""
    if "prepared" in record:
        return record
    report = _prepare_report(
        lambda value: records.save(job_id, {**(records.load(job_id) or {}), "preparing": value}), control
    )
    job, prepared = prepare_models(site.context, site.model_store, site.providers, record["job"], report)
    record = {**records.load(job_id), "job": job, "prepared": prepared}
    record.pop("preparing", None)
    records.save(job_id, record)
    if prepared:
        models = sorted(prepared["models"])
        log_event(_LOGGER, "gear.models_prepared", gear=records.gear, job_id=job_id, models=models)
    return record


def _prepare_report(save: Callable[[dict[str, Any]], None], control: SessionCancel) -> Callable[..., None]:
    """A download's progress callback: every ``PREPARE_REPORT_SECONDS``, check cancel and save progress."""
    saved_at = [0.0]

    def report(uri: str, done: int, total: int | None) -> None:
        now = time.monotonic()
        if now - saved_at[0] >= PREPARE_REPORT_SECONDS or (total is not None and done >= total):
            control.check_cancelled()
            saved_at[0] = now
            save({"uri": uri, "bytes": done, "total": total})

    return report
