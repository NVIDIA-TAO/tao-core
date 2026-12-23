# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gear sessions on the workflow runner (``cv/runner``): one session class for every gear.

``GearSessions`` is the backend (an ``ExecutionPort``) the plan loop calls for the stages of one
name: ``submit`` records the request and starts the session's driver (``driver.py``), ``status``
and ``progress`` read the session record (``records.py``), ``result`` is the session's result once
its run ended, ``cancel`` stops it, and ``pending_decision`` / ``answer_decision`` serve a run parked
on a decision. The run spec a session runs is built in ``build.py``. ``../README.md`` tells how a
session runs from its request to its result.
"""

import json
import logging
import os
import time
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from khai.core.cv.container import (
    LOG_FILE,
    OUTPUTS_DIR,
    PROGRESS_FILE,
    RESULT_FILE,
    JobState,
    JobStatus,
    Stage,
    execution_project_id,
)
from khai.core.cv.schema.gears import GearRequest
from khai.core.cv.validation import json_schema
from khai.core.cv.vocab import ErrorCode, StepState
from khai.core.errors import ConflictError, KhaiError, NotFoundError
from khai.harness.cv.context import ASTRA_METHOD, ENDPOINT_PARAMS, GAP_MODULE
from khai.harness.cv.errors import fail
from khai.harness.cv.methods import effective_methods
from khai.harness.cv.registries.models import EVALUATE_OPERATION
from khai.harness.cv.registries.workflows import resolve_workflow
from khai.harness.cv.runner.job_client import (
    OPERATIONS_DIR,
    job_id,
    job_placements,
    job_timings,
    killed_job,
    loggable,
)
from khai.harness.cv.runner.run_spec import run_key
from khai.harness.cv.runner.steps import BoundRunner
from khai.harness.cv.runner.workflows import WorkflowSources, round_of
from khai.harness.cv.runner.workspace import WorkspaceProviders
from khai.harness.cv.schema import merged, schema_issues
from khai.harness.cv.sessions import build, driver
from khai.harness.cv.sessions.records import (
    JOB_STATES,
    OPENING_VLM,
    OPENING_WORKER,
    RESUME_DECISION,
    RETRIED_ON_RESUME,
    RETRY_ON_RESUME,
    SESSIONS_DIR,
    SessionRecords,
    SessionState,
    past_deadline,
)
from khai.harness.cv.site.preflight import GIGABYTE, PLAN_FAILING_CODES, iso
from khai.harness.cv.site.site import ExecutionSite, execution_settled, execution_usage
from khai.harness.logs import bind, log_event

_LOGGER = logging.getLogger(__name__)
REQUEST_SCHEMA = json_schema(GearRequest)
REQUEST_DEFAULTS = {"config": {}, "heldout": {}}  # what a request may leave out, as the driver reads it
EVIDENCE_FILES = 50  # how many of a model release's files a session's evidence lists
EVIDENCE_JOBS = 3  # how many of a failed step's latest Jobs a session's evidence shows
EVIDENCE_OUTPUT_LINES = 30  # how many of the last lines of a Job's operation.log it shows
EVIDENCE_TAIL_BYTES = 64 * 1024  # how much of the end of a Job's file is read for its last lines
DATA_GEAR = "data_gear"  # the gear whose gap analysis' VLM endpoint its session checks (``vlm_endpoint``)


class GearSessions:
    """The backend of the stages of one name: one session per job id on the workflow runner (see
    ``../README.md``). ``gear``: the stages' name (a gear's, or a workflow's id for steps that
    are no gear's); its session records live under ``sessions/<gear>``. ``submit`` of a
    known job id is a no-op, so a retried submit never starts a second session, but for a session
    its worker's failed preflight check, a rate-limited gap analysis or a killed Job ended: that
    session resumes (``_resume``; the stage runner submits it again only when its plan was resumed).
    """

    def __init__(self, site: ExecutionSite, gear: str) -> None:
        self._site = site
        self.gear = gear
        self._sessions = site.root / SESSIONS_DIR / gear
        self._records = SessionRecords(self._sessions, gear)

    def submit(self, job_id: str, job: Mapping[str, Any]) -> None:
        record = self._load(job_id)
        if record is not None:
            resubmitted = bool(record.get("job")) and job.get("revision") != record["job"].get(
                "revision"
            )
            if record["state"] == SessionState.FAILED and (_resumable(record) or resubmitted):
                _resume(self, job_id, record, job if resubmitted else None)
            return
        self._save(job_id, {"job": self._request(job), "state": SessionState.SUBMITTED})
        self._drive(job_id)

    def change_runtime_config(self, job_id: str, config: Mapping[str, Any]) -> None:
        """Merge ``config`` (settings that change only how the work runs: the model's
        ``runtime_config``, which its binding's identity leaves out) into the session's model
        configuration, so the steps still to run use it, and record the change (``runtime_changes``).
        ``unknown_id`` for a job without a session."""
        record = self._load(job_id)
        if record is None:
            fail(ErrorCode.UNKNOWN_ID, f"No {self.gear} session {job_id}")
        job = {**record["job"], "config": merged(record["job"].get("config") or {}, config)}
        changes = [*record.get("runtime_changes", ()), {"config": dict(config), "at": time.time()}]
        self._save(job_id, {**record, "job": job, "runtime_changes": changes})
        log_event(
            _LOGGER,
            "gear.runtime_config_changed",
            gear=self.gear,
            job_id=job_id,
            config=dict(config),
        )

    def _request(self, job: Mapping[str, Any]) -> dict[str, Any]:
        """The validated session request of ``job``: schema-checked, defaults filled, its
        workflow's version resolved and its GPU-hour budget as the run's execution budget."""
        issue = self.request_issue(job)
        if issue:
            fail(ErrorCode.INVALID_ARGUMENTS, f"Invalid {self.gear} session request: {issue}")
        request = {**REQUEST_DEFAULTS, **job}
        if "workflow" in job:
            workflow = resolve_workflow(
            job["workflow"], self._site.context.workflows, given=job.get("inputs") or {}
        )
            version = job.get("workflow_version", workflow.version)
            workflow.check_version(version)
            request["workflow_version"] = version
        hours = (request.get("budget") or {}).get("gpu_hours")
        if hours is not None:
            request["execution_budget_seconds"] = hours * 3600
            request["execution_budget_group"] = execution_project_id(request["revision"], Stage.RUN)
        return request

    def request_issue(self, job: Mapping[str, Any]) -> str | None:
        """Why ``job`` is no session request (``GearRequest``): what its JSON Schema refuses,
        naming the field, else a rule the schema cannot say (a sealed role among the datasets);
        None for a valid one.
        """
        issues = schema_issues(REQUEST_SCHEMA, job)
        if issues:
            return issues[0]
        try:
            GearRequest.check(job, "request")
        except ValueError as error:
            return str(error)
        return None

    def status(self, job_id: str) -> JobStatus | None:
        record = self._load(job_id)
        if record is None:
            return None
        if record["state"] == SessionState.AWAITING_DECISION:
            record = self._recover_answer(job_id, record)
        state = record["state"]
        seconds = execution_usage(self._site, record)
        if state in JOB_STATES:
            if not execution_settled(self._site, record):
                self._site.release(record["job"]["plan_id"], state)
                return JobStatus(JobState.RUNNING, gpu_seconds=seconds)
            seconds = execution_usage(self._site, record)  # stop confirmation may have closed an interval
            return JobStatus(
                JOB_STATES[state],
                record.get("error"),
                seconds,
                record.get("error_code"),
                record.get("error_details"),
            )
        if state != SessionState.AWAITING_DECISION or past_deadline(record["decision"]):
            self._drive(job_id)  # resume a session no driver of this process advances
        return JobStatus(JobState.RUNNING, gpu_seconds=seconds)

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
        if record.get("decisions"):
            progress["decisions"] = list(record["decisions"])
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
                if step["component"].startswith(EVALUATE_OPERATION + ".")
                and status[step["id"]] == StepState.COMPLETED
                and (metrics := _metrics(providers, states[step["id"]].get("result")))
            ],
        )
        if run.get("loop_deadline"):
            progress["loop_ends_at"] = iso(run["loop_deadline"])
        return progress

    def job_timings(self, job_id: str) -> dict[str, dict[str, Any]]:
        """The Job timing totals of the session's run by step (``runner.job_client.job_timings``):
        each step's ended-Job count, summed phase durations and request/result bytes; empty
        before the run exists or on a site that runs no Jobs."""
        record = self._load(job_id)
        if record is None or getattr(self._site, "execution", None) is None:
            return {}
        run = self._run_of(record)
        if run is None:
            return {}
        return job_timings(self._site.providers.work, run["id"])

    def placement(self, job_id: str) -> dict[str, Any] | None:
        """Where the session's run Jobs ran (``runner.job_client.job_placements``): ``worker`` —
        the one worker id every placed Job's record names, or the ``{step: worker}`` map when they
        differ — and ``image`` the same way (a step's Jobs run in its operation's image, so a run's
        images commonly differ); ``None`` before a Job ran or on a site that runs none. The run
        control bridge merges it into the step's recorded ``job``.
        """
        record = self._load(job_id)
        if record is None or getattr(self._site, "execution", None) is None:
            return None
        run = self._run_of(record)
        if run is None:
            return None
        placed = job_placements(self._site.providers.work, run["id"])
        if not placed:
            return None

        def collapsed(key: str) -> Any:
            values = {entry.get(key) for entry in placed.values()}
            values.discard(None)
            if len(values) == 1:
                return next(iter(values))
            return {step: entry.get(key) for step, entry in placed.items() if entry.get(key) is not None}

        return {"worker": collapsed("worker"), "image": collapsed("image")}

    def evidence(self, job_id: str) -> dict[str, Any] | None:
        """What a diagnosis of the session needs, from what it saved (no Job, worker or source is asked):
        its ``state``; before its run, its ``phase``; its ``error``, ``error_code`` and ``error_details``;
        the download it was making (``preparing``); each model release it used, was downloading or
        needed (its job's checkpoint source, its error's ``uri``) as ``models``: the models store's
        listing of its files, ``held: false`` when the store has none; its run's ``status`` and
        ``reason`` and its failed or uncertain steps (``failed_steps``: each one's attempt, error and
        error code, and its latest Jobs: their result, the end of their log, their last progress and
        the compute journal's record, ``_step_jobs``). None for an unknown session."""
        record = self._load(job_id)
        if record is None:
            return None
        saved = ("state", "error", "error_code", "error_details", "preparing", "decisions")
        evidence: dict[str, Any] = {key: record[key] for key in saved if record.get(key) is not None}
        if record.get("spec") is None:
            evidence["phase"] = _preparation_phase(record)
        checkpoint = (record.get("job") or {}).get("checkpoint")
        uris = [
            *((record.get("prepared") or {}).get("models") or {}),
            (record.get("preparing") or {}).get("uri"),
            checkpoint.get("source") if isinstance(checkpoint, Mapping) else None,
            (record.get("error_details") or {}).get("uri"),
        ]
        uris = [uri for uri in dict.fromkeys(uris) if isinstance(uri, str) and "://" in uri]
        if uris:
            evidence["models"] = [self._release_files(uri) for uri in uris]
        try:
            run = self._run_of(record)
        except (KhaiError, OSError, ValueError, KeyError):  # the run's record is unreadable
            evidence["run"] = {"error": "the run's record cannot be read"}
            return evidence
        if run is not None:
            evidence["run"] = {"id": run["id"], "status": run["status"], "reason": run.get("reason")}
            journal: dict[str, dict[str, Any]] = {}
            evidence["failed_steps"] = [
                {
                    "step": step,
                    "status": state["status"],
                    "attempt": state.get("attempt"),
                    "error": (state.get("error_detail") or {}).get("message"),
                    "error_code": (state.get("error_detail") or {}).get("error_code"),
                    "jobs": self._step_jobs(run["id"], step, journal),
                }
                for step, state in run["steps"].items()
                if state["status"] in (StepState.FAILED, StepState.UNCERTAIN)
            ]
        return evidence

    def _step_jobs(
        self, run_id: str, step: str, journal: dict[str, dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """The evidence of the latest Jobs (``EVIDENCE_JOBS``, oldest first) that the run's ``step``
        submitted (its submission records: every attempt's Job), each from what this host keeps of it
        (``_job_evidence``); none on a site that runs no Jobs. ``journal`` caches each plan's compute
        journal records by Job id."""
        if getattr(self._site, "execution", None) is None:
            return []
        submitted = []
        for path in (Path(self._site.providers.work) / run_id / OPERATIONS_DIR).glob("*.json"):
            try:
                saved = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            request = saved.get("request") if isinstance(saved, Mapping) else None
            if isinstance(request, Mapping) and request.get("step_id") == step:
                submitted.append((saved.get("submitted_at") or 0.0, request))
        submitted.sort(key=lambda item: item[0])
        return [self._job_evidence(request, journal) for _, request in submitted[-EVIDENCE_JOBS:]]

    def _job_evidence(
        self, request: Mapping[str, Any], journal: dict[str, dict[str, Any]]
    ) -> dict[str, Any]:
        """One Job's evidence, from its folder and the compute journal (no worker is asked): its
        ``job_id`` and ``folder``; what its ``outputs/result.json`` says (``result``: its status and
        error); the last lines of its ``outputs/operation.log`` (``output``, ``EVIDENCE_OUTPUT_LINES``);
        its last progress line (``progress``); and the journal's record of it (``journal``: its state,
        exit code, error and times), each when there is one. Secrets are masked; long values are cut
        (``loggable``). A Job run over S3 keeps its log and progress on the worker until it succeeds."""
        identity = job_id(request)
        folder = self._site.folder(request)
        found: dict[str, Any] = {"job_id": identity, "folder": str(folder)}
        for key in ("worker", "image"):  # where the Job ran (its record's placement)
            if request.get(key) is not None:
                found[key] = request[key]
        result = _json_file(folder / OUTPUTS_DIR / RESULT_FILE)
        if isinstance(result, Mapping) and ("status" in result or "error" in result):
            found["result"] = loggable(
                {key: result[key] for key in ("status", "error") if key in result}
            )
        output = _last_lines(folder / OUTPUTS_DIR / LOG_FILE, EVIDENCE_OUTPUT_LINES)
        if output:
            found["output"] = [loggable(line) for line in output]
        progress = _last_lines(folder / PROGRESS_FILE, 1)
        if progress:
            try:
                found["progress"] = loggable(json.loads(progress[0]))
            except ValueError:
                found["progress"] = loggable(progress[0])
        plan_id = str(request.get("plan_id"))
        if plan_id not in journal:
            journal[plan_id] = self._journal_records(plan_id)
        if identity in journal[plan_id]:
            found["journal"] = loggable(journal[plan_id][identity])
        return found

    def _journal_records(self, plan_id: str) -> dict[str, dict[str, Any]]:
        """The compute journal's record of each Job of ``plan_id``, by Job id, from the compute backend's
        own read of its journal file (``job_records``); empty when the backend keeps none."""
        read = getattr(getattr(self._site, "compute", None), "job_records", None)
        if read is None:
            return {}
        try:
            return {record["job_id"]: record for record in read(plan_id) if record.get("job_id")}
        except (KhaiError, OSError):
            return {}

    def _release_files(self, uri: str) -> dict[str, Any]:
        """The models store's listing of release ``uri`` (pinned version, folder, files with sizes), from
        the store alone (``held``)."""
        store = self._site.model_store
        try:
            held = store.held(uri) if store is not None and hasattr(store, "held") else None
        except KhaiError as error:  # the store's copy was changed
            return {"uri": uri, "held": False, "error_code": error.code}
        if held is None:
            return {"uri": uri, "held": False}
        files = [{"path": entry["path"], "size": entry["size"]} for entry in held.files]
        return {
            "uri": uri,
            "held": True,
            "pinned": held.pinned,
            "folder": str(held.folder),
            "files": files[:EVIDENCE_FILES],
            "file_count": len(files),
        }

    def _run_of(self, record: Mapping[str, Any]) -> dict[str, Any] | None:
        """The session's run: the one it recorded when the run ended, else the live run its revision's
        key created (a session learns its run id only when the run ends or parks), else None."""
        providers = self._site.providers
        if providers is None:  # a bound test site without a store: no run to reconcile
            return None
        runs = providers.runs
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
        if record is None or record["state"] in JOB_STATES:
            return
        self._sessions.mkdir(parents=True, exist_ok=True)
        self._records.cancel_marker(job_id).touch()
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
        record = self._recover_answer(job_id, record)
        return record["decision"] if record["state"] == SessionState.AWAITING_DECISION else None

    def decision_history(self, job_id: str) -> list[dict[str, Any]]:
        """Read the durable history: the session record's receipts plus the engine's
        ``decision_metadata``, deduplicated."""
        record = self._load(job_id) or {}
        return self._answer_history(record)

    def _answer_history(self, record: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Merge the session record's decision receipts with the engine's atomic answer
        metadata (a record since v0.1 may hold a given answer in only one of the two)."""
        history = [dict(item) for item in record.get("decisions", [])]
        represented = Counter(json.dumps(item, sort_keys=True) for item in history)
        run = self._run_of(record) if record.get("run_id") else None
        for state in (run or {}).get("steps", {}).values():
            for entry in state.get("decision_metadata", []):
                item = dict(entry["metadata"])
                key = json.dumps(item, sort_keys=True)
                if represented[key]:
                    represented[key] -= 1
                else:
                    history.append(item)
        return history

    def _recover_answer(self, job_id: str, record: dict[str, Any]) -> dict[str, Any]:
        """Restore a receipt only when the engine proves it accepted that parked step's answer."""
        run = self._run_of(record)
        step = record["decision"]["step"]
        state = (run or {}).get("steps", {}).get(step, {})
        entries = state.get("decision_metadata", [])
        if (
            state.get("status") == StepState.AWAITING_REVIEW
            or not entries
            or entries[-1]["decision"] != state.get("decision")
            or entries[-1]["metadata"].get("step") != step
        ):
            return record
        record = {**record, "state": SessionState.RUNNING, "decisions": self._answer_history(record)}
        self._save(job_id, record)
        return record

    def answer_decision(
        self,
        job_id: str,
        step: str,
        answer: Mapping[str, Any],
        answered_by: str,
        provenance: Mapping[str, Any] | None = None,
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
        answered = {"step": step, "point": record["decision"]["point"], "answered_by": answered_by}
        if provenance is not None:
            answered["provenance"] = dict(provenance)
        try:
            self._runner(record["job"])[0].runner.answer_decision(
                record["run_id"], step, answer, metadata=answered
            )
        except ValueError as error:
            fail(ErrorCode.INVALID_ARGUMENTS, str(error))
        decisions = [*record.get("decisions", []), answered]
        self._save(
            job_id,
            {**record, "state": SessionState.RUNNING, "decisions": decisions, "resume": RESUME_DECISION},
        )
        self._drive(job_id)

    # --- the driver

    def _drive(self, job_id: str) -> None:
        """Start the session's driver thread unless one of this process advances it."""
        driver.drive(job_id, lambda: driver.advance(self._records, self._site, job_id, self._run))

    def _run(self, job_id: str, record: dict[str, Any]) -> dict[str, Any]:
        steps = driver.SessionSteps(self._opened, self._runner, self.spec, self.sources, self.finished)
        # Every line the session's steps and Jobs log names its gear and plan: this thread carries
        # none of the executor's bound ids.
        with bind(gear=self.gear, plan_id=record["job"].get("plan_id")):
            return driver.run(self._records, self._site, job_id, record, steps)

    def _opened(self, job_id: str, record: dict[str, Any]) -> dict[str, Any]:
        """The record once its worker passed the preflight check and the containers of its job's plan
        Project are open (``driver.opened``), and once it checked the VLM endpoint the gear names
        (``vlm_endpoint``)."""
        return driver.opened(self._records, self._site, job_id, record, self.vlm_endpoint)

    def vlm_endpoint(self, job: Mapping[str, Any]) -> Mapping[str, str] | None:
        """The VLM endpoint the session checks from inside its containers once they are open
        (``ExecutionSite.check_vlm``: its ``model``, ``base_url`` and ``api_key_env``): the gap
        analysis' when the session runs it (the data gear's) and it runs Astra with its VLM checks
        (``verify``); None checks none."""
        if self.gear != DATA_GEAR or not job.get("methods"):
            methods = {}
        else:
            host = (
                self._site.context.host(job["binding"]) if job.get("binding") else None
            )
            methods = effective_methods(self._site.context, job["methods"], host)
        gap = methods.get(GAP_MODULE) or {}
        if gap.get("name") != ASTRA_METHOD or (gap.get("params") or {}).get("verify") is False:
            return None
        params = {
            **self._site.context._method_params(GAP_MODULE, ASTRA_METHOD),
            **(gap.get("params") or {}),
        }
        if not all(params.get(key) for key in ("model", "base_url")):
            return None
        return {key: str(params.get(key) or "") for key in ENDPOINT_PARAMS}

    def finished(
        self, record: dict[str, Any], bound: BoundRunner, run: Mapping[str, Any]
    ) -> dict[str, Any]:
        """The session record once its run ended: succeeded with its result
        (``gear_result.session_result``), or failed with the reason the run gives none.
        """
        return driver.finished(self._site, record, bound, run)

    def spec(self, job: Mapping[str, Any], driver: build.Driver) -> dict[str, Any]:
        """The revision's run spec, from the session's job (``build.run_spec``): the data the
        workflow reads staged and checked (``staged``), the experiment checked, the run stamped with
        the job's gear. The data gear's spec also carries its gap analysis' endpoint
        (``decision_endpoint``) and, when Astra is its method, the endpoint pinned into the method's
        params — credential reference included — so the Job still uses the DEFT profile it was saved
        under across gateway restarts.
        """
        spec = build.run_spec(self._site.context, job, driver, self.staged)
        if self.gear == DATA_GEAR:
            spec = self._pin_decision_endpoint(job, spec)
        return spec

    def _pin_decision_endpoint(
        self, job: Mapping[str, Any], spec: dict[str, Any]
    ) -> dict[str, Any]:
        """The run spec with the data gear's decision endpoint recorded (``decision_endpoint``) and
        Astra's endpoint params pinned into its ``methods.gap_analysis`` when Astra is the module's
        resolved method: the Job's route and credential reference are those of the DEFT profile the
        action ran with, not the gateway's at a later restart."""
        methods = spec.get("methods") or {}
        context = self._site.context
        astra = context.vlm_endpoint or {
            **context._method_params(GAP_MODULE, ASTRA_METHOD),
            **(methods.get(GAP_MODULE, {}).get("params") or {}),
        }
        spec["decision_endpoint"] = {key: astra[key] for key in ("model", "base_url")}
        if (methods.get(GAP_MODULE) or {}).get("name") == ASTRA_METHOD:
            params = methods[GAP_MODULE].get("params") or {}
            methods[GAP_MODULE] = {
                "name": ASTRA_METHOD,
                "params": {**params, **{key: astra[key] for key in ENDPOINT_PARAMS}},
            }
            spec["methods"] = methods
        return spec

    def sources(self, job: Mapping[str, Any]) -> WorkflowSources:
        """Where the run spec's workflow comes from (``build.workflow_sources``): a request's own
        workflow travels in the session's job, a predefined one is the runner's own.
        """
        return build.workflow_sources(self._site.context, job)

    def staged(self, job: Mapping[str, Any], data: Mapping[str, Any], driver: build.Driver) -> build.Staged:
        """``data`` (the job's datasets the workflow reads, by role) staged and checked
        (``build.staged_data``): the staging context, the dataset references and their profiles.
        """
        return build.staged_data(self._site, job, data, driver)

    def _runner(self, job: Mapping[str, Any]) -> tuple[BoundRunner, WorkspaceProviders]:
        """A runner of the session's revision with the request's model bound (``build.bound_runner``)."""
        return build.bound_runner(self._site, job)

    # --- the session records

    def _load(self, job_id: str) -> dict[str, Any] | None:
        """The session's record; None for an unknown session."""
        return self._records.load(job_id)

    def _save(self, job_id: str, record: Mapping[str, Any]) -> None:
        self._records.save(job_id, record)



def _json_file(path: Path) -> Any:
    """The JSON value of the file ``path``; None when it is missing or not JSON."""
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _last_lines(path: Path, count: int) -> list[str]:
    """The last ``count`` non-empty lines of the text file ``path`` (read from its last
    ``EVIDENCE_TAIL_BYTES``); empty when it is missing."""
    try:
        with path.open("rb") as stream:
            size = stream.seek(0, os.SEEK_END)
            stream.seek(max(0, size - EVIDENCE_TAIL_BYTES))
            text = stream.read().decode("utf-8", "replace")
    except OSError:
        return []
    lines = text.splitlines()
    if size > EVIDENCE_TAIL_BYTES:
        lines = lines[1:]  # the first line read is partial
    return [line for line in lines if line.strip()][-count:]


def _resume(
    sessions: GearSessions,
    job_id: str,
    record: Mapping[str, Any],
    request: Mapping[str, Any] | None = None,
) -> None:
    """Resume a session a plan-failing error ended (its worker's failed preflight check, a site
    input the gateway could not read, a rate-limited gap analysis or a killed Job; submitted
    again: its plan was resumed, or the plan's user retry reset its step): as it was before
    (running once its
    run spec exists, else submitted), its error dropped, and driven again, so it checks the
    worker again and continues where it stopped (its prepared model files, its staged data, its
    saved run). ``request`` is the resubmitted job, enriched like a new submission's (its
    validated request carrying the run's execution budget) and replacing the recorded one — a
    retry submits the step under a newer plan revision — while ``prepared`` is dropped so the
    model files resolve again (``ensure`` reuses the held release): a kept ``prepared`` would
    leave the request's catalog-source checkpoint unresolved. After a rate limit or a killed Job,
    the step that failed with it runs again as a new attempt (``RETRY_ON_RESUME``, which
    ``_recover`` acts on once)."""
    state = SessionState.RUNNING if record.get("spec") is not None else SessionState.SUBMITTED
    kept = {
        key: value
        for key, value in record.items()
        if key not in ("error", "error_code", "error_details", "resume")
    }
    if request is not None:
        # A resubmitted request's checkpoint arrives in catalog-source form again — drop the
        # recorded ``prepared`` so ``_prepared`` resolves the model files once more (``ensure``
        # reuses the held release, nothing downloads): a kept ``prepared`` would skip it and the
        # run's checkpoint check refuse the source form.
        kept["job"] = sessions._request(request)
        kept.pop("prepared", None)
    code = (
        ErrorCode.JOB_KILLED.value
        if killed_job(record.get("error_code"), record.get("error"))
        else record.get("error_code")
    )
    if code in RETRIED_ON_RESUME:
        kept[RETRY_ON_RESUME] = code
    sessions._save(job_id, {**kept, "state": state})
    log_event(
        _LOGGER,
        "gear.session_resumed",
        gear=sessions.gear,
        job_id=job_id,
        state=state,
        after=record.get("error_code"),
    )
    sessions._drive(job_id)


def _resumable(record: Mapping[str, Any]) -> bool:
    """Whether a session that failed with ``record`` resumes when submitted again: its error code is one of
    ``PLAN_FAILING_CODES``, or its Job was killed (``killed_job``, also as recorded before ``job_killed``)."""
    return record.get("error_code") in PLAN_FAILING_CODES or killed_job(
        record.get("error_code"), record.get("error")
    )


def _preparation_phase(record: Mapping[str, Any]) -> str:
    """What a session does before its run spec exists: checking the worker (its preflight check),
    opening the containers, downloading model files, else staging data."""
    if record.get("opening") == OPENING_WORKER:
        return "checking the worker (its preflight check: registry login, GPUs, disk space, files)"
    if record.get("opening") == OPENING_VLM:
        return "checking the gap analysis' VLM endpoint from inside the gear container"
    if record.get("opening"):
        return "opening the gear containers (the worker pulls their images)"
    if "prepared" in record:
        return "staging the data"
    preparing = record.get("preparing")
    if not preparing:
        return "preparing the model files"
    total = preparing.get("total")
    done = f"{preparing['bytes'] / GIGABYTE:.1f}"
    size = f" / {total / GIGABYTE:.1f} GB" if total else " GB"
    return f"downloading {preparing['uri']} ({done}{size})"


def _metrics(providers: WorkspaceProviders, result: Any) -> dict[str, float] | None:
    """The metrics an evaluation step's saved result reports, or None."""
    if not isinstance(result, Mapping):
        return None
    try:
        return dict(providers.artifacts.read_json(result).get("metrics") or {}) or None
    except (OSError, ValueError):
        return None
