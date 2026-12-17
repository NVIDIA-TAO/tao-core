# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Operations: the one place the host turns work into Jobs (contract, ``khai.core.cv.container``); the
planner runs none.

Every step that touches data or a model, and every planning-time dataset read, is one Job whose
``job.json`` is a ``JobRequest`` with a ``khai.core.cv.schema.packs.PackJob`` payload (``payload_type``
``OPERATION_TYPE``):

    OperationClient.run(submission, job)
      1. key the Job: idempotency_key = digest(payload, input digests, plan / revision / run / step); the
         Job id is derived from it, so a retry finds the same Job
      2. an earlier intent for that key? -> the Job's ``status`` first; never a blind second
         submit. A planning Job whose earlier attempt ended without succeeding is the next attempt
         instead (``attempt`` in the key): a later check sees data or worker code changed since. A run's
         Job keeps its one attempt.
      3. a cancelled run submits no new Job (``control.check_cancelled``); otherwise persist the
         submission intent (``work/<run_id>/operations/<sha256(key)>.json``), stage every cache
         object the Job reads as its ``inputs/<sha256>``, then submit it
      4. poll its status every ``execution.poll_s`` until the Job ends (``execution.timeout_s``, or the
         call's own timeout: then cancel); a run cancel is forwarded as a cancel and waits for the
         Job's terminal state
      5. the Job's usage is kept on the submission record (the run's cost receipts): its GPU-seconds
         (``job_usage``) and the time it counts against the plan's execution budget (``job_execution``);
         a failure raises ``OperationFailed`` with the worker's error (its ``result.json``); a success
         copies every output the Job's ``manifest.json`` lists into the cache (verified by sha256) and
         opens ``result.json``

``OperationComponent`` is a runner component whose work is one Job (analyzers, mining, the pool check,
model operations, the model gear's pack-backed work); ``DatasetOperations`` are the dataset services
(probe, profile, snapshot, check_disjoint) that staging and graph building read
data through. Each Job carries the decision values its work uses, resolved here from the
client's defaults (``khai.core.cv.resolved``): the worker decides nothing from its own.

Every Job runs on a GPU worker through ComputeController, in a container of the gear site
(``gear_session.GearSite``, over the gateway's injected khai.integrations ``RegisteredCompute``): the
client never starts a process.

The gateway log shows each Job: the gear site logs its submission (``job.submitted``: the ``khai-op``
command, its image and its arguments, ``loggable``), the client a re-attached one (``job.reattached``)
and its end (``job.finished``: its state, time since submission, GPU time and, when it did not succeed,
its error).
"""

import hashlib
import json
import logging
import re
import signal
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import Any

from khai.core.cv.container import (
    MANIFEST_FILE,
    RESULT_FILE,
    JobRequest,
    JobState,
    JobStatus,
    Stage,
    execution_project_id,
)
from khai.core.cv.payloads import OPERATION_TYPE
from khai.core.cv.resolved import DATASETS, Uses, resolve, with_values
from khai.core.cv.schema import CONTRACT_VERSION
from khai.core.cv.schema.packs import IMAGES_DIR, LABEL_MAP_FILE, PackJob, PackResult
from khai.core.cv.validation import atomic_json, canonical_json, digest
from khai.core.cv.vocab import ArtifactSchema, ErrorCode, IdPrefix, Operation, StopCause
from khai.core.errors import ErrorCategory, ErrorInfo, KhaiError
from khai.harness.cv.errors import RunCancelled
from khai.harness.cv.ids import new_id
from khai.harness.logs import log_event

_LOGGER = logging.getLogger(__name__)

OPERATIONS_DIR = "operations"  # work/<run_id>/operations/<sha256(key)>.json: submission intents
COMPONENT_OPTION, REQUEST_OPTION = "component", "request"  # PackJob.options of a component Job
JOB_ID_DIGITS = 32  # hex digits of the key that name a Job
# A failed Job's codes that are not the work's failure but its worker's: the Job was lost with a worker that
# restarted, so a new attempt of its step may run it again (the gear session's recovery)
JOB_LOST = "job_execution_uncertain"  # a restarted worker's Job whose execution outcome is unknown
RETRYABLE_JOB_CODES = frozenset({JOB_LOST})
JOB_KILLED = ErrorCode.JOB_KILLED.value  # a Job its host killed (out of memory): the plan fails, resumable
# A Job its worker stopped when its accounting database was unavailable: the plan fails and resumes by itself.
WORKER_STOPPED = ErrorCode.WORKER_ACCOUNTING_UNAVAILABLE.value
KILLED_EXIT = 128 + signal.SIGKILL  # the exit code of a process killed by SIGKILL (the kernel's OOM killer)

# A failed Job's error ends with the last lines of its output (its traceback), bounded.
LOG_TAIL_LINES = 12
LOG_TAIL_CHARS = 1500
SECRET = re.compile(  # an ``Authorization: Bearer <token>`` header loses its token, not just "Bearer"
    r"(?i)((?:api[_-]?key|token|secret|password|authorization)[\"']?\s*[=:]\s*)(?:bearer\s+)?\S+|bearer\s+\S+"
    r"|sk-[\w-]{8,}|nvapi-[\w-]{8,}|hf_[A-Za-z0-9]{8,}"
)
# A URL's query: a signed download URL carries its credentials there (NGC's, Hugging Face's, S3's).
URL_QUERY = re.compile(r"(https?://[^\s?#\"'<>]+)\?[^\s\"'<>]*")
# A Job's arguments in its log line (``loggable``): a longer string is cut, a longer list keeps its first
# items and counts the rest, and a nested value still longer as JSON is replaced by its size. Most
# Jobs' arguments are a few kilobytes; a component Job's inline request can be megabytes.
LOGGED_STRING_CHARS = 500
LOGGED_LIST_ITEMS = 10
LOGGED_VALUE_CHARS = 8000


def mask_secrets(text: str) -> str:
    """``text`` with secret-looking values (``SECRET``) and every URL's query string masked."""
    text = URL_QUERY.sub(r"\1?[redacted]", text)
    return SECRET.sub(lambda match: f"{match.group(1) or ''}[redacted]", text)


def masked_json(value: Any) -> Any:
    """A JSON value with the secrets of each of its strings masked (``mask_secrets``)."""
    if isinstance(value, str):
        return mask_secrets(value)
    if isinstance(value, Mapping):
        return {key: masked_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [masked_json(item) for item in value]
    return value


def masked_tail(text: str) -> str:
    """The last non-empty lines of a Job's output joined by `` | ``, bounded, secrets masked
    (``mask_secrets``)."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return mask_secrets(" | ".join(lines[-LOG_TAIL_LINES:])[-LOG_TAIL_CHARS:])


def loggable(value: Any) -> Any:
    """A Job's JSON arguments bounded for its log line, each string's secrets masked (``mask_secrets``):
    a string cut at ``LOGGED_STRING_CHARS``, a list cut to its first ``LOGGED_LIST_ITEMS`` items and a
    count of the rest, and a nested value still longer than ``LOGGED_VALUE_CHARS`` as JSON replaced by
    its size. A mapping at the top keeps every key. The Job's ``job.json`` keeps the whole value."""
    return _bounded(value, nested=False)


def _bounded(value: Any, nested: bool = True) -> Any:
    if isinstance(value, str):
        value = mask_secrets(value)
        if len(value) <= LOGGED_STRING_CHARS:
            return value
        return f"{value[:LOGGED_STRING_CHARS]}…<{len(value)} chars>"
    if isinstance(value, Mapping):
        bounded: Any = {str(key): _bounded(item) for key, item in value.items()}
    elif isinstance(value, (list, tuple)):
        bounded = [_bounded(item) for item in value[:LOGGED_LIST_ITEMS]]
        if len(value) > LOGGED_LIST_ITEMS:
            bounded.append(f"<{len(value) - LOGGED_LIST_ITEMS} more items>")
    else:
        return value
    size = len(json.dumps(bounded, default=str))
    return bounded if not nested or size <= LOGGED_VALUE_CHARS else f"<{size} chars>"


class OperationFailed(KhaiError):
    """A Job ended without a result: failed in the worker, timed out, or its cancellation was not
    confirmed. It keeps the category of its ErrorInfo (the worker's, or this client's).
    """

    def __init__(self, info: ErrorInfo) -> None:
        super().__init__(info.code, info.message, info.details, retryable=info.retryable)
        self.category = info.category


def failure(
    message: str, category: ErrorCategory = ErrorCategory.INTERNAL, **details: Any
) -> OperationFailed:
    """An ``op_failed`` OperationFailed raised by this client (``details``: e.g. ``remediation``)."""
    return OperationFailed(
        ErrorInfo(code=ErrorCode.OP_FAILED.value, message=message, category=category, details=details)
    )


@dataclass(frozen=True)
class OperationScope:
    """Whose operations: the plan, revision and run identities and the stage (``planning``, ``run``,
    ``final_benchmark``) every request of this scope carries.
    """

    plan_id: str
    revision: int
    run_id: str
    stage: Stage = Stage.RUN


@dataclass(frozen=True)
class Submission:
    """Where a Job comes from: its scope, the step that asks for it, the step's attempt and the run
    control a cancel arrives through.
    """

    scope: OperationScope
    step_id: str
    attempt: int = 0
    control: Any = None


@dataclass(frozen=True)
class Job:
    """What a Job does: the PackJob ``payload``, the cache references it reads (staged as its inputs,
    with every reference nested in a container artifact), its timeout (``None``:
    ``execution.timeout_s``) and the containers it reads without what they nest (``shallow``: a
    planning check reads a dataset's bundle, not its images).
    """

    payload: Mapping[str, Any]
    inputs: tuple = ()
    timeout_s: float | None = None
    shallow: tuple = ()


@dataclass(frozen=True)
class Outcome:
    """A succeeded Job: its ``result.json`` (``PackResult``) and every output file as a cache
    reference, by path.
    """

    result: dict[str, Any]
    files: dict[str, dict[str, str]]

    def document(self, cache: Any) -> Any:
        """The operation's result document (``PackResult.report``: the file the operation wrote its
        answer to).
        """
        name = self.result.get("report")
        if name not in self.files:
            raise failure(f"The {self.result['operation']} Job published no result document")
        return cache.read_json(self.files[name])


def killed_job(error_code: str | None, error: str | None) -> bool:
    """Whether a step's error is a Job its host killed: ``job_killed``, or, as recorded before that code
    existed, ``op_failed`` with the killed exit code (``KILLED_EXIT``) in its error."""
    legacy = error_code == ErrorCode.OP_FAILED.value and f"(exit code {KILLED_EXIT})" in (error or "")
    return error_code == JOB_KILLED or legacy


def job_id(request: Mapping[str, Any]) -> str:
    """The Job id of a request: deterministic, so a retried submit finds the same Job."""
    return f"{request['plan_id']}.{request['project_id']}.{request['idempotency_key'][:JOB_ID_DIGITS]}"


def _key_file(work: Path, request: Mapping[str, Any]) -> Path:
    """The submission record of ``request``: ``<work>/<run_id>/operations/<sha256(key)>.json``."""
    key = hashlib.sha256(request["idempotency_key"].encode()).hexdigest()
    return work / request["run_id"] / OPERATIONS_DIR / f"{key}.json"


def job_usage(work: str | Path, run_id: str) -> dict[str, float]:
    """GPU-seconds by step id of the run's ended Jobs, from their submission records (a Job still
    running, or submitted before usage was recorded, counts nothing).
    """
    used = {}
    for record in sorted((Path(work) / run_id / OPERATIONS_DIR).glob("*.json")):
        saved = json.loads(record.read_text())
        step = saved["request"]["step_id"]
        used[step] = used.get(step, 0.0) + (saved.get("usage") or {}).get("gpu_s", 0.0)
    return used


def job_execution(work: str | Path, run_id: str) -> dict[str, float | None]:
    """Execution seconds by step id of the run's ended Jobs (``usage.execution_s``: the time each counts
    against the plan's execution budget, ``OperationClient._execution_seconds``), from their submission
    records. A step with an ended Job whose record keeps only its GPU-seconds (written before the
    execution time was kept) is None: unknown, never undercounted. A Job still running counts nothing.
    """
    used: dict[str, float | None] = {}
    for record in sorted((Path(work) / run_id / OPERATIONS_DIR).glob("*.json")):
        saved = json.loads(record.read_text())
        step, usage = saved["request"]["step_id"], saved.get("usage")
        seconds = 0.0 if usage is None else usage.get("execution_s")
        total = used.get(step, 0.0)
        used[step] = None if total is None or seconds is None else total + seconds
    return used


def _category(value: Any) -> ErrorCategory:
    """The worker's error category, or ``internal`` when it sent none this host knows."""
    try:
        return ErrorCategory(value)
    except ValueError:
        return ErrorCategory.INTERNAL


class OperationClient:
    """Runs Jobs on ``compute`` (the gear site, ``gear_session.GearSite``: it stages, submits, observes
    and cancels each Job on the worker) for the runner and staging, over the runner's ``workspace``
    (``runner.workspace.WorkspaceProviders``): its ``artifacts`` cache (inputs are read from it, outputs
    copied into it) and its ``work`` directory (submission intents). ``defaults``: the CV defaults the
    composition root loaded (``execution.poll_s`` / ``timeout_s``, ``runner.engine`` cancel grace).
    """

    def __init__(self, compute: Any, workspace: Any, defaults: Mapping[str, Any]) -> None:
        self.compute, self.cache, self.work = compute, workspace.artifacts, Path(workspace.work).resolve()
        self.defaults = defaults

    def run(self, submission: Submission, job: Job) -> Outcome:
        """Run one Job to its end and return its outcome. Blocking: call it off the event loop."""
        request, staged = self._attempt(submission, job)
        if submission.control is not None and not _key_file(self.work, request).is_file():
            submission.control.check_cancelled()  # a cancelled run submits no new Job
        self._handle(request, staged, submission.control)
        record = json.loads(_key_file(self.work, request).read_text())
        try:
            status = self._wait(request, submission.control, job.timeout_s, record.get("submitted_at"))
        except KhaiError as stopped:  # a timeout or a run cancel, or a stop the worker did not confirm
            state = "cancelled" if isinstance(stopped, RunCancelled) else "failed"
            self._log_end(request, record, state, stopped)
            raise
        self._record_usage(request, status)
        if status.state is JobState.CANCELLED:
            cancelled = self._cancelled(request, status)
            self._log_end(request, record, status.state.value, cancelled)
            raise cancelled
        if status.state is not JobState.SUCCEEDED:
            error = self._failed(request, status)
            self._log_end(request, record, status.state.value, error, status.gpu_seconds)
            raise error
        self._log_end(request, record, status.state.value, gpu_seconds=status.gpu_seconds)
        return self._collect(request)

    def _log_end(
        self,
        request: Mapping[str, Any],
        record: Mapping[str, Any],
        state: str,
        error: KhaiError | None = None,
        gpu_seconds: float | None = None,
    ) -> None:
        """Log the Job's end (``job.finished``): its state, the seconds since it was submitted, its GPU
        seconds and, when it did not succeed, its error (secrets masked). Its folder is in its
        ``job.submitted`` line."""
        submitted = record.get("submitted_at")
        log_event(
            _LOGGER,
            "job.finished",
            level=logging.INFO if error is None else logging.WARNING,
            job_id=job_id(request),
            step=request["step_id"],
            operation=request["operation"],
            state=state,
            seconds=round(time.time() - submitted, 1) if submitted is not None else None,
            gpu_seconds=gpu_seconds,
            error_code=error.code if error is not None else None,
            error=mask_secrets(error.info.message) if error is not None else None,
        )

    def _attempt(self, submission: Submission, job: Job) -> tuple[dict[str, Any], dict[str, Path]]:
        """The request to run. A planning Job whose earlier attempt ended without succeeding runs
        again as the next attempt: a later check must see data or worker code changed since, and a
        transient failure must not stick. Any other Job re-attaches its one attempt (a run's failed
        step stays failed when the run resumes).
        """
        attempt, (request, staged) = submission.attempt, self.request(
            submission, job, submission.attempt
        )
        while submission.scope.stage is Stage.PLANNING and self._ended_unsucceeded(request):
            attempt += 1
            request, staged = self.request(submission, job, attempt)
        return request, staged

    def _ended_unsucceeded(self, request: Mapping[str, Any]) -> bool:
        """The request's submission record says its Job ended without succeeding."""
        path = _key_file(self.work, request)
        state = json.loads(path.read_text()).get("state") if path.is_file() else None
        return state not in (None, JobState.SUCCEEDED.value)

    def request(
        self, submission: Submission, job: Job, attempt: int = 0
    ) -> tuple[dict[str, Any], dict[str, Path]]:
        """The ``job.json`` of ``job`` (its ``attempt``, from 0), keyed (``op_key``) and validated,
        and the cache files it reads by sha256 (its inputs, each nested reference included).
        """
        scope = submission.scope
        nested = self.cache.references(list(job.inputs))
        staged = {reference["sha256"]: reference for reference in (*nested, *job.shallow)}
        payload = {
            **job.payload,
            **({"sealed_grant": True} if scope.stage is Stage.FINAL_BENCHMARK else {}),
        }
        key = digest(
            {
                "payload": payload,
                "inputs": sorted(staged),
                "plan_id": scope.plan_id,
                "revision": scope.revision,
                "run_id": scope.run_id,
                "step_id": submission.step_id,
                **({"attempt": attempt} if attempt else {}),
            }
        )
        # Plain JSON: enum members and tuples become strings and lists
        payload = json.loads(
            canonical_json(PackJob.check({**payload, "op_key": key}, "operation payload"))
        )
        request = {
            "operation": payload["operation"],
            "payload_type": OPERATION_TYPE,
            "payload": payload,
            "plan_id": scope.plan_id,
            "project_id": execution_project_id(scope.revision, scope.stage),
            "run_id": scope.run_id,
            "step_id": submission.step_id,
            "stage": scope.stage.value,
            "idempotency_key": key,
            "inputs": [
                {"sha256": sha256, "schema": ref["schema"]} for sha256, ref in sorted(staged.items())
            ],
            "output_namespace": f"{OPERATIONS_DIR}/{key}",
        }
        JobRequest.check(request, "job request")
        return request, {sha256: self.cache.path(ref) for sha256, ref in staged.items()}

    def _record_usage(self, request: Mapping[str, Any], status: JobStatus) -> None:
        """Keep the ended Job's state and usage on its submission record: ``gpu_s``, the GPU time its
        status reports, and ``execution_s``, the time it counts against the plan's execution budget
        (``_execution_seconds``)."""
        path = _key_file(self.work, request)
        usage = {"gpu_s": status.gpu_seconds, "execution_s": self._execution_seconds(request, status)}
        atomic_json(path, {**json.loads(path.read_text()), "state": status.state.value, "usage": usage})

    def _execution_seconds(self, request: Mapping[str, Any], status: JobStatus) -> float:
        """The time an ended Job counts against the plan's execution budget, by the budget's rule: the
        wall time it ran with a GPU, not multiplied by its GPUs (``usage.wall_seconds`` of its
        ``result.json`` when its ``usage.gpu_seconds`` is above 0). 0 for a Job that ran without a GPU,
        reports no usage or did not succeed (as its ``gpu_s``)."""
        if status.state is not JobState.SUCCEEDED:
            return 0.0
        path = self.compute.outputs(request) / RESULT_FILE
        usage = (json.loads(path.read_text()) if path.is_file() else {}).get("usage") or {}
        return float(usage.get("wall_seconds") or 0.0) if usage.get("gpu_seconds") else 0.0

    def _handle(self, request: Mapping[str, Any], staged: Mapping[str, Path], control: Any = None) -> None:
        """The Job of ``request``: re-attached when a submission was intended before and the
        controller knows it, else submitted after the intent is persisted and its inputs staged (a
        repeated Job id is the same Job; ``control``: the run's cancel, which a long submission checks).
        """
        path = _key_file(self.work, request)
        if path.is_file() and self.compute.status(request) is not None:
            log_event(
                _LOGGER,
                "job.reattached",
                job_id=job_id(request),
                step=request["step_id"],
                operation=request["operation"],
            )
            return
        atomic_json(
            path,
            {
                "idempotency_key": request["idempotency_key"],
                "job_id": job_id(request),
                "request": dict(request),
                "submitted_at": time.time(),
            },
        )
        self.compute.stage(request, staged)
        self.compute.submit(request, control)
        # The Job's timeout counts from here, not from the files a worker got for it before it ran.
        atomic_json(path, {**json.loads(path.read_text()), "submitted_at": time.time()})

    def jobs(self, run_id: str, step_id: str) -> list[dict[str, Any]]:
        """The requests the step's submission records hold (every attempt's Job)."""
        found = []
        for record in sorted((self.work / run_id / OPERATIONS_DIR).glob("*.json")):
            saved = json.loads(record.read_text())
            if saved["request"]["step_id"] == step_id:
                found.append(saved["request"])
        return found

    def cancel_and_confirm(self, request: Mapping[str, Any]) -> bool:
        """Cancel the Job of ``request`` and wait for its terminal state (at most
        ``runner.engine.terminate_grace_s`` plus one execution poll, a request is not a
        confirmation). True once the Job is terminal or the controller never knew it.
        """
        status = self.compute.status(request)
        if status is None or status.state.terminal:
            return True
        return self._stop_and_wait(request) is not None

    def cancel_jobs(self, run_id: str, step_id: str) -> bool:
        """Cancel every Job the step submitted and confirm each one terminal; False when any Job's
        stop is not confirmed in time.
        """
        return all(self.cancel_and_confirm(job) for job in self.jobs(run_id, step_id))

    def _stop_and_wait(self, request: Mapping[str, Any]) -> JobStatus | None:
        """Cancel the Job and poll for its terminal state (at most ``terminate_grace_s`` plus one
        execution poll). The terminal status, or ``None`` when the end is not confirmed in time; a
        Job the backend loses mid-wait stays a provider failure, as ``_status`` treats it.
        """
        engine = self.defaults["runner"]["engine"]
        self.compute.cancel(request)
        deadline = time.monotonic() + engine["terminate_grace_s"] + self.defaults["execution"]["poll_s"]
        while not (status := self._status(request)).state.terminal:
            if time.monotonic() > deadline:
                return None
            time.sleep(engine["process_poll_s"])
        return status

    def _status(self, request: Mapping[str, Any]) -> JobStatus:
        """The Job's status; ``OperationFailed`` (provider) when the controller has no record of it."""
        status = self.compute.status(request)
        if status is None:
            raise failure(
                f"The controller has no record of Job {job_id(request)}",
                ErrorCategory.PROVIDER,
                remediation="Inspect the worker before retrying the step",
            )
        return status

    def _wait(
        self,
        request: Mapping[str, Any],
        control: Any,
        timeout_s: float | None,
        submitted_at: float | None = None,
    ) -> JobStatus:
        """Poll until the Job ends; forward a run cancel or a timeout to the worker. Returns its final
        status.
        """
        settings = self.defaults["execution"]
        # The deadline is measured from submission (wall clock): a re-attached Job keeps its
        # original timeout instead of a fresh one at wait start.
        started = submitted_at if submitted_at is not None else time.time()
        deadline = started + (settings["timeout_s"] if timeout_s is None else timeout_s)
        while not (status := self._status(request)).state.terminal:
            try:
                if control is not None:
                    control.check_cancelled()
                if time.time() > deadline:
                    raise TimeoutError(f"Job {job_id(request)} exceeded its timeout")
            except (RunCancelled, TimeoutError) as stop:
                return self._cancel(request, stop)
            time.sleep(settings["poll_s"])
        return status

    def _cancel(self, request: Mapping[str, Any], stop: Exception) -> JobStatus:
        """Ask the worker to stop the Job and wait for its terminal state (a request is not a
        confirmation), at most ``runner.engine.terminate_grace_s`` plus one poll. Raises
        ``OperationFailed`` when the end is not confirmed in time or a timed-out Job did not succeed,
        and re-raises a run cancel the Job confirmed; otherwise the Job's final status (it ended by
        itself meanwhile).
        """
        status = self._stop_and_wait(request)
        if status is None:
            raise failure(
                f"Cancelling Job {job_id(request)} was not confirmed",
                ErrorCategory.PROVIDER,
                remediation="Inspect the worker before retrying the step",
            )
        if isinstance(stop, TimeoutError) and status.state is not JobState.SUCCEEDED:
            raise OperationFailed(
                ErrorInfo(
                    code=ErrorCode.OP_FAILED.value,
                    message=str(stop),
                    category=ErrorCategory.PROVIDER,
                    retryable=True,
                )
            )
        if isinstance(stop, RunCancelled) and status.state is JobState.CANCELLED:
            raise stop
        return status

    def _cancelled(self, request: Mapping[str, Any], status: JobStatus) -> RunCancelled:
        """The stop of a Job that ended cancelled: on the budget (``StopCause.BUDGET_EXHAUSTED``) when its
        worker stopped it once it used the plan's GPU-hour allowance, so the run stops on its budget;
        else a cancel request."""
        budget = status.error_code == StopCause.BUDGET_EXHAUSTED.value
        cause = StopCause.BUDGET_EXHAUSTED if budget else StopCause.CANCEL_REQUESTED
        return RunCancelled(cause.value, f"Job {job_id(request)} was cancelled")

    def _failed(self, request: Mapping[str, Any], status: JobStatus) -> OperationFailed:
        """The error of a Job that ended without succeeding: the worker's (``result.json``), else the
        backend's.
        """
        if status.error_code in RETRYABLE_JOB_CODES:  # lost with its worker: run the step again
            return OperationFailed(
                ErrorInfo(
                    code=status.error_code,
                    message=f"Job {job_id(request)} {status.state.value}: {status.error}",
                    category=ErrorCategory.PROVIDER,
                    retryable=True,
                )
            )
        if status.error_code == JOB_KILLED:  # not its work's failure: the step runs again on resume
            return OperationFailed(
                ErrorInfo(
                    code=JOB_KILLED,
                    message=f"Job {job_id(request)} {status.state.value}: {status.error}",
                    category=ErrorCategory.PROVIDER,
                    details={"remediation": "Free memory on the worker's host, then resume the plan"},
                )
            )
        if status.error_code == WORKER_STOPPED:  # not its work's failure: the step runs again on resume
            return OperationFailed(
                ErrorInfo(
                    code=WORKER_STOPPED,
                    message=f"Job {job_id(request)} {status.state.value}: {status.error}",
                    category=ErrorCategory.PROVIDER,
                    details={"remediation": "The plan resumes by itself once the worker is back"},
                )
            )
        result = self.compute.outputs(request) / RESULT_FILE
        error = json.loads(result.read_text()).get("error") if result.is_file() else None
        if isinstance(error, Mapping) and error.get("code") and error.get("message"):
            return OperationFailed(
                ErrorInfo(
                    code=error["code"],
                    message=error["message"],
                    category=_category(error.get("category")),
                    retryable=bool(error.get("retryable", False)),
                    details=error.get("details") or {},
                )
            )
        return failure(
            f"Job {job_id(request)} {status.state.value}: {status.error or 'no error reported'}",
            ErrorCategory.PROVIDER,
        )

    def _collect(self, request: Mapping[str, Any]) -> Outcome:
        """Copy every output the Job's ``manifest.json`` lists into the cache (verified by sha256) and
        read ``result.json``.
        """
        name, outputs = job_id(request), self.compute.outputs(request)
        manifest = json.loads((outputs / MANIFEST_FILE).read_text())
        files = {}
        for entry in manifest["files"]:
            cached = self.cache.held(entry["sha256"], entry["schema"]) or self.cache.put_file(
                outputs / entry["path"], entry["schema"]
            )
            if cached["sha256"] != entry["sha256"]:
                raise failure(
                    f"Output {entry['path']} of Job {name} does not match its sha256",
                    ErrorCategory.PROVIDER,
                )
            files[entry["path"]] = cached
        if RESULT_FILE not in files:
            raise failure(f"Job {name} wrote no {RESULT_FILE}")
        return Outcome(
            PackResult.check(self.cache.read_json(files[RESULT_FILE]), "operation result"), files
        )


@dataclass(frozen=True)
class RevisionOperations:
    """One plan revision's Jobs: the client and the plan / revision identities and stage the engine
    scopes each step with.
    """

    client: OperationClient
    plan_id: str
    revision: int
    stage: Stage = Stage.RUN

    def step(self, run_id: str, step_id: str, attempt: int, control: Any) -> "StepOperations":
        """The Jobs of one step of one run, on the step's ``attempt``."""
        return StepOperations(
            self.client,
            Submission(
                OperationScope(self.plan_id, self.revision, run_id, self.stage),
                step_id,
                attempt,
                control,
            ),
        )

    def jobs(self, run_id: str, step_id: str) -> list[dict[str, Any]]:
        """The requests a step's submission records hold (for a host reconciling an abandoned run)."""
        return self.client.jobs(run_id, step_id)

    def cancel_jobs(self, run_id: str, step_id: str) -> bool:
        """Cancel every Job a step's submission records name and confirm each terminal; False when
        any stop stays unconfirmed (for a host reconciling an abandoned run).
        """
        return self.client.cancel_jobs(run_id, step_id)

    def datasets(self) -> "DatasetOperations":
        """The dataset services a revision's graph is built with: its inputs are checked before its
        run exists, so they carry ``runner.default_run_id``.
        """
        run_id = self.client.defaults["runner"]["default_run_id"]
        return DatasetOperations(
            self.client, OperationScope(self.plan_id, self.revision, run_id, self.stage)
        )


@dataclass(frozen=True)
class StepOperations:
    """A step's handle on the client (``InvocationContext.operations``)."""

    client: OperationClient
    submission: Submission

    def run(self, job: Job) -> Outcome:
        """Run ``job`` for this step and wait for its outcome."""
        return self.client.run(self.submission, job)

    @property
    def defaults(self) -> Mapping[str, Any]:
        """The CV defaults the Jobs' decision values are resolved from (the composition root's)."""
        return self.client.defaults


@dataclass(frozen=True)
class Target:
    """What an operation component runs on: the operation, the model binding whose pack runs it (a
    ``registries.models.ModelBinding``; ``None`` when no model code runs), the task profiles it
    serves, the model it serves without running its code (an analyzer) and the decision values its
    work uses (``khai.core.cv.resolved.Uses``).
    """

    operation: str
    binding: Any = None
    task_profiles: tuple = ()
    model: str = ""
    uses: Uses = Uses()


def component_payload(target: Target, request: Mapping[str, Any], component: str) -> dict[str, Any]:
    """The PackJob of one component Job: the component and its request travel as options; the model's
    checkpoint is named by its sha256 inside the staged inputs.
    """
    binding = target.binding
    checkpoint = request.get("checkpoint")
    options = {
        COMPONENT_OPTION: component,
        REQUEST_OPTION: dict(request),
        "task_profiles": list(target.task_profiles),
    }
    if binding is not None:
        options["binding_digest"] = binding.fingerprint
    return {
        "contract_version": CONTRACT_VERSION,
        "operation": Operation(target.operation).value,
        "model": binding.model if binding is not None else target.model,
        "pack": binding.pack if binding is not None else "",
        "checkpoint": checkpoint["sha256"] if isinstance(checkpoint, dict) else "",
        "config": dict(binding.config) if binding is not None else {},
        "output": ".",
        "options": options,
    }


class OperationComponent:
    """A runner component whose work is one Job: the request (and every artifact it references) goes
    to the worker, the worker's result document comes back as the component's result. ``descriptor``
    and the registered schemas are the component's khai.core contract; ``target`` says what runs it.
    """

    def __init__(self, descriptor: Any, target: Target) -> None:
        self.descriptor, self.target = descriptor, target

    def invoke_with_context(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """Run the request as one Job on the target's binding and return the Job's result document; a
        routed request (mine, generate) whose routing sends this component no failure gets the empty
        result at once, without a Job (``unrouted``). ``ValueError`` when the runner has no Jobs or the
        binding's pack changed since it was registered.
        """
        routing = request.get("routing")
        if routing is not None and not any(
            (decision.get("component") or {}).get("component_id") == self.descriptor.id
            for decision in routing["decisions"]
        ):
            return unrouted(self.target.operation, request, context.artifacts)
        if context.operations is None:
            raise ValueError(f"{self.descriptor.id} runs as a Job: compose the runner with its Jobs")
        binding = self.target.binding
        if binding is not None and (
            not binding.is_fresh() or binding.fingerprint != self.descriptor.binding_digest
        ):
            raise ValueError("Model pack changed after registration; create a new binding")
        timeout = binding.timeout_seconds if binding is not None else None
        inputs = tuple(context.artifacts.references(request))
        # Once, from the host's defaults
        values = resolve(context.operations.defaults, self.target.uses, request)
        payload = with_values(component_payload(self.target, request, self.descriptor.id), values)
        outcome = context.operations.run(Job(payload, inputs, timeout))
        return outcome.document(context.artifacts)


def unrouted(operation: str, request: Mapping[str, Any], artifacts: Any) -> dict[str, Any]:
    """The empty result of a mine or generate step whose routing sent it no failure (the round's router
    sent every failure to the other one), saying why: the routing's ``choice`` reason. An empty selection
    keeps the pool and has an empty training manifest."""
    choice = request["routing"].get("choice") or {}
    provenance = {"reason": choice.get("reason") or f"the routing sent no failure to {operation}"}
    if operation == Operation.MINE:
        manifest = artifacts.put_stream(BytesIO(b""), ArtifactSchema.TRAINING_SAMPLES)
        return {
            "schema_version": request["schema_version"],
            "count": 0,
            "sample_ids": [],
            "pool": request["pool"],
            "training_manifest": manifest,
            "provenance": provenance,
        }
    if operation == Operation.GENERATE:
        return {
            "schema_version": request["schema_version"],
            "count": 0,
            "sample_ids": [],
            "dataset": None,
            "provenance": provenance,
        }
    raise ValueError(f"{operation} takes no routing")


def _documents(bundle: Mapping[str, Any]) -> list[dict[str, str]]:
    """A snapshot bundle's manifest and, when it has one, its label map."""
    return [
        bundle["files"][name] for name in (bundle["manifest"], LABEL_MAP_FILE) if name in bundle["files"]
    ]


def _outside_images(bundle: Mapping[str, Any]) -> list[dict[str, str]]:
    """Every file of a snapshot bundle outside ``images/``: its manifest, label map and file-backed
    embeddings.
    """
    return [ref for name, ref in bundle["files"].items() if PurePosixPath(name).parts[0] != IMAGES_DIR]


@dataclass(frozen=True)
class Reads:
    """What a dataset service's Job reads: ``inputs`` (staged with everything they nest) and
    ``shallow`` containers.
    """

    inputs: tuple = ()
    shallow: tuple = ()


@dataclass(frozen=True)
class DatasetOperations:
    """The dataset services as Jobs in ``scope`` (stage ``planning`` for staging, the
    revision's stage while its graph is built): the host reads data only through these. Each answers the
    worker's small report; none returns rows. A snapshot is read from its bundle and manifest, so these
    Jobs are staged without the images (the Jobs that read the images verify them).
    """

    client: OperationClient
    scope: OperationScope
    control: Any = None  # a cancel of the work these Jobs serve (``check_cancelled``)

    def _run(self, operation: Operation, options: Mapping[str, Any], reads: Reads = Reads()) -> Any:
        """Run ``operation`` as one Job of this scope (no model, no pack; its step id is
        ``<stage>.<operation>``) and return its result document.
        """
        payload = {
            "contract_version": CONTRACT_VERSION,
            "operation": operation.value,
            "model": "",
            "pack": "",
            "checkpoint": "",
            "config": {},
            "output": ".",
            "options": dict(options),
        }
        job = Job(payload, reads.inputs, shallow=reads.shallow)
        outcome = self.client.run(
            Submission(self.scope, f"{self.scope.stage.value}.{operation.value}", control=self.control),
            job,
        )
        return outcome.document(self.client.cache)

    def _snapshots(
        self, references: Iterable[Mapping[str, Any]], select: Callable[[Mapping[str, Any]], list]
    ) -> Reads:
        """Snapshot bundles read without their images: each bundle and the files ``select`` picks from
        it.
        """
        bundles = tuple(dict(reference) for reference in references)
        picked = tuple(ref for bundle in bundles for ref in select(self.client.cache.read_json(bundle)))
        return Reads(picked, bundles)

    def probe(self, uri: str) -> dict[str, Any]:
        """A location's profile, read where the data is: reachability, layout, counts, size, transfer
        mode and its listing digest (the image suffixes are the client's
        ``planner.datasets.image_extensions``, resolved into the Job). A location may change, so each
        call is its own Job (``call_id``), never an earlier one.
        """
        values = resolve(self.client.defaults, Uses(values=(DATASETS,)))
        return self._run(
            Operation.PROBE, {"uri": uri, "call_id": new_id(IdPrefix.COMMAND), **values["options"]}
        )

    def profile(self, reference: Mapping[str, Any]) -> dict[str, Any]:
        """A snapshot's facts: role, format, counts, classes, embedding coverage."""
        return self._run(
            Operation.PROFILE, {"dataset": dict(reference)}, self._snapshots((reference,), _documents)
        )

    def snapshot(self, location: str, kind: Mapping[str, Any]) -> dict[str, Any]:
        """A prepared dataset directory made a content-addressed snapshot (``kind``: ``{role,
        format}``, and the location's ``listing`` from ``probe``: the same listing re-attaches the
        same Job, a changed one snapshots again); returns ``{dataset: <reference, in the cache>,
        profile}``.
        """
        return self._run(Operation.SNAPSHOT, {"location": location, **dict(kind)})

    def check_disjoint(
        self, datasets: Mapping[str, Any], data_format: str | None = None
    ) -> dict[str, Any]:
        """Every role snapshot indexed (in ``data_format`` when given) and no two roles sharing a
        sample or an image (by content digest); returns each role's profile. Fails ``dataset`` (path:
        the role) or ``role_overlap``.
        """
        return self._run(
            Operation.CHECK_DISJOINT,
            {"datasets": dict(datasets), "format": data_format},
            self._snapshots(datasets.values(), _documents),
        )


__all__ = [
    "JOB_LOST",
    "RETRYABLE_JOB_CODES",
    "DatasetOperations",
    "Job",
    "OperationClient",
    "OperationComponent",
    "OperationFailed",
    "OperationScope",
    "Outcome",
    "RevisionOperations",
    "Reads",
    "failure",
    "job_execution",
    "job_id",
    "job_usage",
    "mask_secrets",
    "masked_json",
    "masked_tail",
    "StepOperations",
    "Submission",
    "Target",
    "component_payload",
]
