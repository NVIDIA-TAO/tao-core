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
      5. the GPU time charged is kept on the submission record (the run's cost receipts: ``job_usage``);
         a failure raises ``OperationFailed`` with the worker's error (its ``result.json``); a success
         copies every output the Job's ``manifest.json`` lists into the cache (verified by sha256) and
         opens ``result.json``

``OperationComponent`` is a runner component whose work is one Job (analyzers, mining, the pool check,
model operations, the model gear's pack-backed work); ``DatasetOperations`` are the dataset services
(probe, profile, snapshot, check_disjoint, check_embeddings) that staging and graph building read
data through. Each Job carries the decision values its work uses, resolved here from the
client's defaults (``khai.core.cv.resolved``): the worker decides nothing from its own.

Every Job runs on a GPU worker through ComputeController (``ComputeSite``, over the gateway's injected
compute, khai.integrations ``RegisteredCompute``): the client never starts a process.
"""

import hashlib
import json
import os
import re
import shutil
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from khai.core.contracts.callbacks import ExecutionRef
from khai.core.contracts.compute_projects import ProjectKey, ProjectSpec
from khai.core.contracts.jobs import BindMount, ContainerSpec, JobKey, JobSpec, ResourceRequirements
from khai.core.contracts.jobs import JobState as ComputeState
from khai.core.cv.container import (
    ENTRYPOINT,
    IMAGE_DIGEST_ENV,
    INPUTS_DIR,
    JOB_FILE,
    MANIFEST_FILE,
    OUTPUTS_DIR,
    RESULT_FILE,
    Exit,
    JobRequest,
    JobState,
    JobStatus,
    Root,
    Stage,
    execution_project_id,
)
from khai.core.cv.defaults import load as load_cv_defaults
from khai.core.cv.payloads import OPERATION_TYPE
from khai.core.cv.resolved import DATASETS, Uses, resolve, with_values
from khai.core.cv.schema import CONTRACT_VERSION
from khai.core.cv.schema.packs import IMAGES_DIR, LABEL_MAP_FILE, PackJob, PackResult
from khai.core.cv.validation import atomic_json, canonical_json, digest
from khai.core.cv.vocab import ErrorCode, IdPrefix, Operation, StopCause
from khai.core.errors import ConflictError, ErrorCategory, ErrorInfo, KhaiError
from khai.harness.cv.errors import RunCancelled
from khai.harness.cv.ids import new_id
from khai.harness.cv.stores import ContainerPaths

OPERATIONS_DIR = "operations"  # work/<run_id>/operations/<sha256(key)>.json: submission intents
COMPONENT_OPTION, REQUEST_OPTION = "component", "request"  # PackJob.options of a component Job
JOB_ID_DIGITS = 32  # hex digits of the key that name a Job
JOBS_DIR = "jobs"  # <compute state_dir>/jobs/<job id>: the Job folders, mounted at the jobs root
IDLE_ARGV = (ENTRYPOINT, "idle")  # a compute Project's container waits for its Jobs
LOG_LINES, LOG_BYTES = 40, 16384  # the log read back for a failed Job
CALL_SECONDS = 120.0  # one controller call, beyond a Job start's own waits
UNCERTAIN = "uncertain"  # the controller cannot say whether it accepted a Job

# A failed Job's error ends with the last lines of its output (its traceback), bounded.
LOG_TAIL_LINES = 12
LOG_TAIL_CHARS = 1500
SECRET = re.compile(
    r"(?i)((?:api[_-]?key|token|secret|password|authorization)\s*[=:]\s*)\S+|bearer\s+\S+|sk-[\w-]{8,}"
)


def masked_tail(text: str) -> str:
    """The last non-empty lines of a Job's output joined by `` | ``, bounded, secret-looking values masked."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    tail = " | ".join(lines[-LOG_TAIL_LINES:])[-LOG_TAIL_CHARS:]
    return SECRET.sub(lambda match: f"{match.group(1) or ''}[redacted]", tail)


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


def _category(value: Any) -> ErrorCategory:
    """The worker's error category, or ``internal`` when it sent none this host knows."""
    try:
        return ErrorCategory(value)
    except ValueError:
        return ErrorCategory.INTERNAL


_COMPUTE_STATES = {
    ComputeState.SUBMITTED: JobState.QUEUED,
    ComputeState.STARTING: JobState.QUEUED,
    ComputeState.RUNNING: JobState.RUNNING,
    ComputeState.UNKNOWN: JobState.RUNNING,  # uncertain: not terminal, the client keeps waiting
    ComputeState.SUCCEEDED: JobState.SUCCEEDED,
    ComputeState.FAILED: JobState.FAILED,
    ComputeState.CANCELLED: JobState.CANCELLED,
}


class ComputeSite:
    """One site's Jobs on the worker, each known by its request (``job.json``).

    The Jobs of one plan Project (``r<revision>`` or its final benchmark) using one image share the
    compute Project ``<project_id>.<image key>`` (a container running ``khai-op idle``; ComputeController
    runs them in its open generation). The controller's journals are the only record: a Job's
    submission key is its id, and a Job the controller accepted, or cannot say, is never submitted
    again. The worker runs on this machine: ``<data_gear.root>/compute/jobs`` is mounted read-write at
    the ``jobs`` root and the stores read-only (``paths``); inputs are hard-linked (copied across
    filesystems) and ``job.json`` gets container paths. ``cancel`` cancels the Job's Project (no
    Job-only cancel).
    """

    def __init__(self, compute: Any, execution: Any, paths: ContainerPaths) -> None:
        self.compute, self.execution, self.paths = compute, execution, paths
        self.jobs = execution.root / JOBS_DIR
        self.jobs.mkdir(parents=True, exist_ok=True)
        roots = load_cv_defaults()["packs"]["container"]["roots"]
        self.jobs_root = PurePosixPath(roots[Root.JOBS.value])
        self.mounts = (
            BindMount(source=str(self.jobs), target=str(self.jobs_root), read_only=False),
            *paths.mounts,
        )

    def folder(self, request: Mapping[str, Any]) -> Path:
        return self.jobs / job_id(request)

    def outputs(self, request: Mapping[str, Any]) -> Path:
        """The Job's ``outputs/`` on this host (empty when the Job wrote none)."""
        return self.folder(request) / OUTPUTS_DIR

    def command(self, inside: PurePosixPath) -> tuple[str, ...]:
        """The Job's ``khai-op run`` argv; ``inside``: its folder in the container."""
        files = (("--job", JOB_FILE), ("--inputs", INPUTS_DIR), ("--outputs", OUTPUTS_DIR))
        return (ENTRYPOINT, "run", *(arg for flag, name in files for arg in (flag, str(inside / name))))

    def stage(self, request: Mapping[str, Any], files: Mapping[str, Path]) -> None:
        """Each ``sha256 -> file`` as the Job's ``inputs/<sha256>``: a hard link, or a copy across
        filesystems."""
        inputs = self.folder(request) / INPUTS_DIR
        inputs.mkdir(parents=True, exist_ok=True)
        for sha256, source in files.items():
            target = inputs / sha256
            if target.exists():
                continue
            try:
                os.link(source, target)
            except OSError:
                temporary = target.with_name(f"{sha256}.tmp")
                shutil.copyfile(source, temporary)
                temporary.replace(target)

    def submit(self, request: Mapping[str, Any]) -> None:
        """Start the Job in its image's Project; a Job the controller already has, or cannot say, is
        left alone."""
        if self.compute.call(lambda controller: self._find(controller, request)) is not None:
            return
        folder = self.folder(request)
        (folder / OUTPUTS_DIR).mkdir(parents=True, exist_ok=True)
        (folder / INPUTS_DIR).mkdir(exist_ok=True)
        atomic_json(folder / JOB_FILE, self.paths.translate(dict(request)))
        argv, timings = self.command(self.jobs_root / folder.name), self.compute.timings

        def start(controller: Any) -> Awaitable[Any]:
            project, job = self._specs(controller, request, argv)
            return controller.start_job(
                project,
                job,
                ready_seconds=timings.project_ready_seconds,
                submit_seconds=timings.submit_seconds,
                poll_seconds=timings.poll_seconds,
            )

        self.compute.call(start, timings.project_ready_seconds + timings.submit_seconds + CALL_SECONDS)

    def status(self, request: Mapping[str, Any]) -> JobStatus | None:
        """The Job's state; ``None`` when the controller never accepted it."""

        async def snapshot(controller: Any) -> Any:
            handle = await self._find(controller, request)
            return handle if handle in (None, UNCERTAIN) else (handle, await controller.get(handle))

        found = self.compute.call(snapshot)
        if found is None:
            return None
        if found == UNCERTAIN:
            return JobStatus(JobState.RUNNING)  # reconcile, never resubmit
        handle, snapshot_ = found
        if snapshot_.state is ComputeState.FAILED and snapshot_.exit_code == Exit.CANCELLED:
            state = JobState.CANCELLED  # khai-op's cancelled exit
        else:
            state = _COMPUTE_STATES[snapshot_.state]
        if state is JobState.SUCCEEDED:
            return JobStatus(state, None, self._gpu_seconds(request))
        if state is JobState.FAILED:
            return JobStatus(state, self._failure(handle, snapshot_))
        return JobStatus(state, "cancelled" if state is JobState.CANCELLED else None)

    def cancel(self, request: Mapping[str, Any]) -> None:
        """Cancel the Job's Project (no single-Job cancel); confirmed only by ``status``."""
        self.compute.call(
            lambda controller: controller.cancel_generations(
                self._specs(controller, request, IDLE_ARGV)[0].key
            )
        )

    async def _find(self, controller: Any, request: Mapping[str, Any]) -> Any:
        """The accepted Job's handle, ``UNCERTAIN``, or None when the controller never accepted it."""
        job = self._specs(controller, request, IDLE_ARGV)[1]
        try:
            return await controller.find_job(job.key, job.submission_key)
        except ConflictError as error:
            if error.code != "job_submission_unknown":
                raise
            return UNCERTAIN

    def _specs(
        self, controller: Any, request: Mapping[str, Any], argv: tuple[str, ...]
    ) -> tuple[ProjectSpec, JobSpec]:
        """The Job's base Project (its image's, running ``khai-op idle``) and the Job running ``argv``."""
        image_key = self.execution.key_for(request["operation"])
        image = self.execution.images[image_key]
        scope, target = controller.scope, next(iter(controller.plugins))
        project_id = f"{request['project_id']}.{image_key}"
        project = ProjectSpec(
            key=ProjectKey(scope=scope, target_id=target, plan_id=request["plan_id"], project_id=project_id),
            container=self._container(image, IDLE_ARGV),
        )
        name = job_id(request)
        execution = ExecutionRef(
            plan_id=request["plan_id"], project_id=project_id, run_id=request["run_id"], job_id=name
        )
        job = JobSpec(
            key=JobKey(scope=scope, target_id=target, execution=execution),
            submission_key=name,
            container=self._container(image, argv),
        )
        return project, job

    def _container(self, image: str, argv: tuple[str, ...]) -> ContainerSpec:
        """The pinned image with the mounts, every GPU and the configured Docker options."""
        return ContainerSpec(
            image=image,
            argv=argv,
            environment={IMAGE_DIGEST_ENV: image.rsplit("@", 1)[1]},
            mounts=self.mounts,
            resources=ResourceRequirements(gpu_devices=("all",)),
            docker_options=self.execution.docker_options(),
        )

    def _failure(self, handle: Any, snapshot: Any) -> str:
        """The controller's error and the last lines of the Job's log, secret-looking values masked."""
        error = snapshot.error
        reason = f"{error.code}: {error.message}" if error is not None else "no error reported"
        exit_code = "" if snapshot.exit_code is None else f" (exit code {snapshot.exit_code})"
        try:
            logs = self.compute.call(
                lambda controller: controller.logs(handle, tail=LOG_LINES, max_bytes=LOG_BYTES)
            )
            tail = masked_tail(logs.text)
        except KhaiError as unread:
            tail = f"its log could not be read ({unread.code})"
        return f"{reason}{exit_code}" + (f"; its last output: {tail}" if tail else "")

    def _gpu_seconds(self, request: Mapping[str, Any]) -> float:
        """``usage.gpu_seconds`` of ``result.json``; 0 when it reports none."""
        path = self.outputs(request) / RESULT_FILE
        result = json.loads(path.read_text()) if path.is_file() else {}
        return float((result.get("usage") or {}).get("gpu_seconds") or 0.0)


class OperationClient:
    """Runs Jobs on ``compute`` (a ``ComputeSite``) for the runner and staging, over the runner's
    ``workspace`` (``runner.workspace.WorkspaceProviders``): its ``artifacts`` cache (inputs are read
    from it, outputs copied into it) and its ``work`` directory (submission intents). ``defaults``: the
    CV defaults the composition root loaded (``execution.poll_s`` / ``timeout_s``, ``runner.engine``
    cancel grace); the shipped ones if omitted.
    """

    def __init__(self, compute: ComputeSite | None, workspace: Any, defaults: Mapping[str, Any]) -> None:
        self.compute, self.cache, self.work = compute, workspace.artifacts, Path(workspace.work).resolve()
        self.defaults = defaults

    def run(self, submission: Submission, job: Job) -> Outcome:
        """Run one Job to its end and return its outcome. Blocking: call it off the event loop."""
        request, staged = self._attempt(submission, job)
        if submission.control is not None and not _key_file(self.work, request).is_file():
            submission.control.check_cancelled()  # a cancelled run submits no new Job
        self._handle(request, staged)
        record = json.loads(_key_file(self.work, request).read_text())
        status = self._wait(request, submission.control, job.timeout_s, record.get("submitted_at"))
        self._record_usage(request, status)
        if status.state is JobState.CANCELLED:
            raise RunCancelled(StopCause.CANCEL_REQUESTED.value, f"Job {job_id(request)} was cancelled")
        if status.state is not JobState.SUCCEEDED:
            raise self._failed(request, status)
        return self._collect(request)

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
        """Keep the ended Job's state and charged GPU time on its submission record."""
        path = _key_file(self.work, request)
        atomic_json(
            path,
            {
                **json.loads(path.read_text()),
                "state": status.state.value,
                "usage": {"gpu_s": status.gpu_seconds},
            },
        )

    def _handle(self, request: Mapping[str, Any], staged: Mapping[str, Path]) -> None:
        """The Job of ``request``: re-attached when a submission was intended before and the
        controller knows it, else submitted after the intent is persisted and its inputs staged (a
        repeated Job id is the same Job).
        """
        path = _key_file(self.work, request)
        if path.is_file() and self.compute.status(request) is not None:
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
        self.compute.submit(request)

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

    def _failed(self, request: Mapping[str, Any], status: JobStatus) -> OperationFailed:
        """The error of a Job that ended without succeeding: the worker's (``result.json``), else the
        backend's.
        """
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
        """Run the request as one Job on the target's binding and return the Job's result document.
        ``ValueError`` when the runner has no Jobs or the binding's pack changed since it was
        registered.
        """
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

    def check_embeddings(self, datasets: tuple, space: str) -> dict[str, Any]:
        """Every row of ``datasets`` carries a finite, nonzero vector in ``space``, all of one
        dimension.
        """
        return self._run(
            Operation.CHECK_EMBEDDINGS,
            {"datasets": [dict(ref) for ref in datasets], "space": space},
            self._snapshots(datasets, _outside_images),
        )


__all__ = [
    "DatasetOperations",
    "Job",
    "OperationClient",
    "OperationComponent",
    "OperationFailed",
    "ComputeSite",
    "OperationScope",
    "Outcome",
    "RevisionOperations",
    "Reads",
    "failure",
    "job_id",
    "job_usage",
    "masked_tail",
    "StepOperations",
    "Submission",
    "Target",
    "component_payload",
]
