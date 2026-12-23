# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Submit, reattach, monitor and collect operation Jobs through the configured compute provider.

The gateway log shows each Job: the gear site logs its submission (``job.submitted``: the ``khai-op``
command, its image and its arguments, ``loggable``), the client a re-attached one (``job.reattached``)
and its end (``job.finished``: its state, time since submission, GPU time and, when it did not succeed,
its error).
"""

import hashlib
import io
import json
import logging
import re
import signal
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from khai.core.cv.container import (
    COLLECTED_FILE,
    MANIFEST_FILE,
    RESULT_FILE,
    JobRequest,
    JobState,
    JobStatus,
    Stage,
    execution_project_id,
)
from khai.core.cv.payloads import OPERATION_TYPE, SERVICE_TYPE
from khai.core.cv.schema.packs import PackJob, PackResult
from khai.core.cv.schema.service_job import pack_payload
from khai.core.cv.validation import atomic_json, canonical_json, digest
from khai.core.cv.vocab import ArtifactSchema, ErrorCode, Operation, StopCause
from khai.core.errors import ErrorCategory, ErrorInfo, KhaiError, ValidationError
from khai.harness.cv.errors import RunCancelled
from khai.harness.cv.registries.packaged import task_profiles as packaged_task_profiles
from khai.harness.logs import log_event

_LOGGER = logging.getLogger(__name__)

# The row fields an inference Job may stage (``_unlabeled_dataset``): the identities a predictions
# line needs (a codec's ``describe``) and the source image's path — and, inside ``grounding``, the
# expression a referring/grounding row queries with. Everything else is an annotation: ``target``,
# ``regions``, ``boxes``, ``depth``, ``embedding``, … never reach an inference Job.
_UNLABELED_FIELDS = frozenset(
    {"sample_id", "image_id", "file_name", "right_file_name", "height", "width", "group_id"}
)
_UNLABELED_GROUNDING = frozenset({"expression_id", "sent_id", "expression"})


def _unlabeled_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """``row`` without its annotations: the ``_UNLABELED_FIELDS`` it carries and, for an expression
    row, its ``grounding``'s identity and query (``_UNLABELED_GROUNDING``) — never its regions.
    """
    kept = {key: row[key] for key in row if key in _UNLABELED_FIELDS}
    grounding = row.get("grounding")
    if isinstance(grounding, Mapping):
        kept["grounding"] = {
            key: grounding[key] for key in grounding if key in _UNLABELED_GROUNDING
        }
    return kept

OPERATIONS_DIR = "operations"  # work/<run_id>/operations/<sha256(key)>.json: submission intents
JOB_ID_DIGITS = 32  # hex digits of the key that name a Job
# A failed Job's codes that are not the work's failure but its worker's: the Job was lost with a worker that
# restarted, so a new attempt of its step may run it again (the gear session's recovery)
JOB_LOST = "job_execution_uncertain"  # a restarted worker's Job whose execution outcome is unknown
RETRYABLE_JOB_CODES = frozenset({JOB_LOST})
JOB_KILLED = ErrorCode.JOB_KILLED.value  # a Job its host killed (out of memory): the plan fails, resumable
# A Job its worker stopped when its accounting database was unavailable: the plan fails, resumable.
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
    payload_type: str = OPERATION_TYPE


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


def job_placements(work: str | Path, run_id: str) -> dict[str, dict[str, Any]]:
    """Where each step's Jobs ran, by step id: ``{step: {"worker": id, "image": ref}}`` from their
    submission records (``submit`` records the Job folder's placement on the request); a Job placed
    on several workers across attempts is still one entry, the latest."""
    found: dict[str, dict[str, Any]] = {}
    for record in sorted((Path(work) / run_id / OPERATIONS_DIR).glob("*.json")):
        saved = json.loads(record.read_text())
        request = saved.get("request") or {}
        if request.get("worker") is not None:
            step, when = request["step_id"], saved.get("submitted_at") or 0.0
            if when >= (found.get(step, {}).get("submitted_at") or 0.0):
                found[step] = {
                    "worker": request["worker"],
                    "image": request.get("image"),
                    "submitted_at": when,
                }
    return {step: {key: value for key, value in entry.items() if key != "submitted_at"}
            for step, entry in found.items()}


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


TIMING_PHASES = ("queued_ms", "staged_ms", "started_ms", "ran_ms", "published_ms")


def job_timings(work: str | Path, run_id: str) -> dict[str, dict[str, Any]]:
    """The Job timings by step id of the run's ended Jobs, from their submission records:
    ``{step: {"jobs": n, "phases": {phase: total ms}, "request_bytes": n, "result_bytes": n}}``
    with each phase summed over the Jobs that reported it; a Job that kept no timing counts
    in ``jobs`` only.
    """
    found: dict[str, dict[str, Any]] = {}
    for record in sorted((Path(work) / run_id / OPERATIONS_DIR).glob("*.json")):
        saved = json.loads(record.read_text())
        step = saved["request"]["step_id"]
        timing = saved.get("timing")
        if timing is None:
            continue
        totals = found.setdefault(
            step,
            {"jobs": 0, "phases": {}, "request_bytes": 0, "result_bytes": 0},
        )
        totals["jobs"] += 1
        for phase in TIMING_PHASES:
            value = timing.get(phase)
            if value is not None:
                totals["phases"][phase] = totals["phases"].get(phase, 0) + value
        totals["request_bytes"] += timing.get("request_bytes") or 0
        totals["result_bytes"] += timing.get("result_bytes") or 0
    return found


def _category(value: Any) -> ErrorCategory:
    """The worker's error category, or ``internal`` when it sent none this host knows."""
    try:
        return ErrorCategory(value)
    except ValueError:
        return ErrorCategory.INTERNAL


class OperationClient:
    """Runs Jobs on ``compute`` (the gear site, ``site.site.ExecutionSite``: it stages, submits, observes
    and cancels each Job on the worker) for the runner and staging, over the runner's ``workspace``
    (``runner.workspace.WorkspaceProviders``): its ``artifacts`` cache (inputs are read from it, outputs
    copied into it) and its ``work`` directory (submission intents). ``defaults``: the CV defaults the
    composition root loaded (``execution.poll_s`` / ``timeout_s``, ``runner.engine`` cancel grace).
    """

    def __init__(
        self,
        compute: Any,
        workspace: Any,
        defaults: Mapping[str, Any],
        methods: Mapping[str, Any] | None = None,
    ) -> None:
        self.compute, self.cache, self.work = compute, workspace.artifacts, Path(workspace.work).resolve()
        self.defaults = defaults
        self.methods = methods or {}

    def run(self, submission: Submission, job: Job) -> Outcome:
        """Run one Job to its end and return its outcome. Blocking: call it off the event loop.

        A Job whose submission record already carries its collected outcome answers from it,
        without re-attaching and without reading its Job folder (the retention sweep may have
        removed it). Submission records written before outcomes were kept — a collected Job
        whose record has no ``collected`` — re-attach and collect again as before, so their
        folder must still exist.
        """
        request, staged = self._attempt(submission, job)
        record_path = _key_file(self.work, request)
        record = json.loads(record_path.read_text()) if record_path.is_file() else {}
        reused = self._reused(request, record)
        if reused is not None:
            return reused
        if submission.control is not None and not record_path.is_file():
            submission.control.check_cancelled()  # a cancelled run submits no new Job
        self._handle(request, staged, submission.control)
        record = json.loads(record_path.read_text())
        try:
            status = self._wait(request, submission.control, job.timeout_s, record.get("submitted_at"))
        except KhaiError as stopped:  # a timeout or a run cancel, or a stop the worker did not confirm
            state = "cancelled" if isinstance(stopped, RunCancelled) else "failed"
            self._log_end(request, record, state, stopped)
            raise
        self._record_usage(request, status)
        if status.state is JobState.CANCELLED:
            cancelled = RunCancelled(StopCause.CANCEL_REQUESTED.value, f"Job {job_id(request)} was cancelled")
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
        if job.payload_type not in (OPERATION_TYPE, SERVICE_TYPE):
            raise ValueError(f"Unsupported operation payload {job.payload_type}")
        scope = submission.scope
        nested = self.cache.references(list(job.inputs))
        staged = {reference["sha256"]: reference for reference in (*nested, *job.shallow)}
        payload = {
            **(pack_payload(job.payload) if job.payload_type == SERVICE_TYPE else job.payload),
            **({"sealed_grant": True} if scope.stage is Stage.FINAL_BENCHMARK else {}),
        }
        self._unlabeled_dataset(payload, staged)
        self._stage_task_contract(payload, staged)
        self._stage_scorer_bundle(payload, staged)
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
        return request, {sha256: self._stageable(ref) for sha256, ref in staged.items()}

    def _unlabeled_dataset(self, payload: dict[str, Any], staged: dict[str, Any]) -> None:
        """Rewrite an inference Job's ``unlabeled_dataset`` reference (``options.request``) to a
        derived snapshot whose manifest rows carry the prediction identities and the expression a
        grounding/referring row queries with — never its annotations: a sealed benchmark's labels
        stage into ``evaluate_predictions`` only. The derived bundle and manifest are new objects
        (unsealed); the labeled pair leaves the staged inputs, the images stay (inference reads
        them; the source size a ``resize_to_source`` step needs comes from the image itself).
        """
        request = (payload.get("options") or {}).get("request") or {}
        reference = request.get("unlabeled_dataset")
        if not isinstance(reference, dict) or reference.get("schema") != str(ArtifactSchema.DATASET):
            return
        bundle = self.cache.read_json(reference)
        manifest_name = bundle["manifest"]
        manifest_ref = bundle["files"][manifest_name]
        manifest = [
            _unlabeled_row(json.loads(line))
            for line in self.cache.path(manifest_ref).read_text().splitlines() if line.strip()
        ]
        file_ref = self.cache.put_stream(
            io.BytesIO(("\n".join(json.dumps(row) for row in manifest) + "\n").encode()),
            ArtifactSchema.DATASET_FILE,
        )
        derived = self.cache.put_json(
            {**bundle, "unlabeled": True,
             "files": {**bundle["files"], manifest_name: file_ref}},
            ArtifactSchema.DATASET,
        )
        staged.pop(reference["sha256"], None)
        staged.pop(manifest_ref["sha256"], None)
        staged[file_ref["sha256"]] = file_ref
        staged[derived["sha256"]] = derived
        request["unlabeled_dataset"] = derived

    def _stage_task_contract(self, payload: dict[str, Any], staged: dict[str, Any]) -> None:
        """Stage the task contract a Job names (``options.task_profiles``) when the image it routes
        to does not publish it identically: the canonical contract goes into the artifact cache as
        a Job input and ``task_contract`` (``{sha256, path}``, kind ``khai/task-contract@1``) names
        it — the worker's ``khai.op.tasks.install`` verifies the digest and resolves the task
        (an image declares its tasks itself; a data image learns them per Job). The image
        publishing the same id under a different digest is ``task_digest_conflict``: planning
        refuses it, and so does a Job that reaches here anyway. A client without offers (a test
        double) stages nothing.
        """
        named = list(dict.fromkeys((payload.get("options") or {}).get("task_profiles") or ()))
        request = (payload.get("options") or {}).get("request") or {}
        if payload.get("operation") == Operation.EVALUATE_PREDICTIONS.value and request.get("task"):
            named = list(dict.fromkeys([*named, request["task"]]))
        offers_of = getattr(self.compute, "offers", None)
        if not named or offers_of is None:
            return
        offers = offers_of()
        image = offers.image_for({"operation": payload.get("operation"), "payload": payload})
        published = (
            (offers.documents.get(image) or {}).get("capabilities") or {}
        ).get("tasks") or {}
        joined = offers.tasks()  # task_digest_conflict when two images publish one id differently
        missing = []
        for task in named:
            offered = (published.get(task) or {}).get("sha256")
            if offered is None:
                missing.append(task)
            elif task in joined and joined[task]["sha256"] != offered:
                raise ValidationError(
                    ErrorCode.TASK_DIGEST_CONFLICT.value,
                    f"Image {image} publishes task contract {task} under digest {offered}, "
                    f"which differs from the site's {joined[task]['sha256']}",
                    {"id": task, "images": [image], "digests": [joined[task]["sha256"], offered]},
                )
        if len(missing) > 1:
            raise ValidationError(
                ErrorCode.INVALID_ARGUMENTS.value,
                f"Job names {len(missing)} task contracts its image {image} does not publish "
                f"({', '.join(missing)}); a Job carries one task_contract",
            )
        if not missing:
            return
        profile = packaged_task_profiles(offers).get(missing[0])
        if profile is None:
            return  # an unknown task: the worker's resolution fails as it would without staging
        reference = self.cache.put_json(
            profile.model_dump(mode="json"), ArtifactSchema.TASK_CONTRACT
        )
        staged[reference["sha256"]] = reference
        payload["task_contract"] = {
            "sha256": reference["sha256"],
            "path": reference["sha256"],
        }

    def _stage_scorer_bundle(self, payload: dict[str, Any], staged: dict[str, Any]) -> None:
        """Stage the scorer bundle an ``evaluate_predictions`` Job's task needs: the site's joined
        ``capabilities.scoring`` names the task's bundle sha256, ``capabilities.scorer_bundles``
        the document — stored once in the content store by digest and staged read-only
        (``payload.scorer_bundle``, kind ``khai/scorer-bundle@1``); the worker's
        ``khai.op.scorer_bundle`` verifies its bytes and imports it in memory. A Job without
        offers, a task without a published bundle or a bundle the site never published stages
        nothing (planning's ``no_scorer`` refusal stands; the worker fails the same way).
        """
        if payload.get("operation") != Operation.EVALUATE_PREDICTIONS.value:
            return
        task = ((payload.get("options") or {}).get("request") or {}).get("task")
        offers_of = getattr(self.compute, "offers", None)
        if not task or offers_of is None:
            return
        offers = offers_of()
        entry = offers.scorers().get(task) or {}
        sha256 = entry.get("bundle")
        bundle = offers.scorer_bundles().get(sha256) if sha256 else None
        if bundle is None:
            return
        reference = self.cache.put_json(bundle, ArtifactSchema.SCORER_BUNDLE)
        if reference["sha256"] != sha256:
            raise ValidationError(
                ErrorCode.INVALID_ARGUMENTS.value,
                f"The scorer bundle for task {task} hashes {reference['sha256']}, not the "
                f"published {sha256}",
            )
        staged[reference["sha256"]] = reference
        payload["scorer_bundle"] = {
            "sha256": reference["sha256"],
            "path": reference["sha256"],
        }

    def _stageable(self, reference: Mapping[str, Any]) -> Path | Mapping[str, Any]:
        """What stages ``reference`` as a Job input: its verified local file, or the remote record of
        an object a worker published straight to the object store (not brought here: the site gives
        it to the Job's worker from there, ``ExecutionSite.stage``)."""
        return self.cache.remote(reference["sha256"]) or self.cache.path(reference)

    def _record_usage(self, request: Mapping[str, Any], status: JobStatus) -> None:
        """Keep the ended Job's state, usage and phase timing on its submission record: ``gpu_s``, the
        GPU time its status reports, ``execution_s``, the time it counts against the plan's execution
        budget (``_execution_seconds``), and ``timing`` when the status reports phases."""
        path = _key_file(self.work, request)
        usage = {"gpu_s": status.gpu_seconds, "execution_s": self._execution_seconds(request, status)}
        atomic_json(
            path,
            {
                **json.loads(path.read_text()),
                "state": status.state.value,
                "usage": usage,
                **({"timing": dict(status.timing)} if status.timing is not None else {}),
            },
        )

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
        placed = self.compute.submit(request, control)
        # The Job's timeout counts from here, not from the files a worker got for it before it ran.
        saved = json.loads(path.read_text())
        if not isinstance(placed, Mapping):  # a backend that reports no placement decision
            placed = self.placement(request)
        if placed is not None:  # the Job's record names where it ran (its Job folder's placement)
            saved["request"] = {**saved["request"], **placed}
        atomic_json(path, {**saved, "submitted_at": time.time()})

    def placement(self, request: Mapping[str, Any]) -> dict[str, Any] | None:
        """``{"worker", "image"}`` where the Job of ``request`` ran, when the compute port answers
        placement (``SiteJobs.placement``: the Job folder's placement record and its image); None
        on a backend that runs no worker Jobs."""
        placed = getattr(self.compute, "placement", None)
        return placed(request) if placed is not None else None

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

    def collected(self, request: Mapping[str, Any]) -> Outcome | None:
        """The collected outcome of ``request``'s succeeded Job, read-only — no submission, no
        re-attach, no folder read. None when no submission record names this exact Job, it did not
        succeed, or a collected object left the cache (``_reused`` decides that last part)."""
        path = _key_file(self.work, request)
        if not path.is_file():
            return None
        record = json.loads(path.read_text())
        if (
            record.get("state") != JobState.SUCCEEDED.value
            or record.get("job_id") != job_id(request)
            or record.get("idempotency_key") != request["idempotency_key"]
        ):
            return None
        return self._reused(request, record)

    def _reused(self, request: Mapping[str, Any], record: Mapping[str, Any]) -> Outcome | None:
        """The outcome the submission record keeps of a collected Job (``collected``: every output's
        path to its cache reference), when the cache still holds every one of them — a collected Job
        never needs its folder again. None when nothing is recorded (the Job submits or re-attaches
        as before) or a referenced object left the cache (the Job's usual path runs again).
        """
        collected = record.get("collected")
        if not isinstance(collected, Mapping) or RESULT_FILE not in collected:
            return None
        files = {path: dict(reference) for path, reference in collected.items()}
        if not all(self.cache.has(reference["sha256"]) for reference in files.values()):
            return None
        log_event(
            _LOGGER,
            "job.collected_reused",
            job_id=job_id(request),
            step=request["step_id"],
            operation=request["operation"],
        )
        return self._outcome(files)

    def _outcome(self, files: Mapping[str, Any]) -> Outcome:
        """The Job's outcome from its cached outputs: ``result.json`` checked as ``PackResult``."""
        return Outcome(
            PackResult.check(self.cache.read_json(files[RESULT_FILE]), "operation result"),
            dict(files),
        )

    def _collect(self, request: Mapping[str, Any]) -> Outcome:
        """Copy every output the Job's ``manifest.json`` lists into the cache (verified by sha256),
        record them on the submission record as its collected outcome, and read ``result.json``.
        An output the worker published straight to the object store and the site did not bring here
        (``PUBLISHED_FILE``) is held remotely (``ObjectStore.put_remote``).
        """
        name, outputs = job_id(request), self.compute.outputs(request)
        manifest = json.loads((outputs / MANIFEST_FILE).read_text())
        published = _published(outputs)
        files = {}
        for entry in manifest["files"]:
            remote = published.get(entry["path"])
            cached = self.cache.held(entry["sha256"], entry["schema"]) or (
                self.cache.put_remote(remote, entry["schema"])
                if remote is not None and not (outputs / entry["path"]).is_file()
                else self.cache.put_file(outputs / entry["path"], entry["schema"])
            )
            if cached["sha256"] != entry["sha256"]:
                raise failure(
                    f"Output {entry['path']} of Job {name} does not match its sha256",
                    ErrorCategory.PROVIDER,
                )
            files[entry["path"]] = cached
        if RESULT_FILE not in files:
            raise failure(f"Job {name} wrote no {RESULT_FILE}")
        # The outcome is on the record before the marker is: the sweep removes a folder only once
        # its collection is both recorded here and marked there.
        record_path = _key_file(self.work, request)
        atomic_json(record_path, {**json.loads(record_path.read_text()), "collected": files})
        (outputs.parent / COLLECTED_FILE).touch()  # every output is cached: the sweep may remove it
        return self._outcome(files)


PUBLISHED_FILE = "published.json"  # in a Job's outputs: the files its worker published, by path


def _published(outputs: Path) -> dict[str, Any]:
    """The remote records of the outputs a worker published (``PUBLISHED_FILE``: path -> ``{sha256,
    size, parts}``); empty when it published none (a worker that shares the site's folders)."""
    path = outputs / PUBLISHED_FILE
    return json.loads(path.read_text())["files"] if path.is_file() else {}
