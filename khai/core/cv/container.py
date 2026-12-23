# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The CV operation container contract: what a ``khai-op`` image does for one Job.

ENG's compute stack keeps one long-lived container per compute Project (one per plan revision, and one
for its sealed final benchmark) and runs every Job as one command
(``docker exec``) inside it; the command line is all a Job carries. So the image starts with ``khai-op idle``
and each Job is ``khai-op run --job <dir>/job.json --inputs <dir>/inputs --outputs <dir>/outputs``. Absolute
request paths sit under the roots mounted when the container was created (``Root``; their values:
``defaults.py`` ``packs.container.roots``).

A Job's directory holds its request and everything it reports, so no other channel is needed:

- ``job.json``: the request (``JobRequest``), written by the host before the Job is submitted;
- ``outputs/``: ``result.json`` (``schema.PackResult``, or ``JobFailure``), ``manifest.json`` (every output
  file with its sha256), ``operation.log`` and the output files;
- ``progress.jsonl``: one ``ProgressLine`` per line while the operation runs;
- ``cancel``: written by the host to ask the operation to stop at its next safe point
  (exit ``Exit.CANCELLED``).

Exit 0 means ``result.json`` and ``manifest.json`` exist and are valid. The CV payload of a request is
``schema.PackJob`` (``payloads.OPERATION_TYPE``); the operations are ``vocab.Operation`` and the names
an image offers of its own (``Describe.operations``).

A host runs operation Jobs on a GPU worker through ComputeController (khai.harness
``runner.operations``). ``ExecutionPort`` (submit / status / result / cancel by id) is what a plan's
stages run through: the gear sessions.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import IntEnum
from typing import Any, Literal, Optional, Protocol

from pydantic import Field, field_validator

from khai.core.cv.schema.common import Document, Object, Text
from khai.core.cv.schema.packs import WORKER_ENTRYPOINT, JobUsage, WorkerVerb
from khai.core.cv.vocab import Name

CONTRACT_VERSION = 1
OP_API_MAJOR = 1  # the khai.op API major an image built from this tree declares (khai.op.api.API_VERSION)
DOMAIN = "cv"
ENTRYPOINT = WORKER_ENTRYPOINT  # khai-op
IMAGE_DIGEST_ENV = "KHAI_IMAGE_DIGEST"  # set by the host when it creates the container: the image's digest


class Label(Name):
    """The labels an operation image carries: its Dockerfile sets them, a host reads them before use."""

    CONTAINER_CONTRACT = "ai.nvidia.khai.container-contract"
    DOMAIN = "ai.nvidia.khai.domain"
    ENTRYPOINT = "ai.nvidia.khai.entrypoint"
    CORE_VERSION = "ai.nvidia.khai.core.version"
    DOMAIN_VERSION = "ai.nvidia.khai.domain.version"
    CV_CONTRACT = "ai.nvidia.khai.cv.contract"
    STACK = "ai.nvidia.khai.stack"


IMAGE_LABELS = {
    Label.CONTAINER_CONTRACT: "CONTRACT_VERSION this image implements",
    Label.DOMAIN: "domain id: cv",
    Label.ENTRYPOINT: "the operation command: khai-op",
    Label.CORE_VERSION: "khai.core version inside the image",
    Label.DOMAIN_VERSION: "stack package version inside the image",
    Label.CV_CONTRACT: "CV payload contract (schema.CONTRACT_VERSION)",
    Label.STACK: "stacks the image activates (KHAI_STACK)",
}


class Root(Name):
    """Mount roots from ``defaults.py``, under ``packs.container.roots``."""

    JOBS = "jobs"  # rw: one directory per Job
    DATA = "data"  # ro: datasets staged once, by digest
    MODELS = "models"  # ro: weights and checkpoints by digest
    CACHE = "cache"  # ro: pre-authenticated caches, no secrets
    SEALED = "sealed"  # ro: only in the final benchmark Project's container


JOB_FILE, RESULT_FILE, MANIFEST_FILE, LOG_FILE = "job.json", "result.json", "manifest.json", "operation.log"
PROGRESS_FILE, CANCEL_FILE = "progress.jsonl", "cancel"
COLLECTED_FILE = "collected"  # in a Job folder: the runner copied every output into its cache
INPUTS_DIR, OUTPUTS_DIR = "inputs", "outputs"

VERBS = {
    WorkerVerb.RUN.value: f"{ENTRYPOINT} run --job <dir>/{JOB_FILE} --inputs <dir>/{INPUTS_DIR}"
    f" --outputs <dir>/{OUTPUTS_DIR}  -> one operation; idempotent by the request's idempotency_key",
    WorkerVerb.IDLE.value: f"{ENTRYPOINT} idle [--heartbeat FILE]  -> the Project container's startup"
    " command: one JSON ready line, then waits for SIGTERM or SIGINT and exits 0; never runs work",
    WorkerVerb.CHECK.value: f"{ENTRYPOINT} check  -> JSON array of CheckResult; exit 0 ready, 40 not ready",
    WorkerVerb.DESCRIBE.value: f"{ENTRYPOINT} describe  -> the Describe document",
}


class Exit(IntEnum):
    """An operation's exit codes (``EXIT_CODES`` says what each means)."""

    SUCCEEDED = 0
    USAGE = 2
    NOT_IMPLEMENTED = 3
    CANCELLED = 10
    FAILED = 20
    NEEDS_RECOVERY = 30
    NOT_READY = 40


EXIT_CODES = {
    Exit.SUCCEEDED: "succeeded: result.json and manifest.json are valid (a missed KPI is still 0)",
    Exit.USAGE: "usage or contract error (bad arguments, a path outside the roots, unsupported request)",
    Exit.NOT_IMPLEMENTED: "the operation is contracted but not built yet",
    Exit.CANCELLED: "cancelled at a safe point (the cancel file or the deadline); result.json says why",
    Exit.FAILED: "failed (typed error in result.json)",
    Exit.NEEDS_RECOVERY: "needs recovery (an uncertain step needs an explicit retry decision)",
    Exit.NOT_READY: "not ready (see the check results)",
}


# How the host reads a Job's end from the compute port's job state (``describe`` lists it under capabilities).
JOB_STATES = {
    "succeeded": f"read {RESULT_FILE} (PackResult)",
    "failed": f"read {RESULT_FILE} (JobFailure) if present, else the logs",
    "unknown": f"read the status of {RESULT_FILE} if present",
}


class Stage(Name):
    """Why a Job runs; only a final benchmark Job may read sealed data."""

    PLANNING = "planning"
    RUN = "run"
    FINAL_BENCHMARK = "final_benchmark"


def execution_project_id(revision: int, stage: Stage) -> str:
    """The compute Project (container) a plan revision's Jobs run in: ``r<revision>``; the sealed final
    benchmark gets its own container, ``r<revision>-final_benchmark``.
    """
    suffix = "-final_benchmark" if stage is Stage.FINAL_BENCHMARK else ""
    return f"r{revision}{suffix}"


class JobState(Name):
    """Where a submitted Job is, as its execution backend reports it."""

    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def terminal(self) -> bool:
        """Whether the Job has ended (succeeded, failed or cancelled)."""
        return self in (JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED)


@dataclass(frozen=True)
class JobStatus:
    """A Job's state; ``gpu_seconds`` is the GPU time the backend charged once the Job is terminal;
    ``error_code``: the stable code of a failed Job's ``error``, when the backend knows it (for a gear
    session, ``ErrorCode.WORKER_PREFLIGHT_FAILED`` when its worker failed the preflight check);
    ``error_details``: that error's JSON details, when it has any (the evidence it was raised with and,
    under ``remediation``, what fixes it). ``timing``: the ended Job's ``JobResult.timing``
    (each phase's milliseconds and the request/result sizes), when the worker reported it."""

    state: JobState
    error: Optional[str] = None
    gpu_seconds: float = 0.0
    error_code: Optional[str] = None
    error_details: Optional[Mapping[str, Any]] = None
    timing: Optional[Mapping[str, Any]] = None


class ExecutionPort(Protocol):
    """Runs one request per id (a plan stage's gear session). Ids are deterministic, so a host that
    restarts reconciles with ``status`` instead of submitting again.
    """

    def submit(self, job_id: str, job: Mapping[str, Any]) -> None:
        """Start the Job; a Job id the backend already has is left alone."""

    def status(self, job_id: str) -> Optional[JobStatus]:
        """The Job's state, or ``None`` when the backend has no record of ``job_id``."""

    def result(self, job_id: str) -> Mapping[str, Any]:
        """The ``result.json`` of an ended Job."""

    def cancel(self, job_id: str) -> None:
        """Ask the Job to stop; it is cancelled only once ``status`` says so."""


class JobRequest(Document):
    """``job.json``: one CV operation Job, written by the host (``khai.harness.cv.runner.operations``) into
    the Job's directory before ``khai-op run`` is submitted, and read by the worker
    (``khai.op.container``). The explicit ``payload_type`` selects the pack or model-free
    service contract. Current sites encode submissions through the pack adapter.

    ``stage``: why the Job runs (only a final benchmark Job sees the ``sealed`` root). ``idempotency_key``:
    the Job's identity; a repeated run of the same key returns the earlier exit code unless that run was
    cancelled. ``version``: the request format's version (an image refuses one it does not read).
    ``deadline`` (RFC 3339 with a time zone): the operation cancels itself at its first safe point after
    it. ``progress_every_s``: at most one progress line per phase per this many seconds (default: the
    image's).
    """

    schema_version: Optional[int] = None  # the host's wire envelope version, when it sends one
    operation: Text
    payload_type: Text
    payload: Object
    plan_id: Text
    project_id: Text  # the compute Project the Job runs in (``execution_project_id``)
    run_id: Text
    step_id: Text
    stage: Stage
    idempotency_key: Text
    version: int = Field(1, ge=1)
    attempt: int = Field(1, ge=1)
    inputs: list[Object] = Field(default_factory=list)  # {sha256, schema} of each object staged in inputs/
    resources: Optional[Object] = None
    output_namespace: Optional[Text] = None
    deadline: Optional[str] = None
    progress_every_s: Optional[float] = Field(None, gt=0)

    @field_validator("deadline")
    @classmethod
    def _zoned(cls, value: Optional[str]) -> Optional[str]:
        """A ``deadline`` carries a time zone; ``ValueError`` otherwise."""
        if value is not None and parse_time(value).tzinfo is None:
            raise ValueError("deadline needs a time zone (RFC 3339, e.g. 2026-10-27T03:10:00Z)")
        return value


class ProgressLine(Document):
    """One line of ``progress.jsonl``: the worker appends one while an operation runs
    (``khai.op.progress``), on a phase change, else at most once per phase per
    ``progress_every_s``. ``t``: when (RFC 3339, UTC); ``step`` of ``of``: the position within the
    phase; ``metrics``: the latest values (a training loss, ...).
    """

    t: str  # RFC 3339, UTC
    phase: Text
    step: Optional[int] = Field(None, ge=0)
    of: Optional[int] = Field(None, ge=0)
    epoch: Optional[int] = Field(None, ge=0)
    metrics: Optional[dict[str, float]] = None
    message: Optional[str] = None


class JobFailure(Document):
    """``result.json`` of a Job that did not succeed: why it stopped, and what it used until then."""

    status: Literal["failed", "cancelled"]
    error: Object  # ErrorInfo
    container_contract: Literal[CONTRACT_VERSION]
    usage: Optional[JobUsage] = None
    image: Optional[str] = None


class CheckResult(Document):
    """One readiness check: ``khai-op check`` prints a JSON array of these and exits 0 when every required
    check passed. A failed check says how to remediate it; an optional check never blocks.
    """

    name: Text
    ok: bool
    required: bool = True
    detail: Optional[str] = None
    remediation: Optional[str] = None


class Describe(Document):
    """``khai-op describe``: the image's contract, domain, entrypoint and version, the verbs it implements
    and each operation's version; ``capabilities`` holds what a host checks before any Job (the payload
    type, the models, the khai.core and CV contract versions, exit codes and Job states).
    """

    container_contract: Literal[CONTRACT_VERSION]
    domain: Text
    entrypoint: Text
    version: Text
    verbs: dict[str, str]
    operations: dict[str, int] = Field(default_factory=dict)
    capabilities: Object = Field(default_factory=dict)

    @field_validator("verbs")
    @classmethod
    def _every_verb(cls, value: dict[str, str]) -> dict[str, str]:
        """``verbs`` names every contract verb (``VERBS``); ``ValueError`` listing the missing ones."""
        missing = sorted(set(VERBS) - set(value))
        if missing:
            raise ValueError(f"an image implements every contract verb; missing {', '.join(missing)}")
        return value


def parse_time(value: str) -> datetime:
    """An RFC 3339 timestamp (``Z`` accepted) as a datetime."""
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


__all__ = [
    "CANCEL_FILE",
    "CONTRACT_VERSION",
    "DOMAIN",
    "ENTRYPOINT",
    "EXIT_CODES",
    "IMAGE_DIGEST_ENV",
    "IMAGE_LABELS",
    "INPUTS_DIR",
    "JOB_STATES",
    "JOB_FILE",
    "LOG_FILE",
    "MANIFEST_FILE",
    "OUTPUTS_DIR",
    "PROGRESS_FILE",
    "RESULT_FILE",
    "VERBS",
    "CheckResult",
    "Describe",
    "ExecutionPort",
    "Exit",
    "JobFailure",
    "JobRequest",
    "JobState",
    "JobStatus",
    "Label",
    "ProgressLine",
    "Root",
    "Stage",
    "execution_project_id",
    "parse_time",
]
