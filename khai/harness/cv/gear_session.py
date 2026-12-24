# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gear sessions on the workflow runner (``cv/runner``): what the Data Gear and the Model Gear
sessions share.

A gear's stage has one step whose job is the session request. ``GearSessions`` is the gear's
backend (an ``ExecutionPort``): ``submit`` records the request and starts a driver thread; the
driver checks the worker (``GearSite.preflight``, each time it starts or resumes: each image's
registry login, the GPUs, the disk's free space, how it gets the files; a failure fails the session
with ``worker_preflight_failed``, which fails the plan), opens the containers of the request's plan
Project on the worker (``GearSite.open``), checks from inside them the VLM endpoint the gear names (the
Data Gear's gap analysis: ``GearSite.check_vlm``, failing the same way), prepares the model files,
builds the revision's run spec
(the gear's ``spec``: staging its data first) and runs it (``run_id``: by default the revision's run of
its workflow, ``runner.run_spec.revision_run_id``), its Jobs
on the session's ``GearSite`` through ComputeController: on the folders the worker shares with the
gateway, or through S3 when it shares none. A session the failed check ended resumes when its plan
is resumed (``submit`` again).
``status`` reads the session record; a session no driver of this process advances is resumed by a new
one (the run is saved, so it continues where it stopped). ``result`` is the gear's result document
(``finished``).
A plan whose GPU-hour budget counts its GPUs (the job's ``budget_counts_gpus``) is charged its Jobs'
wall time times the GPUs its containers get (``BUDGET_GPUS``: the plan's ``gpu_count``, its
``gpu_devices``' count, else every GPU of the worker the session runs on), and the worker's allowance
is its GPU-hours over those GPUs, in wall seconds. A session saved before has neither: its wall time is
charged as it was.
A driver error fails the session with its message (an unexpected one is also logged), so the stage
never waits on a dead driver. ``cancel`` during staging cancels the staging Job that runs
(``SessionCancel``); during the run, the run stops at its next safe point. An ended session releases
its plan's execution resources (``GearSite.release``).
"""

import asyncio
import fcntl
import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import tarfile
import tempfile
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from khai.core.contracts.callbacks import ExecutionRef
from khai.core.contracts.compute_projects import ProjectKey, ProjectSpec, project_key
from khai.core.contracts.jobs import (
    MAX_JOB_TRANSFERS,
    BindMount,
    ContainerSpec,
    JobKey,
    JobSpec,
    ObjectTransfer,
    ResourceRequirements,
    TransferDirection,
)
from khai.core.contracts.jobs import JobState as ComputeState
from khai.core.contracts.worker_channels import (
    WorkerRegistration,
    gpu_indexes,
    gpu_types,
    machine_identity,
    same_machine,
)
from khai.core.contracts.workers import MOUNT_CHECK_FILE, READINESS_GPU, READINESS_IMAGE
from khai.core.cv.container import (
    ENTRYPOINT,
    IMAGE_DIGEST_ENV,
    INPUTS_DIR,
    JOB_FILE,
    LOG_FILE,
    MANIFEST_FILE,
    OUTPUTS_DIR,
    PROGRESS_FILE,
    RESULT_FILE,
    Exit,
    JobState,
    JobStatus,
    Root,
    Stage,
    execution_project_id,
)
from khai.core.cv.defaults import with_methods
from khai.core.cv.validation import atomic_json, file_sha256
from khai.core.cv.vocab import (
    ErrorCode,
    Method,
    Module,
    Operation,
    RunState,
    StepState,
    StopCause,
    operation_component,
)
from khai.core.errors import (
    CapabilityError,
    ConflictError,
    KhaiError,
    NotFoundError,
    ProviderError,
    SchemaVersionError,
    ValidationError,
)
from khai.core.telemetry import TelemetryRecorder
from khai.harness.cv.context import ENDPOINT_PARAMS, CvContext
from khai.harness.cv.errors import RunCancelled, fail
from khai.harness.cv.gear_models import prepare_models
from khai.harness.cv.planner.feasibility import dataset_folder_issues
from khai.harness.cv.registries.models import BindingRequest
from khai.harness.cv.runner.compose import default_registry, register_model
from khai.harness.cv.runner.engine import RecoveryRequired, Runner, RunnerOptions
from khai.harness.cv.runner.gears import BoundRunner
from khai.harness.cv.runner.operations import (
    JOB_LOST,
    KILLED_EXIT,
    OPERATIONS_DIR,
    RETRYABLE_JOB_CODES,
    DatasetOperations,
    OperationClient,
    OperationScope,
    RevisionOperations,
    job_execution,
    job_id,
    job_usage,
    killed_job,
)
from khai.harness.cv.runner.run_spec import WorkflowSources, revision_run_id, run_key
from khai.harness.cv.runner.staging import StagingContext, check_datasets, pin_gpus, stage_datasets
from khai.harness.cv.runner.workflows import round_of
from khai.harness.cv.runner.workspace import WorkspaceProviders
from khai.harness.cv.schema import merged, schema_issues
from khai.harness.cv.stores import ContainerPaths
from khai.harness.cv.vlm_check import (
    EXIT_BUSY,
    VLM_CHECK_BASE_URL,
    VLM_CHECK_KEY_ENV,
    VLM_CHECK_MODEL,
    VLM_CHECK_RUN,
    VLM_CHECK_SECONDS,
    VLM_CHECK_TIMEOUT,
    VLM_PROBE,
    vlm_check_reason,
)
from khai.harness.logs import bind, log_event
from khai.harness.masking import loggable, masked_tail
from khai.harness.workflow.services import container_url

if TYPE_CHECKING:
    from khai.harness.cv.loop.session import GearExecution

_LOGGER = logging.getLogger(__name__)
SESSIONS_DIR = "sessions"
RUNNER_DIR = "runner"  # the runner's workspace: the artifact cache, runs, work
JOBS_DIR = "jobs"  # <execution.root>/jobs/<job id>: the Job folders, mounted at the jobs root
IDLE_ARGV = (ENTRYPOINT, "idle")  # a gear container waits for its Jobs
CUDA_VISIBLE_DEVICES = "CUDA_VISIBLE_DEVICES"  # the GPUs a container pinned to a plan's GPUs numbers 0..n-1
LOG_LINES, LOG_BYTES = 40, 16384  # the log read back for a failed Job
EVIDENCE_FILES = 50  # how many of a model release's files a session's evidence lists
EVIDENCE_JOBS = 3  # how many of a failed step's latest Jobs a session's evidence shows
EVIDENCE_OUTPUT_LINES = 30  # how many of the last lines of a Job's operation.log it shows
EVIDENCE_TAIL_BYTES = 64 * 1024  # how much of the end of a Job's file is read for its last lines
CALL_SECONDS = 120.0  # one controller call, beyond a Job start's own waits
UNCERTAIN = "uncertain"  # the controller cannot say whether it accepted a Job
UNCONFIRMED_FILE = "unconfirmed"  # in a Job folder: since when the worker has not confirmed the Job
LOST_SUBMISSION_SECONDS = 30.0  # a Job its connected worker leaves unconfirmed this long is lost
CONTAINER_FAILED = "container_failed"  # a Project's stop reason when its container died
MAX_STEP_RECOVERIES = 3  # attempts of a step whose Job its worker lost (its first included)
MAX_RUN_RECOVERIES = 10  # automatic recoveries of one session drive

# How a worker gets the site's files (``GearSite.open``): the same folders mounted into its containers,
# or objects moved through the S3 location ``data_gear.execution.transfers_url``.
SHARE_BY_MOUNTS, SHARE_BY_TRANSFERS = "mounts", "transfers"
MOUNT_TOKEN_BYTES = 32  # a mount check token: 64 hex characters
MOUNT_TOKEN_MODE = 0o644  # used once and secret to no one: any account of the worker reads it
MOUNT_CHECK_UNWRITABLE = "mount_check_unwritable"  # the gateway cannot write the token there
MOUNT_TOKEN_MISMATCH = "mount_token_mismatch"  # the worker reads another token: another folder
PROBE_PROJECT = "transfers-probe"  # <project_id>.transfers-probe: the transfers check's container
PROBE_FOLDER = "khai-probe"  # <transfers URL>khai-probe/<id>: the transfers check's probe objects
PROBE_BYTES = 32
PROBE_SECONDS = 120.0  # how long the probe Job, or a failed Job's report upload, may take once submitted
TRANSFERS_RUN = "transfers"  # the run id of the transfers-only Jobs: the probe, deliveries, reports
OBJECTS_FILE = "objects.json"  # <execution.root>/objects.json: what the bucket and each worker hold
TRANSFERS_FILE = "transfers.json"  # in a Job folder over S3: where the Job's outputs come back from
RECORDS_VERSION = 1  # the schema of OBJECTS_FILE and TRANSFERS_FILE
TREES_DIR = "trees"  # <transfers_url>trees/<digest>/: a store folder a Job names, by its content
UNTRANSFERABLE = frozenset("%?#\\")  # what an object URL's key cannot hold
ARCHIVE_DIR = "archive"  # <Job folder>/archive/part-NNNNN over S3: the Job's packed outputs
PART_BYTES = 1 << 30  # an archive part: one upload of the worker (it puts at most 5 GiB at once)
# Over S3 a Job runs as ``bash -c PACK_SCRIPT khai-pack <outputs> <archive> <part bytes> khai-op run ...``:
# khai-op, then, once it succeeded, its outputs folder packed into one gzip'd tar (links followed) cut into
# numbered parts in <archive>, which the worker uploads: a few objects however many files the outputs hold
# and however large they are. khai-op's own exit code is kept (its cancelled one included).
PACK_SCRIPT = """\
set -uo pipefail
outputs=$1 archive=$2 part=$3
shift 3
"$@" || exit
set -e
rm -rf "$archive"
mkdir -p "$archive"
tar -C "$outputs" -chf - . | gzip -1 | split -b "$part" -d -a 5 - "$archive/part-"
"""
# The checks of a worker's preflight check (``GearSite.preflight``), as its report names them: the worker
# answers at all, each image's registry login, the GPUs, the disk's free space, how it gets the files.
PREFLIGHT_WORKER, PREFLIGHT_IMAGE, PREFLIGHT_GPU = "worker", "image", "GPU"
PREFLIGHT_DISK, PREFLIGHT_FILES = "disk", "files"
PREFLIGHT_VLM = "VLM"  # the Data Gear's check, once its containers are open (``GearSite.check_vlm``)
WORKER_CHECKS_PASSED = "the worker's checks (images, GPU, disk, files)"
PREFLIGHT_FAILED = ErrorCode.WORKER_PREFLIGHT_FAILED.value
# A step's Job its VLM endpoint still rate-limited after its retries (the gap analysis): its session
# fails with this code, and runs that step again once its plan is resumed.
RATE_LIMITED = ErrorCode.VLM_RATE_LIMITED.value
# A step's Job its worker's host killed (``KILLED_EXIT``, most often out of host memory): its session fails
# with this code, and runs that step again once its plan is resumed.
JOB_KILLED = ErrorCode.JOB_KILLED.value
# A step's Job its worker stopped because the worker's accounting database was unavailable (the Project's
# stop reason ``ACCOUNTING_STOP``): its session fails with this code, and runs that step again once its
# plan is resumed (by the plan scheduler, by itself).
WORKER_STOPPED = ErrorCode.WORKER_ACCOUNTING_UNAVAILABLE.value
ACCOUNTING_STOP = "accounting_unavailable"  # the worker's stop reason for the Projects it stopped so
# The worker's stop reason for a Project that used the session's GPU-hour allowance
# (``execution_budget_seconds``): its Jobs are cancelled by the budget (``StopCause.BUDGET_EXHAUSTED``),
# not killed by their host, though they exit with 137 too.
BUDGET_STOP = "budget_exhausted"
# a failed session with one of these resumes
RESUMABLE_CODES = (PREFLIGHT_FAILED, RATE_LIMITED, JOB_KILLED, WORKER_STOPPED)
# The session job's field for the worker it runs on, when the site's compute drives several (``routes``)
WORKER = "worker_id"
# The session job's fields for the GPUs its GPU-hour budget counts (a plan whose budget counts GPUs:
# ``budget_counts_gpus``), and for ``gpu_devices`` chosen on its worker from the plan's ``gpu_count``
BUDGET_GPUS, DEVICES_FROM_COUNT = "budget_gpus", "gpu_devices_from_count"
# a resumed session runs its step failed with one again
RETRIED_ON_RESUME = (RATE_LIMITED, JOB_KILLED, WORKER_STOPPED)
RETRY_ON_RESUME = "retry_on_resume"  # the record's flag: the error code of the step _recover retries once
# What a session's driver is doing while it saves ``opening``: checking the worker, opening the containers.
OPENING_WORKER, OPENING_CONTAINERS, OPENING_VLM = "worker", "containers", "vlm"
UNSHARED_REASONS = {  # why a folder is not shared, by the worker's or the gateway's error code
    "mount_source_unavailable": "missing on the worker",
    "mount_source_not_allowed": "outside the worker's allowed mount roots",
    "unsafe_mount_source": "unsafe to mount",
    "mount_token_missing": "not shared (the worker sees another folder there)",
    "mount_token_mismatch": "not shared (the worker sees another folder there)",
    "mount_token_unreadable": "unreadable by the worker",
    "mount_check_unwritable": "the gateway cannot write its check file there",
}


class SessionState:
    SUBMITTED = "submitted"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


_JOB_STATE = {
    SessionState.SUCCEEDED: JobState.SUCCEEDED,
    SessionState.FAILED: JobState.FAILED,
    SessionState.CANCELLED: JobState.CANCELLED,
}

_COMPUTE_STATES = {
    ComputeState.SUBMITTED: JobState.QUEUED,
    ComputeState.STARTING: JobState.QUEUED,
    ComputeState.RUNNING: JobState.RUNNING,
    ComputeState.UNKNOWN: JobState.RUNNING,  # uncertain: not terminal, the client keeps waiting
    ComputeState.SUCCEEDED: JobState.SUCCEEDED,
    ComputeState.FAILED: JobState.FAILED,
    ComputeState.CANCELLED: JobState.CANCELLED,
}

# The errors of an UNKNOWN Job that never ends by itself: the worker restarted while it was started, moved
# its files or ran, and cannot say what came of it.
_LOST_JOB_CODES = frozenset({JOB_LOST, "job_start_uncertain", "job_transfer_uncertain"})

# How each worker instance gets a site's files, by (worker id, instance id, mounts, transfers URL): a
# restarted worker registers with a new instance id and is checked again; a worker that gets them by no
# means is not kept. One check runs at a time: two would overwrite each other's tokens.
_SHARING_MODES: dict[tuple, str] = {}
_SHARING_LOCK = threading.Lock()
_OBJECTS_LOCK = threading.Lock()  # one change of a site's ``OBJECTS_FILE`` at a time in this process
_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class GearSite:
    """Where gear sessions run, and how their Jobs reach the worker.

    ``context``: the CV context (the teachers' bindings, the CV defaults); ``root``: ``sessions/`` and
    the runner workspace, whose artifact cache holds the site's checkpoints and every model the gears
    produce; ``compute``: the gateway's khai.integrations ``RegisteredCompute`` (the worker's
    ComputeController, called from the driver threads); ``execution``: the ``GearExecution`` (the
    images, which one each operation uses, the Job folders and journals under its ``root``);
    ``paths``: the stores' container mounts and host-to-container rewrite; ``gpus``: the GPUs the
    Jobs can use (None: not configured); ``gpu_devices``: the worker's GPUs (host indexes) the
    containers get, the plan's (None: every GPU; ``GearSessions._budget_site`` sets it and ``gpus``
    from the session's job); ``model_store``: the site's injected models store;
    ``sharing``: how the worker gets the site's files (``open`` decides); ``credentials``: the
    secrets the gateway gives the worker for a Job, by the environment variable that holds each,
    with the endpoint (base URL) each may be sent to: the API keys of the gateway's LLM and of its gap
    analysis' VLM (none for a VLM endpoint whose key is empty: its Jobs ask it without one).

    A Job whose method params name one of ``credentials`` as their ``api_key_env``
    (``gap_analysis.astra_attribute``) declares it (``ContainerSpec.credentials``): the worker asks
    the gateway for its value when the operation starts and puts it only in that operation's
    environment. A method that would send it to another ``base_url`` is refused
    (``credential_endpoint_mismatch``), so a plan cannot send the key elsewhere.

    A method's ``localhost`` ``base_url`` (the gateway's machine) is sent to a worker on the gateway's
    machine (``same_machine``: the ``machine_id`` it registered with is the gateway's) as the gear
    containers reach that machine (``container_url``: ``HOST_GATEWAY_ALIAS``), in the ``job.json`` only:
    the plan, the session and the credential check keep the URL as configured (``_reachable``). A worker on
    another machine, or one that names none, gets it unchanged, so a key is never sent to another
    machine's server.

    Each time a session starts or resumes its plan Project on the worker, ``preflight`` checks the
    worker afresh (each image's registry login, the GPUs, the free space of its disk, how it gets the
    site's files).
    A session ``open``s the containers of its plan Project (``r<revision>``) before its first Job: one
    compute Project per image, ``<project_id>.<image key>``, a container of the pinned image running
    ``khai-op idle`` with every GPU, or only the plan's ``gpu_devices`` (seen inside as GPUs 0..n-1,
    ``CUDA_VISIBLE_DEVICES`` set to them). Each Job then runs in its operation's image (``submit``:
    ``khai-op run`` as a ``docker exec`` in the open container), its inputs staged into its folder (hard
    links, or copies across filesystems) and its ``job.json`` given container paths.

    On a worker that shares the site's folders (``mounts``), the containers mount the Job folders
    (``<execution.root>/jobs``) read-write at the ``jobs`` root and the stores read-only (``mounts``).
    On one that shares none but moves objects at ``execution.transfers_url`` (``transfers``), they
    mount only the worker's data directory, at the data root, where the worker saves each object at its
    key: the container path ``/khai/<rest>`` of mounts mode is ``<data root>/<URL key><rest>`` there,
    the object ``<transfers_url><rest>``. Before a Job, the gateway uploads what the bucket lacks and
    transfers-only Jobs give the worker what its instance lacks (``deliver``: the Job's inputs, by
    content under ``inputs/``, and the store files its request names, each named folder as its content
    tree under ``trees/``; ``OBJECTS_FILE`` records both). The Job downloads its ``job.json`` before it
    runs and, once khai-op succeeded, packs its outputs into a few archive parts the worker uploads
    (``PACK_SCRIPT``), which the gateway downloads and extracts; a failed op's ``result.json`` comes
    back too.

    The controller's journals are the only record: a Job's submission key is its id, and a Job the
    controller accepted, or cannot say, is never submitted again. ``cancel`` cancels the Job's
    Project (no Job-only cancel).
    """

    context: CvContext
    root: Path
    compute: Any = None
    execution: "GearExecution | None" = None
    paths: ContainerPaths | None = None
    gpus: int | None = None
    gpu_devices: tuple[int, ...] | None = None
    model_store: Any = None
    sharing: str = SHARE_BY_MOUNTS
    telemetry: TelemetryRecorder | None = None
    credentials: Mapping[str, str] = field(default_factory=dict)
    execution_budget_seconds: float | None = None
    execution_budget_group: str | None = None
    legacy_budget: bool = False

    @property
    def providers(self) -> WorkspaceProviders:
        return WorkspaceProviders(
            self.root / RUNNER_DIR, defaults=self.context.defaults, telemetry=self.telemetry
        )

    def client(
        self, providers: WorkspaceProviders, defaults: Mapping[str, Any] | None = None
    ) -> OperationClient:
        """The Jobs' client, resolving their decision values from ``defaults`` (the run's; else the CV
        defaults)."""
        return OperationClient(self, providers, self.context.defaults if defaults is None else defaults)

    def release(self, plan_id: str, session_state: str) -> None:
        """Close the plan's resources after a success, else stop them (a Job may still run)."""
        succeeded = session_state == SessionState.SUCCEEDED
        try:
            stop = "close_plan" if succeeded else "cancel_plan"
            self.compute.call(lambda controller: getattr(controller, stop)(plan_id))
        except Exception:  # the session already ended: a provider error must not crash the driver
            _LOGGER.warning("could not release the execution resources of plan %s", plan_id, exc_info=True)

    # --- the containers and how the worker gets the site's files

    @property
    def jobs(self) -> Path:
        """The Job folders on this host: ``<execution.root>/jobs``."""
        return self.execution.root / JOBS_DIR

    @property
    def jobs_root(self) -> PurePosixPath:
        """Where the Job folders are in a container of this site."""
        return self._inside(PurePosixPath(self._roots[Root.JOBS.value]))

    @property
    def mounts(self) -> tuple[BindMount, ...]:
        """A container's mounts on a worker that shares the site's folders: the Job folders
        read-write, the stores (and the research pack folders) read-only."""
        jobs = BindMount(source=str(self.jobs), target=self._roots[Root.JOBS.value], read_only=False)
        return (jobs, *self.paths.mounts)

    @property
    def _roots(self) -> Mapping[str, str]:
        """The containers' roots (``packs.container.roots`` of the CV defaults)."""
        return self.context.defaults["packs"]["container"]["roots"]

    @property
    def _roots_folder(self) -> PurePosixPath:
        """The folder of the containers' roots (``/khai``)."""
        return PurePosixPath(self._roots[Root.JOBS.value]).parent

    def translate(self, value: Any) -> Any:
        """A Job request with each host path of the stores and pack folders rewritten to where this
        site's containers see it (``ContainerPaths.translate``: ``path_outside_stores`` for another)."""
        rebased = tuple(
            replace(mount, target=str(self._inside(PurePosixPath(mount.target))))
            for mount in self.paths.mounts
        )
        return ContainerPaths(rebased).translate(value)

    def url_of(self, path: Path | str) -> str:
        """The object URL, under ``execution.transfers_url``, of a file of this site (in its Job
        folders, a store or a pack folder)."""
        return self._object_url(PurePosixPath(ContainerPaths(self.mounts).translate(str(path))))

    def _inside(self, path: PurePosixPath) -> PurePosixPath:
        """Where a container of this site sees what mounts mode puts at the container path ``path``:
        there; over S3, in the worker's data directory (mounted at the data root), at the object's key."""
        if self.sharing == SHARE_BY_MOUNTS:
            return path
        key = _object_key(self.execution.transfers_url)
        return PurePosixPath(self._roots[Root.DATA.value], key, path.relative_to(self._roots_folder))

    def _object_url(self, path: PurePosixPath) -> str:
        """The object URL, under ``execution.transfers_url``, of what mounts mode puts at the container
        path ``path``."""
        return self.execution.transfers_url + path.relative_to(self._roots_folder).as_posix()

    def open(self, plan_id: str, project_id: str) -> "GearSite":
        """Open the containers of a plan Project before its first Job, once it is known how the worker
        gets the site's files (``_decided``): one Project per image, all prepared at once and awaited
        until ready (an open one is kept). Returns the site as opened (its ``sharing``).

        ``worker_files_unshared`` when the worker gets the files by no means this site runs (each
        folder's reason and the transfers check's outcome are in the message);
        ``worker_project_capacity`` when it has no room for a container of each image.
        """
        worker = self._worker()
        site = replace(self, sharing=self._decided(worker, plan_id, project_id))
        timings = self.compute.timings

        async def open_all(controller: Any) -> None:
            plan_project = _plan_project(controller, plan_id, project_id)
            await _together(
                controller.open_project(
                    site.project(plan_project, image_key),
                    ready_seconds=timings.project_ready_seconds,
                    poll_seconds=timings.poll_seconds,
                )
                for image_key in self.execution.images
            )

        try:
            self.compute.call(open_all, timings.project_ready_seconds + CALL_SECONDS)
        except KhaiError as error:
            if error.code != "worker_project_capacity":
                raise
            images = len(self.execution.images)
            raise ConflictError(
                "worker_project_capacity",
                f"Worker {worker.worker_id} has no room for a container of each of the gear's {images}"
                " images: KHAI_MAX_ACTIVE_PROJECTS where it is installed bounds every open container,"
                f" other plans' and tests' included; raise it to at least {images} more than what else"
                " runs there and run its setup again",
                {"worker_id": worker.worker_id, "images": images},
            ) from None
        images = dict(sorted(self.execution.images.items()))  # image key -> its pinned reference
        log_event(
            _LOGGER,
            "gear.containers_opened",
            plan_id=plan_id,
            project_id=project_id,
            worker_id=worker.worker_id,
            images=images,
            digests={key: reference.rsplit("@", 1)[1] for key, reference in images.items()},
            sharing=site.sharing,
        )
        return site

    def preflight(self, plan_id: str, project_id: str) -> dict[str, Any]:
        """The worker's preflight check, run each time a gear session starts or resumes the plan
        Project ``project_id`` there, before its containers open. Every check runs again: nothing an
        earlier check found is trusted, since the worker machine can change. Returns what passed, as
        the session records it (the worker and its instance, when, the GB free on its disk, how it
        gets the site's files).

        The checks, as the report names them; the worker answers the first two (its
        ``check_readiness``, once per image):

        - ``image``, for each image of ``execution.images``: the worker's Docker holds it (no login
          needed), or can pull it with the registry login of the account the worker runs as. Only the
          user logs in, on the worker; KHAI never does;
        - ``GPU``: the NVIDIA driver and GPUs, and the NVIDIA Container Toolkit with Docker's nvidia
          runtime, so the containers get every GPU;
        - ``disk``: the disk of the worker's root folder has ``execution.min_free_gb`` GB free;
        - ``files``: the worker gets the site's files (``_sharing``, checked afresh: the mount check,
          else the S3 transfers check), checked once the others passed (the transfers check runs a
          container of the default image).

        ``worker_preflight_failed`` when a check fails or the worker cannot be checked: its message
        is the raw report (each failed check's reason, what passed, what was not checked), its
        details each check's outcome.
        """
        try:
            worker = self._worker()
        except KhaiError as error:
            raise ProviderError(
                PREFLIGHT_FAILED,
                f"No worker could be checked for plan {plan_id}: {error.code}: {error.message}",
                {"plan_id": plan_id, "project_id": project_id, "worker": error.code},
            ) from None
        plan_project = ProjectKey(
            scope=worker.scope, target_id=worker.target_id, plan_id=plan_id, project_id=project_id
        )
        failed, passed, free_bytes = self._readiness(worker, plan_project)
        min_free, skipped = self.execution.min_free_gb * GIGABYTE, []
        if free_bytes is None:  # the worker could not be asked
            skipped += [PREFLIGHT_GPU, PREFLIGHT_DISK]
        elif free_bytes < min_free:
            failed[PREFLIGHT_DISK] = (
                f"{free_bytes / GIGABYTE:.1f} GB free on the disk of the worker's root folder; a plan"
                f" needs at least {self.execution.min_free_gb:g} GB free there"
                " (data_gear.execution.min_free_gb). Free some space on the worker"
            )
        else:
            passed.append(
                f"{PREFLIGHT_DISK} ({free_bytes / GIGABYTE:.1f} GB free,"
                f" at least {self.execution.min_free_gb:g} GB needed)"
            )
        sharing = None
        if failed:
            skipped.append(PREFLIGHT_FILES)
        else:
            try:
                sharing, unshared, failure = self._sharing(worker, plan_id, project_id, fresh=True)
            except KhaiError as error:
                reason = f"{error.code}: {error.message}"
                failed[PREFLIGHT_FILES] = f"Worker {worker.worker_id} could not be checked: {reason}"
            else:
                if sharing:
                    passed.append(f"{PREFLIGHT_FILES} ({sharing})")
                else:
                    outcome = _transfers_outcome(self.execution.transfers_url, failure)
                    failed[PREFLIGHT_FILES] = _unshared_message(worker.worker_id, unshared, outcome)
        log_event(
            _LOGGER,
            "gear.preflight",
            plan_id=plan_id,
            project_id=project_id,
            worker_id=worker.worker_id,
            failed=sorted(failed),
            free_bytes=free_bytes,
            sharing=sharing,
        )
        if failed:
            raise ProviderError(
                PREFLIGHT_FAILED,
                _preflight_report(worker.worker_id, plan_id, failed, passed, skipped),
                {
                    "plan_id": plan_id,
                    "project_id": project_id,
                    "worker_id": worker.worker_id,
                    "failed": dict(failed),
                    "passed": passed,
                    "not_checked": skipped,
                    "free_bytes": free_bytes,
                    "min_free_bytes": min_free,
                },
            )
        return {
            "worker_id": worker.worker_id,
            "instance_id": worker.instance_id,
            "checked_at": _iso(time.time()),
            "free_gb": round(free_bytes / GIGABYTE, 1),
            "sharing": sharing,
        }

    def _readiness(
        self, worker: WorkerRegistration, plan_project: ProjectKey
    ) -> tuple[dict[str, str], list[str], int | None]:
        """The worker's readiness check of each image's container (``check_readiness``): the failed
        checks with their reasons, the passed ones, and the bytes free on its disk (None when the worker
        could not be asked)."""
        failed: dict[str, str] = {}
        passed: list[str] = []
        gpu, free_bytes = None, None
        for image_key in sorted(self.execution.images):
            image = self.execution.images[image_key]
            label = f"{PREFLIGHT_IMAGE} {image_key} ({image.rsplit('@', 1)[0]})"
            project = ProjectSpec(
                key=replace(plan_project, project_id=f"{plan_project.project_id}.{image_key}"),
                container=replace(self._container(image_key, IDLE_ARGV), mounts=(), data_dir_mount=None),
            )
            try:
                errors, free = self.compute.call(
                    lambda controller: controller.plugins[worker.target_id].check_readiness(project)
                )
            except KhaiError as error:
                reason = f"{error.code}: {error.message}"
                failed[PREFLIGHT_WORKER] = f"Worker {worker.worker_id} could not be checked: {reason}"
                return failed, passed, None
            if READINESS_IMAGE in errors:
                failed[label] = errors[READINESS_IMAGE]
            else:
                passed.append(label)
            gpu = gpu or errors.get(READINESS_GPU)
            free_bytes = free if free_bytes is None else min(free_bytes, free)
        if gpu is not None:
            failed[PREFLIGHT_GPU] = (
                f"{gpu} (the containers need the NVIDIA driver, the NVIDIA Container Toolkit and Docker's"
                " nvidia runtime to use the GPUs)"
            )
        else:
            passed.append(PREFLIGHT_GPU)
        return failed, passed, free_bytes

    def check_transfers(self, project: ProjectSpec, url: str) -> str | None:
        """None when the worker downloads an object the gateway put under the object URL prefix
        ``url``, else why not (an error code).

        The probe is a new random object under ``<url>khai-probe/``, uploaded with the gateway's
        credentials (the compute's ``uploads``; ``transfers_unsupported`` without them), then
        downloaded by a transfers-only Job in ``project`` (opened when needed, left open) with a
        presigned URL the gateway signs, its size and SHA-256 checked.
        """
        try:
            download = self._put_probe(url)
        except KhaiError as error:
            return error.code
        job = _transfers_job_spec(project.key, download.url.rsplit("/", 1)[1], (download,))
        return self._transfers_job(self._starting(project, job), PROBE_SECONDS)

    def check_vlm(self, plan_id: str, project_id: str, endpoint: Mapping[str, str]) -> None:
        """The Data Gear's ``VLM`` check, once the plan Project's containers are open: the gap
        analysis' VLM endpoint (``endpoint``: its ``model``, ``base_url`` and ``api_key_env``) asked
        once from inside the container of the image that runs the gap analysis, with its credential
        (``vlm_check``). Passes when the endpoint answered, or was reached but is rate-limited or
        overloaded (logged; the gap analysis retries those).

        ``worker_preflight_failed`` (resumable) when it did not answer: the report names the endpoint,
        what failed and the Job's last output, and for a ``localhost`` URL what to set or check. A
        ``localhost`` URL is asked as the Jobs get it (``_reachable``): on a worker on the gateway's
        machine, as ``container_url``.
        """
        base_url, key_env = endpoint["base_url"], endpoint.get("api_key_env") or ""
        credentials: tuple[str, ...] = ()
        if key_env in self.credentials:
            if self.credentials[key_env].rstrip("/") != base_url.rstrip("/"):
                raise ValidationError(
                    "credential_endpoint_mismatch",
                    f"The VLM check would send {key_env} to {base_url}; the gateway sends it only to"
                    f" {self.credentials[key_env]}",
                    {"credential": key_env, "base_url": base_url, "endpoint": self.credentials[key_env]},
                )
            credentials = (key_env,)
        image_key = self.execution.key_for(Operation.ANALYZE.value)
        name = f"vlm-check-{uuid.uuid4().hex}"
        worker = self._worker()
        reached = container_url(base_url) if self._on_this_machine(worker) else base_url
        environment = {
            VLM_CHECK_BASE_URL: reached,
            VLM_CHECK_MODEL: endpoint["model"],
            VLM_CHECK_KEY_ENV: key_env if credentials else "",
            VLM_CHECK_TIMEOUT: f"{VLM_CHECK_SECONDS:g}",
        }

        async def start(controller: Any) -> Any:
            project = self.project(_plan_project(controller, plan_id, project_id), image_key)
            execution = ExecutionRef(
                plan_id=plan_id, project_id=project.key.project_id, run_id=VLM_CHECK_RUN, job_id=name
            )
            container = replace(
                project.container,
                argv=("python3", "-c", VLM_PROBE),
                environment={**project.container.environment, **environment},
                credentials=credentials,
            )
            job = JobSpec(
                key=JobKey(scope=project.key.scope, target_id=project.key.target_id, execution=execution),
                submission_key=name,
                container=container,
            )
            return await self._starting(project, job)(controller)

        handle, snapshot = self._probe_job(start, VLM_CHECK_SECONDS + PROBE_SECONDS)
        passed = snapshot is not None and snapshot.state is ComputeState.SUCCEEDED
        busy = snapshot is not None and snapshot.exit_code == EXIT_BUSY
        log_event(
            _LOGGER,
            "gear.vlm_check",
            plan_id=plan_id,
            project_id=project_id,
            base_url=base_url,
            **({"asked_as": reached} if reached != base_url else {}),
            model=endpoint["model"],
            passed=passed or busy,
            exit_code=None if snapshot is None else snapshot.exit_code,
        )
        if passed:
            return
        failure = handle if snapshot is None else self._failure(handle, snapshot)
        if busy:
            _LOGGER.warning(
                "The VLM check reached %s, which is busy (the gap analysis retries): %s", base_url, failure
            )
            return
        worker_id = worker.worker_id
        exit_code = None if snapshot is None else snapshot.exit_code
        reason = vlm_check_reason(exit_code, base_url, failure, reached=reached, worker_id=worker_id)
        raise ProviderError(
            PREFLIGHT_FAILED,
            _preflight_report(worker_id, plan_id, {PREFLIGHT_VLM: reason}, [WORKER_CHECKS_PASSED], []),
            {
                "plan_id": plan_id,
                "project_id": project_id,
                "worker_id": worker_id,
                "failed": {PREFLIGHT_VLM: reason},
                "vlm": {"model": endpoint["model"], "base_url": base_url},
            },
        )

    def _probe_job(
        self, start: Callable[[Any], Awaitable[Any]], seconds: float
    ) -> tuple[Any, Any]:
        """Run a check's Job (``start(controller)`` submits it) until it ends, waited at most ``seconds``
        once submitted: its handle and last snapshot; ``(why not, None)`` when it could not be run or
        did not end in time (an error code)."""
        timings = self.compute.timings
        try:
            handle = self.compute.call(
                start, timings.project_ready_seconds + timings.submit_seconds + CALL_SECONDS
            )
            deadline = time.monotonic() + seconds

            async def observed(controller: Any) -> Any:
                return await controller.get(handle)

            while not (snapshot := self.compute.call(observed)).state.terminal:
                if time.monotonic() > deadline:
                    return "vlm_check_timeout: the check's Job did not end in time", None
                time.sleep(timings.poll_seconds)
        except KhaiError as error:
            return f"{error.code}: {error.message}", None
        return handle, snapshot

    def deliver(self, project: ProjectSpec, paths: Iterable[str]) -> None:
        """Over S3, give the worker the store files under ``paths`` (files or folders) before a Job in
        ``project`` reads them (``_deliver``); nothing on a worker that shares the folders."""
        if self.sharing == SHARE_BY_TRANSFERS:
            self._deliver(project, self._store_files(paths))

    def choose_worker(
        self,
        plan_id: str,
        project_id: str,
        gpu_type: str | None,
        gpu_devices: Sequence[int] | None = None,
        gpu_count: int | None = None,
    ) -> WorkerRegistration:
        """The worker a gear session of plan ``plan_id`` runs on, when the compute drives several
        (``routes``): the first, in the order they registered, with a GPU of ``gpu_type`` (the plan's;
        any worker when None) and, with ``gpu_devices`` (the plan's), one of the type at each of those
        indexes, or with ``gpu_count`` at least that many of the type, waited for up to the compute's
        worker wait. ``worker_preflight_failed`` when none is registered by then, so the plan resumes
        like one any other check failed: its message names the GPU type and the GPUs of the workers that
        are registered."""
        if gpu_devices:
            worker = self.compute.with_gpu_type(gpu_type, gpu_devices)
        elif gpu_count:
            worker = self.compute.with_gpu_type(gpu_type, gpu_count=gpu_count)
        else:
            worker = self.compute.with_gpu_type(gpu_type)
        if worker is not None:
            return worker
        registered = self.compute.workers()
        wanted = f"{gpu_type} GPUs" if gpu_type else "GPUs"
        if gpu_devices:
            wanted += " at indexes " + ", ".join(str(index) for index in gpu_devices)
        elif gpu_count:
            wanted = f"{gpu_count} {wanted}"
        have = "; ".join(
            f"{item.worker_id}: {', '.join(gpu_types(item)) or 'no GPU listed'}" for item in registered
        )
        wait = self.compute.timings.worker_wait_seconds
        raise ProviderError(
            PREFLIGHT_FAILED,
            f"No worker with {wanted} is registered for plan {plan_id} (waited {wait:g} s); registered:"
            f" {have or 'none'}. Start a worker with {wanted}, then resume the plan",
            {
                "plan_id": plan_id,
                "project_id": project_id,
                "worker": "worker_gpu_unavailable",
                "gpu_type": gpu_type,
                **({"gpu_devices": list(gpu_devices)} if gpu_devices else {}),
                **({"gpu_count": gpu_count} if gpu_count and not gpu_devices else {}),
                "available": {item.worker_id: list(gpu_types(item)) for item in registered},
            },
        )

    def _worker(self) -> WorkerRegistration:
        """The worker the compute drives, as registered now (a restarted worker has a new
        ``instance_id``), waited for up to the compute's worker wait."""
        wait = self.compute.timings.worker_wait_seconds

        async def registration(controller: Any) -> WorkerRegistration:
            plugin = next(iter(controller.plugins.values()))
            return await plugin.listener.wait_for_worker(plugin.worker_id, timeout_seconds=wait)

        return self.compute.call(registration, wait + CALL_SECONDS)

    def _decided(self, worker: WorkerRegistration, plan_id: str, project_id: str) -> str:
        """How ``worker`` gets the site's files (``_sharing``); ``worker_files_unshared`` when by no
        means this site runs (each folder's reason and the transfers check's outcome in the message)."""
        mode, unshared, failure = self._sharing(worker, plan_id, project_id)
        if mode:
            return mode
        outcome = _transfers_outcome(self.execution.transfers_url, failure)
        raise ProviderError(
            "worker_files_unshared",
            _unshared_message(worker.worker_id, unshared, outcome),
            {"worker_id": worker.worker_id, "unshared": unshared, "transfers": failure},
        )

    def _sharing(
        self, worker: WorkerRegistration, plan_id: str, project_id: str, fresh: bool = False
    ) -> tuple[str, dict[str, str], str | None]:
        """How ``worker`` gets the site's files, the folders it does not see (each with its reason),
        and why the transfers check failed (None: it passed or did not run).

        ``mounts`` when it sees every folder of ``mounts`` as the gateway does (``_unshared_mounts``);
        else ``transfers`` when it moves objects at ``execution.transfers_url`` (the transfers check in
        a container of the default image without mounts, cancelled after); else "". One check runs at
        a time; a decided mode is kept for the worker's instance (``_SHARING_MODES``) for the Jobs that
        follow, "" is checked again next time. ``fresh`` (the preflight check) checks again even when
        a mode is kept, and keeps what it finds.
        """
        url = self.execution.transfers_url
        kept = (worker.worker_id, worker.instance_id, self.mounts, url)
        if not fresh and kept in _SHARING_MODES:  # without the lock: another worker's check may run
            return _SHARING_MODES[kept], {}, None
        with _SHARING_LOCK:
            if not fresh and kept in _SHARING_MODES:
                return _SHARING_MODES[kept], {}, None
            self.jobs.mkdir(parents=True, exist_ok=True)  # the gateway's own folder, checked like the others
            plan_project = ProjectKey(
                scope=worker.scope, target_id=worker.target_id, plan_id=plan_id, project_id=project_id
            )
            mounted = replace(self, sharing=SHARE_BY_MOUNTS)  # its containers mount the folders checked
            unshared = self._unshared_mounts(mounted.project(plan_project, self.execution.default_image))
            mode, failure = SHARE_BY_MOUNTS, None
            if unshared and url is None:
                mode = ""
            elif unshared:
                failure = mounted._check_transfers_in_probe(plan_project, url)
                mode = SHARE_BY_TRANSFERS if failure is None else ""
            if mode:
                _SHARING_MODES[kept] = mode
            else:
                _SHARING_MODES.pop(kept, None)  # a fresh check found no way: no Job uses an older one
        log_event(
            _LOGGER,
            "gear.file_sharing",
            worker_id=worker.worker_id,
            mode=mode or "none",
            unshared=unshared,
            transfers=failure,
        )
        return mode, unshared, failure

    def _unshared_mounts(self, project: ProjectSpec) -> dict[str, str]:
        """The folders ``project`` mounts that the worker does not see as the gateway does, each with
        the reason (an error code); empty when it sees every one.

        The gateway writes a new random token into each folder's ``MOUNT_CHECK_FILE``; the worker reads
        it back where its launch policy would mount the folder (the plugin's ``check_mounts``, which
        names only the Project). A peer that does not see the gateway's files cannot answer the token.
        """
        mounts = project.container.mounts
        tokens = {mount.source: _written_token(Path(mount.source)) for mount in mounts}
        unshared = {source: MOUNT_CHECK_UNWRITABLE for source, token in tokens.items() if token is None}
        written = tuple(mount for mount in mounts if tokens[mount.source] is not None)
        if written:
            checked = replace(project, container=replace(project.container, mounts=written))
            read, errors = self.compute.call(
                lambda controller: controller.plugins[project.key.target_id].check_mounts(checked)
            )
            unshared.update(errors)
            unshared.update(
                {source: MOUNT_TOKEN_MISMATCH for source, token in read.items() if token != tokens[source]}
            )
        return unshared

    def _check_transfers_in_probe(self, plan_project: ProjectKey, url: str) -> str | None:
        """``check_transfers`` in a container of the default image without mounts (the worker's own
        transfers need none), cancelled after."""
        probe = ProjectSpec(
            key=replace(plan_project, project_id=f"{plan_project.project_id}.{PROBE_PROJECT}"),
            container=replace(self._container(self.execution.default_image, IDLE_ARGV), mounts=()),
        )
        try:
            return self.check_transfers(probe, url)
        finally:
            try:
                self.compute.call(lambda controller: controller.cancel_generations(probe.key))
            except KhaiError:  # the check's outcome stands; the worker's safeguards stop the container
                _LOGGER.warning("could not cancel the transfers check's container %s", probe.key.project_id)

    def _put_probe(self, url: str) -> ObjectTransfer:
        """A new random probe object put under ``<url>khai-probe/`` with the gateway's credentials, as
        the download that must find it (its size and SHA-256)."""
        name, content = uuid.uuid4().hex, secrets.token_bytes(PROBE_BYTES)
        probe_url = f"{url}{PROBE_FOLDER}/{name}"
        with tempfile.TemporaryDirectory(prefix="khai-probe-") as folder:
            path = Path(folder) / name
            path.write_bytes(content)
            self._moved(self.compute.uploads, {probe_url: path}, CALL_SECONDS)
        return ObjectTransfer(
            direction=TransferDirection.DOWNLOAD,
            url=probe_url,
            sha256=hashlib.sha256(content).hexdigest(),
            size_bytes=len(content),
        )

    def project(self, plan_project: ProjectKey, image_key: str) -> ProjectSpec:
        """The compute Project of an image's container in the plan Project ``plan_project``:
        ``<project_id>.<image key>``, running ``khai-op idle``."""
        key = replace(plan_project, project_id=f"{plan_project.project_id}.{image_key}")
        return ProjectSpec(
            key=key,
            container=self._container(image_key, IDLE_ARGV),
            execution_budget_seconds=self.execution_budget_seconds,
            execution_budget_group=self.execution_budget_group,
        )

    # --- over S3: what the worker gets before a Job

    def _with_trees(self, values: Iterable[str], control: Any = None) -> "GearSite":
        """The site with each store or pack folder among ``values`` (host paths) as its content tree:
        delivered under ``trees/<digest>/``, the digest of its files' paths and SHA-256, so the worker
        sees exactly the files the folder has now (a changed folder is a new tree). The trees are
        translation-only mounts, ahead of the stores' and the deepest first; ``control``: a run's
        cancel, checked before each folder."""
        trees = {}
        for value in values:
            mount = _mount_of(self.paths.mounts, value)
            if mount is None or not Path(value).is_dir():
                continue
            if control is not None:
                control.check_cancelled()
            files = self._files(value, mount).items()
            listing = sorted((path.relative_to(value).as_posix(), sha256) for path, (sha256, _) in files)
            tree = hashlib.sha256(json.dumps(listing).encode()).hexdigest()
            trees[value] = BindMount(source=value, target=str(self._roots_folder / TREES_DIR / tree))
        deepest = sorted(trees.values(), key=lambda tree: len(PurePosixPath(tree.source).parts), reverse=True)
        return replace(self, paths=ContainerPaths((*deepest, *self.paths.mounts)))

    def _store_files(self, values: Iterable[str]) -> dict[ObjectTransfer, Path]:
        """The files of the stores and pack folders under the host paths among ``values`` (``_files``),
        each as the download that gives it to the worker: its object URL, SHA-256 and size."""
        found = {}
        for value in values:
            mount = _mount_of(self.paths.mounts, value)
            if mount is None:
                continue
            for path, (sha256, size) in self._files(value, mount).items():
                url = self.url_of(path)
                download = ObjectTransfer(
                    direction=TransferDirection.DOWNLOAD, url=url, sha256=sha256, size_bytes=size
                )
                found[download] = path
        return found

    def _files(self, value: str, mount: BindMount) -> dict[Path, tuple[str, int]]:
        """The files under the host path ``value`` of ``mount`` (itself, or every file under the
        folder, links followed within the mount) with their SHA-256 and size: the recorded ones while
        a file's size and mtime are those it had when it was hashed, else hashed now and recorded.
        ``path_outside_stores`` for a link out of the mount; ``untransferable_store_file`` for a name an
        object URL cannot hold."""
        cached = self._objects()["files"]
        root, files, fresh = Path(mount.source).resolve(), {}, {}
        for path in _files_under(Path(value)):
            if not path.resolve().is_relative_to(root):
                raise ValidationError(
                    ErrorCode.PATH_OUTSIDE_STORES.value,
                    f"{path} links outside its store or pack folder {mount.source}",
                    {"path": str(path), "store": mount.source},
                )
            if set(str(path.relative_to(mount.source))) & UNTRANSFERABLE:
                characters = "".join(sorted(UNTRANSFERABLE))
                raise ValidationError(
                    "untransferable_store_file",
                    f"{path} cannot go through S3: an object name cannot hold any of {characters}",
                    {"path": str(path)},
                )
            stat, known = path.stat(), cached.get(str(path), {})
            if (known.get("size"), known.get("mtime_ns")) != (stat.st_size, stat.st_mtime_ns):
                known = fresh[str(path)] = {
                    "size": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                    "sha256": file_sha256(path),
                }
            files[path] = (known["sha256"], known["size"])
        if fresh:
            self._record(lambda kept: kept["files"].update(fresh))
        return files

    def _deliver(
        self, project: ProjectSpec, objects: Mapping[ObjectTransfer, Path], control: Any = None
    ) -> None:
        """Give the worker ``objects`` (each download and the local file behind it), in batches of at
        most ``MAX_JOB_TRANSFERS``: uploaded with the gateway's credentials where the bucket lacks them,
        then downloaded where the worker's instance lacks them by transfers-only Jobs in ``project``
        (``OBJECTS_FILE`` records each batch). A batch the worker cannot download is uploaded again and
        tried once more (the bucket may have lost it); then ``worker_delivery_failed`` with the reason,
        the batch forgotten. ``control``: a run's cancel, checked before each batch.
        """
        worker, record = self._worker(), self._objects()
        uploaded = record["uploaded"]
        uploads = [transfer for transfer in objects if uploaded.get(transfer.url) != transfer.sha256]
        for batch in _batches(uploads, MAX_JOB_TRANSFERS):
            if control is not None:
                control.check_cancelled()
            self._upload(batch, objects)
        held = _held(self._objects(), worker)
        missing = [transfer for transfer in objects if held.get(transfer.url) != transfer.sha256]
        for batch in _batches(missing, MAX_JOB_TRANSFERS):
            reason = self._delivered(project, batch, control)
            if reason is not None:
                self._upload(batch, objects)
                reason = self._delivered(project, batch, control)
            if reason is not None:
                self._record(lambda kept: _forget(kept, worker, batch))
                raise ProviderError(
                    "worker_delivery_failed",
                    f"Worker {worker.worker_id} could not download the files a Job reads from"
                    f" {self.execution.transfers_url} ({reason})",
                    {"worker_id": worker.worker_id, "reason": reason},
                    retryable=True,
                )
            self._record(lambda kept: _held(kept, worker).update({t.url: t.sha256 for t in batch}))
        if uploads or missing:
            log_event(
                _LOGGER,
                "gear.files_delivered",
                worker_id=worker.worker_id,
                uploaded=len(uploads),
                delivered=len(missing),
            )

    def _upload(self, batch: tuple[ObjectTransfer, ...], objects: Mapping[ObjectTransfer, Path]) -> None:
        """Upload ``batch`` from the files behind it (``objects``) and record it uploaded."""
        self._moved(self.compute.uploads, {transfer.url: objects[transfer] for transfer in batch})
        self._record(lambda kept: kept["uploaded"].update({t.url: t.sha256 for t in batch}))

    def _delivered(self, project: ProjectSpec, batch: tuple[ObjectTransfer, ...], control: Any) -> str | None:
        """None once a transfers-only Job in ``project`` downloaded ``batch`` on the worker, else why not."""
        job = _transfers_job_spec(project.key, f"deliver-{uuid.uuid4().hex[:16]}", batch)
        return self._transfers_job(self._starting(project, job), self._transfer_seconds, control)

    def _inputs(self, folder: Path) -> dict[ObjectTransfer, Path]:
        """The inputs staged in a Job folder (``inputs/<sha256>``), each as the download that gives it
        to the worker, by content, in the inputs every Job shares there."""
        return {
            ObjectTransfer(
                direction=TransferDirection.DOWNLOAD,
                url=self._object_url(self._roots_folder / INPUTS_DIR / path.name),
                sha256=path.name,
                size_bytes=path.stat().st_size,
            ): path
            for path in sorted((folder / INPUTS_DIR).iterdir())
            if _SHA256.fullmatch(path.name)
        }

    def _starting(self, project: ProjectSpec, job: JobSpec) -> Callable[[Any], Awaitable[Any]]:
        """How ``job`` starts in ``project``: in its open generation, opened when needed."""
        timings = self.compute.timings
        return lambda controller: controller.start_job(
            project,
            job,
            ready_seconds=timings.project_ready_seconds,
            submit_seconds=timings.submit_seconds,
            poll_seconds=timings.poll_seconds,
        )

    def _transfers_job(
        self, start: Callable[[Any], Awaitable[Any]], seconds: float, control: Any = None
    ) -> str | None:
        """Run a transfers-only Job (``start(controller)`` submits it) until it ends, waited at most
        ``seconds`` once submitted (``control``: a run's cancel, checked meanwhile); None once it
        succeeded, else why not (an error code)."""
        timings = self.compute.timings
        try:
            handle = self.compute.call(
                start, timings.project_ready_seconds + timings.submit_seconds + CALL_SECONDS
            )
            deadline = time.monotonic() + seconds

            async def observed(controller: Any) -> Any:
                return await controller.get(handle)

            while not (snapshot := self.compute.call(observed)).state.terminal:
                if control is not None:
                    control.check_cancelled()
                if time.monotonic() > deadline:
                    return "transfers_timeout"
                time.sleep(timings.poll_seconds)
        except RunCancelled:
            raise
        except KhaiError as error:
            return error.code
        if snapshot.state is ComputeState.SUCCEEDED:
            return None
        return snapshot.error.code if snapshot.error is not None else snapshot.state.value

    def _moved(self, move: Any, files: Mapping[str, Path], seconds: float | None = None) -> None:
        """``move`` (the compute's ``uploads`` or ``downloads``: the gateway's own credentials) of
        ``files`` (object URL -> local file), on the compute's loop, waited at most ``seconds`` (None:
        as long as a Job's files may take); ``transfers_unsupported`` without it."""
        if not files:
            return
        if move is None:
            raise CapabilityError("transfers_unsupported", "The gateway cannot move objects to or from S3")
        self.compute.call(lambda _controller: move(files), seconds or self._transfer_seconds)

    @property
    def _transfer_seconds(self) -> float:
        """How long the files of one Job may take to move: a Job's timeout (``execution.timeout_s``)."""
        return float(self.context.defaults["execution"]["timeout_s"])

    def _objects(self) -> dict[str, Any]:
        """The site's ``OBJECTS_FILE``: the SHA-256 of its files (``files``: host path -> size and mtime
        when hashed, SHA-256), what the gateway uploaded (``uploaded``: object URL -> SHA-256) and what
        each worker instance holds (``workers``: worker id -> its ``instance_id`` and ``held`` object
        URL -> SHA-256)."""
        path = self.execution.root / OBJECTS_FILE
        if not path.is_file():
            return {"schema_version": RECORDS_VERSION, "files": {}, "uploaded": {}, "workers": {}}
        return _versioned(json.loads(path.read_text()), path)

    def _record(self, change: Callable[[dict[str, Any]], Any]) -> None:
        """Save the site's ``OBJECTS_FILE`` with ``change`` applied, one change at a time in this
        process."""
        with _OBJECTS_LOCK:
            record = self._objects()
            change(record)
            atomic_json(self.execution.root / OBJECTS_FILE, record)

    # --- the Jobs, each known by its request (``job.json``)

    def folder(self, request: Mapping[str, Any]) -> Path:
        return self.jobs / job_id(request)

    def outputs(self, request: Mapping[str, Any]) -> Path:
        """The Job's ``outputs/`` on this host (empty when the Job wrote none)."""
        return self.folder(request) / OUTPUTS_DIR

    def command(self, inside: PurePosixPath) -> tuple[str, ...]:
        """The Job's ``khai-op run`` argv; ``inside``: its folder in the container. Over S3 every Job
        reads its inputs from the folder they share there, by content, and its outputs are packed for
        the worker to upload (``PACK_SCRIPT``)."""
        over_s3 = self.sharing == SHARE_BY_TRANSFERS
        inputs = self._inside(self._roots_folder / INPUTS_DIR) if over_s3 else inside / INPUTS_DIR
        files = (("--job", inside / JOB_FILE), ("--inputs", inputs), ("--outputs", inside / OUTPUTS_DIR))
        run = (ENTRYPOINT, "run", *(arg for flag, path in files for arg in (flag, str(path))))
        if not over_s3:
            return run
        packing = (str(inside / OUTPUTS_DIR), str(inside / ARCHIVE_DIR), str(PART_BYTES))
        return ("bash", "-c", PACK_SCRIPT, "khai-pack", *packing, *run)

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

    def submit(self, request: Mapping[str, Any], control: Any = None) -> None:
        """Start the Job in its image's container; a Job the controller already has, or cannot say, is
        left alone. Over S3, the worker first gets the files the Job reads (``_over_s3``; ``control``:
        the run's cancel, checked meanwhile)."""
        if self.compute.call(lambda controller: self._find(controller, request)) is not None:
            return
        if self.legacy_budget:
            raise ConflictError(
                "execution_budget_upgrade_required",
                "This saved session predates shared worker budgets; existing Jobs can be reconciled, "
                "but new work requires a new approved Plan/session using its saved checkpoint",
            )
        credentials = self._credentials(request)
        worker = self._worker()
        site = replace(self, sharing=self._decided(worker, request["plan_id"], request["project_id"]))
        folder = site.folder(request)
        (folder / OUTPUTS_DIR).mkdir(parents=True, exist_ok=True)
        (folder / INPUTS_DIR).mkdir(exist_ok=True)
        (folder / TRANSFERS_FILE).unlink(missing_ok=True)  # an earlier attempt's, over S3
        sent = site._reachable(request, worker)
        if site.sharing == SHARE_BY_TRANSFERS:
            pre, post = site._over_s3(sent, control)
        else:
            atomic_json(folder / JOB_FILE, site.translate(dict(sent)))
            pre, post = (), ()
        argv, timings = site.command(site.jobs_root / folder.name), self.compute.timings

        def start(controller: Any) -> Awaitable[Any]:
            project, job = site._specs(controller, request, argv)
            return controller.start_job(
                project,
                replace(
                    job,
                    container=replace(job.container, credentials=credentials),
                    pre_transfers=pre,
                    post_transfers=post,
                ),
                ready_seconds=timings.project_ready_seconds,
                submit_seconds=timings.submit_seconds,
                poll_seconds=timings.poll_seconds,
            )

        unconfirmed = False
        try:
            self.compute.call(start, timings.project_ready_seconds + timings.submit_seconds + CALL_SECONDS)
        except ConflictError as error:  # the worker went away while the Job was sent: ``status`` decides
            if error.code != "job_submission_unknown":
                raise
            unconfirmed = True
        site._log_submitted(request, argv, folder, unconfirmed)

    def _log_submitted(
        self, request: Mapping[str, Any], argv: tuple[str, ...], folder: Path, unconfirmed: bool
    ) -> None:
        """Log the Job just sent (``job.submitted``): its step, the ``khai-op`` command it runs, the
        pinned image and digest it runs in, its folder (``job.json``, ``inputs``, ``outputs``), how many
        input files it reads and its arguments (``loggable``: bounded, secrets masked; the whole
        ``payload`` is its ``job.json``'s)."""
        image = self.execution.images[self.execution.key_for(request["operation"])]
        log_event(
            _LOGGER,
            "job.submitted",
            job_id=folder.name,
            step=request["step_id"],
            stage=request["stage"],
            operation=request["operation"],
            command=" ".join(argv[argv.index(ENTRYPOINT):]),
            image=image,
            digest=image.rsplit("@", 1)[1],
            folder=str(folder),
            inputs=len(request.get("inputs") or ()),
            arguments=loggable(request["payload"]),
            unconfirmed=unconfirmed or None,
        )

    def status(self, request: Mapping[str, Any]) -> JobStatus | None:
        """The Job's state; ``None`` when the controller never accepted it."""

        async def snapshot(controller: Any) -> Any:
            handle = await self._find(controller, request)
            if handle in (None, UNCERTAIN):
                return handle
            job = await controller.get(handle)
            stopped = None  # why the Job's Project stopped, for a failed or cancelled Job
            if job.state in (ComputeState.FAILED, ComputeState.CANCELLED):
                project = await controller.lookup_project(project_key(handle.key))
                stopped = (await controller.get_project(project)).stop_reason if project is not None else None
            return handle, job, stopped

        found = self.compute.call(snapshot)
        if found is None:
            return None
        if found == UNCERTAIN:
            return self._unconfirmed(request)
        (self.folder(request) / UNCONFIRMED_FILE).unlink(missing_ok=True)
        handle, snapshot_, stopped = found
        lost = (
            snapshot_.state is ComputeState.UNKNOWN
            and snapshot_.error is not None
            and snapshot_.error.code in _LOST_JOB_CODES
        )
        if lost or (snapshot_.state is ComputeState.FAILED and stopped == CONTAINER_FAILED):
            # the worker restarted and cannot say what came of the Job (``_LOST_JOB_CODES``), or the Job's
            # container died under it: the Job is lost (not running, not its work's failure)
            reason = snapshot_.error.message if snapshot_.error is not None else "its container stopped"
            return JobStatus(JobState.FAILED, f"{JOB_LOST}: {reason}", 0.0, JOB_LOST)
        if stopped == ACCOUNTING_STOP and snapshot_.state in (ComputeState.FAILED, ComputeState.CANCELLED):
            # the worker stopped every Project when its accounting database failed (exit code 137 from that
            # stop, not from its host): the plan resumes by itself once the worker is back
            reason = (
                f"{WORKER_STOPPED}: the worker stopped it because its accounting database was unavailable"
                " (most often a disk stall); the worker restarts and the plan resumes by itself"
            )
            return JobStatus(JobState.FAILED, reason, self._gpu_seconds(request), WORKER_STOPPED)
        if stopped == BUDGET_STOP and snapshot_.state in (ComputeState.FAILED, ComputeState.CANCELLED):
            # the worker stopped the Project once it used the session's GPU-hour allowance (exit code 137
            # from that stop): the run stops on its budget and keeps what it completed
            reason = f"{BUDGET_STOP}: the worker stopped it when the plan's GPU-hour allowance was used"
            budget = StopCause.BUDGET_EXHAUSTED.value
            return JobStatus(JobState.CANCELLED, reason, self._gpu_seconds(request), budget)
        if snapshot_.state is ComputeState.FAILED and snapshot_.exit_code == Exit.CANCELLED:
            state = JobState.CANCELLED  # khai-op's cancelled exit
        else:
            state = _COMPUTE_STATES[snapshot_.state]
        if state is JobState.SUCCEEDED:
            self._submitted_as(request)._download_outputs(request, handle)
            return JobStatus(state, None, self._gpu_seconds(request))
        if state is JobState.FAILED:
            self._submitted_as(request)._download_report(request, handle)
            if snapshot_.exit_code == KILLED_EXIT:
                killed = "its host killed it, most likely out of memory"
                reason = f"{JOB_KILLED}: {killed}: {self._failure(handle, snapshot_)}"
                return JobStatus(state, reason, self._gpu_seconds(request), JOB_KILLED)
            return JobStatus(state, self._failure(handle, snapshot_))
        return JobStatus(state, "cancelled" if state is JobState.CANCELLED else None)

    def cancel(self, request: Mapping[str, Any]) -> None:
        """Cancel the Job's Project (no single-Job cancel); confirmed only by ``status``."""
        self.compute.call(
            lambda controller: controller.cancel_generations(
                self._specs(controller, request, IDLE_ARGV)[0].key
            )
        )

    def _over_s3(
        self, request: Mapping[str, Any], control: Any
    ) -> tuple[tuple[ObjectTransfer, ...], tuple[ObjectTransfer, ...]]:
        """The Job's own transfers over S3, once the worker holds every file it reads (``_deliver``: its
        inputs and the store files its request names, each named folder as its content tree,
        ``_with_trees``): its ``job.json`` downloaded before it runs (by SHA-256 and size), its packed
        outputs uploaded after (``PACK_SCRIPT``), where its folder's ``TRANSFERS_FILE`` says."""
        folder = self.folder(request)
        site = self._with_trees(_strings(request), control)
        atomic_json(folder / JOB_FILE, site.translate(dict(request)))
        reads = {**site._inputs(folder), **site._store_files(_strings(request))}
        site._deliver(site._project_of(request), reads, control)
        job_file = site.url_of(folder / JOB_FILE)
        site._moved(site.compute.uploads, {job_file: folder / JOB_FILE}, CALL_SECONDS)
        outputs, archive = (site.url_of(folder / name) + "/" for name in (OUTPUTS_DIR, ARCHIVE_DIR))
        atomic_json(
            folder / TRANSFERS_FILE,
            {"schema_version": RECORDS_VERSION, "outputs": outputs, "archive": archive},
        )
        download = ObjectTransfer(
            direction=TransferDirection.DOWNLOAD,
            url=job_file,
            sha256=file_sha256(folder / JOB_FILE),
            size_bytes=(folder / JOB_FILE).stat().st_size,
        )
        return (download,), (ObjectTransfer(direction=TransferDirection.UPLOAD, url=archive),)

    def _on_this_machine(self, worker: WorkerRegistration) -> bool:
        """Whether ``worker`` runs on the gateway's machine (``same_machine``)."""
        return same_machine(worker, machine_identity())

    def _reachable(self, request: Mapping[str, Any], worker: WorkerRegistration) -> Mapping[str, Any]:
        """``request`` as its Job on ``worker`` gets it: on the gateway's machine, each endpoint
        ``base_url`` of its ``options.methods`` (``method_endpoints``) that names the machine itself
        (``localhost``) rewritten as the gear containers reach it (``container_url``), each rewrite logged
        (``gear.endpoint_rewritten``); else ``request`` itself."""
        options = (request.get("payload") or {}).get("options") or {}
        methods = options.get("methods") or {}
        rewritten, rewrites = {}, []
        for module, method in methods.items():
            params = method.get("params") if isinstance(method, Mapping) else None
            if not isinstance(params, Mapping):
                continue
            changed = dict(params)
            for name, endpoint in method_endpoints(params):
                if not isinstance(endpoint.get("base_url"), str):
                    continue
                reached = container_url(endpoint["base_url"])
                if reached == endpoint["base_url"]:
                    continue
                if name is None:
                    changed["base_url"] = reached
                else:
                    changed[name] = {**endpoint, "base_url": reached}
                rewrites.append((f"{module}.{method.get('name')}", endpoint["base_url"], reached))
            if changed != params:
                rewritten[module] = {**method, "params": changed}
        if not rewritten or not self._on_this_machine(worker):
            return request
        for method, base_url, reached in rewrites:
            log_event(
                _LOGGER,
                "gear.endpoint_rewritten",
                job_id=job_id(request),
                worker_id=worker.worker_id,
                method=method,
                base_url=base_url,
                sent_as=reached,
            )
        payload = {**request["payload"], "options": {**options, "methods": {**methods, **rewritten}}}
        return {**request, "payload": payload}

    def _credentials(self, request: Mapping[str, Any]) -> tuple[str, ...]:
        """The credentials the Job's operation gets: each of ``credentials`` that an endpoint of one of
        the methods it runs (its ``options.methods``, ``method_endpoints``) names as ``api_key_env``.
        ``credential_endpoint_mismatch`` when such an endpoint's ``base_url`` is not the endpoint that
        credential may be sent to."""
        options = (request.get("payload") or {}).get("options") or {}
        named = set()
        for module, method in sorted((options.get("methods") or {}).items()):
            params = method.get("params") or {}
            profile = self.context.vlm_endpoint
            if profile and module == "gap_analysis" and method.get("name") == "astra_attribute":
                if (
                    params.get("model") != profile["model"]
                    or str(params.get("base_url", "")).rstrip("/") != profile["base_url"].rstrip("/")
                    or params.get("api_key_env") != profile["api_key_env"]
                ):
                    raise ValidationError(
                        "deft_profile_changed",
                        "The saved Astra job uses a different DEFT profile. Create a new plan.",
                    )
            for _, service in method_endpoints(params):
                name = service.get("api_key_env")
                if name not in self.credentials:
                    continue
                endpoint, base_url = self.credentials[name], str(service.get("base_url", ""))
                if base_url.rstrip("/") != endpoint.rstrip("/"):
                    raise ValidationError(
                        "credential_endpoint_mismatch",
                        f"{module}.{method.get('name')} would send {name} to {base_url}; the gateway sends"
                        f" it only to {endpoint}",
                        {"credential": name, "base_url": base_url, "endpoint": endpoint},
                    )
                named.add(name)
        return tuple(sorted(named))

    def _project_of(self, request: Mapping[str, Any]) -> ProjectSpec:
        """The Job's base Project (its image's container)."""

        async def project(controller: Any) -> ProjectSpec:
            return self._specs(controller, request, IDLE_ARGV)[0]

        return self.compute.call(project)

    def _unconfirmed(self, request: Mapping[str, Any]) -> JobStatus:
        """A Job whose acceptance the worker has not confirmed (sent as the worker or the gateway went
        down) runs while the worker may still confirm it, and is never sent again. Once its connected
        worker leaves it unconfirmed for ``LOST_SUBMISSION_SECONDS`` it is lost: the step runs again
        as a new attempt, under a new Job id."""
        since = self.folder(request) / UNCONFIRMED_FILE
        if not since.is_file():  # first seen unconfirmed now; touching it again would restart the wait
            since.parent.mkdir(parents=True, exist_ok=True)
            since.touch()
        if time.time() - since.stat().st_mtime < LOST_SUBMISSION_SECONDS:
            return JobStatus(JobState.RUNNING)
        return JobStatus(
            JobState.FAILED, f"{JOB_LOST}: the worker never confirmed the Job's submission", 0.0, JOB_LOST
        )

    def _submitted_as(self, request: Mapping[str, Any]) -> "GearSite":
        """The site as it submitted the Job: over S3 when its folder says where its outputs come back
        from (``TRANSFERS_FILE``)."""
        if (self.folder(request) / TRANSFERS_FILE).is_file():
            return replace(self, sharing=SHARE_BY_TRANSFERS)
        return self

    def _transfers(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """The Job folder's ``TRANSFERS_FILE``: where its outputs come back from over S3 (``archive``:
        its packed outputs; ``outputs``: the folder, for a failed op's report)."""
        path = self.folder(request) / TRANSFERS_FILE
        return _versioned(json.loads(path.read_text()), path)

    def _download_outputs(self, request: Mapping[str, Any], handle: Any) -> None:
        """Over S3, a succeeded Job's outputs brought back into its folder once: the archive parts the
        worker uploaded (its result's artifacts) downloaded, checked by size and SHA-256, joined and
        extracted (``_unpack``). ``worker_output_invalid`` for a part outside the Job's archive or not
        matching; ``worker_outputs_missing`` without any."""
        outputs = self.outputs(request)
        if self.sharing == SHARE_BY_MOUNTS or (outputs / MANIFEST_FILE).is_file():
            return
        name, prefix = job_id(request), self._transfers(request)["archive"]
        result = self.compute.call(lambda controller: controller.result(handle))
        parts = sorted(result.artifacts if result is not None else (), key=lambda part: part.uri)
        if not parts:
            raise ProviderError("worker_outputs_missing", f"Job {name} uploaded no outputs")
        folder = self.folder(request) / ARCHIVE_DIR
        folder.mkdir(exist_ok=True)
        files = {}
        for part in parts:
            part_name = part.uri.removeprefix(prefix)
            if not part.uri.startswith(prefix) or not part_name or "/" in part_name:
                raise ProviderError(
                    "worker_output_invalid", f"Job {name} uploaded {part.uri} outside its outputs"
                )
            files[part.uri] = folder / part_name
        self._moved(self.compute.downloads, files)
        packed = folder / "outputs.tar.gz"
        with packed.open("wb") as sink:
            for part in parts:
                path = files[part.uri]
                if (path.stat().st_size, file_sha256(path)) != (part.size_bytes, part.sha256):
                    raise ProviderError(
                        "worker_output_invalid",
                        f"{part.uri} is not the part of Job {name}'s outputs the worker uploaded",
                    )
                with path.open("rb") as source:
                    shutil.copyfileobj(source, sink)
                path.unlink()
        extracted = _unpack(packed, outputs)
        shutil.rmtree(folder)
        log_event(_LOGGER, "gear.outputs_downloaded", job_id=name, parts=len(parts), files=extracted)

    def _download_report(self, request: Mapping[str, Any], handle: Any) -> None:
        """Over S3, a failed Job's ``result.json`` (the op's own error) brought back once: a
        transfers-only Job in the failed Job's own container uploads it from the worker (none when that
        container ended), then the gateway downloads it. Without one, the Job's failure is the worker's
        error and its log."""
        if self.sharing == SHARE_BY_MOUNTS:
            return
        transfers = self._transfers(request)
        if transfers.get("reported"):
            return
        url = transfers["outputs"] + RESULT_FILE
        upload = ObjectTransfer(direction=TransferDirection.UPLOAD, url=url)
        job = _transfers_job_spec(project_key(handle.key), f"{job_id(request)}.report", (upload,))
        timings = self.compute.timings
        reason = self._transfers_job(
            lambda controller: controller.submit_when_dispatched(
                job, timeout_seconds=timings.submit_seconds, poll_seconds=timings.poll_seconds
            ),
            PROBE_SECONDS,
        )
        try:
            if reason is None:
                self._moved(self.compute.downloads, {url: self.outputs(request) / RESULT_FILE}, CALL_SECONDS)
        except KhaiError as error:
            reason = error.code
        if reason is not None:
            _LOGGER.info("failed Job %s left no report to download (%s)", job_id(request), reason)
        atomic_json(self.folder(request) / TRANSFERS_FILE, {**transfers, "reported": True})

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
        """The Job's base Project (its image's container) and the Job running ``argv`` in it."""
        plan_project = _plan_project(controller, request["plan_id"], request["project_id"])
        project = self.project(plan_project, self.execution.key_for(request["operation"]))
        name = job_id(request)
        execution = ExecutionRef(
            plan_id=request["plan_id"],
            project_id=project.key.project_id,
            run_id=request["run_id"],
            job_id=name,
        )
        job = JobSpec(
            key=JobKey(scope=project.key.scope, target_id=project.key.target_id, execution=execution),
            submission_key=name,
            container=replace(project.container, argv=argv),
        )
        return project, job

    def _container(self, image_key: str, argv: tuple[str, ...]) -> ContainerSpec:
        """The image's pinned reference with the mounts (over S3, the worker's data directory at the
        data root instead), every GPU or the plan's ``gpu_devices`` (which the container numbers
        0..n-1: ``CUDA_VISIBLE_DEVICES`` names them) and the configured Docker options."""
        image = self.execution.images[image_key]
        over_s3 = self.sharing == SHARE_BY_TRANSFERS
        environment = {IMAGE_DIGEST_ENV: image.rsplit("@", 1)[1]}
        devices: tuple[str, ...] = ("all",)
        if self.gpu_devices:
            devices = tuple(str(index) for index in self.gpu_devices)
            environment[CUDA_VISIBLE_DEVICES] = ",".join(str(index) for index in range(len(devices)))
        return ContainerSpec(
            image=image,
            argv=argv,
            environment=environment,
            mounts=() if over_s3 else self.mounts,
            data_dir_mount=self._roots[Root.DATA.value] if over_s3 else None,
            resources=ResourceRequirements(gpu_devices=devices),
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


def _allowance(job: Mapping[str, Any], gpus: int | None) -> dict[str, Any]:
    """The job's allowance fields for its GPU-hours counted over ``gpus`` GPUs: ``BUDGET_GPUS`` and the
    worker's ``execution_budget_seconds`` (wall seconds: GPU-hours x 3600 / GPUs); the GPU-hours as
    wall seconds for a plan whose budget counts no GPUs; nothing while its GPUs are not known yet."""
    hours = job["budget"]["gpu_hours"]
    if not job.get("budget_counts_gpus"):
        return {"execution_budget_seconds": hours * 3600}
    if gpus is None:
        return {}
    return {BUDGET_GPUS: gpus, "execution_budget_seconds": hours * 3600 / gpus}


def _on_worker_gpus(
    job: Mapping[str, Any], worker: WorkerRegistration, named: Sequence[int] | None
) -> dict[str, Any]:
    """``job`` on ``worker``: a plan that asks for ``gpu_count`` GPUs without naming them (``named``)
    gets the first that many of its type there (``gpu_devices``, ``DEVICES_FROM_COUNT``), and a plan
    whose GPU-hour budget counts GPUs its allowance over the GPUs it gets there: those, else every GPU
    of the worker (``_allowance``)."""
    job = dict(job)
    count = job.get("gpu_count")
    if count and not named:
        job["gpu_devices"] = list(gpu_indexes(worker, job.get("gpu_type"))[:count])
        job[DEVICES_FROM_COUNT] = True
    if (job.get("budget") or {}).get("gpu_hours") and job.get("budget_counts_gpus"):
        gpus = len(job["gpu_devices"]) if job.get("gpu_devices") else max(1, len(worker.gpus))
        job.update(_allowance(job, gpus))
    return job


def routes(compute: Any) -> bool:
    """Whether ``compute`` drives several workers (the gateway's ``WorkerComputes``: ``ROUTES_WORKERS``),
    so each gear session runs on one it chooses (``GearSessions._bound``) instead of the compute's one."""
    return getattr(type(compute), "ROUTES_WORKERS", False) is True


def _worker_of(record: Mapping[str, Any], checked: bool = False) -> str | None:
    """The worker a session runs on: the one its last passed preflight check names (its Projects and
    Jobs are there; also for a session recorded before workers were chosen), else its job's
    (``WORKER``) unless ``checked``. None when it has none."""
    passed = (record.get("preflight") or {}).get("worker_id")
    return passed if checked or passed is not None else record["job"].get(WORKER)


def _resumable(record: Mapping[str, Any]) -> bool:
    """Whether a failed session resumes when its plan is resumed: it failed with one of
    ``RESUMABLE_CODES``, or its Job was killed (``killed_job``, also as recorded before ``job_killed``)."""
    code = record.get("error_code")
    return code in RESUMABLE_CODES or killed_job(code, record.get("error"))


def _failed_with(detail: Mapping[str, Any], code: str) -> bool:
    """Whether a failed step's ``error_detail`` is ``code`` (a killed Job also as recorded before
    ``job_killed``: ``killed_job``)."""
    if code == JOB_KILLED:
        return killed_job(detail.get("error_code"), detail.get("message"))
    return detail.get("error_code") == code


def _plan_project(controller: Any, plan_id: str, project_id: str) -> ProjectKey:
    """The key of a plan Project on ``controller``'s worker (its scope and only target)."""
    target = next(iter(controller.plugins))
    return ProjectKey(scope=controller.scope, target_id=target, plan_id=plan_id, project_id=project_id)


async def _together(awaitables: Iterable[Awaitable[Any]]) -> None:
    """Await ``awaitables`` at once; the first failure cancels the others and is raised."""
    tasks = [asyncio.ensure_future(awaitable) for awaitable in awaitables]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


def _transfers_outcome(url: str | None, failure: str | None) -> str:
    """What the transfers check found, for a refusal: why S3 cannot stand in for the shared folders."""
    if url is None:
        return "no S3 location is configured for transfers (data_gear.execution.transfers_url)"
    return f"it cannot move objects at {url} ({failure})"


def _object_key(url: str) -> str:
    """The key an object URL names (``s3://<bucket>/<key>``, or path style
    ``http(s)://<host>/<bucket>/<key>``), as a worker's transfers read it: where the object is in its
    data directory."""
    parts = urlsplit(url)
    path = parts.path.lstrip("/")
    return path if parts.scheme == "s3" else path.partition("/")[2]


def _transfers_job_spec(project: ProjectKey, name: str, transfers: tuple[ObjectTransfer, ...]) -> JobSpec:
    """The transfers-only Job ``name`` in the Project ``project``, its ``transfers`` run in order."""
    execution = ExecutionRef(
        plan_id=project.plan_id, project_id=project.project_id, run_id=TRANSFERS_RUN, job_id=name
    )
    return JobSpec(
        key=JobKey(scope=project.scope, target_id=project.target_id, execution=execution),
        submission_key=name,
        pre_transfers=transfers,
    )


def _batches(items: list[Any], size: int) -> list[tuple[Any, ...]]:
    """``items`` in order, ``size`` at a time."""
    return [tuple(items[start : start + size]) for start in range(0, len(items), size)]


def _versioned(record: dict[str, Any], path: Path) -> dict[str, Any]:
    """``record``, read from ``path``, when this gateway reads its schema (``RECORDS_VERSION``);
    ``unsupported_schema_version`` for a newer one."""
    version = record.get("schema_version", RECORDS_VERSION)
    if version != RECORDS_VERSION:
        raise SchemaVersionError(
            "unsupported_schema_version",
            f"{path} has schema version {version}; this gateway reads version {RECORDS_VERSION}",
            {"path": str(path), "schema_version": version},
        )
    return record


def _unpack(archive: Path, folder: Path) -> int:
    """Extract the gzip'd tar ``archive`` (``PACK_SCRIPT``'s) into ``folder``: its regular files and
    folders, each inside ``folder``, ``manifest.json`` last (a folder with one holds every file);
    ``worker_output_invalid`` for any other member. Returns the number of files."""
    files, pending = 0, folder / f".{MANIFEST_FILE}"
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            relative = PurePosixPath(member.name)
            if relative.is_absolute() or ".." in relative.parts or not (member.isfile() or member.isdir()):
                raise ProviderError(
                    "worker_output_invalid",
                    f"The outputs archive holds {member.name!r}, not a file or folder inside the outputs",
                )
            target = pending if relative == PurePosixPath(MANIFEST_FILE) else folder.joinpath(*relative.parts)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as source, target.open("wb") as sink:
                shutil.copyfileobj(source, sink)
            files += 1
    if pending.is_file():
        pending.replace(folder / MANIFEST_FILE)
    return files


def _strings(value: Any) -> Iterator[str]:
    """Every string of a Job request, artifact references (mappings with a ``sha256``) left out, as
    ``ContainerPaths.translate`` reads it."""
    if isinstance(value, Mapping):
        if "sha256" not in value:
            for item in value.values():
                yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, str):
        yield value


def _mount_of(mounts: Iterable[BindMount], value: str) -> BindMount | None:
    """The mount whose source holds the absolute host path ``value``, or None."""
    if not value.startswith("/"):
        return None
    path = PurePosixPath(value)
    return next((mount for mount in mounts if path.is_relative_to(PurePosixPath(mount.source))), None)


def _files_under(path: Path, ancestors: frozenset[str] = frozenset()) -> Iterator[Path]:
    """``path`` when it is a file, else every file under the folder in order, links followed (a folder
    never into itself); nothing for a missing path."""
    if path.is_file():
        yield path
        return
    real = os.path.realpath(path)
    if not path.is_dir() or real in ancestors:
        return
    for child in sorted(path.iterdir()):
        yield from _files_under(child, ancestors | {real})


def _held(record: dict[str, Any], worker: WorkerRegistration) -> dict[str, str]:
    """What ``worker``'s instance holds in its data directory (object URL -> SHA-256), as ``record`` (an
    ``OBJECTS_FILE``) says: nothing known for an instance it has not seen."""
    entry = record["workers"].get(worker.worker_id)
    if entry is None or entry["instance_id"] != worker.instance_id:
        entry = record["workers"][worker.worker_id] = {"instance_id": worker.instance_id, "held": {}}
    return entry["held"]


def _forget(record: dict[str, Any], worker: WorkerRegistration, transfers: Iterable[ObjectTransfer]) -> None:
    """``record`` without the uploads of ``transfers`` nor ``worker``'s copies of them."""
    held = _held(record, worker)
    for transfer in transfers:
        record["uploaded"].pop(transfer.url, None)
        held.pop(transfer.url, None)


def _preflight_report(
    worker_id: str, plan_id: str, failed: Mapping[str, str], passed: list[str], skipped: list[str]
) -> str:
    """The raw report of a failed preflight check: each failed check with its reason, then what passed
    and what was not checked."""
    count = "1 check" if len(failed) == 1 else f"{len(failed)} checks"
    lines = [
        f"Worker {worker_id} failed the preflight check, so plan {plan_id}'s gear cannot run there"
        f" ({count} failed):",
        *(f"- {check}: {reason}" for check, reason in failed.items()),
    ]
    if passed:
        lines.append(f"Passed: {'; '.join(passed)}.")
    if skipped:
        lines.append(f"Not checked until the checks above pass: {', '.join(skipped)}.")
    return "\n".join(lines)


def _unshared_message(worker_id: str, unshared: Mapping[str, str], transfers: str) -> str:
    """Why worker ``worker_id`` cannot run the site's Jobs: each folder's reason and the transfers'."""
    folders = "; ".join(
        f"{folder}: {UNSHARED_REASONS.get(code, code)}" for folder, code in sorted(unshared.items())
    )
    return f"Worker {worker_id} does not share the gear's folders with the gateway ({folders}); {transfers}"


def _written_token(folder: Path) -> str | None:
    """A new random token, written atomically to ``folder``'s ``MOUNT_CHECK_FILE``; None when the
    gateway cannot write it there."""
    token = secrets.token_hex(MOUNT_TOKEN_BYTES)
    try:
        descriptor, temporary = tempfile.mkstemp(prefix=".khai-mount-", dir=folder)
    except OSError:
        return None
    try:
        with os.fdopen(descriptor, "w") as stream:
            stream.write(token)
        os.chmod(temporary, MOUNT_TOKEN_MODE)
        os.replace(temporary, folder / MOUNT_CHECK_FILE)
    except OSError:
        Path(temporary).unlink(missing_ok=True)
        return None
    return token


_DRIVERS: dict[str, threading.Thread] = {}
_DRIVERS_LOCK = threading.Lock()


class GearSessions:
    """A gear's backend: one session per job id on the workflow runner (see the module docstring).
    ``submit`` of a known job id is a no-op, so a retried submit never starts a second session, but
    for a session its worker's failed preflight check or a rate-limited gap analysis ended: that
    session resumes (``_resume``; the stage runner submits it again only when its plan was resumed).
    A gear gives its request schema
    (``request_schema``), its run spec (``spec``) and its result (``finished``); its Jobs run in its
    ``stage``'s plan Project (``r<revision>``, or ``r<revision>-final_benchmark`` for the benchmark
    scoring, which alone mounts the sealed data) on that Project's own allowance.
    """

    part: str
    request_schema: Mapping[str, Any]
    stage: Stage = Stage.RUN

    def __init__(self, site: GearSite) -> None:
        self._site = site
        self._sessions = site.root / SESSIONS_DIR / self.part.lower().replace(" ", "_")

    def workflow_sources(self, job: Mapping[str, Any]) -> WorkflowSources:
        """Where the run of ``job`` finds its workflow: the predefined ones (a gear running a custom
        config gives it here, by its sha256)."""
        return WorkflowSources()

    def vlm_endpoint(self, job: Mapping[str, Any]) -> Mapping[str, str] | None:
        """The VLM endpoint the session checks from inside its containers once they are open
        (``GearSite.check_vlm``: its ``model``, ``base_url`` and ``api_key_env``); None, the default,
        checks none (the Data Gear names its gap analysis' VLM)."""
        return None

    def staged_data(self, job: Mapping[str, Any]) -> Mapping[str, Any]:
        """The job's datasets the session stages, by role: all of its ``data`` unless a gear reads
        fewer (the Data Gear: its workflow's roles and the held-out ones)."""
        return job.get("data") or {}

    def submit(self, job_id: str, job: Mapping[str, Any]) -> None:
        record = self._load(job_id)
        if record is not None:
            if record["state"] == SessionState.FAILED and _resumable(record):
                self._resume(job_id, record)
            return
        issues = schema_issues(self.request_schema, job)
        if issues:
            fail(ErrorCode.INVALID_ARGUMENTS, f"Invalid {self.part} session request: {issues[0]}")
        request = self.job(job)
        hours = (request.get("budget") or {}).get("gpu_hours")
        if hours is not None:
            request["execution_budget_group"] = execution_project_id(request["revision"], self.stage)
            request.update(_allowance(request, self._submitted_gpus(request)))
        self._save(job_id, {"job": request, "state": SessionState.SUBMITTED})
        self._drive(job_id)

    def known(self, job_id: str) -> bool:
        """Whether ``job_id`` has a session (``submit`` started it)."""
        return self._load(job_id) is not None

    def _submitted_gpus(self, job: Mapping[str, Any]) -> int | None:
        """The GPUs the session's GPU-hour budget counts, as far as they are known when it is submitted:
        None for a plan whose budget counts none (``budget_counts_gpus`` false: its wall time is charged)
        and for one on every GPU of a worker it has yet to choose (``routes``: ``_bound`` counts them);
        the plan's ``gpu_count``, else its ``gpu_devices``' count, else the site's ``gpus`` (1 when not
        configured) on a compute that drives one worker."""
        if not job.get("budget_counts_gpus"):
            return None
        if job.get("gpu_count") or job.get("gpu_devices"):
            return job.get("gpu_count") or len(job["gpu_devices"])
        if routes(self._site.compute):
            return None
        return self._site.gpus or 1

    def change_runtime_config(self, job_id: str, config: Mapping[str, Any]) -> None:
        """Merge ``config`` (settings that change only how the work runs: the model's
        ``runtime_config``, which its binding's identity leaves out) into the session's model
        configuration, so the steps still to run use it, and record the change (``runtime_changes``).
        ``unknown_id`` for a job without a session."""
        record = self._load(job_id)
        if record is None:
            fail(ErrorCode.UNKNOWN_ID, f"No {self.part} session {job_id}")
        job = {**record["job"], "config": merged(record["job"].get("config") or {}, config)}
        changes = [*record.get("runtime_changes", ()), {"config": dict(config), "at": time.time()}]
        self._save(job_id, {**record, "job": job, "runtime_changes": changes})
        log_event(_LOGGER, "gear.runtime_config_changed", gear=self.part, job_id=job_id, config=dict(config))

    def _resume(self, job_id: str, record: Mapping[str, Any]) -> None:
        """Resume a session its worker's failed preflight check, a rate-limited gap analysis or a killed
        Job ended (submitted again: its plan was resumed): as it was before (running once its run spec
        exists, else submitted), its error dropped, and driven again, so it checks the worker again
        and continues where it stopped (its prepared model files, its staged data, its saved run).
        After a rate limit or a killed Job, the step that failed with it runs again as a new attempt
        (``RETRY_ON_RESUME``, which ``_recover`` acts on once)."""
        state = SessionState.RUNNING if record.get("spec") is not None else SessionState.SUBMITTED
        dropped = ("error", "error_code", "error_details")
        kept = {key: value for key, value in record.items() if key not in dropped}
        code = record.get("error_code")
        code = JOB_KILLED if killed_job(code, record.get("error")) else code
        if code in RETRIED_ON_RESUME:
            kept[RETRY_ON_RESUME] = code
        self._save(job_id, {**kept, "state": state})
        log_event(
            _LOGGER,
            "gear.session_resumed",
            gear=self.part,
            job_id=job_id,
            state=state,
            after=record.get("error_code"),
        )
        self._drive(job_id)

    def status(self, job_id: str) -> JobStatus | None:
        record = self._load(job_id)
        if record is None:
            return None
        state = record["state"]
        seconds = self._usage(record)
        if state in _JOB_STATE:
            if not self._settled(record):
                self._release(record)
                return JobStatus(JobState.RUNNING, gpu_seconds=seconds)
            seconds = self._usage(record)  # stop confirmation may have finalized another interval
            return JobStatus(
                _JOB_STATE[state],
                record.get("error"),
                seconds,
                record.get("error_code"),
                record.get("error_details"),
            )
        self._drive(job_id)  # resume a session no driver of this process advances
        return JobStatus(JobState.RUNNING, gpu_seconds=seconds)

    def _budget_site(self, job: Mapping[str, Any]) -> GearSite:
        """The site for the session's ``job``: on the worker it runs on (``WORKER``) when the compute
        drives several (``routes``), its containers given only the plan's GPUs when it names them
        (``gpu_devices``, also those chosen from its ``gpu_count``) and its Jobs ``gpu_count`` GPUs on a
        compute that drives one worker, with the immutable allowance saved before the session starts
        any external work. The allowance is wall time: the GPU-hours over the GPUs they count
        (``BUDGET_GPUS``), or the GPU-hours themselves for a session whose budget counts none. A
        session saved before shared worker budgets (no ``execution_budget_group``), or one whose
        allowance waits for its worker, submits no Job (``legacy_budget``)."""
        site = self._site
        if job.get(WORKER) is not None and routes(site.compute):
            site = replace(site, compute=site.compute.for_worker(job[WORKER]))
        if job.get("gpu_devices"):
            devices = tuple(job["gpu_devices"])
            site = replace(site, gpu_devices=devices, gpus=len(devices))
        elif job.get("gpu_count"):
            site = replace(site, gpus=job["gpu_count"])
        if not (job.get("budget") or {}).get("gpu_hours"):
            return site
        seconds = job.get("execution_budget_seconds")
        return replace(
            site,
            execution_budget_seconds=seconds,
            execution_budget_group=job.get("execution_budget_group") if seconds is not None else None,
            legacy_budget="execution_budget_group" not in job or seconds is None,
        )

    def _settled(self, record: Mapping[str, Any]) -> bool:
        """A session's terminal state waits for its worker stop confirmation."""
        job = record["job"]
        if not (job.get("budget") or {}).get("gpu_hours") or self._site.compute is None:
            return True
        if routes(self._site.compute) and _worker_of(record) is None:
            return True  # it chose no worker: nothing ran
        try:
            return self._on_worker(record).compute.call(
                lambda controller: controller.execution_settled(
                    job["plan_id"], execution_project_id(job["revision"], self.stage)
                )
            )
        except KhaiError:
            return False

    def _usage(self, record: Mapping[str, Any]) -> float:
        """Worker duration across every image/generation, including active and failed Jobs, times the
        GPUs the session's budget counts (``BUDGET_GPUS``; 1 for a session whose budget counts none), and
        what its allowance was used for on other workers (``_used_elsewhere``)."""
        saved = float(record.get("gpu_seconds", 0.0))
        job = record["job"]
        if (
            not (job.get("budget") or {}).get("gpu_hours")
            or self._site.compute is None
            or "revision" not in job
        ):
            return saved
        if routes(self._site.compute) and _worker_of(record) is None:
            return saved  # it chose no worker: nothing ran
        project = execution_project_id(job["revision"], self.stage)
        try:
            measured = self._on_worker(record).compute.call(
                lambda controller: controller.execution_usage(job["plan_id"], project)
            )
        except KhaiError:
            # Preserve known usage while disconnected; the worker still owns the bound.
            return saved
        return max(saved, measured * job.get(BUDGET_GPUS, 1) + self._used_elsewhere(record))

    def _used_elsewhere(self, record: Mapping[str, Any]) -> float:
        """The GPU seconds of the session's allowance used on workers other than its own: none, as a
        gear's one session runs on one worker (a plan's segments share theirs: ``SegmentSessions``)."""
        return 0.0

    def progress(self, job_id: str) -> dict[str, Any] | None:
        """Where the session's run is, for a status view: ``state``; before the run exists, its
        ``phase`` (staging the data, checking the run's inputs); once it exists, its ``run`` status,
        ``steps_done`` of ``steps_total``, every step of the run in order with its status and
        attempt (``steps``: ``{step, status, attempt}``, the attempt from 1: a step run again after a
        failure or a lost Job has a higher one), the DEFT iteration being run (``round``; 0: the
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
            steps=[
                {
                    "step": step["id"],
                    "status": StepState(status[step["id"]]).value,
                    "attempt": int(states[step["id"]].get("attempt") or 0) + 1,
                }
                for step in steps
            ],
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
        saved = ("state", "error", "error_code", "error_details", "preparing")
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

    def _step_jobs(self, run_id: str, step: str, journal: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        """The evidence of the latest Jobs (``EVIDENCE_JOBS``, oldest first) that the run's ``step``
        submitted (its submission records: every attempt's Job), each from what this host keeps of it
        (``_job_evidence``); none on a site that runs no Jobs. ``journal`` caches each plan's compute
        journal records by Job id."""
        if self._site.execution is None:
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

    def _job_evidence(self, request: Mapping[str, Any], journal: dict[str, dict[str, Any]]) -> dict[str, Any]:
        """One Job's evidence, from its folder and the compute journal (no worker is asked): its
        ``job_id`` and ``folder``; what its ``outputs/result.json`` says (``result``: its status and
        error); the last lines of its ``outputs/operation.log`` (``output``, ``EVIDENCE_OUTPUT_LINES``);
        its last progress line (``progress``); and the journal's record of it (``journal``: its state,
        exit code, error and times), each when there is one. Secrets are masked; long values are cut
        (``loggable``). A Job run over S3 keeps its log and progress on the worker until it succeeds."""
        identity = job_id(request)
        folder = self._site.folder(request)
        found: dict[str, Any] = {"job_id": identity, "folder": str(folder)}
        result = _json_file(folder / OUTPUTS_DIR / RESULT_FILE)
        if isinstance(result, Mapping) and ("status" in result or "error" in result):
            found["result"] = loggable({key: result[key] for key in ("status", "error") if key in result})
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
        read = getattr(self._site.compute, "job_records", None)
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
        key created (a session learns its run id only when the run ends), else None."""
        runs = self._site.providers.runs
        if record.get("run_id"):
            return runs.get(record["run_id"])
        spec = record.get("spec")
        return runs.find(self.run_key(spec)) if spec is not None else None

    def run_key(self, spec: Mapping[str, Any]) -> str:
        """The idempotency key of the session's one run: its revision's (``runner.run_spec.run_key``)."""
        return run_key(spec)

    def run_id(self, job: Mapping[str, Any], bound: BoundRunner, spec: Mapping[str, Any]) -> str:
        """The id of the session's one run, created when it does not exist: the revision's run of the
        spec's workflow (``runner.run_spec.revision_run_id``)."""
        return revision_run_id(bound, spec, self.workflow_sources(job))

    def result(self, job_id: str) -> Mapping[str, Any]:
        record = self._load(job_id)
        if record is None or record["state"] != SessionState.SUCCEEDED:
            raise NotFoundError("no_result", f"Session {job_id} has no result", {"job_id": job_id})
        return record["result"]

    def stopped_result(self, job_id: str) -> Mapping[str, Any] | None:
        """The result of a cancelled session whose run measured what it completed (``stopped``), else
        None (``bridge.StoppedResultPort``)."""
        record = self._load(job_id)
        if record is None or record["state"] != SessionState.CANCELLED:
            return None
        return record.get("result")

    def cancel(self, job_id: str) -> None:
        record = self._load(job_id)
        if record is None or record["state"] in _JOB_STATE:
            return
        self._sessions.mkdir(parents=True, exist_ok=True)
        self._cancel_marker(job_id).touch()
        run = self._run_of(record)
        if run is not None:  # a live run stops at its next safe point, its running Job cancelled
            self._runner(record["job"], record.get("spec"))[0].runner.cancel(run["id"])
        if record["state"] == SessionState.SUBMITTED:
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
        """Advance the session until its run ends; one driver at a time across processes, and only for
        a session submitted or running: an ended one stays ended (``_resume`` saves a resumed one
        running first), whatever started the driver."""
        with self._exclusive(job_id) as owned:
            if not owned:
                return
            record = self._load(job_id)
            if record["state"] in _JOB_STATE:
                return
            try:
                # Every line the session's steps and Jobs log names its gear and plan: this thread
                # carries none of the executor's bound ids.
                with bind(gear=self.part, plan_id=record["job"].get("plan_id")):
                    record = self._run(job_id, record)
            except (KhaiError, ValueError, OSError, RuntimeError) as error:  # RecoveryRequired too
                if not isinstance(error, KhaiError):  # where a plain error came from is not in its text
                    _LOGGER.warning("gear session %s failed", job_id, exc_info=True)
                message = getattr(error, "message", None) or str(error)
                record = {**self._load(job_id), "state": SessionState.FAILED, "error": message}
                if isinstance(error, KhaiError):
                    record["error_code"] = error.code
                    details = error.info.to_dict().get("details")  # its evidence and remediation, as JSON
                    if details:
                        record["error_details"] = details
            except Exception as error:  # a defect: the session fails visibly instead of hanging
                _LOGGER.exception("gear session %s failed unexpectedly", job_id)
                message = f"{type(error).__name__}: {error}"
                record = {**self._load(job_id), "state": SessionState.FAILED, "error": message}
            if record["state"] in _JOB_STATE:
                self._release(record)
            record["gpu_seconds"] = self._usage(record)
            self._save(job_id, record)
            log_event(
                _LOGGER,
                "gear.session",
                gear=self.part,
                job_id=job_id,
                state=record["state"],
                error_code=record.get("error_code"),
            )

    def _run(self, job_id: str, record: dict[str, Any]) -> dict[str, Any]:
        control = self._cancel_control(job_id)
        try:  # a cancel before the run re-attaches the staging Job that runs, and cancels it
            if not control.requested():  # a cancelled session opens no container
                record = self._opened(job_id, record)
            record = self._prepared(job_id, record, control)
            job = record["job"]
            bound, providers = self._runner(job)
            spec = record.get("spec") or self.spec(job, bound, providers, control)
            bound, providers = self._runner(job, spec)  # with the staged methods (knn's pinned space)
        except RunCancelled as stopped:
            return {**self._load(job_id), "state": SessionState.CANCELLED, "error": stopped.message}
        if not record.get("run_id") and control.requested():
            return {**record, "state": SessionState.CANCELLED, "error": "cancel requested"}
        retry_code = record.get(RETRY_ON_RESUME)  # consumed by this drive
        record = {key: value for key, value in record.items() if key != RETRY_ON_RESUME}
        record = {**record, "state": SessionState.RUNNING, "spec": spec}
        self._save(job_id, record)
        run = self._run_recovering(job_id, bound, spec, retry_code)
        record = {**record, "run_id": run["id"]}
        record["gpu_by_step"] = job_usage(providers.work, run["id"])
        record["execution_by_step"] = job_execution(providers.work, run["id"])
        record["gpu_seconds"] = (
            self._usage(record) if self._site.compute is not None else sum(record["gpu_by_step"].values())
        )
        if run["status"] == RunState.CANCELLED:
            return self.stopped(record, bound, run)
        return self.finished(record, bound, run)

    def _opened(self, job_id: str, record: dict[str, Any]) -> dict[str, Any]:
        """The record once its worker passed the preflight check and the containers of its job's plan
        Project are open, saving ``opening`` meanwhile (``OPENING_WORKER`` during the check, then
        ``OPENING_CONTAINERS``).

        Both run each time the session's driver starts: its start and every resume (a gateway
        restart, a resumed plan). The worker is checked again each time
        (``GearSite.preflight``: nothing an earlier check found is kept) and the record keeps the last
        check that passed (``preflight``); a failed check raises ``worker_preflight_failed`` and no
        container opens. An open container is kept (``GearSite.open``). Once they are open, a gear that
        names a VLM endpoint (``vlm_endpoint``) checks it from inside them (``GearSite.check_vlm``,
        saving ``OPENING_VLM`` meanwhile): it fails with ``worker_preflight_failed`` too.

        First of all, before any Job, the gateway checks the dataset folders the session stages
        (``_check_data``), so a folder that is not there fails the session with
        ``worker_preflight_failed`` without a worker check, a container, a VLM check or a download."""
        job = record["job"]
        plan_id, project_id = job["plan_id"], execution_project_id(job["revision"], self.stage)
        self._check_data(job, project_id)
        self._save(job_id, {**record, "opening": OPENING_WORKER})
        try:
            site = self._budget_site(self._bound(job_id, project_id))
            checked = site.preflight(plan_id, project_id)
            self._save(job_id, {**self._load(job_id), "preflight": checked, "opening": OPENING_CONTAINERS})
            opened = site.open(plan_id, project_id)
            endpoint = self.vlm_endpoint(job)
            if endpoint is not None:
                self._save(job_id, {**self._load(job_id), "opening": OPENING_VLM})
                opened.check_vlm(plan_id, project_id, endpoint)
        finally:
            record = self._load(job_id)
            record.pop("opening", None)
            self._save(job_id, record)
        return record

    def _check_data(self, job: Mapping[str, Any], project_id: str) -> None:
        """Raise ``worker_preflight_failed`` when a dataset folder the session stages (``staged_data``)
        cannot be read on the gateway's machine (``feasibility.dataset_folder_issues``): the
        message names each role, its folder and the cause. The plan resumes like one any other check
        failed, once the folder is there. Staging's own checks stay the last ones."""
        issues = dataset_folder_issues(self.staged_data(job))
        if not issues:
            return
        plan_id = job["plan_id"]
        count = "1 dataset folder" if len(issues) == 1 else f"{len(issues)} dataset folders"
        message = "\n".join(
            [
                f"Plan {plan_id}'s data failed the preflight check, so its gear cannot run ({count}):",
                *(f"- {issue['message']}" for issue in issues),
                "Nothing ran. Put the dataset there and resume the plan, or ask for a new plan with the"
                " right folder.",
            ]
        )
        failed = {"/".join(issue["path"]): issue["message"] for issue in issues}
        log_event(_LOGGER, "gear.preflight", plan_id=plan_id, project_id=project_id, failed=sorted(failed))
        raise ProviderError(
            PREFLIGHT_FAILED,
            message,
            {
                "plan_id": plan_id,
                "project_id": project_id,
                "failed": failed,
                "codes": {"/".join(issue["path"]): str(issue["code"]) for issue in issues},
            },
        )

    def _bound(self, job_id: str, project_id: str) -> dict[str, Any]:
        """The session's job with the worker it runs on (``WORKER``) when the compute drives several
        (``routes``), saved: the worker a preflight check passed on, once one did (the session's
        Projects and Jobs are there, so it stays, waiting for that worker when it is gone), else the
        first registered with a GPU of the plan's type (``GearSite.choose_worker``, chosen afresh at each
        start until a check passes). A choice gives the job the GPUs it runs on there and its allowance
        (``_on_worker_gpus``)."""
        record = self._load(job_id)
        job = record["job"]
        if not routes(self._site.compute):
            return job
        worker = _worker_of(record, checked=True)
        if worker is None:
            named = None if job.get(DEVICES_FROM_COUNT) else job.get("gpu_devices")
            chosen = self._site.choose_worker(
                job["plan_id"], project_id, job.get("gpu_type"), named, job.get("gpu_count")
            )
            job = _on_worker_gpus(job, chosen, named)
            worker = chosen.worker_id
            log_event(
                _LOGGER,
                "gear.worker_chosen",
                gear=self.part,
                job_id=job_id,
                worker_id=worker,
                gpu_type=job.get("gpu_type"),
                gpus=list(gpu_types(chosen)),
                gpu_devices=job.get("gpu_devices") or "all",
            )
        if job.get(WORKER) != worker or job != record["job"]:
            job = {**job, WORKER: worker}
            self._save(job_id, {**record, "job": job})
        return job

    def _on_worker(self, record: Mapping[str, Any]) -> GearSite:
        """The site on the worker a session runs on (``_worker_of``) when the compute drives several
        (``routes``); the site itself otherwise."""
        worker = _worker_of(record)
        if worker is None or not routes(self._site.compute):
            return self._site
        return replace(self._site, compute=self._site.compute.for_worker(worker))

    def _release(self, record: Mapping[str, Any]) -> None:
        """Close or stop the session's plan resources on its worker (``GearSite.release``); none for a
        session that chose no worker of several (it opened nothing)."""
        if routes(self._site.compute) and _worker_of(record) is None:
            return
        self._on_worker(record).release(record["job"]["plan_id"], record["state"])

    def _run_recovering(
        self, job_id: str, bound: BoundRunner, spec: Mapping[str, Any], retry_code: str | None = None
    ) -> dict[str, Any]:
        """The session's run (``run_id``) advanced, continuing a run that its host or its worker interrupted by itself: a step the
        gateway stopped while it ran (``UNCERTAIN``) re-attaches its Job in the same attempt; a step
        whose Job was lost with its worker (``RETRYABLE_JOB_CODES``) runs as a new attempt, at most
        ``MAX_STEP_RECOVERIES`` attempts; with ``retry_code`` (its plan was resumed after a step failed
        with that code: ``_resume``), that step runs as a new attempt, once. Any other failure stays the
        run's (re-raised)."""
        job = self._load(job_id)["job"]
        for _ in range(MAX_RUN_RECOVERIES):
            try:
                return bound.runner.resume(self.run_id(job, bound, spec))
            except (RecoveryRequired, KhaiError):
                run_id = self.run_id(job, bound, spec)
                recovered = self._recover(job_id, bound.runner, run_id, retry_code)
                retry_code = None  # a step that fails so again fails the session again
                if not recovered:
                    raise
        return bound.runner.resume(self.run_id(job, bound, spec))

    def record(self, job_id: str) -> dict[str, Any] | None:
        """The session's saved record (its job, state and, once its data is staged, its run ``spec``), or
        None for a job without a session."""
        return self._load(job_id)

    def _recover(self, job_id: str, runner: Runner, run_id: str, retry_code: str | None = None) -> bool:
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
            elif (
                state["status"] == StepState.FAILED
                and retry_code is not None
                and _failed_with(detail, retry_code)
            ):
                runner.retry_step(run_id, step)
                recovered.append(f"{step}: attempt {state['attempt'] + 1} after {retry_code}")
        if recovered:
            log_event(
                _LOGGER, "gear.run_recovered", gear=self.part, job_id=job_id, run_id=run_id, steps=recovered
            )
        return bool(recovered)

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

    def finished(self, record: dict[str, Any], bound: BoundRunner, run: Mapping[str, Any]) -> dict[str, Any]:
        """The session record once its run ended: succeeded with the gear's ``result``, or failed."""
        raise NotImplementedError

    def stopped(self, record: dict[str, Any], bound: BoundRunner, run: Mapping[str, Any]) -> dict[str, Any]:
        """The session record once its run was cancelled (its plan's budget ran out, or it was stopped):
        cancelled with the run's reason. A gear whose completed steps are worth keeping adds them as its
        ``result`` (the Data Gear's best checkpoint so far), which ``stopped_result`` reads."""
        return {**record, "state": SessionState.CANCELLED, "error": run.get("reason")}

    def staged(
        self,
        job: Mapping[str, Any],
        bound: BoundRunner,
        providers: WorkspaceProviders,
        control: "SessionCancel",
    ) -> tuple[StagingContext, dict[str, Any], dict[str, Any], dict[str, str]]:
        """The request's data staged (snapshots by role) and checked (disjoint roles): the staging
        context, the dataset references, their profiles and the ``if_present`` roles skipped as not
        there; ``dataset`` when a role cannot be staged.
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
        site = self._budget_site(job)
        services = DatasetOperations(site.client(providers), scope, control)
        staging = StagingContext(
            context, services, bound.runner.artifacts, site.gpus, pinned=site.gpu_devices is not None
        )
        datasets, issues, skipped = stage_datasets(staging, self.staged_data(job), host.binding.format)
        for role, location in skipped.items():
            log_event(
                _LOGGER, "gear.dataset_skipped", gear=self.part, job_id=job.get("plan_id"),
                role=role, uri=location,
            )
        snapshots, found = check_datasets(staging, datasets) if not issues else ({}, [])
        issues += found
        if issues:
            fail(ErrorCode.DATASET, "; ".join(issue["message"] for issue in issues))
        return staging, datasets, snapshots, skipped

    def _runner(
        self, job: Mapping[str, Any], spec: Mapping[str, Any] | None = None
    ) -> tuple[BoundRunner, WorkspaceProviders]:
        """A runner of the session's revision with the teacher bound (its configuration overridden by
        the request's ``config``, and run on all the plan's GPUs when it names them: ``pin_gpus``), its
        steps and Jobs resolving their decision values from the CV defaults with the run's methods (the
        staged ``spec``'s, else the job's) on top.
        """
        context = self._site.context
        host = context.host(job["binding"])
        model = host.binding
        registry = default_registry(context.models)
        pack = None if model.pack == model.model else model.pack
        config = merged(model.config, job["config"])
        count = len(job["gpu_devices"]) if job.get("gpu_devices") else job.get("gpu_count")
        if count:
            config = pin_gpus(config, count)
        binding = register_model(
            registry, BindingRequest(model.model, pack, config, timeout_seconds=model.timeout_seconds)
        )
        providers = self._site.providers
        methods = (spec or {}).get("methods") or job.get("methods") or {}
        defaults = with_methods(context.defaults, methods)
        client = self._budget_site(job).client(providers, defaults)
        operations = RevisionOperations(client, job["plan_id"], job["revision"], self.stage)
        runner = Runner(registry, providers, RunnerOptions(defaults=defaults, operations=operations))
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


def pin_vlm(context: CvContext, methods: dict[str, Any]) -> Mapping[str, Any]:
    """Astra's VLM endpoint (the gateway's, else the CV defaults'), pinned into ``methods`` (changed in
    place) when their gap analysis runs Astra: the worker's route and its credential reference then stay
    the same across gateway restarts."""
    gap = with_methods(context.defaults, methods)["methods"]["gap_analysis"]
    astra = context.vlm_endpoint or gap[Method.ASTRA_ATTRIBUTE]
    if gap["default"] == Method.ASTRA_ATTRIBUTE:
        params = methods.get("gap_analysis", {}).get("params", {})
        methods["gap_analysis"] = {
            "name": Method.ASTRA_ATTRIBUTE.value,
            "params": {**params, **{key: astra[key] for key in ENDPOINT_PARAMS}},
        }
    return astra


def method_endpoints(params: Mapping[str, Any]) -> list[tuple[str | None, Mapping[str, Any]]]:
    """Every endpoint a method's params name, as ``(param name, endpoint)``: the params themselves when
    they name a ``base_url`` or ``api_key_env`` (name None, as Astra's VLM), and each param that is an
    endpoint object (as the synthetic method's ``generator``, ``verifier`` and ``vlm``)."""
    found: list[tuple[str | None, Mapping[str, Any]]] = []
    if "base_url" in params or "api_key_env" in params:
        found.append((None, params))
    for name, value in params.items():
        if isinstance(value, Mapping) and ("base_url" in value or "api_key_env" in value):
            found.append((name, value))
    return found


def pin_sdg(context: CvContext, methods: dict[str, Any]) -> None:
    """The synthetic method's services pinned into ``methods`` (changed in place) when it runs
    ``zimage_t2i_v2``: the generator and verifier of the gateway's SDG profile (``/model sdg``; left
    out while it has none) and, for the follow-up checks, the DEFT profile's VLM. Endpoints already
    pinned are kept, as Astra's: a plan's Jobs call the services it started with."""
    synthetic = methods.get(Module.SYNTHETIC.value)
    if not isinstance(synthetic, Mapping) or synthetic.get("name") != Method.ZIMAGE_T2I_V2:
        return
    params = dict(synthetic.get("params") or {})
    for name, endpoint in (context.sdg_endpoint or {}).items():
        params.setdefault(name, dict(endpoint))
    if context.vlm_endpoint:
        params.setdefault("vlm", {key: context.vlm_endpoint[key] for key in ENDPOINT_PARAMS})
    methods[Module.SYNTHETIC.value] = {**synthetic, "params": params}


def astra_endpoint(defaults: Mapping[str, Any], methods: Mapping[str, Any]) -> Mapping[str, str] | None:
    """The VLM endpoint a session checks from inside its containers (``GearSite.check_vlm``) when
    ``methods``' gap analysis runs Astra with its VLM checks (``verify``); None otherwise."""
    gap = with_methods(defaults, methods)["methods"]["gap_analysis"]
    if gap["default"] != Method.ASTRA_ATTRIBUTE:
        return None
    params = gap[Method.ASTRA_ATTRIBUTE.value]
    if params.get("verify") is False or not all(params.get(key) for key in ("model", "base_url")):
        return None
    return {key: str(params.get(key) or "") for key in ENDPOINT_PARAMS}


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
