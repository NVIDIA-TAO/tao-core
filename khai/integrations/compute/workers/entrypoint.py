# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Target-side Project container and Job executor; no CV implementation is imported."""

import asyncio
import logging
import math
import os
import re
import shutil
import stat
import threading
import time
from collections.abc import Awaitable, Callable, Coroutine, Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar
from uuid import uuid4

from khai.core.contracts.artifacts import ArtifactRef
from khai.core.contracts.compute_projects import (
    ProjectHandle,
    ProjectKey,
    ProjectSnapshot,
    ProjectSpec,
    ProjectState,
    project_key,
)
from khai.core.contracts.images import MAX_IMAGE_ERROR_CHARS, ImageState, PullState, is_image
from khai.core.contracts.jobs import (
    BindMount,
    ContainerSpec,
    JobAdmission,
    JobAdmissionState,
    JobHandle,
    JobKey,
    JobLogs,
    JobResult,
    JobSnapshot,
    JobSpec,
    JobState,
    ObjectLinks,
    ObjectTransfer,
    job_handle,
)
from khai.core.contracts.sandboxes import CodeResult, CodeRun, FilePart
from khai.core.contracts.scope import AccessScope
from khai.core.contracts.workers import (
    MAX_MOUNT_TOKEN_CHARS,
    MAX_PROGRESS_CHARS,
    MAX_READINESS_ERROR_CHARS,
    MOUNT_CHECK_FILE,
    READINESS_GPU,
    READINESS_GPU_FREE,
    READINESS_IMAGE,
)
from khai.core.errors import (
    CapabilityError,
    ConflictError,
    ErrorCategory,
    ErrorInfo,
    KhaiError,
    NotFoundError,
    ProviderError,
    ValidationError,
)
from khai.core.telemetry import TelemetryRecorder
from khai.integrations.compute.delivery import error_from_info
from khai.integrations.compute.journal import JobEntry, JobJournal, SubmissionState, utc_now
from khai.integrations.compute.object_url_messages import CredentialReply, CredentialRequest
from khai.integrations.compute.projects import (
    ContainerExitEvidence,
    ProjectEntry,
    ProjectJournal,
    project_identity,
)
from khai.integrations.compute.telemetry import (
    identities,
    job_state,
    observed,
    project_profile,
    project_state,
)
from khai.integrations.compute.workers.accounting import WorkerAccounting
from khai.integrations.compute.workers.gpu_reservations import (
    check_gpu_reservations,
    validate_gpu_inventory,
)
from khai.integrations.compute.workers.policy import LaunchPolicy
from khai.integrations.compute.workers.runtime import ContainerObservation, ContainerRuntime
from khai.integrations.compute.workers.settings import (
    DEFAULT_FINISHED_PLAN_RETENTION_SECONDS,
    MAX_FINISHED_PLAN_RETENTION_SECONDS,
    MIN_FINISHED_PLAN_RETENTION_SECONDS,
)
from khai.integrations.telemetry import resources as system_state

if TYPE_CHECKING:
    from khai.integrations.compute.workers.sandboxes import WorkerSandboxes
    from khai.integrations.compute.workers.transfers import WorkerTransfers
    from khai.integrations.telemetry.resource_monitoring import ResourceMonitoring

_LOGGER = logging.getLogger(__name__)
# Worker state is shared with its group so any member who re-runs setup can run the
# service; setgid keeps journals in that group whoever creates them.
STATE_DIRECTORY_MODE = 0o2770
STATE_FILE_MODE = 0o660
# How often a Job's task checks whether its ended container operation has exited.
_OPERATION_EXIT_POLL_SECONDS = 0.5
# Bound the idle gap before a disposable Job or after it finishes if its gateway disappears.
_SANDBOX_IDLE_SECONDS = 120
_RESOURCE_HOOK_TIMEOUT_SECONDS = 10.0
_RESOURCE_FINISH_RETRY_SECONDS = 1.0
_PULL_ANSWER_SECONDS = 2.0  # how long a question about an image waits for a pull that ends soon
_PULL_RESULT_SECONDS = 30.0  # how long the end of a pull is known to callers that ask again
_MAX_IMAGE_PULLS = 8  # at the same time; Docker itself fetches three layers at once
# Asks the host for the value of one credential of a Job (``WorkerConnection.resolve_credential``).
CredentialResolver = Callable[[CredentialRequest], Awaitable[CredentialReply]]


@dataclass
class _ImagePull:
    """A pull of an image. ``until``: when its result is forgotten; None while it runs."""

    task: "asyncio.Task[ImageState]"
    until: float | None = None


def _shared_with_this_account(details: os.stat_result) -> bool:
    """Whether this account may write the entry and no one outside its owner and group can.

    The standard-library-only installer applies the same rule to the target root.
    """
    if details.st_mode & stat.S_IWOTH:
        return False
    if details.st_uid == os.getuid():
        return True
    in_group = details.st_gid in {os.getegid(), *os.getgroups()}
    return in_group and bool(details.st_mode & stat.S_IWGRP)


# A Job's output, written to this service's log (``ExecutionWorker.forward_output``): what
# ``journalctl -u khai-worker`` shows of the operations, next to the Jobs' states.
JOB_OUTPUT = logging.getLogger(f"{__name__}.job_output")
MAX_OUTPUT_LINE_CHARS = 2000  # a longer line is cut
MAX_OUTPUT_LINES_PER_MINUTE = 1200  # per Job; the lines past it are only counted, so a chatty Job
# cannot crowd the worker's own records out of the journal (journald rate-limits the service)
MAX_PENDING_OUTPUT_BYTES = 64 * 1024  # an unended line kept beyond this keeps its end only
OUTPUT_MASK = "[masked]"
_TERMINAL_CODES = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b[()][0-9A-Za-z]")


def _masked(stream: Iterable[bytes], secrets: Iterable[str]) -> Iterator[bytes]:
    """``stream`` with each of the ``secrets`` in it replaced by ``OUTPUT_MASK``. The end of a chunk that may
    be the beginning of a secret waits for the next chunk."""
    values = sorted({value.encode() for value in secrets if value}, key=len, reverse=True)
    pending = b""
    for chunk in stream:
        text = pending + chunk
        for value in values:
            text = text.replace(value, OUTPUT_MASK.encode())
        starts = (size for value in values for size in range(1, len(value)) if text.endswith(value[:size]))
        shown = len(text) - max(starts, default=0)
        pending = text[shown:]
        if shown:
            yield text[:shown]
    if pending:
        yield pending


def _forwarded(handle: JobHandle, stream: Iterable[bytes]) -> Iterator[bytes]:
    """``stream``'s chunks, unchanged, each line of them written to ``JOB_OUTPUT`` on the way (see
    ``ExecutionWorker``): ``Job <plan>/<project>/<run>/<job> output: <line>``; the lines past
    ``MAX_OUTPUT_LINES_PER_MINUTE`` are counted and their number logged."""
    execution = handle.key.execution
    ids = (execution.plan_id, execution.project_id, execution.run_id, execution.job_id)
    name = "/".join(str(part or "-") for part in ids)
    pending, window, sent, left_out = b"", time.monotonic(), 0, 0

    def report_left_out() -> None:
        if left_out:
            JOB_OUTPUT.warning(
                "Job %s output: %d lines left out of this log (more than %d a minute);"
                " the Job's logs keep them",
                name,
                left_out,
                MAX_OUTPUT_LINES_PER_MINUTE,
            )

    def write(raw: bytes) -> None:
        nonlocal window, sent, left_out
        text = raw.decode("utf-8", "replace").rstrip("\r").rsplit("\r", 1)[-1]
        text = _TERMINAL_CODES.sub("", text).rstrip()
        if not text:
            return
        now = time.monotonic()
        if now - window >= 60:
            report_left_out()
            window, sent, left_out = now, 0, 0
        if sent >= MAX_OUTPUT_LINES_PER_MINUTE:
            left_out += 1
            return
        sent += 1
        JOB_OUTPUT.info("Job %s output: %s", name, text[:MAX_OUTPUT_LINE_CHARS])

    try:
        for chunk in stream:
            yield chunk
            *lines, pending = (pending + chunk).split(b"\n")
            for line in lines:
                write(line)
            if len(pending) > MAX_PENDING_OUTPUT_BYTES:
                pending = pending.rsplit(b"\r", 1)[-1][-MAX_PENDING_OUTPUT_BYTES:]
    finally:
        write(pending)
        report_left_out()


# States an operator should look at: the outcome failed or is no longer known.
_ATTENTION_PROJECT_STATES = frozenset({ProjectState.FAILED, ProjectState.UNKNOWN})
_ATTENTION_JOB_STATES = frozenset({JobState.FAILED, JobState.UNKNOWN})
# Docker container IDs are logged in their usual short form.
_SHORT_CONTAINER_ID = 12


def _log_project_change(snapshot: ProjectSnapshot, previous: ProjectState) -> None:
    """Record a Project state change by identifiers and codes only."""
    key = snapshot.handle.key
    _LOGGER.log(
        logging.WARNING if snapshot.state in _ATTENTION_PROJECT_STATES else logging.INFO,
        "Project %s/%s: %s -> %s (container=%s stop_reason=%s error=%s)",
        key.plan_id,
        key.project_id,
        previous.value,
        snapshot.state.value,
        (snapshot.container_id or "-")[:_SHORT_CONTAINER_ID],
        snapshot.stop_reason or "-",
        snapshot.error.code if snapshot.error else "-",
    )


def _log_job_change(snapshot: JobSnapshot, previous: JobState) -> None:
    """Record a Job state change by identifiers, exit code and error code only."""
    execution = snapshot.handle.key.execution
    _LOGGER.log(
        logging.WARNING if snapshot.state in _ATTENTION_JOB_STATES else logging.INFO,
        "Job %s/%s/%s/%s: %s -> %s (exit_code=%s error=%s)",
        execution.plan_id,
        execution.project_id,
        execution.run_id,
        execution.job_id,
        previous.value,
        snapshot.state.value,
        "-" if snapshot.exit_code is None else snapshot.exit_code,
        snapshot.error.code if snapshot.error else "-",
    )


def _error(code: str, message: str, *, retryable: bool = False, details: dict | None = None) -> ErrorInfo:
    return ErrorInfo(
        code=code,
        message=message,
        category=ErrorCategory.PROVIDER,
        retryable=retryable,
        details=details or {},
    )


def _mount_token(path: Path) -> str:
    """The text of a mount check file, a regular file opened without following a symlink or waiting on
    a FIFO: ``mount_token_missing`` when there is none, ``mount_token_unreadable`` when it cannot be
    read as a token."""
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        raise ValidationError("mount_token_missing", "The mount source holds no mount check file") from None
    except OSError:
        raise ValidationError("mount_token_unreadable", "The mount check file cannot be read") from None
    try:
        with os.fdopen(descriptor, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise OSError("not a regular file")
            text = stream.read(MAX_MOUNT_TOKEN_CHARS + 1).decode("ascii")
    except (OSError, UnicodeError):
        text = None
    if text is None or len(text) > MAX_MOUNT_TOKEN_CHARS or "\x00" in text:
        raise ValidationError("mount_token_unreadable", "The mount check file holds no token")
    return text


def _may_share_a_gpu(first: tuple[str, ...], second: tuple[str, ...]) -> bool:
    """Whether two requests for GPUs can name the same one. ``all`` is every GPU, and an index and a UUID
    may be the same GPU, so only two lists of the same kind without a common entry are surely apart."""
    if not first or not second:
        return False
    if ("all",) in (first, second) or set(first) & set(second):
        return True
    return any(a.isdigit() != b.isdigit() for a in first for b in second)


def _engine_unavailable(error: KhaiError) -> bool:
    """Recognize engine uncertainty without hiding durable-state or validation faults."""
    return isinstance(error, ProviderError) and error.code in {
        "docker_transport_error",
        "docker_outcome_unknown",
        "docker_unavailable",
        "docker_cleanup_pending",
        "openshell_unavailable",
        "openshell_outcome_unknown",
        "openshell_cleanup_pending",
        "project_cleanup_pending",
        "container_logs_unavailable",
    }


_P = ParamSpec("_P")
_T = TypeVar("_T")


async def _settle(operation: Coroutine[Any, Any, _T]) -> _T:
    """Finish accepted effects and persistence before propagating caller cancellation.

    Cancelling an asyncio waiter cannot cancel a running engine/SQLite thread.
    Keep its owning operation and lifecycle lock alive until the bounded calls
    finish, so another command cannot stop a container before a late start.
    """
    task = asyncio.create_task(operation)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not task.cancelled():
            task.exception()  # Retrieve failures even when the caller has departed.
        raise


def _accepted(operation: Callable[_P, Coroutine[Any, Any, _T]]) -> Callable[_P, Coroutine[Any, Any, _T]]:
    @wraps(operation)
    async def wrapped(*args: _P.args, **kwargs: _P.kwargs) -> _T:
        return await _settle(operation(*args, **kwargs))

    return wrapped


class ExecutionWorker:
    """Reuse one explicit container for all of a Project's Runs and Jobs.

    One Job executes at a time in a Project container. Closing an idle Project
    or cancelling the Project stops its container; a Job never restarts/stops
    it. Cancelling one Job only asks its operation to end, with the file that the
    operation looks for (``ContainerSpec.cancel_file``). WorkerService exposes
    these methods through the configured local or remote worker channel.

    A Job runs up to three phases in order: its pre transfers, its container
    operation, then its post transfers, each phase only after the previous one
    succeeded. Transfers run through ``transfers`` in this service, outside the
    container, but within the Project's lifecycle: the Job is the Project's one
    active Job throughout and stops with the Project. Transfers are never resumed
    or started after a worker restart: a Job interrupted in a transfer phase, or
    whose container operation ends after a restart with post transfers pending,
    becomes UNKNOWN. One without a container operation has FAILED instead: its
    transfers can be made again, and its Project takes further Jobs.

    A container operation with credentials (``ContainerSpec.credentials``) gets their values from
    ``credentials``, which asks the host for each when the operation starts (bound to
    ``WorkerConnection.resolve_credential`` once the connection exists). The values go only into
    that operation's ``docker exec`` environment, never into a journal or a log; a refused or
    unanswered one fails the Job before its operation starts. A worker without ``credentials``
    refuses such Jobs (``credentials_unsupported``).

    A Project with ``exclusive_gpus`` is alone on its GPUs. It is refused while another active Project
    of this worker may use one of them (``worker_gpu_busy``) or a program this worker did not start
    holds memory there (``gpu_in_use``), and other Projects are refused those GPUs until it ends.

    A Project can have a sandbox beside its container, in which ``sandboxes`` runs the scripts of an agent
    with the image, the files and the GPUs of the container. That it may exist is saved before it is made,
    and such a Project ends only when its sandbox is gone. A worker without ``sandboxes`` makes none
    (``sandboxes_unsupported``).

    A container operation's output (its stdout and stderr) is kept with its Job, bounded (``logs``) and
    with the operation's credential values masked (``_masked``). With ``forward_output`` it is also
    written to this service's log line by line (``JOB_OUTPUT``, ``_forwarded``), so ``journalctl -u
    khai-worker`` shows it next to the Job's states: each line after the Job's ids, as a terminal would
    show it (a line a progress bar redrew, its last state; no colour codes), cut at
    ``MAX_OUTPUT_LINE_CHARS``, at most ``MAX_OUTPUT_LINES_PER_MINUTE`` a minute per Job (the rest counted).
    """

    def __init__(
        self,
        *,
        scope: AccessScope,
        target_id: str,
        state_dir: Path,
        runtime: ContainerRuntime,
        launch_policy: LaunchPolicy,
        max_active_projects: int = 100,
        stop_timeout_seconds: int = 10,
        host_disconnect_timeout_seconds: float = 900,
        clock: Callable[[], float] = time.time,
        transfers: "WorkerTransfers | None" = None,
        telemetry: TelemetryRecorder | None = None,
        resource_monitor: "ResourceMonitoring | None" = None,
        credentials: CredentialResolver | None = None,
        forward_output: bool = True,
        finished_plan_retention_seconds: float = DEFAULT_FINISHED_PLAN_RETENTION_SECONDS,
        sandboxes: "WorkerSandboxes | None" = None,
    ) -> None:
        if not isinstance(scope, AccessScope) or not isinstance(target_id, str) or not target_id.strip():
            raise ValidationError("invalid_worker_identity", "Worker scope and target are required")
        if not isinstance(launch_policy, LaunchPolicy):
            raise ValidationError("invalid_launch_policy", "An explicit worker launch policy is required")
        if type(max_active_projects) is not int or max_active_projects < 1:
            raise ValidationError("invalid_project_capacity", "Worker Project capacity must be positive")
        if type(stop_timeout_seconds) is not int or not 1 <= stop_timeout_seconds <= 300:
            raise ValidationError("invalid_stop_timeout", "Project stop timeout must be 1..300 seconds")
        if (
            type(host_disconnect_timeout_seconds) not in (int, float)
            or not math.isfinite(host_disconnect_timeout_seconds)
            or host_disconnect_timeout_seconds <= 0
            or not callable(clock)
        ):
            raise ValidationError(
                "invalid_worker_safeguard", "A finite positive host timeout and clock are required"
            )
        if not hasattr(os, "getuid"):
            raise CapabilityError("unsupported_execution_worker", "Execution worker requires a Unix target")
        if type(forward_output) is not bool:
            raise ValidationError("invalid_worker_configuration", "forward_output must be true or false")
        if (
            type(finished_plan_retention_seconds) not in (int, float)
            or not math.isfinite(finished_plan_retention_seconds)
            or not MIN_FINISHED_PLAN_RETENTION_SECONDS
            <= finished_plan_retention_seconds
            <= MAX_FINISHED_PLAN_RETENTION_SECONDS
        ):
            raise ValidationError(
                "invalid_journal_retention", "Finished plans must be kept from one hour to ten years"
            )
        self.finished_plan_retention_seconds = float(finished_plan_retention_seconds)
        self.forward_output = forward_output
        self.scope, self.target_id = scope, target_id
        try:
            self.state_dir = Path(state_dir)
        except TypeError:
            raise ValidationError(
                "invalid_worker_directory", "Worker state requires an explicit directory"
            ) from None
        if not self.state_dir.is_absolute() or "\x00" in str(self.state_dir):
            raise ValidationError("invalid_worker_directory", "Worker state requires an absolute directory")
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True, mode=STATE_DIRECTORY_MODE)
            details = self.state_dir.lstat()
        except OSError:
            raise ProviderError(
                "worker_directory_unavailable", "Cannot prepare worker state directory"
            ) from None
        if not stat.S_ISDIR(details.st_mode) or not _shared_with_this_account(details):
            raise ValidationError(
                "unsafe_worker_directory", "Worker state must be writable only by its owner and group"
            )
        if details.st_uid == os.getuid():
            os.chmod(self.state_dir, STATE_DIRECTORY_MODE)
        journals = {
            name: (self.state_dir / name).exists()
            for name in ("jobs.sqlite", "projects.sqlite", "accounting.sqlite")
        }
        if any(journals.values()) and not (journals["jobs.sqlite"] and journals["projects.sqlite"]):
            # Missing identity metadata cannot safely authorize container adoption
            # or cleanup. Preserve surviving files for explicit operator recovery.
            raise ProviderError(
                "worker_state_incomplete", "Restore missing worker identity journals before startup"
            )
        self.journal = JobJournal(self.state_dir / "jobs.sqlite")
        self.projects = ProjectJournal(self.state_dir / "projects.sqlite")
        self._accounting_error: KhaiError | None = None
        try:
            self.accounting = WorkerAccounting(
                self.state_dir / "accounting.sqlite",
                existing_history=not (self.journal.empty() and self.projects.empty()),
            )
        except KhaiError as error:
            # Preserve valid Project/Job journals so startup can stop their owned
            # containers, even when timing evidence is unavailable.
            self.accounting = None
            self._accounting_error = error
        self._share_state_files()
        self.clock = clock
        self.host_disconnect_timeout_seconds = host_disconnect_timeout_seconds
        self._preparing: dict[str, asyncio.Task] = {}
        self._pull_threads: dict[str, threading.Thread] = {}
        self._pull_io_lock = threading.Lock()
        self._live_pulls = 0
        self._image_pulls: dict[str, _ImagePull] = {}  # by the name that was asked for
        self._close_runtime_after_pulls = False
        self._deferred_close_failed = False
        self.telemetry = telemetry
        self.resource_monitor = resource_monitor
        self._resource_failures: set[str] = set()
        self._pending_resource_finishes: set[str] = set()
        self._resource_finish_retry: asyncio.Task | None = None
        self.runtime = runtime
        self._requires_confirmed_removal = getattr(runtime, "requires_confirmed_removal", False) is True
        self._target_worker = getattr(runtime, "target_worker", False) is True
        self._target_images = getattr(runtime, "target_images", ())
        if (
            not isinstance(self._target_images, tuple)
            or getattr(launch_policy, "target_images", ()) != self._target_images
            or (self._target_images and (self._target_worker or not self._requires_confirmed_removal))
        ):
            raise ValidationError("invalid_target_profile", "Runtime and launch policy must agree on targets")
        self._gpu_devices = (
            getattr(runtime, "gpu_devices", None) if self._requires_confirmed_removal else None
        )
        if self._target_worker and not isinstance(self._gpu_devices, Mapping):
            raise ValidationError("invalid_gpu_inventory", "Target workers require a bound inventory")
        if getattr(launch_policy, "gpu_devices", self._gpu_devices) != self._gpu_devices:
            raise ValidationError("invalid_gpu_inventory", "GPU runtime and launch policy must agree")
        if self._gpu_devices is not None:
            if self._gpu_devices or not self._target_worker:
                validate_gpu_inventory(self._gpu_devices)
            self._gpu_devices = dict(self._gpu_devices)
        self._idle_since: dict[str, float] = {}
        self.launch_policy = launch_policy
        self.transfers = transfers
        self.sandboxes = sandboxes
        self._sandboxes_unknown: set[str] = set()  # Projects whose sandbox this worker cannot look for
        self.credentials = credentials
        self.max_active_projects = max_active_projects
        self.stop_timeout_seconds = stop_timeout_seconds
        self._lock = asyncio.Lock()
        self._contact_lock = asyncio.Lock()
        self._guard = None
        self._tasks: dict[str, asyncio.Task] = {}
        # Jobs whose task runs a transfer phase now; a Project stop cancels that task.
        self._transferring: set[str] = set()
        # Jobs whose container operation exited 0 while their task goes on to post transfers.
        self._succeeded_operations: set[str] = set()
        self._streams: dict[str, Iterator[bytes]] = {}
        self._closing = False
        self._failed_tasks: set[str] = set()
        # Ended Projects whose container is not removed yet, by request digest; each safety pass retries.
        self._cleanup_pending: dict[str, ProjectHandle] = {}
        self._host_contact_lost = False
        self._operation_started: dict[str, float] = {}
        self._timing_emitted: set[str] = set()
        self._timing_pending: dict[str, tuple[float, str, bool]] = {}
        self._admitted_at: dict[str, float] = {}

    async def _resource_observe(self, method: str, *arguments: Any) -> bool:
        """Keep bounded diagnostics independent of control-state and stop guarantees.

        A slow or broken collector cannot disable the watchdog. Log only the hook
        name, once per worker lifecycle; no probe or persistence exception payload.
        Caller cancellation remains cancellation, not a successful observation.
        """
        if self.resource_monitor is None:
            return True
        try:
            result = await asyncio.wait_for(
                getattr(self.resource_monitor, method)(*arguments), timeout=_RESOURCE_HOOK_TIMEOUT_SECONDS
            )
            return result is not False
        except Exception:
            if method not in self._resource_failures:
                self._resource_failures.add(method)
                _LOGGER.warning("Worker resource monitoring unavailable during %s", method)
            return False

    async def _finish_resource_project(self, identity: str) -> None:
        """Retry an unconfirmed diagnostic finish without repeating physical cleanup."""
        if self.resource_monitor is None:
            return
        self._pending_resource_finishes.add(identity)
        try:
            if await self._resource_observe("project_finished", identity):
                self._pending_resource_finishes.discard(identity)
        finally:
            # Caller cancellation still propagates, but cannot strand a retained
            # diagnostic membership after physical cleanup already completed.
            if self._pending_resource_finishes and not self._closing and self._resource_finish_retry is None:
                self._resource_finish_retry = asyncio.create_task(self._retry_resource_finishes())

    async def _retry_resource_finishes(self) -> None:
        """Bounded, cancellable diagnostic retries never acquire the lifecycle lock."""
        delay = _RESOURCE_FINISH_RETRY_SECONDS
        try:
            while self._pending_resource_finishes and not self._closing:
                await asyncio.sleep(delay)
                for identity in tuple(self._pending_resource_finishes):
                    if self._closing:
                        return
                    if await self._resource_observe("project_finished", identity):
                        self._pending_resource_finishes.discard(identity)
                delay = min(delay * 2, 30.0)
        finally:
            self._resource_finish_retry = None

    def _share_state_files(self) -> None:
        """Let the state directory's group write the journals this account owns.

        SQLite creates databases group-read-only (0644 before the umask), and its
        journal and WAL files copy the database's mode.
        """
        try:
            for path in self.state_dir.iterdir():
                details = path.lstat()
                if stat.S_ISREG(details.st_mode) and details.st_uid == os.getuid():
                    os.chmod(path, STATE_FILE_MODE)
        except OSError:
            raise ProviderError(
                "worker_directory_unavailable", "Cannot share worker state with its group"
            ) from None

    @_accepted
    async def start(self) -> None:
        """Acquire exclusive ownership of this worker state and reconcile interrupted Jobs."""
        async with self._lock:
            try:
                await self._start()
            except BaseException:
                if self._guard is not None:
                    self._guard.close()
                    self._guard = None
                raise

    async def _start(self) -> None:
        import fcntl

        if self._closing:
            raise ProviderError("worker_unavailable", "A closed worker cannot be restarted")
        if self._guard is not None:
            return
        guard = (self.state_dir / "worker.lock").open("a+b")
        try:
            fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            guard.close()
            raise ConflictError("worker_already_running", "Another service owns this worker state") from error
        self._guard = guard
        if self.sandboxes is not None:
            self.sandboxes.start()
        try:
            for project in await asyncio.to_thread(self.projects.entries):
                self._scope(project.handle.key)
            for entry in await asyncio.to_thread(self.journal.entries):
                self._scope(entry.handle.key)
                if (
                    self.accounting is not None
                    and entry.start_requested
                    and entry.spec
                    and entry.spec.container is not None
                    and self._metered(entry.spec.container)
                ):
                    try:
                        await asyncio.to_thread(self.accounting.require_interval, entry.handle.request_digest)
                    except KhaiError as error:
                        self.accounting = None
                        self._accounting_error = error
                if not entry.snapshot.state.terminal and entry.start_requested:
                    await asyncio.to_thread(self.journal.mark_logs_incomplete, entry.handle)
        except BaseException:
            guard.close()
            self._guard = None
            raise
        # Recover the diagnostic window before any container reconciliation or
        # stop effects. Previously tracked terminal Projects stay tracked until
        # _cleanup_container confirms their remaining container is gone.
        await self._resource_observe(
            "recover",
            tuple(
                project_identity(entry.handle.key)
                for entry in await asyncio.to_thread(self.projects.entries)
                if not entry.snapshot.state.terminal
            ),
        )
        if self._accounting_error is not None:
            await self._stop_without_accounting()
        try:
            await asyncio.to_thread(self.accounting.tick, self.clock(), recover=True)
        except KhaiError as error:
            self.accounting = None
            self._accounting_error = error
            await self._stop_without_accounting()
        # Recover actual engine state before accepting new operations. Nothing is
        # re-executed merely because its acknowledgement or output was lost.
        recovery_failure = None
        for project in await asyncio.to_thread(self.projects.entries):
            try:
                if project.snapshot.state.terminal:
                    await self._cleanup_container(project)
                elif project.stop_kind:
                    await self._stop_project(project.handle, project.stop_kind)
                else:
                    await self._get_project(project.handle, recovering=True)
            except KhaiError as error:
                # Retry only recognized engine uncertainty. Persistence and
                # identity failures must not become a successfully started worker.
                if not _engine_unavailable(error) and recovery_failure is None:
                    recovery_failure = error
        try:
            await self._enforce_safeguards()
        except KhaiError as error:
            if error.code != "worker_safeguard_retryable" and recovery_failure is None:
                recovery_failure = error
        if recovery_failure is not None:
            raise recovery_failure
        projects = await asyncio.to_thread(self.projects.entries)
        jobs = await asyncio.to_thread(self.journal.entries)
        if self._requires_confirmed_removal:
            check_gpu_reservations(
                self._gpu_devices, (entry for entry in projects if not entry.snapshot.state.terminal),
                target_worker=self._target_worker, target_images=self._target_images,
            )
        # Recover the latest committed evidence if a previous process ended
        # between the control-state commit and diagnostic enqueue.
        for entry in projects:
            project_profile(self.telemetry, entry)
            project_state(self.telemetry, entry.snapshot, entry.snapshot.state)
        for entry in jobs:
            job_state(self.telemetry, entry.snapshot, entry.snapshot.state)
            if entry.start_requested and entry.snapshot.state.terminal and self.accounting is not None:
                await self._observe_execution_timing(entry.handle)
        if self.launch_policy.data_dir is not None:
            self._delete_set_aside()  # what an earlier run of this service had no time to delete
        _LOGGER.info(
            "Worker state recovered: %d active Projects, %d unfinished Jobs",
            sum(not entry.snapshot.state.terminal for entry in projects),
            sum(not entry.snapshot.state.terminal for entry in jobs),
        )

    async def _stop_without_accounting(self) -> None:
        """Fence and stop known owned containers before refusing damaged timing state."""
        _LOGGER.error(
            "Worker accounting is unavailable (error=%s); stopping every Project",
            self._accounting_error.code,
            # The traceback says which call failed; its cause is the SQLite error.
            exc_info=self._accounting_error,
        )
        # What the worker's event loop was doing when the accounting failed.
        _LOGGER.error("Worker event loop tasks at the accounting failure:\n%s", system_state.asyncio_tasks())
        entries = await asyncio.to_thread(self.projects.entries)
        for entry in entries:
            if not entry.snapshot.state.terminal:
                await asyncio.to_thread(self.projects.request_stop, entry.handle, "cancel")
                await self._project_update(
                    entry.handle,
                    ProjectState.STOP_REQUESTED,
                    stop_reason="accounting_unavailable",
                    accounting_uncertain=True,
                )
        if any([not self._sandbox_gone(entry) for entry in entries]) and self.sandboxes is not None:
            await self.sandboxes.settle()  # this service ends now, so no later look can go on
        for entry in entries:
            try:
                if not entry.snapshot.state.terminal:
                    await self._stop_project(entry.handle, "cancel")
                current = await asyncio.to_thread(self.projects.load, entry.handle)
                if current.snapshot.state.terminal:
                    await self._cleanup_container(current)
            except ProviderError:
                continue  # Durable stop intent survives for the next supervised restart.
        raise self._accounting_error

    def _scope(self, key: JobKey | ProjectKey) -> None:
        if (
            not isinstance(key, (JobKey, ProjectKey))
            or key.scope != self.scope
            or key.target_id != self.target_id
        ):
            raise ValidationError("worker_scope_mismatch", "Request does not belong to this worker binding")

    def _ready(self) -> None:
        if self._guard is None or self._closing or self._accounting_error is not None:
            raise ProviderError("worker_unavailable", "Worker service is not accepting commands")

    def _target_command(self, container: ContainerSpec) -> bool:
        """Route by the admitted profile, even when an ordinary Job uses the same image."""
        return self._requires_confirmed_removal and "openshell_target" in container.docker_options

    def _metered(self, container: ContainerSpec) -> bool:
        return self._target_command(container) or bool(container.resources.gpu_devices)

    def _disposable(self, entry: ProjectEntry) -> bool:
        """CPU sandboxes, isolated GPU scripts and targets belong to a single invocation."""
        return self._requires_confirmed_removal and (
            self._gpu_devices is None
            or self._target_worker
            or entry.spec is None
            or entry.spec.container.docker_options.get("isolated_script") is True
        )

    @staticmethod
    def _labels(handle: ProjectHandle) -> dict[str, str]:
        return {"khai.project": project_identity(handle.key), "khai.profile": handle.request_digest}

    def _owned(
        self,
        handle: ProjectHandle,
        observation: ContainerObservation,
        expected_image: str | None = None,
        expected_id: str | None = None,
    ) -> None:
        if not isinstance(observation, ContainerObservation):
            raise ProviderError(
                "invalid_container_observation", "Container runtime returned invalid evidence"
            )
        if (expected_id is not None and observation.container_id != expected_id) or any(
            observation.labels.get(k) != v for k, v in self._labels(handle).items()
        ):
            raise ConflictError("container_identity_conflict", "Container does not belong to this Project")
        if expected_image is not None and observation.image_reference != expected_image:
            raise ConflictError(
                "container_image_conflict", "Container image differs from the accepted Project"
            )

    async def _project_update(self, handle: ProjectHandle, state: ProjectState, **fields) -> ProjectEntry:
        previous: list[ProjectState] = []
        prior_snapshots: list[ProjectSnapshot] = []

        def update(old: ProjectEntry) -> ProjectEntry:
            previous.append(old.snapshot.state)
            prior_snapshots.append(old.snapshot)
            if old.snapshot.state.terminal:
                return old
            if old.snapshot.state == state and all(
                getattr(old.snapshot, key) == value for key, value in {"error": None, **fields}.items()
            ):
                return old
            values = {
                "state": state,
                "version": old.snapshot.version + 1,
                "updated_at": max(utc_now(), old.snapshot.updated_at),
                "error": None,
                **fields,
            }
            snapshot = replace(old.snapshot, **values)
            return replace(old, snapshot=snapshot)

        entry = await asyncio.to_thread(self.projects.change, handle, update)
        if previous and entry.snapshot.state is not previous[-1]:
            _log_project_change(entry.snapshot, previous[-1])
        if prior_snapshots and any(
            getattr(entry.snapshot, field) != getattr(prior_snapshots[-1], field)
            for field in ("state", "error", "stop_reason", "accounting_uncertain")
        ):
            project_state(self.telemetry, entry.snapshot, previous[-1])
        return entry

    async def _job_update(self, handle: JobHandle, state: JobState, **fields) -> JobEntry:
        previous: list[JobState] = []
        prior_snapshots: list[JobSnapshot] = []

        def update(old: JobEntry) -> JobEntry:
            previous.append(old.snapshot.state)
            prior_snapshots.append(old.snapshot)
            if old.snapshot.state.terminal:
                return old
            if old.snapshot.state == state and all(
                getattr(old.snapshot, key) == value for key, value in {"error": None, **fields}.items()
            ):
                return old
            values = {
                "state": state,
                "version": old.snapshot.version + 1,
                "updated_at": max(utc_now(), old.snapshot.updated_at),
                "error": None,
                **fields,
            }
            return replace(old, snapshot=replace(old.snapshot, **values))

        entry = await asyncio.to_thread(self.journal.change, handle, update)
        if previous and entry.snapshot.state is not previous[-1]:
            _log_job_change(entry.snapshot, previous[-1])
        if prior_snapshots and entry.snapshot != prior_snapshots[-1]:
            job_state(self.telemetry, entry.snapshot, previous[-1])
        return entry

    @_accepted
    @observed("worker.project.prepare", component="execution_worker")
    async def prepare_project(self, spec: ProjectSpec) -> ProjectHandle:
        """Prepare the accepted Project profile without replaying uncertain creation."""
        if not isinstance(spec, ProjectSpec):
            raise ValidationError("invalid_project_spec", "Expected a validated ProjectSpec")
        self._scope(spec.key)
        self._ready()
        async with self._lock:
            return await self._prepare_project(spec)

    async def _prepare_project(self, spec: ProjectSpec) -> ProjectHandle:
        """Prepare with the lifecycle lock held, including completed-pull handoff."""
        self._ready()
        await self._enforce_safeguards()
        await self._require_fresh_contact()
        existing = await asyncio.to_thread(self.projects.lookup, spec.key)
        if existing is None:
            await self._require_budget(spec)
            await asyncio.to_thread(self.launch_policy.make_folders, spec.container)
            await asyncio.to_thread(self.launch_policy.validate, spec.container)
            active = await asyncio.to_thread(self.projects.active_entries)
            if len(active) >= self.max_active_projects:
                raise ConflictError("worker_project_capacity", "Close a Project before preparing another")
            await asyncio.to_thread(self._require_gpus, spec)
            if self._requires_confirmed_removal:
                check_gpu_reservations(
                    self._gpu_devices, active, spec,
                    target_worker=self._target_worker, target_images=self._target_images,
                )
        entry = await asyncio.to_thread(self.projects.reserve, spec)
        project_profile(self.telemetry, entry)
        project_state(self.telemetry, entry.snapshot, entry.snapshot.state)
        if not entry.snapshot.state.terminal:
            # Take the baseline after durable admission but before image pull,
            # container creation or startup can change the worker's resources.
            await self._resource_observe("project_started", project_identity(entry.handle.key))
        if entry.stop_kind:
            await self._stop_project(entry.handle, entry.stop_kind)
            return entry.handle
        if entry.snapshot.state.terminal:
            return entry.handle
        if entry.snapshot.error and entry.snapshot.error.code == "docker_configuration_warning":
            raise ProviderError(
                "project_configuration_rejected",
                "Container configuration was rejected; cancel this Project before replacing it",
            )
        if entry.handle.request_digest in self._preparing:
            return entry.handle
        if entry.snapshot.state in (ProjectState.READY, ProjectState.RUNNING):
            await self._get_project(entry.handle)
            return entry.handle
        name = "khai-project-" + project_identity(spec.key)[:40]
        await asyncio.to_thread(self.launch_policy.validate, spec.container)
        observation = await asyncio.to_thread(self.runtime.inspect_container, name)
        if observation is None:
            if entry.snapshot.container_id is not None or entry.create_requested:
                raise ConflictError(
                    "project_container_missing",
                    "Prior container creation is uncertain; do not recreate implicitly",
                )
            # Deterministic prerequisite failure must not imply that a
            # container might have been created. The same Project may be
            # retried after explicit environment remediation.
            try:
                await asyncio.to_thread(self.runtime.check_ready, spec.container)
            except CapabilityError as error:
                if error.code != "container_image_missing":
                    raise
                self._pull_threads = {
                    key: thread for key, thread in self._pull_threads.items() if thread.is_alive()
                }
                if len(set(self._pull_threads) | set(self._preparing)) >= self.max_active_projects:
                    raise ProviderError(
                        "image_pull_busy", "Wait for the previous image pull to finish", retryable=True
                    )
                await self._project_update(entry.handle, ProjectState.PULLING)
                task = asyncio.create_task(self._pull_and_prepare(spec, entry.handle))
                self._preparing[entry.handle.request_digest] = task
                return entry.handle
            await self._require_fresh_contact()
            await asyncio.to_thread(
                self.projects.change, entry.handle, lambda e: replace(e, create_requested=True)
            )
            try:
                container_id = await asyncio.to_thread(
                    self.runtime.create_container,
                    self.launch_policy.mounted(spec.container),
                    name,
                    self._labels(entry.handle),
                )
            except ProviderError as error:
                if error.code == "docker_api_rejected":
                    await self._project_update(
                        entry.handle,
                        ProjectState.FAILED,
                        error=_error("container_create_rejected", "Docker rejected container creation"),
                    )
                    # The rejected create had no container effect; there is no
                    # cleanup left to keep this diagnostic membership active.
                    await self._container_gone(entry)
                elif error.code == "docker_configuration_warning":
                    await self._project_update(
                        entry.handle,
                        ProjectState.UNKNOWN,
                        error=_error(error.code, "Container configuration was rejected"),
                    )
                raise
            await self._project_update(entry.handle, ProjectState.STARTING, container_id=container_id)
            # Labels describe requested settings, not whether the engine
            # honored them. Persist positive warning-free creation evidence
            # before any startup attempt, including after service recovery.
            await asyncio.to_thread(
                self.projects.change, entry.handle, lambda e: replace(e, create_verified=True)
            )
            observation = await asyncio.to_thread(self.runtime.inspect_container, container_id)
        if observation is None:
            raise ProviderError("project_container_unknown", "Created Project container is not observable")
        current = await asyncio.to_thread(self.projects.load, entry.handle)
        self._owned(entry.handle, observation, spec.container.image, current.snapshot.container_id)
        if not current.create_verified:
            await self._project_update(entry.handle, ProjectState.UNKNOWN)
            raise ConflictError(
                "project_configuration_unverified",
                "Container creation was not confirmed; cancel the Project before replacing it",
            )
        if not observation.running:
            if current.start_requested:
                await self._project_update(entry.handle, ProjectState.UNKNOWN)
                raise ConflictError(
                    "project_start_uncertain",
                    "Prior startup may have executed; no implicit restart is allowed",
                )
            # A recovered, positively created container may never have
            # started. Recheck before first startup intent as prerequisites
            # can have changed since creation or service recovery.
            await asyncio.to_thread(self.runtime.check_ready, spec.container)
            await self._project_update(
                entry.handle, ProjectState.STARTING, container_id=observation.container_id
            )
            await self._require_fresh_contact()
            await asyncio.to_thread(
                self.projects.change, entry.handle, lambda e: replace(e, start_requested=True)
            )
            await asyncio.to_thread(self.runtime.start_container, observation.container_id)
            observation = await asyncio.to_thread(self.runtime.inspect_container, observation.container_id)
        if observation is None or not observation.running:
            raise ProviderError(
                "project_startup_exited",
                "Configured startup command did not keep the container alive",
            )
        self._owned(entry.handle, observation, spec.container.image, current.snapshot.container_id)
        await self._project_update(entry.handle, ProjectState.READY, container_id=observation.container_id)
        await asyncio.to_thread(
            self.projects.change, entry.handle, lambda e: replace(e, start_requested=True)
        )
        if self._disposable(entry):
            self._idle_since[entry.handle.request_digest] = self.clock()
        return entry.handle

    def _require_gpus(self, spec: ProjectSpec) -> None:
        """Refuse ``spec`` its GPUs while a Project that is, or wants to be, alone on one of them is in
        the way; one with ``exclusive_gpus`` also while a program outside KHAI uses them."""
        wanted = spec.container.resources.gpu_devices
        if not wanted:
            return
        for entry in self.projects.active_entries():
            if entry.handle.key == spec.key:
                continue
            # A Project from before its settings were kept may use any GPU.
            used = entry.spec.container.resources.gpu_devices if entry.spec else ("all",)
            alone = spec.exclusive_gpus or (entry.spec is not None and entry.spec.exclusive_gpus)
            if alone and _may_share_a_gpu(wanted, used):
                raise ConflictError(
                    "worker_gpu_busy", "Another Project of this worker uses one of these GPUs", retryable=True
                )
        if spec.exclusive_gpus:
            self.runtime.check_gpus_free(wanted)

    async def lookup_project(self, key: ProjectKey) -> ProjectHandle | None:
        """Find the accepted Project handle for the configured worker scope."""
        self._scope(key)
        self._ready()
        return await asyncio.to_thread(self.projects.lookup, key)

    async def check_mounts(self, spec: ProjectSpec) -> tuple[dict[str, str], dict[str, str]]:
        """What this worker reads in the ``MOUNT_CHECK_FILE`` of each mount source ``spec``'s container
        names, by source, and the error code of every other source.

        A source is read only after it passes the checks a Project's mounts pass
        (``LaunchPolicy.check_source``). Nothing is prepared, created or changed, and the Project need
        not exist; its data directory mount, this worker's own folder, is not checked.
        """
        self._scope(spec.key)
        self._ready()
        tokens, errors = await asyncio.to_thread(self._read_mount_tokens, spec.container.mounts)
        _LOGGER.info(
            "Mount check for %s/%s: %d readable, errors %s",
            spec.key.plan_id,
            spec.key.project_id,
            len(tokens),
            sorted(set(errors.values())) or "none",
        )
        return tokens, errors

    def _read_mount_tokens(self, mounts: tuple[BindMount, ...]) -> tuple[dict[str, str], dict[str, str]]:
        tokens, errors = {}, {}
        for mount in mounts:
            try:
                folder = self.launch_policy.check_source(Path(mount.source))
                tokens[mount.source] = _mount_token(folder / MOUNT_CHECK_FILE)
            except KhaiError as error:
                errors[mount.source] = error.code
        return tokens, errors

    async def check_readiness(self, spec: ProjectSpec) -> tuple[dict[str, str], int]:
        """Whether this worker could run ``spec``'s container now, by readiness check
        (``READINESS_CHECKS``): its Docker holds the container's pinned image or can pull it with the
        registry login this account has (``check_pull_access``); the NVIDIA
        driver, the GPUs the container asks for and the NVIDIA Container Toolkit are ready
        (``check_prerequisites``).

        For a Project with ``exclusive_gpus``, also whether nothing else uses those GPUs now.

        Returns each failed check's reason (its error code and message) and the bytes free on the disk
        holding this worker's state directory. Nothing is prepared, pulled or changed, and nothing is
        kept: every call checks again.
        """
        self._scope(spec.key)
        self._ready()
        container = spec.container

        checks = {
            READINESS_IMAGE: lambda: self.runtime.check_pull_access(container),
            READINESS_GPU: lambda: self.runtime.check_prerequisites(container.resources.gpu_devices),
        }
        if spec.exclusive_gpus:
            checks[READINESS_GPU_FREE] = lambda: self._require_gpus(spec)
        errors = {}
        for name, check in checks.items():
            try:
                await asyncio.to_thread(check)
            except KhaiError as error:
                errors[name] = f"{error.code}: {error.message}"[:MAX_READINESS_ERROR_CHARS]
        try:
            free_bytes = (await asyncio.to_thread(shutil.disk_usage, self.state_dir)).free
        except OSError:
            raise ProviderError(
                "worker_disk_unreadable", "Cannot read the free space of the worker's disk"
            ) from None
        _LOGGER.info(
            "Readiness check for %s/%s: free_bytes=%d, failed %s",
            spec.key.plan_id,
            spec.key.project_id,
            free_bytes,
            sorted(error.split(":", 1)[0] for error in errors.values()) or "none",
        )
        return errors, free_bytes

    @_accepted
    async def get_project(self, handle: ProjectHandle) -> ProjectSnapshot:
        """Reconcile and return a Project snapshot from durable and engine evidence."""
        self._scope(getattr(handle, "key", None))
        self._ready()
        async with self._lock:
            self._ready()
            return await self._get_project(handle)

    @observed("worker.image.pull", component="execution_worker")
    async def _pull_image(self, spec: ProjectSpec, handle: ProjectHandle) -> None:
        """Own bounded image-only I/O independently of asyncio's shutdown executor.

        SDK pulls cannot promise physical cancellation. A cancelled waiter can
        leave a daemon download finishing in Docker's cache, but never creates
        or starts a container. Live threads retain their capacity slot.
        """
        done, thread = self._pull_in_thread(lambda: self.runtime.pull_image(spec.container))
        self._pull_threads[handle.request_digest] = thread
        await done

    def _pull_in_thread(self, pull: Callable[[], _T]) -> tuple["asyncio.Future[_T]", threading.Thread]:
        """Run ``pull`` in a thread of its own that nothing waits for at shutdown, and give its future. The
        Docker client stays open until the last such thread has ended."""
        loop = asyncio.get_running_loop()
        done = loop.create_future()

        def complete(result: Any, error: Exception | None) -> None:
            if not done.done():
                if error is None:
                    done.set_result(result)
                else:
                    done.set_exception(error)

        def run() -> None:
            result = error = None
            try:
                result = pull()
            except Exception as failure:
                error = failure
            finally:
                with self._pull_io_lock:
                    self._live_pulls -= 1
                    close_runtime = self._live_pulls == 0 and self._close_runtime_after_pulls
                if close_runtime:
                    try:
                        self.runtime.close()
                    except Exception:
                        self._deferred_close_failed = True
                        _LOGGER.warning("Deferred Docker client cleanup failed")
            try:
                loop.call_soon_threadsafe(complete, result, error)
            except RuntimeError:
                pass  # Event loop is closed; only the image-cache operation remains.

        thread = threading.Thread(target=run, name="khai-image-pull", daemon=True)
        with self._pull_io_lock:
            self._live_pulls += 1
        try:
            thread.start()
        except Exception:
            with self._pull_io_lock:
                self._live_pulls -= 1
            raise
        return done, thread

    @_accepted
    async def pull_image(self, image: str) -> ImageState:
        """Get ``image`` (named by its tag or its digest) into this worker's Docker, before a step needs it.

        It does not wait for the pull: call it again until the state is no longer ``pulling``. There is one
        pull of an image at a time, however often it is asked for. How the last one ended is known for
        ``_PULL_RESULT_SECONDS``, for callers that ask again; a later call pulls anew, so that a tag that
        was moved in the registry counts. ``pinned`` names the image by its digest, for the containers.
        """
        if not is_image(image):
            raise ValidationError("invalid_container_image", "This is no name of a container image")
        self._ready()
        now = time.monotonic()
        self._image_pulls = {
            name: one for name, one in self._image_pulls.items() if one.until is None or one.until > now
        }
        pull = self._image_pulls.get(image)
        if pull is None:
            if sum(one.until is None for one in self._image_pulls.values()) >= _MAX_IMAGE_PULLS:
                raise ProviderError(
                    "image_pull_busy", "This worker pulls as many images as it may at once", retryable=True
                )
            _LOGGER.info("Pulling the image %s", image)
            pull = self._image_pulls[image] = _ImagePull(asyncio.create_task(self._fetch_image(image)))
        # An image that is here already is ready at once; a real pull takes longer than any caller waits
        await asyncio.wait((pull.task,), timeout=_PULL_ANSWER_SECONDS)
        if not pull.task.done():
            return ImageState(image=image, state=PullState.PULLING)
        return pull.task.result()

    async def _fetch_image(self, image: str) -> ImageState:
        """Pull it, and say how that ended. It never fails itself."""
        started = time.monotonic()
        try:
            done, _ = self._pull_in_thread(lambda: self.runtime.fetch_image(image))
            state = ImageState(image=image, state=PullState.READY, pinned=await done)
            took = time.monotonic() - started
            _LOGGER.info("The image %s is ready after %.0f s: %s", image, took, state.pinned)
        except Exception as error:
            known = isinstance(error, KhaiError)
            text = f"{error.info.message} ({error.code})" if known else "The pull failed, nobody knows why"
            _LOGGER.warning("Cannot pull the image %s: %s", image, text, exc_info=None if known else error)
            state = ImageState(image=image, state=PullState.FAILED, error=text[:MAX_IMAGE_ERROR_CHARS])
        self._image_pulls[image].until = time.monotonic() + _PULL_RESULT_SECONDS
        return state

    @observed("worker.image.prepare", component="execution_worker")
    async def _pull_and_prepare(self, spec: ProjectSpec, handle: ProjectHandle) -> None:
        """Download outside the lifecycle lock; handoff and failure recording stay atomic."""
        pull_failure = None
        try:
            try:
                await self._pull_image(spec, handle)
            except Exception as failure:
                pull_failure = failure
            async with self._lock:
                self._preparing.pop(handle.request_digest, None)
                try:
                    if pull_failure is not None:
                        raise pull_failure
                    # A pull can take long enough for another program to take the GPUs.
                    await asyncio.to_thread(self._require_gpus, spec)
                    await self._prepare_project(spec)
                except Exception as failure:
                    current = await asyncio.to_thread(self.projects.load, handle)
                    if not current.stop_kind and not current.snapshot.state.terminal:
                        uncertain = current.create_requested
                        cause = failure.code if isinstance(failure, KhaiError) else "unexpected_failure"
                        retryable = not uncertain and cause not in {
                            "image_digest_mismatch",
                            "unsupported_image_os",
                            "docker_configuration_error",
                        }
                        await self._project_update(
                            handle,
                            ProjectState.UNKNOWN if uncertain else ProjectState.PULLING,
                            error=_error(
                                "project_preparation_uncertain" if uncertain else "image_pull_failed",
                                "Project preparation requires reconciliation"
                                if uncertain
                                else "Project preparation failed before container creation",
                                retryable=retryable,
                                details={"cause_code": cause},
                            ),
                        )
        finally:
            async with self._lock:
                if self._preparing.get(handle.request_digest) is asyncio.current_task():
                    self._preparing.pop(handle.request_digest, None)

    async def _get_project(self, handle: ProjectHandle, *, recovering: bool = False) -> ProjectSnapshot:
        entry = await asyncio.to_thread(self.projects.load, handle)
        if entry.snapshot.state.terminal:
            # Status reads remain available while the periodic cleanup retries.
            return entry.snapshot
        if entry.stop_kind:
            return await self._reconcile_stop(handle, entry.stop_kind)
        if handle.request_digest in self._preparing or (
            entry.snapshot.state is ProjectState.PULLING and not entry.create_requested
        ):
            return entry.snapshot
        if entry.snapshot.error and entry.snapshot.error.code == "docker_configuration_warning":
            return entry.snapshot
        if self._requires_confirmed_removal and not entry.start_requested:
            # A disposable runtime may start a sandbox during create, then lose
            # the creation or readiness receipt. Recover it only for cleanup.
            return await self._protective_stop(handle, "project_preparation_uncertain")
        observation = await asyncio.to_thread(
            self.runtime.inspect_container,
            entry.snapshot.container_id or "khai-project-" + project_identity(handle.key)[:40],
        )
        if observation is not None:
            self._owned(
                handle,
                observation,
                entry.spec.container.image if entry.spec else None,
                entry.snapshot.container_id,
            )
        if entry.start_requested and (observation is None or not observation.running):
            if self._requires_confirmed_removal:
                # Keep the stop gate closed across restart even if cleanup of a
                # crashed sandbox takes multiple observation passes.
                return await self._protective_stop(handle, "container_failed")
            for job in await self._project_jobs(handle.key):
                if not job.snapshot.state.terminal:
                    await self._get_job(job.handle)
                    await self._finish_accounting(job.handle, uncertain=True)
            await self._account_project(handle)
            if observation is not None:
                await self._capture_exit(entry, observation)
            failed = await self._project_update(
                handle,
                ProjectState.FAILED,
                stop_reason="container_failed",
                error=_error(
                    "project_container_exited",
                    "Project container exited or disappeared",
                    details={}
                    if observation is None
                    else {
                        "exit_code": observation.exit_code,
                        "oom_killed": observation.oom_killed,
                    },
                ),
            )
            await self._cleanup_container(failed)
            return failed.snapshot
        if observation is None or not observation.running or not entry.create_verified:
            return (await self._project_update(handle, ProjectState.UNKNOWN)).snapshot
        active = False
        for job in await self._project_jobs(handle.key):
            snapshot = await self._get_job(job.handle)
            if snapshot.state is JobState.UNKNOWN and snapshot.error:
                lost = snapshot.error.code == "exec_evidence_lost"
                # No exec ID means a restart interrupted admission before the worker
                # could issue a launch. Dispose of the private sandbox without replay.
                unlaunched = job.exec_id is None and snapshot.error.code == "job_start_uncertain"
                if lost or (self._requires_confirmed_removal and unlaunched):
                    return await self._protective_stop(handle, snapshot.error.code)
            active = active or not snapshot.state.terminal
        if self._disposable(entry) and not active:
            # A restarted worker has no live owner for a disposable sandbox.
            # In a running worker, polling status never renews the idle timer.
            now = self.clock()
            idle = now - self._idle_since.setdefault(handle.request_digest, now)
            if recovering or idle >= _SANDBOX_IDLE_SECONDS:
                reason = "worker_restarted" if recovering else "idle_timeout"
                return await self._protective_stop(handle, reason, kind="close")
        await self._account_project(handle)
        ready = await self._project_update(
            handle,
            ProjectState.RUNNING if active else ProjectState.READY,
            container_id=observation.container_id,
        )
        await asyncio.to_thread(self.projects.change, handle, lambda e: replace(e, start_requested=True))
        return ready.snapshot

    async def _capture_exit(self, entry: ProjectEntry, observation: ContainerObservation) -> None:
        """Save bounded protected diagnostics before removing engine evidence."""
        if entry.exit_evidence is not None or observation.running:
            return
        data, collected = b"", False
        reader = getattr(self.runtime, "container_logs", None)
        if reader is not None:
            try:
                data = await asyncio.to_thread(reader, observation.container_id, tail=100, max_bytes=65536)
                if type(data) is not bytes or len(data) > 65536:
                    raise ProviderError("invalid_container_logs", "Container diagnostics exceed their limit")
                collected = True
            except ProviderError:
                data = b""  # Preserve exit facts when the log driver is unavailable or invalid.
        evidence = ContainerExitEvidence(
            exit_code=observation.exit_code,
            oom_killed=observation.oom_killed,
            engine_error=observation.error,
            log_tail=data,
            logs_collected=collected,
        )
        await asyncio.to_thread(
            self.projects.change,
            entry.handle,
            lambda old: replace(old, exit_evidence=old.exit_evidence or evidence),
        )
        if self.telemetry is not None:
            self.telemetry.record(
                "compute.container.exit",
                component="execution_worker",
                category="compute",
                measurements={"exit_code": evidence.exit_code},
                attributes={
                    "oom_killed": evidence.oom_killed,
                    "exit_code_available": evidence.exit_code is not None,
                },
                **identities(entry.handle),
            )

    async def _cleanup_container(self, entry: ProjectEntry) -> None:
        """Remove only this journal's stopped container, after preserving Job evidence. Its sandbox goes
        first."""
        if entry.snapshot.state.terminal:
            self._cleanup_pending[entry.handle.request_digest] = entry.handle
        if not self._sandbox_gone(entry):
            return  # the next safety pass goes on
        observation = await asyncio.to_thread(
            self.runtime.inspect_container,
            entry.snapshot.container_id or "khai-project-" + project_identity(entry.handle.key)[:40],
        )
        if observation is None:
            await self._container_gone(entry)
            return
        expected_image = entry.spec.container.image if entry.spec else None
        self._owned(entry.handle, observation, expected_image, entry.snapshot.container_id)
        if observation.running:
            # A terminal durable record must never leave a revived orphan running.
            await asyncio.to_thread(
                self.runtime.stop_container, observation.container_id, self.stop_timeout_seconds
            )
            stopped_id = observation.container_id
            observation = await asyncio.to_thread(self.runtime.inspect_container, stopped_id)
            if observation is None:
                await self._container_gone(entry)
                return
            self._owned(entry.handle, observation, expected_image, stopped_id)
            if observation.running:
                raise ProviderError("project_cleanup_pending", "Owned stale container has not stopped")
        await self._capture_exit(entry, observation)
        await asyncio.to_thread(self.runtime.remove_container, observation.container_id)
        if self._requires_confirmed_removal:
            remaining = await asyncio.to_thread(self.runtime.inspect_container, observation.container_id)
            if remaining is not None:
                self._owned(entry.handle, remaining, expected_image, observation.container_id)
                raise ProviderError(
                    "project_cleanup_pending", "Owned sandbox removal needs confirmation", retryable=True
                )
        await self._container_gone(entry)

    async def _container_gone(self, entry: ProjectEntry) -> None:
        """What waited until a Project has no container any more."""
        self._cleanup_pending.pop(entry.handle.request_digest, None)
        if self.sandboxes is not None:
            self.sandboxes.forget(entry.handle)
        await asyncio.to_thread(self._discard_scratch, entry)
        await self._finish_resource_project(project_identity(entry.handle.key))

    def _discard_scratch(self, entry: ProjectEntry) -> None:
        """Delete the folder that belonged to the Project's container alone, unless another Project has it
        by now. The deletion itself does not hold up the worker: it may take minutes."""
        scratch = entry.spec.container.data_scratch if entry.spec else None
        data_dir = self.launch_policy.data_dir
        if scratch is None or data_dir is None or not (data_dir / scratch).exists():
            return
        if any(
            other.handle.key != entry.handle.key
            and other.spec is not None
            and other.spec.container.data_scratch == scratch
            for other in self.projects.active_entries()
        ):
            return
        folder = self.launch_policy.set_aside(entry.spec.container)
        if folder is not None:
            self._delete_set_aside(folder)

    def _delete_set_aside(self, folder: Path | None = None) -> None:
        threading.Thread(
            target=self.launch_policy.delete_set_aside,
            args=(folder,),
            name="khai-delete-folder",
            daemon=True,
        ).start()

    async def _project_jobs(self, key: ProjectKey) -> list[JobEntry]:
        """The Project's Jobs, read through the journal's ``project`` index."""
        return list(await asyncio.to_thread(self.journal.project_entries, key))

    @_accepted
    @observed("worker.project.close", component="execution_worker")
    async def close_project(self, handle: ProjectHandle) -> ProjectSnapshot:
        """Close an idle Project and preserve its execution evidence."""
        self._scope(getattr(handle, "key", None))
        self._ready()
        publish = None
        async with self._lock:
            self._ready()
            states = []
            for entry in await self._project_jobs(handle.key):
                state = (await self._get_job(entry.handle)).state
                if not state.terminal:
                    raise ConflictError(
                        "project_has_active_job",
                        "Project has an active or uncertain Job; cancel explicitly",
                    )
                if entry.submission_state is not SubmissionState.REJECTED:
                    states.append(state)
            # Only the first explicit close of a successful target can publish.
            # Never infer permission from a recovered stop, cancellation or retry.
            if (self._target_worker or self._target_images) and states == [JobState.SUCCEEDED]:
                project = await asyncio.to_thread(self.projects.load, handle)
                if (
                    project.spec is not None
                    and self._target_command(project.spec.container)
                    and not project.stop_kind
                    and not project.snapshot.state.terminal
                    and not project.snapshot.stop_reason
                ):
                    publish = project.snapshot.container_id
            await asyncio.to_thread(self.projects.request_stop, handle, "close")
            if not publish:
                return await self._stop_project(handle, "close")
            await asyncio.to_thread(self.runtime.begin_close, publish)
            try:
                snapshot = await self._stop_project(handle, "close")
            except BaseException:
                await asyncio.to_thread(self.runtime.discard_project, publish)
                raise
            if snapshot.state is not ProjectState.CLOSED or snapshot.stop_reason:
                await asyncio.to_thread(self.runtime.discard_project, publish)
                return snapshot
        # Deletion has been confirmed. Keep slow result transfers outside the
        # lifecycle lock so the watchdog and unrelated Projects can proceed.
        await asyncio.to_thread(self.runtime.finish_project, publish)
        return snapshot

    @_accepted
    @observed("worker.project.cancel", component="execution_worker")
    async def cancel_project(self, handle: ProjectHandle) -> ProjectSnapshot:
        """Persist Project stop intent and stop its owned container."""
        self._scope(getattr(handle, "key", None))
        self._ready()
        async with self._lock:
            self._ready()
            await asyncio.to_thread(self.projects.request_stop, handle, "cancel")
            return await self._stop_project(handle, "cancel")

    async def _stop_pending(self, handle: ProjectHandle, cause: str) -> ProjectEntry:
        """Expose safe stop diagnostics without claiming terminal confirmation."""
        return await self._project_update(
            handle,
            ProjectState.STOP_REQUESTED,
            error=_error(
                "stop_confirmation_pending",
                "The end of the container, or of its sandbox, still requires confirmation",
                retryable=True,
                details={"cause_code": cause},
            ),
        )

    async def _protective_stop(
        self, handle: ProjectHandle, reason: str, *, kind: str = "cancel"
    ) -> ProjectSnapshot:
        """Fence an orphaned or unrecoverable Project before attempting any stop effect."""
        entry = await asyncio.to_thread(self.projects.request_stop, handle, kind)
        if not entry.snapshot.stop_reason:
            await self._project_update(handle, ProjectState.STOP_REQUESTED, stop_reason=reason)
        return await self._reconcile_stop(handle, kind)

    async def _reconcile_stop(self, handle: ProjectHandle, kind: str) -> ProjectSnapshot:
        try:
            return await self._stop_project(handle, kind)
        except KhaiError as error:
            if not _engine_unavailable(error):
                raise
            return (await self._stop_pending(handle, error.code)).snapshot

    async def _stop_project(self, handle: ProjectHandle, kind: str) -> ProjectSnapshot:
        entry = await asyncio.to_thread(self.projects.load, handle)
        self._idle_since.pop(handle.request_digest, None)
        if entry.snapshot.state.terminal:
            await self._cleanup_container(entry)
            return entry.snapshot
        kind = entry.stop_kind or kind
        await self._project_update(handle, ProjectState.STOP_REQUESTED, error=entry.snapshot.error)
        if not self._sandbox_gone(entry):
            return (await self._stop_pending(handle, "sandbox_still_open")).snapshot
        if self.telemetry is not None:
            self.telemetry.record(
                "compute.project.submission_gate_closed",
                component="execution_worker",
                category="compute",
                outcome="stop_requested",
                attributes={"stop_requested": True},
                **identities(handle),
            )
        jobs = await self._project_jobs(handle.key)
        persistence_failure = None
        for job in jobs:
            if not job.snapshot.state.terminal:
                # Preserve a racing completed outcome before issuing a container stop.
                try:
                    await self._get_job(job.handle)
                except ProviderError as error:
                    # _get_job already normalizes unavailable exec observations.
                    # Retain durable failures while still stopping the container.
                    persistence_failure = persistence_failure or error
                # Persist which unfinished operations the upcoming stop targets.
                # A delayed engine stop must retain the same cancellation meaning
                # when its nonzero completion is observed by a later GET.
                try:
                    await asyncio.to_thread(self.journal.request_cancel, job.handle)
                except ProviderError as error:
                    persistence_failure = persistence_failure or error
        observation = await asyncio.to_thread(
            self.runtime.inspect_container,
            entry.snapshot.container_id or "khai-project-" + project_identity(handle.key)[:40],
        )
        if observation is not None:
            expected_image = entry.spec.container.image if entry.spec else None
            self._owned(handle, observation, expected_image, entry.snapshot.container_id)
            if observation.running:
                await asyncio.to_thread(
                    self.runtime.stop_container, observation.container_id, self.stop_timeout_seconds
                )
            confirmed = await asyncio.to_thread(self.runtime.inspect_container, observation.container_id)
            if confirmed is not None:
                self._owned(handle, confirmed, expected_image, observation.container_id)
                if confirmed.running:
                    if persistence_failure is not None:
                        raise persistence_failure
                    return (await self._stop_pending(handle, "container_still_running")).snapshot
        if persistence_failure is not None:
            # Preserve engine completion evidence for recovery; no fabricated
            # terminal receipt or cleanup after a failed durable write.
            raise persistence_failure
        for job in await self._project_jobs(handle.key):
            if not job.snapshot.state.terminal:
                await asyncio.to_thread(self.journal.request_cancel, job.handle)
                if job.handle.request_digest in self._transferring:
                    # The transfers run in this service: cancelling their task stops them.
                    # Objects already stored stay stored.
                    transfer = self._tasks.get(job.handle.request_digest)
                    if transfer is not None and transfer is not asyncio.current_task():
                        transfer.cancel()
                    await self._job_update(job.handle, JobState.CANCELLED, cancel_requested=True)
                    continue
                if job.exec_id and job.start_acknowledged:
                    try:
                        final = await asyncio.to_thread(self.runtime.inspect_exec, job.exec_id)
                    except ProviderError:
                        final = None
                    if final is not None and final.container_id != job.snapshot.container_id:
                        raise ConflictError(
                            "exec_identity_conflict", "Engine operation belongs to another container"
                        )
                    exited = final is not None and not final.running and final.exit_code is not None
                    # Post transfers that never ran leave a successful operation's Job cancelled.
                    post_transfers = job.spec is not None and job.spec.post_transfers
                    if exited and final.exit_code == 0 and not post_transfers:
                        await self._job_update(job.handle, JobState.SUCCEEDED, exit_code=0)
                        continue
                    if exited:
                        await self._job_update(
                            job.handle,
                            JobState.CANCELLED,
                            cancel_requested=True,
                            exit_code=final.exit_code,
                        )
                        continue
                if not job.start_requested and job.exec_id is None:
                    # The lifecycle lock excludes launch and transfer phases; durable state
                    # proves no operation-start attempt occurred before this stop.
                    await self._job_update(job.handle, JobState.CANCELLED, cancel_requested=True)
                else:
                    # A stopped container proves no further work is running,
                    # not how an unobserved operation actually finished.
                    await self._job_update(
                        job.handle,
                        JobState.UNKNOWN,
                        cancel_requested=True,
                        error=_error("job_completion_unknown", "Job completion evidence is unavailable"),
                    )
        for job in await self._project_jobs(handle.key):
            await self._finish_accounting(job.handle, uncertain=not job.snapshot.state.terminal)
        await self._account_project(handle)
        terminal = ProjectState.CANCELLED if kind == "cancel" else ProjectState.CLOSED
        if self._requires_confirmed_removal:
            # Stopped sandboxes still own resources. Keep the Project active
            # until deletion of the original identity has been confirmed.
            await self._cleanup_container(entry)
        if entry.snapshot.stop_reason == "container_failed":
            completed = await self._project_update(
                handle,
                ProjectState.FAILED,
                error=_error("project_container_exited", "Project container exited or disappeared"),
            )
        else:
            completed = await self._project_update(handle, terminal)
        task = self._preparing.get(handle.request_digest)
        if task is not None and task is not asyncio.current_task():
            task.cancel()
        if not self._requires_confirmed_removal:
            await self._cleanup_container(completed)
        return completed.snapshot

    @_accepted
    @observed("worker.job.submit", component="execution_worker")
    async def submit(self, spec: JobSpec) -> JobHandle:
        """Admit a Job once after validating Project readiness and launch policy."""
        if not isinstance(spec, JobSpec):
            raise ValidationError("invalid_job_spec", "Expected a validated JobSpec")
        self._scope(spec.key)
        self._ready()
        async with self._lock:
            self._ready()
            known = await asyncio.to_thread(self.journal.worker_admission, job_handle(spec))
            if known is not None:
                return self._admitted_handle(known)
            try:
                owner = await self._validate_submission(spec)
            except KhaiError as error:
                permanent = error.code in {
                    "project_profile_mismatch",
                    "project_stopping",
                    "execution_budget_exhausted",
                    "execution_budget_mismatch",
                    "unsafe_mount_source",
                    "mount_source_not_allowed",
                    "unsupported_docker_option",
                    "invalid_docker_option",
                    "invalid_container_request",
                    "transfers_unsupported",
                    "credentials_unsupported",
                    "target_project_used",
                    "invalid_target_profile",
                    "data_dir_not_configured",
                    "worker_path_not_allowed",
                    "duplicate_transfer_destination",
                    "invalid_object_url",
                }
                if not permanent:
                    # Validation failed before reservation/launch. Unrelated
                    # storage, engine and readiness faults cannot tombstone a Job.
                    raise error_from_info(
                        replace(
                            error.info,
                            details={"request_admission": "not_dispatched"},
                            retryable=True,
                        )
                    ) from None
                decision = await self._reject_submission(spec, error.info)
                return self._admitted_handle(decision)
            entry = await asyncio.to_thread(self.journal.reserve, spec)
            self._idle_since.pop(owner.request_digest, None)
            job_state(self.telemetry, entry.snapshot, entry.snapshot.state)
            self._admitted_at[entry.handle.request_digest] = time.monotonic()
            execution = spec.key.execution
            _LOGGER.info(
                "Job %s/%s/%s/%s: accepted",
                execution.plan_id,
                execution.project_id,
                execution.run_id,
                execution.job_id,
            )
            task = asyncio.create_task(self._run(entry.handle, owner, spec))
            self._tasks[entry.handle.request_digest] = task
            task.add_done_callback(lambda completed: self._task_done(entry.handle.request_digest, completed))
            return entry.handle

    @staticmethod
    def _admitted_handle(decision: JobAdmission) -> JobHandle:
        if decision.state is JobAdmissionState.REJECTED:
            raise error_from_info(decision.error)
        return decision.handle

    async def _validate_submission(self, spec: JobSpec) -> ProjectHandle:
        """Check admission under the lifecycle lock before reserving the Job."""
        owner = await asyncio.to_thread(self.projects.lookup, project_key(spec.key))
        if owner is None:
            raise ConflictError("project_not_prepared", "Prepare the Project before submitting Jobs")
        project = await asyncio.to_thread(self.projects.load, owner)
        if project.stop_kind or project.snapshot.state.terminal:
            raise ConflictError("project_stopping", "Project no longer accepts Jobs")
        await self._enforce_safeguards()
        await self._require_budget(project.spec)
        current = await self._get_project(owner)
        if current.state is ProjectState.RUNNING:
            raise ConflictError("project_job_busy", "Only one active Job is permitted per Project")
        if current.state is not ProjectState.READY:
            raise ConflictError("project_not_ready", "Project container is not running")
        target = self._target_command(project.spec.container)
        if spec.container is not None:
            self._check_profile(spec, project.spec)
            if spec.container.credentials and (
                target or self.credentials is None or self._gpu_devices is not None
            ):
                raise CapabilityError(
                    "credentials_unsupported", "This worker cannot get the values of a Job's credentials"
                )
        if target and (spec.input_artifacts or spec.transfers):
            raise CapabilityError("transfers_unsupported", "Target inputs require a private session")
        if spec.transfers:
            self._check_transfers(spec)
        for prior in await self._project_jobs(owner.key):
            if target and prior.submission_state is not SubmissionState.REJECTED:
                raise ConflictError("target_project_used", "A target Project accepts only one Job")
            if not (await self._get_job(prior.handle)).state.terminal:
                raise ConflictError("project_job_busy", "Only one active Job is permitted per Project")
        if spec.container is not None:
            await asyncio.to_thread(self.launch_policy.validate_job, spec.container)
        if self._gpu_devices is not None:
            await self._require_idle_gpus(project.spec)
        await self._require_fresh_contact()
        return owner

    async def _require_idle_gpus(self, project: ProjectSpec) -> None:
        """Serialize Jobs across managed images sharing a physical allocation.

        The safeguard pass just reconciled the Job journal. Include submitted
        and uncertain operations even when the Project still reports READY.
        The lifecycle lock stays held until this Job has its durable receipt.
        """
        devices = set(project.container.resources.gpu_devices)
        for sibling in await asyncio.to_thread(self.projects.active_entries):
            if sibling.handle.key == project.key or sibling.spec is None:
                continue
            if devices.isdisjoint(sibling.spec.container.resources.gpu_devices):
                continue
            if (
                sibling.stop_kind or not sibling.start_requested
                or sibling.snapshot.state is ProjectState.UNKNOWN
                or any(
                    not job.snapshot.state.terminal for job in await self._project_jobs(sibling.handle.key)
                )
            ):
                raise ConflictError("gpu_busy", "A shared GPU has active or unresolved work")

    def _check_transfers(self, spec: JobSpec) -> None:
        if self.transfers is None or self._gpu_devices is not None:
            raise CapabilityError("transfers_unsupported", "This worker cannot run transfer Jobs")
        self.transfers.check(spec)

    @staticmethod
    def _check_profile(spec: JobSpec, project: ProjectSpec) -> None:
        profile = project.container
        if (
            spec.container.image,
            spec.container.mounts,
            spec.container.data_dir_mount,
            spec.container.data_mounts,
            spec.container.data_scratch,
            spec.container.resources,
            spec.container.docker_options,
        ) != (
            profile.image,
            profile.mounts,
            profile.data_dir_mount,
            profile.data_mounts,
            profile.data_scratch,
            profile.resources,
            profile.docker_options,
        ):
            raise ConflictError(
                "project_profile_mismatch",
                "Job image, mounts, resources and Docker options must match its Project",
            )

    async def _reject_submission(self, spec: JobSpec, error: ErrorInfo) -> JobAdmission:
        """Persist a rejection while this worker still owns the lifecycle lock."""
        self._ready()
        decision = await asyncio.to_thread(
            self.journal.reject_worker_submission,
            spec,
            replace(error, details={**error.details, "job_admission": "rejected"}),
        )
        if decision.state is JobAdmissionState.REJECTED:
            execution = spec.key.execution
            _LOGGER.warning(
                "Job %s/%s/%s/%s: refused (error=%s)",
                execution.plan_id,
                execution.project_id,
                execution.run_id,
                execution.job_id,
                decision.error.code,
            )
        return decision

    @_accepted
    async def reject_submission(self, spec: JobSpec, error: ErrorInfo) -> JobAdmission:
        """Durably refuse a transport admission, preserving any prior acceptance."""
        if not isinstance(spec, JobSpec) or not isinstance(error, ErrorInfo):
            raise ValidationError("invalid_job_rejection", "A validated JobSpec and ErrorInfo are required")
        self._scope(spec.key)
        self._ready()
        async with self._lock:
            return await self._reject_submission(spec, error)

    @_accepted
    async def admission(self, handle: JobHandle) -> JobAdmission | None:
        """Read exact accepted/rejected evidence; missing state does not reject in-flight work."""
        if not isinstance(handle, JobHandle):
            raise ValidationError("invalid_job_handle", "Expected a validated JobHandle")
        self._scope(handle.key)
        self._ready()
        async with self._lock:
            self._ready()
            return await asyncio.to_thread(self.journal.worker_admission, handle)

    def _task_done(self, digest: str, task: asyncio.Task) -> None:
        self._tasks.pop(digest, None)
        self._transferring.discard(digest)
        self._succeeded_operations.discard(digest)
        if not task.cancelled() and task.exception() is not None:
            self._failed_tasks.add(digest)

    async def _credential_values(self, handle: JobHandle, container: ContainerSpec) -> dict[str, str] | None:
        """The value of each of the operation's credentials, asked of the host now (outside the
        lifecycle lock: the host may take a while to answer). None once the Job failed because the
        host refused one or did not answer in time; its error names the credential, never a value."""
        values: dict[str, str] = {}
        for name in container.credentials:
            request = CredentialRequest(request_id=f"credential:{uuid4().hex}", job=handle, name=name)
            try:
                reply = await self.credentials(request)
                if reply.error is not None:
                    raise error_from_info(reply.error)
            except KhaiError as error:
                async with self._lock:
                    entry = await asyncio.to_thread(self.journal.load, handle)
                    if not entry.snapshot.state.terminal:
                        failure = replace(error.info, details={**error.info.details, "credential": name})
                        await self._job_update(handle, JobState.FAILED, error=failure)
                return None
            values[name] = reply.value
        return values

    async def _launch(
        self, handle: JobHandle, owner: ProjectHandle, secrets: dict[str, str] | None = None
    ) -> Iterator[bytes] | None:
        """Start the Job's operation in its Project's container; ``secrets``: its credentials' values
        (``_credential_values``), for that operation's environment only."""
        async with self._lock:
            entry = await asyncio.to_thread(self.journal.load, handle)
            project = await asyncio.to_thread(self.projects.load, owner)
            if entry.snapshot.state.terminal or project.stop_kind or self._closing:
                return None
            if project.snapshot.state.terminal:
                await self._job_update(
                    handle,
                    JobState.FAILED,
                    error=_error("project_terminal", "Project ended before Job launch"),
                )
                return None
            try:
                await self._require_budget(project.spec)
                await asyncio.to_thread(self.launch_policy.validate_job, entry.spec.container)
            except (ValidationError, ConflictError) as error:
                # Admission is already durable; a newly disallowed launch fails
                # this accepted Job without creating an exec or changing its receipt.
                await self._job_update(handle, JobState.FAILED, error=error.info)
                return None
            container_id = project.snapshot.container_id
            # A Job that ran pre transfers is RUNNING already; it never goes back to STARTING.
            launching = JobState.RUNNING if entry.snapshot.state is JobState.RUNNING else JobState.STARTING
            await self._job_update(handle, launching, container_id=container_id)
            exec_id = await asyncio.to_thread(
                self.runtime.create_exec, container_id, entry.spec.container, secrets or {}
            )
            if self._metered(entry.spec.container):
                now, _, _ = await asyncio.to_thread(self.accounting.tick, self.clock())
                await asyncio.to_thread(
                    self.accounting.begin, handle.request_digest, project_identity(owner.key), now
                )
            await asyncio.to_thread(
                self.journal.change,
                handle,
                lambda e: replace(e, exec_id=exec_id, start_requested=True),
            )
            self._operation_started[handle.request_digest] = time.monotonic()
            admitted = self._admitted_at.pop(handle.request_digest, None)
            if self.telemetry is not None:
                self.telemetry.record(
                    "compute.job.execution_started",
                    component="execution_worker",
                    category="compute",
                    measurements={
                        "admission_to_execution_ms": None
                        if admitted is None
                        else (time.monotonic() - admitted) * 1000
                    },
                    **identities(handle),
                )
            stream = await asyncio.to_thread(self.runtime.start_exec, exec_id)
            self._streams[handle.request_digest] = stream
            await asyncio.to_thread(
                self.journal.change, handle, lambda e: replace(e, start_acknowledged=True)
            )
            await self._job_update(handle, JobState.RUNNING)
            await self._project_update(owner, ProjectState.RUNNING)
        return stream

    @observed("worker.job.execute", component="execution_worker")
    async def _execute(self, handle: JobHandle, owner: ProjectHandle, container: ContainerSpec) -> None:
        try:
            secrets = await self._credential_values(handle, container) if container.credentials else {}
            if secrets is None:
                return
            stream = await _settle(self._launch(handle, owner, secrets))
            if stream is None:
                return
            # A script result is private to its caller. Keep the bounded Job log for retrieval only.
            forward = self.forward_output and not container.docker_options.get("isolated_script")
            await _settle(asyncio.to_thread(self._consume, handle, stream, secrets, forward=forward))
            async with self._lock:
                await self._get_job(handle)
                await self._get_project(owner)
        except asyncio.CancelledError:
            await asyncio.to_thread(self.journal.mark_logs_incomplete, handle)
            raise
        except Exception as error:
            # Raw engine errors and command output are never diagnostics. Even
            # unexpected failure may follow an external effect; retain uncertainty.
            await asyncio.to_thread(self.journal.mark_logs_incomplete, handle)
            async with self._lock:
                entry = await asyncio.to_thread(self.journal.load, handle)
                if not entry.snapshot.state.terminal:
                    await self._job_update(
                        handle,
                        JobState.UNKNOWN,
                        error=_error("job_execution_uncertain", "Job execution requires reconciliation"),
                    )
                    if isinstance(error, ProviderError) and error.code == "exec_evidence_lost":
                        await self._protective_stop(owner, error.code)
        finally:
            stream = self._streams.pop(handle.request_digest, None)
            if stream is not None and hasattr(stream, "close"):
                await asyncio.to_thread(stream.close)

    async def _run(self, handle: JobHandle, owner: ProjectHandle, spec: JobSpec) -> None:
        """Run a Job's phases in order: pre transfers, its container operation, post transfers.

        A phase starts only after the previous one succeeded. The container operation ends the
        Job itself (see ``_get_job``) unless post transfers follow it; otherwise the last
        transfer phase records the Job's success.
        """
        if spec.pre_transfers and not await self._transfer(handle, owner, spec.pre_transfers, spec.links):
            return
        if spec.container is not None:
            await self._execute(handle, owner, spec.container)
            if not spec.post_transfers or not await self._operation_succeeded(handle):
                return
        if spec.post_transfers and not await self._transfer(handle, owner, spec.post_transfers):
            return
        await _settle(self._succeed(handle, owner))

    async def _operation_succeeded(self, handle: JobHandle) -> bool:
        """Whether the Job's container operation exited 0, waiting while it still runs."""
        try:
            while True:
                async with self._lock:
                    snapshot = await self._get_job(handle)
                    launched = (await asyncio.to_thread(self.journal.load, handle)).exec_id is not None
                if handle.request_digest in self._succeeded_operations:
                    return True
                if not launched or self._closing or snapshot.state is not JobState.RUNNING:
                    return False
                await asyncio.sleep(_OPERATION_EXIT_POLL_SECONDS)
        except Exception:
            async with self._lock:
                entry = await asyncio.to_thread(self.journal.load, handle)
                if not entry.snapshot.state.terminal:
                    await self._job_update(
                        handle,
                        JobState.UNKNOWN,
                        error=_error("job_execution_uncertain", "Job execution requires reconciliation"),
                    )
            return False

    @observed("worker.job.transfer", component="execution_worker")
    async def _transfer(
        self,
        handle: JobHandle,
        owner: ProjectHandle,
        transfers: tuple[ObjectTransfer, ...],
        links: ObjectLinks | None = None,
    ) -> bool:
        """Run one transfer phase of a Job, its ``links`` last; whether every part of it succeeded.

        A failed transfer fails the Job. Cancellation (a Project stop or worker shutdown)
        propagates: the stop has recorded the outcome already, and one left unrecorded becomes
        UNKNOWN on restart.
        """
        try:
            if not await _settle(self._begin_transfers(handle, owner)):
                return False
            try:
                artifacts = await self.transfers.run(handle, transfers, links)
            except KhaiError as error:
                await _settle(self._transfers_failed(handle, owner, error.info))
                return False
            finally:
                self._transferring.discard(handle.request_digest)
            await _settle(self._record_artifacts(handle, artifacts))
            return True
        except Exception:
            _LOGGER.exception("Job transfers failed unexpectedly")
            async with self._lock:
                await self._job_update(
                    handle,
                    JobState.UNKNOWN,
                    error=_error("job_transfer_uncertain", "Transfer outcome requires reconciliation"),
                )
            return False

    async def _begin_transfers(self, handle: JobHandle, owner: ProjectHandle) -> bool:
        async with self._lock:
            entry = await asyncio.to_thread(self.journal.load, handle)
            project = await asyncio.to_thread(self.projects.load, owner)
            if entry.snapshot.state.terminal or project.stop_kind or self._closing:
                return False
            if project.snapshot.state.terminal:
                await self._job_update(
                    handle,
                    JobState.FAILED,
                    error=_error("project_terminal", "Project ended before Job launch"),
                )
                return False
            await self._job_update(handle, JobState.RUNNING)
            await self._project_update(owner, ProjectState.RUNNING)
            self._transferring.add(handle.request_digest)
            return True

    async def _record_artifacts(self, handle: JobHandle, artifacts: tuple[ArtifactRef, ...]) -> None:
        """Keep the objects a transfer phase uploaded with its unfinished Job."""
        if not artifacts:
            return

        def add(entry: JobEntry) -> JobEntry:
            if entry.snapshot.state.terminal:
                return entry
            return replace(entry, artifacts=entry.artifacts + artifacts)

        async with self._lock:
            await asyncio.to_thread(self.journal.change, handle, add)

    async def _succeed(self, handle: JobHandle, owner: ProjectHandle) -> None:
        async with self._lock:
            await self._job_update(handle, JobState.SUCCEEDED, exit_code=0)
            await self._get_project(owner)

    async def _transfers_failed(self, handle: JobHandle, owner: ProjectHandle, error: ErrorInfo) -> None:
        async with self._lock:
            await self._job_update(handle, JobState.FAILED, error=error)
            await self._get_project(owner)

    def _consume(
        self, handle: JobHandle, stream: Iterator[bytes], secrets: Mapping[str, str] | None,
        *, forward: bool,
    ) -> None:
        """Keep the operation's output with its Job, ``secrets``' values masked (``_masked``), and with
        ``forward_output`` write it to this service's log too (``_forwarded``)."""
        stream = _masked(stream, (secrets or {}).values())
        if forward:
            stream = _forwarded(handle, stream)
        for chunk in stream:
            self.journal.append_logs(handle, chunk)

    async def _finish_accounting(self, handle: JobHandle, *, uncertain: bool = False) -> None:
        if self.accounting is None:
            return
        now, _, _ = await asyncio.to_thread(self.accounting.tick, self.clock())
        await asyncio.to_thread(self.accounting.finish, handle.request_digest, now, uncertain=uncertain)
        await self._observe_execution_timing(handle, uncertain=uncertain)

    async def _observe_execution_timing(self, handle: JobHandle, *, uncertain: bool = False) -> None:
        """Keep diagnostics failures separate from authoritative control-state handling."""
        try:
            await self._emit_execution_timing(handle, uncertain=uncertain)
        except Exception:
            # Diagnostics may fail; the control-state finish above remains authoritative.
            _LOGGER.warning("Worker execution timing could not be collected")
            if self.telemetry is not None:
                self.telemetry.record(
                    "collector.timing_failed",
                    component="execution_worker",
                    category="telemetry",
                    outcome="unavailable",
                    attributes={"error_code": "timing_collection_failed"},
                    **identities(handle),
                )

    async def _emit_execution_timing(self, handle: JobHandle, *, uncertain: bool = False) -> None:
        """Diagnostic elapsed time; authoritative intervals remain in WorkerAccounting."""
        if self.telemetry is None or handle.request_digest in self._timing_emitted:
            return
        started = self._operation_started.get(handle.request_digest)
        if started is not None:
            self._timing_pending.setdefault(
                handle.request_digest, (time.monotonic() - started, utc_now(), uncertain)
            )
        pending = self._timing_pending.get(handle.request_digest)
        elapsed = pending[0] if pending else None
        interval = None
        try:
            interval = await asyncio.to_thread(self.accounting.completed_interval, handle.request_digest)
            entry = await asyncio.to_thread(self.journal.load, handle)
        except KhaiError:
            self.telemetry.record(
                "compute.job.timing_unavailable",
                component="execution_worker",
                category="compute",
                outcome="unavailable",
                attributes={"unavailable_reason": "timing_evidence_unavailable"},
                **identities(handle),
            )
            return
        resources = entry.spec.container.resources if entry.spec and entry.spec.container else None
        devices = resources.gpu_devices if resources else ()
        gpu_count = None if devices == ("all",) else len(devices)
        accepted = True
        if elapsed is not None:
            event_id = self.telemetry.record(
                "compute.job.execution_timing",
                component="execution_worker",
                category="compute",
                event_id=f"job-timing:{handle.request_digest}",
                occurred_at=pending[1],
                measurements={"duration_ms": elapsed * 1000},
                attributes={"accounting_uncertain": pending[2], "measurement_source": "worker_monotonic"},
                **identities(handle),
            )
            accepted = event_id is not None and accepted
        if interval is not None and devices:
            seconds, interval_uncertain, ended_at = interval
            event_id = self.telemetry.record(
                "compute.job.gpu_accounting",
                component="execution_worker",
                category="compute",
                event_id=f"gpu-interval:{handle.request_digest}",
                occurred_at=datetime.fromtimestamp(ended_at, timezone.utc).isoformat(),
                measurements={
                    "gpu_execution_seconds": seconds,
                    "gpu_allocated_hours": None if gpu_count is None else gpu_count * seconds / 3600,
                },
                attributes={
                    "accounting_uncertain": interval_uncertain,
                    "measurement_source": "worker_accounting_journal",
                    "allocation_known": gpu_count is not None,
                },
                **identities(handle),
            )
            accepted = event_id is not None and accepted
        if elapsed is None:
            event_id = self.telemetry.record(
                "compute.job.timing_unavailable",
                component="execution_worker",
                category="compute",
                outcome="unavailable",
                measurements={"duration_ms": None},
                attributes={"unavailable_reason": "process_restarted"},
                **identities(handle),
            )
            accepted = event_id is not None and accepted
        if accepted:
            self._timing_emitted.add(handle.request_digest)
            self._operation_started.pop(handle.request_digest, None)
            self._timing_pending.pop(handle.request_digest, None)

    async def _account_project(self, handle: ProjectHandle) -> ProjectEntry:
        if self.accounting is None:
            entry = await asyncio.to_thread(self.projects.load, handle)
            return await self._project_update(handle, entry.snapshot.state, accounting_uncertain=True)
        try:
            now, _, _ = await asyncio.to_thread(self.accounting.tick, self.clock())
            elapsed, uncertain = await asyncio.to_thread(
                self.accounting.totals, project_identity(handle.key), now
            )
        except KhaiError as error:
            self.accounting = None
            self._accounting_error = error
            await self._stop_without_accounting()
        entry = await asyncio.to_thread(self.projects.load, handle)
        if entry.snapshot.state.terminal:
            return entry
        return await self._project_update(
            handle,
            entry.snapshot.state,
            execution_seconds=elapsed,
            accounting_uncertain=uncertain,
            error=entry.snapshot.error,
        )

    async def _budget_usage(self, spec: ProjectSpec) -> float:
        """Read one durable allowance across a group's Projects and generations."""
        entries = await asyncio.to_thread(self.projects.plan_entries, spec.key.scope, spec.key.plan_id)
        if spec.execution_budget_group is None:
            members = [entry for entry in entries if entry.handle.key == spec.key]
        else:
            members = [
                entry
                for entry in entries
                if entry.spec is not None
                and entry.handle.key.scope == spec.key.scope
                and entry.handle.key.target_id == spec.key.target_id
                and entry.handle.key.plan_id == spec.key.plan_id
                and entry.spec.execution_budget_group == spec.execution_budget_group
            ]
            if any(entry.spec.execution_budget_seconds != spec.execution_budget_seconds for entry in members):
                raise ConflictError("execution_budget_mismatch", "A shared execution allowance is immutable")
        try:
            now, _, _ = await asyncio.to_thread(self.accounting.tick, self.clock())
            total = 0.0
            for member in members:
                elapsed, _ = await asyncio.to_thread(
                    self.accounting.totals, project_identity(member.handle.key), now
                )
                total += elapsed
        except KhaiError as error:
            # Closed members remain part of the allowance: corrupt historical timing
            # must fence live siblings just as corrupt active timing does.
            self.accounting = None
            self._accounting_error = error
            await self._stop_without_accounting()
        return total

    async def _require_budget(self, spec: ProjectSpec) -> None:
        """Fence later admission even after all earlier group Projects closed."""
        if spec.execution_budget_seconds is not None:
            if await self._budget_usage(spec) >= spec.execution_budget_seconds:
                raise ConflictError(
                    "execution_budget_exhausted", "The shared execution allowance is exhausted"
                )

    async def _require_fresh_contact(self) -> None:
        """Recheck admission after any slow readiness or container operation."""
        now, contact, expired = await asyncio.to_thread(self.accounting.tick, self.clock())
        if expired or now - contact >= self.host_disconnect_timeout_seconds:
            await asyncio.to_thread(self.accounting.expire)
            raise ConflictError("host_contact_expired", "Reconnect the host before accepting work")

    async def _enforce_safeguards(self) -> None:
        try:
            now, contact, expired = await asyncio.to_thread(self.accounting.tick, self.clock())
        except KhaiError as error:
            self.accounting = None
            self._accounting_error = error
            await self._stop_without_accounting()
        expired = expired or now - contact >= self.host_disconnect_timeout_seconds
        if expired and not self._host_contact_lost:
            # Expiry also latches on a clock rollback, where the gap can be negative.
            _LOGGER.warning(
                "Host contact expired (last contact %.0fs ago, limit %.0fs); stopping every active Project",
                max(0.0, now - contact),
                self.host_disconnect_timeout_seconds,
            )
        elif not expired and self._host_contact_lost:
            _LOGGER.info("Host contact restored; new Projects may be prepared")
        self._host_contact_lost = expired
        if expired:
            await asyncio.to_thread(self.accounting.expire)
        entries = await asyncio.to_thread(self.projects.active_entries)
        # Fence EVERY Project before potentially slow/failing Docker operations.
        # A reconnect must not resurrect Projects skipped after one failed stop.
        for entry in entries:
            if expired and not entry.snapshot.state.terminal and not entry.stop_kind:
                await asyncio.to_thread(self.projects.request_stop, entry.handle, "cancel")
                await self._project_update(
                    entry.handle, ProjectState.STOP_REQUESTED, stop_reason="host_contact_expired"
                )
        if expired:
            # Stop intents for every affected Project are durable before a fresh
            # contact can admit future Projects. No engine call gates renewal.
            await asyncio.to_thread(
                self.accounting.acknowledge_expiry,
                contact,
                now,
                self.host_disconnect_timeout_seconds,
            )
        durable_failure = None
        for entry in entries:
            if entry.snapshot.state.terminal:
                continue
            for job in await self._project_jobs(entry.handle.key):
                if not job.snapshot.state.terminal:
                    try:
                        await self._get_job(job.handle)
                    except ProviderError as error:
                        # Missing engine observations are normalized by _get_job;
                        # its remaining failures must stay fatal after stop fences.
                        durable_failure = durable_failure or error
            entry = await self._account_project(entry.handle)
            budget = entry.spec.execution_budget_seconds if entry.spec else None
            used = await self._budget_usage(entry.spec) if budget is not None else 0.0
            if budget is not None and used >= budget and not entry.stop_kind:
                key = entry.handle.key
                _LOGGER.warning(
                    "Project %s/%s used its execution budget (%.0fs of %.0fs); stopping it",
                    key.plan_id,
                    key.project_id,
                    used,
                    budget,
                )
                await asyncio.to_thread(self.projects.request_stop, entry.handle, "cancel")
                await self._project_update(
                    entry.handle, ProjectState.STOP_REQUESTED, stop_reason="budget_exhausted"
                )
        failure = None
        for entry in await asyncio.to_thread(self.projects.active_entries):
            if entry.stop_kind and not entry.snapshot.state.terminal:
                try:
                    await self._stop_project(entry.handle, entry.stop_kind)
                except KhaiError as error:
                    if _engine_unavailable(error):
                        failure = error
                        try:
                            current = await asyncio.to_thread(self.projects.load, entry.handle)
                            if not current.snapshot.state.terminal:
                                await self._stop_pending(entry.handle, error.code)
                        except KhaiError as persistence_error:
                            durable_failure = durable_failure or persistence_error
                    else:
                        durable_failure = durable_failure or error
                    # Keep enforcing other Projects, even if one engine call fails.
        if durable_failure is not None:
            raise durable_failure
        if failure is not None:
            raise self._safeguard_retry() from None

    def _safeguard_retry(self) -> ProviderError:
        engine = "Sandbox" if self._requires_confirmed_removal else "Docker"
        return ProviderError(
            "worker_safeguard_retryable",
            f"{engine} safeguard observation will be retried",
            retryable=True,
        )

    @_accepted
    async def enforce_safeguards(self) -> None:
        """Worker-owned periodic budget/host-contact enforcement, including while disconnected."""
        self._ready()
        async with self._lock:
            self._ready()
            await self._enforce_safeguards()
            engine_unavailable = False
            durable_failure = None
            entries = list(await asyncio.to_thread(self.projects.active_entries))
            for handle in tuple(self._cleanup_pending.values()):
                try:
                    entries.append(await asyncio.to_thread(self.projects.load, handle))
                except NotFoundError:
                    self._cleanup_pending.pop(handle.request_digest, None)
            for entry in entries:
                if entry.snapshot.state.terminal:
                    if entry.handle.request_digest not in self._cleanup_pending:
                        continue
                try:
                    if entry.snapshot.state.terminal:
                        await self._cleanup_container(entry)
                    else:
                        await self._get_project(entry.handle)
                except KhaiError as error:
                    if _engine_unavailable(error):
                        engine_unavailable = True
                    else:
                        durable_failure = durable_failure or error
            if durable_failure is not None:
                raise durable_failure
            if engine_unavailable:
                raise self._safeguard_retry()

    @_accepted
    async def prune_finished_plans(self) -> int:
        """Delete from the journals every plan whose Projects all ended more than
        ``finished_plan_retention_seconds`` ago: its Jobs, the execution intervals of its Projects, then its
        Projects (in that order, so an interrupted prune is finished by the next one). A plan is kept
        while any of its containers awaits removal or any of its Jobs still has a task here. Returns
        how many plans were pruned.

        A pruned plan is unknown to this worker afterwards: if the host resumes it, its worker-side
        execution budget starts over and an earlier Job's identity is no longer recognized (the host
        keeps its own journals and treats a missing worker record as unknown, never as permission to
        run again)."""
        self._ready()
        async with self._lock:
            self._ready()
            finished_before = self.clock() - self.finished_plan_retention_seconds
            pruned = 0
            for projects in await asyncio.to_thread(self.projects.finished_plans, finished_before):
                if any(
                    entry.handle.request_digest in self._cleanup_pending
                    or entry.handle.request_digest in self._preparing
                    for entry in projects
                ):
                    continue
                keys = [entry.handle.key for entry in projects]
                running = False
                for key in keys:
                    for job in await self._project_jobs(key):
                        digest = job.handle.request_digest
                        running = running or digest in self._tasks or digest in self._streams
                if running:
                    continue
                jobs = await asyncio.to_thread(self.journal.forget_projects, keys)
                if self.accounting is not None:
                    await asyncio.to_thread(
                        self.accounting.forget_projects, [project_identity(key) for key in keys]
                    )
                plan = keys[0]
                count = await asyncio.to_thread(
                    self.projects.forget_plan, plan.scope, plan.plan_id, finished_before
                )
                if not count:
                    continue
                forget_removed = getattr(self.runtime, "forget_removed", None)
                if self._requires_confirmed_removal and callable(forget_removed):
                    await asyncio.to_thread(
                        forget_removed, ["khai-project-" + project_identity(key)[:40] for key in keys]
                    )
                pruned += 1
                _LOGGER.info(
                    "Pruned plan %s from the worker journals: %d Projects and %d Jobs, all ended "
                    "more than %.0f hours ago",
                    plan.plan_id,
                    count,
                    jobs,
                    self.finished_plan_retention_seconds / 3600,
                )
                if self.telemetry is not None:
                    self.telemetry.record(
                        "worker.journal.pruned",
                        component="execution_worker",
                        category="compute",
                        measurements={"projects": count, "jobs": jobs},
                        plan_id=plan.plan_id,
                    )
            return pruned

    @_accepted
    async def record_host_contact(self, observed_at: float | None = None) -> None:
        """Persist ordered pong observations independently of slow container work.

        A true gap remains latched until the safeguard pass fences all Projects.
        Only its successful fence pass can clear that latch for future Projects.
        """
        self._ready()
        observed_at = self.clock() if observed_at is None else observed_at
        async with self._contact_lock:
            self._ready()
            await asyncio.to_thread(
                self.accounting.contact, observed_at, self.host_disconnect_timeout_seconds
            )

    async def lookup(self, key: JobKey, submission_key: str) -> JobHandle | None:
        """Find accepted Job execution identity without inferring unknown delivery."""
        self._scope(key)
        self._ready()
        handle = await asyncio.to_thread(self.journal.lookup, key, submission_key)
        if handle is not None:
            decision = await asyncio.to_thread(self.journal.worker_admission, handle)
            if decision is not None and decision.state is JobAdmissionState.REJECTED:
                return None
        return handle

    @_accepted
    async def get(self, handle: JobHandle) -> JobSnapshot:
        """Reconcile and return the observed Job execution state."""
        self._scope(getattr(handle, "key", None))
        self._ready()
        async with self._lock:
            self._ready()
            return await self._get_job(handle)

    async def _get_job(self, handle: JobHandle) -> JobSnapshot:
        entry = await asyncio.to_thread(self.journal.load, handle)
        if entry.snapshot.state.terminal:
            return entry.snapshot
        if handle.request_digest in self._failed_tasks:
            raise ProviderError("job_persistence_uncertain", "Job execution evidence could not be persisted")
        if handle.request_digest in self._succeeded_operations:
            # The Job's task runs its post transfers and records the outcome.
            return entry.snapshot
        if entry.exec_id is None:
            if handle.request_digest in self._tasks:
                return entry.snapshot
            if entry.spec is not None and entry.spec.container is None:
                cut_off = _error("job_transfer_uncertain", "The transfers were interrupted", retryable=True)
                return (await self._job_update(handle, JobState.FAILED, error=cut_off)).snapshot
            interrupted = (
                _error("job_transfer_uncertain", "Interrupted transfers are never resumed")
                if entry.spec is not None and entry.spec.pre_transfers
                else _error("job_start_uncertain", "Interrupted Job admission requires Project cancellation")
            )
            return (await self._job_update(handle, JobState.UNKNOWN, error=interrupted)).snapshot
        try:
            observed = await asyncio.to_thread(self.runtime.inspect_exec, entry.exec_id)
        except ProviderError as error:
            code = "exec_evidence_lost" if error.code == "exec_evidence_lost" else "job_completion_unknown"
            return (
                await self._job_update(
                    handle,
                    JobState.UNKNOWN,
                    error=_error(code, "Job completion evidence is unavailable"),
                )
            ).snapshot
        if observed.container_id != entry.snapshot.container_id:
            raise ConflictError("exec_identity_conflict", "Engine operation belongs to another container")
        if observed.running:
            await asyncio.to_thread(
                self.journal.change, handle, lambda e: replace(e, start_acknowledged=True)
            )
            return (await self._job_update(handle, JobState.RUNNING)).snapshot
        if not entry.start_acknowledged or observed.exit_code is None:
            return (
                await self._job_update(
                    handle,
                    JobState.UNKNOWN,
                    error=_error(
                        "job_start_uncertain",
                        "Missing start acknowledgement cannot prove Job completion",
                    ),
                )
            ).snapshot
        await self._finish_accounting(handle)
        if observed.exit_code == 0:
            return await self._operation_exited_zero(handle, entry)
        if entry.cancel_intent:
            return (
                await self._job_update(
                    handle, JobState.CANCELLED, exit_code=observed.exit_code, cancel_requested=True
                )
            ).snapshot
        return (
            await self._job_update(
                handle,
                JobState.FAILED,
                exit_code=observed.exit_code,
                error=_error("operation_failed", "Container operation returned a nonzero exit code"),
            )
        ).snapshot

    async def _operation_exited_zero(self, handle: JobHandle, entry: JobEntry) -> JobSnapshot:
        """End the Job with its container operation, unless its post transfers still follow."""
        if entry.spec is None or not entry.spec.post_transfers:
            return (await self._job_update(handle, JobState.SUCCEEDED, exit_code=0)).snapshot
        if handle.request_digest in self._tasks:
            self._succeeded_operations.add(handle.request_digest)
            return entry.snapshot
        # The task ended first, by a worker restart or an execution failure.
        interrupted = _error("job_transfer_uncertain", "Post transfers never start once the Job's task ended")
        return (await self._job_update(handle, JobState.UNKNOWN, error=interrupted)).snapshot

    async def result(self, handle: JobHandle) -> JobResult | None:
        """Return a terminal generic Job result without inventing CV artifacts."""
        snapshot = await self.get(handle)
        if not snapshot.state.terminal:
            return None
        # A Job reports as artifacts only the objects its transfers uploaded. No CV-specific
        # output schema or Storage Controller is fabricated here.
        entry = await asyncio.to_thread(self.journal.load, handle)
        return JobResult(
            handle=handle,
            state=snapshot.state,
            exit_code=snapshot.exit_code,
            error=snapshot.error,
            artifacts=entry.artifacts,
        )

    @_accepted
    @observed("worker.job.cancel", component="execution_worker")
    async def cancel(self, handle: JobHandle) -> JobSnapshot:
        """Ask the Job's operation to end at its next safe point (``ContainerSpec.cancel_file``).

        The snapshot confirms no end: the operation goes on until it sees the file. A Job whose container
        names no such file is refused, without stopping its Project.
        """
        self._scope(getattr(handle, "key", None))
        self._ready()
        async with self._lock:
            self._ready()
            entry = await asyncio.to_thread(self.journal.load, handle)
            container = entry.spec.container if entry.spec is not None else None
            if container is None or container.cancel_file is None:
                raise CapabilityError(
                    "job_cancel_unsupported",
                    "The Job's operation cannot be asked to end; cancel the Project",
                )
            snapshot = await self._get_job(handle)
            if snapshot.state.terminal:
                return snapshot
            # Saved first: from now on an exit code other than 0 means that the Job was cancelled.
            await asyncio.to_thread(self.journal.request_cancel, handle)
            await asyncio.to_thread(self.launch_policy.create_file, container, container.cancel_file)
            asked = await self._job_update(
                handle, snapshot.state, error=snapshot.error, cancel_requested=True
            )
            return asked.snapshot

    async def logs(self, handle: JobHandle, *, tail: int = 100, max_bytes: int = 65536) -> JobLogs:
        """Read bounded protected Job output from the worker journal."""
        self._scope(getattr(handle, "key", None))
        self._ready()
        return await asyncio.to_thread(self.journal.logs, handle, tail=tail, max_bytes=max_bytes)

    async def progress(self, handle: JobHandle) -> str | None:
        """The newest line that the Job's operation wrote about how far it is
        (``ContainerSpec.progress_file``)."""
        self._scope(getattr(handle, "key", None))
        self._ready()
        entry = await asyncio.to_thread(self.journal.load, handle)
        container = entry.spec.container if entry.spec is not None else None
        if container is None or container.progress_file is None:
            return None
        return await asyncio.to_thread(
            self.launch_policy.last_line, container, container.progress_file, MAX_PROGRESS_CHARS
        )

    # ---- the scripts of an agent -------------------------------------------------------------------------
    @_accepted
    async def open_sandbox(self, handle: ProjectHandle) -> bool:
        """Make the sandbox of a ready Project; whether it can be used. Ask again until it can."""
        sandboxes = self._sandboxes(handle)
        async with self._lock:
            self._ready()
            entry = await self._active_project(handle)
            container = entry.spec.container
            if not entry.sandbox_requested:
                await self._require_fresh_contact()
                await asyncio.to_thread(self.launch_policy.validate, container)
                await asyncio.to_thread(
                    self.projects.change, handle, lambda old: replace(old, sandbox_requested=True)
                )
            return sandboxes.open(handle, self.launch_policy.mounted(container))

    async def run_code(self, handle: ProjectHandle, code: CodeRun) -> CodeResult:
        """Start a script in the Project's sandbox, once for its id; what is known of it."""
        sandboxes = self._sandboxes(handle)
        await self._active_project(handle)
        return sandboxes.run(handle, code)

    async def get_code(self, handle: ProjectHandle, run_id: str) -> CodeResult:
        """What is known of a script, or why it could not run."""
        return self._sandboxes(handle).result(handle, run_id)

    async def read_file(self, handle: ProjectHandle, part: FilePart) -> bytes:
        """One part of a file, as a script in the Project's sandbox would read it."""
        sandboxes = self._sandboxes(handle)
        await self._active_project(handle)
        return await sandboxes.read(handle, part)

    def _sandboxes(self, handle: ProjectHandle) -> "WorkerSandboxes":
        self._scope(getattr(handle, "key", None))
        self._ready()
        if self.sandboxes is None:
            raise CapabilityError(
                "sandboxes_unsupported", "This worker has no OpenShell for the scripts of agents"
            )
        return self.sandboxes

    async def _active_project(self, handle: ProjectHandle) -> ProjectEntry:
        """A Project whose container runs, and which nobody has asked to stop."""
        entry = await asyncio.to_thread(self.projects.load, handle)
        if entry.stop_kind or entry.snapshot.state.terminal:
            raise ConflictError("project_stopping", "The Project has ended, or is being stopped")
        if entry.snapshot.state not in (ProjectState.READY, ProjectState.RUNNING):
            raise ConflictError("project_not_ready", "Project container is not running")
        return entry

    def _sandbox_gone(self, entry: ProjectEntry) -> bool:
        """Whether nothing is left of the sandbox of a Project that ends. Asking begins its deletion. Only a
        Project that asked for one ever waits here."""
        if not entry.sandbox_requested:
            return True
        if self.sandboxes is not None:
            return self.sandboxes.gone(entry.handle)
        if entry.handle.request_digest not in self._sandboxes_unknown:
            self._sandboxes_unknown.add(entry.handle.request_digest)
            _LOGGER.warning(
                "Project %s/%s had a sandbox, and this worker finds no OpenShell any more:"
                " the sandbox may still be there",
                entry.handle.key.plan_id,
                entry.handle.key.project_id,
            )
        return True

    def _close_runtime(self) -> None:
        """Defer SDK close until image-only I/O stops using its client."""
        with self._pull_io_lock:
            if self._live_pulls:
                self._close_runtime_after_pulls = True
                return
        self.runtime.close()

    @_accepted
    async def shutdown(self) -> None:
        """Disconnect readers and retain execution evidence through runtime shutdown."""
        if self._closing and self._guard is None:
            return
        async with self._lock:
            # All accepted engine mutations finish and persist before the
            # ownership lock or runtime connection can be released.
            self._closing = True
        failed = False
        try:
            if self._preparing:
                preparing = tuple(self._preparing.values())
                for task in preparing:
                    task.cancel()
                await asyncio.gather(*preparing, return_exceptions=True)
            pulls = tuple(one.task for one in self._image_pulls.values())
            for task in pulls:  # Docker may go on with the download; nothing here waits for it
                task.cancel()
            await asyncio.gather(*pulls, return_exceptions=True)
            streams = tuple(self._streams.items())
            interrupted = False
            if streams and self._requires_confirmed_removal:
                interrupt = getattr(self.runtime, "interrupt_streams", None)
                if callable(interrupt):
                    try:
                        await asyncio.to_thread(interrupt)
                        interrupted = True
                    except Exception:
                        failed = True
            for digest, stream in streams:
                try:
                    for entry in await asyncio.to_thread(self.journal.entries):
                        if entry.handle.request_digest == digest:
                            await asyncio.to_thread(self.journal.mark_logs_incomplete, entry.handle)
                    # A synchronous SDK generator cannot be closed while executing.
                    # After interruption its reader owns close() in _execute's finally.
                    if not interrupted and hasattr(stream, "close"):
                        await asyncio.to_thread(stream.close)
                except Exception:
                    failed = True
            if self._tasks:
                _, pending = await asyncio.wait(tuple(self._tasks.values()), timeout=5)
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
            if self.sandboxes is not None:
                await self.sandboxes.close()
            try:
                await asyncio.to_thread(self._close_runtime)
            except Exception:
                failed = True
        finally:
            # Disconnection pauses and checkpoints the active window. It never
            # reports Project completion while owned containers may survive.
            try:
                if self._resource_finish_retry is not None:
                    self._resource_finish_retry.cancel()
                    await asyncio.gather(self._resource_finish_retry, return_exceptions=True)
                await self._resource_observe("close")
            finally:
                if self._guard is not None:
                    self._guard.close()
                    self._guard = None
        if failed:
            raise ProviderError(
                "worker_shutdown_incomplete", "Worker disconnected with incomplete cleanup evidence"
            )
