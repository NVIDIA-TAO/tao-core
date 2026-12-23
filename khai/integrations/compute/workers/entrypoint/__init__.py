# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Target-side Project container and Job executor; no CV implementation is imported.

``ExecutionWorker`` composes the section mixins in this package (lifecycle, projects, jobs,
transfers, accounting, safeguards, results); its own body keeps the construction and the
resource-monitor hooks whose retry constants tests patch on this module.
"""

import asyncio
import logging
import math
import os
import stat
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from khai.core.contracts.compute_projects import ProjectHandle
from khai.core.contracts.scope import AccessScope
from khai.core.errors import CapabilityError, KhaiError, ProviderError, ValidationError
from khai.core.telemetry import TelemetryRecorder
from khai.integrations.compute.journal import JobJournal
from khai.integrations.compute.projects import ProjectJournal
from khai.integrations.compute.workers.accounting import WorkerAccounting
from khai.integrations.compute.workers.policy import LaunchPolicy
from khai.integrations.compute.workers.runtime import ContainerRuntime
from khai.integrations.compute.workers.settings import (
    DEFAULT_FINISHED_PLAN_RETENTION_SECONDS,
    MAX_FINISHED_PLAN_RETENTION_SECONDS,
    MIN_FINISHED_PLAN_RETENTION_SECONDS,
)

if TYPE_CHECKING:
    from khai.integrations.compute.workers.transfers import WorkerTransfers
    from khai.integrations.telemetry.resource_monitoring import ResourceMonitoring

from khai.integrations.compute.workers.entrypoint.accounting import _Accounting
from khai.integrations.compute.workers.entrypoint.helpers import (  # noqa: F401  (kept importable here)
    _OPERATION_EXIT_POLL_SECONDS,
    JOB_OUTPUT,
    MAX_OUTPUT_LINE_CHARS,
    MAX_OUTPUT_LINES_PER_MINUTE,
    STATE_DIRECTORY_MODE,
    STATE_FILE_MODE,
    CredentialResolver,
    _accepted,
    _engine_unavailable,
    _error,
    _forwarded,
    _log_job_change,
    _log_project_change,
    _mount_token,
    _settle,
    _shared_with_this_account,
)
from khai.integrations.compute.workers.entrypoint.jobs import _Jobs
from khai.integrations.compute.workers.entrypoint.lifecycle import _Lifecycle
from khai.integrations.compute.workers.entrypoint.projects import _Projects
from khai.integrations.compute.workers.entrypoint.results import _Results
from khai.integrations.compute.workers.entrypoint.safeguards import _Safeguards
from khai.integrations.compute.workers.entrypoint.transfers import _Transfers

_LOGGER = logging.getLogger(__name__)
_RESOURCE_HOOK_TIMEOUT_SECONDS = 10.0
_RESOURCE_FINISH_RETRY_SECONDS = 1.0


class ExecutionWorker(
    _Lifecycle, _Projects, _Jobs, _Transfers, _Accounting, _Safeguards, _Results
):
    """Reuse one explicit container for all of a Project's Runs and Jobs.

    One Job executes at a time in a Project container. Closing an idle Project
    or cancelling the Project stops its container; a Job never restarts/stops
    it. Job-only cancellation is explicitly unsupported. WorkerService exposes
    these methods through the configured local or remote worker channel.

    A Job runs up to three phases in order: its pre transfers, its container
    operation, then its post transfers, each phase only after the previous one
    succeeded. Transfers run through ``transfers`` in this service, outside the
    container, but within the Project's lifecycle: the Job is the Project's one
    active Job throughout and stops with the Project. Transfers are never resumed
    or started after a worker restart: a Job interrupted in a transfer phase, or
    whose container operation ends after a restart with post transfers pending,
    becomes UNKNOWN.

    A container operation with credentials (``ContainerSpec.credentials``) gets their values from
    ``credentials``, which asks the host for each when the operation starts (bound to
    ``WorkerConnection.resolve_credential`` once the connection exists). The values go only into
    that operation's ``docker exec`` environment, never into a journal or a log; a refused or
    unanswered one fails the Job before its operation starts. A worker without ``credentials``
    refuses such Jobs (``credentials_unsupported``).

    A container operation's output (its stdout and stderr) is kept with its Job, bounded (``logs``),
    and with ``forward_output`` also written to this service's log line by line (``JOB_OUTPUT``,
    ``_forwarded``), so ``journalctl -u khai-worker`` shows it next to the Job's states: each line
    after the Job's ids, as a terminal would show it (a line a progress bar redrew, its last state;
    no colour codes), cut at ``MAX_OUTPUT_LINE_CHARS``, at most ``MAX_OUTPUT_LINES_PER_MINUTE`` a
    minute per Job (the rest counted), and the operation's credential values masked.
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
        self._close_runtime_after_pulls = False
        self._deferred_close_failed = False
        self.telemetry = telemetry
        self.resource_monitor = resource_monitor
        self._resource_failures: set[str] = set()
        self._pending_resource_finishes: set[str] = set()
        self._resource_finish_retry: asyncio.Task | None = None
        self.runtime = runtime
        self.launch_policy = launch_policy
        self.transfers = transfers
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
