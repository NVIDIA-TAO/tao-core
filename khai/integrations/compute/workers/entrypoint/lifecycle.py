# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The worker lifecycle: startup, state-file sharing and the project/job journal updates.
Methods on ``ExecutionWorker``; the class mixes this in."""


import asyncio
import logging
import os
import stat
from dataclasses import replace
from typing import TYPE_CHECKING

from khai.core.contracts.compute_projects import (
    ProjectHandle,
    ProjectKey,
    ProjectSnapshot,
    ProjectState,
)
from khai.core.contracts.jobs import (
    JobHandle,
    JobKey,
    JobSnapshot,
    JobState,
)
from khai.core.errors import (
    ConflictError,
    KhaiError,
    ProviderError,
    ValidationError,
)
from khai.integrations.compute.journal import JobEntry, utc_now
from khai.integrations.compute.projects import (
    ProjectEntry,
    project_identity,
)
from khai.integrations.compute.telemetry import (
    job_state,
    project_profile,
    project_state,
)
from khai.integrations.compute.workers.runtime import ContainerObservation
from khai.integrations.telemetry.resources import asyncio_tasks

if TYPE_CHECKING:
    pass


from khai.integrations.compute.workers.entrypoint.helpers import (
    STATE_FILE_MODE,
    _accepted,
    _engine_unavailable,
    _log_job_change,
    _log_project_change,
)

_LOGGER = logging.getLogger(__name__)

class _Lifecycle:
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
        import fcntl  # optional: POSIX file locking on the worker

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
                    and entry.spec.container.resources.gpu_devices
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
        # Recover actual Docker state before accepting new operations. Nothing is
        # re-executed merely because its acknowledgement or output was lost.
        recovery_failure = None
        for project in await asyncio.to_thread(self.projects.entries):
            try:
                if project.snapshot.state.terminal:
                    await self._cleanup_container(project)
                elif project.stop_kind:
                    await self._stop_project(project.handle, project.stop_kind)
                else:
                    await self._get_project(project.handle)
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
        # Recover the latest committed evidence if a previous process ended
        # between the control-state commit and diagnostic enqueue.
        for entry in projects:
            project_profile(self.telemetry, entry)
            project_state(self.telemetry, entry.snapshot, entry.snapshot.state)
        for entry in jobs:
            job_state(self.telemetry, entry.snapshot, entry.snapshot.state)
            if entry.start_requested and entry.snapshot.state.terminal and self.accounting is not None:
                await self._observe_execution_timing(entry.handle)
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
        )
        # What the event loop was doing when the accounting write stalled (a hung Job, a blocked
        # thread): each task's stack names where.
        for text in asyncio_tasks():
            _LOGGER.error("Worker accounting unavailable; a task is still running:\n%s", text)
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

    @staticmethod
    def _labels(handle: ProjectHandle) -> dict[str, str]:
        return {"khai.project": project_identity(handle.key), "khai.profile": handle.request_digest}

    def _owned(
        self, handle: ProjectHandle, observation: ContainerObservation, expected_image: str | None = None
    ) -> None:
        if not isinstance(observation, ContainerObservation):
            raise ProviderError(
                "invalid_container_observation", "Container runtime returned invalid evidence"
            )
        if any(observation.labels.get(k) != v for k, v in self._labels(handle).items()):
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

    async def _job_update(
        self, handle: JobHandle, state: JobState, mark: str | None = None, **fields
    ) -> JobEntry:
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
                if mark is None:
                    return old
                return replace(old, marks={**(old.marks or {}), mark: self.clock()})
            values = {
                "state": state,
                "version": old.snapshot.version + 1,
                "updated_at": max(utc_now(), old.snapshot.updated_at),
                "error": None,
                **fields,
            }
            entry = replace(old, snapshot=replace(old.snapshot, **values))
            if mark is not None:
                entry = replace(entry, marks={**(entry.marks or {}), mark: self.clock()})
            return entry

        entry = await asyncio.to_thread(self.journal.change, handle, update)
        if previous and entry.snapshot.state is not previous[-1]:
            _log_job_change(entry.snapshot, previous[-1])
        if prior_snapshots and entry.snapshot != prior_snapshots[-1]:
            job_state(self.telemetry, entry.snapshot, previous[-1])
        return entry
