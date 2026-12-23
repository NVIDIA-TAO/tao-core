# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A Job's pre and post transfers and artifact recording around its container
operation. Methods on ``ExecutionWorker``; the class mixes this in."""


import asyncio
import logging
from collections.abc import Iterator, Mapping
from dataclasses import replace

from khai.core.contracts.artifacts import ArtifactRef
from khai.core.contracts.compute_projects import (
    ProjectHandle,
    ProjectState,
)
from khai.core.contracts.jobs import (
    JobHandle,
    JobState,
    ObjectTransfer,
)
from khai.core.errors import (
    ErrorInfo,
    KhaiError,
)
from khai.integrations.compute.journal import JobEntry
from khai.integrations.compute.telemetry import observed
from khai.integrations.compute.workers.entrypoint.helpers import (
    _error,
    _forwarded,
    _settle,
)

_LOGGER = logging.getLogger(__name__)

class _Transfers:
    @observed("worker.job.transfer", component="execution_worker")
    async def _transfer(
        self,
        handle: JobHandle,
        owner: ProjectHandle,
        transfers: tuple[ObjectTransfer, ...],
        begin: str,
    ) -> bool:
        """Run one transfer phase of a Job; whether every transfer of it succeeded.

        A failed transfer fails the Job. Cancellation (a Project stop or worker shutdown)
        propagates: the stop has recorded the outcome already, and one left unrecorded becomes
        UNKNOWN on restart. ``begin`` marks when the phase started.
        """
        try:
            if not await _settle(self._begin_transfers(handle, owner, mark=begin)):
                return False
            try:
                artifacts = await self.transfers.run(handle, transfers)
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

    async def _begin_transfers(
        self, handle: JobHandle, owner: ProjectHandle, mark: str | None = None
    ) -> bool:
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
            await self._job_update(handle, JobState.RUNNING, mark=mark)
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
        self, handle: JobHandle, stream: Iterator[bytes], secrets: Mapping[str, str] | None = None
    ) -> None:
        """Keep the operation's output with its Job, and with ``forward_output`` write it to this
        service's log too, ``secrets``' values masked (``_forwarded``)."""
        if self.forward_output:
            stream = _forwarded(handle, stream, (secrets or {}).values())
        for chunk in stream:
            self.journal.append_logs(handle, chunk)
