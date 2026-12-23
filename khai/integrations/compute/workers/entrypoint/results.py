# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Job reads and termination: lookups, snapshots and results, timing, cancellation,
logs and shutdown. Methods on ``ExecutionWorker``; the class mixes this in."""


import asyncio
import json
from dataclasses import replace
from datetime import datetime
from typing import TYPE_CHECKING

from khai.core.contracts.jobs import (
    JobAdmissionState,
    JobHandle,
    JobKey,
    JobLogs,
    JobResult,
    JobSnapshot,
    JobState,
    JobTiming,
)
from khai.core.errors import (
    CapabilityError,
    ConflictError,
    ProviderError,
)
from khai.integrations.compute.journal import JobEntry

if TYPE_CHECKING:
    pass


from khai.integrations.compute.workers.entrypoint.helpers import (
    _accepted,
    _error,
)


class _Results:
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
            interrupted = (
                _error("job_transfer_uncertain", "Interrupted transfers are never resumed")
                if entry.spec is not None and (entry.spec.pre_transfers or entry.spec.container is None)
                else _error("job_start_uncertain", "Interrupted Job admission requires Project cancellation")
            )
            return (await self._job_update(handle, JobState.UNKNOWN, error=interrupted)).snapshot
        try:
            observed = await asyncio.to_thread(self.runtime.inspect_exec, entry.exec_id)
        except ProviderError:
            return (
                await self._job_update(
                    handle,
                    JobState.UNKNOWN,
                    error=_error("job_completion_unknown", "Job completion evidence is unavailable"),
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
                    handle,
                    JobState.CANCELLED,
                    exit_code=observed.exit_code,
                    cancel_requested=True,
                    mark="ran_end",
                )
            ).snapshot
        return (
            await self._job_update(
                handle,
                JobState.FAILED,
                exit_code=observed.exit_code,
                error=_error("operation_failed", "Container operation returned a nonzero exit code"),
                mark="ran_end",
            )
        ).snapshot

    async def _operation_exited_zero(self, handle: JobHandle, entry: JobEntry) -> JobSnapshot:
        """End the Job with its container operation, unless its post transfers still follow."""
        if entry.spec is None or not entry.spec.post_transfers:
            return (
                await self._job_update(handle, JobState.SUCCEEDED, exit_code=0, mark="ran_end")
            ).snapshot
        if handle.request_digest in self._tasks:
            await asyncio.to_thread(
                self.journal.change,
                handle,
                lambda e: (
                    e
                    if e.snapshot.state.terminal
                    else replace(e, marks={**(e.marks or {}), "ran_end": self.clock()})
                ),
            )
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
        result = JobResult(
            handle=handle,
            state=snapshot.state,
            exit_code=snapshot.exit_code,
            error=snapshot.error,
            artifacts=entry.artifacts,
            timing=self._job_timing(entry),
        )
        if result.timing is not None:
            for _ in range(3):  # the size of the result that reports it, settled by re-measuring
                measured = len(
                    json.dumps(
                        result.to_dict(), sort_keys=True, separators=(",", ":")
                    ).encode()
                )
                if result.timing.result_bytes == measured:
                    break
                result = replace(result, timing=replace(result.timing, result_bytes=measured))
        return result

    def _job_timing(self, entry: JobEntry) -> JobTiming | None:
        """The phase durations ``entry``'s marks measure (``JobResult.timing``), and the
        request's and result's canonical JSON sizes; None when the Job recorded no marks
        (one journaled before marks existed)."""
        marks = entry.marks or {}
        if not marks:
            return None

        def between(first: str, last: str) -> int | None:
            if marks.get(first) is None or marks.get(last) is None:
                return None
            return max(0, round((marks[last] - marks[first]) * 1000))

        admitted = marks.get("admitted")
        if admitted is None:
            try:
                admitted = datetime.fromisoformat(entry.snapshot.created_at).timestamp()
            except (ValueError, TypeError):
                admitted = None
        first_phase = next(
            (
                name
                for name in ("staged_begin", "started_begin", "ran_begin", "published_begin")
                if name in marks
            ),
            None,
        )
        request_bytes = (
            None
            if entry.spec is None
            else len(
                json.dumps(
                    entry.spec.to_dict(), sort_keys=True, separators=(",", ":")
                ).encode()
            )
        )
        return JobTiming(
            queued_ms=(
                None
                if admitted is None or first_phase is None
                else max(0, round((marks[first_phase] - admitted) * 1000))
            ),
            staged_ms=between("staged_begin", "staged_end"),
            started_ms=between("started_begin", "started_end"),
            ran_ms=between("ran_begin", "ran_end"),
            published_ms=between("published_begin", "published_end"),
            request_bytes=request_bytes,
            result_bytes=None,
        )

    async def cancel(self, handle: JobHandle) -> JobSnapshot:
        """Reject unsupported Job-only cancellation without stopping its Project."""
        self._scope(getattr(handle, "key", None))
        self._ready()
        await asyncio.to_thread(self.journal.load, handle)
        raise CapabilityError(
            "job_cancel_unsupported", "Cancel the Project; job-only cancellation is unsupported"
        )

    async def logs(self, handle: JobHandle, *, tail: int = 100, max_bytes: int = 65536) -> JobLogs:
        """Read bounded protected Job output from the worker journal."""
        self._scope(getattr(handle, "key", None))
        self._ready()
        return await asyncio.to_thread(self.journal.logs, handle, tail=tail, max_bytes=max_bytes)

    def _close_runtime(self) -> None:
        """Defer SDK close until image-only I/O stops using its client."""
        with self._pull_io_lock:
            if self._live_pulls:
                self._close_runtime_after_pulls = True
                return
        self.runtime.close()

    @_accepted
    async def shutdown(self) -> None:
        """Disconnect log readers without stopping Project containers or claiming cancellation."""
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
            for digest, stream in tuple(self._streams.items()):
                try:
                    for entry in await asyncio.to_thread(self.journal.entries):
                        if entry.handle.request_digest == digest:
                            await asyncio.to_thread(self.journal.mark_logs_incomplete, entry.handle)
                    if hasattr(stream, "close"):
                        await asyncio.to_thread(stream.close)
                except Exception:
                    failed = True
            if self._tasks:
                _, pending = await asyncio.wait(tuple(self._tasks.values()), timeout=5)
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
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
