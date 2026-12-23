# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The worker safeguards: fresh-contact and budget enforcement run periodically
against the journal. Methods on ``ExecutionWorker``; the class mixes this in."""


import asyncio
import logging

from khai.core.contracts.compute_projects import (
    ProjectState,
)
from khai.core.errors import (
    ConflictError,
    KhaiError,
    NotFoundError,
    ProviderError,
)
from khai.integrations.compute.projects import project_identity
from khai.integrations.compute.workers.entrypoint.helpers import (
    _accepted,
    _engine_unavailable,
)

_LOGGER = logging.getLogger(__name__)

class _Safeguards:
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
            raise ProviderError(
                "worker_safeguard_retryable",
                "Docker safeguard observation will be retried",
                retryable=True,
            ) from None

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
                raise ProviderError(
                    "worker_safeguard_retryable",
                    "Docker safeguard observation will be retried",
                    retryable=True,
                )

    @_accepted
    async def prune_finished_plans(self) -> int:
        """Delete from the journals every plan whose Projects all ended more than
        ``finished_plan_retention_seconds`` ago: its Jobs, the GPU intervals of its Projects, then its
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
