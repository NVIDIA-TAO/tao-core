# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execution timing diagnostics and budget accounting: elapsed-time emission and
allowance enforcement. Methods on ``ExecutionWorker``; the class mixes this in."""


import asyncio
import logging
import time
from datetime import datetime, timezone

from khai.core.contracts.compute_projects import (
    ProjectHandle,
    ProjectSpec,
)
from khai.core.contracts.jobs import (
    JobHandle,
)
from khai.core.errors import (
    ConflictError,
    KhaiError,
)
from khai.integrations.compute.journal import utc_now
from khai.integrations.compute.projects import (
    ProjectEntry,
    project_identity,
)
from khai.integrations.compute.telemetry import (
    identities,
)

_LOGGER = logging.getLogger(__name__)

class _Accounting:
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
        if interval is not None:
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
