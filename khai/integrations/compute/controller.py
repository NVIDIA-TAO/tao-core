# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Durable compute coordination through independently configured target plugins."""

import asyncio
from collections.abc import Mapping
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from uuid import uuid4

from khai.core.contracts.compute_projects import (
    ProjectHandle,
    ProjectKey,
    ProjectSnapshot,
    ProjectSpec,
    project_key,
)
from khai.core.contracts.jobs import (
    JobAdmission,
    JobAdmissionState,
    JobHandle,
    JobKey,
    JobLogs,
    JobResult,
    JobSnapshot,
    JobSpec,
    JobState,
    job_handle,
)
from khai.core.contracts.scope import AccessScope
from khai.core.errors import CapabilityError, ConflictError, KhaiError, ProviderError, ValidationError
from khai.core.interfaces.compute import ComputePort
from khai.integrations.compute.delivery import (
    RequestNotAdmittedError,
    RequestNotSentCancelled,
    RequestNotSentError,
    error_from_info,
)
from khai.integrations.compute.journal import JobEntry, JobJournal, SubmissionState
from khai.integrations.compute.projects import ProjectEntry, ProjectJournal


class ComputeController:
    """Record intent before external effects and preserve exact submission identity.

    A controller has an explicitly configured owner/workspace and target map.
    This does not authenticate an end user. Composition binds that identity to
    its trusted caller; plugins enforce the configured worker transport policy.
    No planning, CV payload interpretation or artifact publication happens here.
    Job and Project journals must use separate files. Project admission guards
    serialize local bookkeeping across controllers without locking remote I/O.
    """

    def __init__(
        self,
        *,
        scope: AccessScope,
        plugins: Mapping[str, ComputePort],
        journal: JobJournal,
        projects: ProjectJournal | None = None,
    ) -> None:
        if (
            not isinstance(scope, AccessScope)
            or not isinstance(plugins, Mapping)
            or not plugins
            or not isinstance(journal, JobJournal)
        ):
            raise ValidationError(
                "invalid_compute_config", "Compute scope and target plugins are required"
            )
        if any(
            not isinstance(name, str)
            or not name.strip()
            or "\x00" in name
            or not isinstance(plugin, ComputePort)
            for name, plugin in plugins.items()
        ):
            raise ValidationError("invalid_compute_plugin", "Each target must implement ComputePort")
        if projects is not None and not isinstance(projects, ProjectJournal):
            raise ValidationError("invalid_compute_config", "Expected a ProjectJournal")
        project_path = projects.path if projects is not None else Path(str(journal.path) + ".projects")
        try:
            shared_file = journal.path.resolve() == project_path.resolve() or (
                project_path.exists() and journal.path.samefile(project_path)
            )
        except OSError:
            raise ValidationError(
                "invalid_compute_config", "Cannot verify journal file identities"
            ) from None
        if shared_file:
            raise ValidationError(
                "shared_compute_journal", "Job and Project journals require separate database files"
            )
        self.scope = scope
        self.plugins = MappingProxyType(dict(plugins))
        self.journal = journal
        self.projects = projects or ProjectJournal(project_path)
        self._submissions: dict[JobHandle, tuple[asyncio.Lock, int]] = {}

    @asynccontextmanager
    async def _submission_lock(self, handle: JobHandle):
        # Coalesce same-process callers; persisted attempt identity also fences
        # concurrent controllers and survives process termination.
        lock, users = self._submissions.get(handle, (asyncio.Lock(), 0))
        self._submissions[handle] = (lock, users + 1)
        try:
            async with lock:
                yield
        finally:
            _, users = self._submissions[handle]
            if users == 1:
                del self._submissions[handle]
            else:
                self._submissions[handle] = (lock, users - 1)

    def _plugin(self, key: JobKey | ProjectKey) -> ComputePort:
        if not isinstance(key, (JobKey, ProjectKey)) or key.scope != self.scope:
            raise ValidationError(
                "compute_scope_mismatch", "Job does not belong to the configured scope"
            )
        if key.target_id not in self.plugins:
            raise ValidationError("unknown_compute_target", "Execution target is not configured")
        return self.plugins[key.target_id]

    async def _project_observe(
        self, handle: ProjectHandle, observed: ProjectSnapshot
    ) -> ProjectSnapshot:
        if not isinstance(observed, ProjectSnapshot) or observed.handle != handle:
            raise ConflictError("worker_project_mismatch", "Worker returned another Project identity")

        def update(old: ProjectEntry) -> ProjectEntry:
            if old.snapshot.state.terminal or observed.version < old.snapshot.version:
                return old
            if (
                observed.version == old.snapshot.version
                and observed != old.snapshot
                and observed.version != 0
            ):
                raise ConflictError(
                    "project_observation_conflict", "Project version has conflicting evidence"
                )
            return replace(old, snapshot=observed)

        return (await asyncio.to_thread(self.projects.change, handle, update)).snapshot

    async def prepare_project(self, spec: ProjectSpec) -> ProjectHandle:
        if not isinstance(spec, ProjectSpec):
            raise ValidationError("invalid_project_spec", "Expected a validated ProjectSpec")
        plugin = self._plugin(spec.key)
        entry = await asyncio.to_thread(self.projects.reserve, spec)
        if entry.snapshot.state.terminal:
            return entry.handle
        if entry.stop_kind:
            raise ConflictError("project_stop_pending", "Project stop intent prevents preparation")
        known = await plugin.lookup_project(spec.key)
        if known is not None and known != entry.handle:
            raise ConflictError("project_identity_conflict", "Worker Project has different settings")
        accepted = await plugin.prepare_project(spec)
        if not isinstance(accepted, ProjectHandle) or accepted != entry.handle:
            raise ConflictError("worker_project_mismatch", "Worker returned another Project identity")
        await self._project_observe(accepted, await plugin.get_project(accepted))
        return accepted

    async def lookup_project(self, key: ProjectKey) -> ProjectHandle | None:
        if not isinstance(key, ProjectKey):
            raise ValidationError("invalid_project_key", "Expected a validated ProjectKey")
        self._plugin(key)
        return await asyncio.to_thread(self.projects.lookup, key)

    async def get_project(self, handle: ProjectHandle) -> ProjectSnapshot:
        if not isinstance(handle, ProjectHandle):
            raise ValidationError("invalid_project_handle", "Expected a validated ProjectHandle")
        plugin = self._plugin(handle.key)
        entry = await asyncio.to_thread(self.projects.load, handle)
        if entry.snapshot.state.terminal:
            return entry.snapshot
        return await self._project_observe(handle, await plugin.get_project(handle))

    async def close_project(self, handle: ProjectHandle) -> ProjectSnapshot:
        if not isinstance(handle, ProjectHandle):
            raise ValidationError("invalid_project_handle", "Expected a validated ProjectHandle")
        plugin = self._plugin(handle.key)
        entry = await asyncio.to_thread(self.projects.load, handle)
        if entry.snapshot.state.terminal:
            return entry.snapshot
        if entry.stop_kind == "cancel":
            return await self.cancel_project(handle)
        for job in await asyncio.to_thread(self.journal.entries):
            if project_key(job.handle.key) != handle.key:
                continue
            if job.submission_state is SubmissionState.RESERVED:
                continue
            if not (await self.get(job.handle)).state.terminal:
                raise ConflictError(
                    "project_has_active_job", "Cannot close a Project with active or uncertain Jobs"
                )
        stopped = await asyncio.to_thread(self.projects.request_stop, handle, "close")
        await self._retire_reservations(handle)
        # Another controller may have escalated the persisted intent while
        # local Job observations were being reconciled. Never weaken cancel.
        observed = (
            await plugin.cancel_project(handle)
            if stopped.stop_kind == "cancel"
            else await plugin.close_project(handle)
        )
        return await self._project_observe(handle, observed)

    async def cancel_project(self, handle: ProjectHandle) -> ProjectSnapshot:
        if not isinstance(handle, ProjectHandle):
            raise ValidationError("invalid_project_handle", "Expected a validated ProjectHandle")
        plugin = self._plugin(handle.key)
        entry = await asyncio.to_thread(self.projects.load, handle)
        if entry.snapshot.state.terminal:
            return entry.snapshot
        await asyncio.to_thread(self.projects.request_stop, handle, "cancel")
        await self._retire_reservations(handle)
        return await self._project_observe(handle, await plugin.cancel_project(handle))

    async def _retire_reservations(self, handle: ProjectHandle) -> None:
        # Stop intent must already be durable. The atomic reservation check
        # cannot erase a delivery attempt started by another controller.
        for job in await asyncio.to_thread(self.journal.entries):
            if project_key(job.handle.key) == handle.key:
                await asyncio.to_thread(self._retire_reservation, job.handle)

    def _retire_reservation(self, handle: JobHandle) -> JobEntry:
        return self.journal.reject_submission(
            handle,
            ConflictError("job_not_submitted", "Project stop requested before Job dispatch").info,
        )

    def _begin_submission(self, handle: JobHandle, attempt: str) -> JobEntry:
        def stopped() -> JobEntry:
            self._retire_reservation(handle)
            raise ConflictError("project_stopping", "Project no longer accepts Jobs")

        return self.projects.guard_job_admission(
            project_key(handle.key),
            lambda: self.journal.begin_submission(handle, attempt),
            stopped=stopped,
        )

    def _reset_not_sent(self, handle: JobHandle, attempt: str) -> JobEntry:
        def stopped() -> JobEntry:
            return self.journal.reset_not_sent(
                handle,
                attempt,
                retire_error=ConflictError(
                    "job_not_submitted", "Project stop requested before Job dispatch"
                ).info,
            )

        return self.projects.guard_job_admission(
            project_key(handle.key),
            lambda: self.journal.reset_not_sent(handle, attempt),
            stopped=stopped,
        )

    @staticmethod
    def _identity(expected: JobHandle, actual: JobHandle) -> None:
        if not isinstance(actual, JobHandle) or actual != expected:
            raise ConflictError("worker_identity_mismatch", "Worker returned another Job identity")

    def _handle_plugin(self, handle: JobHandle) -> ComputePort:
        if not isinstance(handle, JobHandle):
            raise ValidationError("invalid_job_handle", "Expected a validated JobHandle")
        return self._plugin(handle.key)

    async def submit(self, spec: JobSpec) -> JobHandle:
        if not isinstance(spec, JobSpec):
            raise ValidationError("invalid_job_spec", "Expected a validated JobSpec")
        plugin = self._plugin(spec.key)
        async with self._submission_lock(job_handle(spec)):
            return await self._submit(spec, plugin)

    async def _submit(self, spec: JobSpec, plugin: ComputePort) -> JobHandle:
        existing = await asyncio.to_thread(self.journal.lookup, spec.key, spec.submission_key)
        if existing is not None:
            self._identity(job_handle(spec), existing)
            prior = await asyncio.to_thread(self.journal.load, existing)
            if prior.submission_state is SubmissionState.REJECTED:
                raise error_from_info(prior.snapshot.error)
            if prior.snapshot.state.terminal:
                return prior.handle
            if prior.cancel_intent:
                raise ConflictError("job_stop_pending", "Persisted stop intent prevents job submission")
        # Serialize gate checks and local admission with Project stop intents
        # across controller processes. Never hold this lock during remote I/O.
        entry = await asyncio.to_thread(
            self.projects.guard_job_admission,
            project_key(spec.key),
            lambda: self.journal.reserve_submission(spec),
        )
        if entry.submission_state is SubmissionState.REJECTED:
            raise error_from_info(entry.snapshot.error)
        if entry.cancel_intent:
            raise ConflictError("job_stop_pending", "Persisted stop intent prevents job submission")
        if entry.submission_state in (SubmissionState.ATTEMPTED, SubmissionState.UNKNOWN):
            entry = await self._recover_admission(entry, plugin)
            if entry.submission_state is SubmissionState.REJECTED:
                raise error_from_info(entry.snapshot.error)
            if entry.submission_state is SubmissionState.ACCEPTED:
                await self.get(entry.handle)
                return entry.handle
            raise ConflictError("job_submission_unknown", "Reconcile the previous submission attempt")
        known = await plugin.lookup(spec.key, spec.submission_key)
        if known is not None:
            self._identity(entry.handle, known)
            await asyncio.to_thread(self.journal.accept_submission, known)
            await self.get(known)
            return known
        if entry.submission_state is not SubmissionState.RESERVED:
            # Absence can race delivery or follow loss of worker state. Neither
            # proves that a prior attempt had no effects.
            raise ConflictError("job_submission_unknown", "Reconcile the previous submission attempt")
        attempt = uuid4().hex
        await asyncio.to_thread(self._begin_submission, entry.handle, attempt)
        try:
            accepted = await plugin.submit(spec)
        except (RequestNotSentError, RequestNotSentCancelled, RequestNotAdmittedError):
            await asyncio.to_thread(self._reset_not_sent, entry.handle, attempt)
            raise
        except KhaiError as error:
            if error.info.details.get("job_admission") == "rejected":
                await asyncio.to_thread(
                    self.journal.reject_submission, entry.handle, error.info, attempt=attempt
                )
            else:
                await asyncio.to_thread(self.journal.uncertain_submission, entry.handle, attempt)
            raise
        except BaseException:
            await asyncio.to_thread(self.journal.uncertain_submission, entry.handle, attempt)
            raise
        try:
            self._identity(entry.handle, accepted)
        except ConflictError:
            await asyncio.to_thread(self.journal.uncertain_submission, entry.handle, attempt)
            raise
        await asyncio.to_thread(self.journal.accept_submission, accepted)
        return accepted

    async def _recover_admission(self, entry: JobEntry, plugin: ComputePort) -> JobEntry:
        receipt = await plugin.admission(entry.handle)
        if receipt is None:
            return entry
        if not isinstance(receipt, JobAdmission):
            raise ProviderError("invalid_worker_admission", "Worker did not return admission evidence")
        self._identity(entry.handle, receipt.handle)
        return await asyncio.to_thread(self.journal.observe_admission, receipt)

    async def admission(self, handle: JobHandle) -> JobAdmission | None:
        """Return confirmed admission, without treating missing evidence as rejection."""
        plugin = self._handle_plugin(handle)
        entry = await asyncio.to_thread(self.journal.load, handle)
        if entry.submission_state is SubmissionState.RESERVED:
            return None
        if entry.submission_state not in (SubmissionState.ACCEPTED, SubmissionState.REJECTED):
            entry = await self._recover_admission(entry, plugin)
        if entry.submission_state is SubmissionState.ACCEPTED:
            return JobAdmission(handle=handle, state=JobAdmissionState.ACCEPTED)
        if entry.submission_state is SubmissionState.REJECTED:
            return JobAdmission(
                handle=handle, state=JobAdmissionState.REJECTED, error=entry.snapshot.error
            )
        return None

    async def lookup(self, key: JobKey, submission_key: str) -> JobHandle | None:
        if not isinstance(key, JobKey):
            raise ValidationError("invalid_job_key", "Expected a validated JobKey")
        plugin = self._plugin(key)
        if not isinstance(submission_key, str) or not submission_key.strip() or "\x00" in submission_key:
            raise ValidationError("invalid_submission_key", "Submission key is required")
        handle = await asyncio.to_thread(self.journal.lookup, key, submission_key)
        if handle is None:
            return None
        entry = await asyncio.to_thread(self.journal.load, handle)
        if entry.submission_state in (SubmissionState.RESERVED, SubmissionState.REJECTED):
            return None
        if entry.submission_state is SubmissionState.ACCEPTED:
            return handle
        entry = await self._recover_admission(entry, plugin)
        if entry.submission_state is SubmissionState.REJECTED:
            return None
        if entry.submission_state is not SubmissionState.ACCEPTED:
            raise ConflictError("job_submission_unknown", "Worker acceptance is not confirmed")
        return handle

    async def get(self, handle: JobHandle) -> JobSnapshot:
        plugin = self._handle_plugin(handle)
        entry = await asyncio.to_thread(self.journal.load, handle)
        if entry.snapshot.state.terminal:
            return entry.snapshot
        if entry.submission_state is SubmissionState.RESERVED:
            return entry.snapshot
        if entry.submission_state in (SubmissionState.ATTEMPTED, SubmissionState.UNKNOWN):
            entry = await self._recover_admission(entry, plugin)
            if entry.submission_state is SubmissionState.REJECTED:
                return entry.snapshot
            if entry.submission_state is not SubmissionState.ACCEPTED:
                # This is a host observation, not a new worker revision. Keep
                # the stored worker cursor so later evidence can supersede it.
                return replace(
                    entry.snapshot,
                    state=JobState.UNKNOWN,
                    error=ProviderError(
                        "job_submission_unknown", "Worker admission has not been confirmed"
                    ).info,
                )
        observed = await plugin.get(handle)
        if not isinstance(observed, JobSnapshot):
            raise ProviderError("invalid_worker_snapshot", "Worker did not return a valid JobSnapshot")
        self._identity(handle, observed.handle)
        updated = await asyncio.to_thread(self.journal.observe, observed)
        return updated.snapshot

    async def result(self, handle: JobHandle) -> JobResult | None:
        plugin = self._handle_plugin(handle)
        snapshot = await self.get(handle)
        entry = await asyncio.to_thread(self.journal.load, handle)
        if entry.submission_state is SubmissionState.REJECTED:
            return JobResult(handle=handle, state=snapshot.state, error=snapshot.error)
        if entry.submission_state in (
            SubmissionState.RESERVED,
            SubmissionState.ATTEMPTED,
            SubmissionState.UNKNOWN,
        ):
            return None
        result = await plugin.result(handle)
        if result is not None:
            if not isinstance(result, JobResult):
                raise ProviderError("invalid_worker_result", "Worker did not return a valid JobResult")
            self._identity(handle, result.handle)
            if not snapshot.state.terminal:
                snapshot = await self.get(handle)
            if (result.state, result.exit_code, result.error) != (
                snapshot.state,
                snapshot.exit_code,
                snapshot.error,
            ):
                raise ConflictError("worker_result_mismatch", "Result contradicts confirmed Job status")
        elif snapshot.state.terminal:
            raise ConflictError(
                "worker_result_missing", "Worker omitted evidence for a confirmed terminal Job"
            )
        return result

    async def cancel(self, handle: JobHandle) -> JobSnapshot:
        """Reject job-only cancellation without changing shared Project execution.

        The persistent container belongs to its Project. Stopping it to cancel
        an individual Job would also affect the Project's other operations.
        """
        self._handle_plugin(handle)
        await asyncio.to_thread(self.journal.load, handle)
        raise CapabilityError(
            "job_cancel_unsupported", "Cancel the Project; job-only cancellation is unsupported"
        )

    async def logs(self, handle: JobHandle, *, tail: int = 100, max_bytes: int = 65536) -> JobLogs:
        plugin = self._handle_plugin(handle)
        if (
            type(tail) is not int
            or not 0 <= tail <= 10000
            or type(max_bytes) is not int
            or not 1 <= max_bytes <= 262144
        ):
            raise ValidationError("invalid_log_bounds", "Invalid log line or byte limit")
        entry = await asyncio.to_thread(self.journal.load, handle)
        if entry.submission_state in (SubmissionState.RESERVED, SubmissionState.REJECTED):
            return await asyncio.to_thread(self.journal.logs, handle, tail=tail, max_bytes=max_bytes)
        logs = await plugin.logs(handle, tail=tail, max_bytes=max_bytes)
        if not isinstance(logs, JobLogs):
            raise ProviderError("invalid_worker_logs", "Worker did not return valid JobLogs")
        self._identity(handle, logs.handle)
        try:
            size = len(logs.text.encode("utf-8"))
        except UnicodeError:
            raise ProviderError(
                "invalid_worker_logs", "Worker returned invalid Unicode log text"
            ) from None
        if size > max_bytes or len(logs.text.splitlines()) > tail:
            raise ProviderError("worker_log_limit", "Worker exceeded the requested log limit")
        return logs
