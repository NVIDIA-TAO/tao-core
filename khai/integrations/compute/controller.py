# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Durable compute coordination through independently configured target plugins."""

import asyncio
from collections.abc import Callable, Mapping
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
    ProjectState,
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
from khai.core.errors import (
    CapabilityError,
    ConflictError,
    KhaiError,
    NotFoundError,
    ProviderError,
    ValidationError,
)
from khai.core.interfaces.compute import ComputePort
from khai.core.telemetry import TelemetryRecorder
from khai.integrations.compute.delivery import (
    RequestNotAdmittedError,
    RequestNotSentCancelled,
    RequestNotSentError,
    error_from_info,
)
from khai.integrations.compute.journal import JobEntry, JobJournal, SubmissionState, utc_now
from khai.integrations.compute.projects import ProjectEntry, ProjectJournal
from khai.integrations.compute.telemetry import observed

_PROJECT_READY = (ProjectState.READY, ProjectState.RUNNING)
_PROJECT_PREPARING = (ProjectState.STARTING, ProjectState.PULLING)
MAX_DISPATCH_DELAY_SECONDS = 30.0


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
        telemetry: TelemetryRecorder | None = None,
    ) -> None:
        if (
            not isinstance(scope, AccessScope)
            or not isinstance(plugins, Mapping)
            or not plugins
            or not isinstance(journal, JobJournal)
        ):
            raise ValidationError("invalid_compute_config", "Compute scope and target plugins are required")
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
            raise ValidationError("invalid_compute_config", "Cannot verify journal file identities") from None
        if shared_file:
            raise ValidationError(
                "shared_compute_journal", "Job and Project journals require separate database files"
            )
        self.telemetry = telemetry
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
            raise ValidationError("compute_scope_mismatch", "Job does not belong to the configured scope")
        if key.target_id not in self.plugins:
            raise ValidationError("unknown_compute_target", "Execution target is not configured")
        return self.plugins[key.target_id]

    async def _project_observe(self, handle: ProjectHandle, observed: ProjectSnapshot) -> ProjectSnapshot:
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

    @observed("controller.project.prepare", component="compute_controller")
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
        """The Project's snapshot, observed on the worker unless it ended. A reservation the worker
        never confirmed (version 0) and does not hold ends FAILED (``_never_prepared``)."""
        if not isinstance(handle, ProjectHandle):
            raise ValidationError("invalid_project_handle", "Expected a validated ProjectHandle")
        plugin = self._plugin(handle.key)
        entry = await asyncio.to_thread(self.projects.load, handle)
        if entry.snapshot.state.terminal:
            return entry.snapshot
        try:
            observed = await plugin.get_project(handle)
        except NotFoundError as absent:
            if absent.code != "project_not_found" or entry.snapshot.version != 0:
                raise
            return await self._never_prepared(handle)
        return await self._project_observe(handle, observed)

    async def _never_prepared(self, handle: ProjectHandle) -> ProjectSnapshot:
        """End a reservation the worker never held (it refused the preparation, as a worker without
        room does before recording anything, or never received it) as FAILED: no container exists,
        so a plan's close or cancel passes it by and its key's next Job opens the next generation."""

        def failed(old: ProjectEntry) -> ProjectEntry:
            if old.snapshot.state.terminal or old.snapshot.version != 0:
                return old
            error = ProviderError("project_not_prepared", "The worker never prepared this Project")
            snapshot = replace(
                old.snapshot, state=ProjectState.FAILED, updated_at=utc_now(), error=error.info
            )
            return replace(old, snapshot=snapshot)

        return (await asyncio.to_thread(self.projects.change, handle, failed)).snapshot

    # --- Project generations: a closed Project never reopens, so a key whose Project ended runs its
    # later Jobs in the next generation, ``<project_id>.<n>``; a Job in generation n > 1 has the
    # submission key ``<submission key>.g<n>``.

    async def open_project(
        self, project: ProjectSpec, *, ready_seconds: float, poll_seconds: float
    ) -> ProjectHandle:
        """The open generation of ``project``, prepared (``prepare_open``) and awaited until ready
        (``wait_project_ready``)."""
        handle = await self.prepare_open(project)
        await self.wait_project_ready(handle, timeout_seconds=ready_seconds, poll_seconds=poll_seconds)
        return handle

    async def prepare_open(self, project: ProjectSpec) -> ProjectHandle:
        """Prepare the open generation of ``project`` (the next one when the latest ended), without
        waiting for its container."""
        number = len(await self._generations(project.key)) or 1
        newest = await self.newest_generation(project.key)
        if newest is not None and newest.state.terminal:
            number += 1
        return await self.prepare_project(replace(project, key=_generation(project.key, number)))

    async def newest_generation(self, key: ProjectKey) -> ProjectSnapshot | None:
        """The newest generation of a base Project ``key`` as its worker sees it now (``get_project``);
        None when none was ever prepared."""
        generations = await self._generations(key)
        return await self.get_project(generations[-1]) if generations else None

    @observed("controller.job.start", component="compute_controller")
    async def start_job(
        self,
        project: ProjectSpec,
        job: JobSpec,
        *,
        ready_seconds: float,
        submit_seconds: float,
        poll_seconds: float,
    ) -> JobHandle:
        """Run ``job`` in the open generation of ``project`` (``open_project``, ``submit_open``).
        ``job``'s key names ``project``'s base Project id."""
        await self.open_project(project, ready_seconds=ready_seconds, poll_seconds=poll_seconds)
        return await self.submit_open(job, submit_seconds=submit_seconds, poll_seconds=poll_seconds)

    async def submit_open(self, job: JobSpec, *, submit_seconds: float, poll_seconds: float) -> JobHandle:
        """Submit ``job`` in the newest generation of its base Project, again while the worker is busy
        (``submit_when_dispatched``)."""
        number = len(await self._generations(project_key(job.key)))
        key, submission_key = _in_generation(job.key, job.submission_key, number)
        return await self.submit_when_dispatched(
            replace(job, key=key, submission_key=submission_key),
            timeout_seconds=submit_seconds,
            poll_seconds=poll_seconds,
        )

    async def find_job(self, key: JobKey, submission_key: str) -> JobHandle | None:
        """The accepted Job of a base ``key`` in its newest generation that has it (``lookup``); None
        when none accepted it; ``job_submission_unknown`` when acceptance is not confirmed."""
        for number in range(len(await self._generations(project_key(key))), 0, -1):
            if (handle := await self.lookup(*_in_generation(key, submission_key, number))) is not None:
                return handle
        return None

    async def cancel_generations(self, key: ProjectKey) -> tuple[ProjectSnapshot, ...]:
        """Cancel every generation of a base Project ``key`` that has not ended; each one's snapshot. One
        that is not terminal has not confirmed its stop: cancel again."""
        return tuple([await self.cancel_project(handle) for handle in await self._generations(key)])

    async def close_generations(self, key: ProjectKey) -> tuple[ProjectSnapshot, ...]:
        """Close every generation of a base Project ``key`` that has not ended, as ``close_plan`` closes a
        plan's; each one's snapshot, as ``cancel_generations`` gives it."""
        return tuple([await self._close_or_cancel(handle) for handle in await self._generations(key)])

    async def _close_or_cancel(self, handle: ProjectHandle) -> ProjectSnapshot:
        """Close a Project, or cancel it while it still runs a Job."""
        try:
            return await self.close_project(handle)
        except ConflictError as error:
            if error.code != "project_has_active_job":
                raise
            return await self.cancel_project(handle)

    @observed("controller.plan.close", component="compute_controller")
    async def close_plan(self, plan_id: str) -> None:
        """Close the plan's Projects on this controller's targets that have not ended; one still running
        a Job is cancelled."""
        for handle in await self._open_plan_projects(plan_id):
            await self._close_or_cancel(handle)

    @observed("controller.plan.cancel", component="compute_controller")
    async def cancel_plan(self, plan_id: str) -> None:
        """Cancel the plan's Projects on this controller's targets that have not ended, a running Job
        included."""
        for handle in await self._open_plan_projects(plan_id):
            await self.cancel_project(handle)

    async def _generations(self, key: ProjectKey) -> list[ProjectHandle]:
        """The prepared generations of a base Project ``key``, first generation first."""
        handles: list[ProjectHandle] = []
        while (handle := await self.lookup_project(_generation(key, len(handles) + 1))) is not None:
            handles.append(handle)
        return handles

    async def execution_settled(self, plan_id: str, project_id: str) -> bool:
        """Whether every image/generation on this controller's targets is terminal, so its usage is final."""
        for entry in await self._plan_entries(plan_id):
            key = entry.handle.key
            if key.project_id == project_id or key.project_id.startswith(project_id + "."):
                if not (await self.get_project(entry.handle)).state.terminal:
                    return False
        return True

    async def execution_usage(self, plan_id: str, project_id: str) -> float:
        """Active Job seconds of a base Project, its images and every retained generation, on this
        controller's targets."""
        total = 0.0
        for entry in await self._plan_entries(plan_id):
            key = entry.handle.key
            if key.project_id == project_id or key.project_id.startswith(project_id + "."):
                total += (await self.get_project(entry.handle)).execution_seconds
        return total

    async def _plan_entries(self, plan_id: str) -> list[ProjectEntry]:
        """The plan's Projects on this controller's targets. Controllers of other workers may share the
        journal and hold the plan's other Projects, which only they can observe or stop."""
        entries = await asyncio.to_thread(self.projects.plan_entries, self.scope, plan_id)
        return [entry for entry in entries if entry.handle.key.target_id in self.plugins]

    async def _open_plan_projects(self, plan_id: str) -> list[ProjectHandle]:
        entries = await self._plan_entries(plan_id)
        handles = sorted(
            (entry.handle for entry in entries),
            key=lambda handle: (handle.key.project_id, handle.key.target_id),
        )
        return [handle for handle in handles if not (await self.get_project(handle)).state.terminal]

    async def wait_project_ready(
        self,
        handle: ProjectHandle,
        *,
        timeout_seconds: float,
        poll_seconds: float,
        on_state: Callable[[ProjectState], None] | None = None,
    ) -> ProjectSnapshot:
        """Poll the Project until it is ready or running; ``on_state`` sees each new state.

        ``project_not_ready`` (details ``state``, ``error`` and, when the worker gave one, ``cause``)
        when it ends or fails while preparing, a failed image pull included: the worker pulls again
        only when it is asked to prepare the Project again. ``project_ready_timeout`` (retryable) past
        ``timeout_seconds``.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_seconds
        reported = None
        while True:
            snapshot = await self.get_project(handle)
            if snapshot.state is not reported:
                reported = snapshot.state
                if on_state is not None:
                    on_state(snapshot.state)
            if snapshot.state in _PROJECT_READY:
                return snapshot
            failed_pull = snapshot.state is ProjectState.PULLING and snapshot.error is not None
            if snapshot.state not in _PROJECT_PREPARING or failed_pull:
                code = snapshot.error.code if snapshot.error is not None else "-"
                cause = snapshot.error.details.get("cause_code") if snapshot.error is not None else None
                reason = snapshot.state.value + ": " + (code if cause in (None, code) else f"{code}, {cause}")
                raise ProviderError(
                    "project_not_ready",
                    f"Project {handle.key.project_id} did not become ready ({reason})",
                    {"state": snapshot.state.value, "error": code, **({"cause": cause} if cause else {})},
                )
            if loop.time() >= deadline:
                raise ProviderError(
                    "project_ready_timeout",
                    f"Project {handle.key.project_id} was not ready in time",
                    retryable=True,
                )
            await asyncio.sleep(poll_seconds)

    @observed("controller.project.close", component="compute_controller")
    async def close_project(self, handle: ProjectHandle) -> ProjectSnapshot:
        if not isinstance(handle, ProjectHandle):
            raise ValidationError("invalid_project_handle", "Expected a validated ProjectHandle")
        plugin = self._plugin(handle.key)
        entry = await asyncio.to_thread(self.projects.load, handle)
        if entry.snapshot.state.terminal:
            return entry.snapshot
        if entry.stop_kind == "cancel":
            return await self.cancel_project(handle)
        for job in await asyncio.to_thread(self.journal.project_entries, handle.key):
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

    @observed("controller.project.cancel", component="compute_controller")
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
        for job in await asyncio.to_thread(self.journal.project_entries, handle.key):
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

    @observed("controller.job.submit", component="compute_controller")
    async def submit(self, spec: JobSpec) -> JobHandle:
        if not isinstance(spec, JobSpec):
            raise ValidationError("invalid_job_spec", "Expected a validated JobSpec")
        plugin = self._plugin(spec.key)
        async with self._submission_lock(job_handle(spec)):
            return await self._submit(spec, plugin)

    async def submit_when_dispatched(
        self, spec: JobSpec, *, timeout_seconds: float, poll_seconds: float
    ) -> JobHandle:
        """``submit``, asked again while the request was provably not dispatched (worker busy, not
        ready or not connected), waiting ``poll_seconds`` doubled each time up to
        ``MAX_DISPATCH_DELAY_SECONDS``, until ``timeout_seconds``; any other error is raised at once."""
        loop = asyncio.get_running_loop()
        deadline, delay = loop.time() + timeout_seconds, poll_seconds
        while True:
            try:
                return await self.submit(spec)
            except KhaiError as error:
                not_dispatched = isinstance(error, (RequestNotSentError, RequestNotAdmittedError)) or (
                    error.info.retryable and error.info.details.get("request_admission") == "not_dispatched"
                )
                if not not_dispatched or loop.time() + delay > deadline:
                    raise
            await asyncio.sleep(delay)
            delay = min(delay * 2, MAX_DISPATCH_DELAY_SECONDS)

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
            return JobAdmission(handle=handle, state=JobAdmissionState.REJECTED, error=entry.snapshot.error)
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
        return await self._observed(handle, await plugin.get(handle))

    async def _observed(self, handle: JobHandle, observed: JobSnapshot) -> JobSnapshot:
        """Save what the worker saw of a Job; the snapshot that counts now."""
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

    @observed("controller.job.cancel", component="compute_controller")
    async def cancel(self, handle: JobHandle) -> JobSnapshot:
        """Ask a Job's operation to end at its next safe point (``ContainerSpec.cancel_file``), after the
        intent is saved. The snapshot may still say that it runs.

        A Job whose container names no such file is refused, and nothing changes: the persistent
        container belongs to its Project, and stopping it would also affect the Project's other
        operations.
        """
        plugin = self._handle_plugin(handle)
        entry = await asyncio.to_thread(self.journal.load, handle)
        container = entry.spec.container if entry.spec is not None else None
        if container is None or container.cancel_file is None:
            raise CapabilityError(
                "job_cancel_unsupported", "The Job's operation cannot be asked to end; cancel the Project"
            )
        if entry.snapshot.state.terminal:
            return entry.snapshot
        await asyncio.to_thread(self.journal.request_cancel, handle)
        return await self._observed(handle, await plugin.cancel(handle))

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
            raise ProviderError("invalid_worker_logs", "Worker returned invalid Unicode log text") from None
        if size > max_bytes or len(logs.text.splitlines()) > tail:
            raise ProviderError("worker_log_limit", "Worker exceeded the requested log limit")
        return logs

    async def progress(self, handle: JobHandle) -> str | None:
        """What a Job's operation says about how far it is (``ContainerSpec.progress_file``); None while it
        says nothing. It is asked of the worker each time and not saved."""
        line = await self._handle_plugin(handle).progress(handle)
        if line is not None and not isinstance(line, str):
            raise ProviderError("invalid_worker_progress", "Worker did not return a line of text")
        return line


def _generation(key: ProjectKey, number: int) -> ProjectKey:
    return replace(key, project_id=f"{key.project_id}.{number}")


def _in_generation(key: JobKey, submission_key: str, number: int) -> tuple[JobKey, str]:
    """A Job's key and submission key in generation ``number`` of its base Project."""
    execution = replace(key.execution, project_id=f"{key.execution.project_id}.{number}")
    return replace(key, execution=execution), (
        submission_key if number == 1 else f"{submission_key}.g{number}"
    )
