# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Job admission and launch: submission validation, credentials, the container operation
and its output forwarding. Methods on ``ExecutionWorker``; the class mixes this in."""


import asyncio
import logging
import time
from collections.abc import Iterator
from dataclasses import replace
from typing import TYPE_CHECKING
from uuid import uuid4

from khai.core.contracts.compute_projects import (
    ProjectHandle,
    ProjectSpec,
    ProjectState,
    project_key,
)
from khai.core.contracts.jobs import (
    ContainerSpec,
    JobAdmission,
    JobAdmissionState,
    JobHandle,
    JobSpec,
    JobState,
    job_handle,
)
from khai.core.errors import (
    CapabilityError,
    ConflictError,
    ErrorInfo,
    KhaiError,
    ValidationError,
)
from khai.integrations.compute.delivery import error_from_info
from khai.integrations.compute.journal import JobEntry
from khai.integrations.compute.object_url_messages import CredentialRequest
from khai.integrations.compute.projects import (
    project_identity,
)
from khai.integrations.compute.telemetry import (
    identities,
    job_state,
    observed,
)

if TYPE_CHECKING:
    pass


from khai.integrations.compute.workers.entrypoint.helpers import (
    _OPERATION_EXIT_POLL_SECONDS,
    _accepted,
    _error,
    _settle,
)

_LOGGER = logging.getLogger(__name__)

class _Jobs:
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
                    "image_not_allowed",
                    "unsafe_mount_source",
                    "mount_source_not_allowed",
                    "unsupported_docker_option",
                    "invalid_docker_option",
                    "invalid_container_request",
                    "transfers_unsupported",
                    "credentials_unsupported",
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
            job_state(self.telemetry, entry.snapshot, entry.snapshot.state)
            self._admitted_at[entry.handle.request_digest] = time.monotonic()
            await self._mark(entry.handle, "admitted")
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
        if spec.container is not None:
            self._check_profile(spec, project.spec)
            if spec.container.credentials and self.credentials is None:
                raise CapabilityError(
                    "credentials_unsupported", "This worker cannot get the values of a Job's credentials"
                )
        if spec.transfers:
            self._check_transfers(spec)
        for prior in await self._project_jobs(owner.key):
            if not (await self._get_job(prior.handle)).state.terminal:
                raise ConflictError("project_job_busy", "Only one active Job is permitted per Project")
        if spec.container is not None:
            await asyncio.to_thread(self.launch_policy.validate, spec.container)
        await self._require_fresh_contact()
        return owner

    def _check_transfers(self, spec: JobSpec) -> None:
        if self.transfers is None:
            raise CapabilityError("transfers_unsupported", "This worker cannot run transfer Jobs")
        self.transfers.check(spec)

    @staticmethod
    def _check_profile(spec: JobSpec, project: ProjectSpec) -> None:
        profile = project.container
        if (
            spec.container.image,
            spec.container.mounts,
            spec.container.data_dir_mount,
            spec.container.resources,
            spec.container.docker_options,
        ) != (
            profile.image,
            profile.mounts,
            profile.data_dir_mount,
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
                await asyncio.to_thread(self.launch_policy.validate, entry.spec.container)
            except (ValidationError, ConflictError) as error:
                # Admission is already durable; a newly disallowed launch fails
                # this accepted Job without creating an exec or changing its receipt.
                await self._job_update(handle, JobState.FAILED, error=error.info)
                return None
            container_id = project.snapshot.container_id
            # A Job that ran pre transfers is RUNNING already; it never goes back to STARTING.
            launching = JobState.RUNNING if entry.snapshot.state is JobState.RUNNING else JobState.STARTING
            await self._job_update(handle, launching, container_id=container_id, mark="started_begin")
            exec_id = await asyncio.to_thread(
                self.runtime.create_exec, container_id, entry.spec.container, secrets or {}
            )
            if entry.spec.container.resources.gpu_devices:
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
                self.journal.change,
                handle,
                lambda e: replace(
                    e,
                    start_acknowledged=True,
                    marks={**(e.marks or {}), "started_end": self.clock()},
                ),
            )
            await self._job_update(handle, JobState.RUNNING, mark="ran_begin")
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
            await _settle(asyncio.to_thread(self._consume, handle, stream, secrets))
            async with self._lock:
                await self._get_job(handle)
                await self._get_project(owner)
        except asyncio.CancelledError:
            await asyncio.to_thread(self.journal.mark_logs_incomplete, handle)
            raise
        except Exception:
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
        if spec.pre_transfers:
            if not await self._transfer(handle, owner, spec.pre_transfers, "staged_begin"):
                return
            await self._mark(handle, "staged_end")
        if spec.container is not None:
            await self._execute(handle, owner, spec.container)
            if not spec.post_transfers or not await self._operation_succeeded(handle):
                return
        if spec.post_transfers:
            if not await self._transfer(handle, owner, spec.post_transfers, "published_begin"):
                return
            await self._mark(handle, "published_end")
        await _settle(self._succeed(handle, owner))

    async def _mark(self, handle: JobHandle, name: str) -> None:
        """Record the wall time the Job reached phase boundary ``name`` (for its
        ``JobResult.timing``, computed when the result is asked for). A Job that already
        ended keeps no later mark (its terminal evidence cannot change)."""
        def update(entry: JobEntry) -> JobEntry:
            if entry.snapshot.state.terminal:
                return entry
            return replace(entry, marks={**(entry.marks or {}), name: self.clock()})

        await asyncio.to_thread(self.journal.change, handle, update)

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
