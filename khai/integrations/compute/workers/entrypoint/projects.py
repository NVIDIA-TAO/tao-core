# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Project containers: preparation, mounts and readiness checks, image pulls, exit capture
and project stop. Methods on ``ExecutionWorker``; the class mixes this in."""


import asyncio
import logging
import shutil
import threading
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from khai.core.contracts.compute_projects import (
    ProjectHandle,
    ProjectKey,
    ProjectSnapshot,
    ProjectSpec,
    ProjectState,
    project_key,
)
from khai.core.contracts.jobs import (
    BindMount,
    JobState,
)
from khai.core.contracts.workers import (
    MAX_READINESS_ERROR_CHARS,
    MOUNT_CHECK_FILE,
    READINESS_GPU,
    READINESS_IMAGE,
)
from khai.core.errors import (
    CapabilityError,
    ConflictError,
    KhaiError,
    ProviderError,
    ValidationError,
)
from khai.integrations.compute.journal import JobEntry
from khai.integrations.compute.projects import (
    ContainerExitEvidence,
    ProjectEntry,
    project_identity,
)
from khai.integrations.compute.telemetry import (
    identities,
    observed,
    project_profile,
    project_state,
)
from khai.integrations.compute.workers.runtime import ContainerObservation
from khai.integrations.preflight.probes import gpu_inventory

if TYPE_CHECKING:
    pass


from khai.integrations.compute.workers.entrypoint.helpers import (
    _accepted,
    _engine_unavailable,
    _error,
    _mount_token,
)

_LOGGER = logging.getLogger(__name__)

class _Projects:
    # --- preparing a Project: admission, mounts, readiness, the image ---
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
            await asyncio.to_thread(self.launch_policy.validate, spec.container)
            active = await asyncio.to_thread(self.projects.active_entries)
            if len(active) >= self.max_active_projects:
                raise ConflictError("worker_project_capacity", "Close a Project before preparing another")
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
                    await self._finish_resource_project(project_identity(entry.handle.key))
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
        self._owned(entry.handle, observation, spec.container.image)
        current = await asyncio.to_thread(self.projects.load, entry.handle)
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
        self._owned(entry.handle, observation, spec.container.image)
        await self._project_update(entry.handle, ProjectState.READY, container_id=observation.container_id)
        await asyncio.to_thread(
            self.projects.change, entry.handle, lambda e: replace(e, start_requested=True)
        )
        return entry.handle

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

    # --- readiness probes ---
    async def check_readiness(
        self, spec: ProjectSpec
    ) -> tuple[dict[str, str], int, list[dict], str | None]:
        """Whether this worker could run ``spec``'s container now, by readiness check
        (``READINESS_CHECKS``): its Docker holds the container's pinned image, or can pull it with the
        registry login this account has (``check_pull_access``), and the NVIDIA driver, the GPUs the
        container asks for and the NVIDIA Container Toolkit are ready (``check_prerequisites``).

        Returns each failed check's reason (its error code and message), the bytes free on the disk
        holding this worker's state directory and this worker's GPU inventory with why it could not
        be probed (``gpu_inventory`` — ``[]`` plus the reason without a driver or a GPU). Nothing is
        prepared, pulled or changed, and nothing is kept: every call checks again.
        """
        self._scope(spec.key)
        self._ready()
        container = spec.container
        checks = {
            READINESS_IMAGE: lambda: self.runtime.check_pull_access(container),
            READINESS_GPU: lambda: self.runtime.check_prerequisites(container.resources.gpu_devices),
        }
        errors = {}
        for name, check in checks.items():
            try:
                await asyncio.to_thread(check)
            except KhaiError as error:
                errors[name] = f"{error.code}: {error.message}"[:MAX_READINESS_ERROR_CHARS]
        gpus, gpu_probe_error = await asyncio.to_thread(gpu_inventory)
        try:
            free_bytes = (await asyncio.to_thread(shutil.disk_usage, self.state_dir)).free
        except OSError:
            raise ProviderError(
                "worker_disk_unreadable", "Cannot read the free space of the worker's disk"
            ) from None
        _LOGGER.info(
            "Readiness check for %s/%s: free_bytes=%d, gpus=%d, failed %s",
            spec.key.plan_id,
            spec.key.project_id,
            free_bytes,
            len(gpus),
            sorted(error.split(":", 1)[0] for error in errors.values()) or "none",
        )
        return errors, free_bytes, gpus, gpu_probe_error

    @_accepted
    async def get_project(self, handle: ProjectHandle) -> ProjectSnapshot:
        """Reconcile and return a Project snapshot from durable and engine evidence."""
        self._scope(getattr(handle, "key", None))
        self._ready()
        async with self._lock:
            self._ready()
            return await self._get_project(handle)

    @observed("worker.image.pull", component="execution_worker")

    # --- pulling the Project image ---
    async def _pull_image(self, spec: ProjectSpec, handle: ProjectHandle) -> None:
        """Own bounded image-only I/O independently of asyncio's shutdown executor.

        SDK pulls cannot promise physical cancellation. A cancelled waiter can
        leave a daemon download finishing in Docker's cache, but never creates
        or starts a container. Live threads retain their capacity slot.
        """
        loop = asyncio.get_running_loop()
        done = loop.create_future()

        def complete(error: Exception | None) -> None:
            if not done.done():
                if error is None:
                    done.set_result(None)
                else:
                    done.set_exception(error)

        def pull() -> None:
            error = None
            try:
                self.runtime.pull_image(spec.container)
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
                loop.call_soon_threadsafe(complete, error)
            except RuntimeError:
                pass  # Event loop is closed; only the image-cache operation remains.

        thread = threading.Thread(target=pull, name="khai-image-pull", daemon=True)
        self._pull_threads[handle.request_digest] = thread
        with self._pull_io_lock:
            self._live_pulls += 1
        try:
            thread.start()
        except Exception:
            with self._pull_io_lock:
                self._live_pulls -= 1
            raise
        await done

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

    # --- snapshots and exit capture ---
    async def _get_project(self, handle: ProjectHandle) -> ProjectSnapshot:
        entry = await asyncio.to_thread(self.projects.load, handle)
        if entry.snapshot.state.terminal:
            # Status reads remain available while the periodic cleanup retries.
            return entry.snapshot
        if entry.stop_kind:
            try:
                return await self._stop_project(handle, entry.stop_kind)
            except KhaiError as error:
                if not _engine_unavailable(error):
                    raise
                return (await self._stop_pending(handle, error.code)).snapshot
        if handle.request_digest in self._preparing or (
            entry.snapshot.state is ProjectState.PULLING and not entry.create_requested
        ):
            return entry.snapshot
        if entry.snapshot.error and entry.snapshot.error.code == "docker_configuration_warning":
            return entry.snapshot
        observation = await asyncio.to_thread(
            self.runtime.inspect_container,
            entry.snapshot.container_id or "khai-project-" + project_identity(handle.key)[:40],
        )
        if observation is not None:
            self._owned(handle, observation, entry.spec.container.image if entry.spec else None)
        if entry.start_requested and (observation is None or not observation.running):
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
            state = (await self._get_job(job.handle)).state
            active = active or not state.terminal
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

    # --- container cleanup ---
    async def _cleanup_container(self, entry: ProjectEntry) -> None:
        """Remove only this journal's stopped container, after preserving Job evidence."""
        self._cleanup_pending[entry.handle.request_digest] = entry.handle
        observation = await asyncio.to_thread(
            self.runtime.inspect_container,
            entry.snapshot.container_id or "khai-project-" + project_identity(entry.handle.key)[:40],
        )
        if observation is None:
            self._cleanup_pending.pop(entry.handle.request_digest, None)
            await self._finish_resource_project(project_identity(entry.handle.key))
            return
        self._owned(entry.handle, observation, entry.spec.container.image if entry.spec else None)
        if observation.running:
            # A terminal durable record must never leave a revived orphan running.
            await asyncio.to_thread(
                self.runtime.stop_container, observation.container_id, self.stop_timeout_seconds
            )
            observation = await asyncio.to_thread(self.runtime.inspect_container, observation.container_id)
            if observation is None:
                self._cleanup_pending.pop(entry.handle.request_digest, None)
                await self._finish_resource_project(project_identity(entry.handle.key))
                return
            self._owned(entry.handle, observation, entry.spec.container.image if entry.spec else None)
            if observation.running:
                raise ProviderError("project_cleanup_pending", "Owned stale container has not stopped")
        await self._capture_exit(entry, observation)
        await asyncio.to_thread(self.runtime.remove_container, observation.container_id)
        self._cleanup_pending.pop(entry.handle.request_digest, None)
        await self._finish_resource_project(project_identity(entry.handle.key))

    async def _project_jobs(self, key: ProjectKey) -> list[JobEntry]:
        """The Project's Jobs, read through the journal's ``project`` index."""
        return list(await asyncio.to_thread(self.journal.project_entries, key))

    @_accepted
    @observed("worker.project.close", component="execution_worker")

    # --- stopping a Project ---
    async def close_project(self, handle: ProjectHandle) -> ProjectSnapshot:
        """Close an idle Project and preserve its execution evidence."""
        self._scope(getattr(handle, "key", None))
        self._ready()
        async with self._lock:
            self._ready()
            for entry in await self._project_jobs(handle.key):
                if not (await self._get_job(entry.handle)).state.terminal:
                    raise ConflictError(
                        "project_has_active_job",
                        "Project has an active or uncertain Job; cancel explicitly",
                    )
            await asyncio.to_thread(self.projects.request_stop, handle, "close")
            return await self._stop_project(handle, "close")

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
                "Container stop still requires confirmation",
                retryable=True,
                details={"cause_code": cause},
            ),
        )

    async def _stop_project(self, handle: ProjectHandle, kind: str) -> ProjectSnapshot:
        entry = await asyncio.to_thread(self.projects.load, handle)
        if entry.snapshot.state.terminal:
            await self._cleanup_container(entry)
            return entry.snapshot
        kind = entry.stop_kind or kind
        await self._project_update(handle, ProjectState.STOP_REQUESTED, error=entry.snapshot.error)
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
            self._owned(handle, observation, entry.spec.container.image if entry.spec else None)
            if observation.running:
                await asyncio.to_thread(
                    self.runtime.stop_container, observation.container_id, self.stop_timeout_seconds
                )
            confirmed = await asyncio.to_thread(self.runtime.inspect_container, observation.container_id)
            if confirmed is not None:
                self._owned(handle, confirmed, entry.spec.container.image if entry.spec else None)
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
        completed = await self._project_update(handle, terminal)
        task = self._preparing.get(handle.request_digest)
        if task is not None and task is not asyncio.current_task():
            task.cancel()
        await self._cleanup_container(completed)
        return completed.snapshot
