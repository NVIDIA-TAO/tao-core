# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared asynchronous compute-provider contract; no runtime or transport implementation."""

from typing import Protocol, runtime_checkable

from khai.core.contracts.compute_projects import ProjectHandle, ProjectKey, ProjectSnapshot, ProjectSpec
from khai.core.contracts.jobs import JobAdmission, JobHandle, JobKey, JobLogs, JobResult, JobSnapshot, JobSpec


@runtime_checkable
class ComputePort(Protocol):
    """Manage Project containers and their operation Jobs on a configured target.

    Check configured owner/workspace and target on every operation before any
    external action. Scope labels do not authenticate callers. Preserve exact
    request identity and never silently substitute image, target or resources.
    Host cancellation and transport failure do not prove remote termination.
    """

    async def prepare_project(self, spec: ProjectSpec) -> ProjectHandle:
        """Persist and prepare one persistent container shared by the Project's Jobs.

        Same key/content is idempotent. A closed/cancelled Project cannot silently
        reopen or change its image. No per-Job startup/keepalive command is invented.
        """
        ...

    async def lookup_project(self, key: ProjectKey) -> ProjectHandle | None:
        """Return known Project identity; transport failure is not absence."""
        ...

    async def get_project(self, handle: ProjectHandle) -> ProjectSnapshot:
        """Observe Project container readiness, stop intent and terminal confirmation."""
        ...

    async def close_project(self, handle: ProjectHandle) -> ProjectSnapshot:
        """Close only an idle Project, stop its container and confirm termination.

        An active or uncertain Job blocks graceful close. Completion of a Job
        alone never means its Project should close.
        """
        ...

    async def cancel_project(self, handle: ProjectHandle) -> ProjectSnapshot:
        """Persist Project stop intent, block new Jobs and stop the Project container.

        Confirm the container is stopped before returning terminal Project status.
        Missing operation completion evidence leaves that Job UNKNOWN even when
        its Project is CANCELLED. Do not invent a Job outcome from container state.
        Other Projects and their Jobs must not be stopped.
        """
        ...

    async def submit(self, spec: JobSpec) -> JobHandle:
        """Persist intent before effects; return the stable accepted request identity.

        An identical scoped Job/submission key and request returns its existing
        handle. Changed content, ownership or target must not reuse that job.
        Reconcile uncertain submission before retrying; never launch duplicate
        work because an acknowledgement was lost. A handle is not proof that
        the operation started or completed. Require a ready Project with a
        matching image/mount/resource/Docker-option profile and at most one active Job.
        A completed Job leaves the container available for subsequent Jobs,
        including those in later Runs of the same Project. Missing or stopped
        containers must not be silently recreated or restarted by submission.

        A definitive pre-admission rejection includes ErrorInfo.details
        {"job_admission": "rejected"} and is recorded as a durable admission
        tombstone before replying. The same immutable Job cannot later launch.
        General errors and missing records are not proof of rejection.
        """
        ...

    async def admission(self, handle: JobHandle) -> JobAdmission | None:
        """Read durable acceptance/rejection evidence without dispatching work.

        Bind evidence to the entire handle, including its request digest. A
        rejected receipt must survive restart and prohibit later acceptance of
        that identity. Return None when no receipt is available; this must never
        authorize replay of a request whose delivery is uncertain.
        """
        ...

    async def lookup(self, key: JobKey, submission_key: str) -> JobHandle | None:
        """Find an accepted request without submitting or restarting anything.

        Return None only for confirmed absence in the configured journal/target.
        Unavailable transport or inaccessible state is an error, not absence.
        """
        ...

    async def get(self, handle: JobHandle) -> JobSnapshot:
        """Reconcile observation with durable state, validating request identity.

        Preserve immutable terminal evidence. Unknown container/transport state
        must not be reported as success, failure or confirmed cancellation.
        """
        ...

    async def result(self, handle: JobHandle) -> JobResult | None:
        """Return persisted terminal evidence, or None while a known job is nonterminal.

        Missing jobs and mismatched handles are explicit errors. Artifact
        references identify published evidence, not unverified target paths.
        """
        ...

    async def cancel(self, handle: JobHandle) -> JobSnapshot:
        """Persist stop intent and request termination idempotently.

        An acknowledgement may remain nonterminal. Only target confirmation
        permits CANCELLED; a competing completed outcome remains immutable.
        Preserve the stop intent across interrupted submission and reconnection.
        The provider asks the operation to end at its next safe point: it creates
        ``ContainerSpec.cancel_file``. For a Job whose container names none it raises
        CapabilityError without mutation; it must not stop the shared container to
        cancel one Job.
        """
        ...

    async def logs(self, handle: JobHandle, *, tail: int = 100, max_bytes: int = 65536) -> JobLogs:
        """Read bounded log output without changing lifecycle or resubmitting work.

        Require strict integers (tail 0..10000, max_bytes 1..262144) before reading.
        Report truncation when the requested bound drops available output and
        incompleteness when output was lost, such as after a service restart.
        Configured log redaction remains the provider's duty.
        """
        ...

    async def progress(self, handle: JobHandle) -> str | None:
        """Read the newest whole line of the Job's ``ContainerSpec.progress_file``.

        Return None when its container names no such file, or while there is no line. The
        line is what the operation says about itself, never evidence of its state.
        """
        ...
