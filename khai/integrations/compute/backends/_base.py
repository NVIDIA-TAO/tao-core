# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared identity enforcement for transport-backed compute plugins."""

import base64
import binascii
from collections.abc import Mapping
from uuid import uuid4

from khai.core.contracts.compute_projects import (
    ProjectHandle,
    ProjectKey,
    ProjectSnapshot,
    ProjectSpec,
    project_handle,
)
from khai.core.contracts.images import ImageState
from khai.core.contracts.jobs import (
    JobAdmission,
    JobHandle,
    JobKey,
    JobLogs,
    JobResult,
    JobSnapshot,
    JobSpec,
    job_handle,
)
from khai.core.contracts.sandboxes import CodeResult, CodeRun, FilePart
from khai.core.contracts.scope import AccessScope
from khai.core.contracts.workers import WorkerAction, WorkerReply, WorkerRequest
from khai.core.errors import KhaiError, ProviderError, ValidationError
from khai.core.validation import require_non_empty
from khai.integrations.compute.delivery import (
    RequestNotAdmittedError,
    RequestNotSentError,
    error_from_info,
)
from khai.integrations.compute.transport import WorkerTransport


class TransportComputePlugin:
    """Implement ComputePort while binding every call to one configured target.

    These checks partition trusted-network requests; they are not authentication.
    No operation retries automatically, including after a lost reply.
    """

    def __init__(self, scope: AccessScope, target_id: str, transport: WorkerTransport) -> None:
        if not isinstance(scope, AccessScope):
            raise ValidationError("invalid_compute_scope", "A configured AccessScope is required")
        require_non_empty("target_id", target_id)
        self.scope = scope
        self.target_id = target_id
        self._transport = transport

    def _check_key(self, key: JobKey) -> None:
        if key.scope != self.scope or key.target_id != self.target_id:
            raise ValidationError(
                "compute_binding_mismatch", "Job does not match the configured binding"
            )

    async def _call(self, request: WorkerRequest) -> WorkerReply:
        reply = await self._transport.call(request)
        if (
            not isinstance(reply, WorkerReply)
            or reply.request_id != request.request_id
            or reply.action is not request.action
        ):
            raise ProviderError("worker_reply_mismatch", "Worker reply does not match the request")
        if reply.error is not None:
            not_dispatched = reply.error.details.get("request_admission") == "not_dispatched"
            if request.action is WorkerAction.SUBMIT and reply.error.retryable and not_dispatched:
                error = RequestNotAdmittedError(
                    reply.error.code,
                    reply.error.message,
                    details=reply.error.details,
                    retryable=True,
                )
                error.category = reply.error.category
                raise error
            raise error_from_info(reply.error)
        return reply

    def _check_handle(self, received: JobHandle | None, expected: JobHandle) -> None:
        if received != expected:
            raise ProviderError("worker_job_mismatch", "Worker returned a different job identity")

    def _check_project(self, key: ProjectKey) -> None:
        if key.scope != self.scope or key.target_id != self.target_id:
            raise ValidationError(
                "compute_binding_mismatch", "Project does not match the configured binding"
            )

    @staticmethod
    def _check_project_handle(received: ProjectHandle | None, expected: ProjectHandle) -> None:
        if received != expected:
            raise ProviderError(
                "worker_project_mismatch", "Worker returned a different project identity"
            )

    async def prepare_project(self, spec: ProjectSpec) -> ProjectHandle:
        """Prepare or attach the exact persistent project container profile."""
        self._check_project(spec.key)
        expected = project_handle(spec)
        reply = await self._call(
            WorkerRequest(request_id=uuid4().hex, action=WorkerAction.PREPARE_PROJECT, project_spec=spec)
        )
        self._check_project_handle(reply.project_handle, expected)
        return reply.project_handle

    async def lookup_project(self, key: ProjectKey) -> ProjectHandle | None:
        """Find an existing project without creating a new container."""
        self._check_project(key)
        reply = await self._call(
            WorkerRequest(request_id=uuid4().hex, action=WorkerAction.LOOKUP_PROJECT, project_key=key)
        )
        if reply.project_handle is not None and reply.project_handle.key != key:
            raise ProviderError(
                "worker_project_mismatch", "Worker returned a different project identity"
            )
        return reply.project_handle

    async def get_project(self, handle: ProjectHandle) -> ProjectSnapshot:
        """Read project/container status without changing its lifetime."""
        return await self._project_command(WorkerAction.GET_PROJECT, handle)

    async def close_project(self, handle: ProjectHandle) -> ProjectSnapshot:
        """Close a completed project; the worker must reject active Jobs."""
        return await self._project_command(WorkerAction.CLOSE_PROJECT, handle)

    async def cancel_project(self, handle: ProjectHandle) -> ProjectSnapshot:
        """Request project-wide cancellation; inspect the returned confirmation."""
        return await self._project_command(WorkerAction.CANCEL_PROJECT, handle)

    async def _project_command(self, action: WorkerAction, handle: ProjectHandle) -> ProjectSnapshot:
        self._check_project(handle.key)
        reply = await self._call(
            WorkerRequest(request_id=uuid4().hex, action=action, project_handle=handle)
        )
        self._check_project_handle(reply.project_snapshot.handle, handle)
        return reply.project_snapshot

    async def submit(self, spec: JobSpec) -> JobHandle:
        """Submit exactly this immutable request; a timeout requires reconciliation."""
        try:
            self._check_key(spec.key)
        except KhaiError as exc:
            raise RequestNotSentError(
                exc.info.code, exc.info.message, exc.info.details, retryable=exc.info.retryable
            ) from exc
        reply = await self._call(
            WorkerRequest(request_id=uuid4().hex, action=WorkerAction.SUBMIT, spec=spec)
        )
        self._check_handle(reply.handle, job_handle(spec))
        return reply.handle

    async def admission(self, handle: JobHandle) -> JobAdmission | None:
        """Read the immutable admission receipt without retrying submission."""
        self._check_key(handle.key)
        reply = await self._call(
            WorkerRequest(request_id=uuid4().hex, action=WorkerAction.ADMISSION, handle=handle)
        )
        if reply.admission is not None:
            self._check_handle(reply.admission.handle, handle)
        return reply.admission

    async def lookup(self, key: JobKey, submission_key: str) -> JobHandle | None:
        """Find an already submitted identity without creating a new Job."""
        self._check_key(key)
        reply = await self._call(
            WorkerRequest(
                request_id=uuid4().hex,
                action=WorkerAction.LOOKUP,
                key=key,
                submission_key=submission_key,
            )
        )
        if reply.handle is not None and (
            reply.handle.key != key or reply.handle.submission_key != submission_key
        ):
            raise ProviderError("worker_job_mismatch", "Worker returned a different job identity")
        return reply.handle

    async def get(self, handle: JobHandle) -> JobSnapshot:
        """Read the worker's observation, which may remain nonterminal/unknown."""
        self._check_key(handle.key)
        reply = await self._call(
            WorkerRequest(request_id=uuid4().hex, action=WorkerAction.GET, handle=handle)
        )
        self._check_handle(reply.snapshot.handle, handle)
        return reply.snapshot

    async def result(self, handle: JobHandle) -> JobResult | None:
        """Return only confirmed terminal evidence, or None while pending."""
        self._check_key(handle.key)
        reply = await self._call(
            WorkerRequest(request_id=uuid4().hex, action=WorkerAction.RESULT, handle=handle)
        )
        if reply.result is not None:
            self._check_handle(reply.result.handle, handle)
        return reply.result

    async def cancel(self, handle: JobHandle) -> JobSnapshot:
        """Request stop; a returned nonterminal state does not confirm cancellation."""
        self._check_key(handle.key)
        reply = await self._call(
            WorkerRequest(request_id=uuid4().hex, action=WorkerAction.CANCEL, handle=handle)
        )
        self._check_handle(reply.snapshot.handle, handle)
        return reply.snapshot

    async def logs(self, handle: JobHandle, *, tail: int = 100, max_bytes: int = 65536) -> JobLogs:
        """Read bounded job output; logs are not automatically telemetry/artifacts."""
        self._check_key(handle.key)
        reply = await self._call(
            WorkerRequest(
                request_id=uuid4().hex,
                action=WorkerAction.LOGS,
                handle=handle,
                tail=tail,
                max_bytes=max_bytes,
            )
        )
        self._check_handle(reply.logs.handle, handle)
        if len(reply.logs.text.encode("utf-8")) > max_bytes:
            raise ProviderError("worker_logs_too_large", "Worker logs exceed the requested byte limit")
        return reply.logs

    async def progress(self, handle: JobHandle) -> str | None:
        """What the job's operation says about how far it is; None while it says nothing."""
        self._check_key(handle.key)
        reply = await self._call(
            WorkerRequest(request_id=uuid4().hex, action=WorkerAction.PROGRESS, handle=handle)
        )
        return reply.progress

    async def check_mounts(self, spec: ProjectSpec) -> tuple[Mapping[str, str], Mapping[str, str]]:
        """What the worker reads in the check file of each mount source ``spec`` names, and the error
        code of every source it cannot mount or read, both by source; the Project is not prepared."""
        self._check_project(spec.key)
        reply = await self._call(
            WorkerRequest(request_id=uuid4().hex, action=WorkerAction.CHECK_MOUNTS, project_spec=spec)
        )
        if {*reply.mount_tokens, *reply.mount_errors} != {mount.source for mount in spec.container.mounts}:
            raise ProviderError("worker_reply_mismatch", "Worker answered other mounts than asked")
        return reply.mount_tokens, reply.mount_errors

    async def check_readiness(self, spec: ProjectSpec) -> tuple[Mapping[str, str], int]:
        """Whether the worker could run ``spec``'s container now: why each failed readiness check
        fails, by check (``READINESS_CHECKS``; empty when every one passed), and the bytes free on the
        disk holding the worker's state. The Project is not prepared and its image is not pulled."""
        self._check_project(spec.key)
        reply = await self._call(
            WorkerRequest(request_id=uuid4().hex, action=WorkerAction.CHECK_READINESS, project_spec=spec)
        )
        return reply.readiness_errors, reply.free_bytes

    async def pull_image(self, image: str) -> ImageState:
        """Let the worker pull ``image``, named by its tag or its digest, and say how far that is. It does not
        wait for the pull: ask again while the state is ``pulling``. Once it is ``ready``, ``pinned`` is the
        name for a ``ContainerSpec``. No Project is needed."""
        reply = await self._call(
            WorkerRequest(request_id=uuid4().hex, action=WorkerAction.PULL_IMAGE, image=image)
        )
        if reply.image_state.image != image:
            raise ProviderError("worker_reply_mismatch", "Worker answered for another image than asked")
        return reply.image_state

    async def open_sandbox(self, handle: ProjectHandle) -> bool:
        """Ask the worker for the sandbox of a ready Project, for the scripts of an agent; whether it is
        ready. Ask again until it is."""
        self._check_project(handle.key)
        reply = await self._call(
            WorkerRequest(request_id=uuid4().hex, action=WorkerAction.OPEN_SANDBOX, project_handle=handle)
        )
        return reply.sandbox_ready

    async def run_code(self, handle: ProjectHandle, code: CodeRun) -> CodeResult:
        """Start a script in the Project's sandbox; what is known of it so far. Sent again, it does not start
        twice."""
        self._check_project(handle.key)
        reply = await self._call(
            WorkerRequest(
                request_id=uuid4().hex, action=WorkerAction.RUN_CODE, project_handle=handle, code=code
            )
        )
        return self._checked_code(reply.code_result, code.run_id)

    async def get_code(self, handle: ProjectHandle, run_id: str) -> CodeResult:
        """What is known of a script that was started."""
        self._check_project(handle.key)
        reply = await self._call(
            WorkerRequest(
                request_id=uuid4().hex, action=WorkerAction.GET_CODE, project_handle=handle, code_id=run_id
            )
        )
        return self._checked_code(reply.code_result, run_id)

    @staticmethod
    def _checked_code(received: CodeResult, run_id: str) -> CodeResult:
        if received.run_id != run_id:
            raise ProviderError("worker_reply_mismatch", "Worker answered about another script than asked")
        return received

    async def read_file(self, handle: ProjectHandle, part: FilePart) -> bytes:
        """One part of a file in the Project's sandbox, as a script there would read it; shorter than asked
        for only at the end of the file."""
        self._check_project(handle.key)
        reply = await self._call(
            WorkerRequest(
                request_id=uuid4().hex, action=WorkerAction.READ_FILE, project_handle=handle, file_part=part
            )
        )
        try:
            data = base64.b64decode(reply.file_data, validate=True)
        except (binascii.Error, ValueError):
            data = None
        if data is None or len(data) > part.size:
            raise ProviderError("worker_reply_mismatch", "Worker sent another part of the file than asked")
        return data
