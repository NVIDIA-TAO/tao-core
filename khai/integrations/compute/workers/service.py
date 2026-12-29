# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""WorkerService dispatches host commands over a worker-initiated connection.

The service and ExecutionWorker run on the target outside the Project container.
WorkerService never opens a target listener or starts the host-side DEFT loop.
"""

import asyncio
import base64
import logging
from time import monotonic
from typing import TYPE_CHECKING, Protocol

from khai.core.contracts.compute_projects import ProjectHandle, ProjectSpec
from khai.core.contracts.images import ImageState
from khai.core.contracts.jobs import JobAdmission, JobAdmissionState, JobSpec
from khai.core.contracts.sandboxes import CodeResult, CodeRun, FilePart
from khai.core.contracts.workers import WorkerAction, WorkerReply, WorkerRequest
from khai.core.errors import ConflictError, ErrorInfo, KhaiError, ProviderError
from khai.core.interfaces.compute import ComputePort
from khai.integrations.compute.transport import validate_timeout

if TYPE_CHECKING:
    from khai.integrations.compute.connections import WorkerConnection

# How often the service prunes plans that ended past the worker's retention from its journals.
DEFAULT_PRUNE_INTERVAL_SECONDS = 3600.0


class WorkerExecutor(ComputePort, Protocol):
    """Target compute provider with durable transport-admission refusal."""

    async def reject_submission(self, spec: JobSpec, error: ErrorInfo) -> JobAdmission:
        """Persist a definitive Job refusal while preserving prior acceptance."""
        ...

    async def record_host_contact(self, observed_at: float | None = None) -> None:
        """Persist validated contact without clearing committed Project stops."""
        ...

    async def enforce_safeguards(self) -> None:
        """Enforce durable safety deadlines and report retryable engine failures."""
        ...

    async def prune_finished_plans(self) -> int:
        """Delete from the journals the plans that ended longer ago than the retention; how many."""
        ...

    async def check_mounts(self, spec: ProjectSpec) -> tuple[dict[str, str], dict[str, str]]:
        """Read the check file of each mount source the Project names: tokens and error codes by
        source."""
        ...

    async def check_readiness(self, spec: ProjectSpec) -> tuple[dict[str, str], int]:
        """Check the Project's container could run now: each failed readiness check's reason, and
        the bytes free on the disk holding the worker's state."""
        ...

    async def pull_image(self, image: str) -> ImageState:
        """Start to pull the image, once however often it is asked for; how far that is."""
        ...

    async def open_sandbox(self, handle: ProjectHandle) -> bool:
        """Make the sandbox for the scripts of an agent; whether it is ready."""
        ...

    async def run_code(self, handle: ProjectHandle, code: CodeRun) -> CodeResult:
        """Start a script there, once for its id; what is known of it."""
        ...

    async def get_code(self, handle: ProjectHandle, run_id: str) -> CodeResult:
        """What is known of a script."""
        ...

    async def read_file(self, handle: ProjectHandle, part: FilePart) -> bytes:
        """One part of a file, as a script would read it."""
        ...


class WorkerService:
    """Own the outbound connection and delegate registered commands to a worker."""

    def __init__(
        self,
        worker: WorkerExecutor,
        *,
        safeguard_interval_seconds: float = 1,
        prune_interval_seconds: float = DEFAULT_PRUNE_INTERVAL_SECONDS,
    ) -> None:
        validate_timeout(safeguard_interval_seconds)
        validate_timeout(prune_interval_seconds)
        self.safeguard_interval_seconds = safeguard_interval_seconds
        self.prune_interval_seconds = prune_interval_seconds
        self.worker = worker
        self._connection: WorkerConnection | None = None
        self._stop: asyncio.Event | None = None
        self._started = False
        self._closed = False
        self._run_task: asyncio.Task | None = None
        self._finished = asyncio.Event()

    async def run(self, connection: "WorkerConnection", stop: asyncio.Event) -> None:
        """Keep the durable safety watchdog active even while the host is disconnected."""
        if self._started or self._closed:
            raise ConflictError("worker_service_started", "Worker service cannot be started twice")
        self._started = True
        self._run_task = asyncio.current_task()
        self._connection = connection
        self._stop = stop
        tasks = ()
        try:
            connection.set_rejection_handler(self.reject)
            connection.set_host_contact_handler(self.worker.record_host_contact)

            async def safeguards() -> None:
                attempts = 0
                first_failure = last_warning = 0.0
                next_prune = monotonic()  # the first pass prunes plans that ended before this start
                while not stop.is_set():
                    try:
                        await self.worker.enforce_safeguards()
                        attempts = 0
                    except ProviderError as error:
                        if error.code != "worker_safeguard_retryable" or not error.info.retryable:
                            raise
                        now = monotonic()
                        attempts += 1
                        if attempts == 1:
                            first_failure = now
                        if attempts == 1 or now - last_warning >= 60:
                            logging.getLogger(__name__).warning(
                                "Worker safety enforcement deferred; retrying Docker operations "
                                "(attempts=%d elapsed_seconds=%.0f)",
                                attempts,
                                now - first_failure,
                            )
                            last_warning = now
                    if monotonic() >= next_prune:
                        next_prune = monotonic() + self.prune_interval_seconds
                        await self._prune()
                    try:
                        await asyncio.wait_for(stop.wait(), self.safeguard_interval_seconds)
                    except asyncio.TimeoutError:
                        pass

            tasks = (asyncio.create_task(connection.run(stop)), asyncio.create_task(safeguards()))
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                await task
            # A normal watchdog exit means stop was requested. Let the reader
            # finish shutdown before draining the final set of accepted effects.
            if tasks[1] in done and tasks[0] not in done:
                await tasks[0]
        finally:
            stop.set()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            # Accepted effects must settle before bootstrap releases the SDK.
            try:
                await connection.drain()
            finally:
                self._finished.set()

    async def _prune(self) -> None:
        """Prune the worker journals; a failure is logged and waits for the next interval."""
        try:
            await self.worker.prune_finished_plans()
        except KhaiError as error:
            logging.getLogger(__name__).warning(
                "Pruning finished plans from the worker journals failed (error=%s); retrying in %.0f s",
                error.code,
                self.prune_interval_seconds,
            )

    async def dispatch(self, request: WorkerRequest) -> WorkerReply:
        """Delegate a validated command and normalize safe, correlated failures."""
        response = {"request_id": request.request_id, "action": request.action}
        try:
            action = request.action
            if action is WorkerAction.PREPARE_PROJECT:
                response["project_handle"] = await self.worker.prepare_project(request.project_spec)
            elif action is WorkerAction.LOOKUP_PROJECT:
                response["project_handle"] = await self.worker.lookup_project(request.project_key)
            elif action is WorkerAction.GET_PROJECT:
                response["project_snapshot"] = await self.worker.get_project(request.project_handle)
            elif action is WorkerAction.CLOSE_PROJECT:
                response["project_snapshot"] = await self.worker.close_project(request.project_handle)
            elif action is WorkerAction.CANCEL_PROJECT:
                response["project_snapshot"] = await self.worker.cancel_project(request.project_handle)
            elif action is WorkerAction.SUBMIT:
                response["handle"] = await self.worker.submit(request.spec)
            elif action is WorkerAction.LOOKUP:
                response["handle"] = await self.worker.lookup(request.key, request.submission_key)
            elif action is WorkerAction.ADMISSION:
                response["admission"] = await self.worker.admission(request.handle)
            elif action is WorkerAction.GET:
                response["snapshot"] = await self.worker.get(request.handle)
            elif action is WorkerAction.RESULT:
                response["result"] = await self.worker.result(request.handle)
            elif action is WorkerAction.CANCEL:
                response["snapshot"] = await self.worker.cancel(request.handle)
            elif action is WorkerAction.LOGS:
                response["logs"] = await self.worker.logs(
                    request.handle, tail=request.tail, max_bytes=request.max_bytes
                )
            elif action is WorkerAction.PROGRESS:
                response["progress"] = await self.worker.progress(request.handle)
            elif action is WorkerAction.CHECK_MOUNTS:
                tokens, errors = await self.worker.check_mounts(request.project_spec)
                response.update(mount_tokens=tokens, mount_errors=errors)
            elif action is WorkerAction.CHECK_READINESS:
                errors, free_bytes = await self.worker.check_readiness(request.project_spec)
                response.update(readiness_errors=errors, free_bytes=free_bytes)
            elif action is WorkerAction.PULL_IMAGE:
                response["image_state"] = await self.worker.pull_image(request.image)
            elif action is WorkerAction.OPEN_SANDBOX:
                response["sandbox_ready"] = await self.worker.open_sandbox(request.project_handle)
            elif action is WorkerAction.RUN_CODE:
                response["code_result"] = await self.worker.run_code(request.project_handle, request.code)
            elif action is WorkerAction.GET_CODE:
                response["code_result"] = await self.worker.get_code(request.project_handle, request.code_id)
            elif action is WorkerAction.READ_FILE:
                data = await self.worker.read_file(request.project_handle, request.file_part)
                response["file_data"] = base64.b64encode(data).decode("ascii")
            return WorkerReply(**response)
        except KhaiError as error:
            return WorkerReply(request_id=request.request_id, action=request.action, error=error.info)
        except Exception:
            return WorkerReply(
                request_id=request.request_id,
                action=request.action,
                error=KhaiError("worker_internal_error", "Worker command could not be completed").info,
            )

    async def reject(self, request: WorkerRequest, error: ErrorInfo) -> WorkerReply:
        """Distinguish transient dispatch capacity from durable Job refusals."""
        try:
            if error.code == "worker_request_limit" and error.retryable:
                # This correlation was refused before dispatch. It says nothing
                # about the Job identity and must not create a permanent tombstone.
                return WorkerReply(
                    request_id=request.request_id,
                    action=request.action,
                    error=ProviderError(
                        error.code,
                        "Worker request capacity reached before dispatch",
                        details={"request_admission": "not_dispatched"},
                        retryable=True,
                    ).info,
                )
            if request.action is WorkerAction.SUBMIT:
                decision = await self.worker.reject_submission(request.spec, error)
                if decision.state is JobAdmissionState.ACCEPTED:
                    return WorkerReply(
                        request_id=request.request_id, action=request.action, handle=decision.handle
                    )
                error = decision.error
            return WorkerReply(request_id=request.request_id, action=request.action, error=error)
        except KhaiError as failure:
            return WorkerReply(request_id=request.request_id, action=request.action, error=failure.info)
        except Exception:
            return WorkerReply(
                request_id=request.request_id,
                action=request.action,
                error=KhaiError("worker_internal_error", "Worker refusal could not be persisted").info,
            )

    async def close(self) -> None:
        """Request connection shutdown and drain accepted commands, without stopping Projects."""
        self._closed = True
        if self._stop is not None:
            self._stop.set()
        if self._run_task is not None and self._run_task is not asyncio.current_task():
            # Stop the reader before taking a final snapshot of accepted work.
            await self._finished.wait()
        if self._connection is not None:
            await self._connection.drain()
