# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Disposable CPU and GPU script Projects over the registered worker's normal Job API."""

import asyncio
import json
import os
import sqlite3
import time
import uuid
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from khai.core.contracts.callbacks import ExecutionRef
from khai.core.contracts.compute_projects import ProjectKey, ProjectSpec, ProjectState, project_handle
from khai.core.contracts.jobs import (
    BindMount,
    ContainerSpec,
    JobKey,
    JobSpec,
    JobState,
    ResourceRequirements,
    job_handle,
)
from khai.core.contracts.worker_channels import WorkerRegistration, machine_identity, same_machine
from khai.core.errors import ConflictError, KhaiError, NotFoundError, ProviderError, ValidationError
from khai.core.interfaces.compute import ComputePort
from khai.integrations.compute.backends.registered import registered_controller
from khai.integrations.compute.connections import WorkerEndpoint
from khai.integrations.compute.cpu_jobs import cpu_requests, session_requests
from khai.integrations.compute.cpu_session import SessionTransfer
from khai.integrations.compute.transport import RequestNotSentError

_STARTUP_SECONDS = 30
_CLEANUP_SECONDS = 25
_RESULT_GRACE = 5
_POLL = 0.25
_EVENT = Callable[[dict[str, Any]], None]
_ERRORS = (KhaiError, OSError, sqlite3.Error, asyncio.TimeoutError)


def _requests(
    registration: WorkerRegistration, image: str, gpu: int, mounts: tuple[BindMount, ...],
    argv: tuple[str, ...], timeout: int, identity: str,
) -> tuple[ProjectSpec, JobSpec]:
    """The trusted launcher reads the actual script from its private command bind."""
    uid, gid = os.geteuid(), os.getegid()
    openshell = registration.runtime == "openshell-gpu"
    workdir = "/sandbox/work" if openshell else "/sandbox"
    if (
        registration.runtime not in ("docker", "openshell-gpu")
        or not uid or not gid or type(timeout) is not int or not 1 <= timeout <= 600
        or type(gpu) is not int or not any(device.index == gpu for device in registration.gpus)
        or len(argv) != 6 or argv[:4] != ("python3", "-I", "-B", "-c")
        or [m.target for m in mounts if not m.read_only] != [workdir]
        or not any(m.read_only and m.target == "/khai-command" for m in mounts)
    ):
        raise ValidationError("invalid_gpu_profile", "Invalid isolated GPU script request")
    key = ProjectKey(
        scope=registration.scope, target_id=registration.target_id, plan_id=identity, project_id=identity,
    )
    # A host crash must not leave an idle container alive indefinitely, even if heartbeats continue.
    container = ContainerSpec(
        image=image, mounts=mounts, workdir=workdir,
        argv=("python3", "-I", "-B", "-c", f"import time; time.sleep({timeout + 60})"),
        environment={
            "HOME": "/tmp", "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1",
            **({"CUDA_VISIBLE_DEVICES": "0"} if openshell else {"NVIDIA_VISIBLE_DEVICES": str(gpu)}),
        },
        resources=ResourceRequirements(
            cpu_millis=4000, memory_bytes=24 * 1024**3, gpu_devices=(str(gpu),),
        ),
        docker_options={
            "isolated_script": True, "user": f"{uid}:{gid}", "read_only": True, "init": True,
            "network_mode": "none", "ipc_mode": "private", "shm_size": "2g",
        },
    )
    project = ProjectSpec(key=key, container=container, execution_budget_seconds=timeout + _RESULT_GRACE)
    execution = ExecutionRef(plan_id=key.plan_id, project_id=key.project_id, run_id=identity, job_id=identity)
    job = JobSpec(
        key=JobKey(scope=key.scope, target_id=key.target_id, execution=execution),
        submission_key=identity, container=replace(container, argv=argv),
    )
    return project, job


def _last_frame(text: str) -> dict[str, Any]:
    """Ignore partial journal writes and never forward unframed worker diagnostics."""
    head, newline, _ = text.rpartition("\n")
    if newline:
        try:
            frame = json.loads(head.rsplit("\n", 1)[-1])
        except (ValueError, RecursionError):
            return {}
        if isinstance(frame, dict):
            return frame
    return {}


def _result(frame: dict[str, Any], schema: str) -> dict[str, Any]:
    """Require the complete final launcher envelope before trusting a child exit status."""
    counts = ("duration_ms", "stdout_bytes", "stderr_bytes")
    streams = ("stdout", "stderr")
    code = frame.get("exit_code")
    valid_exit = type(code) is int if frame.get("stopped") is None else code is None
    if (
        set(frame) != {"schema", "exit_code", "stopped", "truncated", *counts, *streams}
        or frame["schema"] != schema
        or frame["stopped"] not in (None, "timeout", "output_limit")
        or not valid_exit
        or type(frame["truncated"]) is not bool
        or any(type(frame[k]) is not int or frame[k] < 0 for k in counts)
        or any(not isinstance(frame[k], str) or len(frame[k]) > 8400 for k in streams)
    ):
        raise ProviderError("script_result_invalid", "The worker did not return a valid result")
    return {k: v for k, v in frame.items() if k != "schema"}


async def _execute(controller: ComputePort, job: JobSpec, emit: _EVENT) -> dict[str, Any]:
    cpu = job.container is not None and "openshell_cpu" in job.container.docker_options
    schema = "khai.cpu-result.v1" if cpu else "khai.gpu-result.v1"
    handle = await controller.submit(job)
    previous = None
    while True:
        snapshot = await controller.get(handle)
        # GPU launchers report a separate child exit. The OpenShell worker observes
        # the command directly, so a nonzero exit also has a valid result.
        if snapshot.state == JobState.SUCCEEDED or (
            cpu and snapshot.state == JobState.FAILED and snapshot.exit_code is not None
        ):
            # A status read may observe process exit just before the worker finishes draining output.
            for delay in (0, 0.05, 0.1, 0.2, 0.4):
                await asyncio.sleep(delay)
                logs = await controller.logs(handle, tail=1, max_bytes=131072)
                frame = _last_frame(logs.text)
                if not logs.incomplete and frame.get("schema") == schema:
                    if cpu and (
                        frame.get("exit_code") != snapshot.exit_code or frame.get("stopped") is not None
                    ):
                        raise ProviderError("cpu_result_invalid", "Inconsistent CPU exit evidence")
                    return _result(frame, schema)
            if cpu:
                raise ProviderError("cpu_result_missing", "Missing or incomplete CPU result")
            raise ProviderError("gpu_result_missing", "Missing or incomplete GPU script result")
        if snapshot.state.terminal or snapshot.state == JobState.UNKNOWN:
            if cpu:
                raise ProviderError("cpu_execution_unknown", "Cannot confirm CPU execution. Do not retry.")
            raise ProviderError("gpu_execution_failed", "The GPU supervisor could not confirm execution")
        event = {"state": snapshot.state.value}
        if not cpu and snapshot.state == JobState.RUNNING:
            logs = await controller.logs(handle, tail=1, max_bytes=4096)
            frame = _last_frame(logs.text)
            if frame.get("schema") == "khai.gpu-progress.v1" and isinstance(frame.get("output"), str):
                event["output"] = frame["output"][-320:]
        if event != previous:
            emit(event)
            previous = event
        await asyncio.sleep(_POLL)


async def _confirmed_refusal(controller: ComputePort, project: ProjectSpec, error: KhaiError) -> bool:
    """A capacity conflict is safe only for a reservation the worker confirms it never held."""
    if error.code not in ("gpu_busy", "worker_project_capacity"):
        return False
    try:
        snapshot = await controller.get_project(project_handle(project))
    except _ERRORS:
        return False
    return (
        snapshot.version == 0 and snapshot.state == ProjectState.FAILED
        and snapshot.error is not None and snapshot.error.code == "project_not_prepared"
    )


async def _stop(controller: ComputePort, project: ProjectSpec, finished: bool) -> None:
    """Close one completed Project or cancel its entire container, including surviving descendants."""
    handle = await controller.lookup_project(project.key)
    if handle is None:
        return  # No durable preparation reservation, so no worker request could have been sent.
    if handle != project_handle(project):
        raise ProviderError("script_project_mismatch", "The script project identity changed")
    # Even when disconnected, the controller must record the stop intent before contacting the worker.
    stop = controller.close_project if finished else controller.cancel_project
    delay = _POLL
    while True:
        try:
            snapshot = await stop(handle)
            break
        except NotFoundError as error:
            # A pre-admission refusal can leave a host-only reservation. The controller verifies it.
            if error.code != "project_not_found":
                raise
            snapshot = await controller.get_project(handle)
            break
        except RequestNotSentError as error:
            # A cancelled RPC can still be in flight. Wait for its response before sending the stop.
            if error.code != "worker_busy":
                raise
            await asyncio.sleep(delay)
            delay = min(delay * 2, 2)
    while not snapshot.state.terminal:
        await asyncio.sleep(_POLL)
        snapshot = await controller.get_project(handle)


async def _settle(
    controller: ComputePort, project: ProjectSpec, finished: bool, *, timeout: float,
) -> None:
    """Keep ownership until the bounded stop has settled even if the caller cancels twice."""
    stop = asyncio.create_task(asyncio.wait_for(_stop(controller, project, finished), timeout))
    cancelled = False
    try:
        while not stop.done():
            try:
                await asyncio.shield(stop)
            except asyncio.CancelledError:
                cancelled = True
        stop.result()
    except (*_ERRORS, asyncio.CancelledError):
        raise ProviderError("cleanup_uncertain", "Script termination is unconfirmed. Do not retry.") from None
    if cancelled:
        raise asyncio.CancelledError


class ScriptJobs:
    """Submit once to the approved local worker process and retain host-side reconciliation records."""

    def __init__(self, listener: WorkerEndpoint, journals: Path) -> None:
        self._listener = listener
        self._journals = journals

    async def run(
        self, *, registration: WorkerRegistration, image: str, gpu: int, mounts: tuple[BindMount, ...],
        argv: tuple[str, ...], timeout_seconds: int, on_event: _EVENT,
    ) -> dict[str, Any]:
        """Run the trusted script launcher. Return only after worker-confirmed container termination."""
        identity = f"script-{uuid.uuid4().hex}"
        project, job = _requests(registration, image, gpu, mounts, argv, timeout_seconds, identity)
        if (registration not in self._listener.workers()
                or (registration.runtime != "openshell-gpu"
                    and not same_machine(registration, await asyncio.to_thread(machine_identity)))):
            raise ProviderError("gpu_unavailable", "The selected local GPU worker is unavailable")
        return await self._run(registration, project, job, timeout_seconds, on_event)

    async def run_cpu(
        self, registration: WorkerRegistration, image: str, *, interpreter: str,
        script: str = "", argv: tuple[str, ...] = (), timeout_seconds: int,
    ) -> dict[str, Any]:
        """Deliver a CPU payload only for this Job on the enrolled worker process."""
        project, job, payload = cpu_requests(
            registration, image, f"script-{uuid.uuid4().hex}", interpreter=interpreter,
            script=script, argv=argv, timeout_seconds=timeout_seconds,
        )
        with self._listener.cpu_command(registration, job_handle(job), payload):
            return await self._run(registration, project, job, timeout_seconds, None)

    async def run_session(
        self, registration: WorkerRegistration, image: str, *, workspace: bytes, inputs: bytes,
        interpreter: str, script: str, argv: tuple[str, ...], timeout_seconds: int,
        output: Callable[[str, bytes], None] | None,
    ) -> tuple[dict[str, Any], bytes]:
        """Keep streams bound to the live Job until the controller confirms Project removal."""
        project, job, ticket, command = await asyncio.to_thread(
            session_requests, registration, image, f"script-{uuid.uuid4().hex}",
            workspace=workspace, inputs=inputs, interpreter=interpreter, script=script, argv=argv,
            timeout_seconds=timeout_seconds,
        )
        session = SessionTransfer(command, workspace, inputs, output)
        with self._listener.cpu_command(registration, job_handle(job), ticket, session):
            result = await self._run(registration, project, job, timeout_seconds, None)
        if result["stopped"]:
            return result, b"{}"
        return result, session.finish(result["stdout_bytes"], result["stderr_bytes"])

    async def _run(
        self, registration: WorkerRegistration, project: ProjectSpec, job: JobSpec,
        timeout_seconds: int, on_event: _EVENT | None,
    ) -> dict[str, Any]:
        identity = job.submission_key
        cpu = registration.runtime == "openshell"
        controller = await asyncio.to_thread(
            registered_controller, self._listener, registration, self._journals, pin_registration=True,
        )

        def emit(event: dict[str, Any]) -> None:
            if on_event is not None:
                on_event({"job_id": identity, **event})

        async def prepare() -> None:
            handle = await controller.prepare_project(project)
            while True:
                state = (await controller.get_project(handle)).state
                if state == ProjectState.READY:
                    return
                if state != ProjectState.STARTING:
                    raise ProviderError("sandbox_unavailable", "The isolated project could not start")
                await asyncio.sleep(_POLL)

        emit({"state": "queued"})
        result = None
        try:
            await asyncio.wait_for(prepare(), _STARTUP_SECONDS)
            started = time.monotonic()
            try:
                result = await asyncio.wait_for(
                    _execute(controller, job, emit),
                    timeout_seconds if cpu else timeout_seconds + _RESULT_GRACE,
                )
            except asyncio.TimeoutError:
                result = {
                    "exit_code": None, "stopped": "timeout", "truncated": True,
                    "stdout": "", "stderr": "", "stdout_bytes": 0, "stderr_bytes": 0,
                    "duration_ms": int((time.monotonic() - started) * 1000),
                }
        except _ERRORS as error:
            if isinstance(error, KhaiError) and await _confirmed_refusal(controller, project, error):
                code = "gpu_busy" if error.code == "gpu_busy" else "worker_busy"
                raise ConflictError(code, "Worker at capacity. The script did not start.") from None
            if cpu:
                raise ProviderError(
                    "cpu_execution_unknown", "OpenShell CPU execution could not be confirmed. Do not retry."
                ) from None
            message = {
                "script_image_missing": "The pinned image is not cached on the selected worker",
                "unsupported_docker_option": "Update the worker to support isolated script jobs",
                "gpu_execution_failed": "The GPU supervisor could not confirm execution",
            }.get(getattr(error, "code", ""), "GPU execution failed. Check the worker and mount policy.")
            raise ProviderError("gpu_execution_failed", message) from None
        finally:
            await _settle(
                controller, project, result is not None and not result["stopped"], timeout=_CLEANUP_SECONDS,
            )
        emit({"state": "succeeded" if result["exit_code"] == 0 else "failed"})
        return {**result, "cleanup": "confirmed", "job_id": identity}
