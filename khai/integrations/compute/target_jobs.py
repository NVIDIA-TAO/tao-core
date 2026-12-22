# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Disposable target Projects. The compute journals hold opaque IDs and a transfer digest."""

from __future__ import annotations

import asyncio
import re
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from khai.core.contracts.callbacks import ExecutionRef
from khai.core.contracts.compute_projects import ProjectKey, ProjectSpec, ProjectState, project_handle
from khai.core.contracts.jobs import (
    ContainerSpec,
    JobKey,
    JobSpec,
    JobState,
    ResourceRequirements,
    job_handle,
)
from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.errors import KhaiError, ProviderError, ValidationError
from khai.core.interfaces.compute import ComputePort
from khai.integrations.compute.backends.registered import registered_controller
from khai.integrations.compute.script_jobs import _confirmed_refusal, _settle

if TYPE_CHECKING:
    from khai.integrations.compute.connections import WorkerEndpoint

# The sandbox has an independent lifetime. Input transfer time is separate from
# the command deadline enforced by the worker. Output starts only after deletion.
_STAGE_SECONDS = 1800
_OUTPUT_SECONDS = 1800
_START = ("python3", "-I", "-B", "-c", "import time; time.sleep(2700)")


def _profile(image: str, device: int | None, digest: str) -> ContainerSpec:
    return ContainerSpec(
        image=image, argv=_START,
        resources=ResourceRequirements(
            gpu_devices=() if device is None else (str(device),),
            cpu_millis=4000, memory_bytes=24 * 1024**3,
        ),
        docker_options={"openshell_target": digest, "isolated_script": True},
    )


def _validate(container: ContainerSpec, *, job: bool) -> str:
    invalid = ValidationError("invalid_target_profile", "Expected an isolated OpenShell target profile")
    if not isinstance(container, ContainerSpec):
        raise invalid
    digest = container.docker_options.get("openshell_target")
    devices = container.resources.gpu_devices
    if (
        not isinstance(digest, str) or re.fullmatch("[0-9a-f]{64}", digest) is None
        or container.docker_options.get("isolated_script") is not True
        or len(devices) > 1 or (devices and not re.fullmatch("[0-9]{1,3}", devices[0]))
    ):
        raise invalid
    device = int(devices[0]) if devices else None
    if device is not None and device > 255:
        raise invalid
    expected = _profile(container.image, device, digest)
    if container != (replace(expected, argv=("khai-target", digest)) if job else expected):
        raise invalid
    return digest


def validate_target_project(container: ContainerSpec) -> str:
    """Check every caller-controlled startup field and return its transfer digest."""
    return _validate(container, job=False)


def validate_target_job(container: ContainerSpec) -> str:
    """The only permissible Job is the worker-owned target launcher."""
    return _validate(container, job=True)


def target_requests(
    registration: WorkerRegistration, message: dict[str, Any], digest: str,
) -> tuple[ProjectSpec, JobSpec]:
    """Bind a single transfer to a single Project, Run, Job and registered worker."""
    device = message["device"]
    if not registration.supports_targets or (
        registration.target_images and message["image"] not in registration.target_images
    ) or (
        device is not None and (type(device) is not int or device not in {g.index for g in registration.gpus})
    ):
        raise ValidationError("invalid_target_profile", "Target device is unavailable")
    # Keep the operator's opaque job ID searchable after a restart. Both the
    # preflight and command have their own disposable sandbox and transfer.
    stage = "probe" if message["interpreter"] == "probe" else "job"
    identity = f"target-{stage}-{message['job_id']}"
    key = ProjectKey(
        scope=registration.scope, target_id=registration.target_id, plan_id=identity, project_id=identity,
    )
    profile = _profile(message["image"], device, digest)
    validate_target_project(profile)
    project = ProjectSpec(key=key, container=profile, execution_budget_seconds=2400)
    execution = ExecutionRef(plan_id=identity, project_id=identity, run_id=identity, job_id=identity)
    job = JobSpec(
        key=JobKey(scope=key.scope, target_id=key.target_id, execution=execution),
        submission_key=identity, container=replace(profile, argv=("khai-target", digest)),
    )
    return project, job


async def _run(controller: ComputePort, project: ProjectSpec, job: JobSpec) -> str | None:
    try:
        handle = await controller.prepare_project(project)
    except KhaiError as error:
        if await _confirmed_refusal(controller, project, error):
            return "device_reserved" if error.code == "gpu_busy" else "worker_busy"
        raise
    while True:
        state = (await controller.get_project(handle)).state
        if state == ProjectState.READY:
            break
        if state != ProjectState.STARTING:
            raise ProviderError("target_start_failed", "Target Project could not start")
        await asyncio.sleep(0.25)
    operation = await controller.submit(job)
    while True:
        snapshot = await controller.get(operation)
        if snapshot.state == JobState.SUCCEEDED and snapshot.exit_code == 0:
            return
        if snapshot.state.terminal or snapshot.state == JobState.UNKNOWN:
            raise ProviderError("target_execution_unknown", "No confirmed target supervisor exit")
        await asyncio.sleep(0.25)


async def _close(
    controller: ComputePort, project: ProjectSpec, finished: bool, stop: asyncio.Event,
) -> None:
    try:
        await _settle(controller, project, finished, timeout=_OUTPUT_SECONDS + 30 if finished else 30)
    except ProviderError:
        if not (finished and stop.is_set()):
            raise
        # Revoking the output stream can interrupt the close reply. Require
        # independent proof of deletion before releasing the lease.
        snapshot = await controller.get_project(project_handle(project))
        if snapshot.state != ProjectState.CLOSED or snapshot.stop_reason:
            raise


async def registered_transfer(
    listener: WorkerEndpoint, registration: WorkerRegistration, journals: Path,
    message: dict[str, Any], files: dict[str, Path], staging: Path, stop: asyncio.Event,
) -> dict[str, Any]:
    """Wait for worker-confirmed removal and verified outputs before returning the result."""
    from khai.integrations.compute.target_session import TargetTransfer

    transfer = TargetTransfer(message, files, staging, cancelled=stop.is_set)
    cancelled = {"exit_code": None, "stopped": "cancelled", "cleanup": "confirmed", "artifacts": []}
    project, job = target_requests(registration, message, transfer.digest)
    controller = await asyncio.to_thread(
        registered_controller, listener, registration, journals, pin_registration=True,
    )
    with listener.target_command(registration, job_handle(job), transfer):
        if stop.is_set():
            return cancelled
        task = asyncio.create_task(_run(controller, project, job))
        cancel = asyncio.create_task(stop.wait())
        finished = False
        try:
            done, _ = await asyncio.wait(
                (task, cancel), timeout=_STAGE_SECONDS + message["timeout_seconds"] + 60,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if cancel in done:
                return cancelled
            if task not in done:
                raise ProviderError("target_execution_unknown", "Target worker timed out")
            refusal = task.result()
            if refusal:
                return {"exit_code": None, "error": refusal, "cleanup": "confirmed", "artifacts": []}
            finished = True
        finally:
            task.cancel()
            cancel.cancel()
            try:
                await asyncio.gather(task, cancel, return_exceptions=True)
            finally:
                await _close(controller, project, finished, stop)
        if stop.is_set():
            return cancelled
        try:
            return transfer.finish()
        except KhaiError:
            # A complete supervisor exit without a complete transfer cannot publish anything.
            raise ProviderError("target_execution_unknown", "Target result incomplete") from None
