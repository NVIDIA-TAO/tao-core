# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Disposable OpenShell CPU Projects with private, digest-bound command delivery.

Only the command digest goes into the Job journal. The worker obtains the matching
payload through the Job's private reply channel and consumes it before starting
the process. It must never export the payload as an environment variable.
"""

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import ClassVar

from khai.core.contracts.callbacks import ExecutionRef
from khai.core.contracts.compute_projects import ProjectKey, ProjectSpec
from khai.core.contracts.jobs import ContainerSpec, JobKey, JobSpec, ResourceRequirements
from khai.core.contracts.targets import MAX_TIMEOUT
from khai.core.contracts.wire import WireRecord
from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.errors import ValidationError
from khai.core.interfaces.sandbox import (
    MAX_CPU_PAYLOAD_BYTES,
    MAX_SESSION_ARGV_BYTES,
    MAX_SESSION_COMMAND_BYTES,
    MAX_SESSION_SCRIPT_BYTES,
    MAX_SNAPSHOT_BYTES,
)
from khai.integrations.compute.object_url_messages import MAX_CREDENTIAL_CHARS

CPU_CREDENTIAL = "KHAI_CPU_COMMAND"
CPU_WORKDIR = "/sandbox"
# Base64 uses four characters for every three bytes. Limit the complete encoded record.
MAX_PAYLOAD_BYTES = min(MAX_CPU_PAYLOAD_BYTES, MAX_CREDENTIAL_CHARS // 4 * 3)
_PROJECT = "khai.openshell.cpu.project.v1"
_JOB = "khai.openshell.cpu.job.v1"
_INTERPRETERS = {
    "python": ("python3", "-I", "-B", "-"),
    "bash": ("/bin/bash", "--noprofile", "--norc", "-s", "--"),
}


@dataclass(frozen=True, kw_only=True)
class CpuCommand:
    """Validated arguments and standard input for a single OpenShell execution."""

    argv: tuple[str, ...] = field(repr=False)
    stdin: bytes = field(repr=False)
    timeout_seconds: int
    session: bool = False
    command_sha256: str = ""
    snapshot_sha256: str = ""
    inputs_sha256: str = ""


@dataclass(frozen=True, kw_only=True)
class _Payload(WireRecord):
    """Private command record, serialized as canonical UTF-8 JSON on both peers."""

    interpreter: str
    script: str = field(repr=False)
    argv: tuple[str, ...] = field(repr=False)
    timeout_seconds: int

    def _validate(self) -> None:
        if self.interpreter == "argv":
            valid = not self.script and 0 < len(self.argv) <= 1024 and bool(self.argv[0].strip())
        else:
            valid = self.interpreter in _INTERPRETERS and bool(self.script) and not self.argv
        if (
            not valid
            or not 1 <= self.timeout_seconds <= MAX_TIMEOUT
            or len(self.script) + sum(map(len, self.argv)) > MAX_SESSION_COMMAND_BYTES
            or "\x00" in self.script
            or any("\x00" in arg for arg in self.argv)
        ):
            raise ValidationError("invalid_cpu_command", "Invalid OpenShell CPU command")

    def encode(self, *, session: bool = False) -> bytes:
        try:
            payload = json.dumps(
                self.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        except UnicodeEncodeError:
            raise ValidationError("invalid_cpu_command", "Expected a UTF-8 CPU command") from None
        if session:
            if (
                len(payload) > MAX_SESSION_COMMAND_BYTES
                or len(self.script.encode()) > MAX_SESSION_SCRIPT_BYTES
                or sum(len(arg.encode()) + 1 for arg in self.argv) > MAX_SESSION_ARGV_BYTES
            ):
                raise ValidationError("invalid_cpu_command", "Command exceeds the session size limit")
        elif len(payload) > MAX_PAYLOAD_BYTES:
            raise ValidationError("invalid_cpu_command", "CPU command exceeds the private reply limit")
        return payload


@dataclass(frozen=True, kw_only=True)
class _SessionTicket(WireRecord):
    """A unique, Job-bound reference to three live byte streams on this connection."""

    WIRE_VERSION: ClassVar[int] = 2
    identity: str
    command_sha256: str
    snapshot_sha256: str
    inputs_sha256: str

    def _validate(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", self.identity) or not all(
            re.fullmatch("[0-9a-f]{64}", value)
            for value in (self.command_sha256, self.snapshot_sha256, self.inputs_sha256)
        ):
            raise ValidationError("invalid_cpu_command", "Invalid session ticket")

    def encode(self) -> bytes:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode()


def session_command(ticket: CpuCommand, payload: bytes) -> CpuCommand:
    """Verify the private command before passing any bytes to the sandbox."""
    if (
        not ticket.session or type(payload) is not bytes or len(payload) > MAX_SESSION_COMMAND_BYTES
        or ticket.command_sha256 != hashlib.sha256(payload).hexdigest()
    ):
        raise ValidationError("invalid_cpu_command", "Session command digest mismatch")
    try:
        record = _Payload.from_dict(json.loads(payload.decode("utf-8")))
        if record.encode(session=True) != payload:
            raise ValueError
    except (ValueError, RecursionError):
        raise ValidationError("invalid_cpu_command", "Invalid session command") from None
    return CpuCommand(
        argv=record.argv or _INTERPRETERS[record.interpreter], stdin=record.script.encode(),
        timeout_seconds=record.timeout_seconds, session=True, command_sha256=ticket.command_sha256,
        snapshot_sha256=ticket.snapshot_sha256, inputs_sha256=ticket.inputs_sha256,
    )


def decode_cpu_command(payload: bytes, digest: str) -> CpuCommand:
    """Verify the Job's digest, schema, limits and unique encoding before interpreting a command."""
    if (
        type(payload) is not bytes
        or len(payload) > MAX_PAYLOAD_BYTES
        or hashlib.sha256(payload).hexdigest() != digest
    ):
        raise ValidationError("invalid_cpu_command", "CPU command does not match its Job")
    try:
        raw = json.loads(payload.decode("utf-8"))
        if isinstance(raw, dict) and raw.get("schema_version") == _SessionTicket.WIRE_VERSION:
            ticket = _SessionTicket.from_dict(raw)
            if ticket.encode() != payload:
                raise ValueError
            return CpuCommand(
                argv=(), stdin=b"", timeout_seconds=0, session=True, command_sha256=ticket.command_sha256,
                snapshot_sha256=ticket.snapshot_sha256, inputs_sha256=ticket.inputs_sha256,
            )
        record = _Payload.from_dict(raw)
        if record.encode() != payload:
            raise ValueError
    except (ValueError, RecursionError):
        raise ValidationError("invalid_cpu_command", "Invalid private CPU command") from None
    return CpuCommand(
        argv=record.argv or _INTERPRETERS[record.interpreter],
        stdin=record.script.encode("utf-8"),
        timeout_seconds=record.timeout_seconds,
    )


def _profile(image: str, digest: str | None = None) -> ContainerSpec:
    # The explicit OpenShell marker also makes a legacy Docker worker refuse this profile.
    return ContainerSpec(
        image=image,
        argv=(_PROJECT,) if digest is None else (_JOB, digest),
        workdir=CPU_WORKDIR,
        resources=ResourceRequirements(cpu_millis=2000, memory_bytes=4 * 1024**3),
        docker_options={"isolated_script": True, "openshell_cpu": 1},
        credentials=() if digest is None else (CPU_CREDENTIAL,),
    )


def _validate(container: ContainerSpec, image: str, digest: str | None = None) -> None:
    if not isinstance(container, ContainerSpec):
        raise ValidationError("invalid_container_request", "Expected an OpenShell CPU profile")
    if container.image != image:
        raise ValidationError("image_not_allowed", "The CPU image is not approved on this worker")
    if (
        container != _profile(image, digest)
        or container.docker_options.get("isolated_script") is not True
        or type(container.docker_options.get("openshell_cpu")) is not int
    ):
        raise ValidationError("invalid_container_request", "Expected the isolated OpenShell CPU profile")


def validate_cpu_project(container: ContainerSpec, image: str) -> None:
    """Require the exact worker-approved startup profile, without a user-controlled entrypoint."""
    _validate(container, image)


def validate_cpu_job(container: ContainerSpec, image: str) -> str:
    """Require the isolated Job profile and return its expected private payload digest."""
    if (
        not isinstance(container, ContainerSpec)
        or len(container.argv) != 2
        or not re.fullmatch("[0-9a-f]{64}", container.argv[1])
    ):
        raise ValidationError("invalid_container_request", "Expected a CPU command digest")
    digest = container.argv[1]
    _validate(container, image, digest)
    return digest


def cpu_requests(
    registration: WorkerRegistration,
    image: str,
    identity: str,
    *,
    interpreter: str,
    script: str = "",
    argv: tuple[str, ...] = (),
    timeout_seconds: int = 60,
) -> tuple[ProjectSpec, JobSpec, bytes]:
    """Build a disposable Project, its only Job and the separate private payload for that Job."""
    payload = _Payload(
        interpreter=interpreter, script=script, argv=argv, timeout_seconds=timeout_seconds
    ).encode()
    return _requests(registration, image, identity, payload)


def session_requests(
    registration: WorkerRegistration, image: str, identity: str, *, workspace: bytes, inputs: bytes,
    interpreter: str, script: str, argv: tuple[str, ...], timeout_seconds: int,
) -> tuple[ProjectSpec, JobSpec, bytes, bytes]:
    """Bind a fresh disposable Job to this command and this exact workspace generation."""
    if any(
        type(tree) is not bytes or not 0 < len(tree) <= MAX_SNAPSHOT_BYTES for tree in (workspace, inputs)
    ):
        raise ValidationError("invalid_cpu_command", "Invalid workspace size")
    command = _Payload(
        interpreter=interpreter, script=script, argv=argv, timeout_seconds=timeout_seconds
    ).encode(session=True)
    ticket = _SessionTicket(
        identity=identity, command_sha256=hashlib.sha256(command).hexdigest(),
        snapshot_sha256=hashlib.sha256(workspace).hexdigest(),
        inputs_sha256=hashlib.sha256(inputs).hexdigest(),
    ).encode()
    return (*_requests(registration, image, identity, ticket), command)


def _requests(
    registration: WorkerRegistration, image: str, identity: str, payload: bytes,
) -> tuple[ProjectSpec, JobSpec, bytes]:
    if (
        not isinstance(registration, WorkerRegistration)
        or registration.runtime != "openshell"
        or registration.gpus
        or registration.gpu_error is not None
        or type(identity) is not str
        or not re.fullmatch("[A-Za-z0-9][A-Za-z0-9._-]{0,127}", identity)
    ):
        raise ValidationError("invalid_cpu_profile", "Expected an OpenShell CPU worker and script identity")
    key = ProjectKey(
        scope=registration.scope, target_id=registration.target_id, plan_id=identity, project_id=identity
    )
    execution = ExecutionRef(plan_id=identity, project_id=identity, run_id=identity, job_id=identity)
    project = ProjectSpec(key=key, container=_profile(image))
    job = JobSpec(
        key=JobKey(scope=key.scope, target_id=key.target_id, execution=execution),
        submission_key=identity,
        container=_profile(image, hashlib.sha256(payload).hexdigest()),
    )
    return project, job, payload
