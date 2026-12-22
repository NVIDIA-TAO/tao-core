# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit Linux WorkerService startup; the worker connects back to the host."""

import argparse
import asyncio
import ipaddress
import json
import logging
import math
import os
import signal
import sqlite3
import ssl
import stat
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Literal
from urllib.parse import urlsplit
from uuid import uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PlainValidator,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    TypeAdapter,
    field_validator,
)
from pydantic import ValidationError as DocumentValidationError

from khai.core.contracts.jobs import ResourceRequirements
from khai.core.contracts.scope import AccessScope
from khai.core.contracts.targets import valid_target_name
from khai.core.contracts.worker_channels import (
    GpuInfo,
    WorkerRegistration,
    machine_identity,
    validate_gpu_inventory,
    validate_target_images,
)
from khai.core.errors import KhaiError, ValidationError
from khai.core.worker_version import WORKER_SERVICE_VERSION
from khai.integrations.compute.tls import HostTls
from khai.integrations.compute.transport import validate_timeout
from khai.integrations.compute.workers.policy import LaunchPolicy
from khai.integrations.compute.workers.runtime import ContainerRuntime
from khai.integrations.compute.workers.settings import (
    DEFAULT_FINISHED_PLAN_RETENTION_SECONDS,
    DEFAULT_OPENSHELL_PROJECTS,
    MAX_FINISHED_PLAN_RETENTION_SECONDS,
    MIN_FINISHED_PLAN_RETENTION_SECONDS,
    RUNTIME_MARKER_NAME,
    RUNTIME_STATE_ENTRIES,
    SettingsError,
    gpu_runtime_marker,
    pinned_image,
)
from khai.integrations.compute.workers.settings import SCHEMA_VERSION as SCHEMA_VERSION
from khai.integrations.compute.workers.settings import worker_document as compose_worker_document
from khai.integrations.preflight.probes import gpu_inventory

_LOGGER = logging.getLogger(__name__)
_PACKAGE_LOGGER = "khai.integrations"
_LOG_FORMAT = "%(levelname)s %(name)s: %(message)s"


@dataclass(frozen=True, kw_only=True)
class WorkerConfiguration:
    """Target identity, execution runtime and explicit host endpoint.

    Every worker uses INET. A same-host worker configures loopback, which the
    plugin can require; any other worker configures an address reachable from its
    own machine. Docker workers can verify the host with ``host_tls``. OpenShell deployments
    can explicitly select plaintext WebSockets on a trusted network or use mutual TLS.
    GPU and target workers bind exact GPU inventories. Only GPU workers accept
    operator-specified mount roots. Docker workers use ``data_dir`` for object transfers
    and container data mounts. An OpenShell CPU or GPU worker can also accept target
    sessions when its operator supplies a separate target image allowlist.
    """

    scope: AccessScope
    target_id: str
    worker_id: str
    state_dir: Path
    docker_endpoint: str | None
    allowed_mount_roots: tuple[Path, ...]
    host: str
    host_port: int
    runtime: Literal["docker", "openshell", "openshell-gpu", "openshell-target"] = "docker"
    image: str | None = None
    gpu_devices: Mapping[str, str] | None = None
    script_root: Path | None = None
    script_image: str | None = None
    images: tuple[str, ...] = ()
    target_images: tuple[str, ...] = ()
    mount_roots: tuple[Path, ...] = ()
    transport: Literal["ws", "mtls"] | None = None
    tls_ca: Path | None = None
    tls_cert: Path | None = None
    tls_key: Path | None = None
    required_gpu_devices: tuple[str, ...] = ()
    heartbeat_interval_seconds: float = 5
    connect_timeout_seconds: float = 10
    reconnect_delay_seconds: float = 1
    expected_host_timeout_seconds: float = 30
    host_disconnect_timeout_seconds: float = 900
    max_active_projects: int = 100
    stop_timeout_seconds: int = 10
    data_dir: Path | None = None
    # How often the worker samples its resources and checks the system's health (resource_monitoring's
    # RESOURCE_INTERVAL_SECONDS: five minutes).
    telemetry_sample_seconds: float = 300.0
    forward_job_output: bool = True  # each Job's output is also written to the service's log (the journal)
    # How long the worker journals keep a plan whose Projects have all ended (default three days).
    finished_plan_retention_seconds: float = DEFAULT_FINISHED_PLAN_RETENTION_SECONDS
    host_tls: HostTls | None = None

    def __post_init__(self) -> None:
        resources = ResourceRequirements(gpu_devices=self.required_gpu_devices)
        object.__setattr__(self, "required_gpu_devices", resources.gpu_devices)
        WorkerRegistration(
            worker_id=self.worker_id,
            instance_id="configuration",
            scope=self.scope,
            target_id=self.target_id,
        )
        try:
            address = ipaddress.ip_address(self.host) if type(self.host) is str else None
        except ValueError:
            address = None
        if address is None or address.is_unspecified or address.is_multicast:
            raise ValidationError("invalid_worker_configuration", "Use an explicit reachable host IP address")
        if type(self.host_port) is not int or not 1 <= self.host_port <= 65535:
            raise ValidationError("invalid_worker_configuration", "Host port must be 1 to 65535")
        if self.host_tls is not None and self.runtime != "docker":
            raise ValidationError("invalid_worker_configuration", "Host TLS only applies to Docker workers")
        ca_file = self.host_tls.ca_file if self.host_tls is not None else None
        paths = tuple(p for p in (self.state_dir, self.data_dir, ca_file) if p is not None)
        if self.transport is None:
            object.__setattr__(self, "transport", "ws" if self.runtime == "docker" else "mtls")
        tls = (self.tls_ca, self.tls_cert, self.tls_key)
        if self.transport == "ws":
            if any(path is not None for path in tls):
                raise ValidationError("invalid_worker_configuration", "Plain WebSockets cannot use TLS paths")
            tls = ()
        elif self.transport != "mtls" or self.runtime == "docker":
            raise ValidationError("invalid_worker_configuration", "Invalid worker transport")
        if self.target_images != ():
            if self.runtime not in ("openshell", "openshell-gpu"):
                raise ValidationError("invalid_worker_configuration", "Unexpected target image grant")
            validate_target_images(self.target_images)
        if (self.runtime == "openshell-target" or self.target_images) and (
            not valid_target_name(self.worker_id) or not valid_target_name(self.target_id)
        ):
            raise ValidationError("invalid_worker_configuration", "Use valid target inventory IDs")
        if self.runtime not in ("openshell-gpu", "openshell-target") and (
            self.gpu_devices is not None or self.script_root is not None or self.script_image is not None
            or self.images != () or self.mount_roots != ()
        ):
            raise ValidationError("invalid_worker_configuration", "Unexpected OpenShell GPU options")
        if self.runtime in ("openshell", "openshell-gpu", "openshell-target"):
            if (
                (not pinned_image(self.image) if self.runtime == "openshell" else self.image is not None)
                or self.docker_endpoint is not None
                or self.data_dir is not None
                or self.allowed_mount_roots != ()
                or self.required_gpu_devices
                or self.forward_job_output is not False
            ):
                raise ValidationError("invalid_worker_configuration", "Invalid OpenShell worker profile")
            paths = (*paths, *tls)
            if self.runtime in ("openshell-gpu", "openshell-target"):
                if self.runtime == "openshell-target" and (
                    self.script_root is not None or self.script_image is not None or self.mount_roots != ()
                ):
                    raise ValidationError("invalid_worker_configuration", "Target workers cannot mount paths")
                if self.runtime == "openshell-gpu" or self.gpu_devices != {}:
                    validate_gpu_inventory(self.gpu_devices)
                if (self.runtime == "openshell-target" or self.target_images) and any(
                    int(index) > 255 for index in self.gpu_devices
                ):
                    raise ValidationError("invalid_worker_configuration", "Use target GPU indices 0–255")
                object.__setattr__(self, "gpu_devices", MappingProxyType(dict(self.gpu_devices)))
                if type(self.mount_roots) is not tuple or type(self.images) is not tuple:
                    raise ValidationError("invalid_worker_configuration", "Expected GPU images and roots")
                roots = self.mount_roots
                if self.script_root is not None:
                    roots = (*roots, self.script_root)
                paths = (*paths, *roots)
        elif self.runtime != "docker" or self.image is not None:
            raise ValidationError("invalid_worker_configuration", "Invalid worker runtime options")
        for value in paths:
            if (
                not isinstance(value, Path)
                or not value.is_absolute()
                or len(value.parts) < 2
                or ".." in value.parts
                or str(value).startswith("//")
                or any(ord(c) < 32 or ord(c) == 127 for c in str(value))
            ):
                raise ValidationError("invalid_worker_configuration", "Absolute worker paths are required")
        for value in (
            self.heartbeat_interval_seconds,
            self.connect_timeout_seconds,
            self.reconnect_delay_seconds,
            self.expected_host_timeout_seconds,
            self.host_disconnect_timeout_seconds,
            self.telemetry_sample_seconds,
        ):
            validate_timeout(value)
        if self.telemetry_sample_seconds < 1:
            raise ValidationError(
                "invalid_telemetry_interval", "Telemetry sample interval must be at least one second"
            )
        retention = self.finished_plan_retention_seconds
        if (
            type(retention) not in (int, float)
            or not math.isfinite(retention)
            or not MIN_FINISHED_PLAN_RETENTION_SECONDS <= retention <= MAX_FINISHED_PLAN_RETENTION_SECONDS
        ):
            raise ValidationError(
                "invalid_worker_configuration", "Finished plans must be kept from one hour to ten years"
            )
        for value, maximum in (
            (self.max_active_projects, 1000),
            (self.stop_timeout_seconds, 300),
        ):
            if type(value) is not int or not 1 <= value <= maximum:
                raise ValidationError("invalid_worker_configuration", "Worker limits are invalid")
        if self.heartbeat_interval_seconds >= self.expected_host_timeout_seconds:
            raise ValidationError("invalid_heartbeat_interval", "Heartbeat must precede host expiry")
        if self.runtime in ("openshell", "openshell-gpu", "openshell-target"):
            if len(set(tls)) != len(tls) or any(path.is_relative_to(self.state_dir) for path in tls):
                raise ValidationError(
                    "invalid_worker_configuration", "Use separate TLS paths outside worker state"
                )
            if self.runtime in ("openshell-gpu", "openshell-target"):
                if any(
                    root.is_relative_to(self.state_dir)
                    or any(private.is_relative_to(root) for private in (self.state_dir, *tls))
                    for root in roots
                ):
                    raise ValidationError(
                        "invalid_worker_configuration", "GPU roots must exclude state and TLS files"
                    )
                self.launch_policy()
            return
        if (
            type(self.docker_endpoint) is not str
            or not self.docker_endpoint.strip()
            or any(c in self.docker_endpoint for c in "\x00\r\n")
        ):
            raise ValidationError("invalid_worker_configuration", "Worker endpoint settings are invalid")
        try:
            endpoint = urlsplit(self.docker_endpoint)
        except ValueError:
            raise ValidationError("invalid_worker_configuration", "Use a local Docker Unix socket") from None
        if (
            endpoint.scheme != "unix"
            or endpoint.netloc
            or not endpoint.path.startswith("/")
            or endpoint.path == "/"
            or endpoint.query
            or endpoint.fragment
        ):
            raise ValidationError("invalid_worker_configuration", "Use a local Docker Unix socket")
        self.launch_policy()

    def launch_policy(self) -> LaunchPolicy:
        """Return immutable admission rules without resolving target paths."""
        if self.runtime == "openshell-target":
            from khai.integrations.compute.workers.target_policy import OpenShellTargetLaunchPolicy

            return OpenShellTargetLaunchPolicy(gpu_devices=dict(self.gpu_devices), images=self.images)
        if self.runtime == "openshell-gpu":
            from khai.integrations.compute.workers.gpu_policy import OpenShellGpuLaunchPolicy

            return OpenShellGpuLaunchPolicy(
                gpu_devices=dict(self.gpu_devices),
                script_root=self.script_root, script_image=self.script_image,
                images=self.images, mount_roots=self.mount_roots,
                target_images=self.target_images,
            )
        if self.runtime == "openshell":
            from khai.integrations.compute.workers.openshell import OpenShellLaunchPolicy

            return OpenShellLaunchPolicy(image=self.image, target_images=self.target_images)
        return LaunchPolicy(
            allowed_mount_roots=self.allowed_mount_roots,
            docker_socket=Path(urlsplit(self.docker_endpoint).path),
            data_dir=self.data_dir,
        )

    @property
    def readiness_devices(self) -> tuple[str, ...]:
        """Probe every approved GPU before starting or registering an OpenShell GPU worker."""
        return tuple(self.gpu_devices) if self.gpu_devices is not None else self.required_gpu_devices


def _access_scope(value: object) -> AccessScope:
    """Read the scope as its own versioned khai.core wire record."""
    if not isinstance(value, Mapping):
        raise ValueError("Scope must be an object")
    try:
        return AccessScope.from_dict(value)
    except KhaiError:
        raise ValueError("Scope is invalid") from None


class _WorkerDocument(BaseModel):
    """Common worker identity and lifecycle settings across worker.json versions.

    No value is coerced: a number is never read from a string, nor a flag from a number.
    Paths and lists arrive as JSON strings and arrays. Unknown or missing fields are
    refused here; :meth:`configuration` then applies the semantic rules of
    :class:`WorkerConfiguration`, whose defaults the optional fields share.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: StrictInt
    scope: Annotated[AccessScope, PlainValidator(_access_scope)]
    target_id: StrictStr
    worker_id: StrictStr
    state_dir: Path
    host: StrictStr
    host_port: StrictInt
    heartbeat_interval_seconds: StrictFloat = WorkerConfiguration.heartbeat_interval_seconds
    connect_timeout_seconds: StrictFloat = WorkerConfiguration.connect_timeout_seconds
    reconnect_delay_seconds: StrictFloat = WorkerConfiguration.reconnect_delay_seconds
    expected_host_timeout_seconds: StrictFloat = WorkerConfiguration.expected_host_timeout_seconds
    host_disconnect_timeout_seconds: StrictFloat = WorkerConfiguration.host_disconnect_timeout_seconds
    max_active_projects: StrictInt = WorkerConfiguration.max_active_projects
    stop_timeout_seconds: StrictInt = WorkerConfiguration.stop_timeout_seconds
    telemetry_sample_seconds: StrictFloat = WorkerConfiguration.telemetry_sample_seconds
    finished_plan_retention_seconds: StrictFloat = WorkerConfiguration.finished_plan_retention_seconds

    @field_validator("schema_version", mode="before")
    @classmethod
    def _integer_version(cls, value: object) -> object:
        # A Literal matches by equality, which would accept 2.0 for 2 and True for 1.
        if type(value) is not int:
            raise ValueError("Schema version must be an integer")
        return value

    def _configuration(self, **options) -> WorkerConfiguration:
        return WorkerConfiguration(
            scope=self.scope,
            target_id=self.target_id,
            worker_id=self.worker_id,
            state_dir=self.state_dir,
            host=self.host,
            host_port=self.host_port,
            heartbeat_interval_seconds=self.heartbeat_interval_seconds,
            connect_timeout_seconds=self.connect_timeout_seconds,
            reconnect_delay_seconds=self.reconnect_delay_seconds,
            expected_host_timeout_seconds=self.expected_host_timeout_seconds,
            host_disconnect_timeout_seconds=self.host_disconnect_timeout_seconds,
            max_active_projects=self.max_active_projects,
            stop_timeout_seconds=self.stop_timeout_seconds,
            telemetry_sample_seconds=self.telemetry_sample_seconds,
            finished_plan_retention_seconds=self.finished_plan_retention_seconds,
            target_images=getattr(self, "target_images", ()),
            **options,
        )


class _DockerDocument(_WorkerDocument):
    """Docker profiles require a Docker endpoint and explicit mount roots."""

    docker_endpoint: StrictStr
    allowed_mount_roots: tuple[Path, ...]
    required_gpu_devices: tuple[StrictStr, ...] = WorkerConfiguration.required_gpu_devices
    data_dir: Path | None = WorkerConfiguration.data_dir
    forward_job_output: StrictBool = WorkerConfiguration.forward_job_output

    def configuration(self) -> WorkerConfiguration:
        """Validate the Docker settings for service startup."""
        return self._configuration(
            docker_endpoint=self.docker_endpoint,
            allowed_mount_roots=self.allowed_mount_roots,
            required_gpu_devices=self.required_gpu_devices,
            data_dir=self.data_dir,
            forward_job_output=self.forward_job_output,
        )


class _OpenShellDocument(_WorkerDocument):
    """Versions 3–6 keep their original TLS requirement unless ws is selected explicitly."""

    transport: Literal["ws", "mtls"] = "mtls"
    tls_ca: Path | None = None
    tls_cert: Path | None = None
    tls_key: Path | None = None

    def _configuration(self, **options) -> WorkerConfiguration:
        if self.transport == "ws" and self.model_fields_set.intersection({"tls_ca", "tls_cert", "tls_key"}):
            raise ValidationError("invalid_worker_configuration", "Omit TLS fields for plain WebSockets")
        return super()._configuration(
            transport=self.transport,
            tls_ca=self.tls_ca,
            tls_cert=self.tls_cert,
            tls_key=self.tls_key,
            allowed_mount_roots=(),
            docker_endpoint=None,
            forward_job_output=False,
            **options,
        )


class OpenShellWorkerDocument(_OpenShellDocument):
    """Dedicated OpenShell CPU worker. No Docker or host filesystem options are accepted."""

    schema_version: Literal[3]
    runtime: Literal["openshell"]
    image: StrictStr
    max_active_projects: StrictInt = DEFAULT_OPENSHELL_PROJECTS

    def configuration(self) -> WorkerConfiguration:
        """Validate the CPU image and configured worker transport."""
        return self._configuration(
            runtime=self.runtime,
            image=self.image,
        )


class OpenShellGpuWorkerDocument(_OpenShellDocument):
    """OpenShell GPU worker.json version 4 with explicit physical devices and profile allowlists."""

    schema_version: Literal[4]
    runtime: Literal["openshell-gpu"]
    gpu_devices: dict[StrictStr, StrictStr]
    script_root: Path | None = None
    script_image: StrictStr | None = None
    images: tuple[StrictStr, ...] = ()
    mount_roots: tuple[Path, ...] = ()

    def configuration(self) -> WorkerConfiguration:
        """Keep Docker, CPU command sessions and external transfers disabled."""
        return self._configuration(
            runtime=self.runtime,
            gpu_devices=self.gpu_devices,
            script_root=self.script_root,
            script_image=self.script_image,
            images=self.images,
            mount_roots=self.mount_roots,
        )


class OpenShellTargetWorkerDocument(_OpenShellDocument):
    """OpenShell target worker.json version 5 with no user-configurable host paths."""

    schema_version: Literal[5]
    runtime: Literal["openshell-target"]
    gpu_devices: dict[StrictStr, StrictStr]
    images: tuple[StrictStr, ...]
    max_active_projects: StrictInt = DEFAULT_OPENSHELL_PROJECTS

    def configuration(self) -> WorkerConfiguration:
        """Enable only target sessions and the approved images and devices."""
        return self._configuration(
            runtime=self.runtime,
            gpu_devices=self.gpu_devices,
            images=self.images,
        )


class OpenShellMixedCpuWorkerDocument(OpenShellWorkerDocument):
    """Version 6 CPU worker with an explicit target image allowlist."""

    schema_version: Literal[6]
    target_images: tuple[StrictStr, ...] = Field(min_length=1, max_length=64)


class OpenShellMixedGpuWorkerDocument(OpenShellGpuWorkerDocument):
    """Version 6 GPU worker with an explicit target image allowlist."""

    schema_version: Literal[6]
    target_images: tuple[StrictStr, ...] = Field(min_length=1, max_length=64)


class _HostTlsDocument(BaseModel):
    """How the worker checks its host on the encrypted channel (``HostTls``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ca_file: Path | None = None
    name: StrictStr | None = None


class WorkerDocument(_DockerDocument):
    """worker.json version 4. ``host_tls`` is there when the channel to the host is encrypted. An earlier
    setup could switch the scripts of agents on (``agent_sandboxes``): this is type-checked, then dropped."""

    schema_version: Literal[4]
    host_tls: _HostTlsDocument | None = None
    agent_sandboxes: StrictBool = False

    def configuration(self) -> WorkerConfiguration:
        tls = self.host_tls
        return replace(
            super().configuration(),
            host_tls=None if tls is None else HostTls(ca_file=tls.ca_file, name=tls.name),
        )


class WorkerDocumentV3(WorkerDocument):
    """worker.json version 3. It also named the file with the token that the worker logged in with, and the
    images that it might start. Both are type-checked here and then dropped."""

    schema_version: Literal[3]
    token_file: Path
    allowed_images: tuple[StrictStr, ...] = ()


class WorkerDocumentV2(_DockerDocument):
    """worker.json version 2."""

    schema_version: Literal[2]


class WorkerDocumentV1(_DockerDocument):
    """worker.json version 1. It required a list of images too, by digest only: the images of an earlier KHAI.
    The list is type-checked here and then dropped."""

    schema_version: Literal[1]
    allowed_images: tuple[StrictStr, ...]


# OpenShell documents require an explicit runtime field. Docker never allows that
# field, so the old v3/v4 documents stay unambiguous across runtime families.
_READABLE_DOCUMENT = TypeAdapter(
    WorkerDocument | WorkerDocumentV3 | WorkerDocumentV2 | WorkerDocumentV1
    | OpenShellWorkerDocument | OpenShellGpuWorkerDocument
    | OpenShellTargetWorkerDocument | OpenShellMixedCpuWorkerDocument | OpenShellMixedGpuWorkerDocument
)


def worker_document(environment: Mapping[str, str], *, hostname: str) -> dict:
    """Build worker.json from the environment and validate it against the full contract.

    Defaults live in :mod:`khai.integrations.compute.workers.settings`, which uses the
    standard library only so the target installer can compose a document before any
    environment exists. This wrapper adds the contract validation that needs khai.core,
    for host-side callers that have it.
    """
    try:
        document = compose_worker_document(environment, hostname=hostname)
    except SettingsError as error:
        raise ValidationError("invalid_worker_configuration", str(error)) from None
    try:
        parsed = _READABLE_DOCUMENT.validate_python(document)
    except DocumentValidationError:
        raise ValidationError("invalid_worker_configuration", "Worker configuration is invalid") from None
    parsed.configuration()  # Fail here, not after the service is installed.
    return document


def load_configuration(path: Path) -> WorkerConfiguration:
    """Read bounded configuration, rejecting duplicate, unknown and missing keys."""

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate configuration field")
            result[key] = value
        return result

    try:
        with Path(path).open("rb") as stream:
            raw = stream.read(65537)
        if len(raw) > 65536:
            raise ValueError("Configuration too large")
        # The standard parser rejects duplicate keys and non-finite numbers, which
        # pydantic's own JSON parser would accept.
        data = json.loads(
            raw,
            object_pairs_hook=pairs,
            parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Non-finite JSON")),
        )
        return _READABLE_DOCUMENT.validate_python(data).configuration()
    except (OSError, ValueError, TypeError, UnicodeError, RecursionError, KhaiError):
        raise ValidationError(
            "invalid_worker_configuration", "Worker configuration is invalid or unreadable"
        ) from None


def require_docker_group() -> None:
    """Require active target-user membership; never elevate or change membership."""
    import grp

    try:
        group = grp.getgrnam("docker").gr_gid
    except KeyError:
        raise ValidationError(
            "docker_group_required", "The target user requires active docker-group membership"
        ) from None
    if os.geteuid() == 0 or group not in {*os.getgroups(), os.getegid()}:
        raise ValidationError(
            "docker_group_required",
            "Use a non-root target user with active docker-group membership; "
            "reconnect after membership changes",
        )


def worker_gpus(
    inventory: Callable[[], tuple[GpuInfo, ...]] = gpu_inventory,
) -> tuple[tuple[GpuInfo, ...], str | None]:
    """The GPUs this worker advertises when it registers (``inventory``: each GPU's name and total
    memory), or none and why (the inventory's error code), logged either way. Never fails: a worker whose
    GPUs cannot be listed still registers, and the gateway runs no plan on it that asks for a GPU type."""
    try:
        gpus = inventory()
    except KhaiError as error:
        _LOGGER.warning(
            "Worker lists no GPU (%s); the gateway cannot route plans to it by GPU type", error.code
        )
        return (), error.code
    _LOGGER.info("Worker GPUs: %s", "; ".join(_gpu_text(gpu) for gpu in gpus))
    return gpus, None


def _gpu_text(gpu: GpuInfo) -> str:
    """``0 NVIDIA A100 80GB PCIe (80.0 GiB)``; ``0 NVIDIA GB10 (119.7 GiB shared)``."""
    if gpu.memory_mib is None:
        return f"{gpu.index} {gpu.name} (memory not known)"
    return f"{gpu.index} {gpu.name} ({gpu.memory_mib / 1024:.1f} GiB{' shared' if gpu.shared_memory else ''})"


def worker_ssl_context(configuration: WorkerConfiguration) -> ssl.SSLContext | None:
    """Load the client identity for mTLS. Only explicit WS profiles may omit it on OpenShell."""
    if configuration.transport == "ws":
        return None
    from khai.integrations.compute.connections import worker_tls

    return worker_tls(ca=configuration.tls_ca, cert=configuration.tls_cert, key=configuration.tls_key)


def _bind_runtime(configuration: WorkerConfiguration) -> None:
    """Protect durable execution IDs from being recovered by a different engine.

    Pre-existing unmarked journals belong to Docker. Create the marker before an SDK
    may write any runtime state. Missing, partial or mismatched evidence fails closed.
    """
    from khai.integrations.compute.workers.entrypoint import STATE_DIRECTORY_MODE, _shared_with_this_account

    state = configuration.state_dir
    marker = RUNTIME_MARKER_NAME
    expected = configuration.runtime.encode("ascii") + b"\n"
    if configuration.runtime in ("openshell", "openshell-gpu", "openshell-target"):
        # Project records carry device indices. Never reinterpret a live reservation
        # under another UUID mapping, approved image or filesystem policy.
        expected = gpu_runtime_marker(vars(configuration))
    mismatch = ValidationError("worker_runtime_mismatch", "Use a separate state directory for each runtime")
    try:
        state.mkdir(parents=True, mode=STATE_DIRECTORY_MODE, exist_ok=True)
        directory = os.open(state, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            if not _shared_with_this_account(os.fstat(directory)):
                raise ValidationError("unsafe_worker_directory", "Unsafe worker state directory")
            files = set(os.listdir(directory))
            if "openshell" in files and configuration.runtime == "docker":
                raise mismatch
            if marker not in files:
                if configuration.runtime != "docker" and files.intersection(RUNTIME_STATE_ENTRIES):
                    raise mismatch
                # Exclusive creation also prevents two fresh workers claiming different engines.
                flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
                fd = os.open(marker, flags, 0o660, dir_fd=directory)
                try:
                    if os.write(fd, expected) != len(expected):
                        raise mismatch
                    os.fsync(fd)
                finally:
                    os.close(fd)
                os.fsync(directory)
                return
            fd = os.open(marker, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            try:
                if not stat.S_ISREG(os.fstat(fd).st_mode) or os.read(fd, len(expected) + 1) != expected:
                    raise mismatch
            finally:
                os.close(fd)
        finally:
            os.close(directory)
    except OSError:
        raise ValidationError(
            "worker_runtime_unavailable", "Cannot verify worker runtime ownership"
        ) from None


def create_runtime(configuration: WorkerConfiguration) -> ContainerRuntime:
    """Construct exactly the configured runtime for service startup or setup readiness."""
    if configuration.runtime in ("openshell", "openshell-gpu", "openshell-target"):
        if os.geteuid() == 0 or sys.version_info < (3, 11):
            raise ValidationError(
                "invalid_openshell_worker", "OpenShell workers require a non-root account and Python 3.11+"
            )
        _bind_runtime(configuration)
        if configuration.runtime == "openshell-target":
            from khai.integrations.compute.workers.openshell import OpenShellTargetRuntime

            return OpenShellTargetRuntime(
                policy=configuration.launch_policy(), state_dir=configuration.state_dir
            )
        if configuration.runtime == "openshell-gpu":
            from khai.integrations.compute.workers.openshell import OpenShellGpuRuntime

            return OpenShellGpuRuntime(
                policy=configuration.launch_policy(), state_dir=configuration.state_dir
            )
        from khai.integrations.compute.workers.openshell import OpenShellRuntime

        return OpenShellRuntime(
            image=configuration.image, state_dir=configuration.state_dir,
            target_images=configuration.target_images,
        )

    require_docker_group()
    from khai.integrations.compute.workers.docker import DockerRuntime

    _bind_runtime(configuration)
    return DockerRuntime(configuration.docker_endpoint)


async def run_service(configuration: WorkerConfiguration) -> None:
    """Recover target state, then connect to the host without starting any Project."""
    if not isinstance(configuration, WorkerConfiguration):
        raise ValidationError("invalid_worker_configuration", "Expected a WorkerConfiguration")
    if sys.platform != "linux":
        raise ValidationError("unsupported_worker_os", "This worker service requires a Linux target")
    from khai.core.telemetry import TelemetryRecorder
    from khai.integrations.compute.connections import WorkerConnection
    from khai.integrations.compute.workers.entrypoint import ExecutionWorker
    from khai.integrations.compute.workers.sandboxes import WorkerSandboxes, unavailable
    from khai.integrations.compute.workers.service import WorkerService
    from khai.integrations.compute.workers.transfers import WorkerTransfers
    from khai.integrations.sandbox import openshell
    from khai.integrations.telemetry.resource_monitoring import ResourceMonitoring, SystemHealth
    from khai.integrations.telemetry.store import SQLiteTelemetryStore

    _LOGGER.info(
        "Starting worker %s (version %s of the worker service) for target %s; host %s:%d (%s)",
        configuration.worker_id,
        WORKER_SERVICE_VERSION,
        configuration.target_id,
        configuration.host,
        configuration.host_port,
        "encrypted" if configuration.host_tls or configuration.transport == "mtls" else "plain text",
    )
    tls = await asyncio.to_thread(worker_ssl_context, configuration)
    trusted_ws = configuration.runtime != "docker" and configuration.transport == "ws"
    if trusted_ws:
        _LOGGER.warning("Plain WebSocket worker transport has no encryption or peer authentication")
    creation = asyncio.create_task(asyncio.to_thread(create_runtime, configuration))
    try:
        runtime = await asyncio.shield(creation)
    except asyncio.CancelledError:
        runtime = await creation
        await asyncio.to_thread(runtime.close)
        raise
    worker = None
    service = None
    telemetry_store = None
    own_health = None
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    registered_signals = []

    def request_stop(received: signal.Signals) -> None:
        _LOGGER.info("Received %s; stopping the worker service", received.name)
        stop.set()

    try:
        readiness = asyncio.create_task(
            asyncio.to_thread(runtime.check_prerequisites, configuration.readiness_devices)
        )
        try:
            await asyncio.shield(readiness)
        except asyncio.CancelledError:
            await readiness
            raise
        policy = configuration.launch_policy()
        if configuration.runtime == "openshell":
            _LOGGER.info("OpenShell CPU worker ready")
            gpus, gpu_error = (), None
        elif configuration.runtime in ("openshell-gpu", "openshell-target"):
            gpus, gpu_error = await asyncio.to_thread(policy.check_inventory), None
            _LOGGER.info("%s worker ready with %d approved GPUs", configuration.runtime, len(gpus))
        else:
            _LOGGER.info(
                "Docker ready; required GPU devices: %s",
                ", ".join(configuration.required_gpu_devices) or "none",
            )
            listing = asyncio.create_task(asyncio.to_thread(worker_gpus))
            try:
                gpus, gpu_error = await asyncio.shield(listing)
            except asyncio.CancelledError:
                await listing
                raise
        # A managed workflow worker may own an additional per-Project OpenShell sandbox.
        may_have_sandboxes = (
            configuration.runtime == "docker" and await asyncio.to_thread(openshell.missing) is None
        )
        data_dir = configuration.data_dir
        transfers = None if data_dir is None else WorkerTransfers(data_dir)
        construction = asyncio.create_task(
            asyncio.to_thread(
                ExecutionWorker,
                scope=configuration.scope,
                target_id=configuration.target_id,
                state_dir=configuration.state_dir,
                runtime=runtime,
                launch_policy=policy,
                max_active_projects=configuration.max_active_projects,
                stop_timeout_seconds=configuration.stop_timeout_seconds,
                host_disconnect_timeout_seconds=configuration.host_disconnect_timeout_seconds,
                transfers=transfers,
                forward_output=configuration.forward_job_output,
                finished_plan_retention_seconds=configuration.finished_plan_retention_seconds,
                sandboxes=WorkerSandboxes(configuration.state_dir) if may_have_sandboxes else None,
            )
        )
        try:
            worker = await asyncio.shield(construction)
        except asyncio.CancelledError:
            worker = await construction
            raise
        # The system health check: its probe file in the worker's working folder (the target root), and
        # the state folder's databases (accounting, journals, telemetry) in its snapshots. The resource
        # monitor runs it; without one (no telemetry), it runs on its own.
        health = SystemHealth(
            configuration.state_dir.parent, "worker", databases=(configuration.state_dir,)
        )
        try:
            telemetry_store = await SQLiteTelemetryStore.open(configuration.state_dir / "telemetry.sqlite")
        except (KhaiError, OSError, RuntimeError, ValueError, sqlite3.Error):
            # A damaged diagnostic DB must never prevent recovery or the watchdog
            # from supervising containers that survived the previous worker.
            _LOGGER.warning(
                "Worker telemetry unavailable; execution recovery and safety supervision continue"
            )
        else:
            recorder = TelemetryRecorder(telemetry_store, configuration.scope, configuration.worker_id)
            worker.telemetry = recorder
            if transfers is not None:
                transfers.telemetry = recorder
            try:
                worker.resource_monitor = ResourceMonitoring(
                    recorder,
                    disk_path=configuration.data_dir or configuration.state_dir,
                    state_dir=configuration.state_dir,
                    interval_seconds=configuration.telemetry_sample_seconds,
                    health=health,
                )
            except Exception:
                # Diagnostic configuration must not disable existing-container
                # recovery or worker-owned stop safeguards.
                _LOGGER.warning("Worker resource monitoring unavailable; safety supervision continues")
            recorder.record(
                "worker.started",
                component="worker_service",
                category="worker",
                attributes={"target_id": configuration.target_id, "worker_id": configuration.worker_id},
            )
        await worker.start()
        if worker.resource_monitor is not None:
            await worker.resource_monitor.start()
        else:
            await health.start()
            own_health = health
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, partial(request_stop, sig))
            registered_signals.append(sig)
        # Only now, as it can wait for OpenShell: the containers of an earlier service are looked after.
        sandbox_error = (
            await unavailable(runtime.info, stop=stop)
            if configuration.runtime == "docker" else "dedicated to enrolled script or target jobs"
        )
        if sandbox_error is None:
            _LOGGER.info("This worker runs the scripts of agents in OpenShell sandboxes")
        service = WorkerService(worker)
        connection = WorkerConnection(
            WorkerRegistration(
                worker_id=configuration.worker_id,
                instance_id=uuid4().hex,
                scope=configuration.scope,
                target_id=configuration.target_id,
                gpus=gpus,
                gpu_error=gpu_error,
                machine_id=machine_identity(),
                sandbox_error=sandbox_error,
                runtime=configuration.runtime,
                target_images=configuration.target_images,
            ),
            configuration.host,
            configuration.host_port,
            dispatch=service.dispatch,
            reject_admission=service.reject,
            on_host_contact=worker.record_host_contact,
            contact_clock=worker.clock,
            heartbeat_interval_seconds=configuration.heartbeat_interval_seconds,
            connect_timeout_seconds=configuration.connect_timeout_seconds,
            reconnect_delay_seconds=configuration.reconnect_delay_seconds,
            expected_host_timeout_seconds=configuration.expected_host_timeout_seconds,
            telemetry_store=telemetry_store,
            tls=configuration.host_tls,
            **({"ssl_context": tls} if tls is not None else {}),
            **({"trusted_ws": True} if trusted_ws else {}),
        )
        if transfers is None and configuration.runtime == "docker":
            _LOGGER.warning("worker.json sets no data_dir; this worker refuses transfer Jobs")
        elif transfers is not None:
            transfers.bind(connection.resolve_object_url, connection.move_object_part)
        # A Job's credentials are asked of the host when its operation starts.
        if configuration.runtime not in ("openshell-gpu", "openshell-target"):
            worker.credentials = connection.resolve_credential
        if configuration.runtime == "openshell":
            from khai.integrations.compute.cpu_session import worker_exchange

            runtime.bind_session(worker_exchange(connection.session_frame))
        if configuration.runtime == "openshell-target" or configuration.target_images:
            from khai.integrations.compute.target_session import worker_exchange as target_exchange

            runtime.bind_target(target_exchange(connection.target_frame))
        await service.run(connection, stop)
    finally:
        stop.set()
        for sig in registered_signals:
            loop.remove_signal_handler(sig)
        try:
            if service is not None:
                await service.close()
        finally:
            try:
                if worker is not None:
                    await worker.shutdown()
                else:
                    await asyncio.to_thread(runtime.close)
            finally:
                if telemetry_store is not None:
                    recorder.record(
                        "worker.stopped",
                        component="worker_service",
                        category="worker",
                        attributes={"worker_id": configuration.worker_id},
                    )
                    await telemetry_store.close()
            if own_health is not None:
                await own_health.close()
            _LOGGER.info("Worker service stopped")


def configure_logging() -> None:
    """Send this package's INFO records, and other libraries' warnings, to stderr.

    systemd stores the service's stderr in its journal and adds timestamps. Records carry
    identifiers and codes, never configuration values; a Job's output (its operation's stdout and
    stderr) is written too, a line per record after the Job's ids, while ``forward_job_output`` is
    on (``KHAI_FORWARD_JOB_OUTPUT``), with the credential values the worker gave it masked.
    """
    logging.basicConfig(level=logging.WARNING, format=_LOG_FORMAT, stream=sys.stderr)
    logging.getLogger(_PACKAGE_LOGGER).setLevel(logging.INFO)


def main() -> int:
    parser = argparse.ArgumentParser(description="Connect KHAI WorkerService to its configured host")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    configure_logging()
    try:
        configuration = load_configuration(args.config)
        _LOGGER.info("Worker configuration loaded from %s", args.config)
        asyncio.run(run_service(configuration))
    except KhaiError as error:
        # The traceback, with its cause chain, says where the service failed.
        _LOGGER.error("Worker service failed: %s", error.code, exc_info=error)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
