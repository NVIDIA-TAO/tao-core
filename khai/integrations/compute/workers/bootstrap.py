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
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit
from uuid import uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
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
from khai.core.contracts.worker_channels import GpuInfo, WorkerRegistration, machine_identity
from khai.core.errors import KhaiError, ValidationError
from khai.integrations.compute.tls import HostTls
from khai.integrations.compute.transport import validate_timeout
from khai.integrations.compute.workers.policy import LaunchPolicy
from khai.integrations.compute.workers.settings import (
    DEFAULT_FINISHED_PLAN_RETENTION_SECONDS,
    MAX_FINISHED_PLAN_RETENTION_SECONDS,
    MIN_FINISHED_PLAN_RETENTION_SECONDS,
    SettingsError,
)
from khai.integrations.compute.workers.settings import SCHEMA_VERSION as SCHEMA_VERSION
from khai.integrations.compute.workers.settings import worker_document as compose_worker_document
from khai.integrations.preflight.probes import gpu_inventory

_LOGGER = logging.getLogger(__name__)
_PACKAGE_LOGGER = "khai.integrations"
_LOG_FORMAT = "%(levelname)s %(name)s: %(message)s"


@dataclass(frozen=True, kw_only=True)
class WorkerConfiguration:
    """Target identity and explicit host endpoint for WebSocket traffic.

    Every worker uses INET. A same-host worker configures loopback, which the
    plugin can require; any other worker configures an address reachable from its
    own machine. ``token_file`` holds the token that the worker logs in with, read
    again for each attempt; without one the host refuses it. ``host_tls``: the channel
    is encrypted, and how the worker checks the host; without it the channel is plain text.
    ``agent_sandboxes``: the worker also runs the scripts of agents, in sandboxes of the OpenShell on its
    machine, when it finds all that this needs.
    ``data_dir`` is where transfers save and read files and what containers mount
    on request; it lies inside an approved mount root. A worker without one runs
    no transfers. ``allowed_images`` are the only images that the worker starts.
    """

    scope: AccessScope
    target_id: str
    worker_id: str
    state_dir: Path
    docker_endpoint: str
    allowed_mount_roots: tuple[Path, ...]
    host: str
    host_port: int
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
    token_file: Path | None = None
    allowed_images: tuple[str, ...] = ()
    host_tls: HostTls | None = None
    agent_sandboxes: bool = False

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
        endpoint_values = (self.docker_endpoint,)
        ca_file = self.host_tls.ca_file if self.host_tls is not None else None
        optional = (self.data_dir, self.token_file, ca_file)
        paths = [self.state_dir, *(item for item in optional if item is not None)]
        for value in endpoint_values:
            if type(value) is not str or not value.strip() or any(c in value for c in "\x00\r\n"):
                raise ValidationError("invalid_worker_configuration", "Worker endpoint settings are invalid")
        for value in paths:
            if (
                not isinstance(value, Path)
                or not value.is_absolute()
                or len(value.parts) < 2
                or ".." in value.parts
                or "\x00" in str(value)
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
        return LaunchPolicy(
            allowed_images=self.allowed_images,
            allowed_mount_roots=self.allowed_mount_roots,
            docker_socket=Path(urlsplit(self.docker_endpoint).path),
            data_dir=self.data_dir,
        )


def _access_scope(value: object) -> AccessScope:
    """Read the scope as its own versioned khai.core wire record."""
    if not isinstance(value, Mapping):
        raise ValueError("Scope must be an object")
    try:
        return AccessScope.from_dict(value)
    except KhaiError:
        raise ValueError("Scope is invalid") from None


class _Document(BaseModel):
    """What every version of worker.json holds, with every field typed exactly as JSON stores it.

    No value is coerced: a number is never read from a string, nor a flag from a number.
    Paths and lists arrive as JSON strings and arrays. Unknown or missing fields are
    refused here; :meth:`configuration` then applies the semantic rules of
    :class:`WorkerConfiguration`, whose defaults the optional fields share.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: int
    scope: Annotated[AccessScope, PlainValidator(_access_scope)]
    target_id: StrictStr
    worker_id: StrictStr
    state_dir: Path
    docker_endpoint: StrictStr
    allowed_mount_roots: tuple[Path, ...]
    host: StrictStr
    host_port: StrictInt
    required_gpu_devices: tuple[StrictStr, ...] = WorkerConfiguration.required_gpu_devices
    heartbeat_interval_seconds: StrictFloat = WorkerConfiguration.heartbeat_interval_seconds
    connect_timeout_seconds: StrictFloat = WorkerConfiguration.connect_timeout_seconds
    reconnect_delay_seconds: StrictFloat = WorkerConfiguration.reconnect_delay_seconds
    expected_host_timeout_seconds: StrictFloat = WorkerConfiguration.expected_host_timeout_seconds
    host_disconnect_timeout_seconds: StrictFloat = WorkerConfiguration.host_disconnect_timeout_seconds
    max_active_projects: StrictInt = WorkerConfiguration.max_active_projects
    stop_timeout_seconds: StrictInt = WorkerConfiguration.stop_timeout_seconds
    data_dir: Path | None = WorkerConfiguration.data_dir
    telemetry_sample_seconds: StrictFloat = WorkerConfiguration.telemetry_sample_seconds
    forward_job_output: StrictBool = WorkerConfiguration.forward_job_output
    finished_plan_retention_seconds: StrictFloat = WorkerConfiguration.finished_plan_retention_seconds

    @field_validator("schema_version", mode="before")
    @classmethod
    def _integer_version(cls, value: object) -> object:
        # A Literal matches by equality, which would accept 2.0 for 2 and True for 1.
        if type(value) is not int:
            raise ValueError("Schema version must be an integer")
        return value

    def configuration(self) -> WorkerConfiguration:
        """Return the runtime configuration this document describes, validating its rules."""
        return WorkerConfiguration(
            scope=self.scope,
            target_id=self.target_id,
            worker_id=self.worker_id,
            state_dir=self.state_dir,
            docker_endpoint=self.docker_endpoint,
            allowed_mount_roots=self.allowed_mount_roots,
            host=self.host,
            host_port=self.host_port,
            required_gpu_devices=self.required_gpu_devices,
            heartbeat_interval_seconds=self.heartbeat_interval_seconds,
            connect_timeout_seconds=self.connect_timeout_seconds,
            reconnect_delay_seconds=self.reconnect_delay_seconds,
            expected_host_timeout_seconds=self.expected_host_timeout_seconds,
            host_disconnect_timeout_seconds=self.host_disconnect_timeout_seconds,
            max_active_projects=self.max_active_projects,
            stop_timeout_seconds=self.stop_timeout_seconds,
            data_dir=self.data_dir,
            telemetry_sample_seconds=self.telemetry_sample_seconds,
            forward_job_output=self.forward_job_output,
            finished_plan_retention_seconds=self.finished_plan_retention_seconds,
        )


class _HostTlsDocument(BaseModel):
    """How the worker checks its host on the encrypted channel (``HostTls``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ca_file: Path | None = None
    name: StrictStr | None = None


class WorkerDocument(_Document):
    """worker.json version 3. It names the file with the token that the worker logs in with, and the images
    that it may start. ``host_tls`` is there when the channel to the host is encrypted, ``agent_sandboxes``
    when the worker was set up to run the scripts of agents.

    The earlier versions have neither. Such a worker still loads and looks after the containers
    that it runs, but the host refuses its login and it starts no image until it is set up again.
    """

    schema_version: Literal[3]
    token_file: Path
    allowed_images: tuple[StrictStr, ...] = WorkerConfiguration.allowed_images
    host_tls: _HostTlsDocument | None = None
    agent_sandboxes: StrictBool = WorkerConfiguration.agent_sandboxes

    def configuration(self) -> WorkerConfiguration:
        tls = self.host_tls
        return replace(
            super().configuration(),
            token_file=self.token_file,
            allowed_images=self.allowed_images,
            host_tls=None if tls is None else HostTls(ca_file=tls.ca_file, name=tls.name),
            agent_sandboxes=self.agent_sandboxes,
        )


class WorkerDocumentV2(_Document):
    """worker.json version 2."""

    schema_version: Literal[2]


class WorkerDocumentV1(_Document):
    """worker.json version 1. It required a list of images too, by digest only: the images of an earlier KHAI.
    The list is type-checked here and then dropped."""

    schema_version: Literal[1]
    allowed_images: tuple[StrictStr, ...]


# Any readable worker.json version. Each model accepts only its own schema_version, so
# exactly one can match and a newer version matches none.
_READABLE_DOCUMENT = TypeAdapter(WorkerDocument | WorkerDocumentV2 | WorkerDocumentV1)


def worker_document(environment: Mapping[str, str], *, hostname: str, own_key: bool = False) -> dict:
    """Build worker.json from the environment and validate it against the full contract.

    Defaults live in :mod:`khai.integrations.compute.workers.settings`, which uses the
    standard library only so the target installer can compose a document before any
    environment exists. This wrapper adds the contract validation that needs khai.core,
    for host-side callers that have it.
    """
    try:
        document = compose_worker_document(environment, hostname=hostname, own_key=own_key)
    except SettingsError as error:
        raise ValidationError("invalid_worker_configuration", str(error)) from None
    try:
        parsed = WorkerDocument.model_validate(document)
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


async def run_service(configuration: WorkerConfiguration) -> None:
    """Recover target state, then connect to the host without starting any Project."""
    if not isinstance(configuration, WorkerConfiguration):
        raise ValidationError("invalid_worker_configuration", "Expected a WorkerConfiguration")
    if sys.platform != "linux":
        raise ValidationError("unsupported_worker_os", "This worker service requires a Linux target")
    require_docker_group()
    from khai.core.telemetry import TelemetryRecorder
    from khai.integrations.compute.connections import WorkerConnection
    from khai.integrations.compute.logins import read_token
    from khai.integrations.compute.workers.docker import DockerRuntime
    from khai.integrations.compute.workers.entrypoint import ExecutionWorker
    from khai.integrations.compute.workers.sandboxes import WorkerSandboxes, unavailable
    from khai.integrations.compute.workers.service import WorkerService
    from khai.integrations.compute.workers.transfers import WorkerTransfers
    from khai.integrations.telemetry.resource_monitoring import ResourceMonitoring, SystemHealth
    from khai.integrations.telemetry.store import SQLiteTelemetryStore

    _LOGGER.info(
        "Starting worker %s for target %s; host %s:%d (%s)",
        configuration.worker_id,
        configuration.target_id,
        configuration.host,
        configuration.host_port,
        "plain text" if configuration.host_tls is None else "encrypted",
    )
    if not configuration.allowed_images:
        _LOGGER.warning("This worker has no list of allowed images: it starts none until it is set up again")
    creation = asyncio.create_task(asyncio.to_thread(DockerRuntime, configuration.docker_endpoint))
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
            asyncio.to_thread(runtime.check_prerequisites, configuration.required_gpu_devices)
        )
        try:
            await asyncio.shield(readiness)
        except asyncio.CancelledError:
            await readiness
            raise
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
        sandbox_error = await asyncio.to_thread(unavailable, configuration.agent_sandboxes)
        if sandbox_error is None:
            _LOGGER.info("This worker runs the scripts of agents in OpenShell sandboxes")
        data_dir = configuration.data_dir
        transfers = None if data_dir is None else WorkerTransfers(data_dir)
        construction = asyncio.create_task(
            asyncio.to_thread(
                ExecutionWorker,
                scope=configuration.scope,
                target_id=configuration.target_id,
                state_dir=configuration.state_dir,
                runtime=runtime,
                launch_policy=configuration.launch_policy(),
                max_active_projects=configuration.max_active_projects,
                stop_timeout_seconds=configuration.stop_timeout_seconds,
                host_disconnect_timeout_seconds=configuration.host_disconnect_timeout_seconds,
                transfers=transfers,
                forward_output=configuration.forward_job_output,
                finished_plan_retention_seconds=configuration.finished_plan_retention_seconds,
                sandboxes=WorkerSandboxes(configuration.state_dir) if sandbox_error is None else None,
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
            token=partial(read_token, configuration.token_file) if configuration.token_file else None,
            tls=configuration.host_tls,
        )
        if transfers is None:
            _LOGGER.warning("worker.json sets no data_dir; this worker refuses transfer Jobs")
        else:
            transfers.bind(connection.resolve_object_url)
        # A Job's credentials are asked of the host when its operation starts.
        worker.credentials = connection.resolve_credential
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, partial(request_stop, sig))
            registered_signals.append(sig)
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
