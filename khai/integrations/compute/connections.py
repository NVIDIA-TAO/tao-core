# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Worker registration and JSON-RPC over WebSockets, plain on a trusted network or encrypted.

The host listens; local and remote workers connect back over INET. An open listener has no login: every
peer that reaches the port can register as a worker, gets the Jobs that the host sends it, and can
ask for the credentials that those Jobs name. So the port belongs on a trusted network. Without a
certificate of the host the traffic is plain text; with one the channel is encrypted (``tls``), and a
worker knows that it speaks to its host. Binding labels partition traffic; they are no login.
A listener without configured bindings accepts any well-formed registration and applies no scope
or target partitioning to its requests.

A worker says which version of the worker service it runs (``khai.core.worker_version``). The host uses only
workers with its own version. It refuses every other one (``worker_outdated``) and remembers it, so
that people can be told which worker they have to upgrade (``HostWorkerListener.outdated_workers``).
Accepted operations survive connection loss and are never replayed.

Besides registration and heartbeats, a worker sends two other requests: it asks the
host to sign an object URL for a transfer of the Job it runs (``worker.resolve_object_url``),
and for the value of a credential of a Job whose operation it starts
(``worker.resolve_credential``). The host answers only for a Job that it sent to this worker and
that has not ended, and only for what the Job's request names (``job_access``). At a site without
object storage the files of a Job go over this channel too: the worker asks for each part of a file, or
brings it (``worker.move_object_part``, ``object_part_messages``).

Enrolled OpenShell workers share a listener on a trusted network or use
mutual TLS with individually pinned leaf certificates. Never mix these transports.
An enrolled CPU worker receives only the command or session ticket. It exchanges
private chunks for a live Job (``worker.cpu_stream``).
GPU workers require exact device UUIDs and receive no credentials or transfer URLs.
Registered targets use an ordered, one-use stream on the enrolled connection only.
"""

import asyncio
import base64
import errno
import hashlib
import ipaddress
import logging
import os
import re
import socket
import ssl
import stat
import sys
import time
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from khai.core.contracts.jobs import JobHandle, JobKey, JobSpec
from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import (
    OutdatedWorker,
    WorkerRegistration,
    outdated_worker,
    validate_gpu_inventory,
    validate_target_images,
)
from khai.core.contracts.workers import WorkerAction, WorkerReply, WorkerRequest
from khai.core.errors import (
    CapabilityError,
    ConflictError,
    ErrorInfo,
    KhaiError,
    ProviderError,
    ValidationError,
)
from khai.core.telemetry import TelemetryRecorder
from khai.core.worker_version import WORKER_SERVICE_VERSION, is_newer
from khai.integrations.compute.channel import (
    RpcMessage,
    RpcProtocolError,
    WorkerChannel,
    encode_message,
    rpc_error,
    rpc_request,
    rpc_result,
)
from khai.integrations.compute.cpu_jobs import CPU_CREDENTIAL, MAX_PAYLOAD_BYTES
from khai.integrations.compute.cpu_session import METHOD as CPU_STREAM_METHOD
from khai.integrations.compute.cpu_session import SessionFrame, SessionReply, SessionTransfer
from khai.integrations.compute.job_access import MovedObjects, SentJobs, require_credential, require_object
from khai.integrations.compute.object_part_messages import ObjectPartReply, ObjectPartRequest
from khai.integrations.compute.object_url_messages import (
    CredentialReply,
    CredentialRequest,
    ObjectUrlReply,
    ObjectUrlRequest,
)
from khai.integrations.compute.target_session import METHOD as TARGET_STREAM_METHOD
from khai.integrations.compute.target_session import TargetFrame, TargetReply, TargetTransfer
from khai.integrations.compute.telemetry_delivery import METHOD as TELEMETRY_METHOD
from khai.integrations.compute.telemetry_delivery import accept_batch, delivery_consumer, relay
from khai.integrations.compute.tls import HostCertificate, HostTls
from khai.integrations.compute.transport import (
    MAX_FRAME_BYTES,
    RequestNotSentCancelled,
    RequestNotSentError,
    reconnect_delay,
    validate_timeout,
)

if TYPE_CHECKING:
    from khai.integrations.compute.object_urls import ObjectUrlSigner
    from khai.integrations.compute.relay import GatewayFiles
    from khai.integrations.telemetry.store import SQLiteTelemetryStore

_LOGGER = logging.getLogger(__name__)
OBJECT_URL_METHOD = "worker.resolve_object_url"
CREDENTIAL_METHOD = "worker.resolve_credential"
OBJECT_PART_METHOD = "worker.move_object_part"
DEFAULT_OBJECT_URL_WAIT_SECONDS = 120.0
DEFAULT_CREDENTIAL_WAIT_SECONDS = 120.0
DEFAULT_OBJECT_PART_WAIT_SECONDS = 600.0  # a file of many hours of work waits for a gateway that starts again
_MAX_PENDING_REQUESTS = 64
# A command the host stopped waiting for less than this long ago may still be running on the worker:
# the host sends no new command meanwhile (``worker_busy``), so a slow worker drains its queue instead
# of getting more copies. An older one no longer holds commands back, so a hung command cannot block
# the worker for good.
_BUSY_ABANDONED_SECONDS = 300.0
_SLOW_COMMAND_SECONDS = 10.0  # a worker logs each host command that took longer
_HOST_SLOW_CALL_SECONDS = 5.0  # the gateway logs each worker command that took longer
_MAX_PENDING_OBJECT_URLS = 16
_MAX_PENDING_CREDENTIALS = 16
_MAX_PENDING_OBJECT_PARTS = 16
_OBJECT_PARTS_AT_ONCE = 8  # the parts of files that the host reads or writes at the same time, of all workers
# A file has many parts, and each one is checked against its Job. What a Job may move never changes, so it is
# read from the journal again only after this long, to see whether the Job has ended.
_JOB_KNOWN_SECONDS = 5.0
_MAX_KNOWN_JOBS = 64
_MAX_PENDING_CONTACTS = 64
# Room in a worker's send queue beyond one reply per in-flight command: heartbeats,
# refusals, object URL and credential requests.
_SEND_QUEUE_HEADROOM = 64
_CREDENTIAL_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# Repeated failures to reach the host are logged at most this often.
_CONNECT_FAILURE_LOG_INTERVAL_SECONDS = 60
# So is each kind of refusal by the host: a refused peer may try again and again.
_REFUSAL_LOG_INTERVAL_SECONDS = 60
_MAX_LOGGED_NAME_CHARS = 300
_MAX_LOGGED_REFUSALS = 128
# A refused worker of another version tries again at least every 30 seconds. The host forgets one that has not
# tried for this long: it was stopped, or upgraded under another name.
_OUTDATED_KEPT_SECONDS = 300.0
_MAX_OUTDATED_WORKERS = 64
_WORKER_METHODS = frozenset("worker." + action.value for action in WorkerAction)


def _is_heartbeat_ack(message: RpcMessage, heartbeat_id: int) -> bool:
    """Whether a reply acknowledges exactly the worker's outstanding heartbeat."""
    result = message.value.get("result")
    return (
        message.id == f"heartbeat:{heartbeat_id}"
        and "error" not in message.value
        and type(result) is dict
        and set(result) == {"heartbeat_id"}
        and type(result["heartbeat_id"]) is int
        and result["heartbeat_id"] == heartbeat_id
    )


def _peer(websocket: Any) -> str:
    """Where a connection comes from, for the log."""
    address = getattr(websocket, "remote_address", None)
    return address[0] if address else "an unknown address"


def _failure_reason(error: BaseException) -> str:
    """Name a connection failure by a code only; messages can carry peer-supplied text."""
    if isinstance(error, KhaiError):
        return error.code
    if isinstance(error, (asyncio.TimeoutError, TimeoutError)):
        return "timeout"
    if isinstance(error, ssl.SSLError):  # its errno is a number of the TLS library
        return "host_tls_failed"
    if isinstance(error, OSError) and error.errno in errno.errorcode:
        return errno.errorcode[error.errno]
    return "connection_failed"


async def _settle_resource_task(task: asyncio.Task) -> bool:
    """Finish owned resource work despite repeated cancellation."""
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
        except Exception:
            break
    return cancelled


class _QuietLogger(logging.LoggerAdapter):
    """A logger of the WebSocket library without its debug messages, whatever the level is set to: they
    write out every message, so also the values of credentials."""

    def isEnabledFor(self, level: int) -> bool:
        return level > logging.DEBUG and super().isEnabledFor(level)

    def process(self, msg: Any, kwargs: Any) -> tuple[Any, Any]:
        return msg, kwargs


class _ListenerLogger(_QuietLogger):
    """The listener's own. For a peer that sends no WebSocket request, the library logs a long traceback at
    each attempt: ``no_request`` gets the connection instead."""

    def __init__(self, logger: logging.Logger, no_request: Callable[[Any], None]) -> None:
        super().__init__(logger)
        self._no_request = no_request

    def log(self, level: int, msg: Any, *args: Any, **kwargs: Any) -> None:
        from websockets.exceptions import InvalidMessage

        if isinstance(sys.exc_info()[1], InvalidMessage):
            self._no_request((kwargs.get("extra") or {}).get("websocket"))
        else:
            super().log(level, msg, *args, **kwargs)


def _library():
    try:
        from websockets.asyncio.client import connect
        from websockets.asyncio.server import serve
    except ImportError:
        raise ProviderError(
            "missing_compute_dependency", "Install khai[compute] for worker connections"
        ) from None
    return connect, serve


def _text(value: str) -> None:
    if type(value) is not str or not value or len(value) > 256 or any(ord(c) < 33 for c in value):
        raise ValidationError("invalid_worker_configuration", "Worker identity is invalid")


def _address(value: str, *, allow_wildcard: bool = False) -> None:
    try:
        address = ipaddress.ip_address(value) if type(value) is str else None
    except ValueError:
        address = None
    if address is None or address.is_multicast or (address.is_unspecified and not allow_wildcard):
        raise ValidationError("invalid_worker_address", "Use an explicit IP address")


def _port(value: int, *, allow_zero: bool = False) -> None:
    if type(value) is not int or not (0 if allow_zero else 1) <= value <= 65535:
        raise ValidationError("invalid_worker_port", "Worker port is outside the supported range")


def _limit(value: int, maximum: int = 4096) -> None:
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValidationError(
            "invalid_connection_limit", "Connection limit is outside the supported range"
        )


def _unavailable() -> ProviderError:
    return ProviderError(
        "worker_connection_unavailable",
        "Worker connection is unavailable; reconcile execution before retrying",
        details={"outcome": "unknown"},
        retryable=True,
    )


def _reply_timeout(action: WorkerAction, timeout_seconds: float) -> ProviderError:
    """A command was sent on a live connection and got no reply in time; it may still run."""
    return ProviderError(
        "worker_reply_timeout",
        f"Worker did not answer {action.value} within {timeout_seconds:g} s; "
        "the connection is still up and the command's outcome is unknown",
        details={"outcome": "unknown", "action": action.value, "timeout_seconds": timeout_seconds},
        retryable=True,
    )


def _heartbeat_timeout(lease_seconds: float) -> ProviderError:
    return ProviderError(
        "worker_heartbeat_timeout",
        f"No heartbeat from the worker within its {lease_seconds:g} s lease",
        retryable=True,
    )


def _disconnect_reason(error: BaseException | None) -> str:
    """Why a registered worker's connection ended, as the host's log line says it."""
    if error is None:
        return "the connection closed"
    if isinstance(error, KhaiError):
        return f"{error.code}: {error.info.message}"
    if isinstance(error, asyncio.TimeoutError):
        return "a send to the worker timed out"
    if isinstance(error, ConnectionError):
        return "the WebSocket closed"
    return f"the connection failed ({type(error).__name__})"


def _object_url_unavailable() -> ProviderError:
    return ProviderError(
        "object_url_unavailable",
        "The host did not answer the object URL request in time",
        retryable=True,
    )


def _credential_unavailable() -> ProviderError:
    return ProviderError(
        "credential_unavailable",
        "The host did not answer the credential request in time",
        retryable=True,
    )


def _object_part_unavailable() -> ProviderError:
    return ProviderError(
        "object_part_unavailable",
        "The host did not answer for a part of a file in time",
        retryable=True,
    )


# What a worker asks its host on its own initiative, by JSON-RPC method: the reply's type, the
# error code prefix of a rejected or mismatched reply, and the request's name in messages.
_HOST_REQUESTS = {
    CPU_STREAM_METHOD: (SessionReply, "cpu_stream", "CPU stream"),
    TARGET_STREAM_METHOD: (TargetReply, "target_stream", "target stream"),
    OBJECT_URL_METHOD: (ObjectUrlReply, "object_url", "object URL"),
    CREDENTIAL_METHOD: (CredentialReply, "credential", "credential"),
    OBJECT_PART_METHOD: (ObjectPartReply, "object_part", "file part"),
}


def _job_name(job: JobHandle) -> str:
    """A Job as the log names it, escaped and cut: a worker may write anything into its request."""
    ids = job.key.execution
    name = "/".join(str(part) for part in (ids.plan_id, ids.project_id, ids.run_id, ids.job_id))
    return f"Job {name[:_MAX_LOGGED_NAME_CHARS]!r}"


# A target plan remains private after its one-use live transfer has ended.
_TARGET_PLAN = re.compile(r"target-(?:probe|job)-[0-9a-f]{32}")


def _require_request_binding(request: WorkerRequest, scope: AccessScope, target_id: str) -> str | None:
    if not isinstance(request, WorkerRequest):
        raise ValidationError("invalid_worker_request", "Expected a WorkerRequest")
    if request.action is WorkerAction.PULL_IMAGE:
        return  # it names an image, which belongs to nobody
    key = request.key or request.project_key
    for item in (request.spec, request.handle, request.project_spec, request.project_handle):
        if item is not None:
            key = item.key
    if key is None or key.scope != scope or key.target_id != target_id:
        raise ValidationError("worker_binding_mismatch", "Request does not belong to this worker")
    return key.execution.plan_id if isinstance(key, JobKey) else key.plan_id


def _tls(ca: Path, cert: Path, key: Path, *, server: bool) -> ssl.SSLContext:
    try:
        details = key.lstat()
        if not stat.S_ISREG(details.st_mode) or details.st_mode & 0o077:
            raise ValueError
        protocol = ssl.PROTOCOL_TLS_SERVER if server else ssl.PROTOCOL_TLS_CLIENT
        context = ssl.SSLContext(protocol)
        context.verify_mode = ssl.CERT_REQUIRED
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.load_verify_locations(cafile=ca)
        context.load_cert_chain(cert, key, password=b"")
        return context
    except (OSError, ValueError):
        raise ValidationError(
            "invalid_worker_tls", "Check worker CA, certificate and private key (owner access only)"
        ) from None


def worker_tls(*, ca: Path, cert: Path, key: Path) -> ssl.SSLContext:
    """Authenticate the gateway by IP subject alternative name and present the worker certificate."""
    return _tls(ca, cert, key, server=False)


def listener_tls(*, ca: Path, cert: Path, key: Path) -> ssl.SSLContext:
    """Require a certificate signed by the operator's worker CA."""
    return _tls(ca, cert, key, server=True)


@dataclass(frozen=True, kw_only=True)
class WorkerBinding:
    """A routing identity for Docker or an enrolled OpenShell worker using trusted ws or a TLS pin."""

    worker_id: str
    scope: AccessScope
    target_id: str
    certificate_sha256: str | None = None
    gpu_devices: tuple[tuple[str, str], ...] = ()
    target_worker: bool = False
    target_images: tuple[str, ...] = ()
    trusted_ws: bool = False
    workflow: bool = False

    @property
    def runtime(self) -> str:
        """The sole runtime permitted to register with this worker identity."""
        if self.workflow or (not self.trusted_ws and self.certificate_sha256 is None):
            return "docker"
        if self.target_worker:
            return "openshell-target"
        return "openshell-gpu" if self.gpu_devices else "openshell"

    def __post_init__(self) -> None:
        _text(self.worker_id)
        _text(self.target_id)
        if type(self.trusted_ws) is not bool or (self.trusted_ws and self.certificate_sha256 is not None):
            raise ValidationError("invalid_worker_binding", "Trusted WebSocket bindings cannot have TLS pins")
        if type(self.workflow) is not bool or (self.workflow and not self.trusted_ws):
            raise ValidationError("invalid_worker_binding", "An enrolled workflow worker requires trusted ws")
        if self.certificate_sha256 is not None and (
            not isinstance(self.certificate_sha256, str)
            or not re.fullmatch(r"[0-9a-f]{64}", self.certificate_sha256)
        ):
            raise ValidationError("invalid_worker_binding", "Expected a SHA-256 certificate digest")
        if self.target_images != ():
            if self.target_worker or self.runtime == "docker":
                raise ValidationError("invalid_worker_binding", "Shared workers need CPU or GPU enrollment")
            validate_target_images(self.target_images)
        if type(self.target_worker) is not bool or (self.target_worker and self.runtime == "docker"):
            raise ValidationError("invalid_worker_binding", "Target workers require OpenShell enrollment")
        if self.gpu_devices:
            if self.runtime == "docker" or len(dict(self.gpu_devices)) != len(self.gpu_devices):
                raise ValidationError("invalid_worker_binding", "Expected a pinned GPU inventory")
            validate_gpu_inventory(dict(self.gpu_devices))
        if not isinstance(self.scope, AccessScope):
            raise ValidationError("invalid_worker_binding", "A validated AccessScope is required")


@dataclass(frozen=True)
class _Abandoned:
    """A command the host stopped waiting for; the worker may still be running it."""

    action: WorkerAction
    at: float  # time.monotonic() when the host stopped waiting


class _HostConnection:
    def __init__(self, registration: WorkerRegistration, channel: WorkerChannel) -> None:
        self.registration, self.channel = registration, channel
        self.ready = False
        self.connected_at = time.monotonic()
        self.close_reason: str | None = None  # set when the host itself ends the connection
        self.pending: dict[str, tuple[WorkerRequest, asyncio.Future]] = {}
        self.abandoned: dict[str, _Abandoned] = {}
        self.object_url_answers: set[asyncio.Task] = set()
        self.credential_answers: set[asyncio.Task] = set()
        self.object_part_answers: set[asyncio.Task] = set()
        self.target_answers: dict[str, asyncio.Task] = {}
        self.telemetry_answers: set[asyncio.Task] = set()

    def abandon(self, request: WorkerRequest, future: asyncio.Future) -> None:
        self.pending.pop(request.request_id, None)
        if not future.done():
            self.abandoned[request.request_id] = _Abandoned(request.action, time.monotonic())
            future.cancel()
            if len(self.abandoned) >= _MAX_PENDING_REQUESTS:
                # Accepted work is still unknown. Reconnect clears exhausted
                # correlation capacity without replaying any command.
                self.close_reason = f"{len(self.abandoned)} commands went unanswered"
                self.abort()

    def busy(self) -> int:
        """How many commands the host stopped waiting for may still be running on the worker:
        those abandoned less than ``_BUSY_ABANDONED_SECONDS`` ago that have not been answered."""
        now = time.monotonic()
        return sum(now - entry.at < _BUSY_ABANDONED_SECONDS for entry in self.abandoned.values())

    def abort(self) -> None:
        self.fail_pending()
        self.channel.abort()

    def fail_pending(self) -> None:
        """Fail unresolved calls without aborting the closing handshake."""
        self.ready = False
        for _, future in self.pending.values():
            if not future.done():
                future.set_exception(_unavailable())


class _RegisteredTransport:
    def __init__(
        self, listener: "HostWorkerListener", worker_id: str, binding: WorkerBinding | None,
        expected: WorkerRegistration | None, *, targets_only: bool = False,
    ) -> None:
        self._targets_only = targets_only
        self._listener, self.worker_id, self.binding = listener, worker_id, binding
        self.expected = expected

    async def call(self, request: WorkerRequest) -> WorkerReply:
        if self.binding is not None:
            try:
                plan_id = _require_request_binding(request, self.binding.scope, self.binding.target_id)
            except ValidationError as error:
                raise RequestNotSentError(error.code, error.info.message) from None
            if self._targets_only:
                if not self._listener._matches_target(self.worker_id, request):
                    raise RequestNotSentError("worker_binding_mismatch", "No matching target transfer")
            elif self.binding.target_images:
                profile = request.project_spec or request.spec
                if _TARGET_PLAN.fullmatch(plan_id or "") or (
                    profile and profile.container and "openshell_target" in profile.container.docker_options
                ):
                    raise RequestNotSentError("worker_binding_mismatch", "Use the approved target route")
        return await self._listener._call(self.worker_id, request, self.expected)


class HostWorkerListener:
    """Listen on an explicit INET endpoint and route registered worker identities.

    ``workers`` is an optional allowlist. When supplied, only those worker/scope/target
    identities may register, and each request must belong to the addressed worker's binding.
    When omitted the listener uses open enrollment: any well-formed Docker registration is accepted
    and a registered worker is handed whatever request names it, without comparing scope or
    target. OpenShell requires explicit bindings, disjoint physical GPUs and a single
    transport for the whole listener. Separate workload views share the same live connections.
    A workflow worker can join a trusted ws inventory with ``workflow=True``. Only that
    runtime can request the credentials, signed URLs and file parts of its Jobs.

    Only workers with this host's version of the worker service may register. ``outdated_workers`` names the
    others.

    ``certificate`` makes the channel encrypted: the listener then speaks TLS only. OpenShell listeners
    accept a mutual TLS context instead. Without either setting the listener speaks plain text only.

    ``bind_host`` may be a wildcard address (``0.0.0.0`` or ``::``) to accept connections
    on every interface. Workers still need one explicit reachable address, so
    ``advertise_host`` names it; it defaults to ``bind_host`` and is unset for a wildcard bind.

    ``object_urls`` signs the object URLs workers ask for while running Jobs' transfers. Without
    it, every such request is refused with ``object_urls_unsupported``.

    ``credentials`` names the host environment variables whose values workers may ask for when
    they start a Job's operation (``ContainerSpec.credentials``), for instance the gateway's LLM API
    key. Each value is read from this process's environment when a worker asks; any other name is
    refused with ``credential_not_served``.

    ``files`` gives workers the files that the host offers, and takes those that it waits for, over this
    channel. Without it, every such request is refused with ``object_parts_unsupported``.

    ``jobs`` knows the Jobs that this host sent. A listener that signs URLs, moves files or gives out
    credentials needs it: a worker gets them only for a Job that was sent to it and has not ended
    (``job_not_running``),
    and only those that the Job names (``object_not_in_job``, ``credential_not_in_job``). A Job names
    its worker by scope and target, so two workers with the same ones cannot be connected at the same
    time (``worker_target_in_use``).
    """

    def __init__(
        self,
        bind_host: str,
        port: int,
        *,
        advertise_host: str | None = None,
        workers: tuple[WorkerBinding, ...] | None = None,
        heartbeat_timeout_seconds: float = 30,
        request_timeout_seconds: float = 30,
        max_connections: int = 64,
        registration_timeout_seconds: float = 5,
        max_pending_registrations: int = 8,
        object_urls: "ObjectUrlSigner | None" = None,
        telemetry_store: "SQLiteTelemetryStore | None" = None,
        credentials: tuple[str, ...] = (),
        jobs: SentJobs | None = None,
        certificate: HostCertificate | None = None,
        files: "GatewayFiles | None" = None,
        wall_clock: Callable[[], float] = time.time,
        ssl_context: ssl.SSLContext | None = None,
    ) -> None:
        _address(bind_host, allow_wildcard=True)
        if not isinstance(credentials, tuple) or any(
            type(name) is not str or _CREDENTIAL_NAME.fullmatch(name) is None for name in credentials
        ):
            raise ValidationError(
                "invalid_worker_credentials",
                "Name the credentials workers may ask for by environment variable",
            )
        if advertise_host is None:
            advertise_host = None if ipaddress.ip_address(bind_host).is_unspecified else bind_host
        else:
            _address(advertise_host)
        _port(port, allow_zero=True)
        for value in (heartbeat_timeout_seconds, request_timeout_seconds, registration_timeout_seconds):
            validate_timeout(value)
        _limit(max_connections)
        _limit(max_pending_registrations)
        if workers is not None:
            if (
                not isinstance(workers, tuple)
                or not workers
                or any(not isinstance(item, WorkerBinding) for item in workers)
            ):
                raise ValidationError("invalid_worker_bindings", "Configure the allowed worker bindings")
            if len({item.worker_id for item in workers}) != len(workers) or len(
                {(item.scope, item.target_id) for item in workers}
            ) != len(workers):
                raise ValidationError(
                    "duplicate_worker_binding", "Worker and target bindings must be unique"
                )
        pins = [item.certificate_sha256 for item in workers or () if item.certificate_sha256]
        trusted_ws = any(item.trusted_ws for item in workers or ())
        if ssl_context is not None:
            if (
                ssl_context.protocol != ssl.PROTOCOL_TLS_SERVER
                or ssl_context.verify_mode != ssl.CERT_REQUIRED
                or not workers or len(set(pins)) != len(workers)
            ):
                raise ValidationError("invalid_worker_tls", "Expected a dedicated pinned OpenShell listener")
        elif pins:
            raise ValidationError("invalid_worker_tls", "Certificate bindings require mutual TLS")
        elif trusted_ws and not all(item.trusted_ws for item in workers):
            raise ValidationError("invalid_worker_bindings", "Use trusted ws for every enrolled worker")
        self._enrolled = trusted_ws or ssl_context is not None
        if self._enrolled:
            if certificate is not None:
                raise ValidationError("invalid_worker_tls", "OpenShell requires its own transport settings")
            if (credentials or object_urls is not None or files is not None) and not any(
                item.workflow for item in workers
            ):
                raise ValidationError(
                    "invalid_worker_bindings" if trusted_ws else "invalid_worker_tls",
                    "OpenShell forbids host credentials and object transfers",
                )
            devices = [uuid.lower() for item in workers for _, uuid in item.gpu_devices]
            if len(set(devices)) != len(devices):
                raise ValidationError(
                    "duplicate_worker_binding", "A physical GPU may belong to only one worker"
                )
        if jobs is None and (object_urls is not None or credentials or files is not None):
            raise ValidationError(
                "invalid_worker_listener",
                "A listener that signs URLs, moves files or gives out credentials needs the Jobs it sent",
            )
        self._ssl_context = ssl_context
        self._commands: dict[JobHandle, tuple[WorkerRegistration, str]] = {}
        self._sessions: dict[str, tuple[JobHandle, SessionTransfer]] = {}
        self._targets: dict[str, tuple[_HostConnection, TargetTransfer]] = {}
        self.bind_host, self.port, self.advertise_host = bind_host, port, advertise_host
        self.heartbeat_timeout_seconds = heartbeat_timeout_seconds
        self.request_timeout_seconds = request_timeout_seconds
        self.max_connections = max_connections
        self.registration_timeout_seconds = registration_timeout_seconds
        self.max_pending_registrations = max_pending_registrations
        self._open_enrollment = workers is None
        self._bindings = {item.worker_id: item for item in workers or ()}
        self.object_urls = object_urls
        self.telemetry_store = telemetry_store
        self.credentials = frozenset(credentials)
        # Those of the site file's own servers. ``credentials`` changes with ``/model``, these stay
        self.site_credentials: frozenset[str] = frozenset()
        self.jobs = jobs
        self.certificate = certificate
        self.wall_clock = wall_clock
        self.files = files
        self._parts_at_once = asyncio.Semaphore(_OBJECT_PARTS_AT_ONCE)
        self._known_jobs: dict[JobHandle, tuple[float, MovedObjects]] = {}  # until when, and what it moves
        self._outdated: dict[str, OutdatedWorker] = {}  # the refused workers of other versions, by ID
        self._refusals_logged: dict[str, float] = {}  # time.monotonic() of the last log line of each kind
        self._registration_changed = asyncio.Event()
        self._connections: dict[str, _HostConnection] = {}
        self._handlers: set[asyncio.Task] = set()
        self._registering: set[asyncio.Task] = set()
        self._server: Any = None
        self._bound_port: int | None = None
        self._closing = False
        self._lifecycle = asyncio.Lock()

    @property
    def bound_port(self) -> int | None:
        return self._bound_port

    @property
    def is_listening(self) -> bool:
        return self._server is not None and self._server.is_serving() and not self._closing

    @property
    def open_enrollment(self) -> bool:
        """Whether any well-formed registration is accepted, without configured bindings."""
        return self._open_enrollment

    def binding(self, worker_id: str) -> WorkerBinding:
        """Return the configured scope/target binding before dispatch.

        Open-enrollment listeners have no configured bindings, so every identity is unknown.
        """
        try:
            return self._bindings[worker_id]
        except (KeyError, TypeError):
            raise ValidationError("unknown_worker", "Worker is not configured on this host") from None

    def _require_worker(self, worker_id: str) -> None:
        if self._open_enrollment:
            _text(worker_id)
        else:
            self.binding(worker_id)

    def for_workers(self, worker_ids: tuple[str, ...]) -> "WorkerView":
        """Restrict discovery and dispatch to enrolled workers for one workload."""
        return WorkerView(self, worker_ids)

    def for_targets(self, worker_ids: tuple[str, ...]) -> "WorkerView":
        """Target streams may use enabled CPU and GPU workers through the same listener."""
        return WorkerView(self, worker_ids, targets_only=True)

    def _matches_target(self, worker_id: str, request: WorkerRequest) -> bool:
        connection = self._connections.get(worker_id)
        return any(
            owner is connection and transfer.matches(request)
            for owner, transfer in self._targets.values()
        )

    def _notify_registration_change(self) -> None:
        changed, self._registration_changed = self._registration_changed, asyncio.Event()
        changed.set()

    def transport(
        self, worker_id: str, *, expected: WorkerRegistration | None = None,
    ) -> _RegisteredTransport:
        """Optionally require the exact worker instance and inventory approved for this transport."""
        self._require_worker(worker_id)
        return _RegisteredTransport(self, worker_id, self._bindings.get(worker_id), expected)

    def workers(self) -> tuple[WorkerRegistration, ...]:
        """The registrations of the workers connected now, each with the GPUs it reported, in the order
        they registered (the first to register first; a worker that registers again goes last). Safe to
        call from any thread."""
        while True:
            try:
                connections = tuple(self._connections.values())
            except RuntimeError:  # the listener's loop changed them while they were copied: copy again
                continue
            return tuple(item.registration for item in connections if item.ready and item.channel.active)

    def outdated_workers(self) -> tuple[OutdatedWorker, ...]:
        """The workers that tried to register in the last minutes and were refused, because they have another
        version of the worker service, by ID. They are not among ``workers``. Safe to call from any
        thread."""
        known, now = self._outdated, self.wall_clock()  # it is replaced as a whole, never changed
        return tuple(
            known[worker_id]
            for worker_id in sorted(known)
            if now - known[worker_id].last_seen <= _OUTDATED_KEPT_SECONDS
        )

    def _refuse_outdated(self, data: Any) -> None:
        """Refuse a worker with another version of the worker service, and remember it. It may try again: the
        service then goes on watching its Jobs, and it registers by itself once the versions fit."""
        now = self.wall_clock()
        worker = outdated_worker(data, now)
        if worker is None:
            return
        if not self._open_enrollment and worker.worker_id not in self._bindings:
            return  # this host does not take it anyway, and says so
        known = {
            name: one for name, one in self._outdated.items() if now - one.last_seen <= _OUTDATED_KEPT_SECONDS
        }
        before = known.pop(worker.worker_id, None)
        if worker.worker_id not in self._connections:  # else another machine uses the name of a good worker
            while len(known) >= _MAX_OUTDATED_WORKERS:
                del known[min(known, key=lambda name: known[name].last_seen)]
            self._outdated = {**known, worker.worker_id: worker}
        if before is None or before.service_version != worker.service_version:
            self._log_refusal(
                f"worker_outdated:{worker.worker_id}:{worker.service_version}",
                "Refused the worker %.300r: it %s. %s",
                worker.worker_id,
                worker.problem,
                worker.advice,
            )
        raise ConflictError(
            "worker_outdated",
            f"The worker {worker.problem}",
            {"required_version": WORKER_SERVICE_VERSION},
            retryable=True,
        )

    def is_connected(self, worker_id: str) -> bool:
        """Report registered presence, independently from Project/container readiness."""
        self._require_worker(worker_id)
        connection = self._connections.get(worker_id)
        return bool(connection and connection.ready and connection.channel.active)

    async def wait_for_worker(
        self, worker_id: str, *, timeout_seconds: float = 30
    ) -> WorkerRegistration:
        self._require_worker(worker_id)
        validate_timeout(timeout_seconds)

        async def wait() -> WorkerRegistration:
            while not self._closing:
                if self.is_connected(worker_id):
                    return self._connections[worker_id].registration
                await self._registration_changed.wait()
            raise _unavailable()

        try:
            return await asyncio.wait_for(wait(), timeout_seconds)
        except asyncio.TimeoutError:
            raise _unavailable() from None

    async def wait_for_any_worker(self, *, timeout_seconds: float | None = None) -> WorkerRegistration:
        """Return a connected worker's registration, waiting until one registers.

        With several connected, the one registered first is returned. Without a
        timeout this waits until a worker registers or the listener closes; a closed
        listener or an expired timeout raises ``worker_connection_unavailable``.
        """
        return await self._wait_for_any_worker(None, timeout_seconds)

    async def _wait_for_any_worker(
        self, worker_ids: tuple[str, ...] | None, timeout_seconds: float | None,
    ) -> WorkerRegistration:
        if timeout_seconds is not None:
            validate_timeout(timeout_seconds)

        async def wait() -> WorkerRegistration:
            while not self._closing:
                for worker_id, connection in self._connections.items():
                    if worker_ids is not None and worker_id not in worker_ids:
                        continue
                    if connection.ready and connection.channel.active:
                        return connection.registration
                await self._registration_changed.wait()
            raise _unavailable()

        try:
            return await asyncio.wait_for(wait(), timeout_seconds)
        except asyncio.TimeoutError:
            raise _unavailable() from None

    @contextmanager
    def cpu_command(
        self, registration: WorkerRegistration, handle: JobHandle, payload: bytes,
        session: SessionTransfer | None = None,
    ) -> Iterator[None]:
        """Keep source out of the journals and serve it only for this live Job and peer."""
        if (
            not self._enrolled or registration.runtime != "openshell"
            or registration not in self.workers() or registration.target_id != handle.key.target_id
            or registration.scope != handle.key.scope or handle in self._commands
            or (registration.target_images and _TARGET_PLAN.fullmatch(handle.key.execution.plan_id))
            or not 0 < len(payload) <= MAX_PAYLOAD_BYTES
        ):
            raise ProviderError("sandbox_unavailable", "The enrolled CPU worker is unavailable")
        digest = hashlib.sha256(payload).hexdigest()
        if session is not None:
            if digest in self._sessions:
                raise ConflictError("cpu_stream_busy", "The CPU session ticket is already in use")
            self._sessions[digest] = handle, session
        self._commands[handle] = registration, base64.b64encode(payload).decode("ascii")
        try:
            yield
        finally:
            self._commands.pop(handle, None)
            if session is not None:
                self._sessions.pop(digest, None)

    @contextmanager
    def target_command(
        self, registration: WorkerRegistration, handle: JobHandle, transfer: TargetTransfer,
    ) -> Iterator[None]:
        """Authorize one target Job for this live connection. Reconnecting never resumes it."""
        connection = self._connections.get(registration.worker_id)
        if (
            not self._enrolled or not registration.supports_targets
            or connection is None or not connection.ready or not connection.channel.active
            or connection.registration != registration or self._closing or transfer.digest in self._targets
        ):
            raise ProviderError("target_unavailable", "The enrolled target worker is unavailable")
        transfer.bind(registration, handle)
        self._targets[transfer.digest] = connection, transfer
        try:
            yield
        finally:
            self._targets.pop(transfer.digest, None)

    async def start(self) -> None:
        """Start the listener with its configured transport, without downgrading TLS."""
        async with self._lifecycle:
            if self._server is not None or self._closing:
                raise ConflictError("worker_listener_started", "Listener cannot be started twice")
            _, serve = _library()
            tls = self._ssl_context
            if self.certificate is not None:
                tls = await asyncio.to_thread(self.certificate.context)

            async def bind():
                return await serve(
                    self._handle,
                    self.bind_host,
                    self.port,
                    family=socket.AF_INET6
                    if ipaddress.ip_address(self.bind_host).version == 6
                    else socket.AF_INET,
                    open_timeout=self.registration_timeout_seconds,
                    close_timeout=self.request_timeout_seconds,
                    ping_interval=self.heartbeat_timeout_seconds / 2,
                    ping_timeout=self.heartbeat_timeout_seconds,
                    max_size=MAX_FRAME_BYTES,
                    max_queue=16,
                    compression=None,
                    logger=_ListenerLogger(logging.getLogger("websockets.server"), self._log_no_request),
                    ssl=tls,
                )

            pending = asyncio.create_task(bind())
            cancelled = await _settle_resource_task(pending)
            try:
                server = pending.result()
            except OSError:
                if cancelled:
                    raise asyncio.CancelledError from None
                raise ProviderError(
                    "worker_listener_unavailable", "Host listener could not start"
                ) from None
            if cancelled:
                server.close()
                cleanup = asyncio.create_task(server.wait_closed())
                await _settle_resource_task(cleanup)
                cleanup.result()
                raise asyncio.CancelledError
            self._server = server
            self._bound_port = self._server.sockets[0].getsockname()[1]

    def _log_no_request(self, websocket: Any) -> None:
        text = "Refused a connection from %s: it sent no WebSocket request"
        if self.certificate is None and self._ssl_context is None:
            text += (
                ". A worker that wants an encrypted channel needs KHAI_WORKER_LISTENER_CERTIFICATE on this"
                " gateway"
            )
        self._log_refusal("request", text, _peer(websocket))

    def _log_refusal(self, kind: str, text: str, *arguments: Any) -> None:
        """Log that a peer was refused, but each kind of refusal only now and then."""
        now = time.monotonic()
        last = self._refusals_logged.get(kind)
        if last is not None and now - last < _REFUSAL_LOG_INTERVAL_SECONDS:
            return
        recent = {
            name: at for name, at in self._refusals_logged.items() if now - at < _REFUSAL_LOG_INTERVAL_SECONDS
        }
        if len(recent) >= _MAX_LOGGED_REFUSALS:
            return  # a peer that tries many names must not fill the log
        self._refusals_logged = {**recent, kind: now}
        _LOGGER.warning(text, *arguments)

    async def _handshake(self, channel: WorkerChannel, peer: bytes | None = None) -> _HostConnection:
        message = await channel.read()
        if message.method != "worker.register" or message.id is None:
            raise RpcProtocolError(-32600, "Register before sending worker traffic")
        registration = None
        try:
            # A message of another version can have another layout, so this comes before it is read as ours
            self._refuse_outdated(message.value.get("params"))
            registration = WorkerRegistration.from_dict(message.value.get("params"))
            if self._enrolled:
                binding = self.binding(registration.worker_id)
                if (
                    registration.runtime != binding.runtime
                    or registration.target_images != binding.target_images
                    or (
                        self._ssl_context is not None
                        and (not peer or hashlib.sha256(peer).hexdigest() != binding.certificate_sha256)
                    )
                    or (
                        not binding.workflow
                        and {str(g.index): g.uuid for g in registration.gpus} != dict(binding.gpu_devices)
                    )
                ):
                    raise ValidationError(
                        "worker_binding_mismatch", "Unrecognized worker certificate or inventory"
                    )
            elif registration.runtime != "docker":
                raise ValidationError("invalid_worker_tls", "OpenShell requires an enrolled listener")
            if self._open_enrollment:
                _text(registration.worker_id)
            else:
                binding = self.binding(registration.worker_id)
                if (registration.scope, registration.target_id) != (binding.scope, binding.target_id):
                    raise ValidationError(
                        "worker_binding_mismatch", "Registration does not match its binding"
                    )
            if self._closing or registration.worker_id in self._connections:
                raise ConflictError(
                    "worker_already_connected", "Worker already has an active connection", retryable=True
                )
            if any(
                (item.registration.scope, item.registration.target_id)
                == (registration.scope, registration.target_id)
                for item in self._connections.values()
            ):
                raise ConflictError(
                    "worker_target_in_use", "Another worker with this target is connected", retryable=True
                )
            if len(self._connections) >= self.max_connections:
                raise ProviderError(
                    "worker_connection_limit", "Registered worker limit reached", retryable=True
                )
        except KhaiError as error:
            if error.code != "worker_outdated":  # that one is logged already, with what to do
                self._log_refusal(
                    error.code,
                    "Refused the registration of worker %.300r: %s (%s)",
                    registration.worker_id if registration is not None else "?",
                    error.info.message,
                    error.code,
                )
            await channel.send(
                rpc_error(
                    message.id,
                    -32001 if error.info.retryable else -32602,
                    "Worker registration was rejected",
                    data={**error.info.details, "code": error.code, "retryable": error.info.retryable},
                )
            )
            raise
        connection = _HostConnection(registration, channel)
        self._connections[registration.worker_id] = connection
        self._outdated = {
            name: one for name, one in self._outdated.items() if name != registration.worker_id
        }
        try:
            await channel.send(
                rpc_result(
                    message.id,
                    {
                        "registration": registration.to_dict(),
                        "lease_timeout_seconds": float(self.heartbeat_timeout_seconds),
                    },
                )
            )
        except BaseException:
            if self._connections.get(registration.worker_id) is connection:
                self._connections.pop(registration.worker_id)
            raise
        connection.ready = True
        self._record_worker_event(connection.registration, "connected")
        self._notify_registration_change()
        return connection

    async def _handle(self, websocket: Any) -> None:
        channel = WorkerChannel(websocket, timeout_seconds=self.request_timeout_seconds)
        task = asyncio.current_task()
        connection = None
        close_code = 1000
        ended: BaseException | None = None  # what ended a registered connection, for its log line
        if self._closing or len(self._registering) >= self.max_pending_registrations:
            await channel.close(code=1013)
            return
        self._handlers.add(task)
        self._registering.add(task)
        try:
            try:
                peer = websocket.transport.get_extra_info("ssl_object") if self._ssl_context else None
                connection = await asyncio.wait_for(
                    self._handshake(channel, peer.getpeercert(binary_form=True) if peer else None),
                    self.registration_timeout_seconds,
                )
            finally:
                self._registering.discard(task)
            await self._receive(connection)
        except RpcProtocolError as error:
            ended = error
            close_code = 1002
            try:
                await channel.send(rpc_error(None, error.rpc_code, error.info.message))
            except (KhaiError, OSError, ConnectionError, asyncio.TimeoutError):
                pass
        except ValidationError as error:
            ended = error
            close_code = 1002
        except ConflictError as error:
            ended = error
            close_code = 1013 if error.info.retryable else 1002
        except ProviderError as error:
            ended = error
            close_code = 1013 if error.code == "worker_connection_limit" else 1000
        except (KhaiError, OSError, ConnectionError, asyncio.TimeoutError) as error:
            ended = error
        finally:
            if connection is not None:
                unanswered = len(connection.pending) + len(connection.abandoned)
                connection.fail_pending()
                answers = (
                    *connection.object_url_answers,
                    *connection.credential_answers,
                    *connection.object_part_answers,
                    *connection.target_answers.values(),
                )
                for answer in answers:
                    answer.cancel()
                await asyncio.gather(*answers, return_exceptions=True)
                for answer in tuple(connection.telemetry_answers):
                    answer.cancel()
                await asyncio.gather(*connection.telemetry_answers, return_exceptions=True)
                worker_id = connection.registration.worker_id
                if self._connections.get(worker_id) is connection:
                    self._connections.pop(worker_id)
                    self._record_worker_event(connection.registration, "disconnected")
                    if connection.close_reason is not None:
                        reason = connection.close_reason
                    elif self._closing:
                        reason = "the host listener is closing"
                    else:
                        reason = _disconnect_reason(ended)
                    details = f"connected {time.monotonic() - connection.connected_at:.0f} s"
                    if unanswered:
                        details += f", {unanswered} command{'s' if unanswered != 1 else ''} without a reply"
                    _LOGGER.warning("Worker %s disconnected: %s (%s)", worker_id, reason, details)
            self._handlers.discard(task)
            self._registering.discard(task)
            # Let the library flush the correlated protocol error before close;
            # only broken/expired close handshakes are aborted by WorkerChannel.
            await channel.close(code=close_code)

    @staticmethod
    def _late_reply(connection: _HostConnection, request_id: Any, abandoned: _Abandoned) -> None:
        """Log a reply that came after the host stopped waiting; it is dropped, never acted on."""
        _LOGGER.warning(
            "Worker %s answered %s %.0f s after the host stopped waiting (request %r)",
            connection.registration.worker_id,
            abandoned.action.value,
            time.monotonic() - abandoned.at,
            request_id,
        )

    def _record_worker_event(self, registration: WorkerRegistration, state: str) -> None:
        """Host-side presence stays observable while the remote collector is unreachable."""
        recorder = TelemetryRecorder(self.telemetry_store, registration.scope, "host")
        recorder.record(
            "worker.connection." + state,
            component="worker_listener",
            category="worker",
            outcome=state,
            attributes={"worker_id": registration.worker_id, "target_id": registration.target_id},
        )

    # Loop waiting for new messages coming from the worker here until the channel is closed
    async def _receive(self, connection: _HostConnection) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.heartbeat_timeout_seconds
        last_heartbeat = 0

        while connection.channel.active:
            if deadline <= loop.time():
                raise _heartbeat_timeout(self.heartbeat_timeout_seconds)
            try:
                message = await asyncio.wait_for(connection.channel.read(), deadline - loop.time())
            except asyncio.TimeoutError:
                raise _heartbeat_timeout(self.heartbeat_timeout_seconds) from None

            if message.method is not None:
                if message.id is None:  # No operations are performed for notifications.
                    continue
                if message.method == TELEMETRY_METHOD:
                    await self._answer_telemetry(connection, message)
                    continue
                if message.method == OBJECT_URL_METHOD:
                    self._answer_object_url(connection, message)
                    continue
                if message.method == CREDENTIAL_METHOD:
                    self._answer_credential(connection, message)
                    continue
                if message.method == OBJECT_PART_METHOD:
                    self._answer_object_part(connection, message)
                    continue
                if message.method == CPU_STREAM_METHOD:
                    await connection.channel.send(self._session_reply(connection.registration, message))
                    continue
                if message.method == TARGET_STREAM_METHOD:
                    await self._answer_target(connection, message)
                    continue
                if message.method != "worker.heartbeat":
                    await connection.channel.send(rpc_error(message.id, -32601, "Method not found"))
                    continue
                params = message.value.get("params")
                heartbeat = params.get("heartbeat_id") if type(params) is dict else None
                if (
                    type(heartbeat) is not int
                    or heartbeat <= last_heartbeat
                    or set(params) != {"heartbeat_id"}
                ):
                    await connection.channel.send(rpc_error(message.id, -32602, "Invalid heartbeat"))
                    raise ProviderError(
                        "worker_heartbeat_invalid", "The worker sent an invalid heartbeat", retryable=True
                    )
                last_heartbeat = heartbeat
                deadline = loop.time() + self.heartbeat_timeout_seconds
                await connection.channel.send(rpc_result(message.id, {"heartbeat_id": heartbeat}))
                continue

            if "error" in message.value:
                if message.id in connection.abandoned:
                    self._late_reply(connection, message.id, connection.abandoned.pop(message.id))
                    continue
                pending = connection.pending.get(message.id)
                if pending is None or pending[1].done():
                    raise ValidationError(
                        "worker_reply_mismatch", "RPC error does not match a pending command"
                    )
                # Reject only this RPC. Protocol failures carry no durable Job
                # admission evidence, so callers must reconcile any submission.
                pending[1].set_result(
                    WorkerReply(
                        request_id=pending[0].request_id,
                        action=pending[0].action,
                        error=ProviderError(
                            "worker_rpc_rejected",
                            "Worker rejected the command protocol",
                            details={
                                "rpc_code": message.value["error"]["code"],
                                "outcome": "unknown",
                            },
                        ).info,
                    )
                )
                continue

            reply = WorkerReply.from_dict(message.value.get("result"))
            if message.id != reply.request_id:
                raise ValidationError("worker_reply_mismatch", "Response identity differs from payload")
            abandoned = connection.abandoned.get(reply.request_id)
            if abandoned is not None and abandoned.action == reply.action:
                self._late_reply(connection, reply.request_id, connection.abandoned.pop(reply.request_id))
                continue
            pending = connection.pending.get(reply.request_id)
            if pending is None or pending[0].action != reply.action or pending[1].done():
                raise ValidationError("worker_reply_mismatch", "Reply does not match a pending command")
            pending[1].set_result(reply)

    async def _answer_telemetry(self, connection: _HostConnection, message: RpcMessage) -> None:
        # A slow disk must not delay heartbeats or compute replies. One batch per
        # worker is enough; reject excess traffic without creating unbounded tasks.
        if connection.telemetry_answers:
            await connection.channel.send(rpc_error(message.id, -32001, "Telemetry batch already pending"))
            return
        answer = asyncio.create_task(self._send_telemetry_reply(connection, message))
        connection.telemetry_answers.add(answer)
        answer.add_done_callback(connection.telemetry_answers.discard)

    async def _send_telemetry_reply(self, connection: _HostConnection, message: RpcMessage) -> None:
        try:
            result = await accept_batch(
                self.telemetry_store, connection.registration, message.value.get("params")
            )
            response = rpc_result(message.id, result)
        except KhaiError as error:
            response = rpc_error(
                message.id, -32001, "Telemetry batch not acknowledged", data={"code": error.code}
            )
        except (OSError, RuntimeError):
            response = rpc_error(message.id, -32001, "Telemetry storage unavailable")
        try:
            await connection.channel.send(response)
        except (KhaiError, OSError, ConnectionError, asyncio.TimeoutError):
            pass  # Retained worker events are resent after reconnect.

    def _answer_object_url(self, connection: _HostConnection, message: RpcMessage) -> None:
        """Answer a worker's object URL request in its own task, so the reader keeps reading."""
        answer = asyncio.create_task(self._send_object_url_reply(connection, message))
        connection.object_url_answers.add(answer)
        answer.add_done_callback(connection.object_url_answers.discard)

    async def _send_object_url_reply(self, connection: _HostConnection, message: RpcMessage) -> None:
        try:
            request = ObjectUrlRequest.from_dict(message.value.get("params"))
            if message.id != request.request_id:
                raise ValidationError("worker_request_mismatch", "RPC and payload identities differ")
        except KhaiError:
            response = rpc_error(message.id, -32602, "Invalid object URL request")
        else:
            if len(connection.object_url_answers) > _MAX_PENDING_OBJECT_URLS:
                busy = ProviderError(
                    "object_url_busy", "Too many object URL requests are pending", retryable=True
                )
                reply = ObjectUrlReply(request_id=request.request_id, error=busy.info)
            else:
                reply = await self._object_url(connection.registration, request)
            response = rpc_result(message.id, reply.to_dict())
        try:
            await connection.channel.send(response)
        except (KhaiError, OSError, ConnectionError, asyncio.TimeoutError):
            # The connection is closing; the worker asks again on its next one.
            pass

    @staticmethod
    def _require_own(registration: WorkerRegistration, job: JobHandle) -> None:
        """Refuse a Job of another worker."""
        key = job.key
        if key.scope != registration.scope or key.target_id != registration.target_id:
            raise ValidationError("worker_binding_mismatch", "Request does not belong to this worker")

    async def _own_job(self, registration: WorkerRegistration, job: JobHandle) -> JobSpec:
        """The request of a Job that this host sent to this worker and that has not ended."""
        self._require_own(registration, job)
        request = await asyncio.to_thread(self.jobs.running, job) if self.jobs is not None else None
        if request is None:
            raise ConflictError("job_not_running", "This host did not send the Job, or the Job has ended")
        return request

    async def _object_url(
        self, registration: WorkerRegistration, request: ObjectUrlRequest
    ) -> ObjectUrlReply:
        """Sign the requested URL for an object of this worker's own Job, or reply with the refusal."""
        try:
            if self.object_urls is None or registration.runtime != "docker":
                raise CapabilityError("object_urls_unsupported", "This host does not sign object URLs")
            require_object(await self._own_job(registration, request.job), request)
            return await self.object_urls.resolve(registration, request)
        except KhaiError as error:
            _LOGGER.warning(
                "Refused an object URL to worker %s for %s (error=%s)",
                registration.worker_id,
                _job_name(request.job),
                error.code,
            )
            return ObjectUrlReply(request_id=request.request_id, error=error.info)

    def _answer_object_part(self, connection: _HostConnection, message: RpcMessage) -> None:
        """Answer for one part of a file in its own task, so the reader keeps reading."""
        answer = asyncio.create_task(self._send_object_part_reply(connection, message))
        connection.object_part_answers.add(answer)
        answer.add_done_callback(connection.object_part_answers.discard)

    async def _send_object_part_reply(self, connection: _HostConnection, message: RpcMessage) -> None:
        try:
            request = ObjectPartRequest.from_dict(message.value.get("params"))
            if message.id != request.request_id:
                raise ValidationError("worker_request_mismatch", "RPC and payload identities differ")
        except KhaiError:
            response = rpc_error(message.id, -32602, "Invalid file part request")
        else:
            if len(connection.object_part_answers) > _MAX_PENDING_OBJECT_PARTS:
                busy = ProviderError(
                    "object_part_busy", "Too many file part requests are pending", retryable=True
                )
                reply = ObjectPartReply(request_id=request.request_id, error=busy.info)
            else:
                reply = await self._object_part(connection.registration, request)
            response = rpc_result(message.id, reply.to_dict())
        try:
            await connection.channel.send(response)
        except (KhaiError, OSError, ConnectionError, asyncio.TimeoutError):
            # The connection is closing; the worker asks again on its next one.
            pass

    async def _object_part(
        self, registration: WorkerRegistration, request: ObjectPartRequest
    ) -> ObjectPartReply:
        """Give or take one part of a file that this worker's own Job moves, or reply with the refusal."""
        try:
            if self.files is None or registration.runtime != "docker":
                raise CapabilityError("object_parts_unsupported", "This host moves no files over the channel")
            moved = await self._moved_objects(registration, request.job)
            moved.require(request.url, request.access)
            async with self._parts_at_once:
                return await asyncio.to_thread(self.files.answer, request)
        except KhaiError as error:
            _LOGGER.warning(
                "Refused a part of a file to worker %s for %s (error=%s)",
                registration.worker_id,
                _job_name(request.job),
                error.code,
            )
            return ObjectPartReply(request_id=request.request_id, error=error.info)

    async def _moved_objects(self, registration: WorkerRegistration, job: JobHandle) -> MovedObjects:
        """What a Job of this worker moves, as it was known at most ``_JOB_KNOWN_SECONDS`` ago."""
        self._require_own(registration, job)
        now = time.monotonic()
        until, moved = self._known_jobs.get(job, (0.0, None))
        if moved is None or until < now:
            moved = MovedObjects(await self._own_job(registration, job))
            known = {one: entry for one, entry in self._known_jobs.items() if entry[0] >= now}
            self._known_jobs = known if len(known) < _MAX_KNOWN_JOBS else {}
            self._known_jobs[job] = (now + _JOB_KNOWN_SECONDS, moved)
        return moved

    def _session_reply(self, registration: WorkerRegistration, message: RpcMessage) -> RpcMessage:
        """Serve a chunk only during the exact Job's lifetime and on its enrolled worker."""
        try:
            request = SessionFrame.from_dict(message.value.get("params"))
            binding = self._sessions.get(request.digest)
            if (
                request.request_id != message.id or not self._enrolled
                or registration.runtime != "openshell" or binding is None
                or binding[0] not in self._commands or self._commands[binding[0]][0] != registration
            ):
                raise CapabilityError("cpu_stream_denied", "No matching session")
            reply = binding[1].answer(request)
        except KhaiError:
            return rpc_error(message.id, -32602, "CPU stream unavailable")
        return rpc_result(message.id, reply.to_dict())

    async def _answer_target(self, connection: _HostConnection, message: RpcMessage) -> None:
        """One outstanding chunk per live Job. Disk I/O must not delay heartbeats or stops."""
        denied = rpc_error(message.id, -32602, "Target stream unavailable")
        try:
            request = TargetFrame.from_dict(message.value.get("params"))
        except KhaiError:
            await connection.channel.send(denied)
            return
        binding = self._targets.get(request.digest)
        if (
            request.request_id != message.id or not self._enrolled
            or not connection.registration.supports_targets
            or binding is None or binding[0] is not connection or request.digest in connection.target_answers
        ):
            await connection.channel.send(denied)
            return

        async def respond() -> None:
            response = denied
            try:
                reply = await asyncio.to_thread(binding[1].answer, request)
                if self._targets.get(request.digest) is binding:
                    response = rpc_result(message.id, reply.to_dict())
            except KhaiError:
                pass
            try:
                await connection.channel.send(response)
            except (KhaiError, OSError, ConnectionError, asyncio.TimeoutError):
                connection.abort()
            finally:
                connection.target_answers.pop(request.digest, None)

        connection.target_answers[request.digest] = asyncio.create_task(respond())

    def _answer_credential(self, connection: _HostConnection, message: RpcMessage) -> None:
        """Answer a worker's credential request in its own task, so the reader keeps reading."""
        answer = asyncio.create_task(self._send_credential_reply(connection, message))
        connection.credential_answers.add(answer)
        answer.add_done_callback(connection.credential_answers.discard)

    async def _send_credential_reply(self, connection: _HostConnection, message: RpcMessage) -> None:
        try:
            request = CredentialRequest.from_dict(message.value.get("params"))
            if message.id != request.request_id:
                raise ValidationError("worker_request_mismatch", "RPC and payload identities differ")
        except KhaiError:
            response = rpc_error(message.id, -32602, "Invalid credential request")
        else:
            if len(connection.credential_answers) > _MAX_PENDING_CREDENTIALS:
                busy = ProviderError(
                    "credential_busy", "Too many credential requests are pending", retryable=True
                )
                reply = CredentialReply(request_id=request.request_id, error=busy.info)
            else:
                reply = await self._credential(connection.registration, request)
            response = rpc_result(message.id, reply.to_dict())
        try:
            await connection.channel.send(response)
        except (KhaiError, OSError, ConnectionError, asyncio.TimeoutError):
            # The connection is closing; the worker asks again on its next one.
            pass

    async def _credential(
        self, registration: WorkerRegistration, request: CredentialRequest
    ) -> CredentialReply:
        """The value of a credential that this worker's own Job names and this host gives out, read from this
        process's environment now; or the refusal. Only names and codes are logged."""
        try:
            self._require_own(registration, request.job)
            if registration.runtime in ("openshell-gpu", "openshell-target"):
                raise CapabilityError("credential_not_served", "This worker cannot request credentials")
            if registration.runtime == "openshell":
                pending = self._commands.get(request.job)
                if request.name != CPU_CREDENTIAL or pending is None or pending[0] != registration:
                    raise CapabilityError("credential_not_served", "No matching CPU Job in progress")
                return CredentialReply(request_id=request.request_id, value=pending[1])
            require_credential(await self._own_job(registration, request.job), request.name)
            if request.name == CPU_CREDENTIAL or request.name not in self.credentials | self.site_credentials:
                raise CapabilityError(
                    "credential_not_served", f"This host gives workers no credential {request.name}"
                )
            value = os.environ.get(request.name, "")
            if not value:
                raise ProviderError("credential_unset", f"{request.name} is not set on the host")
            reply = CredentialReply(request_id=request.request_id, value=value)
        except KhaiError as error:
            _LOGGER.warning(
                "Refused credential %s to worker %s for %s (error=%s)",
                request.name,
                registration.worker_id,
                _job_name(request.job),
                error.code,
            )
            return CredentialReply(request_id=request.request_id, error=error.info)
        _LOGGER.info(
            "Gave credential %s to worker %s for %s",
            request.name,
            registration.worker_id,
            _job_name(request.job),
        )
        return reply

    async def _call(
        self, worker_id: str, request: WorkerRequest, expected: WorkerRegistration | None = None,
    ) -> WorkerReply:
        # Log each worker command that took long or failed, as the gateway saw it.
        started = time.monotonic()
        outcome = "cancelled"
        try:
            reply = await self._call_once(worker_id, request, expected)
            outcome = f"failed ({reply.error.code})" if reply.error is not None else "answered"
            return reply
        except KhaiError as error:
            outcome = f"raised {error.code}"
            raise
        finally:
            elapsed = time.monotonic() - started
            if elapsed > _HOST_SLOW_CALL_SECONDS or outcome not in ("answered", "cancelled"):
                _LOGGER.warning(
                    "Worker %s command %r (%s) %s after %.1f s",
                    worker_id,
                    request.request_id,
                    request.action.value,
                    outcome,
                    elapsed,
                )

    async def _call_once(
        self, worker_id: str, request: WorkerRequest, expected: WorkerRegistration | None = None,
    ) -> WorkerReply:
        message = rpc_request("worker." + request.action.value, request.to_dict(), request.request_id)
        try:
            encode_message(message)
        except ValidationError as error:
            raise RequestNotSentError(error.code, error.info.message) from None
        connection = self._connections.get(worker_id)
        if self._closing or connection is None or not connection.ready or not connection.channel.active:
            raise RequestNotSentError(
                "worker_connection_unavailable", "Worker is not connected", retryable=True
            )
        if expected is not None and connection.registration != expected:
            raise RequestNotSentError("worker_changed", "The approved worker registration changed")
        if request.request_id in connection.pending or request.request_id in connection.abandoned:
            raise ConflictError("duplicate_worker_request", "Request identity is already pending")
        busy = connection.busy()
        if busy:
            # More copies would only queue behind the commands it is still running.
            raise RequestNotSentError(
                "worker_busy",
                f"Worker is still running {busy} command{'s' if busy != 1 else ''} "
                "the host stopped waiting for",
                {"abandoned": busy},
                retryable=True,
            )
        if len(connection.pending) + len(connection.abandoned) >= _MAX_PENDING_REQUESTS:
            raise RequestNotSentError(
                "worker_request_limit", "Worker pending request limit reached", retryable=True
            )
        future = asyncio.get_running_loop().create_future()
        connection.pending[request.request_id] = (request, future)
        queued = asyncio.Event()
        sent = False

        async def exchange() -> WorkerReply:
            nonlocal sent
            await connection.channel.send(message, queued=queued)
            sent = True
            return await asyncio.shield(future)

        timeout = self.request_timeout_seconds
        if (
            request.action == WorkerAction.CLOSE_PROJECT and (
                connection.registration.runtime == "openshell-target"
                or (connection.registration.target_images and self._matches_target(worker_id, request))
            )
        ):
            # The worker returns artifacts only after deletion. Each frame still has its own deadline.
            timeout = 1800
        try:
            return await asyncio.wait_for(exchange(), timeout)
        except asyncio.CancelledError:
            if queued.is_set():
                connection.abandon(request, future)
                raise
            raise RequestNotSentCancelled from None
        except asyncio.TimeoutError:
            if sent:
                # The connection stays: the worker may still be running the command.
                connection.abandon(request, future)
                raise _reply_timeout(request.action, timeout) from None
            if queued.is_set():
                connection.close_reason = "a command could not be sent within the request timeout"
                connection.abort()
                raise _unavailable() from None
            raise RequestNotSentError(
                "worker_send_timeout", "Request timed out before send", retryable=True
            ) from None
        except RequestNotSentError:
            raise
        except (KhaiError, OSError, ConnectionError):
            connection.pending.pop(request.request_id, None)
            future.cancel()
            if connection.ready:
                connection.close_reason = "sending a command to the worker failed"
                connection.abort()
            raise _unavailable() from None
        finally:
            connection.pending.pop(request.request_id, None)
            if future.done() and not future.cancelled():
                future.exception()
            elif not future.done():
                future.cancel()

    async def close(self) -> None:
        """Close host channels; workers independently enforce the persisted outage deadline."""
        async with self._lifecycle:
            self._closing = True
            self._notify_registration_change()
            if self._server is not None:
                self._server.close()
            for connection in tuple(self._connections.values()):
                connection.abort()
            handlers = tuple(self._handlers)
            for task in handlers:
                task.cancel()
            await asyncio.gather(*handlers, return_exceptions=True)
            if self._server is not None:
                await self._server.wait_closed()
            self._server = None
            self._bound_port = None


@dataclass(frozen=True, slots=True)
class WorkerView:
    """A live subset of an enrolled listener for one capability in one access scope.

    Only the gateway manages the socket and enrollment. A view limits all lookups,
    waiters, private command contexts and transports to the configured worker IDs.
    """

    _host: HostWorkerListener
    worker_ids: tuple[str, ...]
    targets_only: bool = False

    def __post_init__(self) -> None:
        ids = self.worker_ids
        if (
            not self._host._enrolled or not isinstance(ids, tuple) or not ids
            or not all(type(name) is str for name in ids) or len(set(ids)) != len(ids)
        ):
            raise ValidationError("invalid_worker_bindings", "Select distinct enrolled workers")
        bindings = [self._host.binding(worker_id) for worker_id in ids]
        first = bindings[0]
        if type(self.targets_only) is not bool or any(item.scope != first.scope for item in bindings):
            raise ValidationError("invalid_worker_bindings", "A worker view requires one scope")
        if self.targets_only:
            if any(not (item.target_worker or item.target_images) for item in bindings):
                raise ValidationError("invalid_worker_bindings", "Targets require explicit enrollment")
        elif any(item.runtime != first.runtime for item in bindings):
            raise ValidationError("invalid_worker_bindings", "A worker view requires one runtime")

    @property
    def runtime(self) -> str | None:
        """The runtime of a homogeneous view. A target view cannot be used for CV placement."""
        return None if self.targets_only else self.binding(self.worker_ids[0]).runtime

    @property
    def open_enrollment(self) -> bool:
        return False

    @property
    def bind_host(self) -> str:
        return self._host.bind_host

    @property
    def is_listening(self) -> bool:
        return self._host.is_listening

    def binding(self, worker_id: str) -> WorkerBinding:
        """Return the enrollment only if this workload may use that worker."""
        if type(worker_id) is not str or worker_id not in self.worker_ids:
            raise ValidationError("unknown_worker", "Worker is not configured for this workload")
        return self._host.binding(worker_id)

    def workers(self) -> tuple[WorkerRegistration, ...]:
        """List connected peers in registration order."""
        return tuple(worker for worker in self._host.workers() if worker.worker_id in self.worker_ids)

    def outdated_workers(self) -> tuple[OutdatedWorker, ...]:
        """List only incompatible peers enrolled in this view."""
        return tuple(w for w in self._host.outdated_workers() if w.worker_id in self.worker_ids)

    def is_connected(self, worker_id: str) -> bool:
        """Check the requested peer's current connection."""
        self.binding(worker_id)
        return self._host.is_connected(worker_id)

    async def wait_for_worker(
        self, worker_id: str, *, timeout_seconds: float = 30,
    ) -> WorkerRegistration:
        """Wait for one enrolled worker without rerouting on timeout."""
        self.binding(worker_id)
        return await self._host.wait_for_worker(worker_id, timeout_seconds=timeout_seconds)

    async def wait_for_any_worker(self, *, timeout_seconds: float | None = None) -> WorkerRegistration:
        """Wait for the earliest connected eligible peer, ignoring unrelated registrations."""
        return await self._host._wait_for_any_worker(self.worker_ids, timeout_seconds)

    def transport(
        self, worker_id: str, *, expected: WorkerRegistration | None = None,
    ) -> _RegisteredTransport:
        """Pin dispatch to an allowed identity and optionally its exact registration."""
        binding = self.binding(worker_id)
        if expected is not None and (
            expected.worker_id != worker_id or expected.runtime != binding.runtime
            or expected.target_images != binding.target_images
            or expected.target_id != binding.target_id or expected.scope != binding.scope
        ):
            raise ValidationError("worker_binding_mismatch", "Registration differs from the worker binding")
        if self.targets_only or binding.target_images:
            return _RegisteredTransport(
                self._host, worker_id, binding, expected, targets_only=self.targets_only,
            )
        return self._host.transport(worker_id, expected=expected)

    @contextmanager
    def cpu_command(
        self, registration: WorkerRegistration, handle: JobHandle, payload: bytes,
        session: SessionTransfer | None = None,
    ) -> Iterator[None]:
        """Authorize a private CPU command within the selected worker set."""
        self.binding(registration.worker_id)
        if self.targets_only:
            raise ValidationError("unknown_worker", "A target route cannot run CPU session commands")
        with self._host.cpu_command(registration, handle, payload, session):
            yield

    @contextmanager
    def target_command(
        self, registration: WorkerRegistration, handle: JobHandle, transfer: TargetTransfer,
    ) -> Iterator[None]:
        """Authorize a private target transfer within the selected worker set."""
        binding = self.binding(registration.worker_id)
        if not self.targets_only and not binding.target_worker:
            raise ValidationError("unknown_worker", "Use the approved target route")
        with self._host.target_command(registration, handle, transfer):
            yield


WorkerEndpoint = HostWorkerListener | WorkerView


class _Uplink:
    """The send side of one registered host connection: a queue its Tx task writes in order.

    The Tx task is the channel's only writer. Queuing never waits, and a message is validated
    when it is queued, so an invalid one fails its producer rather than the connection. A full
    queue means the host stopped reading: the connection is aborted (``worker_send_backlog``).
    """

    def __init__(self, channel: WorkerChannel, capacity: int) -> None:
        self.channel = channel
        self._queue: asyncio.Queue[RpcMessage] = asyncio.Queue(maxsize=capacity)
        self._closed = False

    @property
    def open(self) -> bool:
        """Whether a message queued now can still reach the host on this connection."""
        return not self._closed and self.channel.active

    def send(self, message: RpcMessage) -> None:
        """Queue ``message`` for the Tx task; raises when this connection cannot send it."""
        encode_message(message)
        if not self.open:
            raise ConnectionError("Host connection is closed")
        try:
            self._queue.put_nowait(message)
        except asyncio.QueueFull:
            self.abort()
            raise ProviderError(
                "worker_send_backlog", "Messages to the host are not being sent"
            ) from None

    async def transmit(self) -> None:
        """The Tx task: write queued messages in order until the channel fails."""
        while True:
            message = await self._queue.get()
            await self.channel.send(message)
            self._queue.task_done()

    async def flush(self, timeout_seconds: float) -> None:
        """Wait up to ``timeout_seconds`` for the Tx task to write what is queued now."""
        try:
            await asyncio.wait_for(self._queue.join(), timeout_seconds)
        except asyncio.TimeoutError:
            pass

    def close(self) -> None:
        """Accept no more messages; any still queued are dropped with the connection."""
        self._closed = True

    def abort(self) -> None:
        self.close()
        self.channel.abort()


class WorkerConnection:
    """Initiate persistent WebSocket RPC and reconnect without replaying operations.

    A connection first registers with one request and its reply. Then an Rx task reads and
    routes every host message, while a Tx task, the channel's only writer, sends what the other
    tasks queue: command replies and refusals, heartbeats, object URL and credential requests.

    ``tls``: the channel is encrypted, and how the worker checks the host; None: it is plain text. A worker
    never changes from the encrypted channel to the plain one by itself.
    """

    def __init__(
        self,
        registration: WorkerRegistration,
        host: str,
        port: int,
        *,
        dispatch: Callable[[WorkerRequest], Awaitable[WorkerReply]],
        reject_admission: Callable[[WorkerRequest, ErrorInfo], Awaitable[WorkerReply]] | None = None,
        on_host_contact: Callable[[float], Awaitable[None]] | None = None,
        contact_clock: Callable[[], float] = time.time,
        heartbeat_interval_seconds: float = 5,
        connect_timeout_seconds: float = 10,
        reconnect_delay_seconds: float = 1,
        expected_host_timeout_seconds: float = 30,
        max_inflight_requests: int = _MAX_PENDING_REQUESTS,
        telemetry_store: "SQLiteTelemetryStore | None" = None,
        tls: HostTls | None = None,
        ssl_context: ssl.SSLContext | None = None,
        trusted_ws: bool = False,
    ) -> None:
        _address(host)
        _port(port)
        if not isinstance(registration, WorkerRegistration) or not callable(dispatch):
            raise ValidationError("invalid_worker_connection", "Registration and dispatch are required")
        if tls is not None and (ssl_context is not None or registration.runtime != "docker"):
            raise ValidationError("invalid_worker_tls", "Host TLS and OpenShell transport cannot be combined")
        if type(trusted_ws) is not bool or (
            trusted_ws and (ssl_context is not None or registration.runtime == "docker")
        ):
            raise ValidationError("invalid_worker_tls", "Trusted WebSocket mode requires plaintext OpenShell")
        if registration.runtime != "docker" and ssl_context is None and not trusted_ws:
            raise ValidationError("invalid_worker_tls", "Select trusted WebSocket or configure mutual TLS")
        if ssl_context is not None and (
            ssl_context.protocol != ssl.PROTOCOL_TLS_CLIENT or not ssl_context.check_hostname
            or ssl_context.verify_mode != ssl.CERT_REQUIRED
        ):
            raise ValidationError("invalid_worker_tls", "Worker TLS must verify the gateway identity")
        self._ssl_context = ssl_context
        for value in (
            heartbeat_interval_seconds,
            connect_timeout_seconds,
            reconnect_delay_seconds,
            expected_host_timeout_seconds,
        ):
            validate_timeout(value)
        if heartbeat_interval_seconds >= expected_host_timeout_seconds:
            raise ValidationError("invalid_heartbeat_interval", "Heartbeat must precede host expiry")
        if not callable(contact_clock):
            raise ValidationError("invalid_worker_clock", "Contact clock must be callable")
        for hook in (reject_admission, on_host_contact):
            if hook is not None and not callable(hook):
                raise ValidationError("invalid_worker_hook", "Worker hooks must be callable")
        _limit(max_inflight_requests)
        self.registration, self.host, self.port = registration, host, port
        self.dispatch, self._reject_admission = dispatch, reject_admission
        self._on_host_contact = on_host_contact
        self.contact_clock = contact_clock
        self.heartbeat_interval_seconds = heartbeat_interval_seconds
        self.connect_timeout_seconds = connect_timeout_seconds
        self.reconnect_delay_seconds = reconnect_delay_seconds
        self.expected_host_timeout_seconds = expected_host_timeout_seconds
        self.max_inflight_requests = max_inflight_requests
        self._tls = tls
        self.telemetry_store = telemetry_store
        self.telemetry = TelemetryRecorder(telemetry_store, registration.scope, registration.worker_id)
        self._telemetry_waiters: dict[str, asyncio.Future] = {}
        self._commands: dict[str, asyncio.Task] = {}
        # Set while a registered connection is served; object URL and credential requests wait for it.
        self._serving = asyncio.Event()
        self._uplink: _Uplink | None = None
        # The object URL and credential requests waiting for the host's answer, by request id: the
        # future the answer settles and the request's method (``_HOST_REQUESTS``).
        self._host_waiters: dict[str, tuple[asyncio.Future, str]] = {}
        self._running = False
        self._healthy_connection = False
        self._registered = False
        # Connection attempts since the last healthy connection, for logs only.
        self._connect_attempts = 0
        self._registration_failure: tuple[str, bool] | None = None

    def set_rejection_handler(
        self, handler: Callable[[WorkerRequest, ErrorInfo], Awaitable[WorkerReply]]
    ) -> None:
        if self._running:
            raise ConflictError("worker_connection_running", "Configure rejection before starting")
        if not callable(handler):
            raise ValidationError("invalid_rejection_handler", "Rejection handler must be callable")
        self._reject_admission = handler

    def set_host_contact_handler(self, handler: Callable[[float], Awaitable[None]]) -> None:
        """Bind the durable watchdog acknowledgement before connecting."""
        if self._running:
            raise ConflictError("worker_connection_running", "Configure contact hook before starting")
        if not callable(handler):
            raise ValidationError("invalid_worker_hook", "Contact handler must be callable")
        self._on_host_contact = handler

    async def _contact(self, observed_at: float) -> None:
        if self._on_host_contact is not None:
            await self._on_host_contact(observed_at)

    # Calls to this function is block waiting until the host return the resolved URL
    async def resolve_object_url(
        self, request: ObjectUrlRequest, *, wait_seconds: float = DEFAULT_OBJECT_URL_WAIT_SECONDS
    ) -> ObjectUrlReply:
        """Ask the host to sign an object URL, waiting up to ``wait_seconds`` for an answer.

        While the host is unreachable the request waits for the next registered connection;
        a connection lost mid-request is retried on the next one, since signing has no side
        effect. A refusal is a reply carrying ``error``. Raises ``object_url_unavailable``
        (retryable) when no answer arrives in time.
        """
        if not isinstance(request, ObjectUrlRequest):
            raise ValidationError("invalid_object_url_request", "Expected an ObjectUrlRequest")
        return await self._ask_host(OBJECT_URL_METHOD, request, wait_seconds, _object_url_unavailable)

    async def resolve_credential(
        self, request: CredentialRequest, *, wait_seconds: float = DEFAULT_CREDENTIAL_WAIT_SECONDS
    ) -> CredentialReply:
        """Ask the host for the value of a credential of the Job this worker starts, waiting up to
        ``wait_seconds`` for an answer.

        It waits and retries as ``resolve_object_url`` does, since reading a value has no side
        effect. A refusal is a reply carrying ``error``. Raises ``credential_unavailable``
        (retryable) when no answer arrives in time. The value is never logged.
        """
        if not isinstance(request, CredentialRequest):
            raise ValidationError("invalid_credential_request", "Expected a CredentialRequest")
        return await self._ask_host(CREDENTIAL_METHOD, request, wait_seconds, _credential_unavailable)

    async def move_object_part(
        self, request: ObjectPartRequest, *, wait_seconds: float = DEFAULT_OBJECT_PART_WAIT_SECONDS
    ) -> ObjectPartReply:
        """Ask the host for a part of a file, or bring it one, waiting up to ``wait_seconds`` for an answer.

        It waits and retries as ``resolve_object_url`` does: a part says where it belongs, so it does no harm
        to send it twice. A refusal is a reply carrying ``error``. Raises ``object_part_unavailable``
        (retryable) when no answer arrives in time. The data is never logged.
        """
        if not isinstance(request, ObjectPartRequest):
            raise ValidationError("invalid_object_part", "Expected an ObjectPartRequest")
        return await self._ask_host(OBJECT_PART_METHOD, request, wait_seconds, _object_part_unavailable)

    async def _ask_host(
        self,
        method: str,
        request: ObjectUrlRequest | CredentialRequest | ObjectPartRequest,
        wait_seconds: float,
        unavailable: Callable[[], ProviderError],
    ) -> Any:
        """Send ``request`` with ``method`` on the registered connection and return the host's reply,
        asking again on the next connection when one is lost; ``unavailable()`` after ``wait_seconds``."""
        validate_timeout(wait_seconds)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + wait_seconds
        while (remaining := deadline - loop.time()) > 0:
            try:
                return await asyncio.wait_for(self._host_attempt(method, request), remaining)
            except asyncio.TimeoutError:
                break
            except (ConnectionError, OSError, RequestNotSentError):
                continue
        raise unavailable()

    async def session_frame(self, request: SessionFrame) -> SessionReply:
        """Exchange one chunk exactly once. Connection loss invalidates the pending transfer."""
        if self.registration.runtime != "openshell" or not self._serving.is_set():
            raise ProviderError("cpu_stream_unavailable", "The CPU session connection is unavailable")
        return await asyncio.wait_for(self._host_attempt(CPU_STREAM_METHOD, request), 10)

    async def target_frame(self, request: TargetFrame) -> TargetReply:
        """Request exactly one target chunk. Never reconnect or retry a lost acknowledgement."""
        if not self.registration.supports_targets or not self._serving.is_set():
            raise ProviderError("target_stream_unavailable", "Target connection unavailable")
        return await asyncio.wait_for(self._host_attempt(TARGET_STREAM_METHOD, request), 10)

    async def _host_attempt(
        self, method: str,
        request: ObjectUrlRequest | CredentialRequest | ObjectPartRequest | SessionFrame | TargetFrame,
    ) -> Any:
        await self._serving.wait()
        uplink = self._uplink
        if uplink is None or not uplink.open:
            raise ConnectionError("Host connection is not available")
        _, code, label = _HOST_REQUESTS[method]
        if request.request_id in self._host_waiters:
            raise ConflictError(f"duplicate_{code}_request", f"The {label} request is already pending")
        answer = asyncio.get_running_loop().create_future()
        self._host_waiters[request.request_id] = (answer, method)
        try:
            uplink.send(rpc_request(method, request.to_dict(), request.request_id))
            return await answer
        finally:
            if self._host_waiters.get(request.request_id, (None,))[0] is answer:
                del self._host_waiters[request.request_id]
            if not answer.done():
                answer.cancel()

    def _settle_host_reply(self, message: RpcMessage) -> None:
        """Deliver the host's answer to its waiting request (``_HOST_REQUESTS``); a malformed one closes the
        channel."""
        answer, method = self._host_waiters.pop(message.id)
        reply_type, code, label = _HOST_REQUESTS[method]
        if "error" in message.value:
            answer.set_exception(
                ProviderError(
                    f"{code}_rejected",
                    f"Host rejected the {label} request",
                    details={"rpc_code": message.value["error"]["code"]},
                )
            )
            return
        try:
            reply = reply_type.from_dict(message.value.get("result"))
            if reply.request_id != message.id:
                raise ValidationError(f"{code}_reply_mismatch", "Reply identity differs from request")
        except KhaiError:
            answer.set_exception(ConnectionError(f"Host sent a malformed {label} reply"))
            raise
        answer.set_result(reply)

    async def _exchange_telemetry(self, params: dict) -> dict:
        uplink = self._uplink
        if uplink is None or not uplink.open:
            raise ConnectionError("Host connection unavailable")
        request_id = "telemetry:" + uuid4().hex
        future = asyncio.get_running_loop().create_future()
        self._telemetry_waiters[request_id] = future
        try:
            uplink.send(rpc_request(TELEMETRY_METHOD, params, request_id))
            return await asyncio.wait_for(future, self.connect_timeout_seconds)
        finally:
            self._telemetry_waiters.pop(request_id, None)
            if not future.done():
                future.cancel()

    def _settle_telemetry(self, message: RpcMessage) -> None:
        future = self._telemetry_waiters.get(message.id)
        if future is None or future.done():
            return  # A late ACK after timeout is safe; the same IDs may be resent.
        if "error" in message.value:
            future.set_exception(
                ProviderError(
                    "telemetry_not_acknowledged", "Host did not commit the telemetry batch", retryable=True
                )
            )
        else:
            future.set_result(message.value.get("result"))

    def _end_serving(self) -> None:
        self._serving.clear()
        self._uplink = None
        for answer, _ in self._host_waiters.values():
            if not answer.done():
                answer.set_exception(ConnectionError("Host connection closed"))
        self._host_waiters.clear()
        for answer in self._telemetry_waiters.values():
            if not answer.done():
                answer.set_exception(ConnectionError("Host connection closed"))
        self._telemetry_waiters.clear()

    async def drain(self) -> None:
        completion = asyncio.gather(*tuple(self._commands.values()), return_exceptions=True)
        cancelled = False
        while not completion.done():
            try:
                await asyncio.shield(completion)
            except asyncio.CancelledError:
                cancelled = True
        completion.result()
        if cancelled:
            raise asyncio.CancelledError

    async def run(self, stop: asyncio.Event) -> None:
        """Retry with capped backoff until stopped; the service watchdog owns safety deadlines."""
        if not isinstance(stop, asyncio.Event):
            raise ValidationError("invalid_worker_stop", "An explicit stop event is required")
        if self._running:
            raise ConflictError("worker_connection_running", "Worker connection is already running")
        _library()  # Fail missing optional dependencies rather than retrying forever.
        self._running = True
        stopped = asyncio.create_task(stop.wait())
        attempt = None
        try:
            failures = 0
            last_failure_logged: float | None = None
            while not stop.is_set():
                attempt = asyncio.create_task(self._connect_and_serve())
                done, _ = await asyncio.wait((attempt, stopped), return_when=asyncio.FIRST_COMPLETED)
                if stopped in done:
                    return
                try:
                    await attempt
                    reason = "connection_closed"
                except (KhaiError, OSError, ConnectionError, asyncio.TimeoutError) as error:
                    reason = _failure_reason(error)
                self.telemetry.record(
                    "worker.disconnected",
                    component="worker_connection",
                    category="worker",
                    outcome="unavailable",
                    attributes={
                        "error_code": reason,
                        "worker_id": self.registration.worker_id,
                        "target_id": self.registration.target_id,
                    },
                )
                failures = 1 if self._healthy_connection else failures + 1
                if self._healthy_connection:
                    self._connect_attempts = 0
                delay = reconnect_delay(failures, self.reconnect_delay_seconds)
                now = time.monotonic()
                if self._registered:
                    _LOGGER.warning(
                        "Disconnected from host %s:%d (%s); reconnecting in %.1fs",
                        self.host,
                        self.port,
                        reason,
                        delay,
                    )
                    last_failure_logged = None
                elif (
                    last_failure_logged is None
                    or now - last_failure_logged >= _CONNECT_FAILURE_LOG_INTERVAL_SECONDS
                ):
                    _LOGGER.warning(
                        "Cannot connect to host %s:%d (%s, attempt %d); retrying in %.1fs",
                        self.host,
                        self.port,
                        reason,
                        self._connect_attempts,
                        delay,
                    )
                    last_failure_logged = now
                try:
                    await asyncio.wait_for(asyncio.shield(stopped), delay)
                    return
                except asyncio.TimeoutError:
                    pass
        finally:
            if attempt is not None:
                attempt.cancel()
            stopped.cancel()
            await asyncio.gather(*(task for task in (attempt, stopped) if task), return_exceptions=True)
            self._running = False

    async def _connect_and_serve(self) -> None:
        connect, _ = _library()
        from websockets.exceptions import WebSocketException

        self._healthy_connection = False
        self._registered = False
        self._connect_attempts += 1
        _LOGGER.info(
            "Connecting to host %s:%d as worker %s (attempt %d)",
            self.host,
            self.port,
            self.registration.worker_id,
            self._connect_attempts,
        )
        channel = None
        close_code = 1000
        try:
            host = f"[{self.host}]" if ipaddress.ip_address(self.host).version == 6 else self.host
            scheme, encrypted = "ws", {}
            if self._tls is not None:
                scheme = "wss"
                encrypted["ssl"] = await asyncio.to_thread(self._tls.context)
                encrypted["server_hostname"] = self._tls.name or self.host
            elif self._ssl_context is not None:
                scheme = "wss"
                encrypted["ssl"] = self._ssl_context
            try:
                websocket = await connect(
                    f"{scheme}://{host}:{self.port}",
                    proxy=None,
                    open_timeout=self.connect_timeout_seconds,
                    close_timeout=self.connect_timeout_seconds,
                    ping_interval=self.heartbeat_interval_seconds,
                    ping_timeout=self.expected_host_timeout_seconds,
                    max_size=MAX_FRAME_BYTES,
                    max_queue=16,
                    compression=None,
                    logger=_QuietLogger(logging.getLogger("websockets.client")),
                    **encrypted,
                )
            except (WebSocketException, OSError) as error:
                raise self._not_connected(error) from None
            channel = WorkerChannel(websocket, timeout_seconds=self.connect_timeout_seconds)

            async def register() -> float:
                await channel.send(
                    rpc_request("worker.register", self.registration.to_dict(), "register")
                )
                ack = await channel.read()
                if ack.id == "register" and ack.method is None and "error" in ack.value:
                    error = ack.value["error"]
                    data = error.get("data")
                    reason = data.get("code") if type(data) is dict else None
                    if type(reason) is not str or re.fullmatch(r"[a-z][a-z0-9_]{0,63}", reason) is None:
                        reason = "worker_registration_rejected"
                    retryable = type(data) is dict and data.get("retryable") is True
                    failure = (reason, retryable)
                    if reason == "worker_outdated":
                        raise self._version_refused(data.get("required_version"))
                    if failure != self._registration_failure:
                        _LOGGER.warning(
                            "Worker registration rejected: code=%s retryable=%s", reason, retryable
                        )
                    self._registration_failure = failure
                    raise ProviderError(
                        "worker_registration_rejected",
                        "Host rejected worker registration",
                        details={"reason_code": reason, "rpc_code": error["code"]},
                        retryable=retryable,
                    )
                value = ack.value.get("result")
                if (
                    ack.id != "register"
                    or ack.method is not None
                    or "error" in ack.value
                    or type(value) is not dict
                    or set(value) != {"registration", "lease_timeout_seconds"}
                    or WorkerRegistration.from_dict(value["registration"]) != self.registration
                ):
                    raise ValidationError("invalid_worker_ack", "Host did not confirm worker identity")
                lease = value["lease_timeout_seconds"]
                validate_timeout(lease)
                if lease > self.expected_host_timeout_seconds:
                    raise ValidationError(
                        "worker_lease_mismatch", "Host lease exceeds configured expiry"
                    )
                if self.heartbeat_interval_seconds >= lease:
                    raise ValidationError(
                        "invalid_heartbeat_interval", "Heartbeat must precede host expiry"
                    )
                return float(lease)

            lease = await asyncio.wait_for(register(), self.connect_timeout_seconds)
            self._registration_failure = None
            self._registered = True
            self.telemetry.record(
                "worker.connected",
                component="worker_connection",
                category="worker",
                outcome="connected",
                attributes={
                    "worker_id": self.registration.worker_id,
                    "target_id": self.registration.target_id,
                },
            )
            _LOGGER.info(
                "Registered with host %s:%d as worker %s (lease %gs)",
                self.host,
                self.port,
                self.registration.worker_id,
                lease,
            )
            await self._serve(channel, lease_timeout_seconds=lease, registered=True)
        except ValidationError:
            close_code = 1002
            raise
        finally:
            if channel is not None:
                await channel.close(code=close_code)

    def _not_connected(self, error: Exception) -> Exception:
        """What an attempt ends with when the host does not open the channel."""
        from websockets.exceptions import InvalidMessage, InvalidStatus, WebSocketException

        encrypted = self._tls is not None or self._ssl_context is not None
        if isinstance(error, InvalidStatus) and error.response.status_code == HTTPStatus.UNAUTHORIZED:
            return self._explained(
                "host_outdated",
                "The host wants a login, which this worker (version %s of the worker service) does not"
                " have any more. The gateway is the older one: update it",
                WORKER_SERVICE_VERSION,
            )
        if isinstance(error, ssl.SSLCertVerificationError):
            return self._explained(
                "host_certificate_refused",
                "This worker does not accept the certificate of the host: %s. The worker checks it with"
                " KHAI_HOST_CA_FILE and KHAI_HOST_CERTIFICATE_NAME of its setup",
                error.verify_message.rstrip("."),
            )
        if encrypted and isinstance(error, (ssl.SSLError, ConnectionResetError)):
            return self._explained(
                "host_tls_failed",
                "The host opened no encrypted channel, and this worker was set up to want one. Give"
                " the gateway KHAI_WORKER_LISTENER_CERTIFICATE, or set this worker up again with"
                " KHAI_HOST_TLS=false",
            )
        if not encrypted and isinstance(error, InvalidMessage):
            return self._explained(
                "host_answer_invalid",
                "The host gave no WebSocket answer. If its channel is encrypted, set this worker up again"
                " with KHAI_HOST_TLS=true",
            )
        if isinstance(error, WebSocketException):
            return ConnectionError("Worker WebSocket could not connect")
        return error

    def _version_refused(self, required: Any) -> ProviderError:
        """The host has another version of the worker service: what the worker's admin has to do."""
        known = type(required) is str and re.fullmatch(r"[A-Za-z0-9.+_-]{1,32}", required) is not None
        if known and not is_newer(required):
            advice = "The gateway is the older one: update the gateway"
        else:
            advice = (
                "Upgrade it: update the checkout on this machine, and run"
                " khai/integrations/compute/scripts/setup_worker.sh again"
            )
        return self._explained(
            "worker_outdated",
            "The host does not use this worker: it has version %s of the worker service, and the host needs"
            " %s. %s. This worker keeps trying, and goes on watching the containers that it has",
            WORKER_SERVICE_VERSION,
            required if known else "another one",
            advice,
        )

    def _explained(self, code: str, text: str, *arguments: Any) -> ProviderError:
        """The error for a connection that the worker's admin has to do something about. The log says what,
        once and not at each attempt."""
        failure = (code, True)
        if failure != self._registration_failure:
            _LOGGER.warning(text, *arguments)
        self._registration_failure = failure
        return ProviderError(code, "This worker cannot connect to its host", retryable=True)

    async def _serve(
        self,
        channel: WorkerChannel,
        *,
        lease_timeout_seconds: float | None = None,
        registered: bool = False,
    ) -> None:
        """Serve one connection with parallel Rx and Tx tasks until a task ends.

        Heartbeats and host-contact persistence run beside Rx and Tx. When one task ends, the
        others are cancelled, and messages still queued are dropped with the connection.
        """
        uplink = _Uplink(channel, self.max_inflight_requests + _SEND_QUEUE_HEADROOM)
        pong = asyncio.Event()
        heartbeat = [0]
        heartbeat_sent = [0.0]
        contacts: asyncio.Queue[float] = asyncio.Queue(maxsize=_MAX_PENDING_CONTACTS)

        def observe_contact() -> None:
            try:
                contacts.put_nowait(self.contact_clock())
            except asyncio.QueueFull:
                raise ProviderError(
                    "worker_contact_backlog",
                    "Host contact persistence could not keep up with observations",
                ) from None

        if registered:
            observe_contact()
        lease = lease_timeout_seconds or self.expected_host_timeout_seconds

        async def persist_contact() -> None:
            # Preserve receipt times and their order: coalescing can invent a
            # contact gap when persistence is slow. A bounded queue closes the
            # connection on overload instead of creating fresh contact evidence.
            while channel.active:
                observed_at = await contacts.get()
                try:
                    await self._contact(observed_at)
                except ProviderError as error:
                    if error.code != "worker_safeguard_retryable" or not error.info.retryable:
                        raise
                    # A committed stop is retried by the independent watchdog;
                    # later validated acknowledgements retry contact persistence.

        def acknowledge_heartbeat(message: RpcMessage) -> None:
            # Any mismatch closes the connection; run() logs it with this code.
            if pong.is_set() or not _is_heartbeat_ack(message, heartbeat[0]):
                raise ValidationError("invalid_host_heartbeat", "Host heartbeat does not match")
            self._healthy_connection = True
            collector = self.telemetry_store.health() if self.telemetry_store is not None else {}
            self.telemetry.record(
                "worker.heartbeat",
                component="worker_connection",
                category="worker",
                outcome="acknowledged",
                measurements={
                    "duration_ms": (time.monotonic() - heartbeat_sent[0]) * 1000,
                    "collector_rejected_events": collector.get("rejected_events"),
                    "collector_write_failures": collector.get("write_failures"),
                    "collector_pending_events": collector.get("pending_events"),
                },
                attributes={
                    "worker_id": self.registration.worker_id,
                    "target_id": self.registration.target_id,
                },
            )
            pong.set()
            observe_contact()

        async def receive() -> None:
            while channel.active:
                message = await self._read_message(uplink)
                if message.method is None:
                    if isinstance(message.id, str) and message.id.startswith("telemetry:"):
                        self._settle_telemetry(message)
                    elif message.id in self._host_waiters:
                        self._settle_host_reply(message)
                    else:
                        acknowledge_heartbeat(message)
                elif message.id is None:
                    _LOGGER.debug("Ignored a host notification; it needs no reply")
                else:
                    request = self._validated_request(uplink, message)
                    if request is not None:
                        await self._admit(uplink, request)

        async def heartbeats() -> None:
            while channel.active:
                heartbeat[0] += 1
                heartbeat_sent[0] = time.monotonic()
                pong.clear()
                uplink.send(
                    rpc_request(
                        "worker.heartbeat", {"heartbeat_id": heartbeat[0]}, f"heartbeat:{heartbeat[0]}"
                    )
                )
                await asyncio.wait_for(pong.wait(), lease)
                await asyncio.sleep(self.heartbeat_interval_seconds)

        # This is the main loop after a connection is open successfully, receiving messages
        tasks = [
            asyncio.create_task(receive()),
            asyncio.create_task(uplink.transmit()),
            asyncio.create_task(heartbeats()),
            asyncio.create_task(persist_contact()),
        ]
        if registered:
            self._uplink = uplink
            self._serving.set()
            if self.telemetry_store is not None:
                tasks.append(
                    asyncio.create_task(
                        relay(
                            self.telemetry_store,
                            self.registration,
                            delivery_consumer(self.host, self.port, self.registration.worker_id),
                            self._exchange_telemetry,
                        )
                    )
                )
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                await task
        finally:
            uplink.close()
            if registered:
                self._end_serving()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _read_message(self, uplink: _Uplink) -> RpcMessage:
        """Read one frame, answering a malformed one before the connection closes."""
        try:
            return await uplink.channel.read()
        except RpcProtocolError as error:
            uplink.send(rpc_error(None, error.rpc_code, error.info.message))
            await uplink.flush(self.connect_timeout_seconds)
            raise

    def _validated_request(self, uplink: _Uplink, message: RpcMessage) -> WorkerRequest | None:
        """Return the host's command, or answer why it is refused and return None.

        A refused command leaves the connection open for the host's next message.
        """
        if message.method not in _WORKER_METHODS:
            _LOGGER.warning("Refused a host message with unknown method %.64r", message.method)
            uplink.send(rpc_error(message.id, -32601, "Method not found"))
            return None
        try:
            request = WorkerRequest.from_dict(message.value.get("params"))
            if message.id != request.request_id or message.method != "worker." + request.action.value:
                raise ValidationError("worker_request_mismatch", "RPC and payload identities differ")
            _require_request_binding(request, self.registration.scope, self.registration.target_id)
        except KhaiError as error:
            _LOGGER.warning(
                "Refused an invalid %s command from the host (error=%s)", message.method, error.code
            )
            uplink.send(rpc_error(message.id, -32602, "Invalid worker command parameters"))
            return None
        return request

    async def _admit(self, uplink: _Uplink, request: WorkerRequest) -> None:
        """Dispatch a valid command unless it repeats a running one or capacity is full."""
        action = request.action.value
        if request.request_id in self._commands:
            _LOGGER.warning(
                "Refused host request %r (%s): the same request is still running",
                request.request_id,
                action,
            )
            await self._reject(uplink, request, "worker_request_pending")
        elif len(self._commands) >= self.max_inflight_requests:
            _LOGGER.warning(
                "Refused host request %r (%s): the limit of %d in-flight requests is reached",
                request.request_id,
                action,
                self.max_inflight_requests,
            )
            await self._reject(uplink, request, "worker_request_limit", admission=True)
        else:
            _LOGGER.debug("Dispatching host request %r (%s)", request.request_id, action)
            task = asyncio.create_task(self._dispatch(request, uplink))
            self._commands[request.request_id] = task
            task.add_done_callback(lambda done, key=request.request_id: self._finished(key, done))

    async def _reject(
        self, uplink: _Uplink, request: WorkerRequest, code: str, *, admission: bool = False
    ) -> None:
        details = {}
        if admission and code == "worker_request_limit":
            details["request_admission"] = "not_dispatched"
        error = ProviderError(
            code, "Worker request could not be dispatched", details=details, retryable=True
        ).info
        reply = WorkerReply(request_id=request.request_id, action=request.action, error=error)
        if admission and self._reject_admission is not None:
            reply = await self._reject_admission(request, error)
            if (
                not isinstance(reply, WorkerReply)
                or reply.request_id != request.request_id
                or reply.action != request.action
            ):
                raise ProviderError("worker_reply_mismatch", "Rejection returned an invalid reply")
        self._send_reply(uplink, reply)

    @staticmethod
    def _send_reply(uplink: _Uplink, reply: WorkerReply) -> None:
        """Queue ``reply``, or, when it exceeds the frame limit, a ``worker_reply_too_large`` error."""
        try:
            uplink.send(rpc_result(reply.request_id, reply.to_dict()))
        except ValidationError as error:
            if error.code != "worker_frame_too_large":
                raise
            too_large = WorkerReply(
                request_id=reply.request_id,
                action=reply.action,
                error=ProviderError(
                    "worker_reply_too_large", "Worker reply exceeds channel byte limit"
                ).info,
            )
            uplink.send(rpc_result(reply.request_id, too_large.to_dict()))

    def _finished(self, request_id: str, task: asyncio.Task) -> None:
        if self._commands.get(request_id) is task:
            self._commands.pop(request_id)
        if not task.cancelled():
            task.exception()

    async def _dispatch(self, request: WorkerRequest, uplink: _Uplink) -> None:
        started = time.monotonic()
        try:
            reply = await self.dispatch(request)
            if (
                not isinstance(reply, WorkerReply)
                or reply.request_id != request.request_id
                or reply.action != request.action
            ):
                raise ProviderError("worker_reply_mismatch", "Worker dispatch returned an invalid reply")
        except KhaiError as error:
            reply = WorkerReply(request_id=request.request_id, action=request.action, error=error.info)
        except Exception:
            reply = WorkerReply(
                request_id=request.request_id,
                action=request.action,
                error=ProviderError("worker_internal_error", "Worker command could not complete").info,
            )
        elapsed = time.monotonic() - started
        if elapsed > _SLOW_COMMAND_SECONDS:
            # The host may have stopped waiting for this reply; this says where the time went.
            _LOGGER.warning(
                "Host request %r (%s) took %.1f s%s",
                request.request_id,
                request.action.value,
                elapsed,
                f" and failed ({reply.error.code})" if reply.error is not None else "",
            )
        # A reply goes back only on the connection its command arrived on.
        if uplink.open:
            try:
                self._send_reply(uplink, reply)
            except (KhaiError, ConnectionError):
                uplink.abort()
