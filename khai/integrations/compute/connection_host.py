# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The host side of the worker connections: the accepted worker sockets and the
``HostWorkerListener`` that registers workers and answers their calls.

Limits and the optional ``websockets`` library are read through the ``connections`` module so
its documented tunables stay patchable in one place."""


import asyncio
import ipaddress
import logging
import os
import socket
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.contracts.workers import WorkerAction, WorkerReply, WorkerRequest
from khai.core.errors import (
    CapabilityError,
    ConflictError,
    KhaiError,
    ProviderError,
    ValidationError,
)
from khai.core.telemetry import TelemetryRecorder
from khai.integrations.compute.channel import (
    RpcMessage,
    RpcProtocolError,
    WorkerChannel,
    encode_message,
    rpc_error,
    rpc_request,
    rpc_result,
)
from khai.integrations.compute.object_url_messages import (
    CredentialReply,
    CredentialRequest,
    ObjectUrlReply,
    ObjectUrlRequest,
)
from khai.integrations.compute.telemetry_delivery import METHOD as TELEMETRY_METHOD
from khai.integrations.compute.telemetry_delivery import accept_batch
from khai.integrations.compute.transport import (
    MAX_FRAME_BYTES,
    RequestNotSentCancelled,
    RequestNotSentError,
    validate_timeout,
)

if TYPE_CHECKING:
    from khai.integrations.compute.object_urls import ObjectUrlSigner
    from khai.integrations.telemetry.store import SQLiteTelemetryStore
from khai.integrations.compute import connection_common
from khai.integrations.compute.connection_common import (
    _CREDENTIAL_NAME,
    CREDENTIAL_METHOD,
    OBJECT_URL_METHOD,
    WorkerBinding,
    _address,
    _limit,
    _port,
    _require_request_binding,
    _settle_resource_task,
    _text,
    _unavailable,
)

_LOGGER = logging.getLogger(__name__)
# A command the host stopped waiting for less than this long ago may still be running on the worker:
# the host sends no new command meanwhile (``worker_busy``), so a slow worker drains its queue instead
# of getting more copies. An older one no longer holds commands back, so a hung command cannot block
# the worker for good.
_BUSY_ABANDONED_SECONDS = 300.0
_HOST_SLOW_CALL_SECONDS = 5.0  # the gateway logs each worker command that took longer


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
        self.telemetry_answers: set[asyncio.Task] = set()

    def abandon(self, request: WorkerRequest, future: asyncio.Future) -> None:
        self.pending.pop(request.request_id, None)
        if not future.done():
            self.abandoned[request.request_id] = _Abandoned(request.action, time.monotonic())
            future.cancel()
            if len(self.abandoned) >= connection_common._MAX_PENDING_REQUESTS:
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
        self, listener: "HostWorkerListener", worker_id: str, binding: WorkerBinding | None
    ) -> None:
        self.listener, self.worker_id, self.binding = listener, worker_id, binding

    async def call(self, request: WorkerRequest) -> WorkerReply:
        if self.binding is not None:
            try:
                _require_request_binding(request, self.binding.scope, self.binding.target_id)
            except ValidationError as error:
                raise RequestNotSentError(error.code, error.info.message) from None
        return await self.listener._call(self.worker_id, request)


# --- HostWorkerListener: accept workers and answer their calls ---
class HostWorkerListener:
    """Listen on an explicit INET endpoint and route registered worker identities.

    ``workers`` is an optional allowlist. When supplied, only those worker/scope/target
    identities may register, and each request must belong to the addressed worker's binding.
    When omitted the listener uses open enrollment: any well-formed registration is accepted
    and a registered worker is handed whatever request names it, without comparing scope or
    target. Neither mode authenticates peers.

    ``bind_host`` may be a wildcard address (``0.0.0.0`` or ``::``) to accept connections
    on every interface. Workers still need one explicit reachable address, so
    ``advertise_host`` names it; it defaults to ``bind_host`` and is unset for a wildcard bind.

    ``object_urls`` signs the object URLs workers ask for while running Jobs' transfers. Without
    it, every such request is refused with ``object_urls_unsupported``.

    ``credentials`` names the host environment variables whose values workers may ask for when
    they start a Job's operation (``ContainerSpec.credentials``), for instance the gateway's LLM API
    key. Each value is read from this process's environment when a worker asks; any other name is
    refused with ``credential_not_served``. Like object URLs, a value goes to any registered worker
    for a Job of its own scope and target: the Job's declaration is not checked.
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
        self._registration_changed = asyncio.Event()
        self._connections: dict[str, _HostConnection] = {}
        self._handlers: set[asyncio.Task] = set()
        self._registering: set[asyncio.Task] = set()
        self._server: Any = None
        self._bound_port: int | None = None
        self._closing = False
        self._lifecycle = asyncio.Lock()

    @property

    # --- the listener and its registered workers ---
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

    def _notify_registration_change(self) -> None:
        changed, self._registration_changed = self._registration_changed, asyncio.Event()
        changed.set()

    def transport(self, worker_id: str) -> _RegisteredTransport:
        self._require_worker(worker_id)
        return _RegisteredTransport(self, worker_id, self._bindings.get(worker_id))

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
        if timeout_seconds is not None:
            validate_timeout(timeout_seconds)

        async def wait() -> WorkerRegistration:
            while not self._closing:
                for connection in self._connections.values():
                    if connection.ready and connection.channel.active:
                        return connection.registration
                await self._registration_changed.wait()
            raise _unavailable()

        try:
            return await asyncio.wait_for(wait(), timeout_seconds)
        except asyncio.TimeoutError:
            raise _unavailable() from None

    # --- listening and accepting ---
    async def start(self) -> None:
        """Start a plaintext WebSocket listener; composition chooses the trusted interface."""
        async with self._lifecycle:
            if self._server is not None or self._closing:
                raise ConflictError("worker_listener_started", "Listener cannot be started twice")
            _, serve = connection_common._library()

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

    # --- one connection: register, serve, unregister ---
    async def _handshake(self, channel: WorkerChannel) -> _HostConnection:
        message = await channel.read()
        if message.method != "worker.register" or message.id is None:
            raise RpcProtocolError(-32600, "Register before sending worker traffic")
        try:
            registration = WorkerRegistration.from_dict(message.value.get("params"))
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
            if len(self._connections) >= self.max_connections:
                raise ProviderError(
                    "worker_connection_limit", "Registered worker limit reached", retryable=True
                )
        except KhaiError as error:
            await channel.send(
                rpc_error(
                    message.id,
                    -32001 if error.info.retryable else -32602,
                    "Worker registration was rejected",
                    data={"code": error.code, "retryable": error.info.retryable},
                )
            )
            raise
        connection = _HostConnection(registration, channel)
        self._connections[registration.worker_id] = connection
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
                connection = await asyncio.wait_for(
                    self._handshake(channel), self.registration_timeout_seconds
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
                for answer in (*connection.object_url_answers, *connection.credential_answers):
                    answer.cancel()
                await asyncio.gather(
                    *connection.object_url_answers, *connection.credential_answers, return_exceptions=True
                )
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

    # --- worker-asked methods ---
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

    # --- object URLs the worker asks signed ---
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
            if len(connection.object_url_answers) > connection_common._MAX_PENDING_OBJECT_URLS:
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

    async def _object_url(
        self, registration: WorkerRegistration, request: ObjectUrlRequest
    ) -> ObjectUrlReply:
        """Sign the requested URL for this worker's own Job, or reply with the refusal."""
        try:
            if self.object_urls is None:
                raise CapabilityError("object_urls_unsupported", "This host does not sign object URLs")
            key = request.job.key
            if key.scope != registration.scope or key.target_id != registration.target_id:
                raise ValidationError(
                    "worker_binding_mismatch", "Request does not belong to this worker"
                )
            return await self.object_urls.resolve(registration, request)
        except KhaiError as error:
            return ObjectUrlReply(request_id=request.request_id, error=error.info)

    # --- credentials the worker asks resolved ---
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
            if len(connection.credential_answers) > connection_common._MAX_PENDING_CREDENTIALS:
                busy = ProviderError(
                    "credential_busy", "Too many credential requests are pending", retryable=True
                )
                reply = CredentialReply(request_id=request.request_id, error=busy.info)
            else:
                reply = self._credential(connection.registration, request)
            response = rpc_result(message.id, reply.to_dict())
        try:
            await connection.channel.send(response)
        except (KhaiError, OSError, ConnectionError, asyncio.TimeoutError):
            # The connection is closing; the worker asks again on its next one.
            pass

    def _credential(self, registration: WorkerRegistration, request: CredentialRequest) -> CredentialReply:
        """The value of a credential this host gives out, for this worker's own Job, read from this
        process's environment now; or the refusal. Only names and codes are logged."""
        try:
            key = request.job.key
            if key.scope != registration.scope or key.target_id != registration.target_id:
                raise ValidationError("worker_binding_mismatch", "Request does not belong to this worker")
            if request.name not in self.credentials:
                raise CapabilityError(
                    "credential_not_served", f"This host gives workers no credential {request.name}"
                )
            value = os.environ.get(request.name, "")
            if not value:
                raise ProviderError("credential_unset", f"{request.name} is not set on the host")
            reply = CredentialReply(request_id=request.request_id, value=value)
        except KhaiError as error:
            _LOGGER.info(
                "Refused credential %s to worker %s (error=%s)",
                request.name,
                registration.worker_id,
                error.code,
            )
            return CredentialReply(request_id=request.request_id, error=error.info)
        execution = key.execution
        _LOGGER.info(
            "Gave credential %s to worker %s for Job %s/%s/%s/%s",
            request.name,
            registration.worker_id,
            execution.plan_id,
            execution.project_id,
            execution.run_id,
            execution.job_id,
        )
        return reply

    # --- host-initiated calls to a worker ---
    async def _call(self, worker_id: str, request: WorkerRequest) -> WorkerReply:
        # Log each worker command that took long or failed, as the gateway saw it.
        started = time.monotonic()
        outcome = "cancelled"
        try:
            reply = await self._call_once(worker_id, request)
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

    async def _call_once(self, worker_id: str, request: WorkerRequest) -> WorkerReply:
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
        if len(connection.pending) + len(connection.abandoned) >= connection_common._MAX_PENDING_REQUESTS:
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

        try:
            return await asyncio.wait_for(exchange(), self.request_timeout_seconds)
        except asyncio.CancelledError:
            if queued.is_set():
                connection.abandon(request, future)
                raise
            raise RequestNotSentCancelled from None
        except asyncio.TimeoutError:
            if sent:
                # The connection stays: the worker may still be running the command.
                connection.abandon(request, future)
                raise _reply_timeout(request.action, self.request_timeout_seconds) from None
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

    # --- shutdown ---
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
