# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The worker side of the worker connections: the send uplink and ``WorkerConnection``,
which initiates the WebSocket RPC to the host and reconnects without replaying operations.

Limits and the optional ``websockets`` library are read through the ``connections`` module so
its documented tunables stay patchable in one place."""


import asyncio
import ipaddress
import logging
import re
import time
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.contracts.workers import WorkerReply, WorkerRequest
from khai.core.errors import (
    ConflictError,
    ErrorInfo,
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
from khai.integrations.compute.telemetry_delivery import delivery_consumer, relay
from khai.integrations.compute.transport import (
    MAX_FRAME_BYTES,
    RequestNotSentError,
    reconnect_delay,
    validate_timeout,
)

if TYPE_CHECKING:
    from khai.integrations.telemetry.store import SQLiteTelemetryStore
from khai.integrations.compute import connection_common
from khai.integrations.compute.connection_common import (
    _HOST_REQUESTS,
    _WORKER_METHODS,
    CREDENTIAL_METHOD,
    DEFAULT_CREDENTIAL_WAIT_SECONDS,
    DEFAULT_OBJECT_URL_WAIT_SECONDS,
    OBJECT_URL_METHOD,
    _address,
    _credential_unavailable,
    _failure_reason,
    _is_heartbeat_ack,
    _limit,
    _object_url_unavailable,
    _port,
    _require_request_binding,
)

_LOGGER = logging.getLogger(__name__)
_SLOW_COMMAND_SECONDS = 10.0  # a worker logs each host command that took longer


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


# --- WorkerConnection: register, serve and reconnect to the host ---
class WorkerConnection:
    """Initiate persistent WebSocket RPC and reconnect without replaying operations.

    A connection first registers with one request and its reply. Then an Rx task reads and
    routes every host message, while a Tx task, the channel's only writer, sends what the other
    tasks queue: command replies and refusals, heartbeats, object URL and credential requests.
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
        max_inflight_requests: int = connection_common._MAX_PENDING_REQUESTS,
        telemetry_store: "SQLiteTelemetryStore | None" = None,
    ) -> None:
        _address(host)
        _port(port)
        if not isinstance(registration, WorkerRegistration) or not callable(dispatch):
            raise ValidationError("invalid_worker_connection", "Registration and dispatch are required")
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

    # --- asks the worker may send its host ---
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

    # --- one host-bound request and its bounded waits ---
    async def _ask_host(
        self,
        method: str,
        request: ObjectUrlRequest | CredentialRequest,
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

    async def _host_attempt(self, method: str, request: ObjectUrlRequest | CredentialRequest) -> Any:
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

    # --- replies to worker-asked methods ---
    def _settle_host_reply(self, message: RpcMessage) -> None:
        """Deliver the host's answer to its waiting object URL or credential request; a malformed one
        closes the channel."""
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

    # --- graceful close: serving stops before the queue drains ---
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

    # --- the connect-and-serve loop with backoff ---
    async def run(self, stop: asyncio.Event) -> None:
        """Retry with capped backoff until stopped; the service watchdog owns safety deadlines."""
        if not isinstance(stop, asyncio.Event):
            raise ValidationError("invalid_worker_stop", "An explicit stop event is required")
        if self._running:
            raise ConflictError("worker_connection_running", "Worker connection is already running")
        connection_common._library()  # Fail missing optional dependencies rather than retrying forever.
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
                    or now - last_failure_logged >= connection_common._CONNECT_FAILURE_LOG_INTERVAL_SECONDS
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
        connect, _ = connection_common._library()
        from websockets.exceptions import WebSocketException  # optional: compute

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
            try:
                websocket = await connect(
                    f"ws://{host}:{self.port}",
                    proxy=None,
                    open_timeout=self.connect_timeout_seconds,
                    close_timeout=self.connect_timeout_seconds,
                    ping_interval=self.heartbeat_interval_seconds,
                    ping_timeout=self.expected_host_timeout_seconds,
                    max_size=MAX_FRAME_BYTES,
                    max_queue=16,
                    compression=None,
                )
            except WebSocketException:
                raise ConnectionError("Worker WebSocket could not connect") from None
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

    # --- one connection: heartbeats, contacts, telemetry relay, dispatch ---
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
        uplink = _Uplink(channel, self.max_inflight_requests + connection_common._SEND_QUEUE_HEADROOM)
        pong = asyncio.Event()
        heartbeat = [0]
        heartbeat_sent = [0.0]
        contacts: asyncio.Queue[float] = asyncio.Queue(maxsize=connection_common._MAX_PENDING_CONTACTS)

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

    # --- incoming host calls ---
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

    # --- running one admitted request ---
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
