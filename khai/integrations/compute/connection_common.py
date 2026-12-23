# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Shared limits, validators and request helpers for the worker connections.

The host and worker halves (``connection_host`` and ``connection_worker``) import these
names; ``connections`` re-exports them so every caller keeps its established module path.
"""
import asyncio
import errno
import ipaddress
import logging
import re
from dataclasses import dataclass

from khai.core.contracts.scope import AccessScope
from khai.core.contracts.workers import WorkerAction, WorkerRequest
from khai.core.errors import (
    KhaiError,
    ProviderError,
    ValidationError,
)
from khai.integrations.compute.channel import (
    RpcMessage,
)
from khai.integrations.compute.object_url_messages import (
    CredentialReply,
    ObjectUrlReply,
)

_LOGGER = logging.getLogger(__name__)
OBJECT_URL_METHOD = "worker.resolve_object_url"
CREDENTIAL_METHOD = "worker.resolve_credential"
DEFAULT_OBJECT_URL_WAIT_SECONDS = 120.0
DEFAULT_CREDENTIAL_WAIT_SECONDS = 120.0
_MAX_PENDING_REQUESTS = 64
_MAX_PENDING_OBJECT_URLS = 16
_MAX_PENDING_CREDENTIALS = 16
_MAX_PENDING_CONTACTS = 64
# Room in a worker's send queue beyond one reply per in-flight command: heartbeats,
# refusals, object URL and credential requests.
_SEND_QUEUE_HEADROOM = 64
_CREDENTIAL_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# Repeated failures to reach the host are logged at most this often.
_CONNECT_FAILURE_LOG_INTERVAL_SECONDS = 60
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


def _failure_reason(error: BaseException) -> str:
    """Name a connection failure by a code only; messages can carry peer-supplied text."""
    if isinstance(error, KhaiError):
        return error.code
    if isinstance(error, (asyncio.TimeoutError, TimeoutError)):
        return "timeout"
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
            _LOGGER.debug("Drained a failed task while its waiter was cancelled", exc_info=True)
            break
    return cancelled


def _library():
    try:
        from websockets.asyncio.client import connect  # optional: compute
        from websockets.asyncio.server import serve  # optional: compute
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


# What a worker asks its host on its own initiative, by JSON-RPC method: the reply's type, the
# error code prefix of a rejected or mismatched reply, and the request's name in messages.
_HOST_REQUESTS = {
    OBJECT_URL_METHOD: (ObjectUrlReply, "object_url", "object URL"),
    CREDENTIAL_METHOD: (CredentialReply, "credential", "credential"),
}


def _require_request_binding(request: WorkerRequest, scope: AccessScope, target_id: str) -> None:
    if not isinstance(request, WorkerRequest):
        raise ValidationError("invalid_worker_request", "Expected a WorkerRequest")
    key = request.key or request.project_key
    for item in (request.spec, request.handle, request.project_spec, request.project_handle):
        if item is not None:
            key = item.key
    if key is None or key.scope != scope or key.target_id != target_id:
        raise ValidationError("worker_binding_mismatch", "Request does not belong to this worker")


@dataclass(frozen=True, kw_only=True)
class WorkerBinding:
    """Configured trusted-network identity; this is routing, not authentication."""

    worker_id: str
    scope: AccessScope
    target_id: str

    def __post_init__(self) -> None:
        _text(self.worker_id)
        _text(self.target_id)
        if not isinstance(self.scope, AccessScope):
            raise ValidationError("invalid_worker_binding", "A validated AccessScope is required")
