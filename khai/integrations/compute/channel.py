# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded JSON-RPC 2.0 messages over a library-owned WebSocket connection.

The wire protocol accepts single requests and responses. Batch requests are not
supported. Notifications never execute compute commands: operations require an
id and a correlated response so delivery can be reconciled.
"""

import asyncio
import json
from dataclasses import dataclass
from typing import Any

from khai.core.errors import ValidationError
from khai.integrations.compute.transport import MAX_FRAME_BYTES, RequestNotSentError, validate_timeout


@dataclass(frozen=True)
class RpcMessage:
    """A validated single JSON-RPC message; payload schemas are validated separately."""

    value: dict

    @property
    def id(self) -> str | int | None:
        return self.value.get("id")

    @property
    def method(self) -> str | None:
        return self.value.get("method")


class RpcProtocolError(ValidationError):
    """Safe JSON-RPC parse/structure failure, without retaining raw input."""

    def __init__(self, rpc_code: int, message: str) -> None:
        super().__init__("invalid_worker_rpc", message)
        self.rpc_code = rpc_code


def rpc_request(method: str, params: dict, request_id: str | int) -> RpcMessage:
    """Create a correlated request; IDs are scoped to this connection attempt."""
    return RpcMessage({"jsonrpc": "2.0", "method": method, "params": params, "id": request_id})


def rpc_result(request_id: str | int, result: dict) -> RpcMessage:
    """Create a successful protocol response containing a typed domain result."""
    return RpcMessage({"jsonrpc": "2.0", "id": request_id, "result": result})


def rpc_error(
    request_id: str | int | None, code: int, message: str, *, data: dict | None = None
) -> RpcMessage:
    """Create a safe protocol error; domain failures remain typed WorkerReply results."""
    error = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    return RpcMessage({"jsonrpc": "2.0", "id": request_id, "error": error})


def _object(items: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("Duplicate key")
        result[key] = value
    return result


def _constant(_: str) -> None:
    raise ValueError("Non-finite JSON")


def _validate(value: Any) -> RpcMessage:
    if type(value) is not dict or value.get("jsonrpc") != "2.0":
        raise RpcProtocolError(-32600, "Expected a JSON-RPC 2.0 object")
    if (
        "id" in value
        and value["id"] is not None
        and (
            type(value["id"]) not in (str, int)
            or (type(value["id"]) is str and (not value["id"] or len(value["id"]) > 256))
        )
    ):
        raise RpcProtocolError(-32600, "Invalid JSON-RPC correlation identity")
    if "method" in value:
        if (
            set(value) - {"jsonrpc", "method", "params", "id"}
            or ("id" in value and value["id"] is None)
            or type(value["method"]) is not str
            or not value["method"]
            or len(value["method"]) > 128
            or ("params" in value and type(value["params"]) not in (dict, list))
        ):
            raise RpcProtocolError(-32600, "Invalid JSON-RPC request")
    else:
        if (
            "id" not in value
            or ("result" in value) == ("error" in value)
            or set(value) - {"jsonrpc", "id", "result", "error"}
        ):
            raise RpcProtocolError(-32600, "Invalid JSON-RPC response")
        if "error" in value:
            error = value["error"]
            if (
                type(error) is not dict
                or set(error) - {"code", "message", "data"}
                or type(error.get("code")) is not int
                or type(error.get("message")) is not str
            ):
                raise RpcProtocolError(-32600, "Invalid JSON-RPC error")
    return RpcMessage(value)


def encode_message(message: RpcMessage) -> str:
    """Validate and bound an outgoing text message before channel admission."""
    _validate(message.value)
    try:
        payload = json.dumps(message.value, separators=(",", ":"), allow_nan=False)
        size = len(payload.encode("utf-8"))
    except (TypeError, ValueError, RecursionError):
        raise RpcProtocolError(-32600, "Invalid JSON-RPC payload") from None
    if size > MAX_FRAME_BYTES:
        raise ValidationError("worker_frame_too_large", "Worker message exceeds the byte limit")
    return payload


def decode_message(payload: str | bytes) -> RpcMessage:
    """Reject binary, malformed, duplicate-key, non-finite and oversized messages."""
    if type(payload) is not str:
        raise RpcProtocolError(-32700, "Worker protocol requires JSON text messages")
    try:
        length = len(payload.encode("utf-8"))
    except UnicodeError:
        raise RpcProtocolError(-32700, "Invalid JSON text") from None
    if not 0 < length <= MAX_FRAME_BYTES:
        raise RpcProtocolError(-32600, "Worker message length is invalid")
    malformed = False
    try:
        value = json.loads(payload, object_pairs_hook=_object, parse_constant=_constant)
    except (ValueError, RecursionError):
        malformed = True
    if malformed:
        raise RpcProtocolError(-32700, "Invalid JSON text")
    return _validate(value)


class WorkerChannel:
    """One WebSocket; the library owns framing, Ping/Pong and closing handshakes."""

    def __init__(self, websocket: Any, *, timeout_seconds: float) -> None:
        validate_timeout(timeout_seconds)
        self.websocket = websocket
        self.timeout_seconds = timeout_seconds
        self.active = True
        self._write_lock = asyncio.Lock()

    async def read(self) -> RpcMessage:
        from websockets.exceptions import ConnectionClosed  # optional: compute

        try:
            payload = await self.websocket.recv()
        except ConnectionClosed:
            raise ConnectionError("Worker WebSocket closed") from None
        return decode_message(payload)

    async def send(self, message: RpcMessage, *, queued: asyncio.Event | None = None) -> None:
        payload = encode_message(message)
        await asyncio.wait_for(self._write(payload, queued), self.timeout_seconds)

    async def _write(self, payload: str, queued: asyncio.Event | None) -> None:
        async with self._write_lock:
            if not self.active:
                raise RequestNotSentError(
                    "worker_disconnected", "Worker connection is unavailable", retryable=True
                )
            # A send interrupted after entering the library is conservatively
            # ambiguous. It never authorizes replay of the operation.
            if queued is not None:
                queued.set()
            from websockets.exceptions import ConnectionClosed  # optional: compute

            try:
                await self.websocket.send(payload)
            except ConnectionClosed:
                raise ConnectionError("Worker WebSocket closed") from None

    def abort(self) -> None:
        """Abort a broken connection without interpreting it as execution cancellation."""
        self.active = False
        self.websocket.transport.abort()

    async def close(self, *, code: int = 1000) -> None:
        """Complete the library close handshake, aborting only if it cannot settle."""
        self.active = False
        try:
            await asyncio.wait_for(self.websocket.close(code=code), self.timeout_seconds)
        except (OSError, ConnectionError, asyncio.TimeoutError):
            self.websocket.transport.abort()
