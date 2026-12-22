# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private, short-lived CPU Job streams. A stream has no host path or filesystem authority."""

import asyncio
import base64
import binascii
import hashlib
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from uuid import uuid4

from khai.core.contracts.wire import WireRecord
from khai.core.contracts.workers import require_request_id
from khai.core.errors import ProviderError, ValidationError
from khai.core.interfaces.sandbox import (
    MAX_SESSION_COMMAND_BYTES,
    MAX_SESSION_OUTPUT_BYTES,
    MAX_SNAPSHOT_BYTES,
)

METHOD = "worker.cpu_stream"
_CHUNK = 192 * 1024  # fits a 1 MiB frame even after base64 and JSON-RPC encoding
_PULL = {"command": MAX_SESSION_COMMAND_BYTES, "workspace": MAX_SNAPSHOT_BYTES, "inputs": MAX_SNAPSHOT_BYTES}
_PUSH = {"stdout", "stderr", "commit"}
_DIGEST = re.compile("[a-f0-9]{64}")


def _invalid() -> ValidationError:
    return ValidationError("invalid_cpu_stream", "Invalid or incomplete CPU stream")


def _decode(value: str) -> bytes:
    if len(value) > _CHUNK * 4 // 3:
        raise _invalid()
    try:
        return base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error):
        raise _invalid() from None


@dataclass(frozen=True, kw_only=True)
class SessionFrame(WireRecord):
    """One request for a chunk or one upload. The digest selects a unique Job ticket."""

    request_id: str
    digest: str
    stream: str
    offset: int
    data: str = field(default="", repr=False)
    checksum: str = ""

    def _validate(self) -> None:
        require_request_id(self.request_id, "invalid_cpu_stream")
        if not _DIGEST.fullmatch(self.digest) or not 0 <= self.offset < MAX_SNAPSHOT_BYTES:
            raise _invalid()
        if self.stream in _PULL:
            if self.data or self.checksum:
                raise _invalid()
        elif self.stream in _PUSH:
            if not self.data or len(self.data) > _CHUNK * 4 // 3:
                raise _invalid()
            if self.stream == "commit":
                if self.checksum and not _DIGEST.fullmatch(self.checksum):
                    raise _invalid()
            elif self.offset or self.checksum:
                raise _invalid()
        else:
            raise _invalid()


@dataclass(frozen=True, kw_only=True)
class SessionReply(WireRecord):
    """A correlated chunk or acknowledgement, never written to a Job journal."""

    request_id: str
    complete: bool
    data: str = field(default="", repr=False)

    def _validate(self) -> None:
        require_request_id(self.request_id, "invalid_cpu_stream")
        if len(self.data) > _CHUNK * 4 // 3 or (not self.complete and not self.data):
            raise _invalid()


class SessionTransfer:
    """Gateway-side bytes for one Job. Promote the candidate only after confirmed deletion."""

    def __init__(
        self, command: bytes, workspace: bytes, inputs: bytes, output: Callable[[str, bytes], None] | None,
    ) -> None:
        self._sources = {"command": command, "workspace": workspace, "inputs": inputs}
        self._offsets = dict.fromkeys(_PULL, 0)
        self._output = output
        self._counts = {"stdout": 0, "stderr": 0}
        self._candidate = bytearray()
        self._hash = hashlib.sha256()
        self._sealed = False

    def answer(self, request: SessionFrame) -> SessionReply:
        """Consume exactly one ordered chunk. Never replay a partial download or a script."""
        stream = request.stream
        if self._sealed:
            raise _invalid()
        if stream in _PULL:
            source = self._sources[stream]
            if request.offset != self._offsets[stream] or request.offset >= len(source):
                raise _invalid()
            part = source[request.offset:request.offset + _CHUNK]
            self._offsets[stream] += len(part)
            return SessionReply(
                request_id=request.request_id, data=base64.b64encode(part).decode("ascii"),
                complete=self._offsets[stream] == len(source),
            )
        if any(self._offsets[name] != len(value) for name, value in self._sources.items()):
            raise _invalid()
        part = _decode(request.data)
        if stream == "commit":
            if request.offset != len(self._candidate) or request.offset + len(part) > MAX_SNAPSHOT_BYTES:
                raise _invalid()
            self._candidate.extend(part)
            self._hash.update(part)
            if request.checksum:
                if request.checksum != self._hash.hexdigest():
                    raise _invalid()
                self._sealed = True
        else:
            if self._candidate or sum(self._counts.values()) + len(part) > MAX_SESSION_OUTPUT_BYTES:
                raise _invalid()
            self._counts[stream] += len(part)
            if self._output is not None:
                self._output(stream, part)
        return SessionReply(request_id=request.request_id, complete=True)

    def finish(self, stdout_bytes: int, stderr_bytes: int) -> bytes:
        """Require a complete snapshot and an independent terminal record for both streams."""
        if not self._sealed or self._counts != {"stdout": stdout_bytes, "stderr": stderr_bytes}:
            raise ProviderError("cpu_execution_unknown", "Incomplete CPU workspace result. Do not retry.")
        return bytes(self._candidate)


async def transfer(
    ask: Callable[[SessionFrame], Awaitable[SessionReply]], digest: str, stream: str, data: bytes,
) -> bytes:
    """Send or receive one bounded stream, with one in-flight frame and no automatic retries."""
    if stream in _PULL:
        if data:
            raise _invalid()
        received = bytearray()
        while len(received) < _PULL[stream]:
            reply = await ask(SessionFrame(
                request_id=uuid4().hex, digest=digest, stream=stream, offset=len(received),
            ))
            part = _decode(reply.data)
            if not part or len(received) + len(part) > _PULL[stream]:
                raise _invalid()
            received.extend(part)
            if reply.complete:
                return bytes(received)
            if len(part) != _CHUNK:
                raise _invalid()
        raise _invalid()
    maximum = MAX_SNAPSHOT_BYTES if stream == "commit" else MAX_SESSION_OUTPUT_BYTES
    if stream not in _PUSH or len(data) > maximum:
        raise _invalid()
    if stream == "commit" and not data:
        raise _invalid()
    for offset in range(0, len(data), _CHUNK):
        part = data[offset:offset + _CHUNK]
        final = stream == "commit" and offset + len(part) == len(data)
        reply = await ask(SessionFrame(
            request_id=uuid4().hex, digest=digest, stream=stream,
            offset=offset if stream == "commit" else 0, data=base64.b64encode(part).decode("ascii"),
            checksum=hashlib.sha256(data).hexdigest() if final else "",
        ))
        if not reply.complete or reply.data:
            raise _invalid()
    return b""


def worker_exchange(
    ask: Callable[[SessionFrame], Awaitable[SessionReply]],
) -> Callable[[str, str, bytes], bytes]:
    """Bind the blocking SDK stream thread to the service's asyncio loop."""

    loop = asyncio.get_running_loop()

    def exchange(digest: str, stream: str, data: bytes) -> bytes:
        future = asyncio.run_coroutine_threadsafe(transfer(ask, digest, stream, data), loop)
        try:
            return future.result(timeout=30)
        finally:
            future.cancel()

    return exchange
