# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One-use, ordered target Job streams over the registered worker's WebSocket channel.

A nonce-bound digest keeps the command out of Project and Job journals. Each file is named in the
approved manifest, addressed by ordinal on the wire, and verified before it can be used.
The gateway stages outputs privately until both the transfer and Project close succeed.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import re
import secrets
import stat
from collections.abc import Awaitable, Callable
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from khai.core.contracts.compute_projects import ProjectHandle, project_handle
from khai.core.contracts.jobs import JobHandle, job_handle
from khai.core.contracts.targets import MAX_FILE_BYTES, MAX_FILES
from khai.core.contracts.wire import WireRecord
from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.contracts.workers import WorkerRequest, require_request_id
from khai.core.errors import KhaiError, ProviderError, ValidationError
from khai.integrations.sandbox.target_transport import _check_response
from khai.integrations.sandbox.target_worker import _HEADER, _outputs, _validate
from khai.integrations.storage.local_datasets import directory
from khai.integrations.storage.script_artifacts import _private, _regular

METHOD = "worker.target_stream"
_CHUNK = 384 * 1024  # 512 KiB encoded, comfortably inside a 1 MiB JSON-RPC frame
_HEX = re.compile("[0-9a-f]{64}")
_RESULT = {
    "schema", "job_id", "exit_code", "cleanup", "stopped", "stdout", "stderr", "truncated",
    "stdout_bytes", "stderr_bytes", "artifacts",
}
_Ask = Callable[["TargetFrame"], Awaitable["TargetReply"]]
_Cancel = Callable[[], bool] | None


def _invalid() -> ValidationError:
    return ValidationError("invalid_target_stream", "Invalid or incomplete target transfer")


def _check_cancel(cancelled: _Cancel) -> None:
    if cancelled and cancelled():
        raise ProviderError("target_stream_cancelled", "Target transfer interrupted")


def _encode(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _decode(data: str) -> bytes:
    try:
        return base64.b64decode(data, validate=True)
    except ValueError:
        raise _invalid() from None


def _pack(value: dict) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode()


def _unpack(data: bytes) -> dict:
    value = json.loads(data)
    if not isinstance(value, dict) or _pack(value) != data:
        raise _invalid()
    return value


def _command(data: bytes, digest: str) -> dict:
    if not 0 < len(data) <= _HEADER or hashlib.sha256(data).hexdigest() != digest:
        raise _invalid()
    envelope = _unpack(data)
    if set(envelope) != {"nonce", "message"} or not _HEX.fullmatch(envelope["nonce"]):
        raise _invalid()
    message = envelope["message"]
    if not isinstance(message, dict):
        raise _invalid()
    _validate(message)
    if message["device"] is not None and message["interpreter"] != "probe" and "expected_gpu" not in message:
        raise _invalid()
    return message


def _result(response: dict, message: dict) -> dict:
    _check_response(response, message)
    if (
        set(response) not in (_RESULT, _RESULT | {"error"}) or response["cleanup"] != "confirmed"
        or ("error" in response and not re.fullmatch("[a-z_]{1,64}", response["error"]))
        or any(len(response[key]) > 8400 or response[key + "_bytes"] < 0 for key in ("stdout", "stderr"))
        or any(set(item) != {"name", "size", "sha256"} for item in response["artifacts"])
    ):
        raise _invalid()
    return {key: value for key, value in response.items() if key not in ("schema", "job_id")}


@dataclass(frozen=True, kw_only=True)
class TargetFrame(WireRecord):
    """A request for the next command/input chunk or an upload of a result/artifact chunk."""

    request_id: str
    digest: str
    stream: str
    offset: int = 0
    index: int = 0
    data: str = field(default="", repr=False)

    def _validate(self) -> None:
        require_request_id(self.request_id, "invalid_target_stream")
        if (
            not _HEX.fullmatch(self.digest) or not 0 <= self.index < MAX_FILES
            or not 0 <= self.offset < MAX_FILE_BYTES or len(self.data) > _CHUNK * 4 // 3
            or self.stream not in ("command", "input", "result", "artifact")
            or (self.stream in ("command", "input") and self.data)
            or (self.stream == "command" and (self.index or self.offset >= _HEADER))
            or (self.stream == "result" and (self.index or self.offset or not self.data))
        ):
            raise _invalid()


@dataclass(frozen=True, kw_only=True)
class TargetReply(WireRecord):
    """A correlated chunk or upload acknowledgement, never part of a Job snapshot."""

    request_id: str
    complete: bool
    data: str = field(default="", repr=False)

    def _validate(self) -> None:
        require_request_id(self.request_id, "invalid_target_stream")
        if len(self.data) > _CHUNK * 4 // 3 or (not self.complete and not self.data):
            raise _invalid()


def _write(root: Path, name: str, offset: int, data: bytes) -> None:
    """Append to a fresh regular file in private staging. Never follow a link or clobber a file."""
    with ExitStack() as stack:
        parent = stack.enter_context(directory(root))
        path = Path(name)
        for part in path.parts[:-1]:
            parent = stack.enter_context(_private(parent, part, create=True))
        flags = os.O_WRONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_APPEND
        if not offset:
            flags |= os.O_EXCL | os.O_CREAT
        fd = os.open(path.name, flags, 0o600, dir_fd=parent)
        stack.callback(os.close, fd)
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.geteuid()
            or info.st_size != offset or os.write(fd, data) != len(data)
        ):
            raise _invalid()


class TargetTransfer:
    """Gateway state for a single registered target. Process at most one frame at a time."""

    def __init__(
        self, message: dict, files: dict[str, Path], staging: Path, *, cancelled: _Cancel = None,
    ) -> None:
        self._cancelled = cancelled
        try:
            self._header = _pack({"nonce": secrets.token_hex(32), "message": message})
            self.digest = hashlib.sha256(self._header).hexdigest()
            self._message = _command(self._header, self.digest)
            if set(files) != {row["name"] for row in self._message["inputs"]}:
                raise _invalid()
        except (KeyError, ValueError, TypeError, RecursionError):
            raise _invalid() from None
        self._files, self._staging = dict(files), staging
        self._stream, self._index, self._offset = "command", 0, 0
        self._hash = hashlib.sha256()
        self._response: dict = {}
        self._project: ProjectHandle | None = None
        self._job: JobHandle | None = None

    def bind(self, registration: WorkerRegistration, handle: JobHandle) -> None:
        """Bind once, checking owner, target, all execution IDs and the exact resource request."""
        from khai.integrations.compute.target_jobs import target_requests

        project, job = target_requests(registration, self._message, self.digest)
        if self._job is not None or handle != job_handle(job):
            raise _invalid()
        self._project, self._job = project_handle(project), handle

    def matches(self, request: WorkerRequest) -> bool:
        """Restrict a target transport to the exact authorized Project and Job."""
        if self._project is None or self._job is None:
            return False
        if request.project_spec is not None:
            return project_handle(request.project_spec) == self._project
        if request.spec is not None:
            return job_handle(request.spec) == self._job
        return (
            request.project_handle == self._project or request.project_key == self._project.key
            or request.handle == self._job
            or (request.key == self._job.key and request.submission_key == self._job.submission_key)
        )

    def answer(self, request: TargetFrame) -> TargetReply:
        """Any out-of-order frame, integrity failure or disk error invalidates the transfer."""
        try:
            if self._stream in ("result", "artifact"):
                _check_cancel(self._cancelled)
            if request.digest != self.digest or (
                request.stream, request.index, request.offset
            ) != (self._stream, self._index, self._offset):
                raise _invalid()
            if self._stream == "command":
                part = self._header[self._offset:self._offset + _CHUNK]
                self._offset += len(part)
                complete = self._offset == len(self._header)
                if complete:
                    self._stream = "input" if self._message["inputs"] else "result"
                    self._offset = 0
                return TargetReply(request_id=request.request_id, data=_encode(part), complete=complete)
            if self._stream == "result":
                self._response = _result(_unpack(_decode(request.data)), self._message)
                self._stream = "artifact" if self._response["artifacts"] else "done"
                return TargetReply(request_id=request.request_id, complete=True)
            return self._file(request)
        except (KhaiError, OSError, KeyError, ValueError, TypeError, RecursionError):
            self._stream = "failed"
            raise _invalid() from None

    def _file(self, request: TargetFrame) -> TargetReply:
        pull = self._stream == "input"
        batch = self._message["inputs"] if pull else self._response["artifacts"]
        item = batch[self._index]
        size = min(_CHUNK, item["size"] - self._offset)
        if pull:
            path = self._files[item["name"]]
            with directory(path.parent) as parent, _regular(parent, path.name) as source:
                if os.fstat(source.fileno()).st_size != item["size"]:
                    raise _invalid()
                part = os.pread(source.fileno(), size, self._offset)
        else:
            part = _decode(request.data)
        if len(part) != size:
            raise _invalid()
        self._hash.update(part)
        complete = self._offset + size == item["size"]
        if complete and self._hash.hexdigest() != item["sha256"]:
            raise _invalid()
        if not pull:
            _write(self._staging, item["name"], self._offset, part)
        self._offset += size
        if complete:
            self._offset, self._hash = 0, hashlib.sha256()
            self._index += 1
            if self._index == len(batch):
                self._stream, self._index = ("result" if pull else "done"), 0
        return TargetReply(
            request_id=request.request_id, data=_encode(part) if pull else "", complete=complete or not pull,
        )

    def finish(self) -> dict[str, Any]:
        """Called only after the worker has acknowledged Project close and deletion."""
        if self._stream != "done":
            raise ProviderError("target_execution_unknown", "Incomplete target result")
        return self._response


class WorkerExchange:
    """Bridge blocking worker staging and publication to the worker service's asyncio loop."""

    def __init__(self, ask: _Ask) -> None:
        self._ask = ask
        self._loop = asyncio.get_running_loop()

    def _frame(self, digest: str, cancelled: _Cancel, stream: str, index: int = 0, offset: int = 0,
               data: bytes = b"") -> TargetReply:
        _check_cancel(cancelled)
        frame = TargetFrame(
            request_id=uuid4().hex, digest=digest, stream=stream, index=index, offset=offset,
            data=_encode(data),
        )
        future = asyncio.run_coroutine_threadsafe(self._ask(frame), self._loop)
        try:
            reply = future.result(timeout=20)
        except Exception:
            raise ProviderError("target_stream_unavailable", "Target stream unavailable") from None
        finally:
            future.cancel()
        _check_cancel(cancelled)
        if (
            not isinstance(reply, TargetReply) or reply.request_id != frame.request_id
            or (stream in ("result", "artifact") and (not reply.complete or reply.data))
        ):
            raise _invalid()
        return reply

    def stage(self, digest: str, inputs: Path, *, cancelled: _Cancel = None) -> dict[str, Any]:
        """Return the private command only after every declared input is present and verified."""
        try:
            header = bytearray()
            while True:
                reply = self._frame(digest, cancelled, "command", offset=len(header))
                chunk = _decode(reply.data)
                header.extend(chunk)
                if reply.complete:
                    break
                if len(chunk) != _CHUNK or len(header) >= _HEADER:
                    raise _invalid()
            message = _command(bytes(header), digest)
            for index, item in enumerate(message["inputs"]):
                checksum = hashlib.sha256()
                for offset in range(0, max(item["size"], 1), _CHUNK):
                    reply = self._frame(digest, cancelled, "input", index, offset)
                    chunk = _decode(reply.data)
                    if (
                        len(chunk) != min(_CHUNK, item["size"] - offset)
                        or reply.complete != (offset + len(chunk) == item["size"])
                    ):
                        raise _invalid()
                    checksum.update(chunk)
                    _write(inputs, item["name"], offset, chunk)
                if checksum.hexdigest() != item["sha256"]:
                    raise _invalid()
            return message
        except (OSError, KeyError, ValueError, TypeError, RecursionError):
            raise _invalid() from None

    def publish(
        self, digest: str, message: dict, result: dict, work: Path, *, cancelled: _Cancel = None,
    ) -> None:
        """After confirmed sandbox deletion, send bounded previews and the exact approved batch."""
        response = {
            **result, "schema": message["schema"], "job_id": message["job_id"],
            "cleanup": "confirmed", "artifacts": [],
        }
        with ExitStack() as stack:
            files = []
            if response["exit_code"] == 0 and not response.get("error") and not response["stopped"]:
                try:
                    response["artifacts"], files = _outputs(
                        stack, work, message["artifacts"], check=lambda: _check_cancel(cancelled),
                    )
                except (ValueError, OSError):
                    response["error"] = "invalid_artifact"
            try:
                _result(response, message)
                self._frame(digest, cancelled, "result", data=_pack(response))
                for index, file in enumerate(files):
                    size = response["artifacts"][index]["size"]
                    for offset in range(0, max(size, 1), _CHUNK):
                        self._frame(digest, cancelled, "artifact", index, offset, file.read(_CHUNK))
            except (OSError, KeyError, ValueError, TypeError, RecursionError):
                raise _invalid() from None


def worker_exchange(ask: _Ask) -> WorkerExchange:
    """Bind a target runtime to the current event loop's enrolled connection."""
    return WorkerExchange(ask)
