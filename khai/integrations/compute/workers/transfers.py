# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run a Job's transfers: move objects between object storage and the worker over presigned URLs, or between
the host and the worker over the worker channel.

The worker never holds storage credentials. Right before each request it asks its host for
a presigned URL (``resolve``), which the host signs with its own credentials, then performs
the HTTP request itself.

An object URL below ``khai://gateway/`` names a file that the host itself gives or takes, at a site without
object storage. The worker asks its host for one part after the other (``ObjectPartRequest``, ``parts``).

Files live in the worker's data directory, at the path the object key names; the bucket and
endpoint are not part of it. ``s3://mybucket/prefix/file.txt`` is ``<data dir>/prefix/file.txt``
and the prefix ``s3://mybucket/prefix/`` is the directory ``<data dir>/prefix``. The host never
names a worker path, and a Job cannot read or replace any file outside the data directory.

- A download goes to a private temporary file in the destination directory and replaces the
  destination atomically once its size, and any expected size or SHA-256, match.
- An upload is hashed (SHA-256) before it is sent, sent with one PUT (at most 5 GiB), and
  reported as an ``ArtifactRef``.
- A download with an expected SHA-256 is skipped when its destination already holds that
  content: a worker fetches an object that many Jobs read once.
- A prefix download lists the prefix page by page and downloads every object under it into
  the prefix's directory; a prefix upload sends every regular file under that directory
  (symlinks and special files are skipped).
- Links (``ObjectLinks``) come after the downloads: each name of the listing becomes a hard link
  to its object, or a copy where the file system has no hard links. Then the objects that no Job has linked
  for two weeks are deleted.

Items run in order and the first failure ends the Job. Presigned URLs are never logged: logs
name the object URLs the Job declared.
"""

import asyncio
import errno
import hashlib
import json
import logging
import os
import re
import shutil
import stat
import tempfile
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Iterator, Set
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path, PurePosixPath
from typing import IO, Any
from urllib.parse import unquote_plus
from xml.etree import ElementTree

from khai.core.contracts.artifacts import ArtifactRef
from khai.core.contracts.jobs import JobHandle, JobSpec, ObjectLinks, ObjectTransfer, TransferDirection
from khai.core.errors import CapabilityError, KhaiError, NotFoundError, ProviderError, ValidationError
from khai.core.telemetry import TelemetryRecorder
from khai.integrations.compute.delivery import error_from_info
from khai.integrations.compute.object_part_messages import (
    PART_BYTES,
    ObjectPartReply,
    ObjectPartRequest,
    decoded,
    encoded,
)
from khai.integrations.compute.object_url_messages import ObjectAccess, ObjectUrlReply, ObjectUrlRequest
from khai.integrations.compute.telemetry import identities
from khai.integrations.storage.s3_urls import GATEWAY_SCHEME, ObjectUrl, parse_transfer_url
from khai.integrations.storage.s3_worker import raise_if_cancelled, run_cooperatively

_LOGGER = logging.getLogger(__name__)

MAX_SINGLE_PUT_BYTES = 5 * 1024**3
MAX_PREFIX_OBJECTS = 10_000
MAX_LISTING_BYTES = 16 * 1024**2
KEEP_UNUSED_SECONDS = 14 * 86400.0
_CHUNK_BYTES = 1024 * 1024
_CONNECT_TIMEOUT_SECONDS = 10.0
_READ_TIMEOUT_SECONDS = 60.0
# How long a cancelled transfer thread may take to notice its flag: one blocked read or connect.
_SETTLE_SECONDS = _CONNECT_TIMEOUT_SECONDS + _READ_TIMEOUT_SECONDS
_DOWNLOADED_FILE_MODE = 0o644
_TEMPORARY_PREFIX = ".khai-transfer-"
_TEMPORARY_SUFFIX = ".part"
_S3_NAMESPACE = "{http://s3.amazonaws.com/doc/2006-03-01/}"
_RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
_SHA256 = re.compile(r"[0-9a-f]{64}")
# What ``os.link`` answers when a file cannot get another hard link here; a copy does the same job.
_NO_HARD_LINK = frozenset({errno.EXDEV, errno.EPERM, errno.EMLINK, errno.EOPNOTSUPP, errno.EACCES})
_EXPECTED_METHODS = {ObjectAccess.READ: "GET", ObjectAccess.LIST: "GET", ObjectAccess.WRITE: "PUT"}

ObjectUrlResolver = Callable[[ObjectUrlRequest], Awaitable[ObjectUrlReply]]
ObjectPartMover = Callable[[ObjectPartRequest], Awaitable[ObjectPartReply]]


def _http_failure(status: int) -> KhaiError:
    if status == 404:
        return NotFoundError("storage_object_not_found", "The object does not exist")
    if status == 403:
        return ProviderError("storage_access_denied", "Object storage refused the presigned request")
    return ProviderError(
        "storage_transfer_failed",
        "Object storage refused the transfer",
        details={"status": status},
        retryable=status in _RETRYABLE_STATUS,
    )


def _unreachable() -> ProviderError:
    # The request library's own message contains the presigned URL; it is never surfaced.
    return ProviderError("storage_unavailable", "Object storage could not be reached", retryable=True)


class _CancellableReader:
    """A file body for an upload that stops between blocks once ``cancel`` is set."""

    def __init__(self, stream: IO[bytes], size: int, cancel: threading.Event) -> None:
        self._stream, self._size, self._cancel = stream, size, cancel

    def __len__(self) -> int:
        return self._size

    def read(self, size: int = -1) -> bytes:
        raise_if_cancelled(self._cancel)
        return self._stream.read(size)


class HttpObjects:
    """Blocking HTTP requests to presigned URLs, each stopping cooperatively once cancelled.

    Methods block; call them from a worker thread. ``close`` releases the connection pool.
    """

    def __init__(self) -> None:
        import requests

        self._session = requests.Session()
        self._timeout = (_CONNECT_TIMEOUT_SECONDS, _READ_TIMEOUT_SECONDS)

    def download(self, url: str, destination: "_HashingWriter", cancel: threading.Event) -> None:
        """Stream the object at ``url`` into ``destination``."""
        with self._request("get", url, stream=True) as response:
            for chunk in response.iter_content(_CHUNK_BYTES):
                raise_if_cancelled(cancel)
                destination.write(chunk)

    def read(self, url: str, cancel: threading.Event) -> bytes:
        """Return a response body of at most ``MAX_LISTING_BYTES``."""
        body = bytearray()
        with self._request("get", url, stream=True) as response:
            for chunk in response.iter_content(_CHUNK_BYTES):
                raise_if_cancelled(cancel)
                body.extend(chunk)
                if len(body) > MAX_LISTING_BYTES:
                    raise ProviderError("storage_listing_too_large", "A listing page is too large")
        return bytes(body)

    def upload(self, url: str, source: Path, cancel: threading.Event) -> str | None:
        """PUT the file ``source`` to ``url``; return the object's version ID, if any."""
        size = source.stat().st_size
        with source.open("rb") as stream:
            body = _CancellableReader(stream, size, cancel)
            headers = {"Content-Length": str(size)}
            with self._request("put", url, data=body, headers=headers) as response:
                return response.headers.get("x-amz-version-id")

    def close(self) -> None:
        self._session.close()

    def _request(self, method: str, url: str, **options: Any) -> Any:
        import requests

        try:
            response = self._session.request(method, url, timeout=self._timeout, **options)
        except requests.RequestException:
            raise _unreachable() from None
        if response.status_code >= 300:
            response.close()
            raise _http_failure(response.status_code)
        return response


class _HashingWriter:
    """Write through to ``stream`` while counting bytes and computing their SHA-256."""

    def __init__(self, stream: IO[bytes]) -> None:
        self._stream = stream
        self.size = 0
        self._digest = hashlib.sha256()

    def write(self, chunk: bytes) -> None:
        self._stream.write(chunk)
        self._digest.update(chunk)
        self.size += len(chunk)

    @property
    def sha256(self) -> str:
        return self._digest.hexdigest()


@dataclass(frozen=True)
class _Expectation:
    """What a single-object download must match, when its item says so."""

    size_bytes: int | None = None
    sha256: str | None = None

    def check(self, received: _HashingWriter) -> None:
        if (self.size_bytes is not None and self.size_bytes != received.size) or (
            self.sha256 is not None and self.sha256 != received.sha256
        ):
            raise ProviderError(
                "storage_integrity_mismatch", "The downloaded object differs from the expected one"
            )


class _Staging:
    """A private temporary file beside ``destination``, which takes its place once it is whole."""

    def __init__(self, destination: Path) -> None:
        self._destination = destination
        handle, self._path = tempfile.mkstemp(
            prefix=_TEMPORARY_PREFIX, suffix=_TEMPORARY_SUFFIX, dir=destination.parent
        )
        self._stream = os.fdopen(handle, "wb")
        self.received = _HashingWriter(self._stream)

    def finish(self, expectation: _Expectation) -> None:
        """Verify what was received, then replace the destination."""
        self._stream.close()
        expectation.check(self.received)
        os.chmod(self._path, _DOWNLOADED_FILE_MODE)
        os.replace(self._path, self._destination)

    def close(self) -> None:
        """Delete the file, unless it took the place of the destination."""
        try:
            self._stream.close()
        finally:
            Path(self._path).unlink(missing_ok=True)


@dataclass(frozen=True)
class _Download:
    url: str = field(repr=False)
    destination: Path
    expectation: _Expectation


@dataclass(frozen=True)
class _HashedFile:
    """A file's identity when it was hashed, so a change before its upload ends is noticed."""

    path: Path
    size: int
    modified_ns: int
    sha256: str


@dataclass(frozen=True)
class TransferLimits:
    """Bounds of one transfer Job's items. ``keep_unused_seconds``: how long an object stays that no Job has
    linked (``ObjectLinks``)."""

    max_object_bytes: int = MAX_SINGLE_PUT_BYTES
    max_prefix_objects: int = MAX_PREFIX_OBJECTS
    keep_unused_seconds: float = KEEP_UNUSED_SECONDS


@dataclass(frozen=True)
class _Listed:
    key: str
    size_bytes: int


class WorkerTransfers:
    """Check and run the transfers of Jobs between object storage and the data directory.

    ``bind`` supplies what asks the host for presigned URLs and for parts of files, normally
    ``WorkerConnection.resolve_object_url`` and ``move_object_part``; it is bound once the connection exists.
    """

    def __init__(
        self,
        data_dir: Path,
        *,
        http_factory: Callable[[], HttpObjects] = HttpObjects,
        limits: TransferLimits = TransferLimits(),
        telemetry: TelemetryRecorder | None = None,
    ) -> None:
        self.telemetry = telemetry
        self._data_dir = Path(data_dir)
        self._http_factory = http_factory
        self._limits = limits
        self._resolve: ObjectUrlResolver | None = None
        self._move_part: ObjectPartMover | None = None

    def bind(self, resolve: ObjectUrlResolver, move_part: ObjectPartMover | None = None) -> None:
        """Use ``resolve`` to obtain presigned URLs from the host, and ``move_part`` for the parts of files
        that go over the worker channel (None: this worker moves none)."""
        if not callable(resolve) or not (move_part is None or callable(move_part)):
            raise ValidationError("invalid_object_url_resolver", "The resolver must be callable")
        self._resolve, self._move_part = resolve, move_part

    def check(self, spec: JobSpec) -> None:
        """Refuse a Job whose transfers do not map to distinct files in the data directory.

        Every URL must be one of the host or an S3 URL, below its bucket's root, and no two downloads may
        write the same file, as the same key in two buckets would. The host lists no files, so a download
        from it names one. Links go into a folder apart from the one
        that holds their objects.
        """
        downloads: set[Path] = set()
        for transfer in spec.transfers:
            target = parse_transfer_url(transfer.url)
            path = self._local_path(target)
            if transfer.direction is TransferDirection.UPLOAD:
                continue
            if target.is_prefix and _of_host(target):
                raise ValidationError(
                    "transfer_prefix_unsupported", "A download over the worker channel names one file"
                )
            if path in downloads:
                raise ValidationError(
                    "duplicate_transfer_destination", "Two downloads of a Job write the same file"
                )
            downloads.add(path)
        if spec.links is not None:
            source = self._local_path(parse_transfer_url(spec.links.source))
            destination = self._local_path(parse_transfer_url(spec.links.destination))
            if source.is_relative_to(destination) or destination.is_relative_to(source):
                raise ValidationError(
                    "duplicate_transfer_destination", "The links of a Job lie in the folder of their objects"
                )

    def _local_path(self, target: ObjectUrl) -> Path:
        """Return where ``target`` lives in the data directory: the path its key names."""
        if not target.key:
            raise ValidationError(
                "worker_path_not_allowed", "A transfer cannot use the whole data directory"
            )
        return self._data_dir.joinpath(*target.key.rstrip("/").split("/"))

    async def run(
        self,
        handle: JobHandle,
        transfers: tuple[ObjectTransfer, ...],
        links: ObjectLinks | None = None,
    ) -> tuple[ArtifactRef, ...]:
        """Run the items in order, then make the ``links``; return an ArtifactRef for every uploaded
        object."""
        if self._resolve is None:
            raise CapabilityError("object_urls_unavailable", "The worker has no host to resolve URLs")
        http = await asyncio.to_thread(self._http_factory)
        try:
            job = _JobTransfers(self, handle, http)
            uploaded: list[ArtifactRef] = []
            for transfer in transfers:
                uploaded.extend(await job.run(transfer))
            if links is not None:
                await job.link(links)
            return tuple(uploaded)
        finally:
            await asyncio.to_thread(http.close)

    def _require_approved(self, path: Path) -> None:
        """Require ``path`` to lie inside the data directory (not to be the directory itself)."""
        data_dir = self._resolved_data_dir()
        if path == data_dir or not path.is_relative_to(data_dir):
            raise _outside_data_dir()

    def _require_data_dir_or_inside(self, directory: Path) -> None:
        """Require ``directory`` to be the data directory, or to lie inside it."""
        if not directory.is_relative_to(self._resolved_data_dir()):
            raise _outside_data_dir()

    def _resolved_data_dir(self) -> Path:
        try:
            return self._data_dir.resolve(strict=True)
        except (OSError, RuntimeError):
            raise ValidationError(
                "data_dir_unavailable", "Cannot use the worker's data directory"
            ) from None


class _JobTransfers:
    """The items of one running transfer Job, sharing its HTTP session."""

    def __init__(self, owner: WorkerTransfers, handle: JobHandle, http: HttpObjects) -> None:
        self._transferred_bytes = 0
        self._owner = owner
        self._handle = handle
        self._http = http
        execution = handle.key.execution
        self._label = "/".join(
            (execution.plan_id, execution.project_id, execution.run_id, execution.job_id or "-")
        )

    async def run(self, transfer: ObjectTransfer) -> tuple[ArtifactRef, ...]:
        started = time.monotonic()
        self._transferred_bytes = 0
        outcome, code = "success", None
        try:
            return await self._run(transfer)
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        except Exception as error:
            outcome = "error"
            code = error.code if isinstance(error, KhaiError) else "unexpected_error"
            raise
        finally:
            if self._owner.telemetry is not None:
                self._owner.telemetry.record(
                    "storage.worker.transfer",
                    component="worker_transfers",
                    category="storage",
                    outcome=outcome,
                    measurements={
                        "duration_ms": (time.monotonic() - started) * 1000,
                        "transferred_bytes": self._transferred_bytes,
                    },
                    attributes={
                        "direction": transfer.direction.value,
                        "backend": "gateway" if _of_host(parse_transfer_url(transfer.url)) else "s3",
                        "error_code": code,
                        "partial": outcome != "success",
                    },
                    **identities(self._handle),
                )

    async def _run(self, transfer: ObjectTransfer) -> tuple[ArtifactRef, ...]:
        target = parse_transfer_url(transfer.url)
        worker_path = self._owner._local_path(target)
        if transfer.direction is TransferDirection.DOWNLOAD:
            if target.is_prefix:
                await self._download_prefix(target, worker_path)
            else:
                expectation = _Expectation(transfer.size_bytes, transfer.sha256)
                await self._download(target, worker_path, expectation)
            return ()
        if target.is_prefix:
            return await self._upload_prefix(target, worker_path)
        return (await self._upload(target, worker_path),)

    async def _download(
        self, target: ObjectUrl, worker_path: Path, expectation: _Expectation = _Expectation()
    ) -> None:
        destination = await asyncio.to_thread(self._prepare_destination, worker_path)
        if await run_cooperatively(partial(_holds, destination, expectation), _SETTLE_SECONDS):
            _LOGGER.info("Job %s: %s is here already", self._label, target.text)
            return
        if _of_host(target):
            size = await self._receive_parts(target, destination, expectation)
        else:
            signed = await self._presigned(target, ObjectAccess.READ)
            download = _Download(signed.url, destination, expectation)
            size = await run_cooperatively(partial(self._receive_blocking, download), _SETTLE_SECONDS)
        self._transferred_bytes += size
        _LOGGER.info("Job %s: downloaded %s (%d bytes)", self._label, target.text, size)

    async def _download_prefix(self, prefix: ObjectUrl, directory: Path) -> None:
        await asyncio.to_thread(self._prepare_directory, directory)
        listed = await self._list(prefix)
        if not listed:
            _LOGGER.warning("Job %s: %s lists no objects", self._label, prefix.text)
        for item in listed:
            relative = item.key[len(prefix.key) :]
            await self._download(_child(prefix, relative), directory.joinpath(*relative.split("/")))

    async def link(self, links: ObjectLinks) -> None:
        """Give the downloaded objects the names of the listing, in the Job's own folder."""
        count = await run_cooperatively(partial(self._link_blocking, links), _SETTLE_SECONDS)
        _LOGGER.info("Job %s: linked %d files", self._label, count)

    def _link_blocking(self, links: ObjectLinks, cancel: threading.Event) -> int:
        listing, source, destination = (
            self._owner._local_path(parse_transfer_url(url))
            for url in (links.listing, links.source, links.destination)
        )
        names = _read_names(self._approved_file(listing))
        self._prepare_directory(destination)
        objects = self._prepare_directory(source)
        missing = {sha256 for sha256 in names.values() if not _is_own_file(objects / sha256)}
        if missing:
            raise ProviderError(
                "linked_object_missing",
                f"The worker does not hold {len(missing)} of the objects that the Job reads",
                {"missing": len(missing)},
                retryable=True,
            )
        for name, sha256 in names.items():
            raise_if_cancelled(cancel)
            _link_or_copy(objects / sha256, self._prepare_destination(destination / name))
        used = set(names.values())
        for sha256 in used:
            os.utime(objects / sha256)
        _delete_unused(objects, used, time.time() - self._owner._limits.keep_unused_seconds, cancel)
        return len(names)

    async def _upload(self, target: ObjectUrl, worker_path: Path) -> ArtifactRef:
        source = await asyncio.to_thread(self._approved_file, worker_path)
        hashed = await run_cooperatively(partial(_hash_file, source), _SETTLE_SECONDS)
        if hashed.size > self._owner._limits.max_object_bytes:
            raise ValidationError(
                "object_too_large", "The file exceeds the largest object a single upload can store"
            )
        if _of_host(target):
            version = await self._send_parts(target, hashed)
        else:
            signed = await self._presigned(target, ObjectAccess.WRITE)
            send = partial(self._send_blocking, signed.url, hashed)
            version = await run_cooperatively(send, _SETTLE_SECONDS)
        self._transferred_bytes += hashed.size
        _LOGGER.info(
            "Job %s: uploaded %s (%d bytes, sha256 %s)",
            self._label,
            target.text,
            hashed.size,
            hashed.sha256,
        )
        return ArtifactRef(
            artifact_id=target.text,
            storage_binding="gateway" if _of_host(target) else "s3",
            uri=target.text,
            sha256=hashed.sha256,
            size_bytes=hashed.size,
            kind="object",
            producer=f"job:{self._label}",
            object_version=version,
        )

    async def _upload_prefix(self, prefix: ObjectUrl, directory: Path) -> tuple[ArtifactRef, ...]:
        root = await asyncio.to_thread(self._approved_directory, directory)
        files = await asyncio.to_thread(self._regular_files, root)
        uploaded = []
        for relative in files:
            uploaded.append(await self._upload(_child(prefix, relative), root / relative))
        return tuple(uploaded)

    async def _receive_parts(self, target: ObjectUrl, destination: Path, expectation: _Expectation) -> int:
        """Get a file from the host, part by part, into a private temporary file; verify it, then replace the
        destination."""
        making = asyncio.ensure_future(asyncio.to_thread(_Staging, destination))
        try:
            staging = await asyncio.shield(making)
        except asyncio.CancelledError:
            await asyncio.to_thread((await making).close)
            raise
        try:
            while True:
                reply = await self._part(target, ObjectAccess.READ, staging.received.size, PART_BYTES)
                data = decoded(reply.data or "")
                await asyncio.to_thread(staging.received.write, data)
                if staging.received.size >= reply.total_bytes:
                    break
                if not data:
                    raise ProviderError(
                        "storage_transfer_failed", "The host sent an empty part of a file", retryable=True
                    )
            await asyncio.to_thread(staging.finish, expectation)
        finally:
            await asyncio.shield(asyncio.to_thread(staging.close))
        return staging.received.size

    async def _send_parts(self, target: ObjectUrl, hashed: _HashedFile) -> None:
        """Bring a file to the host, part by part."""
        offset = 0
        while True:
            data = await asyncio.to_thread(_read_part, hashed, offset)
            end = offset + len(data)
            await self._part(
                target,
                ObjectAccess.WRITE,
                offset,
                len(data),
                data=encoded(data),
                total_bytes=hashed.size,
                sha256=hashed.sha256 if end == hashed.size else None,
            )
            offset = end
            if offset == hashed.size:
                return

    async def _part(
        self, target: ObjectUrl, access: ObjectAccess, offset: int, size: int, **sent: Any
    ) -> ObjectPartReply:
        """The host's answer for one part of a file; its refusal as an error."""
        if self._owner._move_part is None:
            raise CapabilityError("object_parts_unavailable", "The worker has no host to move files with")
        reply = await self._owner._move_part(
            ObjectPartRequest(
                request_id=f"object-part:{uuid.uuid4().hex}",
                job=self._handle,
                url=target.text,
                access=access,
                offset=offset,
                size=size,
                **sent,
            )
        )
        if reply.error is not None:
            raise error_from_info(reply.error)
        if (reply.data is not None) != (access is ObjectAccess.READ):
            raise ProviderError("object_part_mismatch", "The host answered a different request")
        return reply

    async def _presigned(
        self, target: ObjectUrl, access: ObjectAccess, continuation: str | None = None
    ) -> ObjectUrlReply:
        reply = await self._owner._resolve(
            ObjectUrlRequest(
                request_id=f"object-url:{uuid.uuid4().hex}",
                job=self._handle,
                url=target.text,
                access=access,
                continuation=continuation,
            )
        )
        if reply.error is not None:
            raise error_from_info(reply.error)
        if reply.method != _EXPECTED_METHODS[access]:
            raise ProviderError("object_url_mismatch", "The host signed a different request")
        return reply

    async def _list(self, prefix: ObjectUrl) -> list[_Listed]:
        listed: list[_Listed] = []
        continuation = None
        while True:
            signed = await self._presigned(prefix, ObjectAccess.LIST, continuation)
            body = await run_cooperatively(partial(self._http.read, signed.url), _SETTLE_SECONDS)
            page, continuation = _parse_listing(body, prefix.key)
            listed.extend(page)
            if len(listed) > self._owner._limits.max_prefix_objects:
                raise ValidationError(
                    "storage_prefix_too_large",
                    "The prefix holds more objects than one item may transfer",
                )
            if continuation is None:
                return sorted(listed, key=lambda item: item.key)

    def _receive_blocking(self, download: _Download, cancel: threading.Event) -> int:
        """Download into a private temporary file, verify it, then replace the destination."""
        staging = _Staging(download.destination)
        try:
            self._http.download(download.url, staging.received, cancel)
            staging.finish(download.expectation)
        finally:
            staging.close()
        return staging.received.size

    def _send_blocking(self, url: str, hashed: _HashedFile, cancel: threading.Event) -> str | None:
        version = self._http.upload(url, hashed.path, cancel)
        after = hashed.path.stat()
        if (after.st_size, after.st_mtime_ns) != (hashed.size, hashed.modified_ns):
            raise ProviderError(
                "worker_file_changed", "The file changed while it was hashed or uploaded"
            )
        return version

    def _prepare_directory(self, directory: Path) -> Path:
        """Create ``directory`` and its missing parents inside the data directory."""
        try:
            existing = directory
            while not existing.exists():
                existing = existing.parent
            planned = existing.resolve(strict=True) / directory.relative_to(existing)
            self._owner._require_data_dir_or_inside(planned)
            directory.mkdir(parents=True, exist_ok=True)
            resolved = directory.resolve(strict=True)
        except (OSError, RuntimeError):
            raise ValidationError(
                "worker_path_unavailable", "Worker directory cannot be created"
            ) from None
        self._owner._require_data_dir_or_inside(resolved)
        if not resolved.is_dir():
            raise ValidationError("worker_path_not_directory", "Worker path is not a directory")
        return resolved

    def _prepare_destination(self, worker_path: Path) -> Path:
        destination = self._prepare_directory(worker_path.parent) / worker_path.name
        self._owner._require_approved(destination)
        if destination.is_symlink() or (destination.exists() and not destination.is_file()):
            raise ValidationError("worker_path_not_file", "Worker path is not a regular file")
        return destination

    def _approved_file(self, worker_path: Path) -> Path:
        try:
            source = worker_path.resolve(strict=True)
            regular = source.is_file()
        except (OSError, RuntimeError):
            raise ValidationError("worker_path_unavailable", "Worker file is not available") from None
        if not regular:
            raise ValidationError("worker_path_not_file", "Worker path is not a regular file")
        self._owner._require_approved(source)
        return source

    def _approved_directory(self, worker_path: Path) -> Path:
        try:
            directory = worker_path.resolve(strict=True)
        except (OSError, RuntimeError):
            raise ValidationError(
                "worker_path_unavailable", "Worker directory is not available"
            ) from None
        if not directory.is_dir():
            raise ValidationError("worker_path_not_directory", "Worker path is not a directory")
        self._owner._require_approved(directory)
        return directory

    def _regular_files(self, root: Path) -> list[str]:
        """Relative POSIX paths of the regular files under ``root``, symlinks excluded."""
        files: list[str] = []
        skipped = 0
        for entry in _walk(root):
            if stat.S_ISREG(entry.stat(follow_symlinks=False).st_mode):
                files.append(PurePosixPath(Path(entry.path).relative_to(root)).as_posix())
            else:
                skipped += 1
            if len(files) > self._owner._limits.max_prefix_objects:
                raise ValidationError(
                    "storage_prefix_too_large",
                    "The directory holds more files than one item may transfer",
                )
        if skipped:
            _LOGGER.info("Job %s: skipped %d symlinks or special files", self._label, skipped)
        return sorted(files)


def _of_host(target: ObjectUrl) -> bool:
    """Whether the host itself gives or takes the object, over the worker channel."""
    return target.scheme == GATEWAY_SCHEME


def _read_part(hashed: _HashedFile, offset: int) -> bytes:
    """The part of a file from ``offset`` on. ``worker_file_changed`` when it is no longer the file that was
    hashed."""
    with hashed.path.open("rb") as stream:
        status = os.fstat(stream.fileno())
        if (status.st_size, status.st_mtime_ns) != (hashed.size, hashed.modified_ns):
            raise ProviderError("worker_file_changed", "The file changed while it was hashed or uploaded")
        stream.seek(offset)
        return stream.read(PART_BYTES)


def _outside_data_dir() -> ValidationError:
    return ValidationError("worker_path_not_allowed", "Worker path is outside the data directory")


def _walk(root: Path) -> Iterator[os.DirEntry]:
    """Every non-directory entry under ``root``; symlinked directories are not followed."""
    with os.scandir(root) as entries:
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                yield from _walk(Path(entry.path))
            else:
                yield entry


def _child(prefix: ObjectUrl, relative: str) -> ObjectUrl:
    try:
        return prefix.child(relative)
    except ValidationError:
        raise ValidationError(
            "object_key_unsupported", "An object name cannot be expressed as an object URL"
        ) from None


def _holds(path: Path, expectation: _Expectation, cancel: threading.Event) -> bool:
    """Whether ``path`` already has the content a download must bring. Without an expected SHA-256
    nothing is known about the content, so the object is downloaded."""
    if expectation.sha256 is None or not path.is_file():
        return False
    if expectation.size_bytes is not None and path.stat().st_size != expectation.size_bytes:
        return False
    return _hash_file(path, cancel).sha256 == expectation.sha256


def _is_own_file(path: Path) -> bool:
    """Whether ``path`` is a regular file itself, not a link to one."""
    return path.is_file() and not path.is_symlink()


def _read_names(listing: Path) -> dict[str, str]:
    """The names of an ``ObjectLinks`` listing with the SHA-256 of the object behind each."""
    try:
        if listing.stat().st_size > MAX_LISTING_BYTES:
            raise ValueError("too large")
        names = json.loads(listing.read_text(encoding="utf-8"))
        if type(names) is not dict:
            raise ValueError("not an object")
        for name, sha256 in names.items():
            parts = name.split("/")
            if any(part in ("", ".", "..") or "\x00" in part for part in parts):
                raise ValueError("a name leaves the folder")
            if type(sha256) is not str or _SHA256.fullmatch(sha256) is None:
                raise ValueError("not a SHA-256")
    except (OSError, ValueError):
        raise ValidationError(
            "object_links_invalid", "The listing of a Job's links is not a list of names and objects"
        ) from None
    return names


def _link_or_copy(source: Path, target: Path) -> None:
    """Make ``target`` the same file as ``source``, or a copy of it where a hard link is not possible."""
    handle, temporary = tempfile.mkstemp(
        prefix=_TEMPORARY_PREFIX, suffix=_TEMPORARY_SUFFIX, dir=target.parent
    )
    os.close(handle)
    path = Path(temporary)
    try:
        path.unlink()
        try:
            os.link(source, path)
        except OSError as error:
            if error.errno not in _NO_HARD_LINK:
                raise
            shutil.copyfile(source, path)
            os.chmod(path, _DOWNLOADED_FILE_MODE)
        os.replace(path, target)
    except OSError:
        raise ValidationError("worker_path_unavailable", "Cannot link a file of the Job") from None
    finally:
        path.unlink(missing_ok=True)


def _delete_unused(objects: Path, used: Set[str], since: float, cancel: threading.Event) -> None:
    """Delete the objects that no Job has used after ``since``. The host sends one again when a Job needs it
    after all (``linked_object_missing``). Only files named by a SHA-256 are objects."""
    with os.scandir(objects) as entries:
        for entry in entries:
            raise_if_cancelled(cancel)
            if entry.name in used or not _SHA256.fullmatch(entry.name):
                continue
            try:
                status = entry.stat(follow_symlinks=False)
                if stat.S_ISREG(status.st_mode) and status.st_mtime <= since:
                    os.unlink(entry.path)
                    _LOGGER.info("Deleted the object %s, unused for a long time", entry.name)
            except OSError as error:  # it can be deleted next time
                _LOGGER.warning("The old object %s stays: %s", entry.name, type(error).__name__)


def _hash_file(path: Path, cancel: threading.Event) -> _HashedFile:
    before = path.stat()
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while chunk := stream.read(_CHUNK_BYTES):
            raise_if_cancelled(cancel)
            digest.update(chunk)
            size += len(chunk)
    return _HashedFile(path, size, before.st_mtime_ns, digest.hexdigest())


def _parse_listing(body: bytes, prefix: str) -> tuple[list[_Listed], str | None]:
    """Parse one ListObjectsV2 page: the objects under ``prefix`` and the next continuation token.

    Keys are decoded when the response says it URL-encoded them: S3 form-encodes them, so a
    space arrives as "+" and a "+" as "%2B". Folder markers (keys ending in "/") are skipped.
    """
    try:
        root = ElementTree.fromstring(body)
    except ElementTree.ParseError:
        raise ProviderError(
            "storage_listing_invalid", "Object storage returned an unreadable listing"
        ) from None
    encoded = root.findtext(f"{_S3_NAMESPACE}EncodingType") == "url"
    objects: list[_Listed] = []
    for entry in root.iter(f"{_S3_NAMESPACE}Contents"):
        key = entry.findtext(f"{_S3_NAMESPACE}Key") or ""
        key = unquote_plus(key) if encoded else key
        size = entry.findtext(f"{_S3_NAMESPACE}Size") or "0"
        if key.startswith(prefix) and not key.endswith("/") and size.isdigit():
            objects.append(_Listed(key, int(size)))
    truncated = root.findtext(f"{_S3_NAMESPACE}IsTruncated") == "true"
    token = root.findtext(f"{_S3_NAMESPACE}NextContinuationToken") if truncated else None
    if truncated and not token:
        raise ProviderError("storage_listing_invalid", "A truncated listing has no continuation token")
    return objects, token
