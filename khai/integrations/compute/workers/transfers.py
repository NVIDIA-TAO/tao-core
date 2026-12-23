# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run a Job's transfers: move objects between object storage and the worker over presigned URLs.

The worker never holds storage credentials. Right before each request it asks its host for
a presigned URL (``resolve``), which the host signs with its own credentials, then performs
the HTTP request itself.

Files live in the worker's data directory, at the path the object key names; the bucket and
endpoint are not part of it. ``s3://mybucket/prefix/file.txt`` is ``<data dir>/prefix/file.txt``
and the prefix ``s3://mybucket/prefix/`` is the directory ``<data dir>/prefix``. The host never
names a worker path, and a Job cannot read or replace any file outside the data directory.

- A download goes to a private temporary file in the destination directory and replaces the
  destination atomically once its size, and any expected size or SHA-256, match.
- An upload is hashed (SHA-256) before it is sent, sent with one PUT (at most 5 GiB), and
  reported as an ``ArtifactRef``.
- A prefix download lists the prefix page by page and downloads every object under it into
  the prefix's directory; a prefix upload sends every regular file under that directory
  (symlinks and special files are skipped).

Items run in order and the first failure ends the Job. Presigned URLs are never logged: logs
name the object URLs the Job declared.
"""

import asyncio
import hashlib
import logging
import os
import stat
import tempfile
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path, PurePosixPath
from typing import IO, Any
from urllib.parse import unquote_plus
from xml.etree import ElementTree

from khai.core.contracts.artifacts import ArtifactRef
from khai.core.contracts.jobs import JobHandle, JobSpec, ObjectTransfer, TransferDirection
from khai.core.errors import CapabilityError, KhaiError, NotFoundError, ProviderError, ValidationError
from khai.core.telemetry import TelemetryRecorder
from khai.integrations.compute.delivery import error_from_info
from khai.integrations.compute.object_url_messages import ObjectAccess, ObjectUrlReply, ObjectUrlRequest
from khai.integrations.compute.telemetry import identities
from khai.integrations.storage.s3_urls import ObjectUrl, parse_object_url
from khai.integrations.storage.s3_worker import raise_if_cancelled, run_cooperatively

_LOGGER = logging.getLogger(__name__)

MAX_SINGLE_PUT_BYTES = 5 * 1024**3
MAX_PREFIX_OBJECTS = 10_000
MAX_LISTING_BYTES = 16 * 1024**2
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
_EXPECTED_METHODS = {ObjectAccess.READ: "GET", ObjectAccess.LIST: "GET", ObjectAccess.WRITE: "PUT"}

ObjectUrlResolver = Callable[[ObjectUrlRequest], Awaitable[ObjectUrlReply]]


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
        import requests  # optional: compute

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
        import requests  # optional: compute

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
    """Bounds of one transfer Job's items."""

    max_object_bytes: int = MAX_SINGLE_PUT_BYTES
    max_prefix_objects: int = MAX_PREFIX_OBJECTS


@dataclass(frozen=True)
class _Listed:
    key: str
    size_bytes: int


class WorkerTransfers:
    """Check and run the transfers of Jobs between object storage and the data directory.

    ``bind`` supplies the resolver that asks the host for presigned URLs, normally
    ``WorkerConnection.resolve_object_url``; it is bound once the connection exists.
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

    def bind(self, resolve: ObjectUrlResolver) -> None:
        """Use ``resolve`` to obtain presigned URLs from the host."""
        if not callable(resolve):
            raise ValidationError("invalid_object_url_resolver", "The resolver must be callable")
        self._resolve = resolve

    def check(self, spec: JobSpec) -> None:
        """Refuse a Job whose transfers do not map to distinct files in the data directory.

        Every URL must be an S3 URL below its bucket's root, and no two downloads may write the
        same file, as the same key in two buckets would.
        """
        downloads: set[Path] = set()
        for transfer in spec.transfers:
            path = self._local_path(parse_object_url(transfer.url))
            if transfer.direction is TransferDirection.UPLOAD:
                continue
            if path in downloads:
                raise ValidationError(
                    "duplicate_transfer_destination", "Two downloads of a Job write the same file"
                )
            downloads.add(path)

    def _local_path(self, target: ObjectUrl) -> Path:
        """Return where ``target`` lives in the data directory: the path its key names."""
        if not target.key:
            raise ValidationError(
                "worker_path_not_allowed", "A transfer cannot use the whole data directory"
            )
        return self._data_dir.joinpath(*target.key.rstrip("/").split("/"))

    async def run(
        self, handle: JobHandle, transfers: tuple[ObjectTransfer, ...]
    ) -> tuple[ArtifactRef, ...]:
        """Run the items in order; return an ArtifactRef for every uploaded object."""
        if self._resolve is None:
            raise CapabilityError("object_urls_unavailable", "The worker has no host to resolve URLs")
        http = await asyncio.to_thread(self._http_factory)
        try:
            job = _JobTransfers(self, handle, http)
            uploaded: list[ArtifactRef] = []
            for transfer in transfers:
                uploaded.extend(await job.run(transfer))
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
                        "backend": "s3",
                        "error_code": code,
                        "partial": outcome != "success",
                    },
                    **identities(self._handle),
                )

    async def _run(self, transfer: ObjectTransfer) -> tuple[ArtifactRef, ...]:
        target = parse_object_url(transfer.url)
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

    async def _upload(self, target: ObjectUrl, worker_path: Path) -> ArtifactRef:
        source = await asyncio.to_thread(self._approved_file, worker_path)
        hashed = await run_cooperatively(partial(_hash_file, source), _SETTLE_SECONDS)
        if hashed.size > self._owner._limits.max_object_bytes:
            raise ValidationError(
                "object_too_large", "The file exceeds the largest object a single upload can store"
            )
        signed = await self._presigned(target, ObjectAccess.WRITE)
        version = await run_cooperatively(partial(self._send_blocking, signed.url, hashed), _SETTLE_SECONDS)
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
            storage_binding="s3",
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
        destination = download.destination
        handle, temporary = tempfile.mkstemp(
            prefix=_TEMPORARY_PREFIX, suffix=_TEMPORARY_SUFFIX, dir=destination.parent
        )
        try:
            with os.fdopen(handle, "wb") as staging:
                received = _HashingWriter(staging)
                self._http.download(download.url, received, cancel)
            download.expectation.check(received)
            os.chmod(temporary, _DOWNLOADED_FILE_MODE)
            os.replace(temporary, destination)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise
        return received.size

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
