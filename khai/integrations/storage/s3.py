# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""S3-compatible object storage: a lifecycle controller and the Storage it provides.

boto3 is imported only when a default client is built; importing this module does no
I/O. Blocking SDK calls run in worker threads that stop cooperatively (see
``s3_worker``). Cancelling a transfer aborts it from its progress callback without
retries, aborting a multipart upload, and ``CancelledError`` reaches the caller only
after the worker thread has finished that cleanup. Requests without progress callbacks
(HEAD, LIST, bucket calls and the body of an empty upload) run to completion, bounded
by the configured timeouts, before cancellation takes effect, so a cancelled upload may
still have been stored. ``close`` stops in-flight operations the same way; they fail
with ``storage_closed``.

Downloads stream into a private (0600) temporary file in the destination directory and
replace the destination atomically once the byte count matches. Listings are as
consistent as the S3 implementation behind the endpoint. Keys the core contract cannot
represent (directory markers ending in "/", empty or dot segments, backslashes or
control characters) are skipped.
"""

import asyncio
import contextlib
import logging
import os
import stat
import tempfile
import threading
from collections.abc import Callable
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import IO, Any, TypeVar

from khai.core.contracts.storage_objects import (
    StorageListing,
    StorageListQuery,
    StorageObject,
    normalize_storage_directory,
    validate_storage_key,
)
from khai.core.errors import KhaiError, NotFoundError, ValidationError
from khai.core.interfaces.storage import Storage, StorageConfig, StorageController
from khai.core.telemetry import TelemetryRecorder, observe
from khai.integrations.storage.s3_client import build_boto3_client as build_boto3_client
from khai.integrations.storage.s3_client import close_client
from khai.integrations.storage.s3_config import RedactedSecret as RedactedSecret
from khai.integrations.storage.s3_config import S3StorageConfig as S3StorageConfig
from khai.integrations.storage.s3_cursor import ListScope, decode_cursor, encode_cursor, invalid_cursor
from khai.integrations.storage.s3_errors import (
    call_provider,
    invalid_path,
    invalid_response,
    limit_exceeded,
    local_io,
    not_ready,
    s3_error_code,
    size_mismatch,
)
from khai.integrations.storage.s3_presign import PresignedRequest, PresignRequest, presign
from khai.integrations.storage.s3_worker import (
    TransferCancelled,
    abort_on_cancel,
    raise_if_cancelled,
    run_cooperatively,
    settle,
    start_worker,
)

__all__ = ["RedactedSecret", "S3Storage", "S3StorageConfig", "S3StorageController", "build_boto3_client"]

S3ClientFactory = Callable[[S3StorageConfig], Any]
_Result = TypeVar("_Result")

_logger = logging.getLogger(__name__)
_DIRECTORY_SEPARATOR = "/"
_TEMPORARY_PREFIX = ".khai-download-"
_TEMPORARY_SUFFIX = ".part"
_OWNED_BUCKET_CODE = "BucketAlreadyOwnedByYou"
_REFUSED_TOKEN_CODE = "InvalidArgument"
_CREATE = "create_storage"
_DEFAULT_REGION = "us-east-1"
_RETRY_DELAY_CAP_SECONDS = 20.0
_SETTLING_REQUESTS = 2


def _settle_limit_seconds(config: S3StorageConfig) -> float:
    """Bound the wait for a cancelled worker: its in-flight request plus one cleanup request.

    Each may use every attempt, and one attempt may take both timeouts plus the longest
    delay botocore's standard retry mode sleeps between attempts.
    """
    per_attempt = config.connect_timeout_seconds + config.read_timeout_seconds + _RETRY_DELAY_CAP_SECONDS
    return _SETTLING_REQUESTS * config.max_attempts * per_attempt


def _utc_iso(moment: object) -> str | None:
    if not isinstance(moment, datetime):
        return None
    aware = moment if moment.tzinfo is not None else moment.replace(tzinfo=timezone.utc)
    return aware.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _strip_etag(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    return value.strip('"') or None


def _valid_size(size: object, operation: str) -> int:
    if type(size) is not int or size < 0:
        raise invalid_response(operation)
    return size


def _build_object(key: str, size: int, entry: dict[str, Any]) -> StorageObject:
    return StorageObject(
        key=key,
        size_bytes=size,
        etag=_strip_etag(entry.get("ETag")),
        last_modified=_utc_iso(entry.get("LastModified")),
    )


def _object_from_head(key: str, head: object, operation: str) -> StorageObject:
    if not isinstance(head, dict):
        raise invalid_response(operation)
    return _build_object(key, _valid_size(head.get("ContentLength"), operation), head)


def _is_valid_key(key: str) -> bool:
    try:
        validate_storage_key(key)
    except ValidationError:
        return False
    return True


def _is_valid_directory(prefix: str) -> bool:
    try:
        return normalize_storage_directory(prefix) == prefix
    except ValidationError:
        return False


def _page_entries(page: dict[str, Any], field: str) -> list[dict[str, Any]]:
    entries = page.get(field) or []
    if not isinstance(entries, list) or not all(isinstance(entry, dict) for entry in entries):
        raise invalid_response("list")
    return entries


def _listed_objects(page: dict[str, Any], directory: str) -> tuple[StorageObject, ...]:
    """Parse the page's objects, skipping keys the contract cannot represent."""
    objects = []
    for entry in _page_entries(page, "Contents"):
        key = entry.get("Key")
        if not isinstance(key, str):
            raise invalid_response("list")
        if key.startswith(directory) and _is_valid_key(key):
            objects.append(_build_object(key, _valid_size(entry.get("Size"), "list"), entry))
    return tuple(objects)


def _listed_directories(page: dict[str, Any], directory: str) -> tuple[str, ...]:
    """Parse the page's sub-directory prefixes, skipping ones the contract cannot represent."""
    directories = []
    for entry in _page_entries(page, "CommonPrefixes"):
        prefix = entry.get("Prefix")
        if not isinstance(prefix, str):
            raise invalid_response("list")
        below = prefix.startswith(directory) and len(prefix) > len(directory)
        if below and _is_valid_directory(prefix):
            directories.append(prefix)
    return tuple(directories)


def _next_cursor(page: dict[str, Any], scope: ListScope) -> str | None:
    if not page.get("IsTruncated"):
        return None
    token = page.get("NextContinuationToken")
    if not isinstance(token, str) or not token:
        raise invalid_response("list")
    return encode_cursor(scope, token)


def _is_directory(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


def _regular_file_size(source: object, operation: str) -> int:
    try:
        info = source.stat() if isinstance(source, Path) else None
    except OSError:
        info = None
    if info is None or not stat.S_ISREG(info.st_mode):
        raise invalid_path(operation)
    return info.st_size


def _require_download_target(destination: object) -> None:
    usable = (
        isinstance(destination, Path)
        and _is_directory(destination.parent)
        and not _is_directory(destination)
    )
    if not usable:
        raise invalid_path("download")


def _create_staging_file(destination: Path) -> IO[bytes]:
    """Create a private (0600) temporary file beside ``destination``, open for writing."""
    try:
        return tempfile.NamedTemporaryFile(
            dir=destination.parent, prefix=_TEMPORARY_PREFIX, suffix=_TEMPORARY_SUFFIX, delete=False
        )
    except OSError:
        pass
    raise invalid_path("download")


def _seal(staging: IO[bytes]) -> int:
    """Flush the staged download to disk, close it and return its size."""
    staging.flush()
    os.fsync(staging.fileno())
    size = os.fstat(staging.fileno()).st_size
    staging.close()
    return size


def _abandon(staging: IO[bytes]) -> None:
    """Close and remove the staging file of a failed or cancelled download."""
    # The staged bytes are discarded either way, so a failed final flush changes nothing.
    with contextlib.suppress(OSError):
        staging.close()
    try:
        Path(staging.name).unlink(missing_ok=True)
    except OSError:
        _logger.warning("A temporary download file could not be removed")


class S3Storage(Storage):
    """Upload, download and list objects of ONE bucket through a boto3 client.

    Obtain it from :meth:`S3StorageController.create_storage`. Each operation runs in a
    worker thread that stops cooperatively when its caller is cancelled or the controller
    closes. After close every operation raises ``storage_closed``.
    """

    def __init__(
        self, client: Any, config: S3StorageConfig, telemetry: TelemetryRecorder | None = None
    ) -> None:
        self._telemetry = telemetry
        self._client = client
        self._bucket = config.bucket
        self._max_object_bytes = config.max_object_bytes
        self._settle_seconds = _settle_limit_seconds(config)
        self._running: dict[asyncio.Future[Any], threading.Event] = {}
        self._closed = False

    async def upload(self, source: Path, key: str) -> StorageObject:
        """Upload the regular file ``source`` to ``key``, replacing any existing object.

        The stored size is checked against the local size observed before sending.
        """
        with observe(
            self._telemetry,
            "storage.upload",
            component="storage_plugin",
            category="storage",
            attributes={"backend": "s3", "operation": "upload"},
        ) as observation:
            validate_storage_key(key)
            result = await self._run("upload", partial(self._upload_blocking, source, key))
            observation.measurements["bytes"] = result.size_bytes
            return result

    async def download(self, key: str, destination: Path) -> StorageObject:
        """Download ``key`` to ``destination``, replacing it atomically with a private (0600) file.

        The parent directory must exist. Data is staged in a private temporary file in that
        directory; no partial destination is ever left behind.
        """
        with observe(
            self._telemetry,
            "storage.download",
            component="storage_plugin",
            category="storage",
            attributes={"backend": "s3", "operation": "download"},
        ) as observation:
            validate_storage_key(key)
            result = await self._run("download", partial(self._download_blocking, key, destination))
            observation.measurements["bytes"] = result.size_bytes
            return result

    async def list(self, query: StorageListQuery) -> StorageListing:
        """Return one page of immediate children, or all descendants for a recursive query."""
        with observe(
            self._telemetry,
            "storage.list",
            component="storage_plugin",
            category="storage",
            attributes={"backend": "s3", "operation": "list"},
        ):
            return await self._run("list", partial(self._list_blocking, query))

    async def presign(self, request: PresignRequest) -> PresignedRequest:
        """Sign ``request`` for this bucket, so someone without credentials can perform it.

        Signing is local and never contacts the endpoint. The returned URL is a bearer
        credential until it expires; never log it.
        """
        with observe(
            self._telemetry,
            "storage.presign",
            component="storage_plugin",
            category="storage",
            attributes={"backend": "s3", "operation": "presign"},
        ):
            if self._closed:
                raise not_ready("storage_closed", "presign")
            return await asyncio.to_thread(presign, self._client, self._bucket, request)

    async def shutdown(self) -> None:
        """Refuse new operations, stop running ones cooperatively and wait for them.

        Called by the controller while closing; the stopped operations fail with
        ``storage_closed``. Re-raises ``CancelledError`` if the wait was cancelled.
        """
        self._closed = True
        for cancel in self._running.values():
            cancel.set()
        if await settle(tuple(self._running), self._settle_seconds):
            raise asyncio.CancelledError

    async def _run(self, operation: str, work: Callable[[threading.Event], _Result]) -> _Result:
        if self._closed:
            raise not_ready("storage_closed", operation)
        cancel = threading.Event()
        worker = start_worker(work, cancel)
        self._running[worker] = cancel
        worker.add_done_callback(self._forget)
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError:
            cancel.set()
            await settle((worker,), self._settle_seconds)
            raise
        except TransferCancelled:
            pass
        raise not_ready("storage_closed", operation)

    def _forget(self, worker: "asyncio.Future[Any]") -> None:
        self._running.pop(worker, None)

    def _enforce_limit(self, size: int, operation: str) -> None:
        if self._max_object_bytes is not None and size > self._max_object_bytes:
            raise limit_exceeded(operation)

    def _head(self, key: str, operation: str, cancel: threading.Event) -> StorageObject:
        request = partial(self._client.head_object, Bucket=self._bucket, Key=key)
        return _object_from_head(key, call_provider(operation, request, cancel), operation)

    def _upload_blocking(self, source: Path, key: str, cancel: threading.Event) -> StorageObject:
        size = _regular_file_size(source, "upload")
        self._enforce_limit(size, "upload")
        raise_if_cancelled(cancel)
        send = partial(
            self._client.upload_file,
            Filename=str(source),
            Bucket=self._bucket,
            Key=key,
            Callback=abort_on_cancel(cancel),
        )
        call_provider("upload", send, cancel)
        raise_if_cancelled(cancel)
        stored = self._head(key, "upload", cancel)
        if stored.size_bytes != size:
            raise size_mismatch("upload")
        return stored

    def _download_blocking(self, key: str, destination: Path, cancel: threading.Event) -> StorageObject:
        _require_download_target(destination)
        stored = self._head(key, "download", cancel)
        self._enforce_limit(stored.size_bytes, "download")
        raise_if_cancelled(cancel)
        staging = _create_staging_file(destination)
        try:
            self._receive(key, staging, cancel)
            if local_io("download", partial(_seal, staging)) != stored.size_bytes:
                raise size_mismatch("download")
            raise_if_cancelled(cancel)
            local_io("download", partial(os.replace, staging.name, destination))
        except BaseException:
            _abandon(staging)
            raise
        return stored

    def _receive(self, key: str, staging: IO[bytes], cancel: threading.Event) -> None:
        receive = partial(
            self._client.download_fileobj,
            Bucket=self._bucket,
            Key=key,
            Fileobj=staging,
            Callback=abort_on_cancel(cancel),
        )
        call_provider("download", receive, cancel)

    def _list_blocking(self, query: StorageListQuery, cancel: threading.Event) -> StorageListing:
        scope = ListScope(self._bucket, query.prefix, query.recursive)
        arguments = self._list_arguments(query, scope)
        page = call_provider("list", partial(self._request_page, arguments), cancel)
        raise_if_cancelled(cancel)
        if not isinstance(page, dict):
            raise invalid_response("list")
        return StorageListing(
            directory=scope.directory,
            objects=_listed_objects(page, scope.directory),
            directories=_listed_directories(page, scope.directory),
            next_cursor=_next_cursor(page, scope),
        )

    def _list_arguments(self, query: StorageListQuery, scope: ListScope) -> dict[str, Any]:
        arguments: dict[str, Any] = {"Bucket": self._bucket, "MaxKeys": query.limit}
        if scope.directory:
            arguments["Prefix"] = scope.directory
        if not query.recursive:
            arguments["Delimiter"] = _DIRECTORY_SEPARATOR
        if query.cursor is not None:
            arguments["ContinuationToken"] = decode_cursor(scope, query.cursor)
        return arguments

    def _request_page(self, arguments: dict[str, Any]) -> Any:
        """Request one page; a continuation token the service refuses is an invalid cursor."""
        try:
            return self._client.list_objects_v2(**arguments)
        except Exception as error:
            refused = "ContinuationToken" in arguments and s3_error_code(error) == _REFUSED_TOKEN_CODE
            if not refused:
                raise
        raise invalid_cursor()


def _checked_config(config: object) -> S3StorageConfig:
    if not isinstance(config, S3StorageConfig):
        raise ValidationError(
            "invalid_storage_config", "Expected an S3 storage configuration", {"field": "config"}
        )
    return config


def _bucket_creation_arguments(config: S3StorageConfig) -> dict[str, Any]:
    arguments: dict[str, Any] = {"Bucket": config.bucket}
    if config.region != _DEFAULT_REGION:
        arguments["CreateBucketConfiguration"] = {"LocationConstraint": config.region}
    return arguments


def _bucket_present(client: Any, bucket: str, cancel: threading.Event) -> bool:
    try:
        call_provider(_CREATE, partial(client.head_bucket, Bucket=bucket), cancel)
    except NotFoundError:
        return False
    return True


def _create_bucket_unless_owned(client: Any, arguments: dict[str, Any]) -> None:
    """Create a bucket; one this account already owns, such as a concurrent creation, is success."""
    try:
        client.create_bucket(**arguments)
    except Exception as error:
        if s3_error_code(error) != _OWNED_BUCKET_CODE:
            raise


def _log_failure(failure: KhaiError) -> None:
    """Record why no Storage was created, using only the error's safe code and details."""
    _logger.warning(
        "S3 storage was not created: %s (retryable=%s, details=%s)",
        failure.code,
        failure.info.retryable,
        dict(failure.detail),
    )


class S3StorageController(StorageController):
    """Create the Storage of one S3-compatible bucket from a configuration, and release it.

    :meth:`create_storage` validates the configuration, creates the bucket if it is
    absent, rechecks that it can be listed and returns the :class:`S3Storage`. A
    storage failure returns ``None`` and is logged at WARNING with its code only.
    Calls are serialized; a cancelled call returns once its worker thread has finished
    and closes any client that thread built. ``client_factory`` replaces the default
    boto3 client builder, mainly for tests.
    """

    def __init__(
        self, *, client_factory: S3ClientFactory | None = None, telemetry: TelemetryRecorder | None = None
    ) -> None:
        self._telemetry = telemetry
        self._client_factory = client_factory or build_boto3_client
        self._lock = asyncio.Lock()
        self._config: S3StorageConfig | None = None
        self._storage: S3Storage | None = None
        self._client: Any = None

    async def create_storage(self, config: StorageConfig) -> Storage | None:
        """Validate ``config``, create its bucket if absent, verify listing access, return the Storage.

        Returns ``None`` on any storage failure. While a Storage exists, an equal
        configuration returns it and a different one returns ``None`` until
        :meth:`close`. An existing bucket is never modified; one owned by someone else
        is a failure.
        """
        with observe(
            self._telemetry,
            "storage.initialize",
            component="storage_controller",
            category="storage",
            attributes={"backend": "s3"},
        ) as observation:
            async with self._lock:
                try:
                    return await self._create(_checked_config(config))
                except KhaiError as failure:
                    observation.outcome = "failure"
                    observation.attributes["error_code"] = failure.code
                    _log_failure(failure)
                    return None

    async def close(self) -> None:
        """Stop in-flight operations and release the client; idempotent.

        Operations still running fail with ``storage_closed``, and a Storage obtained
        earlier raises ``storage_closed`` for every later call. :meth:`create_storage`
        may be called again afterwards.
        """
        async with self._lock:
            storage, self._storage = self._storage, None
            client, self._client = self._client, None
            self._config = None
            try:
                if storage is not None:
                    await storage.shutdown()
            finally:
                if client is not None:
                    await asyncio.to_thread(close_client, client)

    async def _create(self, config: S3StorageConfig) -> S3Storage:
        if self._storage is not None:
            if config == self._config:
                return self._storage
            raise not_ready("storage_already_initialized", _CREATE)
        open_ready = partial(self._open_ready_client, config)
        self._client = await run_cooperatively(open_ready, _settle_limit_seconds(config), close_client)
        self._config = config
        self._storage = S3Storage(self._client, config, telemetry=self._telemetry)
        return self._storage

    def _open_ready_client(self, config: S3StorageConfig, cancel: threading.Event) -> Any:
        """Build a client, create the bucket if absent and recheck listing access with it."""
        client = call_provider(_CREATE, partial(self._client_factory, config), cancel)
        try:
            if not _bucket_present(client, config.bucket, cancel):
                create = partial(_create_bucket_unless_owned, client, _bucket_creation_arguments(config))
                call_provider(_CREATE, create, cancel)
            probe = partial(client.list_objects_v2, Bucket=config.bucket, MaxKeys=1)
            call_provider(_CREATE, probe, cancel)
            # Close here too: the caller may have stopped waiting and its event loop may be gone.
            raise_if_cancelled(cancel)
        except BaseException:
            close_client(client)
            raise
        return client
