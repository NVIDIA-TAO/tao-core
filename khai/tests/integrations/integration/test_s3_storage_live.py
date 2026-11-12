# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live S3 storage tests against a real S3-compatible endpoint.

The module skips unless boto3 is importable and all four environment variables are set:
KHAI_S3_TEST_ENDPOINT, KHAI_S3_TEST_ACCESS_KEY_ID, KHAI_S3_TEST_SECRET_ACCESS_KEY and
KHAI_S3_TEST_BUCKET. Nothing here is hardcoded and the values are never printed.

The tests only create objects under a prefix unique to the test (inside the configured
bucket) and temporary buckets named ``khai-it-<12 hex>``. Fixtures delete exactly those and
assert that nothing is left behind. The configured bucket itself is never emptied or
removed, and it is never listed at its root.

These tests talk to a network server, so they are not held to the 100 ms budget of unit tests.
"""

import asyncio
import base64
import contextlib
import functools
import logging
import os
import socket
import stat
import threading
import time
import traceback
import uuid
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest

from khai.core.contracts.storage_objects import StorageListing, StorageListQuery
from khai.core.errors import ConflictError, KhaiError, NotFoundError, ValidationError
from khai.integrations.storage.s3 import (
    RedactedSecret,
    S3Storage,
    S3StorageConfig,
    S3StorageController,
    build_boto3_client,
)

pytest.importorskip("boto3")

_ENDPOINT_VARIABLE = "KHAI_S3_TEST_ENDPOINT"
_KEY_ID_VARIABLE = "KHAI_S3_TEST_ACCESS_KEY_ID"
_SECRET_VARIABLE = "KHAI_S3_TEST_SECRET_ACCESS_KEY"
_BUCKET_VARIABLE = "KHAI_S3_TEST_BUCKET"
_REQUIRED_VARIABLES = (_ENDPOINT_VARIABLE, _KEY_ID_VARIABLE, _SECRET_VARIABLE, _BUCKET_VARIABLE)
_UNSET_VARIABLES = [name for name in _REQUIRED_VARIABLES if not os.environ.get(name)]

pytestmark = pytest.mark.skipif(
    bool(_UNSET_VARIABLES), reason="live S3 endpoint not configured: " + ", ".join(_UNSET_VARIABLES)
)

_RUN_ROOT = "khai-it/"
_TEMP_BUCKET_PREFIX = "khai-it-"
_MIB = 1024 * 1024
_MULTIPART_BYTES = 9 * _MIB + 123
_CANCEL_TRANSFER_BYTES = 20 * _MIB
_GATE_TIMEOUT_SECONDS = 20.0
_CANCEL_PROPAGATION_SECONDS = 0.05
_CANCEL_WIND_DOWN_SECONDS = 5.0
_UNREACHABLE_DEADLINE_SECONDS = 10.0
_PAGE_GUARD = 50
_MISSING_BUCKET_CODES = frozenset({"404", "NoSuchBucket", "NotFound"})


@dataclass(frozen=True)
class LiveEndpoint:
    url: str = field(repr=False)
    access_key_id: str = field(repr=False)
    secret_access_key: RedactedSecret
    bucket: str

    @classmethod
    def from_environment(cls) -> "LiveEndpoint":
        return cls(
            url=os.environ[_ENDPOINT_VARIABLE],
            access_key_id=os.environ[_KEY_ID_VARIABLE],
            secret_access_key=RedactedSecret(os.environ[_SECRET_VARIABLE]),
            bucket=os.environ[_BUCKET_VARIABLE],
        )

    def sensitive_values(self) -> dict[str, str]:
        """Return the values that must never appear in an error, keyed by a safe label."""
        return {
            "endpoint_url": self.url,
            "endpoint_host": urlsplit(self.url).hostname or self.url,
            "access_key_id": self.access_key_id,
            "secret_access_key": self.secret_access_key.reveal(),
        }


def run_async(test: Callable[..., Any]) -> Callable[..., None]:
    """Run an async test on its own event loop, keeping its fixture signature."""

    @functools.wraps(test)
    def wrapper(*args: Any, **kwargs: Any) -> None:
        asyncio.run(test(*args, **kwargs))

    return wrapper


def _build_admin_client(endpoint: LiveEndpoint) -> Any:
    import boto3
    from botocore.config import Config

    return boto3.session.Session(
        aws_access_key_id=endpoint.access_key_id,
        aws_secret_access_key=endpoint.secret_access_key.reveal(),
        region_name="us-east-1",
    ).client(
        "s3",
        endpoint_url=endpoint.url,
        config=Config(s3={"addressing_style": "path"}, retries={"max_attempts": 3, "mode": "standard"}),
    )


def _is_missing_bucket(error: Exception) -> bool:
    code = getattr(error, "response", {}).get("Error", {}).get("Code")
    return code in _MISSING_BUCKET_CODES


def bucket_exists(admin: Any, bucket: str) -> bool:
    try:
        admin.head_bucket(Bucket=bucket)
    except Exception as error:
        if _is_missing_bucket(error):
            return False
        raise
    return True


def remote_keys(admin: Any, bucket: str, prefix: str) -> list[str]:
    pages = admin.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
    return [item["Key"] for page in pages for item in page.get("Contents", ())]


def pending_uploads(admin: Any, bucket: str, prefix: str) -> list[tuple[str, str]]:
    response = admin.list_multipart_uploads(Bucket=bucket, Prefix=prefix)
    return [(item["Key"], item["UploadId"]) for item in response.get("Uploads", ())]


def purge_prefix(admin: Any, bucket: str, prefix: str) -> None:
    for key, upload_id in pending_uploads(admin, bucket, prefix):
        admin.abort_multipart_upload(Bucket=bucket, Key=key, UploadId=upload_id)
    for key in remote_keys(admin, bucket, prefix):
        admin.delete_object(Bucket=bucket, Key=key)


def discard_temporary_bucket(admin: Any, bucket: str) -> None:
    """Delete a bucket this module created; refuses any name outside the temporary namespace."""
    if not bucket.startswith(_TEMP_BUCKET_PREFIX):
        raise RuntimeError("refusing to delete a bucket this module did not create")
    if not bucket_exists(admin, bucket):
        return
    purge_prefix(admin, bucket, "")
    admin.delete_bucket(Bucket=bucket)


def error_text(error: BaseException) -> str:
    info = error.info if isinstance(error, KhaiError) else ""
    return "\n".join((repr(error), str(error), repr(info), "".join(traceback.format_exception(error))))


def assert_values_not_exposed(error: BaseException, values: Mapping[str, str]) -> None:
    text = error_text(error)
    exposed = [label for label, value in values.items() if value in text]
    if exposed:
        pytest.fail("error text exposes configured values: " + ", ".join(exposed))


def write_bytes(path: Path, content: bytes) -> Path:
    path.write_bytes(content)
    return path


def seed_files(directory: Path) -> Path:
    return write_bytes(directory / "seed.bin", b"seed-content")


@dataclass
class LiveBucket:
    endpoint: LiveEndpoint
    admin: Any
    prefix: str

    def key(self, name: str) -> str:
        return self.prefix + name

    def keys(self) -> list[str]:
        return remote_keys(self.admin, self.endpoint.bucket, self.prefix)

    def config(self, **overrides: Any) -> S3StorageConfig:
        settings: dict[str, Any] = {
            "endpoint_url": self.endpoint.url,
            "bucket": self.endpoint.bucket,
            "access_key_id": self.endpoint.access_key_id,
            "secret_access_key": self.endpoint.secret_access_key,
        }
        settings.update(overrides)
        return S3StorageConfig(**settings)

    @contextlib.asynccontextmanager
    async def storage(
        self, client_factory: Callable[[S3StorageConfig], Any] | None = None, **overrides: Any
    ) -> AsyncIterator[S3Storage]:
        """Drive the real lifecycle: create the Storage, yield it, close."""
        controller = S3StorageController(client_factory=client_factory)
        storage = await controller.create_storage(self.config(**overrides))
        assert storage is not None, "create_storage failed; see the logged code"
        try:
            yield storage
        finally:
            await controller.close()


@pytest.fixture(scope="module")
def endpoint() -> LiveEndpoint:
    return LiveEndpoint.from_environment()


@pytest.fixture(scope="module")
def admin(endpoint: LiveEndpoint) -> Any:
    client = _build_admin_client(endpoint)
    yield client
    client.close()


@pytest.fixture(scope="module")
def run_prefix(endpoint: LiveEndpoint, admin: Any) -> Iterator[str]:
    prefix = f"{_RUN_ROOT}{uuid.uuid4().hex}/"
    yield prefix
    purge_prefix(admin, endpoint.bucket, prefix)
    assert remote_keys(admin, endpoint.bucket, prefix) == []
    assert pending_uploads(admin, endpoint.bucket, prefix) == []


@pytest.fixture
def live(endpoint: LiveEndpoint, admin: Any, run_prefix: str) -> Iterator[LiveBucket]:
    bucket = LiveBucket(endpoint, admin, f"{run_prefix}{uuid.uuid4().hex[:8]}/")
    yield bucket
    purge_prefix(admin, endpoint.bucket, bucket.prefix)
    assert bucket.keys() == []
    assert pending_uploads(admin, endpoint.bucket, bucket.prefix) == []


@pytest.fixture
def temp_bucket(admin: Any) -> Iterator[str]:
    name = f"{_TEMP_BUCKET_PREFIX}{uuid.uuid4().hex[:12]}"
    yield name
    discard_temporary_bucket(admin, name)
    assert not bucket_exists(admin, name)


async def listing_pages(storage: S3Storage, query: StorageListQuery) -> list[StorageListing]:
    """Follow next_cursor until the listing is complete."""
    pages: list[StorageListing] = []
    cursor = None
    while len(pages) < _PAGE_GUARD:
        page = await storage.list(
            StorageListQuery(
                directory=query.directory, recursive=query.recursive, limit=query.limit, cursor=cursor
            )
        )
        pages.append(page)
        cursor = page.next_cursor
        if cursor is None:
            return pages
    pytest.fail("listing did not terminate")


def keys_of(*listings: StorageListing) -> list[str]:
    return [item.key for listing in listings for item in listing.objects]


def directories_of(*listings: StorageListing) -> list[str]:
    return [name for listing in listings for name in listing.directories]


async def seed_tree(
    storage: S3Storage, live: LiveBucket, directory: Path, names: tuple[str, ...]
) -> None:
    source = seed_files(directory)
    for name in names:
        await storage.upload(source, live.key(name))


def assert_code(failure: pytest.ExceptionInfo[BaseException], code: str) -> None:
    assert isinstance(failure.value, KhaiError)
    assert failure.value.code == code


def local_files(directory: Path) -> list[str]:
    return sorted(item.name for item in directory.iterdir())


# --------------------------------------------------------------------------- lifecycle


@run_async
async def test_controller_runs_the_full_lifecycle(live, tmp_path):
    source = write_bytes(tmp_path / "in.bin", b"lifecycle")
    controller = S3StorageController()
    storage = await controller.create_storage(live.config())
    assert storage is not None
    try:
        assert await controller.create_storage(live.config()) is storage
        assert await controller.create_storage(live.config(max_object_bytes=1)) is None
        stored = await storage.upload(source, live.key("lifecycle.bin"))
        assert stored.size_bytes == len(b"lifecycle")
    finally:
        await controller.close()
    await controller.close()

    with pytest.raises(ConflictError) as after_close:
        await storage.list(StorageListQuery(directory=live.prefix))
    assert_code(after_close, "storage_closed")

    second = await controller.create_storage(live.config())
    try:
        assert second is not None and second is not storage
        listing = await second.list(StorageListQuery(directory=live.prefix))
        assert keys_of(listing) == [live.key("lifecycle.bin")]
    finally:
        await controller.close()


@run_async
async def test_create_storage_uses_the_existing_bucket(live):
    async with live.storage() as storage:
        listing = await storage.list(StorageListQuery(directory=live.prefix))
    assert listing.directory == live.prefix
    assert listing.objects == () and listing.directories == () and listing.next_cursor is None


@run_async
async def test_create_storage_creates_a_missing_bucket_and_reuses_it_later(
    live, admin, temp_bucket, tmp_path
):
    source = write_bytes(tmp_path / "in.bin", b"in a brand new bucket")
    assert not bucket_exists(admin, temp_bucket)

    async with live.storage(bucket=temp_bucket) as storage:
        assert bucket_exists(admin, temp_bucket)
        assert (await storage.list(StorageListQuery())).objects == ()
        stored = await storage.upload(source, "root-file.txt")
    async with live.storage(bucket=temp_bucket) as storage:
        listing = await storage.list(StorageListQuery())

    assert [(item.key, item.size_bytes) for item in listing.objects] == [
        ("root-file.txt", stored.size_bytes)
    ]


@run_async
async def test_create_storage_on_an_existing_bucket_leaves_its_contents_alone(live, tmp_path):
    source = write_bytes(tmp_path / "in.bin", b"already here")
    async with live.storage() as storage:
        before = await storage.upload(source, live.key("keep.txt"))

    async with live.storage() as storage:
        listing = await storage.list(StorageListQuery(directory=live.prefix))

    assert [(item.key, item.etag) for item in listing.objects] == [(before.key, before.etag)]


# ------------------------------------------------------------------------ failure mapping


def capture_warnings(caplog: pytest.LogCaptureFixture) -> pytest.LogCaptureFixture:
    caplog.set_level(logging.WARNING, logger="khai.integrations.storage")
    return caplog


def assert_log_hides(log: str, values: Mapping[str, str]) -> None:
    exposed = [label for label, value in values.items() if value in log]
    if exposed:
        pytest.fail("log exposes configured values: " + ", ".join(exposed))


@pytest.mark.parametrize("wrong_field", ["secret_access_key", "access_key_id"])
@run_async
async def test_wrong_credentials_return_none_and_log_only_the_code(live, caplog, wrong_field):
    log = capture_warnings(caplog)
    wrong_value = "wrong-" + uuid.uuid4().hex
    controller = S3StorageController()

    assert await controller.create_storage(live.config(**{wrong_field: wrong_value})) is None

    assert "storage_access_denied (retryable=False" in log.text
    assert_log_hides(log.text, {**live.endpoint.sensitive_values(), "wrong": wrong_value})
    await controller.close()


def _closed_local_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@run_async
async def test_unreachable_endpoint_promptly_returns_none_with_a_retryable_code(live, caplog):
    log = capture_warnings(caplog)
    port = _closed_local_port()
    config = live.config(
        endpoint_url=f"http://127.0.0.1:{port}", connect_timeout_seconds=1, max_attempts=2
    )
    controller = S3StorageController()
    started = time.monotonic()

    assert await controller.create_storage(config) is None

    assert time.monotonic() - started < _UNREACHABLE_DEADLINE_SECONDS
    assert "storage_unavailable (retryable=True" in log.text
    assert_log_hides(log.text, {"endpoint_port": str(port)})
    await controller.close()


# ---------------------------------------------------------------------------- transfers


@pytest.mark.parametrize(
    "size", [len(b"small payload"), 0, _MULTIPART_BYTES], ids=["small", "empty", "multipart"]
)
@run_async
async def test_round_trip_is_byte_exact(live, tmp_path, size):
    content = b"small payload" if size == len(b"small payload") else os.urandom(size)
    source = write_bytes(tmp_path / "source.bin", content)
    destination = tmp_path / "out" / "copy.bin"
    destination.parent.mkdir()
    key = live.key("round/trip.bin")

    async with live.storage() as storage:
        uploaded = await storage.upload(source, key)
        downloaded = await storage.download(key, destination)

    assert destination.read_bytes() == content
    assert stat.S_IMODE(destination.stat().st_mode) == 0o600
    assert local_files(destination.parent) == ["copy.bin"]
    assert uploaded.key == downloaded.key == key
    assert uploaded.size_bytes == downloaded.size_bytes == size
    assert uploaded.etag and uploaded.etag == downloaded.etag
    assert uploaded.last_modified is not None and uploaded.last_modified.endswith("Z")
    assert live.admin.head_object(Bucket=live.endpoint.bucket, Key=key)["ContentLength"] == size


@pytest.mark.parametrize(
    "name",
    [
        "nested/a/b/c/deep.txt",
        "dir with space/file name.txt",
        "unicode/файл-é-日本語.txt",
        "special/plus+percent%25 hash#question?.txt",
    ],
    ids=["nested", "space", "unicode", "special-characters"],
)
@run_async
async def test_awkward_keys_round_trip_and_list_back_exactly(live, tmp_path, name):
    content = name.encode()
    source = write_bytes(tmp_path / "source.bin", content)
    destination = tmp_path / "copy.bin"
    key = live.key(name)

    async with live.storage() as storage:
        await storage.upload(source, key)
        await storage.download(key, destination)
        listing = await storage.list(StorageListQuery(directory=live.prefix, recursive=True))

    assert destination.read_bytes() == content
    assert keys_of(listing) == [key]


@run_async
async def test_upload_replaces_an_existing_object(live, tmp_path):
    first = write_bytes(tmp_path / "first.bin", b"first version")
    second = write_bytes(tmp_path / "second.bin", b"the much longer second version")
    destination = tmp_path / "copy.bin"
    key = live.key("replace.bin")

    async with live.storage() as storage:
        original = await storage.upload(first, key)
        replacement = await storage.upload(second, key)
        await storage.download(key, destination)
        listing = await storage.list(StorageListQuery(directory=live.prefix))

    assert destination.read_bytes() == second.read_bytes()
    assert replacement.etag != original.etag
    assert [(item.key, item.size_bytes) for item in listing.objects] == [(key, second.stat().st_size)]


@run_async
async def test_download_replaces_an_existing_local_file(live, tmp_path):
    source = write_bytes(tmp_path / "source.bin", b"fresh remote content")
    destination = write_bytes(tmp_path / "copy.bin", b"stale local content that is longer")
    key = live.key("fresh.bin")

    async with live.storage() as storage:
        await storage.upload(source, key)
        await storage.download(key, destination)

    assert destination.read_bytes() == b"fresh remote content"
    assert local_files(tmp_path) == ["copy.bin", "source.bin"]


@run_async
async def test_download_of_a_missing_key_leaves_no_file_and_keeps_an_existing_one(live, tmp_path):
    fresh_directory = tmp_path / "fresh"
    fresh_directory.mkdir()
    kept = write_bytes(tmp_path / "kept.bin", b"must survive")

    async with live.storage() as storage:
        with pytest.raises(NotFoundError) as into_fresh:
            await storage.download(live.key("absent.bin"), fresh_directory / "copy.bin")
        with pytest.raises(NotFoundError) as over_existing:
            await storage.download(live.key("absent.bin"), kept)

    assert_code(into_fresh, "storage_object_not_found")
    assert_code(over_existing, "storage_object_not_found")
    assert local_files(fresh_directory) == []
    assert kept.read_bytes() == b"must survive"
    assert local_files(tmp_path) == ["fresh", "kept.bin"]


@run_async
async def test_object_size_limit_applies_to_uploads_and_downloads(live, tmp_path):
    limit = 10
    within = write_bytes(tmp_path / "within.bin", b"x" * limit)
    above = write_bytes(tmp_path / "above.bin", b"x" * (limit + 1))
    destination_directory = tmp_path / "out"
    destination_directory.mkdir()

    async with live.storage() as unlimited:
        await unlimited.upload(above, live.key("above.bin"))
    async with live.storage(max_object_bytes=limit) as limited:
        stored = await limited.upload(within, live.key("within.bin"))
        with pytest.raises(ValidationError) as oversize_upload:
            await limited.upload(above, live.key("rejected.bin"))
        with pytest.raises(ValidationError) as oversize_download:
            await limited.download(live.key("above.bin"), destination_directory / "above.bin")
        boundary = await limited.download(live.key("within.bin"), destination_directory / "within.bin")

    assert stored.size_bytes == boundary.size_bytes == limit
    assert_code(oversize_upload, "storage_limit_exceeded")
    assert_code(oversize_download, "storage_limit_exceeded")
    assert sorted(live.keys()) == [live.key("above.bin"), live.key("within.bin")]
    assert local_files(destination_directory) == ["within.bin"]


@pytest.mark.parametrize("key", ["/leading", "trailing/", "a/../b", "a//b", ""], ids=str)
@run_async
async def test_invalid_keys_are_rejected_before_any_transfer(live, tmp_path, key):
    source = seed_files(tmp_path)
    async with live.storage() as storage:
        with pytest.raises(ValidationError) as upload:
            await storage.upload(source, key)
        with pytest.raises(ValidationError) as download:
            await storage.download(key, tmp_path / "copy.bin")
    assert_code(upload, "invalid_storage_key")
    assert_code(download, "invalid_storage_key")
    assert live.keys() == []
    assert local_files(tmp_path) == ["seed.bin"]


@run_async
async def test_invalid_local_paths_are_rejected(live, tmp_path):
    key = live.key("paths.bin")
    seeded = seed_files(tmp_path)
    async with live.storage() as storage:
        await storage.upload(seeded, key)
        failures = []
        for call in (
            storage.upload(tmp_path / "missing.bin", live.key("other.bin")),
            storage.upload(tmp_path, live.key("other.bin")),
            storage.download(key, tmp_path / "no-such-parent" / "copy.bin"),
            storage.download(key, tmp_path),
        ):
            with pytest.raises(ValidationError) as failure:
                await call
            failures.append(failure.value.code)
    assert failures == ["invalid_storage_path"] * 4
    assert live.keys() == [key]
    assert local_files(tmp_path) == ["seed.bin"]


# ------------------------------------------------------------------------------ listing

_TREE = ("a.txt", "b.txt", "sub/c.txt", "sub/deeper/d.txt", "other/e.txt")


@run_async
async def test_non_recursive_listing_returns_immediate_files_and_sub_directories(live, tmp_path):
    async with live.storage() as storage:
        await seed_tree(storage, live, tmp_path, _TREE)
        top = await storage.list(StorageListQuery(directory=live.prefix))
        sub = await storage.list(StorageListQuery(directory=live.key("sub/")))
        unslashed = await storage.list(StorageListQuery(directory=live.key("sub")))

    assert top.directory == live.prefix
    assert keys_of(top) == [live.key("a.txt"), live.key("b.txt")]
    assert directories_of(top) == [live.key("other/"), live.key("sub/")]
    assert top.next_cursor is None
    assert all(item.size_bytes == len(b"seed-content") and item.etag for item in top.objects)
    assert all(item.last_modified.endswith("Z") for item in top.objects)
    assert keys_of(sub) == [live.key("sub/c.txt")]
    assert directories_of(sub) == [live.key("sub/deeper/")]
    assert unslashed == sub


@run_async
async def test_recursive_listing_returns_every_object_under_the_directory(live, tmp_path):
    async with live.storage() as storage:
        await seed_tree(storage, live, tmp_path, _TREE)
        everything = await storage.list(StorageListQuery(directory=live.prefix, recursive=True))
        below_sub = await storage.list(StorageListQuery(directory=live.key("sub/"), recursive=True))

    assert keys_of(everything) == sorted(live.key(name) for name in _TREE)
    assert directories_of(everything) == []
    assert keys_of(below_sub) == [live.key("sub/c.txt"), live.key("sub/deeper/d.txt")]


@run_async
async def test_listing_an_empty_directory_is_empty_and_complete(live, tmp_path):
    async with live.storage() as storage:
        await seed_tree(storage, live, tmp_path, ("a.txt",))
        for recursive in (False, True):
            listing = await storage.list(
                StorageListQuery(directory=live.key("nothing-here/"), recursive=recursive)
            )
            assert listing.objects == () and listing.directories == () and listing.next_cursor is None


@pytest.mark.parametrize("recursive", [False, True], ids=["immediate", "recursive"])
@run_async
async def test_pagination_with_limit_one_matches_the_unpaginated_listing(live, tmp_path, recursive):
    async with live.storage() as storage:
        await seed_tree(storage, live, tmp_path, _TREE)
        whole = await storage.list(StorageListQuery(directory=live.prefix, recursive=recursive))
        pages = await listing_pages(
            storage, StorageListQuery(directory=live.prefix, recursive=recursive, limit=1)
        )

    assert len(pages) > 1
    assert all(len(page.objects) + len(page.directories) <= 1 for page in pages)
    assert all(page.next_cursor for page in pages[:-1]) and pages[-1].next_cursor is None
    assert keys_of(*pages) == keys_of(whole)
    assert directories_of(*pages) == directories_of(whole)


@run_async
async def test_pagination_matches_the_recursive_listing_for_a_wider_tree(live, tmp_path):
    names = tuple(f"bulk/item-{number:02d}.txt" for number in range(7))
    async with live.storage() as storage:
        await seed_tree(storage, live, tmp_path, names)
        whole = await storage.list(StorageListQuery(directory=live.prefix, recursive=True))
        pages = await listing_pages(
            storage, StorageListQuery(directory=live.prefix, recursive=True, limit=3)
        )

    assert len(pages) == 3
    assert [len(page.objects) for page in pages] == [3, 3, 1]
    assert keys_of(*pages) == keys_of(whole) == [live.key(name) for name in names]


@run_async
async def test_a_cursor_stays_valid_when_only_the_page_size_changes(live, tmp_path):
    async with live.storage() as storage:
        await seed_tree(storage, live, tmp_path, _TREE)
        first = await storage.list(StorageListQuery(directory=live.prefix, recursive=True, limit=1))
        rest = await storage.list(
            StorageListQuery(directory=live.prefix, recursive=True, limit=10, cursor=first.next_cursor)
        )

    assert keys_of(first, rest) == sorted(live.key(name) for name in _TREE)
    assert rest.next_cursor is None


@run_async
async def test_directory_markers_are_never_returned_as_objects(live, tmp_path):
    marker = live.key("marker/")
    live.admin.put_object(Bucket=live.endpoint.bucket, Key=marker, Body=b"")
    async with live.storage() as storage:
        await storage.upload(seed_files(tmp_path), live.key("marker/inner.txt"))
        immediate = await storage.list(StorageListQuery(directory=live.prefix))
        recursive = await storage.list(StorageListQuery(directory=live.prefix, recursive=True))
        inside = await storage.list(StorageListQuery(directory=marker, recursive=True))

    assert keys_of(immediate) == []
    assert directories_of(immediate) == [marker]
    assert keys_of(recursive) == [live.key("marker/inner.txt")]
    assert keys_of(inside) == [live.key("marker/inner.txt")]


@run_async
async def test_misused_or_malformed_cursors_are_rejected(live, tmp_path):
    async with live.storage() as storage:
        await seed_tree(storage, live, tmp_path, _TREE)
        first = await storage.list(StorageListQuery(directory=live.prefix, recursive=True, limit=1))
        cursor = first.next_cursor
        misuses = {
            "other recursion mode": StorageListQuery(
                directory=live.prefix, recursive=False, cursor=cursor
            ),
            "other directory": StorageListQuery(
                directory=live.key("sub/"), recursive=True, cursor=cursor
            ),
            "garbage": StorageListQuery(directory=live.prefix, recursive=True, cursor="not a cursor"),
        }
        for label, query in misuses.items():
            with pytest.raises(ValidationError) as failure:
                await storage.list(query)
            assert failure.value.code == "invalid_storage_cursor", label


def _with_token(cursor: str, token: str) -> str:
    """Return ``cursor`` with its continuation token replaced, everything else unchanged."""
    fields = base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4)).decode().split("\x00")
    fields[-1] = token
    return base64.urlsafe_b64encode("\x00".join(fields).encode()).decode().rstrip("=")


@run_async
async def test_an_edited_cursor_token_never_leaves_the_queried_directory(live, tmp_path):
    async with live.storage() as storage:
        await seed_tree(storage, live, tmp_path, _TREE)
        first = await storage.list(StorageListQuery(directory=live.key("sub/"), recursive=True, limit=1))
        listings = []
        for token in ("not-a-real-token", "zzzz", ""):
            edited = _with_token(first.next_cursor, token)
            query = StorageListQuery(directory=live.key("sub/"), recursive=True, cursor=edited)
            try:
                listings.append(await storage.list(query))
            except ValidationError as refused:
                assert refused.code == "invalid_storage_cursor"

    for listing in listings:
        assert all(key.startswith(live.key("sub/")) for key in keys_of(listing))


# ---------------------------------------------------------------------------- cancellation


class _TransferGate:
    """Pauses every transfer progress callback until the test releases it.

    While the first callback is paused it records the names and modes of the files in
    ``watched``, so a test can see what a transfer exposes on disk mid-flight.
    """

    def __init__(self, watched: Path | None = None) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.watched = watched
        self.seen_mid_transfer: dict[str, int] = {}

    def wrap(self, callback: Callable[[int], None]) -> Callable[[int], None]:
        def gated(transferred: int) -> None:
            if not self.started.is_set() and self.watched is not None:
                self.seen_mid_transfer = {
                    entry.name: stat.S_IMODE(entry.stat().st_mode) for entry in self.watched.iterdir()
                }
            self.started.set()
            self.release.wait(_GATE_TIMEOUT_SECONDS)
            callback(transferred)

        return gated


class _GatedClient:
    """The real boto3 client, except that file transfers pause inside their progress callback."""

    def __init__(self, client: Any, gate: _TransferGate) -> None:
        self._client = client
        self._gate = gate

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)

    def upload_file(self, **arguments: Any) -> Any:
        return self._client.upload_file(**self._gated(arguments))

    def download_fileobj(self, **arguments: Any) -> Any:
        return self._client.download_fileobj(**self._gated(arguments))

    def _gated(self, arguments: dict[str, Any]) -> dict[str, Any]:
        return {**arguments, "Callback": self._gate.wrap(arguments["Callback"])}


def _gated_factory(gate: _TransferGate) -> Callable[[S3StorageConfig], Any]:
    return lambda config: _GatedClient(build_boto3_client(config), gate)


async def cancel_once_transferring(transfer: "asyncio.Task[Any]", gate: _TransferGate) -> float:
    """Cancel ``transfer`` while its first progress callback is paused; return the wind-down time."""
    assert await asyncio.to_thread(gate.started.wait, _GATE_TIMEOUT_SECONDS)
    transfer.cancel()
    await asyncio.sleep(_CANCEL_PROPAGATION_SECONDS)
    cancelled_at = time.monotonic()
    gate.release.set()
    with pytest.raises(asyncio.CancelledError):
        await transfer
    return time.monotonic() - cancelled_at


@run_async
async def test_cancelled_multipart_upload_leaves_no_remote_object_or_pending_upload(live, tmp_path):
    source = write_bytes(tmp_path / "large.bin", os.urandom(_CANCEL_TRANSFER_BYTES))
    key = live.key("cancelled-upload.bin")
    gate = _TransferGate()
    async with live.storage(client_factory=_gated_factory(gate)) as storage:
        transfer = asyncio.ensure_future(storage.upload(source, key))
        wind_down = await cancel_once_transferring(transfer, gate)
        # CancelledError arrives only after the worker aborted the multipart upload.
        pending_when_cancelled = pending_uploads(live.admin, live.endpoint.bucket, live.prefix)

    assert wind_down < _CANCEL_WIND_DOWN_SECONDS
    assert pending_when_cancelled == []
    assert live.keys() == []


@run_async
async def test_download_stages_in_a_private_file_beside_the_destination(live, tmp_path):
    source = write_bytes(tmp_path / "large.bin", os.urandom(_MULTIPART_BYTES))
    key = live.key("private-staging.bin")
    destination_directory = tmp_path / "out"
    destination_directory.mkdir()
    async with live.storage() as storage:
        await storage.upload(source, key)

    gate = _TransferGate(watched=destination_directory)
    gate.release.set()
    async with live.storage(client_factory=_gated_factory(gate)) as storage:
        await storage.download(key, destination_directory / "copy.bin")

    ((staged_name, staged_mode),) = gate.seen_mid_transfer.items()
    assert staged_name.startswith(".khai-download-") and staged_mode == 0o600
    assert local_files(destination_directory) == ["copy.bin"]
    assert (destination_directory / "copy.bin").read_bytes() == source.read_bytes()


@run_async
async def test_close_stops_an_in_flight_upload_which_fails_as_closed(live, tmp_path):
    source = write_bytes(tmp_path / "large.bin", os.urandom(_CANCEL_TRANSFER_BYTES))
    gate = _TransferGate()
    controller = S3StorageController(client_factory=_gated_factory(gate))
    storage = await controller.create_storage(live.config())
    assert storage is not None
    transfer = asyncio.ensure_future(storage.upload(source, live.key("closed-mid-upload.bin")))
    assert await asyncio.to_thread(gate.started.wait, _GATE_TIMEOUT_SECONDS)
    closing = asyncio.ensure_future(controller.close())
    await asyncio.sleep(_CANCEL_PROPAGATION_SECONDS)
    gate.release.set()
    await closing

    with pytest.raises(ConflictError) as failure:
        await transfer
    assert_code(failure, "storage_closed")
    assert pending_uploads(live.admin, live.endpoint.bucket, live.prefix) == []
    assert live.keys() == []


@run_async
async def test_cancelled_download_leaves_no_destination_and_no_temporary_file(live, tmp_path):
    source = write_bytes(tmp_path / "large.bin", os.urandom(_CANCEL_TRANSFER_BYTES))
    key = live.key("cancelled-download.bin")
    destination_directory = tmp_path / "out"
    destination_directory.mkdir()
    async with live.storage() as storage:
        await storage.upload(source, key)

    gate = _TransferGate()
    async with live.storage(client_factory=_gated_factory(gate)) as storage:
        transfer = asyncio.ensure_future(storage.download(key, destination_directory / "copy.bin"))
        wind_down = await cancel_once_transferring(transfer, gate)

    assert wind_down < _CANCEL_WIND_DOWN_SECONDS
    assert local_files(destination_directory) == []
    assert live.keys() == [key]


@run_async
async def test_cancelled_download_keeps_an_existing_destination_untouched(live, tmp_path):
    source = write_bytes(tmp_path / "large.bin", os.urandom(_CANCEL_TRANSFER_BYTES))
    key = live.key("cancelled-over-existing.bin")
    destination_directory = tmp_path / "out"
    destination_directory.mkdir()
    existing = write_bytes(destination_directory / "copy.bin", b"previous good copy")
    async with live.storage() as storage:
        await storage.upload(source, key)

    gate = _TransferGate()
    async with live.storage(client_factory=_gated_factory(gate)) as storage:
        transfer = asyncio.ensure_future(storage.download(key, existing))
        await cancel_once_transferring(transfer, gate)

    assert existing.read_bytes() == b"previous good copy"
    assert local_files(destination_directory) == ["copy.bin"]
