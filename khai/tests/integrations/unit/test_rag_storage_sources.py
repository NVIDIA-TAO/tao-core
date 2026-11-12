# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Storage-backed ingestion uses object contracts without trusting ETags or local paths."""

import asyncio
import hashlib
import os
import threading

import pytest

from khai.core.contracts.storage_objects import StorageObject
from khai.core.errors import CapabilityError, ProviderError, ValidationError
from khai.integrations.knowledge.sources import MAX_SOURCE_BYTES
from khai.integrations.knowledge.storage_sources import StorageSourceReader


class FakeStorage:
    def __init__(self, data=b"# Document\nOriginal bytes"):
        self.data = data
        self.metadata = None
        self.error = None
        self.destinations = []
        self.entered = None
        self.release = None

    async def download(self, key, destination):
        self.destinations.append(destination)
        if self.entered is not None:
            self.entered.set()
            await self.release.wait()
        if self.error is not None:
            raise self.error
        destination.write_bytes(self.data)
        if os.name == "posix":
            assert destination.parent.stat().st_mode & 0o777 == 0o700
        return self.metadata or StorageObject(
            key=key, size_bytes=len(self.data), etag="opaque-not-a-hash"
        )

    async def upload(self, source, key):
        raise AssertionError("Reader must never upload")

    async def list(self, query):
        raise AssertionError("Reader must never enumerate unspecified objects")


def test_explicit_key_download_hash_identity_and_private_cleanup():
    async def scenario():
        storage = FakeStorage()
        source = await StorageSourceReader(storage).read("nested/document.md", source_id="manual")
        assert source.data == storage.data
        assert source.source_id == "manual"
        assert source.name == "document.md"
        assert source.source_version == hashlib.sha256(storage.data).hexdigest()
        assert source.sha256 != "opaque-not-a-hash"
        destination = storage.destinations[0]
        assert destination.name == "source.bin"
        assert not destination.parent.exists()

    asyncio.run(scenario())


def test_explicit_version_and_same_size_object_checksum_change():
    async def scenario():
        storage = FakeStorage(b"alpha")
        reader = StorageSourceReader(storage)
        digest = hashlib.sha256(storage.data).hexdigest()
        source = await reader.read(
            "file.txt", source_id="doc", source_version="v1", expected_sha256=digest
        )
        assert source.source_version == "v1"
        storage.data = b"omega"
        with pytest.raises(ValidationError) as error:
            await reader.read("file.txt", source_id="doc", source_version="v1", expected_sha256=digest)
        assert error.value.code == "knowledge_source_checksum_mismatch"
        assert not storage.destinations[-1].parent.exists()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "metadata",
    [
        StorageObject(key="other.txt", size_bytes=5),
        StorageObject(key="file.txt", size_bytes=7),
        StorageObject(key="file.txt", size_bytes=MAX_SOURCE_BYTES + 1),
    ],
)
def test_inconsistent_or_oversized_metadata_is_rejected_and_cleaned(metadata):
    async def scenario():
        storage = FakeStorage(b"alpha")
        storage.metadata = metadata
        with pytest.raises((ValidationError, CapabilityError)):
            await StorageSourceReader(storage).read("file.txt", source_id="doc")
        assert not storage.destinations[0].parent.exists()

    asyncio.run(scenario())


def test_actual_bytes_bound_is_enforced_even_if_metadata_claims_small(monkeypatch):
    from khai.integrations.knowledge import storage_sources

    monkeypatch.setattr(storage_sources, "MAX_SOURCE_BYTES", 4)

    async def scenario():
        storage = FakeStorage(b"12345")
        storage.metadata = StorageObject(key="file.txt", size_bytes=4)
        with pytest.raises(CapabilityError) as error:
            await StorageSourceReader(storage).read("file.txt", source_id="doc")
        assert error.value.code == "knowledge_source_byte_limit"
        assert not storage.destinations[0].parent.exists()

    asyncio.run(scenario())


@pytest.mark.parametrize("key", ["../file.txt", "/file.txt", "a/../../file.txt", "a\\file.txt"])
def test_invalid_storage_key_never_reaches_provider(key):
    async def scenario():
        storage = FakeStorage()
        with pytest.raises(ValidationError):
            await StorageSourceReader(storage).read(key, source_id="doc")
        assert storage.destinations == []

    asyncio.run(scenario())


def test_provider_failure_and_cancellation_cleanup_without_closing_provider():
    async def scenario():
        storage = FakeStorage()
        storage.error = ProviderError("storage_unavailable", "Unavailable", retryable=True)
        reader = StorageSourceReader(storage)
        with pytest.raises(ProviderError) as error:
            await reader.read("file.txt", source_id="doc")
        assert error.value.code == "storage_unavailable"
        assert not storage.destinations[-1].parent.exists()
        storage.error = None
        storage.entered, storage.release = asyncio.Event(), asyncio.Event()
        task = asyncio.create_task(reader.read("file.txt", source_id="doc"))
        await storage.entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not storage.destinations[-1].parent.exists()
        storage.entered = None
        assert (await reader.read("file.txt", source_id="doc")).data == storage.data

    asyncio.run(scenario())


class S3Client:
    """Minimal offline SDK boundary for the real S3StorageController path."""

    def __init__(self, data):
        self.data = data
        self.closed = False
        self.downloads = 0

    def head_bucket(self, **kwargs):
        return {}

    def list_objects_v2(self, **kwargs):
        return {"Contents": [], "IsTruncated": False}

    def head_object(self, **kwargs):
        return {"ContentLength": len(self.data), "ETag": '"opaque-etag"'}

    def download_fileobj(self, *, Bucket, Key, Fileobj, Callback):
        self.downloads += 1
        Fileobj.write(self.data)
        Callback(len(self.data))

    def close(self):
        self.closed = True


def test_real_storage_controller_download_and_pretransfer_limit():
    from khai.integrations.storage.s3 import S3StorageConfig, S3StorageController

    async def scenario():
        sdk = S3Client(b"# Ready\nDocumentation")
        controller = S3StorageController(client_factory=lambda config: sdk)
        storage = await controller.create_storage(
            S3StorageConfig(
                endpoint_url="https://storage.invalid",
                bucket="knowledge",
                access_key_id="fixture",
                secret_access_key="fixture-secret",
                max_object_bytes=MAX_SOURCE_BYTES,
            )
        )
        assert storage is not None
        source = await StorageSourceReader(storage).read("docs/readme.md", source_id="manual")
        assert source.sha256 == hashlib.sha256(sdk.data).hexdigest()
        assert sdk.downloads == 1
        await controller.close()
        assert sdk.closed

        limited_sdk = S3Client(b"too large")
        limited = S3StorageController(client_factory=lambda config: limited_sdk)
        storage = await limited.create_storage(
            S3StorageConfig(
                endpoint_url="https://storage.invalid",
                bucket="knowledge",
                access_key_id="fixture",
                secret_access_key="fixture-secret",
                max_object_bytes=4,
            )
        )
        with pytest.raises(ValidationError) as error:
            await StorageSourceReader(storage).read("docs/readme.md", source_id="manual")
        assert error.value.code == "storage_limit_exceeded"
        assert limited_sdk.downloads == 0
        await limited.close()

    asyncio.run(scenario())


def test_cancellation_during_scratch_allocation_cleans_allocated_directory(monkeypatch):
    from khai.integrations.knowledge import storage_sources

    factory = storage_sources.tempfile.TemporaryDirectory
    entered, release = threading.Event(), threading.Event()
    allocated = []

    def delayed(*args, **kwargs):
        directory = factory(*args, **kwargs)
        allocated.append(directory.name)
        entered.set()
        assert release.wait(5)
        return directory

    monkeypatch.setattr(storage_sources.tempfile, "TemporaryDirectory", delayed)

    async def scenario():
        storage = FakeStorage()
        pending = asyncio.create_task(StorageSourceReader(storage).read("file.txt", source_id="doc"))
        assert await asyncio.to_thread(entered.wait, 5)
        pending.cancel()
        await asyncio.sleep(0)
        assert not pending.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert storage.destinations == []
        assert allocated and not os.path.exists(allocated[0])

    asyncio.run(scenario())
