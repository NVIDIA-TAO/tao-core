# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read explicit knowledge sources through the injected object-storage boundary."""

import asyncio
import hashlib
import logging
import re
import stat
import tempfile
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path, PurePosixPath
from typing import TypeVar

from khai.core.contracts.storage_objects import StorageObject, validate_storage_key
from khai.core.errors import CapabilityError, ProviderError, ValidationError
from khai.core.interfaces.storage import Storage
from khai.core.validation import require_non_empty
from khai.integrations.knowledge.sources import MAX_SOURCE_BYTES, SourceInput

_Result = TypeVar("_Result")
_LOG = logging.getLogger(__name__)


class StorageSourceReader:
    """Download one named object to private scratch and hash its actual bytes.

    The caller owns Storage/controller lifetime and must configure its transfer
    size limit before handing it here (for S3: max_object_bytes <= MAX_SOURCE_BYTES).
    Storage has no metadata-only/stat or per-call limit interface; this adapter's
    defensive post-download bound cannot replace the provider's transfer limit.
    An object key or ETag is not an immutable artifact or content checksum.
    """

    def __init__(self, storage: Storage) -> None:
        if not isinstance(storage, Storage):
            raise ValidationError("invalid_knowledge_storage", "Expected an injected Storage provider")
        self._storage = storage

    async def read(
        self,
        key: str,
        *,
        source_id: str,
        source_version: str | None = None,
        expected_sha256: str | None = None,
    ) -> SourceInput:
        """Read bounded bytes with explicit identity and optional expected content digest."""
        validate_storage_key(key)
        require_non_empty("source_id", source_id)
        if source_version is not None:
            require_non_empty("source_version", source_version)
        if expected_sha256 is not None and (
            not isinstance(expected_sha256, str)
            or re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None
        ):
            raise ValidationError("invalid_source_checksum", "Expected a lowercase SHA-256 checksum")

        # The key is never joined to a local path. Its basename only selects the
        # parser after download; a fixed filename receives bytes inside private scratch.
        failure = None
        try:
            async with _scratch_directory() as directory:
                destination = directory / "source.bin"
                metadata = await self._storage.download(key, destination)
                if not isinstance(metadata, StorageObject) or metadata.key != key:
                    raise ValidationError(
                        "knowledge_source_metadata_mismatch",
                        "Downloaded source metadata is inconsistent",
                    )
                if not 0 < metadata.size_bytes <= MAX_SOURCE_BYTES:
                    raise CapabilityError(
                        "knowledge_source_byte_limit", "Source exceeds supported byte limits"
                    )
                data, digest = await _read_staged(destination)
                if len(data) != metadata.size_bytes:
                    raise ValidationError(
                        "knowledge_source_size_mismatch", "Downloaded source size differs from metadata"
                    )
                if expected_sha256 is not None and digest != expected_sha256:
                    raise ValidationError(
                        "knowledge_source_checksum_mismatch", "Downloaded source checksum differs"
                    )
                return SourceInput(
                    source_id=source_id,
                    source_version=digest if source_version is None else source_version,
                    name=PurePosixPath(key).name,
                    data=data,
                )
        except OSError:
            failure = ProviderError(
                "knowledge_source_unavailable", "Downloaded source could not be read"
            )
        if failure is not None:
            raise failure


@asynccontextmanager
async def _scratch_directory() -> AsyncIterator[Path]:
    directory = await _settled_io(
        lambda: tempfile.TemporaryDirectory(prefix="khai-rag-source-"),
        cancelled_result_cleanup=lambda result: result.cleanup(),
    )
    try:
        yield Path(directory.name)
    finally:
        await _settled_io(directory.cleanup)


async def _read_staged(path: Path) -> tuple[bytes, str]:
    """Settle a bounded local read before the scratch directory can be removed."""

    def read() -> tuple[bytes, str]:
        status = path.lstat()
        if not stat.S_ISREG(status.st_mode):
            raise ValidationError("invalid_knowledge_source", "Downloaded source must be a regular file")
        with path.open("rb") as stream:
            data = stream.read(MAX_SOURCE_BYTES + 1)
        if not 0 < len(data) <= MAX_SOURCE_BYTES:
            raise CapabilityError("knowledge_source_byte_limit", "Source exceeds supported byte limits")
        return data, hashlib.sha256(data).hexdigest()

    return await _settled_io(read)


async def _settled_io(
    work: Callable[[], _Result],
    *,
    cancelled_result_cleanup: Callable[[_Result], None] | None = None,
) -> _Result:
    """Wait for local work before cancellation; release a newly allocated directory too."""

    task = asyncio.create_task(asyncio.to_thread(work))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
            except Exception:
                _LOG.debug("Drained a failed task while its waiter was cancelled", exc_info=True)
                break
        if task.done() and not task.cancelled():
            error = task.exception()
            if error is None and cancelled_result_cleanup is not None:
                await _settled_io(lambda: cancelled_result_cleanup(task.result()))
        raise
