# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Round-trip check of the configured object storage: create it, upload a file, download it."""

import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

from khai.core.errors import ProviderError
from khai.core.interfaces.storage import StorageConfig, StorageController

CHECK_PREFIX = "khai-storage-check/"
_PAYLOAD = b"KHAI storage check payload\n"


@dataclass(frozen=True)
class StorageCheckResult:
    """The key that was written and the number of bytes that came back identical."""

    key: str
    size_bytes: int


async def run_storage_check(
    controller: StorageController, config: StorageConfig
) -> StorageCheckResult:
    """Create the Storage, upload a dummy file under a unique key, download it and compare.

    Creating the Storage also creates the bucket if it is missing. The object is left in
    place under ``CHECK_PREFIX`` because the Storage interface has no delete. Raises
    ``storage_unavailable_for_check`` when no Storage could be created (the provider logs
    the reason) and ``storage_check_mismatch`` when the downloaded bytes differ.
    """
    storage = await controller.create_storage(config)
    if storage is None:
        raise ProviderError(
            "storage_unavailable_for_check", "Storage could not be created; see the log"
        )
    try:
        key = f"{CHECK_PREFIX}{uuid.uuid4().hex}.txt"
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "upload.txt"
            source.write_bytes(_PAYLOAD)
            stored = await storage.upload(source, key)
            copy = Path(directory) / "download.txt"
            await storage.download(key, copy)
            if copy.read_bytes() != _PAYLOAD:
                raise ProviderError(
                    "storage_check_mismatch", "Downloaded bytes differ from the upload"
                )
        return StorageCheckResult(key=key, size_bytes=stored.size_bytes)
    finally:
        await controller.close()
