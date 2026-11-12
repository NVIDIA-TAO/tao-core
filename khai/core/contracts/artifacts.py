# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Provider-neutral references to already published immutable objects."""

import re
from dataclasses import dataclass

from khai.core.contracts._wire import WireRecord
from khai.core.errors import ValidationError
from khai.core.validation import require_non_empty

_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True, kw_only=True)
class ArtifactRef(WireRecord):
    """Object identity and integrity evidence; resolution belongs to storage providers."""

    artifact_id: str
    storage_binding: str
    uri: str
    sha256: str
    size_bytes: int
    kind: str
    producer: str
    object_version: str | None = None

    def _validate(self) -> None:
        for name in ("artifact_id", "storage_binding", "uri", "kind", "producer"):
            require_non_empty(name, getattr(self, name))
        if self.size_bytes < 0 or _SHA256.fullmatch(self.sha256) is None:
            raise ValidationError("invalid_artifact", "Invalid artifact size or SHA-256 checksum")
        if self.object_version is not None:
            require_non_empty("object_version", self.object_version)
