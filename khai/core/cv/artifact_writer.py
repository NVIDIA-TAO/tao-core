# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""File and JSON adapters for content-addressed artifact writers."""

from abc import ABC, abstractmethod
from io import BytesIO
from pathlib import Path
from typing import Any, BinaryIO

from khai.core.cv.validation import canonical_json
from khai.core.cv.vocab import ArtifactSchema


class ArtifactWriter(ABC):
    @abstractmethod
    def put_stream(self, stream: BinaryIO, schema: str) -> dict[str, str]:
        """Store bytes atomically under their digest and return their reference."""

    def put_file(self, path: str | Path, schema: str) -> dict[str, str]:
        with Path(path).open("rb") as stream:
            return self.put_stream(stream, schema)

    def put_json(self, value: Any, schema: str = ArtifactSchema.JSON) -> dict[str, str]:
        return self.put_stream(BytesIO(canonical_json(value).encode()), schema)
