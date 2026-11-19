# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ModelSource: where model files are downloaded from (NGC, Hugging Face).

A source URI (``khai.core.cv.schema.packs.SOURCE_PATTERN``) is ``ngc://<org>/[<team>/]<model>:<version>``
or ``hf://<org>/<repo>@<revision>``. Credentials are read from the gateway's environment
(``NGC_API_KEY``, ``HF_TOKEN``), never part of a URI, a release or an error. Errors are
``ProviderError``: ``source_key_missing`` (the download needs a key or token and the gateway's variable
for it is unset or empty), ``source_auth`` (the source refused the key or token given),
``source_not_found`` and ``source_unavailable``.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

SOURCE_AUTH, SOURCE_NOT_FOUND, SOURCE_UNAVAILABLE = "source_auth", "source_not_found", "source_unavailable"
SOURCE_KEY_MISSING = "source_key_missing"


@dataclass(frozen=True)
class SourceName:
    """A source URI's ``scheme``, ``name`` and requested ``version`` (NGC version, HF revision)."""

    scheme: str
    name: str
    version: str

    @classmethod
    def parse(cls, uri: str) -> "SourceName":
        scheme, _, rest = uri.partition("://")
        name, _, version = rest.partition("@") if scheme == "hf" else rest.rpartition(":")
        return cls(scheme, name, version)


@dataclass(frozen=True)
class ReleaseFile:
    """One file of a release: its path and size in bytes (None when unreported)."""

    path: str
    size: int | None = None


@dataclass(frozen=True)
class Release:
    """A release: the URI asked for, the immutable version it pinned to and its files."""

    uri: str
    pinned: str
    files: tuple[ReleaseFile, ...]


class ModelSource(Protocol):
    """One download service (one URI scheme)."""

    def resolve(self, uri: str) -> Release:
        """The release ``uri`` names, pinned, with its files."""

    def fetch(
        self, release: Release, file: ReleaseFile, destination: Path, progress: Callable[[int], None]
    ) -> None:
        """Write ``file`` to ``destination``, calling ``progress`` per chunk (its exceptions propagate)."""
