# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The describe cache: one ``khai-op describe`` document per pinned image digest.

Files live at ``<root>/state/describe/<digest>.json`` and are written atomically
(``khai.core.cv.validation.atomic_json``); ``root`` is the compute work dir
(``GearExecution.root``). A document is used as stored: the release ships them
(``describe/<digest>.json`` beside the images, copied in at onboarding) and the site fetches the
missing ones (``offers.fetch``).
"""

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from khai.core.cv.validation import atomic_json

_DIGEST = re.compile(r"[0-9a-f]{64}")


def digest_of(image: str) -> str:
    """The digest of a pinned image reference (the part after ``@sha256:``)."""
    return image.rsplit("@sha256:", 1)[-1]


class DescribeStore:
    """The describe documents of image digests under ``<root>/state/describe/``."""

    def __init__(self, root: str | Path) -> None:
        self._directory = Path(root) / "state" / "describe"

    def load(self, digest: str) -> dict[str, Any] | None:
        """The stored document of ``digest``, or None when the store lacks it."""
        path = self._path(digest)
        return json.loads(path.read_text()) if path.is_file() else None

    def save(self, digest: str, document: Mapping[str, Any]) -> Path:
        """Store ``document`` as ``digest``'s describe document (atomically); its path."""
        return atomic_json(self._path(digest), dict(document))

    def _path(self, digest: str) -> Path:
        if not _DIGEST.fullmatch(digest):
            raise ValueError(f"Not an image digest: {digest!r}")
        return self._directory / f"{digest}.json"
