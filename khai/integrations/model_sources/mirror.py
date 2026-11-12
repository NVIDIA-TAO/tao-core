# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local mirrors (``stores.sources.mirror``: ``{"<source uri>": "<path>"}``): a URI served from a local path.

The pinned version is the URI's own: a mirror cannot resolve a branch to a commit.
"""

import shutil
from collections.abc import Callable, Mapping
from pathlib import Path

from khai.core.errors import ProviderError
from khai.integrations.model_sources.base import (
    SOURCE_NOT_FOUND,
    ModelSource,
    Release,
    ReleaseFile,
    SourceName,
)


class MirrorSource:
    """``ModelSource`` serving ``mirrors`` (source URI -> local file or folder), else ``fallback``."""

    def __init__(self, mirrors: Mapping[str, str | Path], fallback: ModelSource) -> None:
        self._mirrors = {uri: Path(path) for uri, path in mirrors.items()}
        self._fallback = fallback

    def resolve(self, uri: str) -> Release:
        root = self._mirrors.get(uri)
        if root is None:
            return self._fallback.resolve(uri)
        if root.is_file():
            paths = {root.name: root}
        elif root.is_dir():
            paths = {p.relative_to(root).as_posix(): p for p in sorted(root.rglob("*")) if p.is_file()}
        else:
            raise ProviderError(SOURCE_NOT_FOUND, f"The mirror of {uri} is missing", {"uri": uri})
        files = tuple(ReleaseFile(name, path.stat().st_size) for name, path in paths.items())
        return Release(uri, SourceName.parse(uri).version.replace("/", "_"), files)

    def fetch(
        self, release: Release, file: ReleaseFile, destination: Path, progress: Callable[[int], None]
    ) -> None:
        root = self._mirrors.get(release.uri)
        if root is None:
            return self._fallback.fetch(release, file, destination, progress)
        shutil.copyfile(root if root.is_file() else root / file.path, destination)
        progress(destination.stat().st_size)
