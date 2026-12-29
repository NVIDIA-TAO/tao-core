# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The files and folders on the gateway's machine that a user names in a request.

A plan pins a file by its SHA-256: the user approves exactly these bytes, and a run reads them or fails. A
step sees only what is in the site's stores (``khai.harness.cv.stores``), so whatever is somewhere else has to
be brought in first.
"""

import os
import shlex
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from khai.core.cv.validation import file_sha256

FILE_URI_PREFIX = "file://"
HASHED_FILES = 128  # how many files' digests the process keeps (``_digest``)


def local_path(location: str) -> Path | None:
    """The path that ``location`` names: the path itself, or that of a ``file://`` URI; None for a URI of
    another scheme, such as ``hf://``."""
    path = location.removeprefix(FILE_URI_PREFIX)
    return None if "://" in path else Path(path)


def is_readable(file: Path) -> bool:
    """Whether ``file`` is a file with something in it that the gateway can read."""
    try:
        return file.is_file() and file.stat().st_size > 0 and os.access(file, os.R_OK)
    except OSError:  # a folder on the way the gateway may not search
        return False


def folder_problem(folder: Path) -> str | None:
    """Why the gateway cannot read ``folder``, in words that follow its name; None when it can list it."""
    try:
        if not folder.exists():
            return "does not exist on the gateway's machine"
        if not folder.is_dir():
            return "is not a folder"
        if not os.access(folder, os.R_OK | os.X_OK):
            return "is not readable by the gateway (check its permissions)"
    except OSError:  # a folder on the way the gateway may not search
        return "cannot be read by the gateway (a folder on the way denies access)"
    return None


@dataclass(frozen=True)
class Move:
    """How a file or a folder gets into a store: a command that copies it and one that moves it
    (``commands``), and where it is then (``location``)."""

    commands: tuple[str, str]
    location: str

    def __str__(self) -> str:
        """The commands in words."""
        copy, move = self.commands
        if copy.startswith("cp -al"):
            how = f"`{copy}` (hard links on the same filesystem: no extra space, the original stays)"
        else:
            how = f"`{copy}` (a copy: another filesystem)"
        return f"Bring it in with {how} or `{move}`, then use {self.location}"


def into_store(locations: Iterable[str], store: Path) -> dict[str, Move]:
    """How each of these ``locations`` (full paths or ``file://`` URIs) gets into ``store``. Those under one
    folder (their common folder, not ``/``, the home folder or one that holds the store) are brought in
    together, as that folder. It goes to ``<store>/<its name>`` (with ``-2``, ``-3``, ... when that is taken,
    before the ending of a file): with ``cp -al`` (hard links, no extra space) on the store's filesystem, else
    with ``cp -a``; or with ``mv``.
    There is no way for a relative location, or for one whose folder holds the store."""
    paths = {location: Path(location.removeprefix(FILE_URI_PREFIX)) for location in locations}
    paths = {location: path for location, path in paths.items() if path.is_absolute()}
    common = None
    if len(set(paths.values())) > 1:
        candidate = Path(os.path.commonpath([str(path) for path in paths.values()]))
        if len(candidate.parts) > 2 and candidate != Path.home() and not store.is_relative_to(candidate):
            common = candidate
    sources = {location: common or path for location, path in paths.items()}
    targets: dict[Path, Path] = {}
    moves = {}
    for location, source in sources.items():
        if store.is_relative_to(source):
            continue
        if source not in targets:
            name, ending = (source.stem, source.suffix) if source.is_file() else (source.name, "")
            target, number = store / source.name, 2
            while target.exists() or target in targets.values():
                target, number = store / f"{name}-{number}{ending}", number + 1
            targets[source] = target
        target = targets[source]
        copy = "cp -al" if same_filesystem(source, store) else "cp -a"
        both = f"{shlex.quote(str(source))} {shlex.quote(str(target))}"
        inside = paths[location].relative_to(source)
        moves[location] = Move((f"{copy} {both}", f"mv {both}"), str(target / inside))
    return moves


def same_filesystem(source: Path, store: Path) -> bool:
    """Whether ``source`` and the store (or the nearest existing folder above each) are on one
    filesystem, so hard links can join them."""

    def device(path: Path) -> int | None:
        for folder in (path, *path.parents):
            try:
                return folder.stat().st_dev
            except OSError:
                continue
        return None

    return device(source) is not None and device(source) == device(store)


def file_digest(file: Path) -> str:
    """The SHA-256 of ``file``. It is computed again only once the file's size, modification time or inode
    has changed: a draft, the proposal and the plan each pin it."""
    stat = file.stat()
    return _digest(str(file), stat.st_size, stat.st_mtime_ns, stat.st_ino)


@lru_cache(maxsize=HASHED_FILES)
def _digest(path: str, size: int, modified_ns: int, inode: int) -> str:
    return file_sha256(path)


__all__ = [
    "FILE_URI_PREFIX",
    "Move",
    "file_digest",
    "folder_problem",
    "into_store",
    "is_readable",
    "local_path",
    "same_filesystem",
]
