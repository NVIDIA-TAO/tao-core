# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The models store: releases downloaded from their catalog sources, one immutable folder each.

``ModelFiles.ensure(uri)`` returns the folder ``<models>/<scheme>/<name>/<pinned version>/`` of the
release a URI names (``ModelSource.resolve`` pins it), downloading it when missing. ``<model>/refs/<asked
version>`` records the pinned version a URI first resolved to, so a stored model works offline and a
moving reference (``hf://…@main``) stays on its commit. Files go to ``<folder>.partial/`` (complete ones
are kept, so a stopped download resumes) with their size checked against the source's listing
(``checksum_mismatch``); one rename publishes the folder with ``khai-release.json`` (URI, pinned version,
each file's path, size and sha256). ``<folder>.lock`` allows one download per release; an exception
raised by ``progress(uri, done, total)`` (a cancel) stops it and keeps ``.partial``.
"""

import errno
import fcntl
import json
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

from khai.core.cv.validation import atomic_json, file_sha256
from khai.core.cv.vocab import ErrorCode
from khai.core.errors import ProviderError, ValidationError
from khai.integrations.model_sources.base import ModelSource, Release, SourceName

RELEASE_FILE = "khai-release.json"
REFS_DIR = "refs"
LOCK_POLL_SECONDS = 1.0
CHECKPOINT_SUFFIX = ".pth"  # a release's checkpoint, among several files, when the catalog names none
LISTED_FILES = 50  # how many of a release's files an error lists
PICK_CHECKPOINT = (
    "Name the checkpoint among the release's files in the model's catalog entry (sources.checkpoint.file)"
)

Progress = Callable[[str, int, int | None], None]


@dataclass(frozen=True)
class LocalRelease:
    """A release in the models store: its URI, pinned version, folder and files (``{path, size, sha256}``)."""

    uri: str
    pinned: str
    folder: Path
    files: tuple[dict[str, Any], ...]

    def file(self, name: str | None) -> Path:
        """The path of file ``name``. None: the only file, else the only ``CHECKPOINT_SUFFIX`` file (an
        NGC version holds its checkpoint beside files such as its training spec, ``experiment.yaml``).
        ``model_source_missing`` when not one: no such file, several, or none named ``name``. Its
        details list the release's files (``files``, at most ``LISTED_FILES``; ``file_count``) and say
        what fixes it (``remediation``)."""
        if name is None:
            paths = [entry["path"] for entry in self.files]
            if len(paths) != 1:
                paths = [path for path in paths if path.endswith(CHECKPOINT_SUFFIX)]
            if len(paths) != 1:
                raise ValidationError(
                    ErrorCode.MODEL_SOURCE_MISSING.value,
                    f"{self.uri} holds {len(self.files)} files, {len(paths)} of them {CHECKPOINT_SUFFIX}:"
                    " the catalog must name the checkpoint's",
                    self._listing(),
                )
            name = paths[0]
        if not any(entry["path"] == name for entry in self.files):
            raise ValidationError(
                ErrorCode.MODEL_SOURCE_MISSING.value,
                f"{self.uri} has no file {name}",
                self._listing(),
            )
        return self.folder / name

    def _listing(self) -> dict[str, Any]:
        """An error's details about this release: its URI, its files and what to do."""
        paths = [entry["path"] for entry in self.files]
        return {
            "uri": self.uri,
            "files": paths[:LISTED_FILES],
            "file_count": len(paths),
            "remediation": PICK_CHECKPOINT,
        }


class ModelFiles:
    """The models store under ``root``, filled from ``sources`` (by URI scheme)."""

    def __init__(self, root: Path, sources: Mapping[str, ModelSource]) -> None:
        self._root, self._sources = root, sources

    def ensure(self, uri: str, progress: Progress) -> LocalRelease:
        """The local release ``uri`` names, downloaded first when missing (see the module docstring)."""
        name = SourceName.parse(uri)
        source = self._sources.get(name.scheme)
        if source is None:
            raise ValidationError(
                ErrorCode.MODEL_SOURCE_MISSING.value,
                f"No model source provider for {name.scheme}:// is configured",
                {"uri": uri},
            )
        stored = self.held(uri)
        if stored is not None:
            return stored
        release = source.resolve(uri)
        folder = self._root / release_path(uri, release.pinned)
        folder.parent.mkdir(parents=True, exist_ok=True)
        with _locked(folder.with_name(folder.name + ".lock"), lambda: progress(uri, 0, _total(release))):
            held = _held(folder, uri) or _download(source, release, folder, progress)
        ref = self._ref(uri)
        ref.parent.mkdir(exist_ok=True)
        ref.write_text(release.pinned)
        return held

    def held(self, uri: str) -> LocalRelease | None:
        """The release ``uri`` names when the store already holds it (the version it first resolved to),
        else None; nothing is downloaded and no source is asked. ``checksum_mismatch`` when the store's
        copy was changed."""
        ref = self._ref(uri)
        return _held(self._root / release_path(uri, ref.read_text()), uri) if ref.is_file() else None

    def _ref(self, uri: str) -> Path:
        """Where the version ``uri`` first resolved to is recorded: ``<model>/refs/<asked version>``."""
        version = SourceName.parse(uri).version
        return (self._root / release_path(uri, "_")).parent / REFS_DIR / quote(version, safe="")


def _download(source: Any, release: Release, folder: Path, progress: Progress) -> LocalRelease:
    partial = folder.with_name(folder.name + ".partial")
    partial.mkdir(exist_ok=True)
    total, done, entries = _total(release), 0, []
    try:
        for file in release.files:
            target = partial / file.path
            if not (target.is_file() and file.size is not None and target.stat().st_size == file.size):
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_name(target.name + ".part")
                temporary.unlink(missing_ok=True)
                written = [done]  # the release's progress, offset by the files already done

                def counter(count: int) -> None:
                    written[0] += count
                    progress(release.uri, written[0], total)

                source.fetch(release, file, temporary, counter)
                if file.size is not None and (size := temporary.stat().st_size) != file.size:
                    raise ProviderError(
                        ErrorCode.CHECKSUM_MISMATCH.value,
                        f"{file.path} of {release.uri} has {size} bytes, the source listed {file.size}",
                        {"uri": release.uri, "file": file.path},
                    )
                temporary.replace(target)
            done += target.stat().st_size
            progress(release.uri, done, total)
            entries.append({"path": file.path, "size": target.stat().st_size, "sha256": file_sha256(target)})
        atomic_json(partial / RELEASE_FILE, {"uri": release.uri, "pinned": release.pinned, "files": entries})
        partial.replace(folder)
    except OSError as error:
        if error.errno == errno.ENOSPC:
            raise ProviderError(
                ErrorCode.DISK_FULL.value, "The models store's disk is full", {"uri": release.uri}
            ) from None
        raise
    return LocalRelease(release.uri, release.pinned, folder, tuple(entries))


def release_path(uri: str, pinned: str) -> Path:
    """Where a release sits under the models store: ``<scheme>/<name parts>/<pinned version>``."""
    source = SourceName.parse(uri)
    return Path(source.scheme, *source.name.split("/"), pinned)


def _held(folder: Path, uri: str) -> LocalRelease | None:
    """The release already in ``folder``, when its manifest is there and each listed file has its size."""
    manifest_path = folder / RELEASE_FILE
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text())
    for entry in manifest["files"]:
        path = folder / entry["path"]
        if not path.is_file() or path.stat().st_size != entry["size"]:
            raise ProviderError(
                ErrorCode.CHECKSUM_MISMATCH.value,
                f"The models store's copy of {uri} was changed: {entry['path']}",
                {"uri": uri, "folder": str(folder)},
            )
    return LocalRelease(uri, manifest["pinned"], folder, tuple(manifest["files"]))


def _total(release: Release) -> int | None:
    sizes = [file.size for file in release.files]
    return None if any(size is None for size in sizes) else sum(sizes)  # type: ignore[arg-type]


@contextmanager
def _locked(path: Path, waiting: Callable[[], None]) -> Iterator[None]:
    """Hold ``path``'s exclusive lock, calling ``waiting`` (which may raise a cancel) while it is held."""
    with open(path, "w") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                waiting()
                time.sleep(LOCK_POLL_SECONDS)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
