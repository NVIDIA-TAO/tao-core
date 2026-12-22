# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private staging to a local dataset store. Never link a script's writable files into the store."""

import ctypes
import errno
import os
import stat
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

from khai.core.errors import CapabilityError, ConflictError, ProviderError, ValidationError
from khai.integrations.sandbox import session_confine as confine


@contextmanager
def directory(path: Path) -> Iterator[int]:
    """Open an absolute directory, resolving every component relative to a pinned parent."""
    fd = confine.directory(path)
    try:
        with _child(fd, ".") as readable:
            yield readable
    finally:
        os.close(fd)


@contextmanager
def _child(parent: int, name: str) -> Iterator[int]:
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


class DirectoryRef(NamedTuple):
    """Identity checked again at use, including when the path still exists but was replaced."""

    path: str
    device: int
    inode: int

    @classmethod
    def of(cls, path: Path, fd: int) -> "DirectoryRef":
        """Capture the identity of the already-open directory."""
        info = os.fstat(fd)
        return cls(str(path), info.st_dev, info.st_ino)


def _install(parent: int, temporary: str, name: str) -> None:
    # POSIX rename may silently overwrite an existing empty dataset directory.
    rename = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
    if rename is None:
        raise CapabilityError("storage_unavailable", "Atomic no-replace rename is unavailable")
    if rename(parent, os.fsencode(temporary), parent, os.fsencode(name), 1):  # RENAME_NOREPLACE
        if ctypes.get_errno() == errno.EEXIST:
            raise ConflictError("dataset_exists", "A dataset with that name already exists")
        raise ProviderError("storage_transfer_failed", "Could not install the derived dataset")


def _discard(parent: int, name: str) -> None:
    """Delete only the unpublished copy. Python 3.10 lacks rmtree's dir_fd parameter."""
    with _child(parent, name) as child, os.scandir(child) as entries:
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                _discard(child, entry.name)
            else:
                os.unlink(entry.name, dir_fd=child)
    os.rmdir(name, dir_fd=parent)


@contextmanager
def new_dataset(store: DirectoryRef, name: str, cancelled: threading.Event) -> Iterator[int]:
    """Stage private files under a pinned store, then install the complete tree without replacing data."""
    if not name or name in (".", "..") or Path(name).name != name:
        raise ValidationError("invalid_storage_path", "Expected a single dataset name")
    root = Path(store.path)
    try:
        with directory(root) as parent:
            if DirectoryRef.of(root, parent) != store:
                raise ValidationError("invalid_storage_path", "The dataset store changed since startup")
            temporary = f".publishing-{uuid.uuid4().hex}"
            os.mkdir(temporary, mode=0o700, dir_fd=parent)
            installed = False
            try:
                with _child(parent, temporary) as target:
                    yield target
                if cancelled.is_set():
                    raise ProviderError("storage_cancelled", "Dataset publication cancelled")
                with directory(root) as current:
                    if DirectoryRef.of(root, current) != store:
                        raise ValidationError("invalid_storage_path", "The store changed during publication")
                _install(parent, temporary, name)
                installed = True
            finally:
                if not installed:
                    _discard(parent, temporary)
    except OSError:
        raise ProviderError("storage_transfer_failed", "Cannot publish this staged dataset") from None


def publish_dataset(
    staging: Path, store: DirectoryRef, name: str, cancelled: threading.Event,
    *, max_entries: int = 100_000, max_bytes: int = 4 * 1024**3,
) -> Path:
    """Copy a single private dataset under an exclusive workspace lease. Atomic, create-only.

    The caller owns the source lease through completion. Only ordinary files and directories are
    supported. A cancellation racing the final rename may leave a complete dataset in the store.
    """
    flags = os.O_RDONLY | os.O_NOFOLLOW

    def check_cancelled() -> None:
        if cancelled.is_set():
            raise ProviderError("storage_cancelled", "Dataset publication cancelled")

    def copy_tree(source: int, target: int, depth: int) -> None:
        nonlocal max_entries, max_bytes
        with os.scandir(source) as entries:
            for entry in entries:
                check_cancelled()
                max_entries -= 1
                if max_entries < 0 or depth >= 64:
                    raise ValidationError("storage_limit_exceeded", "Too many dataset entries or levels")
                if entry.is_dir(follow_symlinks=False):
                    os.mkdir(entry.name, mode=0o700, dir_fd=target)
                    with _child(source, entry.name) as child, _child(target, entry.name) as out:
                        copy_tree(child, out, depth + 1)
                    continue
                if not entry.is_file(follow_symlinks=False):
                    raise ValidationError("invalid_storage_path", "Dataset contains a link or special file")
                with os.fdopen(os.open(entry.name, flags | os.O_NONBLOCK, dir_fd=source), "rb") as reader:
                    info = os.fstat(reader.fileno())
                    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                        raise ValidationError("invalid_storage_path", "Expected a private regular file")
                    create = os.O_WRONLY | os.O_CREAT | os.O_EXCL
                    with os.fdopen(os.open(entry.name, create, 0o600, dir_fd=target), "wb") as writer:
                        while chunk := reader.read(1024 * 1024):
                            check_cancelled()
                            max_bytes -= len(chunk)
                            if max_bytes < 0:
                                raise ValidationError("storage_limit_exceeded", "Dataset size limit exceeded")
                            writer.write(chunk)

    with new_dataset(store, name, cancelled) as target, directory(staging / name) as source:
        copy_tree(source, target, 0)
    return Path(store.path) / name
