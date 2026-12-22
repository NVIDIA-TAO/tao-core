# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local copies of explicitly approved chat inputs. Never send the worker a host path."""

import hashlib
import os
import secrets
import stat
import tarfile
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import BinaryIO

from khai.core.contracts.targets import MAX_FILE_BYTES, valid_path
from khai.core.errors import ValidationError
from khai.harness.tools._file_inspect import walk_text
from khai.harness.tools._workspace import check_path
from khai.integrations.storage.local_datasets import directory

_MAX_ENTRIES = 100_000
_CHUNK = 1024 * 1024


def _check_source(path: Path) -> None:
    if path.anchor != "/" or not path.name:
        raise ValueError
    for part in path.parts[1:]:
        check_path(part)


def read_text_file(path: Path) -> tuple[str, bool]:
    """Apply the CPU snapshot policy to exactly one named file, preserving line endings and mode."""
    try:
        _check_source(path)
        check_path("project/" + path.name)
        with directory(path.parent) as parent:
            [(_, text, executable)] = walk_text(parent, path.name, check_path, {}, file_only=True)
        return text, executable
    except (ValueError, OSError):
        raise ValidationError(
            "invalid_host_inputs",
            "Select a non-sensitive UTF-8 file up to 1 MiB without links, or use a target artifact for binary data.",
        ) from None


class _Output:
    """Count all bytes, including tar headers and padding, as they are written."""

    def __init__(self, stream: BinaryIO) -> None:
        self.stream = stream
        self.digest = hashlib.sha256()
        self.size = 0

    def tell(self) -> int:
        return self.size

    def write(self, chunk: bytes) -> int:
        if self.size + len(chunk) > MAX_FILE_BYTES:
            raise ValidationError("invalid_host_inputs", "The staged file or dataset tar exceeds 4 GiB.")
        size = self.stream.write(chunk)
        if size != len(chunk):
            raise OSError
        self.digest.update(chunk)
        self.size += size
        return size


@contextmanager
def _open_entry(parent: int, name: str, device: int | None = None) -> Iterator[tuple[int, os.stat_result]]:
    """Walk only regular files and directories with a stable identity and no cross-device children."""
    before = os.stat(name, dir_fd=parent, follow_symlinks=False)
    if device is not None and before.st_dev != device:
        raise ValueError
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_NOCTTY
    if stat.S_ISDIR(before.st_mode):
        flags |= os.O_DIRECTORY
    elif not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
        raise ValueError
    elif before.st_size > MAX_FILE_BYTES:
        raise ValidationError("invalid_host_inputs", "An input file exceeds the target limit of 4 GiB.")

    def unchanged(info: os.stat_result) -> bool:
        return os.path.samestat(before, info) and before.st_ctime_ns == info.st_ctime_ns

    fd = os.open(name, flags, dir_fd=parent)
    try:
        if not unchanged(os.fstat(fd)):
            raise ValueError
        yield fd, before
        if not unchanged(os.stat(name, dir_fd=parent, follow_symlinks=False)):
            raise ValueError
    finally:
        os.close(fd)


def _dataset(root: int, output: _Output) -> int:
    """Archive only portable regular files. Ignore host ownership, permissions and timestamps."""
    device = os.fstat(root).st_dev
    visited = set()
    remaining = _MAX_ENTRIES
    files = 0

    def visit(parent: int, prefix: str) -> None:
        nonlocal remaining, files
        inode = os.fstat(parent).st_ino
        if inode in visited or prefix.count("/") > 64:
            raise ValueError
        visited.add(inode)
        names = []
        with os.scandir(parent) as entries:
            for entry in entries:
                remaining -= 1
                if remaining < 0:
                    raise ValidationError("invalid_host_inputs", "A dataset may contain up to 100,000 entries.")
                names.append(entry.name)
        for name in sorted(names):
            relative = prefix + name
            check_path(relative)
            if not valid_path(relative):
                raise ValueError
            with _open_entry(parent, name, device) as (fd, info):
                if stat.S_ISDIR(info.st_mode):
                    visit(fd, relative + "/")
                else:
                    member = tarfile.TarInfo(relative)
                    member.size = info.st_size
                    with os.fdopen(fd, "rb", closefd=False) as source:
                        archive.addfile(member, source)
                    files += 1

    with tarfile.open(fileobj=output, mode="w", format=tarfile.PAX_FORMAT, copybufsize=_CHUNK) as archive:
        visit(root, "")
    if not files:
        raise ValidationError("invalid_host_inputs", "The selected dataset contains no regular files.")
    return files


def _stage(path: Path, output: _Output) -> dict:
    with directory(path.parent) as parent, _open_entry(parent, path.name) as (fd, info):
        archive = stat.S_ISDIR(info.st_mode)
        if archive:
            files = _dataset(fd, output)
            name = path.name + ".tar"
            if not valid_path(name):
                name = "dataset.tar"
        else:
            files = 1
            name = path.name if valid_path(path.name) else "input.bin"
            with os.fdopen(fd, "rb", closefd=False) as source:
                while chunk := source.read(_CHUNK):
                    output.write(chunk)
            if output.size != info.st_size:
                raise ValueError
    return {
        "name": name, "archive": archive, "files": files, "size": output.size,
        "sha256": output.digest.hexdigest(),
    }


@contextmanager
def stage_artifact(work: Path, path: Path) -> Iterator[tuple[str, dict]]:
    """Hold a private, bounded copy of a consented file or dataset until publication completes."""
    from khai.apps.bootstrap.host_inputs import _check_workspace, _cleanup

    with ExitStack() as stack:
        try:
            _check_source(path)
            if path.is_relative_to(work) or work.is_relative_to(path):
                raise ValueError
            parent = stack.enter_context(directory(work))
            _check_workspace(parent, private=True)
            name = ".khai-stage-" + secrets.token_hex(16)
            fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=parent)
            stack.callback(os.close, fd)
            stack.callback(_cleanup, parent, name, fd)
            with os.fdopen(fd, "wb", closefd=False) as stream:
                metadata = _stage(path, _Output(stream))
        except ValidationError:
            raise
        except (ValueError, OSError, tarfile.TarError):
            raise ValidationError(
                "invalid_host_inputs",
                "Cannot stage this input. Choose stable regular files with safe names, no hidden or sensitive "
                "entries, links or nested devices, and a private (0700) gateway workspace.",
            ) from None
        yield name, metadata
