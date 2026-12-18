# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded content fingerprints of approved host directories at grant time."""

import hashlib
import os
import stat
import threading
import time
from concurrent.futures import CancelledError
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from khai.integrations.storage.local_datasets import DirectoryRef, _child, directory

_MAX_ENTRIES = 100_000
_MAX_BYTES = 16 * 1024**3
_MAX_DEPTH = 64
_MAX_SECONDS = 30


class _Incomplete(Exception):
    """Discard the entire digest for this root. Only the status is safe to retain."""


@dataclass
class _Budget:
    deadline: float
    cancelled: threading.Event | None
    entries: int = 0
    files: int = 0
    bytes_read: int = 0

    def check(self) -> None:
        if self.cancelled is not None and self.cancelled.is_set():
            raise CancelledError
        if time.monotonic() >= self.deadline or self.entries > _MAX_ENTRIES:
            raise _Incomplete("limit")


def _file(fd: int, info: os.stat_result, budget: _Budget) -> bytes:
    if budget.bytes_read + info.st_size > _MAX_BYTES:
        raise _Incomplete("limit")
    digest = hashlib.sha256()
    remaining = info.st_size
    # Reopen only the pinned regular inode. Never open a path that could have become a device.
    with open(f"/proc/self/fd/{fd}", "rb") as reader:
        while remaining:
            budget.check()
            chunk = reader.read(min(remaining, 1024**2))
            if not chunk:
                raise _Incomplete("changed")
            digest.update(chunk)
            remaining -= len(chunk)
            budget.bytes_read += len(chunk)
        if reader.read(1) or os.fstat(fd).st_ctime_ns != info.st_ctime_ns:
            raise _Incomplete("changed")
    budget.files += 1
    return digest.digest()


def _tree(parent: int, budget: _Budget, depth: int = 0) -> bytes:
    if depth > _MAX_DEPTH:
        raise _Incomplete("limit")
    before = os.fstat(parent)
    names = []
    with os.scandir(parent) as entries:
        for entry in entries:
            budget.entries += 1
            budget.check()
            names.append(os.fsencode(entry.name))

    # Each entry is a type byte, a NUL-terminated raw name and a fixed-length child digest.
    digest = hashlib.sha256(b"khai.script-input.v1\0")
    for name in sorted(names):
        budget.check()
        fd = os.open(name, os.O_PATH | os.O_NOFOLLOW, dir_fd=parent)
        try:
            info = os.fstat(fd)
            if info.st_dev != before.st_dev:
                raise _Incomplete("unsupported")
            if stat.S_ISDIR(info.st_mode):
                with _child(fd, ".") as child:
                    digest.update(b"d" + name + b"\0" + _tree(child, budget, depth + 1))
            elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                digest.update(b"f" + name + b"\0" + _file(fd, info, budget))
            else:
                raise _Incomplete("unsupported")
        finally:
            os.close(fd)
    if os.fstat(parent).st_ctime_ns != before.st_ctime_ns:
        raise _Incomplete("changed")
    return digest.digest()


def fingerprint_inputs(
    refs: tuple[DirectoryRef, ...], cancelled: threading.Event | None = None,
) -> list[dict[str, Any]]:
    """Observe each approved tree once with a shared budget. Run off the event loop.

    Digests cover names, contents and directory structure. Host edits after observation remain
    possible. Unsupported or changing trees never return a partial digest or private path.
    A caller cancelling the scan gets CancelledError at the next entry or file chunk.
    """
    budget = _Budget(time.monotonic() + _MAX_SECONDS, cancelled)
    results = []
    for index, ref in enumerate(refs):
        start_files, start_bytes = budget.files, budget.bytes_read
        try:
            budget.check()
            root = Path(ref.path)
            with directory(root) as fd:
                if DirectoryRef.of(root, fd) != ref:
                    raise _Incomplete("changed")
                checksum = _tree(fd, budget).hex()
                with directory(root) as current:
                    if DirectoryRef.of(root, current) != ref:
                        raise _Incomplete("changed")
                budget.check()
        except _Incomplete as exc:
            results.append({"index": index, "status": exc.args[0]})
        except (OSError, ValueError):
            results.append({"index": index, "status": "unavailable"})
        else:
            results.append({
                "index": index, "status": "complete", "sha256": checksum,
                "files": budget.files - start_files, "bytes": budget.bytes_read - start_bytes,
            })
    return results
