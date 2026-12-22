# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private working folders with one exclusive directory lease per live gateway."""

import fcntl
import os
import re
import threading
import uuid
from pathlib import Path

from khai.integrations.sandbox.session_confine import directory


def _private(folder: Path) -> None:
    """Require exclusive access before creating, reusing or deleting anything here."""
    fd = directory(folder)
    try:
        info = os.fstat(fd)
        if info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise OSError("The execution directory must be private to the gateway user")
    finally:
        os.close(fd)


def _lease(path: Path) -> int:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        raise
    return fd


def _open_scratch(parent: int, name: str) -> int:
    """Pin a scratch directory before restoring any missing owner permissions."""
    fd = os.open(name, os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    try:
        info = os.fstat(fd)
        if info.st_uid != os.geteuid() or info.st_dev != os.fstat(parent).st_dev:
            raise OSError("Unexpected workspace owner or device")
        if info.st_mode & 0o700 != 0o700:
            os.chmod(f"/proc/self/fd/{fd}", 0o700)
        return os.open(".", os.O_RDONLY | os.O_DIRECTORY, dir_fd=fd)
    finally:
        os.close(fd)


def discard_workspace(parent: int, name: str) -> None:
    """Remove an idle, private scratch tree without following links or recursing in Python."""
    if not name or name in (".", "..") or "/" in name:
        raise ValueError("Expected one workspace directory")
    stack = []

    def descend(parent_fd: int, child: str) -> None:
        fd = _open_scratch(parent_fd, child)
        try:
            stack.append((fd, child, os.scandir(fd)))
        except OSError:
            os.close(fd)
            raise

    try:
        descend(parent, name)
        while stack:
            fd, child, entries = stack[-1]
            entry = next(entries, None)
            if entry is None:
                stack.pop()
                os.close(fd)
                os.rmdir(child, dir_fd=stack[-1][0] if stack else parent)
            elif entry.is_dir(follow_symlinks=False):
                descend(fd, entry.name)
            else:
                os.unlink(entry.name, dir_fd=fd)
    finally:
        for fd, _, entries in stack:
            entries.close()
            os.close(fd)


def _discard_idle(run: Path, lease: int) -> bool:
    if any(name.startswith(".active-") for name in os.listdir(lease)):
        return False
    parent = directory(run.parent)
    try:
        if not os.path.samestat(os.fstat(lease), os.stat(run.name, dir_fd=parent, follow_symlinks=False)):
            raise OSError("Workspace lease changed")
        discard_workspace(parent, run.name)
        return True
    finally:
        os.close(parent)


class Workspaces:
    """Lease the run before making it visible to concurrent gateway reapers."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.run = root / f"run-{uuid.uuid4().hex}"
        self._fd: int | None = None
        self._lock = threading.Lock()
        self._closed = False

    def _prepare(self) -> None:
        fd = directory(self.root.parent)
        try:
            try:
                os.mkdir(self.root.name, mode=0o700, dir_fd=fd)
            except FileExistsError:
                pass
        finally:
            os.close(fd)
        _private(self.root)

    def owner(self, key: str) -> Path:
        """Create or reuse a private owner folder under this gateway's lease."""
        with self._lock:
            if self._closed:
                raise OSError("The workspace is closed")
            self._prepare()
            if self._fd is None:
                temporary = self.root / f".{self.run.name}"
                temporary.mkdir(mode=0o700)
                fd = _lease(temporary)
                try:
                    temporary.rename(self.run)
                except OSError:
                    os.close(fd)
                    raise
                self._fd = fd
            folder = self.run / key
            folder.mkdir(mode=0o700, exist_ok=True)
            _private(folder)
            return folder

    def reap(self) -> int:
        """Only reap an idle, unleased run in this format. Preserve unrecognized and busy runs."""
        self._prepare()
        removed = 0
        for entry in self.root.iterdir():
            if entry == self.run or not re.fullmatch(r"run-[a-f0-9]{32}", entry.name):
                continue
            try:
                _private(entry)
                fd = _lease(entry)
            except (FileNotFoundError, NotADirectoryError, BlockingIOError):
                continue
            try:
                if _discard_idle(entry, fd):
                    removed += 1
            finally:
                os.close(fd)
        return removed

    def close(self) -> None:
        """Quarantine the run for manual reconciliation if any command's cleanup is uncertain."""
        with self._lock:
            self._closed = True
            if self._fd is not None:
                try:
                    _discard_idle(self.run, self._fd)
                finally:
                    os.close(self._fd)
                    self._fd = None
