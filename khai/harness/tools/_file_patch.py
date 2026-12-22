# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checked text edits. Runs as source in the sandbox under its exclusive workspace lease."""

import hashlib
import os
import shutil
import stat
import tempfile
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import NamedTuple

_PATCH_BYTES = 1024 * 1024
_PATCH_FIELDS = {
    "create": {"op", "path", "new_text"},
    "edit": {"op", "path", "sha256", "old_text", "new_text"},
    "delete": {"op", "path", "sha256"},
}


class _Patch(NamedTuple):
    op: str
    path: Path
    content: bytes | None
    mode: int


def _patch_text(value: str) -> bytes:
    if not isinstance(value, str) or "\0" in value:
        raise ValueError("Expected UTF-8 text without NUL")
    try:
        data = value.encode("utf-8")
    except UnicodeError:
        raise ValueError("Invalid UTF-8 text") from None
    if len(data) > _PATCH_BYTES:
        raise ValueError("Patch exceeds the file size limit")
    return data


def _patch_prepare(change: dict, check_path: Callable[[str], object]) -> _Patch:
    if not isinstance(change, dict) or not all(isinstance(v, str) for v in change.values()):
        raise ValueError("Invalid patch arguments")
    op = change.get("op")
    if change.keys() != _PATCH_FIELDS.get(op):
        raise ValueError("Invalid patch fields")
    name = change["path"]
    try:
        check_path(name)
        name.encode("utf-8")
    except ValueError:
        raise ValueError("Invalid patch path") from None
    path = Path(name)
    if not path.parts or path.is_absolute() or ".." in path.parts or path.as_posix() != name or "\0" in name:
        raise ValueError("Invalid patch path")
    for parent in reversed(path.parents):
        if parent.is_symlink() or (parent.exists() and not parent.is_dir()):
            raise ValueError("Patch requires real directories")
    if op == "create":
        if path.is_symlink() or path.exists():
            raise ValueError("Create target already exists")
        return _Patch(op, path, _patch_text(change["new_text"]), 0o600)

    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("Patch requires a regular file without links")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        data = stream.read(_PATCH_BYTES + 1)
    if len(data) > _PATCH_BYTES or b"\0" in data:
        raise ValueError("Patch requires a text file of at most 1 MiB")
    try:
        data.decode("utf-8")
    except UnicodeError:
        raise ValueError("Invalid UTF-8 file") from None
    if hashlib.sha256(data).hexdigest() != change["sha256"]:
        raise ValueError("File changed. Read it again before patching")
    if op == "delete":
        return _Patch(op, path, None, 0)
    old, new = _patch_text(change["old_text"]), _patch_text(change["new_text"])
    start = data.find(old)
    if not old or old == new or start < 0 or data.find(old, start + 1) >= 0:
        raise ValueError("Edit must change one unique nonempty literal")
    result = data.replace(old, new, 1)
    if len(result) > _PATCH_BYTES:
        raise ValueError("Patch exceeds the file size limit")
    return _Patch(op, path, result, stat.S_IMODE(info.st_mode))


def _patch_install(plan: list[_Patch], stage: Path) -> None:
    # Stage every replacement before moving any existing files. Keep the originals
    # on disk until all operations succeed so a failed rename can be rolled back.
    undo = ExitStack()
    try:
        for index, item in enumerate(plan):
            if item.content is not None:
                staged = stage / str(index)
                # The sandbox forbids chmod. Set permissions at creation in this
                # single-threaded process and restore the mask before making folders.
                previous = os.umask(0)
                try:
                    fd = os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_EXCL, item.mode)
                finally:
                    os.umask(previous)
                with os.fdopen(fd, "wb") as stream:
                    stream.write(item.content)
                if stat.S_IMODE(staged.stat().st_mode) != item.mode:
                    raise OSError("Cannot preserve file mode")
        for index, item in enumerate(plan):
            if item.op == "create":
                for parent in reversed(item.path.parents):
                    if not parent.exists():
                        parent.mkdir()
                        undo.callback(parent.rmdir)
                (stage / str(index)).replace(item.path)
                undo.callback(item.path.unlink)
            else:
                backup = stage / f"original-{index}"
                item.path.replace(backup)
                undo.callback(backup.replace, item.path)
                if item.op == "edit":
                    (stage / str(index)).replace(item.path)
    except OSError:
        undo.close()
        shutil.rmtree(stage)
        raise ValueError("Could not apply patch. No changes made") from None
    shutil.rmtree(stage)


def apply_patch(changes: list[dict], check_path: Callable[[str], object]) -> dict:
    """Validate the complete patch, then apply it relative to the current workspace."""
    if not isinstance(changes, list) or not 1 <= len(changes) <= 16:
        raise ValueError("Expected 1 to 16 patch operations")
    try:
        plan = [_patch_prepare(change, check_path) for change in changes]
        paths = {item.path for item in plan}
        if len(paths) != len(plan) or any(paths.intersection(path.parents) for path in paths):
            raise ValueError("Patch paths must be unique and cannot contain one another")
        stage = Path(tempfile.mkdtemp(dir="."))
    except OSError:
        raise ValueError("Cannot access patch target or workspace") from None
    try:
        _patch_install(plan, stage)
    except OSError:
        raise RuntimeError("Patch outcome uncertain. Inspect the workspace before retrying") from None
    return {"changes": [
        {"op": item.op, "path": str(item.path),
         "sha256": hashlib.sha256(item.content).hexdigest() if item.content is not None else None}
        for item in plan
    ]}
