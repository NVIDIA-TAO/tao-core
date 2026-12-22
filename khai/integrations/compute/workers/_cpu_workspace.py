# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private snapshot helper run with isolated Python inside a fresh OpenShell sandbox.

Only the standard library is available. Restore before the first user process and
capture only after the trusted supervisor has terminated every descendant. Nothing
in an untrusted tree is opened on either the worker host or the gateway.
"""

import base64
import hashlib
import json
import os
import stat
import sys
from pathlib import Path

_ENTRIES = 4096
_ROOTS = 8
CHUNK_BYTES = 512 * 1024
_INPUT_FILE = 1024 * 1024


def _relative(name: str) -> Path:
    parts = name.split("/")
    if (
        len(parts) > 65 or len(name.encode()) > 512 or not name.isprintable()
        or "\\" in name or any(p in ("", ".", "..") for p in parts)
    ):
        raise ValueError
    return Path(*parts)


def _unique(pairs: list) -> dict:
    tree = dict(pairs)
    if len(tree) != len(pairs) or len(tree) > _ENTRIES:
        raise ValueError
    return tree


def _restore(kind: str, raw: bytes) -> int:
    """Rebuild a tree solely from regular file contents and the owner executable bit."""
    data = json.loads(raw.decode(), object_pairs_hook=_unique)
    inputs = kind == "inputs"
    if inputs:
        if not isinstance(data, list) or len(data) > _ROOTS:
            raise ValueError
        Path("inputs").mkdir()
        trees = [(Path("inputs", str(index)), tree) for index, tree in enumerate(data)]
    elif kind == "workspace":
        trees = [(Path("work"), data)]
    else:
        raise ValueError
    entries = set()
    for root, tree in trees:
        root.mkdir()
        if not isinstance(tree, dict):
            raise ValueError
        for name, item in tree.items():
            path = _relative(name)
            target = root / path
            # Count implicit parents too. A flat map cannot allocate unbounded directories.
            entries.add(target)
            entries.update(root / p for p in path.parents if p.parts)
            if len(entries) > _ENTRIES:
                raise ValueError
            if item is None and not inputs:
                target.mkdir(parents=True, exist_ok=True)
                continue
            if (
                not isinstance(item, list) or len(item) != 2
                or not isinstance(item[0], str) or type(item[1]) is not bool
            ):
                raise ValueError
            contents = base64.b64decode(item[0], validate=True)
            if base64.b64encode(contents).decode() != item[0]:
                raise ValueError
            if inputs and (len(contents) > _INPUT_FILE or "\0" in contents.decode()):
                raise ValueError
            target.parent.mkdir(parents=True, exist_ok=True)
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
            with os.fdopen(os.open(target, flags, 0o700 if item[1] else 0o600), "wb") as out:
                out.write(contents)
    return len(trees) if inputs else 0


def _receive(limit: int, kind: str, digest: str, offset: int, size: int) -> None:
    """Accept a bounded stdin chunk. No command ever runs against partial data."""
    if kind not in ("workspace", "inputs") or not 0 <= offset < size <= limit:
        raise ValueError
    chunk = sys.stdin.buffer.read(CHUNK_BYTES + 1)
    if len(chunk) != min(CHUNK_BYTES, size - offset):
        raise ValueError
    path = Path(".khai-" + kind)
    flags = os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK
    if offset == 0:
        flags |= os.O_CREAT | os.O_EXCL
    with os.fdopen(os.open(path, flags, 0o600), "r+b") as stream:
        if stream.seek(0, os.SEEK_END) != offset:
            raise ValueError
        stream.write(chunk)
        if offset + len(chunk) < size:
            print("more")
            return
        stream.seek(0)
        data = stream.read(limit + 1)
    path.unlink()
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError
    print(f"ready:{_restore(kind, data)}")


def _capture(limit: int) -> bytes:
    """Read an untrusted, possibly sparse tree. Reject all links and special files."""
    tree = {}
    remaining = limit
    directory = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW

    def visit(parent: int, prefix: str) -> None:
        nonlocal remaining
        with os.scandir(parent) as entries:
            for entry in entries:
                if len(tree) >= _ENTRIES:
                    raise ValueError
                name = prefix + entry.name
                _relative(name)
                before = entry.stat(follow_symlinks=False)
                if stat.S_ISDIR(before.st_mode):
                    tree[name] = None
                    child = os.open(entry.name, directory, dir_fd=parent)
                    try:
                        if not os.path.samestat(before, os.fstat(child)):
                            raise ValueError
                        visit(child, name + "/")
                    finally:
                        os.close(child)
                    continue
                if (
                    not stat.S_ISREG(before.st_mode) or before.st_nlink != 1
                    or before.st_size > remaining
                ):
                    raise ValueError
                flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
                with os.fdopen(os.open(entry.name, flags, dir_fd=parent), "rb") as stream:
                    if not os.path.samestat(before, os.fstat(stream.fileno())):
                        raise ValueError
                    data = stream.read(before.st_size + 1)
                    after = os.fstat(stream.fileno())
                    if len(data) != before.st_size or after.st_ctime_ns != before.st_ctime_ns:
                        raise ValueError
                encoded = base64.b64encode(data).decode()
                remaining -= len(encoded)
                if remaining < 0:
                    raise ValueError
                tree[name] = [encoded, bool(before.st_mode & stat.S_IXUSR)]

    root = os.open("work", directory)
    try:
        visit(root, "")
    finally:
        os.close(root)
    raw = json.dumps(tree, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    if len(raw) > limit:
        raise ValueError
    return raw


if __name__ == "__main__":
    os.umask(0o077)
    try:
        _limit = int(sys.argv[1])
        if len(sys.argv) == 2:
            _raw = _capture(_limit)
            sys.stdout.buffer.write(hashlib.sha256(_raw).hexdigest().encode() + b"\n" + _raw)
        else:
            _receive(_limit, sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    except (ValueError, OSError, RecursionError):
        sys.exit(1)
