# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read bounded UTF-8 files. This source also runs inside the sandbox."""

import hashlib
import io
import json
import os
import stat
from collections.abc import Callable, Iterator
from contextlib import closing
from pathlib import Path

_INSPECT_DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_INSPECT_FILE_BYTES = 1024 * 1024
_INSPECT_SCAN_BYTES = 32 * _INSPECT_FILE_BYTES
_INSPECT_ENTRIES = 4096
_INSPECT_LINE_CHARS = 240


def _inspect_read(parent: int, name: str, before: os.stat_result) -> str:
    """Check the opened inode, read a bounded number of bytes and preserve line endings."""
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
    try:
        current = os.fstat(fd)
        if (
            not os.path.samestat(before, current)
            or current.st_nlink != 1
            or not stat.S_ISREG(current.st_mode)
        ):
            raise ValueError("File changed during inspection")
        with os.fdopen(fd, "rb", closefd=False) as src:
            data = src.read(_INSPECT_FILE_BYTES + 1)
        after = os.fstat(fd)
        if len(data) != before.st_size or after.st_ctime_ns != before.st_ctime_ns:
            raise ValueError("File changed during inspection")
    finally:
        os.close(fd)
    return data.decode("utf-8")


def walk_text(
    root: Path | int,
    path: str,
    check_path: Callable[[str], None],
    excluded: dict,
    *,
    skipped: set[str] | None = None,
    directories: set[str] | None = None,
    file_only: bool = False,
) -> Iterator[tuple[str, str, bool]]:
    """Yield root-relative path, exact text and executable bit in sorted depth-first order."""
    parts = [] if path == "." else path.split("/")
    if any(part in ("", ".", "..") for part in parts) or (file_only and not parts):
        raise ValueError("Invalid relative file path")
    remaining_entries = _INSPECT_ENTRIES
    remaining_bytes = _INSPECT_SCAN_BYTES

    def skip(relative: str, reason: str) -> None:
        excluded[reason] = excluded.get(reason, 0) + 1
        if skipped is not None:
            skipped.add(relative)

    def visit(parent: int, prefix: str, selected: list[str]) -> Iterator[tuple[str, str, bool]]:
        nonlocal remaining_entries, remaining_bytes
        names = selected[:1]
        if not selected:
            with os.scandir(parent) as entries:
                for entry in entries:
                    remaining_entries -= 1
                    if remaining_entries < 0:
                        raise ValueError("Too many entries to inspect. Select a smaller directory")
                    names.append(entry.name)
        for name in sorted(names):
            relative = prefix + name
            try:
                check_path(relative)
            except ValueError:
                if selected:
                    raise
                skip(relative, "policy")
                continue
            info = os.stat(name, dir_fd=parent, follow_symlinks=False)
            if stat.S_ISDIR(info.st_mode):
                if file_only and len(selected) <= 1:
                    raise ValueError("Expected a regular file")
                if relative.count("/") >= 64:
                    raise ValueError("Directory nesting limit exceeded")
                if directories is not None:
                    directories.add(relative)
                child = os.open(name, _INSPECT_DIRECTORY, dir_fd=parent)
                try:
                    if not os.path.samestat(info, os.fstat(child)):
                        raise ValueError("Directory changed during inspection")
                    yield from visit(child, relative + "/", selected[1:])
                finally:
                    os.close(child)
            elif len(selected) > 1:
                raise ValueError("Expected a directory without links")
            elif stat.S_ISLNK(info.st_mode) or info.st_nlink > 1:
                skip(relative, "links")
            elif not stat.S_ISREG(info.st_mode):
                skip(relative, "special")
            elif info.st_size > _INSPECT_FILE_BYTES:
                skip(relative, "too_large")
            else:
                remaining_bytes -= info.st_size
                if remaining_bytes < 0:
                    raise ValueError("Too many bytes to inspect. Select a smaller directory")
                try:
                    text = _inspect_read(parent, name, info)
                except UnicodeDecodeError:
                    skip(relative, "binary")
                    continue
                if "\0" in text:
                    skip(relative, "binary")
                    continue
                yield relative, text, bool(info.st_mode & stat.S_IXUSR)

    try:
        if isinstance(root, int):
            directory = os.open(".", _INSPECT_DIRECTORY, dir_fd=root)
        else:
            directory = os.open(root, _INSPECT_DIRECTORY)
        try:
            yield from visit(directory, "", parts)
        finally:
            os.close(directory)
    except OSError as exc:
        raise ValueError("Path missing, inaccessible or changed during inspection") from exc


def _inspect_lines(text: str, query: str = "") -> Iterator[dict]:
    for number, line in enumerate(io.StringIO(text, newline=None), 1):
        line = line.removesuffix("\n")
        column = line.find(query)
        if column < 0:
            continue
        if len(line) <= _INSPECT_LINE_CHARS:
            yield {"line": number, "text": line}
        else:
            context = min(40, _INSPECT_LINE_CHARS - len(query))
            start = max(0, min(column - context, len(line) - _INSPECT_LINE_CHARS))
            yield {"line": number, "text": line[start : start + _INSPECT_LINE_CHARS], "clipped": True}


def _inspect_rows(files: Iterator, query: str | None) -> Iterator[dict]:
    for path, text, _ in files:
        data = text.encode("utf-8")
        digest = hashlib.sha256(data).hexdigest()
        if query is None:
            yield {"path": path, "bytes": len(data), "sha256": digest}
        else:
            for row in _inspect_lines(text, query):
                yield {"path": path, "sha256": digest, **row}


def inspect_files(tool: str, args: dict, root: Path, check_path: Callable[[str], None]) -> dict:
    """List, search or read a page, leaving room for metadata in the sandbox preview."""
    keys = {"list_files": "files", "search_files": "matches", "read_file": "lines"}
    if tool not in keys:
        raise ValueError("Unknown file inspection tool")
    read = tool == "read_file"
    query = None
    if tool == "search_files":
        query = args.get("query")
        if (
            not isinstance(query, str)
            or not 1 <= len(query) <= _INSPECT_LINE_CHARS
            or "\n" in query
            or "\r" in query
        ):
            raise ValueError("Expected a single-line search string of 1 to 240 characters")
    offset = int(args.get("start_line", 1)) - 1 if read else int(args.get("cursor", 0))
    limit = int(args.get("limit", 50))
    if offset < 0 or not 1 <= limit <= 100:
        raise ValueError("Invalid page range")
    rows = []
    more = "next_line" if read else "next_cursor"
    result = {keys[tool]: rows, more: None, "excluded": {}}
    path = args.get("path", ".")
    with closing(walk_text(root, path, check_path, result["excluded"], file_only=read)) as files:
        if read:
            item = next(files, None)
            if item is None:
                raise ValueError("Expected a UTF-8 file up to 1 MiB without links")
            data = item[1].encode("utf-8")
            result.update(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
            stream = _inspect_lines(item[1])
        else:
            stream = _inspect_rows(files, query)
        room = 5600  # Reserve 400 bytes for digest, exclusion counts and cursor.
        for index, row in enumerate(stream):
            if index < offset:
                continue
            room -= len(json.dumps(row)) + 2
            if len(rows) == limit or room < 0:
                if not rows:
                    raise ValueError("File name too large for inspection")
                result[more] = index + int(read)
                break
            rows.append(row)
    return result
