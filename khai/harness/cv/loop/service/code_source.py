# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The pure helpers of ``CodeBundles``: exact contextual edits, a bounded diff, a bounded read.

``apply_edits`` rewrites a bundle's ``files`` map by a list of ``{path, old, new}`` edits applied
in order: ``old`` must occur exactly once in the file (``""`` creates a new file only), ``new``
``None`` deletes the file only when ``old`` is its entire text, and every edit must change
something — a stale, ambiguous or no-op edit refuses the whole list before anything is kept
(``invalid_code_edit``; the caller raises it as a ``ValueError``). ``diff_files`` is a bounded
unified diff per changed path, ``slice_lines`` a bounded line window of one file.
"""

import difflib
from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Any

MAX_CODE_EDITS = 64  # the edits of one ``code-edit`` call, at most
MAX_EDIT_BYTES = 1 << 20  # the ``old`` + ``new`` text of every edit of a call, at most
MAX_DIFF_FILES = 64  # the changed paths one ``code-diff`` answers diffs for, at most
MAX_DIFF_BYTES = 64 * 1024  # the diff text of one ``code-diff`` answer, at most
MAX_SLICE_LINES = 400  # the lines one ``code-read`` slice answers, at most


def check_path(path: Any) -> str:
    """A canonical relative ``.py`` path, as a bundle's files hold (``ValueError`` otherwise):
    never absolute, ``..`` or a path that is not its own canonical form — no traversal out of the
    bundle."""
    if not isinstance(path, str):
        raise ValueError(f"edit path {path!r} is not a string")
    relative = PurePosixPath(path)
    if relative.is_absolute() or ".." in relative.parts or str(relative) != path or relative.suffix != ".py":
        raise ValueError(f"{path!r} is not a canonical relative .py path")
    return path


def _check_edit(index: int, edit: Any) -> tuple[str, str, str | None]:
    """One edit as ``(path, old, new)``; ``ValueError`` for any other shape."""
    if not isinstance(edit, Mapping) or set(edit) != {"path", "old", "new"}:
        raise ValueError(f"edit {index}: an edit is {{path, old, new}} and nothing else")
    path = check_path(edit["path"])
    old, new = edit["old"], edit["new"]
    if not isinstance(old, str) or not (new is None or isinstance(new, str)):
        raise ValueError(f"edit {index} ({path}): old is text, new is text or null")
    if old == new:
        raise ValueError(f"edit {index} ({path}) changes nothing")
    return path, old, new


def apply_edits(files: Mapping[str, str], edits: Any) -> dict[str, str]:
    """``files`` with ``edits`` applied in order; the whole list refused (``ValueError``) when it
    is empty, too big, malformed or any edit is stale (``old`` absent), ambiguous (``old`` occurs
    more than once), a no-op, a ``new`` file that already exists, a deletion whose ``old`` is not
    the whole file, or the result ends identical to what it began from."""
    if not isinstance(edits, list) or not edits:
        raise ValueError("edits are a non-empty list of {path, old, new}")
    if len(edits) > MAX_CODE_EDITS:
        raise ValueError(f"at most {MAX_CODE_EDITS} edits a call")
    result = dict(files)
    size = 0
    for index, raw in enumerate(edits):
        path, old, new = _check_edit(index, raw)
        size += len(old.encode()) + (len(new.encode()) if new is not None else 0)
        if size > MAX_EDIT_BYTES:
            raise ValueError(f"the edits' old and new text is at most {MAX_EDIT_BYTES} bytes")
        if old == "":
            if path in result:
                raise ValueError(f"edit {index} ({path}): an empty old only writes a new file; it exists")
            if not new:
                raise ValueError(f"edit {index} ({path}): a new file needs its text")
            result[path] = new
            continue
        if path not in result:
            raise ValueError(f"edit {index}: the bundle has no file {path}")
        source = result[path]
        if new is None:
            if source != old:
                raise ValueError(
                    f"edit {index} ({path}): a deletion's old is the file's whole text"
                )
            del result[path]
            continue
        first = source.find(old)
        if first == -1:
            raise ValueError(f"edit {index} ({path}): old is not in the file")
        if source.find(old, first + 1) != -1:
            raise ValueError(
                f"edit {index} ({path}): old occurs more than once; make it unambiguous"
            )
        result[path] = source.replace(old, new, 1)
    if result == dict(files):
        raise ValueError("the edits change nothing")
    return result


_NO_NEWLINE = "\\ No newline at end of file"  # the unified-diff marker a missing final newline gets


def _unified(path: str, before: str | None, after: str | None) -> str:
    """The unified diff of one path's ``before``/``after`` text, keeping a missing final newline
    visible (``splitlines`` would hide it)."""
    lines = difflib.unified_diff(
        (before or "").splitlines(keepends=True),
        (after or "").splitlines(keepends=True),
        fromfile=f"a/{path}",
        tofile=f"b/{path}",
    )
    out = []
    for line in lines:
        out.append(line)
        if not line.endswith("\n"):
            out.append("\n" + _NO_NEWLINE + "\n")
    return "".join(out)


def diff_files(before: Mapping[str, str], after: Mapping[str, str]) -> dict[str, Any]:
    """The bounded unified diff of ``before`` onto ``after``: ``changed`` the paths that differ
    (added, removed or modified, sorted — at most ``MAX_DIFF_FILES`` of them listed and diffed),
    ``files`` each one's ``change`` and its unified ``diff`` text — at most ``MAX_DIFF_BYTES`` of
    UTF-8 diff text, ``truncated`` when either bound cut the answer."""
    changed = sorted(path for path in set(before) | set(after) if before.get(path) != after.get(path))
    files: dict[str, Any] = {}
    truncated = len(changed) > MAX_DIFF_FILES
    size = 0
    for path in changed[:MAX_DIFF_FILES]:
        old, new = before.get(path), after.get(path)
        change = "added" if old is None else "removed" if new is None else "modified"
        diff = _unified(path, old, new)
        if size + len(diff.encode()) > MAX_DIFF_BYTES:
            truncated = True
            break
        files[path] = {"change": change, "diff": diff}
        size += len(diff.encode())
    return {"changed": changed[:MAX_DIFF_FILES], "files": files, "truncated": truncated}


def slice_lines(source: str, start: int, limit: int | None) -> dict[str, Any]:
    """Lines ``start``..(at most ``MAX_SLICE_LINES``, or ``limit`` when smaller) of ``source``
    (1-based): the ``lines``, where the next call continues (``next_start``, ``None`` at the end)
    and the file's ``lines_total``."""
    lines = source.splitlines()
    count = min(limit if limit is not None else MAX_SLICE_LINES, MAX_SLICE_LINES)
    window = lines[start - 1 : start - 1 + count]
    next_start = start + len(window) if start - 1 + len(window) < len(lines) else None
    return {"lines": window, "next_start": next_start, "lines_total": len(lines)}


__all__ = [
    "MAX_CODE_EDITS",
    "MAX_DIFF_BYTES",
    "MAX_DIFF_FILES",
    "MAX_EDIT_BYTES",
    "MAX_SLICE_LINES",
    "apply_edits",
    "check_path",
    "diff_files",
    "slice_lines",
]
