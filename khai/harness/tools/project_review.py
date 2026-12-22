# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reconstruct a proposed file set in memory. Nothing in the checkout is run or written."""

import re
from pathlib import Path

from khai.core.contracts.project_patch import FileChange
from khai.core.contracts.script_provenance import MAX_PATCH_BYTES, patch_sha256
from khai.harness.tools._file_inspect import (
    _INSPECT_ENTRIES,
    _INSPECT_FILE_BYTES,
    _INSPECT_SCAN_BYTES,
    walk_text,
)
from khai.harness.tools._workspace import _diff, _lf_lines, _manifest, _snapshot, check_path

_PREFIX = "diff --git a/"
_HUNK = re.compile(r"@@ -([0-9]{1,7})(?:,([0-9]{1,7}))? \+[0-9]{1,7}(?:,[0-9]{1,7})? @@")
_NO_LF = r"\ No newline at end of file"
_INVALID = "Expected an exact, unmodified KHAI text patch"
_File = tuple[str, bool]


def _reconstruct(old: _File | None, body: str) -> _File | None:
    """Use exact source offsets. Re-encoding later checks all headers, counts and deleted content."""
    if body.startswith("deleted file mode "):
        return None
    text, executable = old or ("", False)
    source = _lf_lines(text)
    result = []
    cursor = None
    lines = body.split("\n")
    for index, line in enumerate(lines):
        if match := _HUNK.fullmatch(line):
            start = int(match[1]) - int(match[2] != "0")
            if not (cursor or 0) <= start <= len(source):
                raise ValueError(_INVALID)
            result.extend(source[cursor:start])
            cursor = start
        elif cursor is None:
            if line.startswith(("new file mode ", "new mode ")):
                executable = line.endswith(" 100755")
        elif line != _NO_LF:
            if not line or line[0] not in " +-":
                raise ValueError(_INVALID)
            content = line[1:]
            if index + 1 == len(lines) or lines[index + 1] != _NO_LF:
                content += "\n"
            if line[0] != "+":
                if cursor >= len(source) or source[cursor] != content:
                    raise ValueError(_INVALID)
                cursor += 1
            if line[0] != "-":
                result.append(content)
    result.extend(source[cursor:])
    return "".join(result), executable


def plan_project(
    root: Path | int, patch: str, base_sha256: str, workspace_sha256: str,
) -> tuple[FileChange, ...]:
    """Resolve a saved KHAI export against the pinned original and verify both manifests."""
    if not patch_sha256(patch) or not patch.startswith(_PREFIX) or not patch.endswith("\n"):
        raise ValueError(_INVALID)
    sections = patch[len(_PREFIX):-1].split("\n" + _PREFIX, 128)
    if len(sections) > 128:
        raise ValueError("Direct application supports up to 128 changed files")

    directories = set()
    base, digest, _, skipped = _snapshot(root, walk_text, directories=directories)
    if digest != base_sha256:
        raise ValueError("The original project has changed since import")
    current = base.copy()
    changes = []
    for section in sections:
        header, _, body = section.partition("\n")
        # KHAI repeats the same path on both sides. The name may itself contain ' b/'.
        name = header[:(len(header) - 3) // 2]
        if header != f"{name} b/{name}" or (changes and name <= changes[-1].path):
            raise ValueError(_INVALID)
        check_path("project/" + name)
        parents = {str(parent) for parent in Path(name).parents if parent != Path(".")}
        if name in directories or any(parent in base or parent in current for parent in parents):
            raise ValueError("A file and directory cannot replace each other")
        directories.update(parents)

        old = base.get(name)
        new = _reconstruct(old, body)
        if old == new:
            raise ValueError(_INVALID)
        if new is None:
            del current[name]
        else:
            if len(new[0].encode()) > _INSPECT_FILE_BYTES:
                raise ValueError("Updated file exceeds the size limit")
            current[name] = new
        changes.append(FileChange(
            path=name, before=old[0].encode() if old else None, after=new[0].encode() if new else None,
            before_executable=old[1] if old else False, after_executable=new[1] if new else False,
        ))

    if (len(current) + len(directories) + len(skipped) > _INSPECT_ENTRIES
            or sum(len(text.encode()) for text, _ in current.values()) > _INSPECT_SCAN_BYTES):
        raise ValueError("Updated project exceeds scan limits")
    if _manifest(current) != workspace_sha256:
        raise ValueError("The patch does not produce the exported project")
    _, canonical = _diff(base, current, skipped, set(), MAX_PATCH_BYTES)
    if canonical != patch.encode():
        raise ValueError(_INVALID)
    return tuple(changes)
