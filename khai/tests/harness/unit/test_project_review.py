# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The review planner reproduces only the exact tree and bytes of a KHAI export."""

import os

import pytest

from khai.core.contracts.script_provenance import MAX_PATCH_BYTES
from khai.harness.tools._file_inspect import walk_text
from khai.harness.tools._workspace import _diff, _manifest, _snapshot
from khai.harness.tools.project_review import plan_project


def _export(base, current):
    _, patch = _diff(base, current, set(), set(), MAX_PATCH_BYTES)
    return patch.decode(), _manifest(base), _manifest(current)


def test_round_trip_from_pinned_root_preserves_the_original(tmp_path):
    old_lines = "line\r\n" * 20 + "last"
    (tmp_path / "old").write_bytes(old_lines.encode())
    (tmp_path / "old").chmod(0o700)
    (tmp_path / "remove").write_bytes(b"gone\n")
    (tmp_path / "empty").touch()
    (tmp_path / "mode").write_bytes(b"unchanged")
    (tmp_path / "mode").chmod(0o600)
    base = _snapshot(tmp_path, walk_text)[0]
    updated = {
        "old": ("first\n" + old_lines.replace("last", "different"), False),
        "mode": ("unchanged", True),
        "nested b/改 名": ("--- a\n+++ b\ndiff --git a/a b/a\n@@ -1 +1 @@\r\n🐍", True),
        "new": ("", False),
    }
    args = _export(base, updated)
    assert args[0].count("\n@@ ") >= 3
    fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        plan = plan_project(fd, *args)
        assert plan == plan_project(fd, *args) == plan_project(tmp_path, *args)
    finally:
        os.close(fd)
    assert [item.path for item in plan] == sorted(base.keys() | updated.keys())
    for item in plan:
        before, before_mode = base.get(item.path, (None, False))
        after, after_mode = updated.get(item.path, (None, False))
        assert item.before == (before.encode() if before is not None else None)
        assert item.after == (after.encode() if after is not None else None)
        assert (item.before_executable, item.after_executable) == (before_mode, after_mode)
    assert _snapshot(tmp_path, walk_text)[0] == base


@pytest.mark.parametrize("text", [
    "", "\n", "a", "a\n", "a\r\n", "\r", "a\n\n", "\n\n\n", "a\rb", "🐍\n", "\u2028",
])
def test_exact_line_endings(tmp_path, text):
    path = tmp_path / "x"
    path.write_bytes(text.encode())
    path.chmod(0o600)
    base = _snapshot(tmp_path, walk_text)[0]
    for updated in ("", "\n", "a", "a\n", "a\r\n", "🐍", "a\r"):
        if text != updated:
            change, = plan_project(tmp_path, *_export(base, {"x": (updated, False)}))
            assert change.before == text.encode() and change.after == updated.encode()


def test_reject_stale_unrelated_file_or_mismatched_evidence(tmp_path):
    other = tmp_path / "unrelated"
    other.write_text("before")
    base = _snapshot(tmp_path, walk_text)[0]
    patch, original, final = _export(base, {**base, "new": ("ok", False)})
    with pytest.raises(ValueError, match="exported project"):
        plan_project(tmp_path, patch, original, "0" * 64)
    other.write_text("after")
    with pytest.raises(ValueError, match="changed"):
        plan_project(tmp_path, patch, original, final)
    assert other.read_text() == "after" and not (tmp_path / "new").exists()


@pytest.mark.parametrize("name", [
    "/tmp/file", "../outside", "a/../b", ".env", ".git/config", "a\\b", "folder/.hidden", "x\ny",
])
def test_reject_disallowed_paths_even_with_matching_digests(tmp_path, name):
    with pytest.raises(ValueError) as fault:
        plan_project(tmp_path, *_export({}, {name: ("private", False)}))
    assert "private" not in str(fault.value)
    assert not list(tmp_path.iterdir())


def test_reject_noncanonical_or_corrupt_patches(tmp_path):
    (tmp_path / "old").write_text("before\n")
    base = _snapshot(tmp_path, walk_text)[0]
    patch, original, final = _export(base, {"old": ("after\n", False)})
    for invalid in (
        "", patch[:-1], patch + patch, patch + "garbage\n", patch.replace("before", "fault"),
        patch.replace("b/old", "b/other"), patch.replace("+1 @@", "+3 @@"), patch.replace("-1 +", "-2 +"),
        patch.replace("+after", "+secret\x00"), patch.replace("+after", "+\ud800"),
        patch + "x" * MAX_PATCH_BYTES,
    ):
        assert invalid != patch
        with pytest.raises(ValueError):
            plan_project(tmp_path, invalid, original, final)


def test_reject_unsafe_overlaps(tmp_path):
    (tmp_path / "empty").mkdir()
    (tmp_path / "data").write_bytes(b"a\0b")
    (tmp_path / "link").symlink_to("empty")
    for target in ("empty", "data", "link", "link/child"):
        with pytest.raises(ValueError):
            plan_project(tmp_path, *_export({}, {target: ("contents", False)}))
    (tmp_path / "file").write_text("contents")
    base = _snapshot(tmp_path, walk_text)[0]
    with pytest.raises(ValueError, match="directory"):
        plan_project(tmp_path, *_export(base, {"file/sub": ("contents", False)}))


def test_enforce_change_and_file_limits(tmp_path):
    updates = {str(i): ("", False) for i in range(128)}
    assert len(plan_project(tmp_path, *_export({}, updates))) == 128
    with pytest.raises(ValueError, match="128"):
        plan_project(tmp_path, *_export({}, {**updates, "one_more": ("", False)}))
    text = "a\n" * (512 * 1024)
    (tmp_path / "large").write_bytes(text.encode())
    base = _snapshot(tmp_path, walk_text)[0]
    with pytest.raises(ValueError, match="size limit"):
        plan_project(tmp_path, *_export(base, {"large": ("x" + text, False)}))
