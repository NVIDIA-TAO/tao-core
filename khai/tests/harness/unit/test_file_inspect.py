# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for the source executed inside the sandbox."""

import hashlib
import json
import os

import pytest

from khai.harness.tools import _file_inspect
from khai.harness.tools._file_inspect import inspect_files, walk_text


def _check(path: str) -> None:
    if any(part.startswith(".") or part == "inputs" for part in path.split("/")):
        raise ValueError("Restricted path")


def test_list_pages_have_stable_root_relative_paths_and_exact_digests(tmp_path):
    (tmp_path / "z").write_bytes(b"")
    (tmp_path / "a").mkdir()
    content = "a\r\n猫\n".encode()
    (tmp_path / "a/plain").write_bytes(content)
    (tmp_path / "a/plain").chmod(0o700)
    expected = {"path": "a/plain", "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}
    page = inspect_files("list_files", {"limit": 1}, tmp_path, _check)
    assert page == {"files": [expected], "next_cursor": 1, "excluded": {}}
    last = inspect_files("list_files", {"cursor": page["next_cursor"]}, tmp_path, _check)
    assert [f["path"] for f in last["files"]] == ["z"]
    assert last["next_cursor"] is None
    assert inspect_files("list_files", {"path": "a"}, tmp_path, _check)["files"] == [expected]
    assert list(walk_text(tmp_path, ".", _check, {})) == [
        ("a/plain", content.decode(), True),
        ("z", "", False),
    ]


def test_read_line_ranges_and_search_literal(tmp_path):
    data = b"\r\n[*]\r\nxyz\r\n[*]tail"
    (tmp_path / "file").write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    page = inspect_files("read_file", {"path": "file", "limit": 2}, tmp_path, _check)
    assert page == {
        "sha256": digest,
        "bytes": len(data),
        "lines": [{"line": 1, "text": ""}, {"line": 2, "text": "[*]"}],
        "next_line": 3,
        "excluded": {},
    }
    last = inspect_files("read_file", {"path": "file", "start_line": page["next_line"]}, tmp_path, _check)
    assert last["lines"] == [{"line": 3, "text": "xyz"}, {"line": 4, "text": "[*]tail"}]
    assert last["next_line"] is None
    first = inspect_files("search_files", {"query": "[*]", "limit": 1}, tmp_path, _check)
    assert first["matches"] == [{"path": "file", "sha256": digest, "line": 2, "text": "[*]"}]
    assert first["next_cursor"] == 1
    second = inspect_files("search_files", {"query": "[*]", "cursor": 1}, tmp_path, _check)
    assert second["matches"] == [{"path": "file", "sha256": digest, "line": 4, "text": "[*]tail"}]
    assert second["next_cursor"] is None


@pytest.mark.parametrize("tool", ["read_file", "search_files"])
def test_pages_fit_ascii_json_without_loss_of_continuation(tmp_path, tool):
    (tmp_path / "file").write_text(("🌊" * 500 + "needle\n") * 15)
    args = {"limit": 100, "path": "file"}
    if tool == "search_files":
        args["query"] = "needle"
    numbers = []
    for _ in range(15):
        page = inspect_files(tool, args, tmp_path, _check)
        assert len(json.dumps(page)) < 6000
        for row in page.get("lines") or page["matches"]:
            numbers.append(row["line"])
            assert row["clipped"] is True
            if tool == "search_files":
                assert "needle" in row["text"]
        if tool == "search_files":
            args["cursor"] = page["next_cursor"]
            if args["cursor"] is None:
                break
        else:
            args["start_line"] = page["next_line"]
            if args["start_line"] is None:
                break
    assert numbers == list(range(1, 16))


def test_longest_allowed_query_is_visible_in_clipped_results(tmp_path):
    query = "x" * 240
    (tmp_path / "file").write_text("a" * 100 + query + "b" * 100)
    result = inspect_files("search_files", {"query": query}, tmp_path, _check)
    (row,) = result["matches"]
    assert row["text"] == query
    assert row["clipped"] is True


def test_exclusions_are_counted_and_never_returned_as_text(tmp_path):
    (tmp_path / ".env").write_text("secret")
    (tmp_path / "inputs").mkdir()
    (tmp_path / "inputs/key").write_text("secret")
    (tmp_path / "symlink").symlink_to("inputs")
    (tmp_path / "hardlink").hardlink_to(tmp_path / ".env")
    (tmp_path / "data").write_bytes(b"secret\0")
    (tmp_path / "encoding").write_bytes(b"secret\xff")
    (tmp_path / "huge").write_bytes(b"0" * (1024 * 1024 + 1))
    os.mkfifo(tmp_path / "pipe")
    excluded, skipped = {}, set()
    assert list(walk_text(tmp_path, ".", _check, excluded, skipped=skipped)) == []
    assert skipped == {entry.name for entry in tmp_path.iterdir()}
    assert excluded == {"binary": 2, "too_large": 1, "links": 2, "policy": 2, "special": 1}
    assert inspect_files("search_files", {"query": "secret"}, tmp_path, _check) == {
        "matches": [],
        "next_cursor": None,
        "excluded": excluded,
    }
    for path in [*skipped, "symlink/key", "inputs/key", "../outside", "/etc/passwd", "missing", "."]:
        with pytest.raises(ValueError):
            inspect_files("read_file", {"path": path}, tmp_path, _check)
    with pytest.raises(ValueError):
        list(walk_text(tmp_path / "symlink", ".", _check, {}))


@pytest.mark.parametrize("field", ["_INSPECT_ENTRIES", "_INSPECT_SCAN_BYTES"])
def test_budgets_fail_without_partial_snapshot(tmp_path, monkeypatch, field):
    (tmp_path / "a").write_bytes(b"0")
    (tmp_path / "b").write_bytes(b"1")
    monkeypatch.setattr(_file_inspect, field, 1)
    with pytest.raises(ValueError, match="Select a smaller directory"):
        list(walk_text(tmp_path, ".", _check, {}))


@pytest.mark.parametrize("swap", ["directory", "file", "inode", "directory_inode", "to_directory"])
def test_replaced_entry_cannot_redirect_open(tmp_path, monkeypatch, swap):
    root = tmp_path / "root"
    target = root / "sub"
    target.mkdir(parents=True)
    (target / "x").write_text("public")
    (tmp_path / "x").write_text("secret")
    real_open = os.open

    def replace_before_open(name, flags, **kwargs):
        if name == "sub" and swap in ("directory", "directory_inode"):
            target.rename(root / "old")
            if swap == "directory":
                target.symlink_to(tmp_path)
            else:
                target.mkdir()
                (target / "x").write_text("secret")
        elif name == "x" and swap in ("file", "inode", "to_directory"):
            (target / "x").rename(target / "old")
            if swap == "file":
                (target / "x").symlink_to(tmp_path / "x")
            elif swap == "to_directory":
                (target / "x").mkdir()
            else:
                (target / "x").write_text("secret")
        return real_open(name, flags, **kwargs)

    monkeypatch.setattr(os, "open", replace_before_open)
    with pytest.raises(ValueError, match="changed during inspection"):
        inspect_files("read_file", {"path": "sub/x"}, root, _check)


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("list_files", {"limit": 101}),
        ("list_files", {"cursor": -1}),
        ("search_files", {"query": ""}),
        ("search_files", {"query": "x" * 241}),
        ("search_files", {"query": "a\nb"}),
        ("read_file", {"start_line": 0}),
        ("read_file", {}),
        ("invalid", {}),
    ],
)
def test_bad_arguments_fail(tool, args, tmp_path):
    with pytest.raises(ValueError):
        inspect_files(tool, args, tmp_path, _check)
