# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Workspace edits validate every preimage before applying a batch."""

import hashlib
import os
import stat
from pathlib import Path

import pytest

from khai.harness.tools._file_patch import apply_patch


@pytest.fixture(autouse=True)
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _create(name, text="new"):
    return {"op": "create", "path": name, "new_text": text}


def _edit(name, data, old, new):
    return {"op": "edit", "path": name, "sha256": _sha(data), "old_text": old, "new_text": new}


def _delete(name, data):
    return {"op": "delete", "path": name, "sha256": _sha(data)}


def _apply(*changes):
    return apply_patch(list(changes), lambda path: None)


def test_mixed_patch_preserves_permissions_and_exact_bytes():
    script = Path("run")
    original = b"#!/bin/sh\r\necho one\r\necho two\r\n"
    script.write_bytes(original)
    script.chmod(0o751)
    Path("old").write_bytes(b"")
    checked = []
    result = apply_patch([
        _create("a/b/data", "café"),
        _edit("run", original, "one\r\necho two", "three"),
        _delete("old", b""),
        _create("a/b/empty", ""),
    ], checked.append)

    updated = b"#!/bin/sh\r\necho three\r\n"
    assert checked == ["a/b/data", "run", "old", "a/b/empty"]
    assert result == {"changes": [
        {"op": "create", "path": "a/b/data", "sha256": _sha("café".encode())},
        {"op": "edit", "path": "run", "sha256": _sha(updated)},
        {"op": "delete", "path": "old", "sha256": None},
        {"op": "create", "path": "a/b/empty", "sha256": _sha(b"")},
    ]}
    assert script.read_bytes() == updated
    assert stat.S_IMODE(script.stat().st_mode) == 0o751
    assert Path("a/b/data").read_text() == "café"
    assert Path("a/b/empty").read_bytes() == b""
    assert set(Path().iterdir()) == {script, Path("a")}


def test_preserves_mode_with_restrictive_umask_and_no_chmod(monkeypatch):
    def denied(*args, **kwargs):
        raise PermissionError

    script = Path("run")
    script.write_bytes(b"one")
    script.chmod(0o755)
    monkeypatch.setattr(os, "chmod", denied)
    previous = os.umask(0o077)
    try:
        _apply(_edit("run", b"one", "one", "two"))
    finally:
        restored = os.umask(previous)
    assert restored == 0o077
    assert stat.S_IMODE(script.stat().st_mode) == 0o755


@pytest.mark.parametrize("changes", [
    None, [], [_create(str(n)) for n in range(17)], [None], [{}], [{"op": []}],
    [{"op": "rename", "path": "a"}], [{"op": "create", "path": "a"}], [_create("a", None)],
    [_create("a") | {"sha256": "bad"}], [_create("a", "\0")], [_create("a", "\ud800")],
    [_create("a"), _create("a")], [_create("a/b"), _create("a")],
])
def test_invalid_patch(changes):
    with pytest.raises(ValueError):
        apply_patch(changes, lambda path: None)
    assert not list(Path().iterdir())


@pytest.mark.parametrize("name", ["", ".", "../file", "/file", "a/../x", "./x", "a//b", "x\0", "\ud800"])
def test_noncanonical_paths_rejected(name):
    with pytest.raises(ValueError):
        _apply(_create(name))


def test_policy_rejection_is_redacted_and_precedes_writes():
    def reject(name):
        if name == "protected":
            raise ValueError(name)

    with pytest.raises(ValueError, match="^Invalid patch path$"):
        apply_patch([_create("dir/file"), _create("protected")], reject)
    assert not list(Path().iterdir())


@pytest.mark.parametrize("change", [
    _create("file"), _delete("missing", b""), _delete("file", b"wrong"),
    _edit("file", b"wrong", "aaa", "b"), _edit("file", b"aaa", "aa", "b"),
    _edit("file", b"aaa", "", "b"), _edit("file", b"aaa", "aaa", "aaa"),
    _edit("file", b"aaa", "zzz", "b"), _edit("file", b"aaa", "aaa", "a\0"),
])
def test_rejected_change_keeps_entire_batch_untouched(change):
    Path("file").write_bytes(b"aaa")
    with pytest.raises(ValueError):
        _apply(_create("new/child"), change)
    assert list(Path().iterdir()) == [Path("file")]
    assert Path("file").read_bytes() == b"aaa"


@pytest.mark.parametrize("data", [b"bad\xff", b"nul\0", b"a" * (1024 * 1024 + 1)],
                         ids=["invalid-utf8", "nul", "too-large"])
def test_delete_also_requires_bounded_text(data):
    Path("file").write_bytes(data)
    with pytest.raises(ValueError):
        _apply(_delete("file", data))
    assert Path("file").read_bytes() == data


def test_size_limit_applies_to_utf8_bytes_and_edit_result():
    text = "Z" + "a" * (1024 * 1024 - 1)
    with pytest.raises(ValueError):
        _apply(_create("file", text + "b"))
    _apply(_create("file", text))
    with pytest.raises(ValueError):
        _apply(_edit("file", text.encode(), "Z", "é"))
    assert Path("file").read_bytes() == text.encode()


def test_refuses_symlinks_hardlinks_directories_and_pipes():
    Path("real").mkdir()
    Path("real/file").write_bytes(b"data")
    Path("dirlink").symlink_to("real")
    Path("link").symlink_to("real/file")
    Path("dangling").symlink_to("absent")
    Path("original").write_bytes(b"data")
    Path("alias").hardlink_to("original")
    os.mkfifo("pipe")
    for name in ("real", "dirlink/file", "link", "alias", "original", "pipe"):
        with pytest.raises(ValueError):
            _apply(_delete(name, b"data"))
    for name in ("dirlink/child", "dangling", "real/file/child"):
        with pytest.raises(ValueError):
            _apply(_create(name))
    assert Path("dangling").is_symlink()
    assert not Path("real/child").exists()
    assert Path("real/file").read_bytes() == Path("original").read_bytes() == b"data"


@pytest.mark.parametrize("fail_rollback", [False, True])
def test_failed_install_restores_originals_or_reports_uncertainty(monkeypatch, fail_rollback):
    for name in ("first", "second", "last"):
        Path(name).write_bytes(b"before")
    replace = os.replace
    failed = False

    def fail_last(source, target):
        nonlocal failed
        if Path(target) == Path("last") and (not failed or fail_rollback):
            failed = True
            raise OSError("private details")
        return replace(source, target)

    monkeypatch.setattr(os, "replace", fail_last)
    with pytest.raises(RuntimeError if fail_rollback else ValueError) as exc:
        _apply(_edit("first", b"before", "before", "after"), _delete("second", b"before"),
               _create("nested/new/file"), _edit("last", b"before", "before", "after"))
    assert failed
    assert "private details" not in str(exc.value)
    assert not Path("nested").exists()
    assert Path("first").read_bytes() == Path("second").read_bytes() == b"before"
    if not fail_rollback:
        assert Path("last").read_bytes() == b"before"
        assert sorted(path.name for path in Path().iterdir()) == ["first", "last", "second"]
