# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Write-back, rollback and crash recovery on disposable checkout and receipt directories."""

import json
import os
import stat
from uuid import uuid4

import pytest

from khai.core.contracts.project_patch import FileChange
from khai.integrations.storage import project_apply
from khai.integrations.storage.local_datasets import directory
from khai.integrations.storage.project_apply import ProjectJournal, ProjectWriter


@pytest.fixture
def project(tmp_path):
    root, work = tmp_path / "checkout", tmp_path / "work"
    root.mkdir(mode=0o700)
    work.mkdir(mode=0o700)
    with directory(root) as checkout, directory(work) as receipts:
        yield root, ProjectWriter(checkout, ProjectJournal(receipts, "s", "r"))


def _change(path, before, after, old_exec=False, new_exec=False):
    return FileChange(
        path=path, before=before, after=after, before_executable=old_exec, after_executable=new_exec,
    )


def _review(writer, changes):
    items = writer.inspect(changes)
    for item in items:
        item["temporary"] = ".khai-" + uuid4().hex
    record = {
        "version": 1, "session_id": "s", "record_id": "r", "state": "review", "patch_sha256": "0" * 64,
        "dirs": {}, "staged": {}, "items": items,
    }
    writer.journal.save(record)
    return record


def _batch(root):
    (root / "edit").write_bytes(b"local preimage\r\n")
    (root / "edit").chmod(0o640)
    (root / "remove").write_bytes(b"delete me")
    return (
        _change("edit", b"local preimage\r\n", b"retained postimage\n"),
        _change("new/sub/file", None, b"", new_exec=True),
        _change("remove", b"delete me", None),
    )


def test_durable_commit_matches_exact_contents_and_leaves_no_backups(project):
    root, writer = project
    changes = _batch(root)
    record = _review(writer, changes)
    assert writer.journal.load() == record
    assert ProjectJournal(writer.journal.work, "other", "r").load() is None
    assert ProjectJournal(writer.journal.work, "s", "other").load() is None
    result = writer.apply(record, changes)
    assert result["state"] == "applied"
    assert result["applied"] == [item.path for item in changes]
    assert result["pending"] == result["conflicts"] == result["backups"] == []
    assert (root / "edit").read_bytes() == changes[0].after
    assert stat.S_IMODE((root / "edit").stat().st_mode) == 0o640
    assert (root / "new/sub/file").read_bytes() == b""
    assert stat.S_IMODE((root / "new/sub/file").stat().st_mode) == 0o700
    assert not (root / "remove").exists() and not list(root.rglob(".khai-*"))
    receipt = ProjectJournal(writer.journal.work, "s", "r").load()
    assert receipt["receipt"] == result
    assert "local preimage" not in str(receipt) and "retained postimage" not in str(receipt)


@pytest.mark.parametrize("before,after", [(0o755, 0o644), (0o640, 0o740)])
def test_mode_only_change(project, before, after):
    root, writer = project
    file = root / "tool"
    file.write_bytes(b"unchanged")
    file.chmod(before)
    changes = (_change("tool", b"unchanged", b"unchanged", bool(before & 0o100), bool(after & 0o100)),)
    assert writer.apply(_review(writer, changes), changes)["state"] == "applied"
    assert stat.S_IMODE(file.stat().st_mode) == after
    assert file.read_bytes() == b"unchanged"


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "ancestor", "fifo", "world", "special", "directory"])
def test_reject_unsafe_targets_before_approval(project, kind):
    root, writer = project
    outside = root.parent / "outside"
    outside.write_bytes(b"original")
    target = root / "target"
    if kind == "symlink":
        target.symlink_to(outside)
    elif kind == "hardlink":
        os.link(outside, target)
    elif kind == "ancestor":
        target.symlink_to(root.parent, target_is_directory=True)
        target /= "outside"
    elif kind == "fifo":
        os.mkfifo(target)
    elif kind == "directory":
        target.mkdir()
    else:
        target.write_bytes(b"original")
        target.chmod(0o666 if kind == "world" else 0o4644)
    with pytest.raises((OSError, ValueError)):
        writer.inspect((_change(str(target.relative_to(root)), b"original", b"overwrite"),))
    assert outside.read_bytes() == b"original"
    assert writer.journal.load() is None


@pytest.mark.parametrize("kind", ["newer", "changed", "insecure", "linked"])
def test_receipt_must_be_trusted_and_intact(project, kind):
    root, writer = project
    record = _review(writer, _batch(root))
    path = root.parent / "work" / writer.journal.name
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    if kind == "newer":
        writer.journal.save(dict(record, version=2))
    elif kind == "changed":
        path.write_text(json.dumps({**json.loads(path.read_bytes()), "state": "applied"}))
    elif kind == "insecure":
        path.chmod(0o644)
    else:
        os.link(path, root.parent / "alias")
    with pytest.raises(ValueError):
        writer.journal.load()


@pytest.mark.parametrize("after_rename", [False, True])
def test_failure_in_last_operation_restores_files_and_tree(project, monkeypatch, after_rename):
    root, writer = project
    changes = _batch(root)
    record = _review(writer, changes)
    before = {path: (path.stat().st_ino, path.read_bytes()) for path in root.iterdir()}
    rename = project_apply._rename

    def fail(parent, src, dst, *, exchange):
        if src != "remove" or after_rename:
            rename(parent, src, dst, exchange=exchange)
        if src == "remove":
            raise OSError("simulated installation failure")

    monkeypatch.setattr(project_apply, "_rename", fail)
    result = writer.apply(record, changes)
    assert result["state"] == "rolled_back" and writer.journal.load()["receipt"] == result
    assert {path: (path.stat().st_ino, path.read_bytes()) for path in root.iterdir()} == before


class _Crash(BaseException):
    """Interrupt the writer without allowing normal exception handling to clean up."""


def _crash(writer, changes, monkeypatch, committed):
    record = _review(writer, changes)
    save = writer.journal.save

    def stop(state):
        save(state)
        if committed and state["state"] == "cleanup_pending":
            raise _Crash
        if not committed and "new/sub/file" in state["staged"]:
            raise _Crash

    with monkeypatch.context() as patch:
        patch.setattr(writer.journal, "save", stop)
        with pytest.raises(_Crash):
            writer.apply(record, changes)
    reopened = ProjectWriter(writer.root, ProjectJournal(writer.journal.work, "s", "r"))
    durable = reopened.journal.load()
    assert durable["state"] == ("cleanup_pending" if committed else "interrupted")
    return reopened, durable


@pytest.mark.parametrize("committed", [False, True])
def test_crash_uses_durable_commit_point_for_cleanup_or_rollback(project, monkeypatch, committed):
    root, writer = project
    changes = _batch(root)
    writer, record = _crash(writer, changes, monkeypatch, committed)
    assert (root / "edit").read_bytes() == changes[0].after
    result = writer.recover(record)
    assert result["state"] == ("applied" if committed else "rolled_back")
    assert (root / "edit").read_bytes() == (changes[0].after if committed else changes[0].before)
    assert (root / "new").exists() == committed
    assert (root / "remove").exists() != committed
    assert not list(root.rglob(".khai-*"))
    assert writer.journal.load()["receipt"] == result


@pytest.mark.parametrize("committed", [False, True])
def test_recovery_never_overwrites_a_later_user_edit(project, monkeypatch, committed):
    root, writer = project
    changes = _batch(root)
    writer, record = _crash(writer, changes, monkeypatch, committed)
    (root / "edit").write_bytes(b"later user changes")
    result = writer.recover(record)
    assert result["state"] == ("cleanup_pending" if committed else "partial")
    assert result["conflicts"] == ["edit"]
    assert (root / "edit").read_bytes() == b"later user changes"
    backup, = result["backups"]
    assert (root / backup).read_bytes() == changes[0].before
    assert writer.recover(writer.journal.load()) == result
    assert (root / "edit").read_bytes() == b"later user changes"


@pytest.mark.parametrize("scope", ["root", "parent"])
def test_world_writable_project_or_target_parent_is_rejected(project, scope):
    root, writer = project
    parent = root / "dir"
    parent.mkdir()
    (root if scope == "root" else parent).chmod(0o777)
    with pytest.raises(ValueError):
        ProjectWriter(writer.root, writer.journal).inspect((_change("dir/new", None, b"private"),))
    assert not (parent / "new").exists()


def test_parent_replaced_after_review_cannot_redirect_a_write(project):
    root, writer = project
    existing = root / "src"
    existing.mkdir()
    changes = (_change("src/file", None, b"new"),)
    record = _review(writer, changes)
    outside = root.parent / "outside"
    existing.rename(outside)
    existing.symlink_to(outside, target_is_directory=True)
    result = writer.apply(record, changes)
    assert result["state"] == "partial" and result["conflicts"] == ["src/file"]
    assert not list(outside.iterdir())


def test_same_content_replacement_is_a_conflict_even_when_hash_matches(project):
    root, writer = project
    changes = _batch(root)
    record = _review(writer, changes)
    original = root / "edit"
    replacement = root / "replacement"
    replacement.write_bytes(original.read_bytes())
    replacement.chmod(0o640)
    replacement.replace(original)
    replacement_id = original.stat().st_ino
    result = writer.apply(record, changes)
    assert result["state"] == "partial" and result["conflicts"] == ["edit"]
    assert original.stat().st_ino == replacement_id and original.read_bytes() == changes[0].before
    assert not (root / "new").exists()


@pytest.mark.parametrize("during_recovery", [False, True])
def test_edit_between_validation_and_exchange_remains_at_its_original_path(
    project, monkeypatch, during_recovery,
):
    root, writer = project
    changes = _batch(root)
    if during_recovery:
        writer, record = _crash(writer, changes, monkeypatch, committed=False)
    else:
        record = _review(writer, changes)
    rename = project_apply._rename
    raced = False

    def race(parent, src, dst, *, exchange):
        nonlocal raced
        if "edit" in (src, dst) and not raced:
            (root / "edit").write_bytes(b"user saved just before exchange")
            raced = True
        rename(parent, src, dst, exchange=exchange)

    monkeypatch.setattr(project_apply, "_rename", race)
    result = writer.recover(record) if during_recovery else writer.apply(record, changes)
    assert raced and result["conflicts"] == ["edit"]
    assert (root / "edit").read_bytes() == b"user saved just before exchange"


def test_stage_error_cleans_up_the_unpublished_file(project, monkeypatch):
    root, writer = project
    changes = _batch(root)
    record = _review(writer, changes)
    fchmod = os.fchmod

    def fail(fd, mode):
        if mode == 0o640:  # Fail the edited file after writing, never the journal.
            raise OSError("failed staging")
        fchmod(fd, mode)

    monkeypatch.setattr(os, "fchmod", fail)
    result = writer.apply(record, changes)
    assert (root / "edit").read_bytes() == changes[0].before
    assert not list(root.rglob(".khai-*"))
    assert result["state"] == "rolled_back"


@pytest.mark.parametrize("after_switch", [False, True])
def test_displaced_directory_cannot_receive_approved_creation(project, monkeypatch, after_switch):
    root, writer = project
    parent = root / "src"
    parent.mkdir()
    moved = root.parent / "moved"
    changes = (_change("src/new", None, b"private data"),)
    record = _review(writer, changes)
    save, rename = writer.journal.save, project_apply._rename

    def displace():
        parent.rename(moved)
        parent.mkdir()

    def paused_save(value):
        save(value)
        if not after_switch and value["staged"] and not moved.exists():
            displace()

    def paused_rename(*args, **kwargs):
        rename(*args, **kwargs)
        if after_switch and not moved.exists():
            displace()

    monkeypatch.setattr(writer.journal, "save", paused_save)
    monkeypatch.setattr(project_apply, "_rename", paused_rename)
    result = writer.apply(record, changes)
    assert result["state"] == "partial" and result["conflicts"] == ["src/new"]
    assert not list(moved.iterdir()) and not list(parent.iterdir())


def test_original_backup_reported_when_live_target_becomes_unsafe(project, monkeypatch):
    root, writer = project
    changes = _batch(root)
    writer, record = _crash(writer, changes, monkeypatch, committed=False)
    (root / "edit").unlink()
    (root / "edit").symlink_to("remove")
    for result in (writer.receipt(record), writer.recover(record)):
        assert "edit" in result["conflicts"]
        assert any((root / name).read_bytes() == changes[0].before for name in result["backups"])
    assert (root / "edit").is_symlink()
