# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One explicit decision per scoped export, including failures and recovery."""

import json
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from khai.apps.bootstrap import project_review
from khai.core.contracts.script_provenance import PROJECT_POLICY_VERSION, patch_sha256, project_identity
from khai.core.errors import KhaiError
from khai.harness.tools._workspace import _diff, _manifest
from khai.integrations.storage import project_apply

_RECORD = "1" * 20 + "-" + "a" * 32


def _id(folder):
    info = folder.stat()
    return project_identity(str(folder), info.st_dev, info.st_ino)


def _tree(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.fixture
def review(tmp_path):
    work = tmp_path / "gateway"
    work.mkdir(mode=0o700)
    root = tmp_path / "checkout"
    root.mkdir(mode=0o755)
    (root / ".git").mkdir()
    (root / ".git/index").write_bytes(b"unchanged index")
    (root / ".env").write_bytes(b"excluded fixture")
    base = {"a": ("local change\n", False), "b": ("delete me", False), "unchanged": ("keep", False)}
    current = {"a": ("edited\n", False), "new/sub/file": ("created", True), "unchanged": ("keep", False)}
    for name, (text, _) in base.items():
        (root / name).write_text(text)
        (root / name).chmod(0o644)
    _, raw = _diff(base, current, set(), set(), 512 * 1024)
    patch = raw.decode()
    export = {
        "session_id": "session", "record_id": _RECORD, "work_id": _id(work), "project_id": _id(root),
        "base_sha256": _manifest(base), "workspace_sha256": _manifest(current),
        "patch_sha256": patch_sha256(patch), "patch": patch, "policy_version": PROJECT_POLICY_VERSION,
        "expires_at": int(time.time()) + 600, "verification_exit_code": 0,
    }
    before = _tree(root)
    fetch = Mock(side_effect=lambda: dict(export))
    decide = Mock(return_value=True)

    def run(**options):
        return project_review.review_project(work, root, "session", _RECORD, fetch, decide, **options)

    return SimpleNamespace(
        root=root, work=work, before=before, fetch=fetch, decide=decide, export=export, run=run,
    )


def test_review_apply_replay_and_private_receipt(review):
    result = review.run()
    assert result["state"] == "applied" and result["applied"] == ["a", "b", "new/sub/file"]
    assert not result["backups"]
    proposal, = review.decide.call_args.args
    assert proposal == {**review.export, "paths": result["applied"]}
    assert review.fetch.call_count == 2
    assert _tree(review.root) == {
        "a": b"edited\n", "unchanged": b"keep", "new/sub/file": b"created",
        ".git/index": b"unchanged index", ".env": b"excluded fixture",
    }
    assert (review.root / "new/sub/file").stat().st_mode & 0o100
    receipt, = review.work.iterdir()
    assert receipt.stat().st_mode & 0o777 == 0o600
    saved = json.loads(receipt.read_text())
    assert saved["base_sha256"] == review.export["base_sha256"]
    assert "local change" not in str(saved) and "delete me" not in str(saved)
    # Returning the old receipt cannot replay a decision even after a later manual edit.
    (review.root / "a").write_text("new edit")
    review.fetch.side_effect = AssertionError("No second export required")
    assert review.run() == review.run(status=True) == review.run(recover=True) == result
    assert (review.root / "a").read_text() == "new edit"
    review.decide.assert_called_once()


@pytest.mark.parametrize("reply", [False, None, "yes", 1])
def test_denial_is_final_and_has_no_checkout_effects(review, reply):
    review.decide.return_value = reply
    assert review.run()["state"] == "denied"
    review.decide.return_value = True
    assert review.run()["state"] == "denied"
    assert _tree(review.root) == review.before
    review.decide.assert_called_once()


@pytest.mark.parametrize("field,bad", [
    ("expires_at", 1), ("policy_version", PROJECT_POLICY_VERSION + 1),
    ("record_id", "1" * 20 + "-" + "c" * 32), ("session_id", "different"),
    ("work_id", "0" * 64), ("project_id", "0" * 64), ("patch", "altered"),
    ("base_sha256", "0" * 64), ("workspace_sha256", "0" * 64), ("patch_sha256", "0" * 64),
])
@pytest.mark.parametrize("during", [False, True])
def test_identity_time_policy_and_integrity_are_checked_again_after_review(review, field, bad, during):
    if during:
        def change(_):
            review.export[field] = bad
            return True
        review.decide.side_effect = change
    else:
        review.export[field] = bad
    with pytest.raises(KhaiError):
        review.run()
    assert review.decide.call_count == int(during)
    if during:
        assert review.run()["state"] == "not_applied"
        review.decide.assert_called_once()
    assert _tree(review.root) == review.before


@pytest.mark.parametrize("action", ["edit", "other_edit", "replaced", "chmod", "link", "root", "unsafe"])
def test_a_racing_change_rejects_all_files(review, action):
    def change(_):
        target = review.root / "a"
        if action == "edit":
            target.write_text("concurrent")
        if action == "other_edit":
            (review.root / "unchanged").write_text("concurrent")
        if action == "replaced":
            other = review.work / "replacement"
            other.write_bytes(target.read_bytes())
            other.replace(target)
        if action == "unsafe":
            review.root.chmod(0o777)
        if action == "chmod":
            target.chmod(0o600)
        if action == "link":
            target.unlink()
            target.symlink_to(review.root / "unchanged")
        if action == "root":
            original = review.root.rename(review.work.parent / "original")
            review.root.symlink_to(original)
        return True

    review.decide.side_effect = change
    with pytest.raises(KhaiError):
        review.run()
    assert (review.root / "b").read_text() == "delete me"
    assert not (review.root / "new").exists()
    assert (review.root / "a").read_text() != "edited\n"


def test_old_gateway_cannot_offer_an_export_without_a_workspace_binding(review):
    # Version 1 used the workspace serving the download, even after a database move.
    review.export["policy_version"] = 1
    with pytest.raises(KhaiError) as failure:
        review.run()
    assert failure.value.code == "policy_changed"
    review.decide.assert_not_called()
    assert _tree(review.root) == review.before


def test_concurrent_submit_is_busy_and_does_not_run_twice(review):
    def second(_):
        with pytest.raises(KhaiError, match="Another local review"):
            review.run()
        return True

    review.decide.side_effect = second
    assert review.run()["state"] == "applied"
    review.decide.assert_called_once()


def test_interrupt_after_first_rename_can_only_recover_offline(review, monkeypatch):
    rename = project_apply._rename

    def interrupted(*args, **kwargs):
        rename(*args, **kwargs)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(project_apply, "_rename", interrupted)
        with pytest.raises(KeyboardInterrupt):
            review.run()
    review.fetch.side_effect = AssertionError("Must use local journal")
    state = review.run(status=True)
    assert state["state"] == "interrupted" and state["applied"] == ["a"]
    assert state["pending"] == ["b", "new/sub/file"] and len(state["backups"]) == 1
    assert review.run() == state
    review.decide.return_value = False
    assert review.run(recover=True) == state
    review.decide.return_value = True
    assert review.run(recover=True)["state"] == "rolled_back"
    assert review.decide.call_args.args[0]["recovery"] is True
    assert _tree(review.root) == review.before
    assert review.run()["state"] == "rolled_back"


def test_missing_status_and_modified_journal_fail_closed(review):
    with pytest.raises(KhaiError):
        review.run(status=True)
    review.fetch.assert_not_called()
    review.decide.return_value = False
    review.run()
    record, = review.work.iterdir()
    record.write_text(record.read_text().replace('"denied"', '"review"'))
    review.decide.return_value = True
    with pytest.raises(KhaiError):
        review.run()
    review.decide.assert_called_once()
    assert _tree(review.root) == review.before
