# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Owner boundaries, publication and verification of local GPU session files."""

import hashlib
import json
import os
import stat
import sys

import pytest

from khai.core.errors import KhaiError, NotFoundError, ProviderError, ValidationError
from khai.integrations.storage import script_artifacts
from khai.integrations.storage.script_artifacts import ScriptStorage

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="needs pinned Linux directory descriptors")


@pytest.fixture
def storage(tmp_path):
    return ScriptStorage(tmp_path / "private")


def test_private_mounts_have_separate_lifetimes_and_untrusted_owners_are_hashed(storage):
    owner = "../../alice"
    first = storage.workspace(owner)
    second = storage.workspace("bob")
    assert first.parent == storage.root / "scratch" and first != second
    assert stat.S_IMODE(first.stat().st_mode) == 0o700
    (first / "count").write_text("2")
    (second / "count").write_text("3")
    assert (storage.workspace(owner) / "count").read_text() == "2"
    source = storage.command(owner, "print('hello')")
    other = storage.command(owner, "print('hello')")
    assert source != other and not source.is_relative_to(first)
    assert stat.S_IMODE(source.stat().st_mode) == 0o500
    assert stat.S_IMODE((source / "script").stat().st_mode) == 0o400
    assert (source / "script").read_text() == "print('hello')"
    with pytest.raises(ValidationError):
        storage.clear_command(first)
    storage.clear_command(source)
    assert not source.exists() and other.is_dir()
    storage.clear_command(other)
    probe = storage.command(owner, "")
    assert (probe / "script").read_bytes() == b""
    storage.clear_command(probe)
    with pytest.raises(ValidationError):
        storage.command(owner, "a" * (script_artifacts.MAX_SCRIPT_BYTES + 1))
    (first / "link").symlink_to(second)
    storage.release(owner)
    storage.release(owner)
    assert not first.exists() and (second / "count").read_text() == "3"


def test_release_removes_inaccessible_scratch_without_touching_link_targets(storage):
    first = storage.workspace("alice")
    second = storage.workspace("bob")
    (second / "other").write_text("private")
    locked = first / "locked"
    locked.mkdir()
    (locked / "link").symlink_to(second)
    (locked / "file").write_text("result")
    locked.chmod(0)
    first.chmod(0o500)
    storage.release("alice")
    assert not first.exists()
    assert (second / "other").read_text() == "private"


def test_private_storage_rejects_an_open_linked_or_replaced_root(storage, tmp_path):
    alias = tmp_path / "alias"
    alias.symlink_to(storage.root)
    for path in (alias, alias / "other", storage.root / ".." / "x"):
        with pytest.raises(KhaiError):
            ScriptStorage(path)
    storage.root.chmod(0o770)
    with pytest.raises(ValidationError):
        ScriptStorage(storage.root)
    with pytest.raises(ValidationError):
        storage.workspace("a")
    storage.root.rename(tmp_path / "old")
    storage.root.mkdir(mode=0o700)
    with pytest.raises(ValidationError):
        storage.list_artifacts("a")
    assert not list(storage.root.iterdir())


def test_owned_artifacts_survive_restarts_and_versions_do_not_overwrite(storage):
    scratch = storage.workspace("a")
    (scratch / "results").mkdir()
    output = scratch / "results" / "counts 1.json"
    output.write_bytes(b"{}")
    (scratch / "empty").touch()
    first, empty = storage.publish("a", ("results/counts 1.json", "empty"))
    assert first == {
        "id": first["id"], "name": "results/counts 1.json",
        "sha256": hashlib.sha256(b"{}").hexdigest(), "size_bytes": 2,
    }
    assert len(first["id"]) == 64 and empty["size_bytes"] == 0
    output.write_bytes(b"123")
    [second] = storage.publish("a", ("results/counts 1.json",))
    assert second["id"] != first["id"]
    storage.release("a")
    restored = ScriptStorage(storage.root)
    records = restored.list_artifacts("a")
    assert {r["id"] for r in records} == {first["id"], empty["id"], second["id"]}
    assert str(storage.root) not in json.dumps(records)
    assert restored.artifact_path("a", first["id"]).read_bytes() == b"{}"
    assert restored.artifact_path("a", second["id"]).read_bytes() == b"123"
    assert restored.list_artifacts("b") == []
    with pytest.raises(NotFoundError):
        restored.artifact_path("b", first["id"])
    with pytest.raises(ValidationError):
        restored.artifact_path("a", "../../" + first["id"])


@pytest.mark.parametrize("name", [
    "/etc/hosts", "..", "../out", "data/../out", "a//b", "./out", ".", ".env", "key/.aws/secret",
    "", "a\nb", "a\\b", "a" * 257, "a/" * 16 + "out", 4,
])
def test_publication_rejects_unsafe_or_hidden_names(storage, name):
    with pytest.raises(ValidationError):
        storage.publish("a", (name,))
    assert storage.list_artifacts("a") == []


@pytest.mark.parametrize("kind", ["missing", "symlink", "parent_link", "hardlink", "folder", "fifo"])
def test_no_partial_publication_or_path_disclosure_on_rejection(storage, tmp_path, kind):
    outside = tmp_path / "secret"
    outside.write_text("private")
    scratch = storage.workspace("a")
    (scratch / "good").write_bytes(b"123")
    bad = scratch / "bad"
    if kind == "symlink":
        bad.symlink_to(outside)
    elif kind == "parent_link":
        bad.symlink_to(tmp_path)
    elif kind == "hardlink":
        bad.hardlink_to(outside)
    elif kind == "folder":
        bad.mkdir()
    elif kind == "fifo":
        os.mkfifo(bad)
    with pytest.raises(KhaiError) as failure:
        storage.publish("a", ("good", "bad/secret" if kind == "parent_link" else "bad"))
    assert str(tmp_path) not in str(failure.value)
    assert not list((storage.root / "artifacts" / scratch.name).iterdir())
    assert storage.list_artifacts("a") == []
    assert outside.read_text() == "private"


def test_limits_apply_across_publications_and_restarts(storage, monkeypatch):
    workspace = storage.workspace("a")
    (workspace / "one").write_bytes(b"12")
    (workspace / "two").write_bytes(b"34")
    for paths in ((), ("one", "one"), tuple(str(i) for i in range(17))):
        with pytest.raises(ValidationError):
            storage.publish("a", paths)
    monkeypatch.setattr(script_artifacts, "MAX_BYTES", 3)
    saved = storage.publish("a", ("one",))
    restarted = ScriptStorage(storage.root)
    with pytest.raises(ValidationError, match="size"):
        restarted.publish("a", ("two",))
    monkeypatch.setattr(script_artifacts, "MAX_FILES", 1)
    with pytest.raises(ValidationError, match="count"):
        restarted.publish("a", ("two",))
    assert restarted.list_artifacts("a") == saved


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "same_size", "manifest", "schema"])
def test_retrieval_rejects_tampering(storage, kind):
    source = storage.workspace("a") / "output"
    source.write_text("old")
    [item] = storage.publish("a", ("output",))
    dest = storage.artifact_path("a", item["id"])
    if kind in {"symlink", "hardlink"}:
        dest.unlink()
        if kind == "symlink":
            dest.symlink_to(source)
        else:
            dest.hardlink_to(source)
    elif kind == "same_size":
        dest.chmod(0o600)
        dest.write_text("new")
    else:
        manifest = dest.parent / "manifest.json"
        manifest.chmod(0o600)
        manifest.write_text(json.dumps({"schema": "unknown", "files": [item]}))
        if kind == "schema":
            manifest.parent.rename(manifest.parent.parent / hashlib.sha256(manifest.read_bytes()).hexdigest())
        with pytest.raises(ProviderError):
            storage.list_artifacts("a")
    with pytest.raises(KhaiError):
        storage.artifact_path("a", item["id"])
