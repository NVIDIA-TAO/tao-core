# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A grant-time fingerprint covers the entire input or carries a content-free failure status."""

import hashlib
import os
import sys
import threading
from concurrent.futures import CancelledError
from io import BytesIO

import pytest

from khai.integrations.storage import script_inputs as inputs
from khai.integrations.storage.local_datasets import DirectoryRef, directory

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="requires Linux O_PATH and /proc/self/fd")


def ref(folder):
    with directory(folder) as fd:
        return DirectoryRef.of(folder, fd)


def test_fingerprint_covers_names_structure_and_bytes_independent_of_host_and_creation_order(tmp_path):
    first, second = tmp_path / "one", tmp_path / "two"
    (first / "empty").mkdir(parents=True)
    (first / ".private").write_bytes(b"value")
    second.mkdir()
    (second / ".private").write_bytes(b"value")
    (second / "empty").mkdir()

    prefix = b"khai.script-input.v1\0"
    expected = hashlib.sha256(
        prefix + b"f.private\0" + hashlib.sha256(b"value").digest()
        + b"dempty\0" + hashlib.sha256(prefix).digest()
    ).hexdigest()
    a, b = inputs.fingerprint_inputs((ref(first), ref(second)))
    assert a == {"index": 0, "status": "complete", "sha256": expected, "files": 1, "bytes": 5}
    assert b == {**a, "index": 1}
    assert inputs.fingerprint_inputs(()) == []

    (first / ".private").write_bytes(b"other")
    [edited] = inputs.fingerprint_inputs((ref(first),))
    (first / ".private").rename(first / "new")
    [renamed] = inputs.fingerprint_inputs((ref(first),))
    (first / "new").rename(first / "empty/new")
    [moved] = inputs.fingerprint_inputs((ref(first),))
    assert len({item["sha256"] for item in (a, edited, renamed, moved)}) == 4


@pytest.mark.parametrize("kind", ["symlink", "folder_link", "hardlink", "fifo"])
def test_unsupported_entries_are_never_opened_for_data(tmp_path, monkeypatch, kind):
    root = tmp_path / "approved"
    root.mkdir()
    outside = tmp_path / "private"
    outside.write_bytes(b"secret")
    target = root / "unreadable"
    if kind == "symlink":
        target.symlink_to(outside)
    elif kind == "folder_link":
        target.symlink_to(tmp_path)
    elif kind == "hardlink":
        os.link(outside, target)
    else:
        os.mkfifo(target)
    monkeypatch.setattr(inputs, "_file", lambda *args: pytest.fail("read an unsupported input"))
    assert inputs.fingerprint_inputs((ref(root),)) == [{"index": 0, "status": "unsupported"}]


def test_replaced_and_missing_inputs_keep_grant_indexes_without_disclosing_paths(tmp_path):
    root = tmp_path / "original"
    moved = tmp_path / "moved"
    root.mkdir()
    initial = ref(root)
    root.rename(moved)
    root.mkdir()
    missing = tmp_path / "missing"
    missing.mkdir()
    vanished = ref(missing)
    missing.rmdir()
    replaced, absent, ok = inputs.fingerprint_inputs((initial, vanished, ref(moved)))
    assert replaced == {"index": 0, "status": "changed"}
    assert absent == {"index": 1, "status": "unavailable"}
    assert ok["status"] == "complete" and ok["index"] == 2 and ok["files"] == ok["bytes"] == 0


@pytest.mark.parametrize("limit", ["_MAX_BYTES", "_MAX_ENTRIES"])
def test_grants_share_a_budget_and_never_return_partial_checksums(tmp_path, monkeypatch, limit):
    monkeypatch.setattr(inputs, limit, 2)
    roots = []
    for i in range(2):
        root = tmp_path / str(i)
        root.mkdir()
        (root / "a").write_bytes(b"x")
        roots.append(ref(root))
    (root / "b").write_bytes(b"y")
    first, second = inputs.fingerprint_inputs(tuple(roots))
    assert first["status"] == "complete"
    assert second == {"index": 1, "status": "limit"}


@pytest.mark.parametrize("limit", ["_MAX_SECONDS", "_MAX_DEPTH"])
def test_timeout_and_depth_limits(tmp_path, monkeypatch, limit):
    (tmp_path / "nested").mkdir()
    monkeypatch.setattr(inputs, limit, 0)
    assert inputs.fingerprint_inputs((ref(tmp_path),)) == [{"index": 0, "status": "limit"}]


@pytest.mark.parametrize("kind", ["extend", "truncate", "replace"])
def test_detects_mutation_during_read(tmp_path, monkeypatch, kind):
    root = tmp_path / "input"
    root.mkdir()
    file = root / "data"
    file.write_bytes(b"abc")
    read = inputs._file

    def mutate(*args):
        if kind == "replace":
            root.rename(tmp_path / "old")
            root.mkdir()
        else:
            file.write_bytes(b"longer" if kind == "extend" else b"x")
        return read(*args)

    monkeypatch.setattr(inputs, "_file", mutate)
    assert inputs.fingerprint_inputs((ref(root),)) == [{"index": 0, "status": "changed"}]


def test_cancellation_interrupts_a_large_file_between_chunks(tmp_path, monkeypatch):
    cancelled = threading.Event()
    (tmp_path / "large").write_bytes(b"ab" * 1024**2)
    reads = []

    class CancelAfterRead(BytesIO):
        def read(self, size):
            reads.append(size)
            cancelled.set()
            return b"a" * size

    monkeypatch.setattr(inputs, "open", lambda *args: CancelAfterRead(), raising=False)
    with pytest.raises(CancelledError):
        inputs.fingerprint_inputs((ref(tmp_path),), cancelled)
    assert reads == [1024**2]
