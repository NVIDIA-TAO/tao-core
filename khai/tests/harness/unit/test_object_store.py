# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The runner's content-addressed store verifies each object once per process, and again only when
the file changed; ``verify_tree`` reads a container named many times once."""

import hashlib
import os
from unittest import mock

import pytest

from khai.harness.cv.runner import cache
from khai.harness.cv.runner.cache import ObjectStore


@pytest.fixture
def store(tmp_path):
    return ObjectStore(tmp_path / "objects")


def hashed(paths):
    """A spy on the file hashing ``path`` uses, recording each hashed file."""
    real = cache.file_sha256

    def spy(path):
        paths.append(str(path))
        return real(path)

    return mock.patch.object(cache, "file_sha256", spy)


def test_a_verified_file_is_not_hashed_again_until_it_changes(store):
    reference = store.put_json({"value": 1})  # storing verifies it once
    calls = []
    with hashed(calls):
        first = store.path(reference)
        store.path(reference)
        store.path(reference)
    assert calls == []

    status = first.stat()
    os.utime(first, ns=(status.st_atime_ns, status.st_mtime_ns + 1_000_000))  # touched
    with hashed(calls):
        store.path(reference)
    assert calls == [str(first)]

    first.chmod(0o644)
    first.write_text('{"value": 2}')  # tampered: other bytes, other size
    with hashed(calls), pytest.raises(ValueError, match="digest mismatch"):
        store.path(reference)


def test_verify_tree_reads_each_container_once_however_often_it_is_named(store):
    image = store.put_json({"pixels": [1, 2, 3]}, "dataset-file")
    bundle = store.put_json({"files": {"images/a.jpg": image}}, "khai.dataset.v1")
    graph = {"steps": [{"input": {"pool": bundle}} for _ in range(50)]}
    reads = []
    real = store.read_json
    with mock.patch.object(store, "read_json", lambda ref: reads.append(ref["sha256"]) or real(ref)):
        store.verify_tree(graph)
    assert reads == [bundle["sha256"]]
    assert [ref["sha256"] for ref in store.references(graph)] == [bundle["sha256"], image["sha256"]]


def remote_record(content: bytes, parts: int = 2) -> dict:
    """The remote record of ``content`` split into ``parts`` object URLs (as a worker publishes it)."""
    size = -(-len(content) // parts)
    pieces = [content[i : i + size] for i in range(0, len(content), size)]
    return {
        "sha256": hashlib.sha256(content).hexdigest(),
        "size": len(content),
        "parts": [
            {"url": f"s3://b/p/{n}", "sha256": hashlib.sha256(piece).hexdigest(), "size": len(piece)}
            for n, piece in enumerate(pieces)
        ],
    }


def test_a_remotely_held_object_is_held_verified_by_its_record_and_fetched_only_when_read(tmp_path):
    content = b"a checkpoint a worker published"
    bucket = {part["url"]: content[i * 16 : (i + 1) * 16] for i, part in enumerate(remote_record(content)["parts"])}
    fetched = []

    def fetch(record, target):
        fetched.append(record["sha256"])
        target.write_bytes(b"".join(bucket[part["url"]] for part in record["parts"]))

    store = ObjectStore(tmp_path / "objects", fetch)
    record = remote_record(content)
    reference = store.put_remote(record, "model-checkpoint")
    assert store.held(record["sha256"], "model-checkpoint") == reference
    assert store.has(record["sha256"]) and not store.local(record["sha256"])
    store.verify_held(reference)
    store.verify_tree({"checkpoint": reference})
    assert fetched == []  # its producer's digest stands: nothing brought here
    assert store.path(reference).read_bytes() == content
    assert fetched == [record["sha256"]] and store.remote(record["sha256"]) is None
    store.path(reference)
    assert fetched == [record["sha256"]]  # once


def test_fetched_bytes_unlike_the_digest_are_refused_and_the_record_kept(tmp_path):
    store = ObjectStore(tmp_path / "objects", lambda record, target: target.write_bytes(b"other"))
    record = remote_record(b"expected bytes")
    reference = store.put_remote(record, "file")
    with pytest.raises(ValueError, match="digest mismatch"):
        store.path(reference)
    assert store.remote(record["sha256"]) is not None and not store.local(record["sha256"])
    with pytest.raises(ValueError, match="cannot fetch"):
        ObjectStore(tmp_path / "objects").path(reference)
