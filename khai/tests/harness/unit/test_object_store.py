# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The runner's content-addressed store verifies each object once per process, and again only when
the file changed; ``verify_tree`` reads a container named many times once."""

import os
from unittest import mock

import pytest

from khai.core.cv.schema import CacheRef
from khai.core.cv.validation import json_schema
from khai.harness.cv.runner.cache import ObjectStore
from khai.harness.workflow import objects


@pytest.fixture
def store(tmp_path):
    return ObjectStore(tmp_path / "objects")


def hashed(paths):
    """A spy on the file hashing ``path`` uses, recording each hashed file."""
    real = objects.file_sha256

    def spy(path):
        paths.append(str(path))
        return real(path)

    return mock.patch.object(objects, "file_sha256", spy)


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


def test_a_file_that_a_program_names_is_found_in_the_store(store):
    """A program names a file by the place where it saw it, and may keep other fields beside it."""
    held = store.put_json({"value": 1}, "rows")
    seen = {**held, "uri": "file:///khai/jobs/try/inputs/x", "role": "proxy"}
    here = {**held, "role": "proxy"}
    assert store.located({"rows": [seen, 3], "text": "x"}) == {"rows": [here, 3], "text": "x"}
    with pytest.raises(ValueError, match="which KHAI does not have"):
        store.located([{**seen, "sha256": "a" * 64}])


def test_the_same_files_are_the_same_data_set_wherever_a_program_saw_them(store):
    """A data set names its files with their places. Each Job sees them in a folder of its own, so the same
    data would get another checksum every time, and no result that was made with it could be used again."""
    image = store.put_json({"pixels": [1, 2, 3]}, "dataset-file")

    def frozen(folder):
        files = {"images/a.jpg": {**image, "uri": f"file:///khai/jobs/{folder}/{image['sha256']}"}}
        return store.put_json({"role": "proxy", "files": files}, "khai.dataset.v1")

    first, second = frozen("try-1"), frozen("try-2")
    assert first["sha256"] != second["sha256"]
    held = store.located({"dataset": {**first, "role": "proxy"}})
    assert held == store.located({"dataset": {**second, "role": "proxy"}})
    assert store.read_json(objects.bare(held["dataset"])) == {
        "role": "proxy",
        "files": {"images/a.jpg": image},
    }
    assert store.located(held) == held


def test_the_engines_reference_is_the_one_of_the_cv_contracts():
    contract = json_schema(CacheRef)
    assert objects.REFERENCE_FIELDS == set(contract["required"]) == set(contract["properties"])
    assert objects.SHA256_PATTERN == contract["properties"]["sha256"]["pattern"]


def test_only_the_cv_store_follows_the_references_inside_a_data_set(tmp_path, store):
    image = store.put_json({"pixels": [1]}, "dataset-file")
    data_set = store.put_json({"files": {"a.jpg": image}}, "khai.dataset.v1")
    assert list(store.references({"pool": data_set})) == [data_set, image]
    assert list(objects.ObjectStore(store.root).references({"pool": data_set})) == [data_set]
