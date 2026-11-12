# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CV identity helpers and the cache reference."""

import hashlib
import math

import pytest
from pydantic import BaseModel

from khai.core.cv import validation
from khai.core.cv.schema import CacheRef


def test_digest_is_canonical_and_rejects_non_json():
    assert validation.digest({"b": 1, "a": [1, 2]}) == validation.digest({"a": [1, 2], "b": 1})
    for bad in ({"x": math.nan}, {"x": [math.inf]}, {1: "non-string key"}):
        with pytest.raises(ValueError):
            validation.digest(bad)
    assert validation.content_id("failure", {"a": 1}) == f"failure_{validation.digest({'a': 1})}"


def test_atomic_json_writes_canonical_json_and_leaves_no_temporary_file(tmp_path):
    path = validation.atomic_json(tmp_path / "a" / "b.json", {"y": [1], "x": 1})
    assert path.read_text() == '{"x":1,"y":[1]}'
    assert [item.name for item in path.parent.iterdir()] == ["b.json"]


@pytest.mark.parametrize("size", [0, 4, validation.READ_CHUNK_BYTES + 3])
def test_file_sha256_reads_in_chunks(tmp_path, size):
    content = bytes(range(256)) * (size // 256) + b"k" * (size % 256)
    path = tmp_path / "f"
    path.write_bytes(content)
    assert validation.file_sha256(path) == hashlib.sha256(content).hexdigest()


def test_json_schema_writes_an_optional_field_as_omittable():
    class Sample(BaseModel):
        name: str
        note: str | None = None

    properties = validation.json_schema(Sample)["properties"]
    assert properties["note"] == {"type": "string"}
    assert "title" not in properties["name"]


def test_inline_refs_replaces_local_definitions():
    schema = {"$defs": {"x": {"type": "integer"}}, "properties": {"a": {"$ref": "#/$defs/x"}}}
    assert validation.inline_refs(schema) == {"properties": {"a": {"type": "integer"}}}


def test_cache_ref_is_content_addressed_and_closed():
    ref = {"uri": "file:///cache/x", "sha256": "a" * 64, "schema": "model-checkpoint"}
    assert CacheRef.check(ref) is ref
    assert CacheRef.parse(ref).schema_ == "model-checkpoint"
    for bad in ({**ref, "sha256": "etag"}, {**ref, "size": 3}, {"uri": ref["uri"], "sha256": ref["sha256"]}):
        with pytest.raises(ValueError):
            CacheRef.check(bad)
