# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Embeddings keep the model's float32 values across their file form, a malformed file is refused, and a
stack reads another stack's method choice from the Job without that method's contract."""

import json

import numpy as np
import pytest

from khai.core.cv.schema.packs import OutputFile
from khai.core.errors import ValidationError
from khai.op import tasks
from khai.op.embeddings import (
    EmbeddingFiles,
    EmbeddingSource,
    read_embedding_set,
    read_embeddings,
    read_metadata,
    write_embeddings,
)
from khai.op.resolved import Resolved
from khai.op.tasks.codecs import encode_rle
from khai.op.vectors import unit


def model_vectors():
    """Unnormalized float32 vectors, as a model produces them, in an order that is not sorted."""
    values = np.random.default_rng(3).normal(size=(4, 6)).astype(np.float32) * 7
    return dict(zip(("s3", "s0", "s2", "s1"), values))


def test_the_files_hold_the_models_values_and_the_reader_normalizes_them(tmp_path):
    vectors = model_vectors()
    files = EmbeddingFiles.inside(tmp_path / "embed")
    write_embeddings(vectors, files)
    assert (files.vectors.name, files.sample_ids.name) == (OutputFile.EMBEDDINGS.value, OutputFile.SAMPLE_IDS.value)
    matrix = np.load(files.vectors, allow_pickle=False)
    assert matrix.dtype == np.float32 and matrix.tobytes() == np.stack(list(vectors.values())).tobytes()
    assert json.loads(files.sample_ids.read_text()) == ["s3", "s0", "s2", "s1"]
    loaded = read_embeddings(files)
    assert list(loaded) == list(vectors)
    for key, vector in vectors.items():   # the unit vector a selection computes from the model's vector in memory
        assert loaded[key].dtype == np.float64 and loaded[key].tobytes() == unit(vector).tobytes()


@pytest.mark.parametrize("vectors, message", [
    ({}, "at least one vector"),
    ({"a": np.float64([1, 0])}, "nonempty float32 vector"),
    ({"a": np.float32([[1, 0]])}, "nonempty float32 vector"),
    ({"a": np.float32([1, 0]), "b": np.float32([1, 0, 0])}, "one dimension"),
])
def test_vectors_the_file_would_change_are_refused(tmp_path, vectors, message):
    with pytest.raises(ValueError, match=message):
        write_embeddings(vectors, EmbeddingFiles.inside(tmp_path))
    assert not (tmp_path / OutputFile.SAMPLE_IDS.value).exists()


def test_a_malformed_file_is_refused(tmp_path):
    files = EmbeddingFiles.inside(tmp_path)
    with pytest.raises(ValueError, match="sample ids are missing"):
        read_embeddings(files)
    write_embeddings(model_vectors(), files)
    ids = files.sample_ids.read_text()
    for text, message in (("{", "not JSON"), ('["a", "a", "b", "c"]', "unique, nonempty strings"), ('{"a": 1}', "JSON list")):
        files.sample_ids.write_text(text)
        with pytest.raises(ValueError, match=message):
            read_embeddings(files)
    files.sample_ids.write_text(json.dumps(json.loads(ids)[:3]))
    with pytest.raises(ValueError, match="one row for each of 3 sample ids"):
        read_embeddings(files)
    files.sample_ids.write_text(ids)
    np.save(files.vectors, np.zeros((4, 6), dtype=np.float32), allow_pickle=False)
    with pytest.raises(ValueError, match="nonzero"):
        read_embeddings(files)
    np.save(files.vectors, np.ones((4, 6), dtype=np.float64), allow_pickle=False)
    with pytest.raises(ValueError, match="float32 matrix"):
        read_embeddings(files)
    files.vectors.write_bytes(b"not an array")
    with pytest.raises(ValueError, match="not a .npy matrix"):
        read_embeddings(files)
    files.vectors.unlink()
    with pytest.raises(ValueError, match="Embeddings are missing"):
        read_embeddings(files)


def test_a_carried_method_is_read_without_its_contract():
    """A method no active stack registers: ``method`` has no contract to check it against, ``carried_method``
    returns the choice as the Job carries it."""
    choice = {"name": "a_method_of_another_stack", "params": {"budget": 3}}
    values = Resolved({"methods": {"mining": choice}})
    with pytest.raises(ValidationError, match="No params contract"):
        values.method("mining")
    carried = values.carried_method("mining")
    assert (carried.name, carried.params) == ("a_method_of_another_stack", {"budget": 3})
    assert carried.with_params({"budget": 5, "other": 1}).params == {"budget": 5}
    for options in ({}, {"methods": {"mining": {"name": "x"}}}, {"methods": {"mining": {"params": {}}}}):
        with pytest.raises(ValidationError, match="options.methods.mining"):
            Resolved(options).carried_method("mining")


def test_a_saved_referring_prediction_serializes_to_itself():
    """What ``infer`` saves serializes back to itself: the RLE mask of a saved prediction is kept, not encoded again."""
    referring = tasks.get("segmentation.referring.v1")
    mask = np.array([[False, True], [True, True]])
    saved = json.loads(json.dumps(referring.serialize({"mask": mask})))
    assert saved == {"no_target": False, "mask": encode_rle(mask)}
    assert referring.serialize(saved) == saved
    absent = json.loads(json.dumps(referring.serialize({"no_target": True})))
    assert referring.serialize(absent) == absent == {"no_target": True, "mask": None}


def test_the_metadata_states_the_source_and_shape_and_is_checked_against_the_matrix(tmp_path):
    files = EmbeddingFiles.inside(tmp_path)
    write_embeddings(model_vectors(), files, EmbeddingSource("space-v1", "siglip2", "a" * 64))
    assert json.loads(files.metadata.read_text()) == {
        "schema": "khai.embeddings.v1", "space": "space-v1", "model": "siglip2", "checkpoint_sha256": "a" * 64,
        "dim": 6, "count": 4, "normalized": False}
    metadata, vectors = read_embedding_set(files)
    assert (metadata.source.space, metadata.dim, metadata.count) == ("space-v1", 6, 4) and len(vectors) == 4
    document = json.loads(files.metadata.read_text())
    for change, message in (({"count": 5}, "states 5x6"), ({"dim": 3}, "states 4x3"), ({"normalized": True}, "declared normalized"),
                            ({"schema": "other"}, "khai.embeddings.v1"), ({"space": ""}, "nonempty space"),
                            ({"model": 3}, "model must be"), ({"dim": True}, "dim must be")):
        files.metadata.write_text(json.dumps({**document, **change}))
        with pytest.raises(ValueError, match=message):
            read_embeddings(files)
    files.metadata.unlink()
    assert read_embedding_set(files)[0] is None     # an older embed output: no metadata, the vectors still read
    with pytest.raises(ValueError, match="metadata is missing"):
        read_metadata(files)


def test_unit_rows_are_declared_normalized(tmp_path):
    files = EmbeddingFiles.inside(tmp_path)
    write_embeddings({key: (vector / np.linalg.norm(vector)).astype(np.float32) for key, vector in model_vectors().items()},
                     files, EmbeddingSource("space-v1"))
    assert read_metadata(files).normalized is True
