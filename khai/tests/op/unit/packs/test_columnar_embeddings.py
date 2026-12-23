# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A dataset's inline embeddings move into the columnar khai/embeddings@1 form, its manifest keeping ids and
labels only, and a dataset that cannot move is refused unchanged."""

import json

import numpy as np
import pytest

from khai.op.datasets import main, to_columnar
from khai.op.embeddings import EmbeddingFiles, read_embedding_set


def _dataset(root, rows):
    root.mkdir()
    (root / "annotations.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return root


FORMAT = "retrieval.identities"
ROWS = [{"sample_id": "b", "file_name": "b.jpg", "identity": "x", "embedding": [3.0, 4.0], "embedding_space": "s1"},
        {"sample_id": "a", "file_name": "a.jpg", "identity": "y", "embedding": [1.0, 0.0], "embedding_space": "s1"}]


def test_inline_vectors_move_into_the_columnar_files(tmp_path):
    root = _dataset(tmp_path / "data", ROWS)
    metadata = to_columnar(root, FORMAT, "siglip2", "c" * 64)
    assert (metadata.source.space, metadata.source.model, metadata.dim, metadata.count) == ("s1", "siglip2", 2, 2)
    assert [json.loads(line) for line in (root / "annotations.jsonl").read_text().splitlines()] == [
        {"sample_id": "b", "file_name": "b.jpg", "identity": "x"}, {"sample_id": "a", "file_name": "a.jpg", "identity": "y"}]
    loaded = read_embedding_set(EmbeddingFiles.inside(root))[1]
    assert list(loaded) == ["b", "a"] and np.allclose(loaded["b"], [0.6, 0.8])
    with pytest.raises(ValueError, match="already has columnar"):
        to_columnar(root, FORMAT)


@pytest.mark.parametrize("rows, message", [
    ([{"sample_id": "a", "file_name": "a.jpg", "identity": "y"}], "inline embedding list"),
    ([ROWS[0], {**ROWS[1], "embedding_space": "s2"}], "one named embedding_space"),
    ([ROWS[0], {**ROWS[1], "sample_id": "b"}], "unique sample IDs"),
])
def test_a_dataset_that_cannot_move_is_left_unchanged(tmp_path, rows, message):
    root = _dataset(tmp_path / "data", rows)
    before = (root / "annotations.jsonl").read_text()
    with pytest.raises(ValueError, match=message):
        to_columnar(root, FORMAT)
    assert (root / "annotations.jsonl").read_text() == before and sorted(p.name for p in root.iterdir()) == ["annotations.jsonl"]


def test_the_command_prints_the_metadata(tmp_path, capsys):
    root = _dataset(tmp_path / "data", ROWS)
    assert main(["to-columnar", str(root), "--format", FORMAT, "--model", "m"]) == 0
    assert json.loads(capsys.readouterr().out)["model"] == "m"
