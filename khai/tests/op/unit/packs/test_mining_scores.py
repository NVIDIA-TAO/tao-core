# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mining scores keep every value across their file form, and a malformed file is refused."""

import json
from dataclasses import replace

import numpy as np
import pytest

from khai.core.cv.schema import SCHEMAS
from khai.core.cv.schema.mining import Exclusions, MiningScores, PredictionEvidence, SampleIdentity
from khai.core.cv.schema.packs import OutputFile
from khai.core.cv.validation import atomic_json, file_sha256
from khai.core.cv.vocab import ArtifactSchema
from khai.op import container
from khai.op.mining import MiningBatch, MiningSample, ScoreFiles, eligible_ids, read_scores, write_scores

SPACE = "siglip2:sha256:model:preprocessing"
# Values a float32 or a decimal rounding would change.
UNCERTAINTIES = (0.1 + 0.2, 1 / 3, float(np.nextafter(0.5, 1)), 5e-324, 1.0)


def evidence(uncertainty):
    diagnostics = {"color": {"semantics": "exclusive", "concept_logits": {"red": 0.1 + 0.2, "blue": -5.0},
                             "entropy": uncertainty}}
    return PredictionEvidence(uncertainty=uncertainty, model_id="sha256:model", context_id="sha256:context",
                              diagnostics=diagnostics)


def vectors(count, seed):
    values = np.random.default_rng(seed).normal(size=(count, 6)).astype(np.float32)
    return values / np.linalg.norm(values, axis=1, keepdims=True)


def scored_batch():
    candidates = [
        MiningSample(SampleIdentity(sample_id=f"pool-{index}", acquisition_unit_id=f"unit-{index}",
                                    content_sha256=f"{index:064x}"), vector, SPACE, evidence(uncertainty))
        for index, (vector, uncertainty) in enumerate(zip(vectors(len(UNCERTAINTIES), 0), UNCERTAINTIES, strict=True))
    ]
    queries = [MiningSample(SampleIdentity(sample_id=f"query-{index}"), vector, SPACE)
               for index, vector in enumerate(vectors(2, 1))]
    exclusions = Exclusions(sample_ids=frozenset({"trained-1", "trained-0"}), content_sha256s=frozenset({"f" * 64}))
    return MiningBatch(candidates, queries, SPACE, "sha256:model", "sha256:context", exclusions)


def written(tmp_path, batch=None):
    files = ScoreFiles.inside(tmp_path)
    write_scores(batch or scored_batch(), files)
    return files


def rewrite(files, change):
    """Rewrite the scores document after ``change`` edited its JSON value."""
    document = json.loads(files.document.read_text())
    change(document)
    atomic_json(files.document, document)


def test_round_trip_keeps_identities_evidence_and_every_bit(tmp_path):
    batch = scored_batch()
    loaded = read_scores(written(tmp_path, batch))
    assert (loaded.embedding_space, loaded.prediction_model_id, loaded.evidence_context_id) == (
        SPACE, "sha256:model", "sha256:context")
    assert loaded.exclusions == batch.exclusions
    for before, after in zip((*batch.candidates, *batch.queries), (*loaded.candidates, *loaded.queries), strict=True):
        assert after.identity == before.identity and after.embedding_space == SPACE
        assert after.embedding.dtype == np.float32
        assert after.embedding.tobytes() == np.asarray(before.embedding).tobytes()
        assert after.evidence == before.evidence
    uncertainties = [sample.evidence.uncertainty for sample in loaded.candidates]
    assert [value.hex() for value in uncertainties] == [value.hex() for value in UNCERTAINTIES]
    assert all(sample.evidence is None for sample in loaded.queries)


def test_document_is_the_published_contract_and_names_its_matrices_by_digest(tmp_path):
    files = written(tmp_path)
    document = json.loads(files.document.read_text())
    assert SCHEMAS["mining-scores.v1"] is MiningScores
    MiningScores.check(document)
    assert document["schema_version"] == 1
    assert document["exclusions"]["sample_ids"] == ["trained-0", "trained-1"]
    assert document["candidates"]["embeddings_sha256"] == file_sha256(files.candidates)
    assert document["queries"]["embeddings_sha256"] == file_sha256(files.queries)
    matrix = np.load(files.candidates, allow_pickle=False)
    assert matrix.dtype == np.float32 and matrix.shape == (len(UNCERTAINTIES), 6)


def test_output_files_are_listed_under_their_own_schemas(tmp_path):
    files = written(tmp_path)
    assert files.document.name == OutputFile.MINING_SCORES.value
    assert container._schema(files.document.name, {}) == ArtifactSchema.MINING_SCORES.value
    assert container._schema(files.candidates.name, {}) == ArtifactSchema.MINING_EMBEDDINGS.value
    assert container._schema(files.queries.name, {}) == ArtifactSchema.MINING_EMBEDDINGS.value


def test_empty_sample_sets_round_trip(tmp_path):
    batch = replace(scored_batch(), candidates=[], queries=[], prediction_model_id=None, evidence_context_id=None)
    loaded = read_scores(written(tmp_path, batch))
    assert loaded.candidates == () and loaded.queries == ()
    assert loaded.prediction_model_id is None and loaded.evidence_context_id is None


@pytest.mark.parametrize("embedding, message", [
    (np.array([1.0, 0.0]), "float32"),
    ([1.0, 0.0], "float32"),
    (np.ones((1, 2), np.float32), "float32 embedding vectors"),
    (np.ones(3, np.float32), "one dimension"),
])
def test_writer_refuses_embeddings_the_file_would_change(tmp_path, embedding, message):
    batch = scored_batch()
    odd = replace(batch.candidates[0], embedding=embedding)
    with pytest.raises(ValueError, match=message):
        write_scores(replace(batch, candidates=[odd, *batch.candidates[1:]]), ScoreFiles.inside(tmp_path))
    assert not ScoreFiles.inside(tmp_path).document.exists()


def test_writer_refuses_a_sample_from_another_embedding_space(tmp_path):
    batch = scored_batch()
    foreign = replace(batch.queries[0], embedding_space="other")
    with pytest.raises(ValueError, match="declared embedding_space"):
        write_scores(replace(batch, queries=[foreign]), ScoreFiles.inside(tmp_path))


def test_reader_refuses_a_missing_or_unparseable_document(tmp_path):
    files = written(tmp_path)
    files.document.write_text("{not json")
    with pytest.raises(ValueError, match="not JSON"):
        read_scores(files)
    files.document.unlink()
    with pytest.raises(ValueError, match="document is missing"):
        read_scores(files)


@pytest.mark.parametrize("change, message", [
    (lambda document: document.update(schema_version=2), "schema_version"),
    (lambda document: document.pop("embedding_space"), "embedding_space"),
    (lambda document: document.update(unknown=1), "unknown"),
    (lambda document: document["candidates"]["samples"][0]["evidence"].update(uncertainty=1.5), "uncertainty"),
    (lambda document: document["candidates"]["samples"][0]["identity"].update(sample_id=" padded"), "sample_id"),
    (lambda document: document["queries"].update(embeddings_sha256="abc"), "embeddings_sha256"),
])
def test_reader_refuses_a_document_outside_the_contract(tmp_path, change, message):
    files = written(tmp_path)
    rewrite(files, change)
    with pytest.raises(ValueError, match=f"Invalid mining scores: .*{message}"):
        read_scores(files)


def test_reader_refuses_a_matrix_the_document_does_not_name(tmp_path):
    files = written(tmp_path)
    other = np.load(files.candidates, allow_pickle=False)
    other[0, 0] += 1
    np.save(files.candidates, other, allow_pickle=False)
    with pytest.raises(ValueError, match="candidate_embeddings.npy differ from the scores document"):
        read_scores(files)


def test_reader_refuses_a_missing_matrix(tmp_path):
    files = written(tmp_path)
    files.queries.unlink()
    with pytest.raises(ValueError, match="embeddings are missing: query_embeddings.npy"):
        read_scores(files)


def stored(files, matrix):
    """Store ``matrix`` as the candidate embeddings and name it in the document."""
    with files.candidates.open("wb") as stream:
        if isinstance(matrix, bytes):
            stream.write(matrix)
        else:
            np.save(stream, matrix, allow_pickle=False)
    rewrite(files, lambda document: document["candidates"].update(embeddings_sha256=file_sha256(files.candidates)))


@pytest.mark.parametrize("matrix, message", [
    (np.ones((5, 6), np.float64), "must be a float32 matrix"),
    (np.ones((4, 6), np.float32), "one nonempty row for each of 5 samples"),
    (np.ones(30, np.float32), "must be a float32 matrix"),
    (np.ones((5, 0), np.float32), "one nonempty row"),
    (b"not a numpy file", "not a .npy matrix"),
    (b"", "not a .npy matrix"),
])
def test_reader_refuses_a_matrix_of_the_wrong_kind_or_shape(tmp_path, matrix, message):
    files = written(tmp_path)
    stored(files, matrix)
    with pytest.raises(ValueError, match=message):
        read_scores(files)


def test_reader_refuses_a_pickled_matrix(tmp_path):
    files = written(tmp_path)
    with files.candidates.open("wb") as stream:
        np.save(stream, np.array([{"a": 1}], dtype=object), allow_pickle=True)
    rewrite(files, lambda document: document["candidates"].update(embeddings_sha256=file_sha256(files.candidates)))
    with pytest.raises(ValueError, match="not a .npy matrix"):
        read_scores(files)


def test_eligibility_screens_exclusions_and_query_sources():
    pool = [SampleIdentity(sample_id="kept"), SampleIdentity(sample_id="trained")]
    assert eligible_ids(pool, [SampleIdentity(sample_id="query")], Exclusions(sample_ids=frozenset({"trained"}))) == {"kept"}
    with pytest.raises(ValueError, match="overlap"):
        eligible_ids(pool, [SampleIdentity(sample_id="kept")], Exclusions())
    with pytest.raises(ValueError, match="Duplicate sample ID"):
        eligible_ids([*pool, pool[0]], [], Exclusions())
