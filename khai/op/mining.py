# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mining scores between the stacks: what a model stack's ``score`` hands a model-free ``select``.

``MiningBatch`` is the in-memory form (one ``MiningSample`` per scored pool sample and per failure
query). ``write_scores`` / ``read_scores`` turn it into its file form and back: a
``khai.core.cv.schema.mining.MiningScores`` document beside two float32 ``.npy`` matrices
(``ScoreFiles``), each named in the document by its content digest. Embeddings keep their float32
bits and ``uncertainty`` its float64 value, so a selection read from the files equals one made from
the batch. ``eligible_ids`` is the exclusion screen both sides apply: the scorer before it encodes,
the selection before it picks.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from khai.core.cv.schema.mining import (
    Exclusions,
    MiningScores,
    PredictionEvidence,
    SampleIdentity,
    ScoredSamples,
)
from khai.core.cv.schema.packs import OutputFile
from khai.core.cv.validation import atomic_json, file_sha256
from khai.op.documents import SCHEMA_VERSION

__all__ = ["QUERY_SAMPLE_IDS", "MiningBatch", "MiningSample", "ScoreFiles", "eligible_ids", "excludes",
           "read_scores", "write_scores"]

QUERY_SAMPLE_IDS = "query_sample_ids"    # a ``score`` Job's option: the failing proxy sample ids (the failure seeds)
EMBEDDING_DTYPE = np.dtype(np.float32)   # what the scorers produce and the matrices hold


@dataclass(frozen=True)
class MiningSample:
    """Worker-local embedding buffer paired with shared identity and prediction evidence."""

    identity: SampleIdentity
    embedding: ArrayLike
    embedding_space: str
    evidence: PredictionEvidence | None = None


@dataclass(frozen=True)
class MiningBatch:
    """In-memory arrays for selection; ``write_scores`` / ``read_scores`` are its file form."""

    candidates: Sequence[MiningSample]
    queries: Sequence[MiningSample]
    embedding_space: str
    prediction_model_id: str | None = None
    evidence_context_id: str | None = None
    exclusions: Exclusions = field(default_factory=Exclusions)


@dataclass(frozen=True)
class ScoreFiles:
    """Where one batch's file form is: the scores document and its two embedding matrices."""

    document: Path
    candidates: Path
    queries: Path

    @classmethod
    def inside(cls, directory: str | Path) -> "ScoreFiles":
        """The files of a ``score`` Job's output directory (``OutputFile`` names)."""
        root = Path(directory)
        return cls(root / OutputFile.MINING_SCORES.value, root / OutputFile.CANDIDATE_EMBEDDINGS.value,
                   root / OutputFile.QUERY_EMBEDDINGS.value)


def eligible_ids(
    pool: Sequence[SampleIdentity], queries: Sequence[SampleIdentity], exclusions: Exclusions
) -> set[str]:
    """Reject ambiguous IDs and exclude held-out/history and known-query sources.

    Group/hash screening is possible only when identities are supplied. Once
    a query declares a dimension, every pool record must declare it too.
    """
    pool_ids = {sample.sample_id for sample in pool}
    query_ids = {sample.sample_id for sample in queries}
    if len(pool_ids) != len(pool) or len(query_ids) != len(queries):
        raise ValueError("Duplicate sample ID")
    if pool_ids & query_ids:
        raise ValueError("Query and pool sample IDs overlap")
    for sample in queries:
        if excludes(exclusions, sample):
            raise ValueError("A query belongs to the excluded/held-out population")
    query_sources = Exclusions(
        acquisition_unit_ids=frozenset(
            sample.acquisition_unit_id
            for sample in queries
            if sample.acquisition_unit_id is not None
        ),
        content_sha256s=frozenset(
            sample.content_sha256 for sample in queries if sample.content_sha256 is not None
        ),
    )
    return {
        sample.sample_id
        for sample in pool
        if not excludes(exclusions, sample) and not excludes(query_sources, sample)
    }


def excludes(exclusions: Exclusions, sample: SampleIdentity) -> bool:
    """Screen one identity, requiring every declared exclusion dimension."""
    if exclusions.acquisition_unit_ids and sample.acquisition_unit_id is None:
        raise ValueError("acquisition_unit_id is required when unit exclusions are declared")
    if exclusions.content_sha256s and sample.content_sha256 is None:
        raise ValueError("content_sha256 is required when hash exclusions are declared")
    return (
        sample.sample_id in exclusions.sample_ids or
        sample.acquisition_unit_id in exclusions.acquisition_unit_ids or
        sample.content_sha256 in exclusions.content_sha256s
    )


def _matrix(samples: Sequence[MiningSample], space: str) -> np.ndarray:
    """The samples' embeddings as one float32 matrix, row for row. ``ValueError`` unless every sample
    is a nonempty float32 vector of one dimension in ``space``: the file never changes a value.
    """
    rows = []
    for sample in samples:
        if sample.embedding_space != space:
            raise ValueError("All retrieval embeddings must use the declared embedding_space")
        vector = np.asarray(sample.embedding)
        if vector.dtype != EMBEDDING_DTYPE or vector.ndim != 1 or not vector.size:
            raise ValueError(f"Mining scores hold nonempty float32 embedding vectors; {sample.identity.sample_id} "
                             f"is {vector.dtype} with shape {vector.shape}")
        rows.append(vector)
    if len({row.size for row in rows}) > 1:
        raise ValueError("Mining scores hold embeddings of one dimension per matrix")
    return np.stack(rows) if rows else np.empty((0, 0), EMBEDDING_DTYPE)


def _write_samples(samples: Sequence[MiningSample], space: str, path: Path) -> dict[str, Any]:
    """Write the samples' matrix to ``path``; their ``ScoredSamples`` entry of the scores document."""
    with path.open("wb") as stream:
        np.save(stream, _matrix(samples, space), allow_pickle=False)
    return {
        "samples": [{"identity": sample.identity.model_dump(mode="json"),
                     "evidence": None if sample.evidence is None else sample.evidence.model_dump(mode="json")}
                    for sample in samples],
        "embeddings_sha256": file_sha256(path),
    }


def write_scores(batch: MiningBatch, files: ScoreFiles) -> None:
    """Write ``batch`` as its file form: the two matrices, then the document that names them (written
    last and atomically, so a document on disk always has its matrices). ``ValueError`` when the batch
    does not fit the file form (see ``_matrix``) or the ``MiningScores`` contract.
    """
    files.document.parent.mkdir(parents=True, exist_ok=True)
    exclusions = batch.exclusions
    document = {
        "schema_version": SCHEMA_VERSION,
        "embedding_space": batch.embedding_space,
        "prediction_model_id": batch.prediction_model_id,
        "evidence_context_id": batch.evidence_context_id,
        "exclusions": {"sample_ids": sorted(exclusions.sample_ids),
                       "acquisition_unit_ids": sorted(exclusions.acquisition_unit_ids),
                       "content_sha256s": sorted(exclusions.content_sha256s)},
        "candidates": _write_samples(batch.candidates, batch.embedding_space, files.candidates),
        "queries": _write_samples(batch.queries, batch.embedding_space, files.queries),
    }
    atomic_json(files.document, MiningScores.check(document, "mining scores"))


def _document(path: Path) -> MiningScores:
    """The validated scores document at ``path``; ``ValueError`` when it is missing, not JSON or not
    a ``MiningScores`` document.
    """
    if not path.is_file():
        raise ValueError(f"Mining scores document is missing: {path.name}")
    try:
        value = json.loads(path.read_text())
    except ValueError as error:
        raise ValueError(f"Mining scores document is not JSON: {error}") from None
    return MiningScores.parse(value, "mining scores")


def _read_samples(scored: ScoredSamples, path: Path, space: str) -> tuple[MiningSample, ...]:
    """The samples of one document entry with the rows of its matrix at ``path``. ``ValueError`` when
    the file is missing, is not the one the document names (sha256), is not a float32 ``.npy``
    matrix or does not hold one nonempty row per sample.
    """
    if not path.is_file():
        raise ValueError(f"Mining scores embeddings are missing: {path.name}")
    if file_sha256(path) != scored.embeddings_sha256:
        raise ValueError(f"Mining scores embeddings {path.name} differ from the scores document (sha256)")
    try:
        matrix = np.load(path, allow_pickle=False)
    except (ValueError, OSError, EOFError) as error:
        raise ValueError(f"Mining scores embeddings {path.name} are not a .npy matrix: {error}") from None
    if not isinstance(matrix, np.ndarray):
        raise ValueError(f"Mining scores embeddings {path.name} are not a .npy matrix: found an archive")
    rows = len(scored.samples)
    if matrix.dtype != EMBEDDING_DTYPE or matrix.ndim != 2 or len(matrix) != rows or (rows and not matrix.shape[1]):
        raise ValueError(f"Mining scores embeddings {path.name} must be a float32 matrix with one nonempty row for "
                         f"each of {rows} samples; found {matrix.dtype} with shape {matrix.shape}")
    return tuple(MiningSample(identity=sample.identity, embedding=row, embedding_space=space, evidence=sample.evidence)
                 for sample, row in zip(scored.samples, matrix, strict=True))


def read_scores(files: ScoreFiles) -> MiningBatch:
    """The batch ``write_scores`` wrote to ``files``; ``ValueError`` naming what is malformed (the
    document, or a matrix: see ``_read_samples``).
    """
    document = _document(files.document)
    space = document.embedding_space
    return MiningBatch(
        candidates=_read_samples(document.candidates, files.candidates, space),
        queries=_read_samples(document.queries, files.queries, space),
        embedding_space=space,
        prediction_model_id=document.prediction_model_id,
        evidence_context_id=document.evidence_context_id,
        exclusions=document.exclusions,
    )
