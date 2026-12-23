# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Embeddings in their file form (``khai/embeddings@1``): what a model stack's ``embed`` hands a
model-free ``mine``, and the form a dataset keeps its vectors in beside its manifest.

``write_embeddings`` writes one vector per sample as a float32 ``.npy`` matrix, the sample ids of its
rows as a JSON list and, when given its ``EmbeddingSource``, an ``embeddings.json`` metadata file
(``EmbeddingFiles``: the ``OutputFile`` names of an ``embed`` Job; a dataset uses the same names at its
root). The matrix holds the model's float32 values unchanged; ``read_embeddings`` returns them as
``{sample_id: unit vector}``, normalized in float64 the way every selection compares vectors, so a
selection read from the files equals one made from the model's vectors in memory.

The metadata names the embedding space and the model and checkpoint that produced the vectors, and
states the matrix's shape and whether its rows are unit vectors; ``read_metadata`` checks every one of
those facts against the matrix and the ids. Without the metadata file (an older ``embed`` output) the
space is what the ``embed`` result names and the Job that reads the files states the space it expects.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from khai.core.cv.schema.packs import OutputFile
from khai.core.cv.validation import atomic_json
from khai.op.vectors import unit

__all__ = ["EMBEDDINGS_SCHEMA", "EMBEDDING_DTYPE", "EMBEDDING_FILE_NAMES", "EmbeddingFiles", "EmbeddingMetadata", "EmbeddingSource",
           "read_embedding_set", "read_embeddings", "read_metadata", "write_embeddings"]

EMBEDDING_DTYPE = np.dtype(np.float32)   # what the embedders produce and the matrix holds
EMBEDDINGS_SCHEMA = "khai.embeddings.v1"   # the metadata document of the khai/embeddings@1 form
NORM_TOLERANCE = 1e-3                    # how far a row of a matrix declared normalized may be from unit length


@dataclass(frozen=True)
class EmbeddingFiles:
    """Where one dataset's embeddings are: the matrix and the sample ids of its rows."""

    vectors: Path
    sample_ids: Path
    metadata: Path | None = None

    @classmethod
    def inside(cls, directory: str | Path) -> "EmbeddingFiles":
        """The files of an ``embed`` Job's output directory, or of a dataset's root (``OutputFile`` names)."""
        root = Path(directory)
        return cls(root / OutputFile.EMBEDDINGS.value, root / OutputFile.SAMPLE_IDS.value,
                   root / OutputFile.EMBEDDINGS_METADATA.value)


EMBEDDING_FILE_NAMES = (OutputFile.EMBEDDINGS.value, OutputFile.SAMPLE_IDS.value, OutputFile.EMBEDDINGS_METADATA.value)


@dataclass(frozen=True)
class EmbeddingSource:
    """What produced a matrix: its embedding space and, when known, the model id and checkpoint sha256."""

    space: str
    model: str | None = None
    checkpoint_sha256: str | None = None


@dataclass(frozen=True)
class EmbeddingMetadata:
    """The ``embeddings.json`` document: the source, the matrix's shape and whether its rows are unit vectors."""

    source: EmbeddingSource
    dim: int
    count: int
    normalized: bool

    def to_json(self) -> dict[str, Any]:
        """The document ``write_embeddings`` writes."""
        return {"schema": EMBEDDINGS_SCHEMA, "space": self.source.space, "model": self.source.model,
                "checkpoint_sha256": self.source.checkpoint_sha256, "dim": self.dim, "count": self.count,
                "normalized": self.normalized}

    @classmethod
    def from_json(cls, value: Any) -> "EmbeddingMetadata":
        """The metadata of a document; ``ValueError`` naming the member that is malformed."""
        if not isinstance(value, Mapping) or value.get("schema") != EMBEDDINGS_SCHEMA:
            raise ValueError(f"Embedding metadata must be a {EMBEDDINGS_SCHEMA} document")
        if not isinstance(value.get("space"), str) or not value["space"]:
            raise ValueError("Embedding metadata needs a nonempty space")
        for key in ("model", "checkpoint_sha256"):
            if value.get(key) is not None and (not isinstance(value[key], str) or not value[key]):
                raise ValueError(f"Embedding metadata {key} must be a nonempty string or null")
        for key in ("dim", "count"):
            if not isinstance(value.get(key), int) or isinstance(value[key], bool) or value[key] < 1:
                raise ValueError(f"Embedding metadata {key} must be a positive integer")
        if not isinstance(value.get("normalized"), bool):
            raise ValueError("Embedding metadata normalized must be true or false")
        return cls(EmbeddingSource(value["space"], value.get("model"), value.get("checkpoint_sha256")),
                   value["dim"], value["count"], value["normalized"])


def _unit_rows(matrix: np.ndarray) -> bool:
    """True when every row of ``matrix`` has unit length within ``NORM_TOLERANCE``."""
    return bool(np.all(np.abs(np.linalg.norm(matrix.astype(np.float64), axis=1) - 1.0) <= NORM_TOLERANCE))


def write_embeddings(vectors: Mapping[str, np.ndarray], files: EmbeddingFiles,
                     source: EmbeddingSource | None = None) -> None:
    """Write ``vectors`` (sample id -> float32 vector) as the matrix, the ids of its rows and, given the
    ``source`` and a ``files.metadata`` path, last the metadata. ``ValueError`` unless there is a vector and
    every one is a nonempty float32 vector of one dimension: the file never changes a value.
    """
    rows = [np.asarray(vector) for vector in vectors.values()]
    if not rows or any(row.dtype != EMBEDDING_DTYPE or row.ndim != 1 or not row.size for row in rows):
        raise ValueError("Embeddings need at least one vector, each a nonempty float32 vector")
    if len({row.size for row in rows}) != 1:
        raise ValueError("Embeddings hold vectors of one dimension")
    matrix = np.stack(rows)
    files.vectors.parent.mkdir(parents=True, exist_ok=True)
    with files.vectors.open("wb") as stream:
        np.save(stream, matrix, allow_pickle=False)
    atomic_json(files.sample_ids, list(vectors))
    if source is not None and files.metadata is not None:
        atomic_json(files.metadata, EmbeddingMetadata(source, matrix.shape[1], len(matrix), _unit_rows(matrix)).to_json())


def _sample_ids(path: Path) -> list[str]:
    """The sample ids at ``path``; ``ValueError`` unless it is a JSON list of unique, nonempty strings."""
    if not path.is_file():
        raise ValueError(f"Embedding sample ids are missing: {path.name}")
    try:
        ids = json.loads(path.read_text())
    except ValueError as error:
        raise ValueError(f"Embedding sample ids are not JSON: {error}") from None
    if not isinstance(ids, list) or not all(isinstance(key, str) and key for key in ids) or len(set(ids)) != len(ids):
        raise ValueError("Embedding sample ids must be a JSON list of unique, nonempty strings")
    return ids


def _matrix(files: EmbeddingFiles, ids: list[str]) -> np.ndarray:
    """The float32 matrix of ``files`` with one row per sample id (``ValueError`` otherwise)."""
    if not files.vectors.is_file():
        raise ValueError(f"Embeddings are missing: {files.vectors.name}")
    try:
        matrix = np.load(files.vectors, allow_pickle=False)
    except (ValueError, OSError, EOFError) as error:
        raise ValueError(f"Embeddings {files.vectors.name} are not a .npy matrix: {error}") from None
    if not isinstance(matrix, np.ndarray) or matrix.dtype != EMBEDDING_DTYPE or matrix.ndim != 2 or len(matrix) != len(ids):
        raise ValueError(f"Embeddings {files.vectors.name} must be a float32 matrix with one row for each of "
                         f"{len(ids)} sample ids")
    return matrix


def _checked_metadata(files: EmbeddingFiles, ids: list[str], matrix: np.ndarray) -> EmbeddingMetadata | None:
    """The metadata of ``files`` checked against the matrix and the ids; None when there is no metadata file."""
    if files.metadata is None or not files.metadata.is_file():
        return None
    try:
        metadata = EmbeddingMetadata.from_json(json.loads(files.metadata.read_text()))
    except json.JSONDecodeError as error:
        raise ValueError(f"Embedding metadata is not JSON: {error}") from None
    if metadata.count != len(ids) or metadata.dim != matrix.shape[1]:
        raise ValueError(f"Embedding metadata states {metadata.count}x{metadata.dim}; the matrix is "
                         f"{len(matrix)}x{matrix.shape[1]}")
    if metadata.normalized and not _unit_rows(matrix):
        raise ValueError(f"Embeddings declared normalized hold a row off unit length by more than {NORM_TOLERANCE}")
    return metadata


def read_embedding_set(files: EmbeddingFiles) -> tuple[EmbeddingMetadata | None, dict[str, np.ndarray]]:
    """The checked metadata of ``files`` (None without a metadata file) and ``{sample_id: unit vector}``.
    ``ValueError`` naming what is malformed: the ids, a matrix that is missing, not a float32 ``.npy``
    matrix or without one row per sample id, metadata that disagrees with the matrix, or a row that is
    not a finite, nonzero vector.
    """
    ids = _sample_ids(files.sample_ids)
    matrix = _matrix(files, ids)
    metadata = _checked_metadata(files, ids, matrix)
    return metadata, {key: unit(row) for key, row in zip(ids, matrix, strict=True)}


def read_metadata(files: EmbeddingFiles) -> EmbeddingMetadata:
    """The checked metadata of ``files`` (``ValueError`` when it is missing or disagrees with the matrix)."""
    metadata = read_embedding_set(files)[0]
    if metadata is None:
        raise ValueError(f"Embedding metadata is missing: {OutputFile.EMBEDDINGS_METADATA.value}")
    return metadata


def read_embeddings(files: EmbeddingFiles) -> dict[str, np.ndarray]:
    """``{sample_id: unit vector}`` of the embeddings ``write_embeddings`` wrote to ``files``
    (``read_embedding_set``).
    """
    return read_embedding_set(files)[1]
