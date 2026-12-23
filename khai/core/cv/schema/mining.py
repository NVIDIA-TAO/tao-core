# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Portable mining identities, evidence, scores and results; no array or worker dependencies.

These records describe a selection, not the outer DEFT job envelope. The selecting component's
request (its gear's own) and ``Selection`` own artifact transport and publication. Staged-image
requests are worker inputs after artifact resolution, not host filesystem access.
``MiningScores`` is the file two stacks exchange: the model stack's ``score`` writes it and
the data stack's ``select`` reads it (``khai.op.mining`` holds the reader and the writer).
"""

from typing import Annotated, Literal

from pydantic import Field, JsonValue, WithJsonSchema, model_validator

from khai.core.cv.document import SCHEMA_VERSION
from khai.core.cv.schema.common import CacheRef, Document, Positive, Sha256, Text, Versioned

CanonicalText = Annotated[str, Field(min_length=1, pattern=r"^\S(?:[\s\S]*\S)?$")]
UnitScore = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class PredictionEvidence(Document):
    """Uncalibrated acquisition uncertainty bound to model and scoring-context identities."""

    uncertainty: UnitScore
    model_id: CanonicalText
    context_id: CanonicalText
    diagnostics: dict[str, JsonValue] = Field(default_factory=dict)


class SampleIdentity(Document):
    """Stable sample identity and optional source/content identities for leakage screening."""

    sample_id: CanonicalText
    acquisition_unit_id: CanonicalText | None = None
    content_sha256: Sha256 | None = None


class Exclusions(Document):
    """Caller-owned held-out and history identities; screening belongs to the worker."""

    sample_ids: frozenset[CanonicalText] = frozenset()
    acquisition_unit_ids: frozenset[CanonicalText] = frozenset()
    content_sha256s: frozenset[Sha256] = frozenset()


class ScoredSample(Document):
    """One scored sample: its identity and, when the model scored it, its prediction evidence."""

    identity: SampleIdentity
    evidence: PredictionEvidence | None = None


class ScoredSamples(Document):
    """Scored samples and the content digest of their embedding matrix: a float32 ``.npy`` file with
    one row per sample, in this order.
    """

    samples: tuple[ScoredSample, ...]
    embeddings_sha256: Sha256


class MiningScores(Versioned):
    """Everything a selection reads from the model: the scored pool samples, the failure queries,
    the embedding space they share, the identities every evidence must carry and the exclusions the
    pool was screened with. ``uncertainty`` travels as a JSON number (float64, exact); the
    embeddings travel as float32 matrices beside this document.
    """

    schema_version: Literal[1] = 1
    embedding_space: CanonicalText
    prediction_model_id: CanonicalText | None = None
    evidence_context_id: CanonicalText | None = None
    exclusions: Exclusions = Field(default_factory=Exclusions)
    candidates: ScoredSamples
    queries: ScoredSamples


class HybridMiningParams(Document):
    """Failure-neighbor retrieval plus pool-wide uncertainty exploration."""

    max_samples: Positive | None = Field(
        default=None, description="Maximum samples selected across both strategies (None: no limit)."
    )
    neighbors_per_query: Positive = Field(description="Maximum accepted neighbors per failure query.")
    candidate_multiplier: Positive = Field(description="Candidate depth relative to neighbors_per_query.")
    min_similarity: float = Field(
        ge=-1,
        le=1,
        allow_inf_nan=False,
        description="Initial cosine threshold for failure-neighbor retrieval.",
    )
    hard_min_similarity: float = Field(
        ge=-1,
        le=1,
        allow_inf_nan=False,
        description="Lowest allowed cosine threshold after retrieval relaxation.",
    )
    similarity_step: float = Field(
        gt=0, allow_inf_nan=False, description="Cosine threshold decrement when retrieval is underfilled."
    )
    duplicate_similarity: float = Field(
        ge=-1,
        le=1,
        allow_inf_nan=False,
        description="Cosine similarity at which a candidate counts as a duplicate.",
    )
    exploration_fraction: float = Field(
        ge=0,
        le=1,
        allow_inf_nan=False,
        description="Fraction of the total budget reserved for uncertainty exploration.",
    )
    diversity_weight: float = Field(
        ge=0,
        le=1,
        allow_inf_nan=False,
        description="Novelty weight in exploration; remaining weight is uncertainty.",
    )
    chunk_size: Positive = Field(description="Maximum pool rows per scoring block.")

    @model_validator(mode="after")
    def validate_similarity_bounds(self) -> "HybridMiningParams":
        """Require retrieval thresholds below the duplicate threshold and above the floor, and a
        limit for exploration to take a share of."""
        if not self.hard_min_similarity <= self.min_similarity < self.duplicate_similarity:
            raise ValueError("similarities must satisfy -1 <= hard_min <= min < duplicate <= 1")
        if self.max_samples is None and self.exploration_fraction:
            raise ValueError("hybrid exploration needs max_samples (its share of the budget)")
        return self


class MiningScoreOptions(Document):
    # No docstring: the published request schema (layouts' and the model image's score
    # declaration) carries no description; this class must generate it unchanged.
    query_sample_ids: list[Text] = Field(min_length=1)
    policy: HybridMiningParams
    exclude: list[Text]


class MiningScoreRequest(Versioned):
    # As above: the wire ``schema_version`` is ``{"const": 1}``, not ``Versioned``'s
    # ``{"const": 1, "type": "integer"}``.
    schema_version: Annotated[Literal[SCHEMA_VERSION], WithJsonSchema({"const": SCHEMA_VERSION})]
    checkpoint: CacheRef
    dataset: CacheRef
    pool: CacheRef
    options: MiningScoreOptions


def identity(value: str, label: str) -> str:
    """Require a canonical nonempty identity without silent coercion."""
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{label} must be a nonempty string without surrounding whitespace")
    return value
