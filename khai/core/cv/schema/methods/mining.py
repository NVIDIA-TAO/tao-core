# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``mining`` method params: how pool samples near the failures are picked (shapes only; values:
defaults.py ``methods.mining``).
"""

import math
from typing import Optional

from pydantic import Field, model_validator

from khai.core.cv.schema.common import Document, Positive, Similarity
from khai.core.cv.vocab import Method


class KnnEmbedding(Document):
    """Nearest pool neighbours of the failures in the bound model's own embedding space."""

    top_k: Positive  # neighbours kept per failure query
    max_samples: Optional[Positive]  # samples selected per round; None: no limit
    similarity_threshold: Similarity  # cosine similarity a neighbour must reach
    chunk_size: Positive  # pool vectors scored per matrix product (the query-by-pool matrix is never built)


class UncertaintyPolicy(Document):
    """Explicit score temperature and convex weights; no worker-selected defaults."""

    temperature: float = Field(gt=0, allow_inf_nan=False, description="Logit temperature before scoring.")
    entropy_weight: float = Field(
        ge=0, le=1, allow_inf_nan=False, description="Weight of normalized prediction entropy."
    )
    margin_weight: float = Field(
        ge=0,
        le=1,
        allow_inf_nan=False,
        description="Weight of prediction ambiguity near the decision boundary.",
    )
    disagreement_weight: float = Field(
        ge=0,
        le=1,
        allow_inf_nan=False,
        description="Weight of measured disagreement across supplied image views.",
    )

    @model_validator(mode="after")
    def validate_weights(self) -> "UncertaintyPolicy":
        """Require uncertainty weights to sum to one."""
        if not math.isclose(self.entropy_weight + self.margin_weight + self.disagreement_weight, 1):
            raise ValueError("uncertainty weights must sum to one")
        return self


class HybridMiningParams(Document):
    """Failure-neighbor retrieval plus pool-wide uncertainty exploration."""

    max_samples: Optional[Positive] = Field(
        description="Maximum samples selected across both strategies; None: no limit (retrieval only)."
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
        """Require retrieval thresholds below the duplicate threshold and above the floor."""
        if not self.hard_min_similarity <= self.min_similarity < self.duplicate_similarity:
            raise ValueError("similarities must satisfy -1 <= hard_min <= min < duplicate <= 1")
        if self.max_samples is None and self.exploration_fraction > 0:
            raise ValueError("exploration_fraction > 0 needs max_samples (its share of the budget)")
        return self


class DeterministicV2(Document):
    """Pool pairs for each ``deterministic_v2`` gap's confusion, with the query's other attributes unchanged:
    positive ones (the asked value) and contrast ones (the confused value), nearest by caption."""

    neighbors_per_query: int = Field(ge=2)  # pairs per gap query: (n + 1) // 2 positive, n // 2 contrast
    max_samples: Optional[Positive]  # new pairs selected per round; None: no limit


PARAMS = {
    Method.KNN_EMBEDDING: KnnEmbedding,
    Method.HYBRID_MINING: HybridMiningParams,
    Method.DETERMINISTIC_V2: DeterministicV2,
}
