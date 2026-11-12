# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Portable mining identities, evidence and results; no array or worker dependencies.

These records describe a selection, not the outer DEFT job envelope. Existing
SelectRequest/Selection own artifact transport and publication. Staged-image
requests are worker inputs after artifact resolution, not host filesystem access.
"""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, JsonValue, model_validator

from khai.core.cv.schema.common import Document, Sha256, Versioned
from khai.core.cv.vocab import Name

CanonicalText = Annotated[str, Field(min_length=1, pattern=r"^\S(?:[\s\S]*\S)?$")]
UnitScore = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class PredictionSemantics(Name):
    """Whether prediction concepts are exclusive or independently scored."""

    EXCLUSIVE = "exclusive"
    INDEPENDENT = "independent"


class MatchReason(Name):
    """Selection reasons; uncertainty alone never establishes a confirmed failure."""

    FAILURE_NEIGHBOR = "failure_neighbor"
    UNCERTAINTY_EXPLORATION = "uncertainty_exploration"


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


class Match(Document):
    """One acquired sample and the evidence explaining its selection."""

    sample_id: CanonicalText
    reason: MatchReason
    acquisition_score: float = Field(ge=-1, le=1, allow_inf_nan=False)
    uncertainty: UnitScore | None
    novelty: UnitScore
    query_sample_id: CanonicalText | None = None
    similarity: float | None = Field(default=None, ge=-1, le=1, allow_inf_nan=False)
    accepted_at_similarity: float | None = Field(default=None, ge=-1, le=1, allow_inf_nan=False)


class MiningResult(Versioned):
    """Versioned selection evidence; the existing Selection envelope publishes its artifacts."""

    schema_version: Literal[1] = 1
    matches: tuple[Match, ...]
    summary: dict[str, JsonValue]
    evidence: dict[str, PredictionEvidence] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_selected_evidence(self) -> "MiningResult":
        """Require unique selected IDs and evidence belonging only to those samples."""
        ids = [match.sample_id for match in self.matches]
        if len(set(ids)) != len(ids):
            raise ValueError("Selected sample IDs must be unique")
        if self.evidence.keys() - set(ids):
            raise ValueError("Evidence must belong to selected samples")
        return self


class ImageSample(Document):
    """One locally staged image and view paths, resolved before worker invocation."""

    identity: SampleIdentity
    path: Path
    views: tuple[Path, ...] = ()


class ImageMiningRequest(Versioned):
    """Staged pool and explicitly selected failure seeds; no automatic failure discovery."""

    schema_version: Literal[1] = 1
    pool: list[ImageSample]
    failure_queries: list[ImageSample]
    exclusions: Exclusions = Field(default_factory=Exclusions)


def identity(value: str, label: str) -> str:
    """Require a canonical nonempty identity without silent coercion."""
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{label} must be a nonempty string without surrounding whitespace")
    return value
