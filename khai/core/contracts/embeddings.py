# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Provider-neutral embedding spaces and ordered finite batch results."""

import hashlib
import json
import re
from dataclasses import dataclass, field
from enum import Enum

from khai.core.contracts._wire import WireRecord
from khai.core.errors import CapabilityError, ValidationError
from khai.core.validation import require_non_empty

__all__ = ["EmbeddingPurpose", "EmbeddingRequest", "EmbeddingResult", "EmbeddingSpace"]

_SHA256 = re.compile(r"[0-9a-f]{64}")


class EmbeddingPurpose(str, Enum):
    """Select the document or query preprocessing bound by an embedding space."""

    DOCUMENT = "document"
    QUERY = "query"


@dataclass(frozen=True, kw_only=True)
class EmbeddingSpace(WireRecord):
    """Exact vector-space identity, independent of its SDK or model instance.

    The configuration digest binds tokenizer/truncation, document/query prefixes,
    pooling and normalization. Revision identifies immutable model weights or an
    explicitly versioned remote deployment. Equal dimensions alone are insufficient
    for compatibility; providers must not silently change an effective space.
    """

    provider: str
    model: str
    revision: str
    dimensions: int
    configuration_sha256: str

    def _validate(self) -> None:
        for name in ("provider", "model", "revision"):
            require_non_empty(name, getattr(self, name))
        if self.dimensions < 1:
            raise ValidationError("invalid_embedding_space", "Embedding dimensions must be positive")
        if _SHA256.fullmatch(self.configuration_sha256) is None:
            raise ValidationError("invalid_embedding_space", "Expected a lowercase configuration SHA-256")

    @property
    def fingerprint(self) -> str:
        """Return the canonical identity digest; this neither loads nor verifies a model."""
        encoded = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True, kw_only=True)
class EmbeddingRequest(WireRecord):
    """Ordered nonempty input batch; provider configuration imposes resource limits."""

    space: EmbeddingSpace
    purpose: EmbeddingPurpose
    texts: tuple[str, ...] = field(repr=False)

    def _validate(self) -> None:
        if not self.texts:
            raise ValidationError("empty_embedding_batch", "Embedding input batch cannot be empty")
        for text in self.texts:
            require_non_empty("texts", text)


@dataclass(frozen=True, kw_only=True)
class EmbeddingResult(WireRecord):
    """Ordered finite nonzero vectors, hidden from ordinary representations.

    Values may be unnormalized: normalization is part of the declared space.
    ``to_dict`` is for persistence/transport, not a telemetry redaction API.
    """

    space: EmbeddingSpace
    vectors: tuple[tuple[float, ...], ...] = field(repr=False)

    def _validate(self) -> None:
        if not self.vectors:
            raise ValidationError("empty_embedding_batch", "Embedding result batch cannot be empty")
        for vector in self.vectors:
            if len(vector) != self.space.dimensions:
                raise ValidationError(
                    "embedding_dimension_mismatch", "Vector dimension differs from its space"
                )
            if not any(value != 0 for value in vector):
                raise ValidationError("invalid_embedding_vector", "Zero embedding vectors are unsupported")

    def require_matches(self, request: EmbeddingRequest) -> None:
        """Reject substituted spaces and missing or extra vectors for this request."""
        if not isinstance(request, EmbeddingRequest):
            raise ValidationError("invalid_embedding_request", "Expected a typed embedding request")
        if self.space != request.space:
            raise CapabilityError(
                "embedding_space_mismatch", "Embedding result uses a different vector space"
            )
        if len(self.vectors) != len(request.texts):
            raise ValidationError("embedding_count_mismatch", "Embedding result count differs from its input")
