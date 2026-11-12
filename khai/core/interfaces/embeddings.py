# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Embedding providers are injected; core loads no models or clients."""

from typing import Protocol, runtime_checkable

from khai.core.contracts.embeddings import EmbeddingRequest, EmbeddingResult

__all__ = ["EmbeddingPort"]


@runtime_checkable
class EmbeddingPort(Protocol):
    """Generate ordered embeddings in an explicitly configured immutable space."""

    async def embed(self, request: EmbeddingRequest) -> EmbeddingResult:
        """Return one vector per input in the same order and exact requested space.

        Enforce configured batch/input/output limits. Reject unsupported spaces or
        inputs instead of silently substituting models or truncating content.
        Apply document/query preprocessing from the declared configuration. Keep
        blocking inference off the event loop; propagate cancellation and sanitized
        typed errors. Do not log text, vector contents, credentials or model paths.
        """
        ...
