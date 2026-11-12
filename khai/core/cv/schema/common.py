# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Field types the CV document models share, ``Budget`` and ``CacheRef``.

``CacheRef`` is the unpublished, content-addressed reference CV components exchange inside a run (a local
cache object named by its sha256). A published object is a khai.core ``ArtifactRef``
(``khai.core.contracts.artifacts``).
"""

from typing import Annotated, Any, Optional

from pydantic import Field

from khai.core.cv.document import Document, OpenDocument, Versioned, first_error

__all__ = [
    "Budget",
    "CacheRef",
    "Count",
    "Document",
    "Fraction",
    "Identifier",
    "Metrics",
    "NonNegativeFloat",
    "Object",
    "OpenDocument",
    "Positive",
    "PositiveFloat",
    "Ref",
    "Sha256",
    "Similarity",
    "Text",
    "Versioned",
    "first_error",
]

Text = Annotated[str, Field(min_length=1)]
Identifier = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,31}$")]  # workflow, step and setting ids
Sha256 = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Count = Annotated[int, Field(ge=0)]
Positive = Annotated[int, Field(ge=1)]
Fraction = Annotated[float, Field(ge=0, le=1)]
PositiveFloat = Annotated[float, Field(gt=0)]
NonNegativeFloat = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Similarity = Annotated[float, Field(ge=-1, le=1)]  # cosine similarity
Object = dict[str, Any]
Metrics = dict[str, dict[str, float]]  # {task_id: {metric_id: value}}; metadata lives in the task profile


class Budget(Document):
    """One budget vocabulary for requests, plans and run specs: GPU-hours, wall-clock seconds, operations."""

    gpu_hours: Optional[float] = Field(None, gt=0)
    wall_clock_s: Optional[float] = Field(None, gt=0)
    max_model_operations: Optional[int] = Field(None, ge=1)


class CacheRef(Document):
    """An immutable, content-addressed object: ``sha256`` is its identity, ``uri`` a location hint and
    ``schema`` its content type (``vocab.ArtifactSchema``). Compare references by ``sha256``. Step requests
    and results carry them; the host's object cache and a Job's staged inputs hold the objects.
    """

    uri: Text
    sha256: Sha256
    schema_: Text = Field(alias="schema")


Ref = CacheRef
