# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The retrieval-teacher fixture's Python defaults: a minimal valid ``ExperimentConfig``."""


from pydantic import Field

from khai.core.cv.schema.common import Document


class RetrievalTeacherModelConfig(Document):
    """The fixture model section: the variant and, once prepared, its downloaded weights."""

    variant: str = "fixture-so400m-256"
    snapshot: str | None = None


class RetrievalTeacherTrainConfig(Document):
    """The fixture training section."""

    num_gpus: int = 1
    epochs: int = 10
    gpu_ids: list[int] = Field(default_factory=lambda: [0])


class ExperimentConfig(Document):
    """The fixture model's whole configuration."""

    device: str = "cpu"
    seed: int = 123
    model: RetrievalTeacherModelConfig = Field(default_factory=RetrievalTeacherModelConfig)
    train: RetrievalTeacherTrainConfig = Field(default_factory=RetrievalTeacherTrainConfig)
