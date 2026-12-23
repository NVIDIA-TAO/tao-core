# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The oneformer fixture's Python defaults: a minimal valid ``ExperimentConfig``."""

from typing import Annotated

from pydantic import Field

from khai.core.cv.config.tuning import Tunable
from khai.core.cv.schema.common import Document


class OneFormerModelConfig(Document):
    """The fixture model section."""

    variant: str = "fixture-v1"


class OneFormerTrainConfig(Document):
    """The fixture training section."""

    num_gpus: int = 1
    num_epochs: Annotated[int, Field(le=100), Tunable(1, 50, default_search=False)] = 10
    gpu_ids: list[int] = Field(default_factory=lambda: [0])


class ExperimentConfig(Document):
    """The fixture model's whole configuration."""

    device: str = "cpu"
    seed: int = 123
    model: OneFormerModelConfig = Field(default_factory=OneFormerModelConfig)
    train: OneFormerTrainConfig = Field(default_factory=OneFormerTrainConfig)
