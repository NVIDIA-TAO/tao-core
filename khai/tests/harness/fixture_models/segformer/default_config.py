# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The segformer fixture's Python defaults: a minimal valid ``ExperimentConfig``."""

from typing import Any

from pydantic import Field

from khai.core.cv.schema.common import Document


class SegFormerModelConfig(Document):
    """The fixture model section."""

    variant: str = "fixture-v1"


class SegFormerTrainConfig(Document):
    """The fixture training section."""

    num_gpus: int = 1
    gpu_ids: list[int] = Field(default_factory=lambda: [0])


class ExperimentConfig(Document):
    """The fixture model's whole configuration."""

    device: str = "cpu"
    seed: int = 1234
    task_options: dict[str, Any] = Field(default_factory=dict)
    model: SegFormerModelConfig = Field(default_factory=SegFormerModelConfig)
    train: SegFormerTrainConfig = Field(default_factory=SegFormerTrainConfig)
