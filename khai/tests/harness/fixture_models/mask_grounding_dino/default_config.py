# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The mask-grounding-dino fixture's Python defaults: a minimal valid ``ExperimentConfig``.

``train_env`` mirrors the worker's ``KHAI_DEFT_*`` string overrides the binding tests exercise.
"""

from pydantic import Field

from khai.core.cv.schema.common import Document


class MaskGroundingDinoModelConfig(Document):
    """The fixture model section."""

    variant: str = "fixture-v1"


class MaskGroundingDinoTrainConfig(Document):
    """The fixture training section."""

    num_gpus: int = 1
    gpu_ids: list[int] = Field(default_factory=lambda: [0])


class MaskGroundingDinoTrainEnvConfig(Document):
    """Worker environment overrides, kept as the strings the worker reads."""

    KHAI_DEFT_EPOCHS: str = "5"
    KHAI_DEFT_BATCH_SIZE: str = "8"
    KHAI_DEFT_LEARNING_RATE: str = "1e-5"


class ExperimentConfig(Document):
    """The fixture model's whole configuration."""

    device: str = "cpu"
    seed: int = 123
    model: MaskGroundingDinoModelConfig = Field(default_factory=MaskGroundingDinoModelConfig)
    train: MaskGroundingDinoTrainConfig = Field(default_factory=MaskGroundingDinoTrainConfig)
    train_env: MaskGroundingDinoTrainEnvConfig = Field(default_factory=MaskGroundingDinoTrainEnvConfig)
