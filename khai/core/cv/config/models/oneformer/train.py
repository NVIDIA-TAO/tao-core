# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OneFormer train sections."""

from pydantic import Field

from khai.core.cv.config.common.common_config import FineTuneConfig
from khai.core.cv.config.common.fields import (
    Epochs,
    LearningRate,
    TrainBatchSize,
    Tunable,
    WeightDecay,
)
from khai.core.cv.schema.common import Count, NonNegativeFloat, PositiveFloat


class OneFormerTrainConfig(FineTuneConfig):
    """AdamW fine-tuning with polynomial decay and optional gradient clipping."""

    epochs: Tunable[Epochs] = 10
    batch_size: TrainBatchSize = 2
    lr: Tunable[LearningRate] = 0.00001
    weight_decay: Tunable[WeightDecay] = 0.05
    backbone_multiplier: Tunable[NonNegativeFloat] = Field(
        default=0.1,
        description="Backbone learning-rate multiplier.",
    )
    warmup_iters: Count = Field(default=0, description="Linear-warmup step count.")
    warmup_factor: NonNegativeFloat = Field(
        default=0.001,
        description="Learning-rate factor at warmup start.",
    )
    poly_power: NonNegativeFloat = Field(default=0.9, description="Polynomial decay exponent after warmup.")
    clip_norm: PositiveFloat | None = Field(
        default=1.0,
        description="Maximum gradient norm; null disables clipping.",
    )
