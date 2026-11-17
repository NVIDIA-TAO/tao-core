# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The hpo-fixture model's Python defaults: a minimal valid ``ExperimentConfig`` whose training
fields carry ``automl`` search markers, so the gear tests exercise the real ``config_schema``
path without any gear package installed.
"""

from typing import Annotated

from pydantic import Field

from khai.core.cv.config.tuning import Tunable
from khai.core.cv.schema.common import Document, NonNegativeFloat


class HpoFixtureTrainConfig(Document):
    """The fixture training section."""

    learning_rate: Annotated[NonNegativeFloat, Tunable(1e-5, 1e-2, scale="log")] = 1e-4
    epochs: Annotated[int, Tunable(1, 10, step=1)] = Field(default=2, ge=1)
    optimizer: Annotated[str, Tunable(choices=("adamw", "sgd"))] = "adamw"


class ExperimentConfig(Document):
    """The fixture model's whole configuration."""

    device: str = "cpu"
    seed: int = 123
    train: HpoFixtureTrainConfig = Field(default_factory=HpoFixtureTrainConfig)
