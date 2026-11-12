# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The probe model's Python defaults: the smallest valid ``ExperimentConfig``.

It deliberately does not use ``config/common``: the default tier must exercise the loader and
reader without the model repositories' shared building blocks.
"""

from pydantic import Field

from khai.core.cv.schema.common import Document


class ProbeModelConfig(Document):
    """The probe model's model section."""

    variant: str = "probe-v1"
    threshold: float = 0.5


class ProbeOptionsConfig(Document):
    """The probe model's tunable options."""

    strength: float = 0.5
    top_k: int = 3


class ExperimentConfig(Document):
    """The probe model's whole configuration."""

    device: str = "cpu"
    seed: int = 7
    model: ProbeModelConfig = Field(default_factory=ProbeModelConfig)
    options: ProbeOptionsConfig = Field(default_factory=ProbeOptionsConfig)
