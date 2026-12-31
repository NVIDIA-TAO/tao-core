# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PAS specializes SigLIP2 experiment defaults without duplicating its schema."""

from typing import Any

from pydantic import Field

from khai.core.cv.config.common.peft import LoRAMergeTower
from khai.core.cv.config.models.siglip2.default_config import (
    ExperimentConfig as SigLIP2ExperimentConfig,
)
from khai.core.cv.config.models.siglip2.deploy import SigLIP2ExportConfig
from khai.core.cv.config.models.siglip2.model import SigLIP2LoRAMergeConfig, SigLIP2ModelConfig
from khai.core.cv.config.models.siglip2_pas.dataset import SigLIP2PasDatasetConfig
from khai.core.cv.config.models.siglip2_pas.train import SigLIP2PasTrainConfig
from khai.core.cv.vocab import Name


class SigLIP2PasModelName(Name):
    """Experiment model identifier for the PAS runtime."""

    SIGLIP2_PAS = "siglip2-pas"
    SIGLIP2 = "siglip2"
    CLIP = "clip"


IMAGE_SIZE = 256  # of the catalog checkpoint: the side of its input images, in pixels


def tao_pas_model() -> SigLIP2ModelConfig:
    """The catalog checkpoint's model (the NVIDIA TAO SigLIP 2 PAS v2.0 teacher): the so400m patch16-256
    encoder at 256 px, read from its unmerged LoRA adapters (rank 64, alpha 128 in both towers)."""
    adapters = LoRAMergeTower(rank=64, alpha=128.0)
    return SigLIP2ModelConfig(
        variant="siglip2-so400m-patch16-256",
        image_size=IMAGE_SIZE,
        lora=SigLIP2LoRAMergeConfig(vision=adapters, text=adapters),
    )


def tao_pas_export() -> SigLIP2ExportConfig:
    """ONNX graphs with the input size of this model. A model with a fixed resolution takes no other."""
    return SigLIP2ExportConfig(input_height=IMAGE_SIZE, input_width=IMAGE_SIZE)


TRACE_DEPTH = 5  # ranked ids per query predict saves: the Astra gap analysis reads each query's ranking


class ExperimentConfig(SigLIP2ExperimentConfig):
    """PAS experiment on the base SigLIP2 runtime."""

    task_options: dict[str, Any] = Field(
        default_factory=lambda: {"trace_depth": TRACE_DEPTH},
        description="Scoring options for the bound task (embedding.retrieval.v1's options_schema).",
    )
    model: SigLIP2ModelConfig = Field(
        default_factory=tao_pas_model, description="The catalog checkpoint's architecture and adapters."
    )
    model_name: SigLIP2PasModelName = Field(
        default=SigLIP2PasModelName.SIGLIP2_PAS, description="Model family the experiment runs."
    )
    train: SigLIP2PasTrainConfig = Field(
        default_factory=SigLIP2PasTrainConfig, description="Paired image/text training settings."
    )
    dataset: SigLIP2PasDatasetConfig = Field(
        default_factory=SigLIP2PasDatasetConfig, description="Training/validation splits and preprocessing."
    )
    export: SigLIP2ExportConfig = Field(
        default_factory=tao_pas_export, description="Fixed-resolution ONNX export settings."
    )
