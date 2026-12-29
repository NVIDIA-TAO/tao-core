# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``compile`` method params: how the deployment engine is built (shapes only; values:
defaults.py
``methods.compile``).
"""

from typing import Optional

from pydantic import Field, model_validator

from khai.core.cv.schema.common import Document, Positive
from khai.core.cv.schema.deploy import BuildMode, HardwareCompatibility, ShapeProfile
from khai.core.cv.vocab import Method


class BatchRange(Document):
    """The batch sizes an engine is built for: the smallest, the one it is tuned for and the largest."""

    min: Positive
    opt: Positive
    max: Positive

    @model_validator(mode="after")
    def _ordered(self) -> "BatchRange":
        """``min <= opt <= max``."""
        if not self.min <= self.opt <= self.max:
            raise ValueError("the batch range needs min <= opt <= max")
        return self

    def profile(self, shape: list[int]) -> ShapeProfile:
        """The optimization profile of an input whose first axis is the batch and the rest ``shape``."""
        return ShapeProfile(min=[self.min, *shape], opt=[self.opt, *shape], max=[self.max, *shape])


class TensorRT(Document):
    """TensorRT engine build: who decides each layer's precision (``fp16``: TensorRT, which may run any layer in FP16;
    ``strongly_typed``: the graph's types, e.g. to keep layers in FP32; TensorRT 11 only has the second), the
    builder workspace and optimization level, the batch range of the dynamic batch axis (the only dynamic
    axis an engine takes), where else the engine may run, whether a timing cache is kept, whether a
    deployment precision other than the engine's fails the build, and how many auxiliary streams the
    engine may run layers on (0: every layer on the main stream; unset: TensorRT decides).
    """

    build_mode: BuildMode
    workspace_mb: Positive  # builder workspace
    optimization_level: int = Field(ge=0, le=5)  # TensorRT's builder optimization level
    batch: BatchRange
    hardware_compatibility: HardwareCompatibility
    timing_cache: bool  # keep the build's timing cache (and reuse the request's)
    strict_precision: bool  # true: Deployment.precision unlike the engine's precision fails the build
    max_aux_streams: Optional[int] = Field(default=None, ge=0)  # auxiliary streams; None: TensorRT's choice


PARAMS = {Method.TENSORRT: TensorRT}
