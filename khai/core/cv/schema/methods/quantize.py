# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``quantize`` method params: the fit ladder's precision rungs, PTQ, mixed precision and QKD (shapes only;
values: defaults.py ``methods.quantize``).

Module-name patterns (``exclude``, ``keep_fp16``) are ``fnmatch`` patterns over the model's module names (e.g.
``text_model.*``, ``*layer_norm*``); a pack adds the modules its model never quantizes (``Hook`` of the
quantize methods), and the result reports every pattern applied.
"""

from typing import Optional

from pydantic import Field, model_validator

from khai.core.cv.schema.common import Document, Positive, Text
from khai.core.cv.schema.export import check_algorithm_options
from khai.core.cv.vocab import CalibrationAlgorithm, Method


class PtqInt8(Document):
    """Post-training INT8 quantization (ModelOpt fake quantization, exported as Q/DQ), calibrated on the
    calibration role with ``algorithm``; ``exclude`` keeps matching modules unquantized.
    """

    calibration_samples: Positive  # calibration samples used
    algorithm: CalibrationAlgorithm = CalibrationAlgorithm.MAX
    percentile: Optional[float] = Field(None, gt=0, le=100)  # algorithm percentile: e.g. 99.99
    alpha: Optional[float] = Field(None, ge=0, le=1)  # algorithm smoothquant: migration strength
    exclude: list[Text] = []
    per_channel_weights: bool = True
    seed: Optional[int] = None

    @model_validator(mode="after")
    def _algorithm_options(self) -> "PtqInt8":
        """The algorithm's options match it (``check_algorithm_options``)."""
        check_algorithm_options(self.algorithm, self.percentile, self.alpha)
        return self


class PtqFp16(Document):
    """Cast to FP16 (the safest rung of the fit ladder); ``keep_fp32`` keeps matching modules in FP32 (e.g.
    normalization layers).
    """

    keep_fp32: list[Text] = []


class MixedPrecision(PtqInt8):
    """INT8 with some layers in FP16: ``keep_fp16`` names them (e.g. the ``next_fit_action`` answer) and wins;
    without it the method keeps the ``sensitive_layers`` layers whose quantization costs most accuracy on the
    calibration samples.
    """

    keep_fp16: list[Text] = []
    sensitive_layers: Optional[Positive] = None

    @model_validator(mode="after")
    def _layers_to_keep(self) -> "MixedPrecision":
        """It names the layers to keep or how many sensitive ones to find."""
        if not self.keep_fp16 and self.sensitive_layers is None:
            raise ValueError("give keep_fp16 or sensitive_layers")
        return self


class Qkd(Document):
    """Quantization-aware distillation; for a teacher, its own FP version teaches it (self-QKD)."""


PARAMS = {
    Method.PTQ_FP16: PtqFp16,
    Method.PTQ_INT8: PtqInt8,
    Method.MIXED_PRECISION: MixedPrecision,
    Method.QKD: Qkd,
}
