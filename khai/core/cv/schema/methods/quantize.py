# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``quantize`` method params: PTQ at a precision per layer, and QKD (shapes only; values: defaults.py
``methods.quantize``).

The rungs of the fit ladder (``vocab.FitAction``) are ``ptq`` params: ``fp16`` is ``{"precision": "fp16"}``, ``int8``
``{"precision": "int8"}`` and ``mixed_precision`` INT8 with ``layers`` that keep the sensitive ones in FP16.
"""

from typing import Optional

from pydantic import Field, model_validator

from khai.core.cv.schema.common import Document, Positive
from khai.core.cv.schema.export import LayerPrecision, check_algorithm_options, quantized_precision
from khai.core.cv.vocab import CalibrationAlgorithm, Method, Precision, QuantizedPrecision


class Ptq(Document):
    """Post-training quantization: ``precision`` for every layer, except those ``layers`` gives another one. The last
    entry of ``layers`` that matches a layer wins. For example, INT8 convolutions in an FP16 model, one of them kept in
    FP32::

        {"precision": "fp16", "layers": [{"match": ["/head/*"], "precision": "int8"},
                                         {"match": ["/head/out/Conv"], "precision": "fp32"}]}

    Patterns match module names for a checkpoint and ONNX node names for an export. INT8 and FP8 layers get quantizers
    (Q/DQ nodes), calibrated with ``algorithm`` on ``calibration_samples`` samples; a model has one of the two. As the
    ``precision``, they mean every layer ModelOpt quantizes, and the others run in FP16; in ``layers``, the ones it
    quantizes among the matches (of an export: convolutions and matrix products). FP32 and FP16 need no calibration.

    An export is calibrated with ``max`` or ``entropy`` and always has INT8 weights with a scale per channel. FP8 is
    calibrated with ``max``. The graphs' inputs and outputs keep their types.
    """

    precision: Precision = Precision.FP16
    layers: list[LayerPrecision] = []
    calibration_samples: Positive  # calibration samples used
    algorithm: CalibrationAlgorithm = CalibrationAlgorithm.MAX
    percentile: Optional[float] = Field(None, gt=0, le=100)  # algorithm percentile: e.g. 99.99
    alpha: Optional[float] = Field(None, ge=0, le=1)  # algorithm smoothquant: migration strength
    per_channel_weights: bool = True  # INT8 weights (a checkpoint's FP8 weights have one scale each)
    seed: Optional[int] = None

    @model_validator(mode="after")
    def _consistent(self) -> "Ptq":
        """The precisions can be produced together (``quantized_precision``) and the algorithm's options match it."""
        check_algorithm_options(self.algorithm, self.percentile, self.alpha)
        lowest = quantized_precision(self.precision, self.layers)
        if lowest == QuantizedPrecision.FP8 and self.algorithm != CalibrationAlgorithm.MAX:
            raise ValueError(f"FP8 is calibrated with max, not {self.algorithm}")
        return self


class Qkd(Document):
    """Quantization-aware distillation; for a teacher, its own FP version teaches it (self-QKD)."""


PARAMS = {
    Method.PTQ: Ptq,
    Method.QKD: Qkd,
}
