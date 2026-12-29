# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``quantize`` method params: the fit ladder's precision rungs, PTQ, mixed precision and QKD (shapes only;
values: defaults.py ``methods.quantize``).

Name patterns (``include``, ``exclude``, ``keep_fp16``, ``keep_fp32``) are ``fnmatch`` patterns. For a checkpoint they
match module names (e.g. ``text_model.*``, ``*layer_norm*``), and a pack adds the modules its model never quantizes
(``Hook`` of the quantize methods); for an export they match ONNX node names (e.g. ``/cost_agg/*/Conv``). The result
reports every pattern applied.
"""

from typing import Literal, Optional

from pydantic import Field, model_validator

from khai.core.cv.schema.common import Document, Positive, Text
from khai.core.cv.schema.export import check_algorithm_options
from khai.core.cv.vocab import CalibrationAlgorithm, Method, Precision


class PtqInt8(Document):
    """Post-training INT8 quantization with ModelOpt (fake quantization of a checkpoint, exported as Q/DQ; Q/DQ nodes
    in the graphs of an export), calibrated with ``algorithm``.

    Which layers: ``include`` quantizes only the matching ones, ``exclude`` keeps matching ones unquantized and wins.
    What the other layers run at in the ONNX graphs: ``other_precision``, except ``keep_fp32``, which stay in FP32 (an
    export's only). The graphs' inputs and outputs keep their types.

    An export takes the ``max`` and ``entropy`` algorithms and always has per-channel weights.
    """

    calibration_samples: Positive  # calibration samples used
    algorithm: CalibrationAlgorithm = CalibrationAlgorithm.MAX
    percentile: Optional[float] = Field(None, gt=0, le=100)  # algorithm percentile: e.g. 99.99
    alpha: Optional[float] = Field(None, ge=0, le=1)  # algorithm smoothquant: migration strength
    include: list[Text] = []  # empty: every layer the method quantizes
    exclude: list[Text] = []
    per_channel_weights: bool = True
    other_precision: Literal[Precision.FP16, Precision.FP32] = Precision.FP16
    keep_fp32: list[Text] = []
    seed: Optional[int] = None

    @model_validator(mode="after")
    def _algorithm_options(self) -> "PtqInt8":
        """The algorithm's options match it (``check_algorithm_options``)."""
        check_algorithm_options(self.algorithm, self.percentile, self.alpha)
        return self


class PtqFp16(Document):
    """Cast to FP16 (the safest rung of the fit ladder); ``keep_fp32`` keeps matching layers in FP32 (e.g.
    normalization layers). An export may have INT8 layers already: they stay INT8 and the others are cast.
    """

    keep_fp32: list[Text] = []


class MixedPrecision(PtqInt8):
    """INT8 with some layers in FP16: ``keep_fp16`` names them (e.g. the ``next_fit_action`` answer) and wins (they
    run at ``other_precision``, FP16 by default);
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
