# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``quantize`` method params: the fit ladder's precision rungs, PTQ, mixed precision and QKD (shapes only;
values: defaults.py ``methods.quantize``).
"""

from khai.core.cv.schema.common import Document, Positive
from khai.core.cv.vocab import Method


class PtqInt8(Document):
    """Post-training INT8 quantization calibrated on the proxy role."""

    calibration_samples: Positive  # proxy samples used for calibration


class PtqFp16(Document):
    """Cast to FP16 (the first rung of the fit ladder)."""


class MixedPrecision(Document):
    """INT8 with the layers the ``next_fit_action`` answer keeps in FP16 (``keep_fp16``), within the latency
    slack.
    """


class Qkd(Document):
    """Quantization-aware distillation; for a teacher, its own FP version teaches it (self-QKD)."""


PARAMS = {
    Method.PTQ_FP16: PtqFp16,
    Method.PTQ_INT8: PtqInt8,
    Method.MIXED_PRECISION: MixedPrecision,
    Method.QKD: Qkd,
}
