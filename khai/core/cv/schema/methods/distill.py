# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``distill`` method params: teacher-to-student knowledge distillation (shapes only; values:
defaults.py
``methods.distill``).
"""

from khai.core.cv.schema.common import Document, Fraction, PositiveFloat
from khai.core.cv.vocab import Method


class LogitKD(Document):
    """Temperature-scaled KL to the teacher's outputs plus the task loss."""

    temperature: PositiveFloat  # softmax temperature
    kd_weight: Fraction  # weight of the KD term; 0 = ground-truth-only diagnostic run


PARAMS = {Method.LOGIT_KD: LogitKD}
