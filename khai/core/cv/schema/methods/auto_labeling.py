# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``auto_labeling`` method params: how the mined samples are labelled (shapes only; values:
defaults.py
``methods.auto_labeling``).
"""

from khai.core.cv.schema.common import Document, Fraction
from khai.core.cv.vocab import Method


class ModelPseudoLabel(Document):
    """Pseudo-labels from the current teacher's predictions, kept above a confidence."""

    min_confidence: Fraction  # labels below this confidence are dropped


PARAMS = {Method.MODEL_PSEUDO_LABEL: ModelPseudoLabel}
