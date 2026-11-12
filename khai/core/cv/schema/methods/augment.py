# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``augment`` method params: generative augmentations chosen from root-cause findings (shapes only; values:
defaults.py ``methods.augment``).
"""

from khai.core.cv.schema.common import Document
from khai.core.cv.vocab import Method


class GuidedAugment(Document):
    """Generative augmentations chosen from validated root-cause findings (skeleton: no params yet)."""


PARAMS = {Method.GUIDED_AUGMENT: GuidedAugment}
