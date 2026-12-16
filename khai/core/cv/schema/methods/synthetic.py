# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``synthetic`` method params: how new samples are generated (shapes only; values:
defaults.py
``methods.synthetic``).
"""

from khai.core.cv.schema.common import Document, Positive, Text
from khai.core.cv.vocab import Method


class CopyPaste(Document):
    """Paste object instances onto new backgrounds."""

    objects_per_image: Positive  # instances pasted per generated image


class ZImageT2IV2(Document):
    """Quota-targeted PAS pedestrians from a text-to-image endpoint, cropped, degraded and kept when the
    verifier confirms them (the data stack's ``pas-sdg`` run)."""

    domain_config: Text  # the domain config: a path in the data package
    milestone: Positive  # accepted images the run stops at (the quota plan's milestone)
    count: Positive  # images asked for each target of the quota plan (at most the milestone)
    smoke: bool  # true: a short live run (the domain config's smoke_pilot_n candidates), not the milestone
    exclude: list[Text]  # targets left out of the quota plan (for example ones that need a follow-up vLLM)


PARAMS = {Method.COPY_PASTE: CopyPaste, Method.ZIMAGE_T2I_V2: ZImageT2IV2}
