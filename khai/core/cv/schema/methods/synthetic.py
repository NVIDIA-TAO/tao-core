# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``synthetic`` method params: how new samples are generated (shapes only; values:
defaults.py
``methods.synthetic``).
"""

from khai.core.cv.schema.common import Document, Positive
from khai.core.cv.vocab import Method


class CopyPaste(Document):
    """Paste object instances onto new backgrounds."""

    objects_per_image: Positive  # instances pasted per generated image


PARAMS = {Method.COPY_PASTE: CopyPaste}
