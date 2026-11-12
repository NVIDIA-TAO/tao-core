# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``compile`` method params: how the deployment engine is built (shapes only; values:
defaults.py
``methods.compile``).
"""

from khai.core.cv.schema.common import Document, Positive
from khai.core.cv.vocab import Method


class TensorRT(Document):
    """TensorRT engine build."""

    workspace_mb: Positive  # builder workspace


PARAMS = {Method.TENSORRT: TensorRT}
