# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``verify`` method params: how labelled or generated data is checked before it enters training (shapes
only; values: defaults.py ``methods.verify``).
"""

from khai.core.cv.schema.common import Document
from khai.core.cv.vocab import Method


class VlmVerify(Document):
    """A VLM checks labels and generated samples under the task criteria (skeleton: no params yet)."""


PARAMS = {Method.VLM_VERIFY: VlmVerify}
