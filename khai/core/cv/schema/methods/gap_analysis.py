# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``gap_analysis`` method params: how failures and ranked failure groups are found in saved predictions
(shapes only; values: defaults.py ``methods.gap_analysis``).
"""

from pydantic import Field

from khai.core.cv.schema.common import Document, Positive
from khai.core.cv.vocab import Method


class TaskMetrics(Document):
    """Failure kinds and slices from the task's metrics and gap analyzer."""

    minimum_support: Positive  # smallest failure group reported (samples)
    hardness_threshold: float = Field(ge=0)  # a sample is bad when its hardness exceeds this


PARAMS = {Method.TASK_METRICS: TaskMetrics}
