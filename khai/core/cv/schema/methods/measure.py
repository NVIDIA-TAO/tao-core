# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``measure`` method params: how latency and memory are measured on the deployment target (shapes only;
values: defaults.py ``methods.measure``).
"""

from khai.core.cv.schema.common import Document, Positive
from khai.core.cv.vocab import Method


class LocalGpu(Document):
    """Timing on the operation container's GPU: untimed warm-up runs, then the average of the timed runs."""

    warmup_runs: Positive  # untimed runs first
    timed_runs: Positive  # runs averaged


PARAMS = {Method.LOCAL_GPU: LocalGpu}
