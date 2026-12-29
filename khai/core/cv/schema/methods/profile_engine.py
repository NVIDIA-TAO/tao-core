# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``profile_engine`` method params: how the GPU time of an engine's layers is taken (shapes only; values: defaults.py
``methods.profile_engine``).
"""

from khai.core.cv.schema.common import Count, Document, Positive
from khai.core.cv.vocab import Method


class Nsys(Document):
    """Tracing a TensorRT engine's kernels with Nsight Systems on the deploy worker's GPU: warm-up runs left out of the
    numbers, then the profiled runs, at ``batch``, on inputs of the engine's shapes and types.
    """

    warmup_runs: Count  # runs left out of the numbers
    profiled_runs: Positive  # runs averaged
    batch: Positive
    top_layers: Positive  # how many of the slowest layers the result lists; the profile document has every layer
    timeout_s: Positive  # the traced process, and then the trace's conversion, are each stopped after this many seconds


PARAMS = {Method.NSYS: Nsys}
