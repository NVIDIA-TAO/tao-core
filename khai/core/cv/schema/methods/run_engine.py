# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``run_engine`` method params: how deployment engines are run on given input tensors (shapes only; values:
defaults.py ``methods.run_engine``).
"""

from pydantic import Field

from khai.core.cv.schema.common import Document
from khai.core.cv.vocab import Method


class TensorRT(Document):
    """Running a TensorRT engine on the deploy worker's GPU: untimed warm-up runs on the first sample, then
    each sample once, its outputs kept as they come out.
    """

    warmup_runs: int = Field(ge=0)  # runs on the first sample before any output is kept


PARAMS = {Method.TENSORRT: TensorRT}
