# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``profile_kernels`` method params: which hardware counters are read and how they are judged (shapes only; values:
defaults.py ``methods.profile_kernels``).
"""

from typing import Annotated

from pydantic import Field, model_validator

from khai.core.cv.schema.common import Document, Positive
from khai.core.cv.vocab import Method

Percent = Annotated[int, Field(ge=0, le=100)]


class Ncu(Document):
    """Reading the hardware counters of an engine's kernels with Nsight Compute on the deploy worker's GPU, at
    ``batch``, on inputs of the engine's shapes and types. A kernel is bound by compute, by memory or by both where
    its throughput is at least ``busy_percent`` of the GPU's peak; by latency when neither is above ``idle_percent``.
    """

    sections: list[Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_]*$")]] = Field(min_length=1)  # ncu's names
    batch: Positive
    busy_percent: Percent
    idle_percent: Percent
    timeout_s: Positive  # each profiler, and each reading of its report, is stopped after this many seconds

    @model_validator(mode="after")
    def _ordered(self) -> "Ncu":
        """Idle is below busy."""
        if self.idle_percent >= self.busy_percent:
            raise ValueError("idle_percent is below busy_percent")
        return self


PARAMS = {Method.NCU: Ncu}
