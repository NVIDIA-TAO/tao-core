# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``build_plugin`` method params: how custom layers' source files are built into a plugin library (shapes only;
values: defaults.py ``methods.build_plugin``).
"""

from typing import Literal

from pydantic import Field

from khai.core.cv.schema.common import Document, Positive
from khai.core.cv.vocab import Method


class Nvcc(Document):
    """Building a TensorRT plugin library with nvcc for the GPU of the deploy worker, against that worker's own
    TensorRT. There is no field for other compiler flags: a variant of the code is a macro (the request's
    ``defines``).
    """

    cxx_standard: Literal["c++17", "c++20"]
    optimization_level: int = Field(ge=0, le=3)  # of the host code (-O); nvcc optimizes the GPU code by itself
    timeout_s: Positive  # the compiler is stopped after this many seconds


PARAMS = {Method.NVCC: Nvcc}
