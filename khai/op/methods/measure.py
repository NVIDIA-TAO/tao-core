# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The measure interface every measure method implements."""
from collections.abc import Mapping
from typing import Any

from khai.core.cv.vocab import Module
from khai.op.registry import Method


class MeasureMethod(Method):
    """(engine or checkpoint, deployment target) → latency and memory."""

    module = Module.MEASURE

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """The latency and memory for ``request``; every measure method implements it."""
        raise NotImplementedError
