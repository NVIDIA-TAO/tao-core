# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The pieces the op tasks, job components and datasets share: where and how a task scores
(``ScoringContext``) and the typed failure a pack raises for an ability it does not implement
(``UnsupportedOperation``). A leaf module — everything above it may import it without a cycle.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from khai.op.resolved import NO_VALUES, Resolved


@dataclass(frozen=True)
class ScoringContext:
    """Where and how a task scores: the image root that raster paths are relative to, the scoring options (``None``:
    the task profile's defaults) and the Job's decision values (``resolved``: e.g. the COCO protocol).
    """

    root: str | Path | None = None
    options: Mapping[str, Any] | None = None
    resolved: Resolved = NO_VALUES


class UnsupportedOperation(ValueError):
    """A pack (or one of its components) does not implement the requested ability."""
