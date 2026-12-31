# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the harness needs to know about a plan, whatever KHAI version ran it."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Plan:
    """A plan's state. ``ended``: it will not run on by itself. ``failure``: why it ended badly. ``infra``: the
    error code, when a machine or provider failure ended it."""

    plan_id: str
    status: str
    ended: bool
    failure: str | None = None
    infra: str | None = None


@dataclass(frozen=True)
class Delivery:
    """What KHAI delivered and says about it. ``checkpoint`` is None when it delivered no new model file.
    ``proxy``: the metric, start, end and target KHAI reports on the proxy set, which it also picks its model by."""

    checkpoint: Path | None = None
    checkpoint_sha256: str | None = None
    target_met: bool | None = None
    proxy: dict[str, Any] | None = None
    gpu_hours: float | None = None
    stop_case: str | None = None
    schema_version: str | None = None
