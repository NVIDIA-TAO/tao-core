# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Injected telemetry boundary; never an authoritative execution-state store."""

from typing import Protocol, runtime_checkable

from khai.core.contracts.telemetry import TelemetryEvent


@runtime_checkable
class TelemetrySink(Protocol):
    """Accept diagnostics without blocking the calling execution loop.

    Concrete collectors own durability, flush/close and collection-health APIs.
    Implementations raise on refusal rather than silently discarding an event.
    Callers must not change operation results because diagnostic collection fails.
    """

    def emit(self, event: TelemetryEvent) -> None:
        """Enqueue a bounded, content-free event or report collection failure."""
        ...
