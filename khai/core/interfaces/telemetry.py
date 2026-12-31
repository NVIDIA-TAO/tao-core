# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Injected telemetry boundary; never an authoritative execution-state store."""

from collections.abc import Mapping
from typing import Protocol, runtime_checkable

from khai.core.contracts.scope import AccessScope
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


@runtime_checkable
class ModelUsageReader(Protocol):
    """A collector that can total the planning-model calls recorded for one plan."""

    def model_usage(
        self, scope: AccessScope, plan_id: str, *, since: float | None = None, until: float | None = None
    ) -> Mapping[str, int]:
        """``calls``, ``input_tokens`` and ``output_tokens`` of the ``llm.call`` events tagged with
        ``plan_id``; with ``since`` or ``until`` (seconds since the epoch), only those that occurred from
        ``since`` and before ``until``, such as within one round. Blocking: call it off the event loop."""
        ...
