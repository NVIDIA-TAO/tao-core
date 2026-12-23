# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Injected telemetry boundary; never an authoritative execution-state store."""

from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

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

    def model_usage(self, scope: AccessScope, plan_id: str) -> Mapping[str, Any]:
        """``calls``, ``input_tokens``, ``output_tokens``, ``cached_tokens`` and
        ``reasoning_tokens`` of the ``llm.call`` events tagged with ``plan_id``, plus the same
        totals ``by_agent``. Blocking: call it off the event loop."""
        ...
