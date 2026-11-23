# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Versioned, content-free diagnostic records, separate from execution state."""

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from math import isfinite
from typing import Any

from khai.core.contracts._wire import WireRecord
from khai.core.contracts.scope import AccessScope
from khai.core.errors import ValidationError

_NAME = re.compile(r"^[a-zA-Z][a-zA-Z0-9_.-]{0,127}$")
CORRELATION_FIELDS = frozenset(
    {
        "session_id",
        "request_id",
        "invocation_id",
        "plan_id",
        "project_id",
        "run_id",
        "job_id",
        "tool_call_id",
        "trace_id",
        "agent_id",
    }
)
# Only diagnostic labels are accepted. Payloads, prompts, paths, URLs, credentials,
# arguments, retrieved text and arbitrary exception messages have no field here.
SAFE_ATTRIBUTES = frozenset(
    {
        "agent_name",
        "agent_version",
        "task_name",
        "provider",
        "model",
        "effective_model",
        "reasoning_effort",
        "purpose",
        "finish_reason",
        "provider_finish_reason",
        "error_code",
        "retryable",
        "provider_code",
        "provider_type",
        "provider_parameter",
        "provider_outcome",
        "fallback_policy",
        "tool_name",
        "tool_version",
        "tool_effect",
        "failure_kind",
        "token_count_mode",
        "memory_status",
        "knowledge_status",
        "source_id",
        "source_version",
        "collection_id",
        "snapshot_id",
        "embedding_model",
        "embedding_version",
        "embedding_dimension",
        "parser",
        "chunker",
        "backend",
        "operation",
        "status",
        "stop_reason",
        "attempt",
        "gear",
        "metric_name",
        "metric_unit",
        "task_profile",
        "model_id",
        "checkpoint_id",
        "evidence_id",
        "cache_hit",
        "result_count",
        "target_id",
        "worker_id",
        "previous_state",
        "state",
        "container_id",
        "image_digest",
        "accounting_uncertain",
        "phase",
        "direction",
        "available",
        "unavailable_reason",
        "gpu_uuid",
        "gpu_name",
        "gpu_index",
        "device",
        "sample_kind",
        "measurement_source",
        "cpu_architecture",
        "os",
        "process_id",
        "collector",
        "mode",
        "format",
        "version",
        "partial",
        "truncated",
        "terminal",
        "cancelled",
        "cached",
        "operation_name",
        "operation_version",
        "schema_id",
        "recipe_id",
        "recipe_version",
        "split",
        "dataset_id",
        "dataset_version",
        "label",
        "unit",
        "reason",
        "queue",
        "result",
        "transfer_mode",
        "publication_status",
        "checksum_verified",
        "stop_requested",
        "fallback_reason",
        "effective_reasoning_effort",
        "role",
        "scope",
        "quality_source",
        "benchmark_case_id",
        "event_type",
        "step_id",
        "answered_by",
        "source_kind",
        "model_request_id",
        "allocation_known",
        "oom_killed",
        "exit_code_available",
        "budget_kind",
        "usage_complete",
        "window_id",
        "window_started_at",
        "window_ended_at",
        "percentile_method",
        "percentile_resolution_percent",
        "gpu_utilization_aggregation",
        "gpu_vram_aggregation",
        "disk_usage_scope",
        "monitoring_gap",
        "baseline_available",
        "gpu_topology_changed",
    }
)


def _finite_measurement(value: Any) -> bool:
    if type(value) is int:
        return -(1 << 63) <= value < (1 << 63)
    return type(value) is float and isfinite(value)


def utc_now() -> str:
    """Return an aware UTC timestamp with microsecond precision."""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def normalize_timestamp(value: str) -> str:
    """Accept aware ISO timestamps and normalize for stable chronological storage."""
    if not isinstance(value, str):
        raise ValidationError("invalid_telemetry_timestamp", "Telemetry timestamps must be aware ISO strings")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError("naive")
        return parsed.astimezone(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")
    except (ValueError, OverflowError) as error:
        raise ValidationError(
            "invalid_telemetry_timestamp", "Telemetry timestamps must be aware ISO strings"
        ) from error


def _label(value: str, field_name: str, *, maximum: int = 512) -> None:
    if not value or len(value) > maximum or any(ord(char) < 32 for char in value):
        raise ValidationError("invalid_telemetry_label", "Invalid diagnostic label", {"field": field_name})


@dataclass(frozen=True, kw_only=True)
class TelemetryEvent(WireRecord):
    """One observed fact; missing measurements stay null, never fabricated as zero."""

    event_id: str
    occurred_at: str
    scope: AccessScope
    source_id: str
    component: str
    category: str
    event_name: str
    outcome: str | None = None
    session_id: str | None = None
    request_id: str | None = None
    invocation_id: str | None = None
    plan_id: str | None = None
    project_id: str | None = None
    run_id: str | None = None
    job_id: str | None = None
    tool_call_id: str | None = None
    trace_id: str | None = None
    agent_id: str | None = None
    measurements: Mapping[str, Any] = field(default_factory=dict)
    attributes: Mapping[str, Any] = field(default_factory=dict)

    def _validate(self) -> None:
        for name in ("event_id", "source_id", *CORRELATION_FIELDS):
            value = getattr(self, name)
            if value is not None:
                _label(value, name)
        for name in ("component", "category", "event_name", "outcome"):
            value = getattr(self, name)
            if value is not None and not _NAME.fullmatch(value):
                raise ValidationError("invalid_telemetry_name", "Invalid diagnostic name", {"field": name})
        object.__setattr__(self, "occurred_at", normalize_timestamp(self.occurred_at))
        if len(self.measurements) > 128 or len(self.attributes) > 64:
            raise ValidationError("oversized_telemetry_event", "Too many diagnostic fields")
        for name, value in self.measurements.items():
            if not _NAME.fullmatch(name) or (value is not None and not _finite_measurement(value)):
                raise ValidationError(
                    "invalid_telemetry_measurement", "Measurements must be finite numbers or null"
                )
        for name, value in self.attributes.items():
            if name not in SAFE_ATTRIBUTES:
                raise ValidationError(
                    "unsafe_telemetry_attribute",
                    "Attribute is not an approved diagnostic label",
                    {"field": name},
                )
            if type(value) not in (str, int, float, bool, type(None)):
                raise ValidationError("invalid_telemetry_attribute", "Diagnostic attributes must be scalar")
            if isinstance(value, str) and (len(value) > 512 or any(ord(char) < 32 for char in value)):
                raise ValidationError(
                    "invalid_telemetry_attribute", "Diagnostic labels must be short single-line values"
                )


@dataclass(frozen=True, kw_only=True)
class TelemetryRecord(WireRecord):
    """A locally committed record, including collector receipt time and cursor."""

    sequence: int
    recorded_at: str
    event: TelemetryEvent

    def _validate(self) -> None:
        if self.sequence < 1:
            raise ValidationError("invalid_telemetry_cursor", "Sequence must be positive")
        object.__setattr__(self, "recorded_at", normalize_timestamp(self.recorded_at))


@dataclass(frozen=True, kw_only=True)
class TelemetryPage(WireRecord):
    """A stable upper-bounded page; insertion order is independent of event time."""

    records: tuple[TelemetryRecord, ...]
    highwater: int
    next_cursor: int | None = None

    def _validate(self) -> None:
        if self.highwater < 0 or (self.next_cursor is not None and self.next_cursor < 1):
            raise ValidationError("invalid_telemetry_cursor", "Invalid page cursor")
