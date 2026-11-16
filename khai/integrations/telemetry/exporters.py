# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stable record flattening for JSONL and CSV diagnostic delivery."""

import json

from khai.core.contracts.telemetry import TelemetryRecord


def flatten_record(record: TelemetryRecord) -> dict[str, object]:
    """Keep variable metric/label sets as JSON columns without discarding fields."""
    event = record.event.to_dict()
    scope = event.pop("scope")
    event["user_id"] = scope["user_id"]
    event["workspace_id"] = scope["workspace_id"]
    event["sequence"] = record.sequence
    event["recorded_at"] = record.recorded_at
    for field in ("measurements", "attributes"):
        event[field] = json.dumps(event[field], sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return event
