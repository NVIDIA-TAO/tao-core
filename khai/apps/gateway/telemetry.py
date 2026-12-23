# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scoped telemetry read/export pages and explicit deletion; never execution-state access."""

import asyncio
import json
from datetime import date, datetime, time, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from khai.core.contracts.scope import AccessScope
from khai.core.errors import CapabilityError, ProviderError, ValidationError

FILTERS = frozenset(
    {
        "component",
        "category",
        "event_name",
        "outcome",
        "source_id",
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


def date_range(start: str | None, end: str | None, zone: str = "UTC") -> tuple[str | None, str | None]:
    """Calendar dates include the entire end day; offset timestamps use an exclusive end.

    A timezone applies to calendar dates only. Offset-bearing timestamps are absolute. Building
    each midnight in the requested zone also handles 23/25-hour daylight-saving days.
    """
    try:
        if not isinstance(zone, str) or not zone:
            raise ValueError("timezone required")
        tz = ZoneInfo(zone)

        def boundary(value: str | None, upper: bool) -> str | None:
            if value is None:
                return None
            if len(value) == 10:
                day = date.fromisoformat(value)
                if upper:
                    day += timedelta(days=1)
                moment = datetime.combine(day, time.min, tzinfo=tz)
            else:
                moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
                if moment.tzinfo is None or moment.utcoffset() is None:
                    raise ValueError("offset required")
            return moment.astimezone(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")

        lower, upper = boundary(start, False), boundary(end, True)
        if lower is not None and upper is not None and lower >= upper:
            raise ValueError("empty range")
        return lower, upper
    except (ValueError, OverflowError, ZoneInfoNotFoundError):
        raise ValidationError(
            "invalid_telemetry_range",
            "Use valid ISO dates or offset timestamps, an IANA timezone, and an increasing range",
        ) from None


def parse_filters(value: str | None) -> dict[str, str]:
    """Allow exact-match metadata filters only, never SQL or arbitrary event payload search."""
    try:
        result = json.loads(value) if value else {}
    except (ValueError, TypeError):
        result = None
    if not isinstance(result, dict) or any(
        key not in FILTERS or not isinstance(item, str) or not item or len(item) > 512
        for key, item in result.items()
    ):
        raise ValidationError(
            "invalid_telemetry_filter",
            "Telemetry filters must be supported fields with nonempty string values",
        )
    return result


def install_routes(app: Any, store: Any, scope: AccessScope) -> None:
    """Attach endpoints bound to the application's configured scope, never a request-supplied scope."""
    from fastapi import Query, Request  # optional: apps

    def require_store() -> Any:
        if store is None:
            raise CapabilityError("telemetry_disabled", "Telemetry is disabled on this gateway")
        return store

    @app.get("/v1/telemetry/status")
    async def status() -> dict[str, Any]:
        current = require_store()
        try:
            await current.flush(timeout_seconds=2)
            report = await asyncio.wait_for(current.status(scope), timeout=3)
        except (ProviderError, TimeoutError):
            return {
                "api_version": 1,
                "persistence_available": False,
                "health": current.health(),
                "retention": "until_explicit_deletion",
                "event_count": None,
            }
        return {
            "api_version": 1,
            **report,
            "persistence_available": True,
            "retention": "until_explicit_deletion",
        }

    @app.get("/v1/telemetry/events")
    async def events(
        start: str | None = None,
        end: str | None = None,
        timezone: str = "UTC",
        filters: str | None = None,
        limit: int = Query(500, ge=1, le=1000),
        after: int = Query(0, ge=0),
        highwater: int | None = Query(None, ge=0),
    ) -> dict[str, Any]:
        current = require_store()
        lower, upper = date_range(start, end, timezone)
        selected = parse_filters(filters)
        if highwater is None:
            await current.flush()
            highwater = await current.snapshot(scope)
        page = await current.query(
            scope, start=lower, end=upper, filters=selected, limit=limit, after=after, highwater=highwater
        )
        return {
            "api_version": 1,
            **page.to_dict(),
            "range": {"start": lower, "end_exclusive": upper, "timezone": timezone},
        }

    @app.post("/v1/telemetry/delete")
    async def delete(request: Request) -> dict[str, Any]:
        current = require_store()
        try:
            body = await request.json()
        except ValueError:
            raise ValidationError("invalid_telemetry_delete", "Expected a JSON deletion request") from None
        allowed = {"start", "end", "timezone", "filters", "highwater", "confirm", "all"}
        if not isinstance(body, dict) or set(body) - allowed or body.get("confirm") is not True:
            raise ValidationError(
                "telemetry_confirmation_required", "Explicit telemetry deletion confirmation is required"
            )
        if type(body.get("highwater")) is not int or body["highwater"] < 0:
            raise ValidationError(
                "invalid_telemetry_delete", "Deletion requires the reviewed snapshot highwater"
            )
        if any(
            body.get(key) is not None and not isinstance(body[key], str)
            for key in ("start", "end", "timezone")
        ):
            raise ValidationError("invalid_telemetry_delete", "Date and timezone fields must be strings")
        lower, upper = date_range(body.get("start"), body.get("end"), body.get("timezone", "UTC"))
        selected = parse_filters(json.dumps(body.get("filters", {})))
        if lower is None and upper is None and not selected and body.get("all") is not True:
            raise ValidationError(
                "telemetry_selection_required", "Select dates/metadata or explicitly request all telemetry"
            )
        deleted = await current.delete(
            scope, start=lower, end=upper, filters=selected, highwater=body["highwater"]
        )
        return {"api_version": 1, "deleted": deleted, "highwater": body["highwater"]}
