# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Durable, acknowledged worker telemetry over the existing registered connection.

Delivery does not execute operations. Stable event IDs deduplicate reconnects; the
worker cursor advances only after a durable host acknowledgement. Local records
are retained after delivery, until an explicit deletion.
"""

import asyncio
import hashlib
import json
import logging
from typing import TYPE_CHECKING

from khai.core.contracts.telemetry import TelemetryEvent
from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.errors import CapabilityError, KhaiError, ProviderError, ValidationError

if TYPE_CHECKING:
    pass

LOGGER = logging.getLogger(__name__)
METHOD = "worker.telemetry"
BATCH_LIMIT = 32
MAX_BATCH_BYTES = 512 * 1024


def delivery_consumer(host: str, port: int, worker_id: str) -> str:
    """A bounded cursor key for one configured host and worker identity."""
    identity = json.dumps([host, port, worker_id], separators=(",", ":"))
    return "worker-host:" + hashlib.sha256(identity.encode()).hexdigest()


async def accept_batch(store, registration: WorkerRegistration, params: object) -> dict:
    """Validate ownership, commit the batch, then return its exact acknowledged IDs."""
    if store is None:
        raise CapabilityError("telemetry_unsupported", "Host telemetry is not configured")
    if type(params) is not dict or set(params) != {"events"}:
        raise ValidationError("invalid_telemetry_batch", "Expected an event batch")
    payloads = params["events"]
    if type(payloads) is not list or not 1 <= len(payloads) <= BATCH_LIMIT:
        raise ValidationError("invalid_telemetry_batch", "Telemetry batch exceeds its bounds")
    if len(json.dumps(params, ensure_ascii=False, separators=(",", ":")).encode()) > MAX_BATCH_BYTES:
        raise ValidationError("invalid_telemetry_batch", "Telemetry batch exceeds its byte limit")
    events = tuple(TelemetryEvent.from_dict(item) for item in payloads)
    for event in events:
        if event.scope != registration.scope or event.source_id != registration.worker_id:
            raise ValidationError("telemetry_binding_mismatch", "Event belongs to another worker")
        target = event.attributes.get("target_id")
        if target is not None and target != registration.target_id:
            raise ValidationError("telemetry_binding_mismatch", "Event belongs to another target")
    ids = [event.event_id for event in events]
    if len(set(ids)) != len(ids):
        raise ValidationError("invalid_telemetry_batch", "A batch contains duplicate event IDs")
    await store.append(events)
    return {"event_ids": ids}


async def relay(
    store, registration: WorkerRegistration, consumer: str, exchange, *, retry_seconds: float = 1.0
) -> None:
    """Send retained events in sequence while the connection lives; never replay commands."""
    last_reported = None
    while True:
        try:
            await store.flush()
            after = await store.get_cursor(consumer, registration.scope)
            page = await store.query(
                registration.scope,
                after=after,
                limit=BATCH_LIMIT,
                filters={"source_id": registration.worker_id},
            )
            records = []
            payloads = []
            for record in page.records:
                candidate = payloads + [record.event.to_dict()]
                size = len(
                    json.dumps({"events": candidate}, ensure_ascii=False, separators=(",", ":")).encode()
                )
                if size > MAX_BATCH_BYTES:
                    break
                records.append(record)
                payloads = candidate
            if not records:
                if page.records:
                    raise ProviderError("telemetry_event_too_large", "Retained event exceeds transport limit")
                await asyncio.sleep(retry_seconds)
                continue
            result = await exchange({"events": payloads})
            ids = [record.event.event_id for record in records]
            if type(result) is not dict or set(result) != {"event_ids"} or result["event_ids"] != ids:
                raise ValidationError("telemetry_ack_mismatch", "Host did not acknowledge this batch")
            await store.set_cursor(consumer, registration.scope, records[-1].sequence)
            last_reported = None
        except (KhaiError, OSError, ConnectionError, TimeoutError) as error:
            code = error.code if isinstance(error, KhaiError) else "telemetry_delivery_unavailable"
            if code != last_reported:
                # The exception itself, not only its code.
                LOGGER.warning("Worker telemetry retained for retry (error=%s: %r)", code, error)
                last_reported = code
            await asyncio.sleep(retry_seconds)
