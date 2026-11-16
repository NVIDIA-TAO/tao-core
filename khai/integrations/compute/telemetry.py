# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Content-free instrumentation for compute calls and durable worker state changes."""

import asyncio
import time
from datetime import datetime
from functools import wraps
from typing import Any

from khai.core.contracts.compute_projects import ProjectKey, ProjectSnapshot
from khai.core.contracts.jobs import JobKey, JobSnapshot
from khai.core.errors import KhaiError
from khai.core.telemetry import TelemetryRecorder


def identities(value: Any) -> dict[str, str]:
    """Extract only typed execution identities, never user arguments or payloads."""
    key = getattr(value, "key", value)
    if isinstance(key, ProjectKey):
        return {"plan_id": key.plan_id, "project_id": key.project_id}
    if isinstance(key, JobKey):
        execution = key.execution
        return {
            name: getattr(execution, name)
            for name in ("plan_id", "project_id", "run_id", "job_id")
            if getattr(execution, name) is not None
        }
    return {}


def observed(event_name: str, *, component: str):
    """Observe an async call without changing results, exceptions or cancellation."""

    def decorate(operation):
        @wraps(operation)
        async def call(self, *args, **kwargs):
            recorder = getattr(self, "telemetry", None)
            if recorder is None:
                return await operation(self, *args, **kwargs)
            reference = args[0] if args else next(iter(kwargs.values()), None)
            ids = identities(reference)
            started = time.monotonic()
            recorder.record(event_name + ".started", component=component, category="compute", **ids)
            outcome, error_code = "completed", None
            attributes = {}
            try:
                result = await operation(self, *args, **kwargs)
                if result is False:
                    outcome = "not_completed"
                if isinstance(result, (ProjectSnapshot, JobSnapshot)):
                    attributes.update(state=result.state.value, terminal=result.state.terminal)
                return result
            except asyncio.CancelledError:
                outcome = "cancelled"
                raise
            except Exception as error:
                outcome = "error"
                error_code = error.code if isinstance(error, KhaiError) else "unexpected_error"
                raise
            finally:
                recorder.record(
                    event_name + ".completed",
                    component=component,
                    category="compute",
                    outcome=outcome,
                    measurements={"duration_ms": (time.monotonic() - started) * 1000},
                    attributes={**attributes, **({"error_code": error_code} if error_code else {})},
                    **ids,
                )

        return call

    return decorate


def project_state(recorder: TelemetryRecorder | None, snapshot: ProjectSnapshot, previous) -> None:
    """Emit only after the authoritative Project snapshot was committed."""
    if recorder is None:
        return
    recorder.record(
        "compute.project.snapshot",
        event_id=f"project:{snapshot.handle.request_digest}:{snapshot.version}",
        occurred_at=snapshot.updated_at,
        component="execution_worker",
        category="compute",
        outcome=snapshot.state.value,
        measurements={
            "gpu_execution_seconds": snapshot.execution_seconds,
            "observed_project_age_seconds": _age(snapshot.created_at, snapshot.updated_at),
            "state_version": snapshot.version,
        },
        attributes={
            "target_id": snapshot.handle.key.target_id,
            "state": snapshot.state.value,
            "stop_reason": snapshot.stop_reason,
            "error_code": snapshot.error.code if snapshot.error else None,
            "accounting_uncertain": snapshot.accounting_uncertain,
        },
        **identities(snapshot.handle),
    )


def job_state(recorder: TelemetryRecorder | None, snapshot: JobSnapshot, previous) -> None:
    """Emit a committed Job transition; UNKNOWN is never a successful outcome."""
    if recorder is None:
        return
    recorder.record(
        "compute.job.snapshot",
        event_id=f"job:{snapshot.handle.request_digest}:{snapshot.version}",
        occurred_at=snapshot.updated_at,
        component="execution_worker",
        category="compute",
        outcome=snapshot.state.value,
        measurements={
            "state_version": snapshot.version,
            "exit_code": snapshot.exit_code,
            "observed_job_age_seconds": _age(snapshot.created_at, snapshot.updated_at),
        },
        attributes={
            "target_id": snapshot.handle.key.target_id,
            "state": snapshot.state.value,
            "error_code": snapshot.error.code if snapshot.error else None,
        },
        **identities(snapshot.handle),
    )


def project_profile(recorder: TelemetryRecorder | None, entry) -> None:
    """Record declared allocation and budget, keeping unknown GPU counts unavailable."""
    if recorder is None or entry.spec is None:
        return
    profile = entry.spec.container
    devices = profile.resources.gpu_devices
    count = None if devices == ("all",) else len(devices)
    recorder.record(
        "compute.project.profile",
        component="execution_worker",
        category="compute",
        event_id=f"project-profile:{entry.handle.request_digest}",
        occurred_at=entry.snapshot.created_at,
        measurements={
            "requested_gpu_count": count,
            "cpu_limit_millis": profile.resources.cpu_millis,
            "memory_limit_bytes": profile.resources.memory_bytes,
            "execution_budget_seconds": entry.spec.execution_budget_seconds,
        },
        attributes={
            "target_id": entry.handle.key.target_id,
            "image_digest": profile.image.rsplit("@", 1)[-1],
            "allocation_known": count is not None,
            "budget_kind": "elapsed_gpu_job_seconds",
        },
        **identities(entry.handle),
    )


def _age(start: str, end: str) -> float | None:
    """Same-worker wall-clock age, separate from monotonic operation latency."""
    difference = (
        datetime.fromisoformat(end.replace("Z", "+00:00"))
        - datetime.fromisoformat(start.replace("Z", "+00:00"))
    ).total_seconds()
    return difference if difference >= 0 else None
