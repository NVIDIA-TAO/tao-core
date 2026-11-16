# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Worker activity-window aggregates with one durable, retryable summary.

Samples stay in bounded in-memory histograms and an atomic local checkpoint, never
in the telemetry database. Host/device values include other workloads and are not
exclusive Project consumption. Recovery preserves aggregates and marks a gap.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import tempfile
import threading
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from math import isfinite
from pathlib import Path
from typing import Any
from uuid import uuid4

from khai.core.contracts.telemetry import TelemetryEvent, normalize_timestamp, utc_now
from khai.core.telemetry import TelemetryRecorder
from khai.integrations.telemetry.resources import ResourceSample, ResourceSampler

_LOG = logging.getLogger(__name__)
_SCHEMA = 1
_MAX_STATE_BYTES = 1024 * 1024
_MAX_PENDING = 32
_MAX_ACTIVE = 4096
_IO_TIMEOUT = 2
_PROBE_TIMEOUT = 3


def _daemon_call(function: Callable[..., Any], *args: Any) -> asyncio.Future[Any]:
    """Keep an uninterruptible OS call out of asyncio's shutdown-joined executor."""
    loop = asyncio.get_running_loop()
    future = loop.create_future()

    def complete(value: Any, error: Exception | None) -> None:
        if future.done():
            return
        if error is None:
            future.set_result(value)
        else:
            future.set_exception(error)

    def run() -> None:
        value, error = None, None
        try:
            value = function(*args)
        except Exception as caught:
            error = caught
        try:
            loop.call_soon_threadsafe(complete, value, error)
        except RuntimeError:
            pass  # The owning loop closed while an OS call was outstanding.

    # Observe late failures even after close; awaiting the Future still raises normally.
    future.add_done_callback(lambda done: None if done.cancelled() else done.exception())
    threading.Thread(target=run, name="khai-resource-probe-io", daemon=True).start()
    return future


def _number(value: Any, *, maximum: float | None = None) -> float | int | None:
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        return None
    return value if maximum is None or value <= maximum else None


@dataclass
class _Distribution:
    bins: list[int] = field(default_factory=lambda: [0] * 1001)
    count: int = 0
    peak: float | None = None

    def add(self, value: Any) -> bool:
        value = _number(value, maximum=100)
        if value is None:
            return False
        self.bins[round(value * 10)] += 1
        self.count += 1
        self.peak = value if self.peak is None else max(self.peak, value)
        return True

    def median(self) -> float | None:
        if not self.count:
            return None
        lower, upper = (self.count - 1) // 2, self.count // 2
        seen = 0
        middle = []
        for index, count in enumerate(self.bins):
            if seen <= lower < seen + count:
                middle.append(index / 10)
            if seen <= upper < seen + count:
                middle.append(index / 10)
            seen += count
        return sum(middle) / 2

    @classmethod
    def restore(cls, value: dict[str, Any]) -> _Distribution:
        result = cls(**value)
        if (
            len(result.bins) != 1001
            or any(type(count) is not int or count < 0 for count in result.bins)
            or type(result.count) is not int
            or result.count != sum(result.bins)
            or (result.peak is not None and _number(result.peak, maximum=100) is None)
        ):
            raise ValueError("Invalid resource histogram")
        return result


@dataclass
class _Window:
    window_id: str
    started_at: str
    active: set[str] = field(default_factory=set)
    cpu: _Distribution = field(default_factory=_Distribution)
    gpu: _Distribution = field(default_factory=_Distribution)
    project_count: int = 0
    max_active: int = 0
    samples: int = 0
    failed_samples: int = 0
    ram_min: float | None = None
    vram_peak: float | None = None
    vram_idle: float | None = None
    gpu_ids: list[str] | None = None
    topology_changed: bool = False
    disk_before: int | None = None
    disk_after: int | None = None
    disk_peak: int | None = None
    disk_total: int | None = None
    disk_device: int | None = None
    baseline_available: bool = False
    partial: bool = False
    gaps: int = 0
    reasons: list[str] = field(default_factory=list)
    host_source: str = "native_os"

    def problem(self, reason: str) -> None:
        self.partial = True
        if reason not in self.reasons and len(self.reasons) < 16:
            self.reasons.append(reason)

    def serialize(self) -> dict[str, Any]:
        value = asdict(self)
        value["active"] = sorted(self.active)
        return value

    @classmethod
    def restore(cls, value: dict[str, Any]) -> _Window:
        value = dict(value)
        active = value.pop("active")
        if not isinstance(active, list) or len(active) > _MAX_ACTIVE:
            raise ValueError("Invalid active resource projects")
        if any(not isinstance(item, str) or not item or len(item) > 512 for item in active):
            raise ValueError("Invalid resource project identity")
        value["cpu"] = _Distribution.restore(value["cpu"])
        value["gpu"] = _Distribution.restore(value["gpu"])
        result = cls(active=set(active), **value)
        if not isinstance(result.window_id, str) or not result.window_id or len(result.window_id) > 128:
            raise ValueError("Invalid resource window identity")
        result.started_at = normalize_timestamp(result.started_at)
        if (
            not isinstance(result.reasons, list)
            or len(result.reasons) > 16
            or any(not isinstance(reason, str) or len(reason) > 128 for reason in result.reasons)
        ):
            raise ValueError("Invalid resource checkpoint reasons")
        for count in (
            result.project_count,
            result.max_active,
            result.samples,
            result.failed_samples,
            result.gaps,
        ):
            if type(count) is not int or count < 0:
                raise ValueError("Invalid resource checkpoint counts")
        for name in (
            "ram_min",
            "vram_peak",
            "vram_idle",
            "disk_before",
            "disk_after",
            "disk_peak",
            "disk_total",
        ):
            number = getattr(result, name)
            if number is not None and _number(number, maximum=(1 << 63) - 1) is None:
                raise ValueError("Invalid resource checkpoint measurement")
        for flag in (result.baseline_available, result.partial, result.topology_changed):
            if type(flag) is not bool:
                raise ValueError("Invalid resource checkpoint flag")
        if result.disk_device is not None and (type(result.disk_device) is not int or result.disk_device < 0):
            raise ValueError("Invalid resource filesystem identity")
        if not isinstance(result.host_source, str) or len(result.host_source) > 128:
            raise ValueError("Invalid resource measurement source")
        if result.gpu_ids is not None and (
            not isinstance(result.gpu_ids, list)
            or len(result.gpu_ids) > 1024
            or any(not isinstance(value, str) or not value or len(value) > 128 for value in result.gpu_ids)
            or len(set(result.gpu_ids)) != len(result.gpu_ids)
        ):
            raise ValueError("Invalid resource GPU identities")
        if (
            result.failed_samples > result.samples
            or result.cpu.count > result.samples
            or result.gpu.count > result.samples
        ):
            raise ValueError("Inconsistent resource sample counts")
        return result


class ResourceMonitoring:
    """Monitor only while Projects exist, from pre-effect baseline through cleanup.

    ``close`` pauses an unfinished window. ``recover`` retains checkpointed active
    identities until explicit ``project_finished`` calls confirm their cleanup.
    Recovery without a checkpoint never labels a running workload's usage idle.
    Diagnostic errors are logged once per category and do not fail worker control.
    """

    def __init__(
        self,
        recorder: TelemetryRecorder,
        *,
        disk_path: Path,
        state_dir: Path,
        interval_seconds: float = 5,
        sampler: ResourceSampler | None = None,
        disk_usage: Callable[..., Any] = shutil.disk_usage,
        clock: Callable[[], str] = utc_now,
    ) -> None:
        if isinstance(interval_seconds, bool) or not isfinite(interval_seconds) or interval_seconds < 1:
            raise ValueError("Resource interval must be finite and at least one second")
        # A worker-wide summary must not inherit a caller's per-Project correlation.
        self._recorder = TelemetryRecorder(recorder.sink, recorder.scope, recorder.source_id)
        self._disk_path = Path(disk_path)
        self._state_path = Path(state_dir) / "resource-monitoring.json"
        self._interval = interval_seconds
        self._sampler = sampler if sampler is not None else ResourceSampler()
        self._disk_usage = disk_usage
        self._clock = clock
        self._window: _Window | None = None
        self._pending: list[dict[str, Any]] = []
        self._loaded = False
        self._closed = False
        self._lock = asyncio.Lock()
        self._stop = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._warned: set[str] = set()
        self._generation = 0
        self._written_generation = -1
        self._io_lock = threading.Lock()
        self._io_disabled = False
        self._checkpoint_problem = False
        self._probe_task: asyncio.Future[tuple[ResourceSample, Any, int | None]] | None = None
        self._read_future: asyncio.Future[Any] | None = None
        self._write_future: asyncio.Future[Any] | None = None
        self._retry_stop = asyncio.Event()
        self._retry_task: asyncio.Task[None] | None = None

    def _warn(self, reason: str) -> None:
        if reason not in self._warned:
            self._warned.add(reason)
            _LOG.warning("Resource monitoring incomplete; reason=%s", reason)

    async def project_started(self, project_id: str) -> None:
        """Await an idle baseline before the first Project can create side effects."""
        try:
            async with self._lock:
                if self._closed:
                    return
                await self._load()
                await self._deliver_pending()
                new_window = self._window is None
                if self._window is None:
                    self._window = _Window(str(uuid4()), self._clock())
                self._add_projects((project_id,))
                try:
                    if new_window:
                        await self._capture(baseline=True)
                    await self._save()
                finally:
                    self._start_loop()
        except Exception:
            self._warn("project_start_monitor_failed")

    async def project_finished(self, project_id: str) -> bool:
        """Take the final sample only after the last Project's cleanup is confirmed."""
        try:
            async with self._lock:
                if self._closed:
                    return self._window is None or project_id not in self._window.active
                await self._load()
                if self._window is None or project_id not in self._window.active:
                    await self._deliver_pending()
                    return True
                if len(self._window.active) > 1:
                    self._window.active.remove(project_id)
                    await self._save()
                    return True
                await self._capture(final=True)
                event = self._summary()
                self._stop.set()
                if len(self._pending) >= _MAX_PENDING:
                    self._warn("summary_outbox_full")
                    # Keep the previous outbox intact; lost windows are explicit in health logs.
                else:
                    self._pending.append(event)
                self._window = None
                await self._save()  # Freeze identity, timestamp and payload before enqueueing.
                await self._deliver_pending()
                return True
        except Exception:
            self._warn("project_finish_monitor_failed")
            return False

    async def recover(self, active_project_ids: Iterable[str]) -> None:
        """Resume aggregates with an explicit sampling gap; never assume recovery is idle."""
        try:
            async with self._lock:
                if self._closed:
                    return
                await self._load()
                await self._deliver_pending()
                active = tuple(active_project_ids)
                if self._window is None and not active:
                    return
                if self._window is None:
                    self._window = _Window(str(uuid4()), self._clock())
                    self._window.problem("idle_baseline_unavailable")
                self._window.gaps += 1
                self._window.problem("monitoring_resumed")
                self._add_projects(active)
                # Prime CPU deltas, but do not replace the original disk/VRAM idle baseline.
                try:
                    await self._capture(prime=True)
                    await self._save()
                finally:
                    self._start_loop()
        except Exception:
            self._warn("resource_recovery_failed")

    async def close(self) -> None:
        """Pause and checkpoint; an active worker shutdown is not a completed window."""
        self._closed = True
        self._stop.set()
        self._retry_stop.set()
        if self._task is not None:
            await self._task
            self._task = None
        if self._retry_task is not None:
            await self._retry_task
            self._retry_task = None
        try:
            async with self._lock:
                if self._window is not None:
                    self._window.problem("monitoring_paused")
                    await self._save()
                await self._deliver_pending()
        except Exception:
            self._warn("resource_close_failed")

    def _add_projects(self, projects: Iterable[str]) -> None:
        assert self._window is not None
        for project in projects:
            if not isinstance(project, str) or not project or len(project) > 512:
                raise ValueError("Invalid project identity")
            if project not in self._window.active:
                if len(self._window.active) >= _MAX_ACTIVE:
                    self._window.problem("active_project_limit")
                    raise ValueError("Resource active project limit exceeded")
                self._window.active.add(project)
                self._window.project_count += 1
        self._window.max_active = max(self._window.max_active, len(self._window.active))

    def _start_loop(self) -> None:
        if self._task is None or self._task.done() or self._stop.is_set():
            self._stop = asyncio.Event()
            self._task = asyncio.create_task(self._loop(self._stop), name="khai-resource-monitoring")

    async def _loop(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), self._interval)
                return
            except TimeoutError:
                pass
            async with self._lock:
                if stop.is_set() or self._closed or self._window is None or not self._window.active:
                    return
                try:
                    await self._capture()
                    await self._save()
                    await self._deliver_pending()
                except Exception:
                    self._window.problem("resource_monitoring_failed")
                    self._warn("resource_monitoring_failed")

    def _observation(self) -> tuple[ResourceSample, Any, int | None]:
        sample = self._sampler.sample()
        try:
            disk = self._disk_usage(self._disk_path)
            device = self._disk_path.stat().st_dev
        except OSError:
            disk, device = None, None
        return sample, disk, device

    async def _capture(self, *, baseline: bool = False, prime: bool = False, final: bool = False) -> None:
        window = self._window
        assert window is not None
        window.samples += 1
        try:
            if self._probe_task is not None:
                if not self._probe_task.done():
                    raise TimeoutError("Previous resource probe is still running")
                # Late observations describe a previous instant, never the current idle baseline.
                try:
                    self._probe_task.result()
                except Exception:
                    pass
                self._probe_task = None
            self._probe_task = _daemon_call(self._observation)
            sample, disk, device = await asyncio.wait_for(asyncio.shield(self._probe_task), _PROBE_TIMEOUT)
            self._probe_task = None
        except asyncio.CancelledError:
            window.failed_samples += 1
            window.problem("monitoring_interrupted")
            raise
        except Exception:
            window.failed_samples += 1
            window.problem("resource_probe_failed")
            self._warn("resource_probe_failed")
            return
        window.host_source = sample.host_source
        if sample.host_reason:
            window.problem(sample.host_reason)
        if sample.gpu_reason:
            window.problem(sample.gpu_reason)
        if not baseline and not prime:
            if not window.cpu.add(sample.host.get("cpu_utilization_percent")):
                window.problem("cpu_sample_unavailable")
        ram = _number(sample.host.get("system_ram_available_bytes"))
        if ram is None:
            window.problem("ram_sample_unavailable")
        else:
            window.ram_min = ram if window.ram_min is None else min(window.ram_min, ram)
        ids = sorted(device.uuid for device in sample.gpu)
        if ids and not sample.gpu_reason:
            if window.gpu_ids is None:
                window.gpu_ids = ids
            elif ids != window.gpu_ids:
                window.topology_changed = True
                window.problem("gpu_topology_changed")
            used = [_number(device.vram_used_bytes) for device in sample.gpu]
            utilization = [_number(device.utilization_percent, maximum=100) for device in sample.gpu]
            if all(value is not None for value in used):
                vram = sum(used)
                window.vram_peak = vram if window.vram_peak is None else max(window.vram_peak, vram)
                if baseline:
                    window.vram_idle = vram
            else:
                window.problem("gpu_memory_unavailable")
            if not baseline and not prime:
                if all(value is not None for value in utilization):
                    window.gpu.add(max(utilization))
                else:
                    window.problem("gpu_utilization_unavailable")
        if disk is None:
            window.problem("disk_usage_unavailable")
        else:
            used, total = _number(disk.used), _number(disk.total)
            if used is None or total is None or used > total:
                window.problem("disk_usage_invalid")
            else:
                window.disk_total = total
                window.disk_peak = used if window.disk_peak is None else max(window.disk_peak, used)
                if baseline:
                    window.disk_before, window.disk_device = used, device
                elif window.disk_device is not None and window.disk_device != device:
                    window.problem("disk_filesystem_changed")
                    window.disk_before = None
                if final:
                    window.disk_after = used
        if baseline:
            window.baseline_available = True
        if self._checkpoint_problem:
            window.problem("resource_checkpoint_unavailable")

    def _summary(self) -> dict[str, Any]:
        window = self._window
        assert window is not None
        ended = self._clock()
        duration = (
            datetime.fromisoformat(ended.replace("Z", "+00:00"))
            - datetime.fromisoformat(window.started_at.replace("Z", "+00:00"))
        ).total_seconds() * 1000
        measurements = {
            "window_duration_ms": duration if duration >= 0 else None,
            "sample_interval_seconds": self._interval,
            "sample_count": window.samples,
            "failed_sample_count": window.failed_samples,
            "project_count": window.project_count,
            "max_active_projects": window.max_active,
            "cpu_utilization_peak_percent": window.cpu.peak,
            "cpu_utilization_p50_percent": window.cpu.median(),
            "cpu_utilization_sample_count": window.cpu.count,
            "system_ram_available_min_bytes": window.ram_min,
            "gpu_utilization_peak_percent": window.gpu.peak,
            "gpu_utilization_p50_percent": window.gpu.median(),
            "gpu_utilization_sample_count": window.gpu.count,
            "gpu_vram_peak_bytes": window.vram_peak,
            "gpu_vram_idle_bytes": window.vram_idle,
            "gpu_vram_peak_delta_bytes": (
                window.vram_peak - window.vram_idle
                if window.vram_peak is not None
                and window.vram_idle is not None
                and not window.topology_changed
                else None
            ),
            "disk_used_before_bytes": window.disk_before,
            "disk_used_after_bytes": window.disk_after,
            "disk_used_change_bytes": (
                window.disk_after - window.disk_before
                if window.disk_after is not None and window.disk_before is not None
                else None
            ),
            "disk_used_peak_bytes": window.disk_peak,
            "disk_total_bytes": window.disk_total,
            "monitoring_gap_count": window.gaps,
        }
        return {
            "event_id": "resource-summary:" + window.window_id,
            "occurred_at": ended,
            "outcome": "partial" if window.partial else "observed",
            "measurements": measurements,
            "attributes": {
                "worker_id": self._recorder.source_id,
                "window_id": window.window_id,
                "window_started_at": window.started_at,
                "window_ended_at": ended,
                "sample_kind": "worker_activity_window",
                "measurement_source": window.host_source + "+nvidia-smi+filesystem",
                "allocation_known": False,
                "partial": window.partial,
                "monitoring_gap": window.gaps > 0,
                "baseline_available": window.baseline_available,
                "gpu_topology_changed": window.topology_changed,
                "percentile_method": "approximate_histogram_median",
                "percentile_resolution_percent": 0.1,
                "gpu_utilization_aggregation": "max_across_visible_devices_per_sample",
                "gpu_vram_aggregation": "sum_across_visible_devices_per_sample",
                "disk_usage_scope": "worker_data_filesystem",
                "unavailable_reason": ",".join(window.reasons)[:512] if window.reasons else None,
            },
        }

    async def _deliver_pending(self) -> None:
        if not self._pending:
            return
        if not self._closed and (self._retry_task is None or self._retry_task.done()):
            self._retry_task = asyncio.create_task(self._retry_delivery(), name="khai-resource-summary-retry")
        accepted = []
        for payload in self._pending:
            event_id = self._recorder.record(
                "resource.summary",
                component="resource_monitoring",
                category="resource",
                **payload,
            )
            if event_id is None:
                break
            accepted.append(payload)
        if not accepted:
            self._warn("summary_delivery_failed")
            return
        flush = getattr(self._recorder.sink, "flush", None)
        if flush is not None:
            try:
                await asyncio.wait_for(flush(timeout_seconds=_IO_TIMEOUT), _IO_TIMEOUT)
            except Exception:
                self._warn("summary_commit_unconfirmed")
                return
        self._pending = self._pending[len(accepted) :]
        await self._save()

    async def _retry_delivery(self) -> None:
        delay = self._interval
        while self._pending and not self._closed:
            try:
                await asyncio.wait_for(self._retry_stop.wait(), delay)
                return
            except TimeoutError:
                pass
            async with self._lock:
                if self._closed:
                    return
                try:
                    await self._deliver_pending()
                except Exception:
                    self._warn("summary_delivery_failed")
            delay = min(60, delay * 2)

    async def _load(self) -> None:
        if self._loaded:
            return
        try:
            if self._read_future is None:
                self._read_future = _daemon_call(self._read_state)
            data = await asyncio.wait_for(asyncio.shield(self._read_future), _IO_TIMEOUT)
            if data is None:
                self._loaded = True
                return
            if data["schema_version"] != _SCHEMA or data["owner"] != self._owner():
                # Never replace another source's checkpoint or an unsupported future schema.
                self._io_disabled = True
                raise ValueError("Resource checkpoint version or owner mismatch")
            pending = data["pending"]
            if not isinstance(pending, list) or len(pending) > _MAX_PENDING:
                raise ValueError("Invalid pending resource summaries")
            for payload in pending:
                TelemetryEvent(
                    scope=self._recorder.scope,
                    source_id=self._recorder.source_id,
                    event_name="resource.summary",
                    component="resource_monitoring",
                    category="resource",
                    **payload,
                )
            window = _Window.restore(data["window"]) if data["window"] is not None else None
            self._pending, self._window = pending, window
            self._loaded = True
        except Exception as error:
            self._loaded = True
            if isinstance(error, OSError):
                # A timeout or unreadable file may still contain a pending summary; preserve it.
                self._io_disabled = True
            self._checkpoint_problem = True
            self._warn("resource_checkpoint_unavailable")

    def _owner(self) -> list[str]:
        return [self._recorder.scope.user_id, self._recorder.scope.workspace_id, self._recorder.source_id]

    def _read_state(self) -> dict[str, Any] | None:
        try:
            with self._state_path.open("rb") as source:
                value = source.read(_MAX_STATE_BYTES + 1)
        except FileNotFoundError:
            return None
        if len(value) > _MAX_STATE_BYTES:
            raise ValueError("Resource checkpoint exceeds size limit")
        return json.loads(value)

    async def _save(self) -> None:
        if self._io_disabled:
            return
        try:
            if self._write_future is not None and not self._write_future.done():
                raise TimeoutError("Previous resource checkpoint write is still running")
            payload = json.dumps(
                {
                    "schema_version": _SCHEMA,
                    "owner": self._owner(),
                    "window": self._window.serialize() if self._window is not None else None,
                    "pending": self._pending,
                },
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
            if len(payload) > _MAX_STATE_BYTES:
                raise ValueError("Resource checkpoint exceeds size limit")
            self._generation += 1
            self._write_future = _daemon_call(self._write_state, payload, self._generation)
            await asyncio.wait_for(asyncio.shield(self._write_future), _IO_TIMEOUT)
        except Exception as error:
            self._checkpoint_problem = True
            if isinstance(error, TimeoutError):
                self._io_disabled = True
            if self._window is not None:
                self._window.problem("resource_checkpoint_unavailable")
            self._warn("resource_checkpoint_unavailable")

    def _write_state(self, payload: bytes, generation: int) -> None:
        with self._io_lock:
            if generation <= self._written_generation:
                return
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            descriptor, temporary = tempfile.mkstemp(prefix=".resource-", dir=self._state_path.parent)
            try:
                with os.fdopen(descriptor, "wb") as target:
                    if hasattr(os, "fchmod"):
                        os.fchmod(target.fileno(), 0o660)
                    target.write(payload)
                    target.flush()
                    os.fsync(target.fileno())
                os.replace(temporary, self._state_path)
                self._written_generation = generation
            finally:
                Path(temporary).unlink(missing_ok=True)
