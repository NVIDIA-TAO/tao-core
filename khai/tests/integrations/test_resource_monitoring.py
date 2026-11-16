# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Activity-window lifecycle, aggregate semantics and recoverable delivery."""

import asyncio
import json
import threading
import time
from functools import wraps
from types import SimpleNamespace

import pytest

from khai.core.contracts.scope import AccessScope
from khai.core.telemetry import TelemetryRecorder
from khai.integrations.telemetry import resource_monitoring as monitoring
from khai.integrations.telemetry.resource_monitoring import ResourceMonitoring, _Distribution, _Window
from khai.integrations.telemetry.resources import GPUReading, ResourceSample
from khai.integrations.telemetry.store import SQLiteTelemetryStore


def run_async(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        return asyncio.run(function(*args, **kwargs))

    return wrapped


class Sink:
    def __init__(self):
        self.events = []
        self.attempts = []
        self.fail = False
        self.fail_flush = False

    def emit(self, event):
        self.attempts.append(event)
        if self.fail:
            raise OSError("queue full")
        self.events.append(event)

    async def flush(self, **kwargs):
        if self.fail_flush:
            raise OSError("commit unknown")


class Sampler:
    def __init__(self, samples):
        self.samples = list(samples)
        self.calls = 0

    def sample(self):
        index = min(self.calls, len(self.samples) - 1)
        self.calls += 1
        value = self.samples[index]
        if isinstance(value, Exception):
            raise value
        return value


def sample(cpu=None, ram=1000, gpu=10, vram=100, *, uuid="GPU-1"):
    return ResourceSample(
        host={"cpu_utilization_percent": cpu, "system_ram_available_bytes": ram},
        gpu=(GPUReading(uuid, gpu, vram),),
        host_source="fixture",
    )


def monitor(tmp_path, samples, *, sink=None, disks=(500,), state_dir=None):
    sink = sink if sink is not None else Sink()
    recorder = TelemetryRecorder(sink, AccessScope(user_id="u", workspace_id="w"), source_id="worker-1")
    source = Sampler(samples)
    disk_values = iter(disks)
    last = [disks[-1]]

    def disk_usage(path):
        last[0] = next(disk_values, last[0])
        return SimpleNamespace(used=last[0], total=10000)

    instance = ResourceMonitoring(
        recorder,
        disk_path=tmp_path,
        state_dir=state_dir or tmp_path / "state",
        sampler=source,
        disk_usage=disk_usage,
    )
    return instance, source, sink, recorder


async def capture(instance):
    async with instance._lock:
        await instance._capture()
        await instance._save()


@run_async
async def test_overlapping_projects_emit_one_summary_after_last_cleanup(tmp_path):
    instance, source, sink, recorder = monitor(
        tmp_path,
        [sample(), sample(20, 800, 20, 300), sample(80, 600, 80, 200), sample(50, 900, 50, 100)],
        disks=(500, 600, 550, 400),
    )
    with recorder.bind(project_id="must-not-attribute-worker-to-this-project"):
        await instance.project_started("p1")
        await instance.project_started("p1")
        await instance.project_started("p2")
        assert source.calls == 1
        await capture(instance)
        await capture(instance)
        await instance.project_finished("p1")
        assert sink.events == []
        await instance.project_finished("p2")
    assert len(sink.events) == 1
    event = sink.events[0]
    assert event.event_name == "resource.summary" and event.component == "resource_monitoring"
    assert event.project_id is None
    measures = event.measurements
    assert measures["sample_count"] == 4 and measures["project_count"] == 2
    assert measures["cpu_utilization_peak_percent"] == 80
    assert measures["cpu_utilization_p50_percent"] == 50
    assert measures["system_ram_available_min_bytes"] == 600
    assert measures["gpu_utilization_peak_percent"] == 80
    assert measures["gpu_utilization_p50_percent"] == 50
    assert measures["gpu_vram_peak_bytes"] == 300
    assert measures["gpu_vram_idle_bytes"] == 100
    assert measures["gpu_vram_peak_delta_bytes"] == 200
    assert measures["disk_used_before_bytes"] == 500 and measures["disk_used_after_bytes"] == 400
    assert measures["disk_used_change_bytes"] == -100 and measures["disk_used_peak_bytes"] == 600
    assert event.attributes["allocation_known"] is False
    assert event.attributes["percentile_resolution_percent"] == 0.1
    await instance.project_finished("p2")
    assert len(sink.events) == 1
    await instance.close()


def test_histogram_even_median_and_memory_bound():
    distribution = _Distribution()
    distribution.add(20)
    distribution.add(80)
    assert distribution.median() == 50
    for _ in range(10000):
        distribution.add(12.34)
    assert distribution.median() == 12.3
    assert len(distribution.bins) == 1001


@run_async
async def test_idle_does_not_sample_and_immediate_next_window_restarts_timer(tmp_path):
    instance, source, sink, _ = monitor(tmp_path, [sample(20)])
    instance._interval = 0.02
    await asyncio.sleep(0.03)
    assert source.calls == 0
    await instance.project_started("first")
    await instance.project_finished("first")
    await instance.project_started("second")
    before = source.calls
    await asyncio.sleep(0.07)
    assert source.calls > before
    assert len(sink.events) == 1
    await instance.project_finished("second")
    before = source.calls
    await asyncio.sleep(0.04)
    assert source.calls == before and len(sink.events) == 2
    assert sink.events[0].event_id != sink.events[1].event_id
    await instance.close()


@run_async
async def test_recovery_preserves_aggregates_baselines_and_marks_gap(tmp_path):
    first, _, sink, _ = monitor(tmp_path, [sample(), sample(40, 500, 80, 300)], disks=(500, 600))
    await first.project_started("p1")
    await capture(first)
    window_id = first._window.window_id
    await first.close()
    assert sink.events == []
    second, _, _, _ = monitor(
        tmp_path, [sample(90, 800, 90, 200), sample(20, 800, 20, 100)], disks=(550, 400), sink=sink
    )
    await second.recover(["p1"])
    await second.project_finished("p1")
    event = sink.events[0]
    assert event.attributes["window_id"] == window_id
    assert event.attributes["monitoring_gap"] is True
    assert event.attributes["partial"] is True
    assert event.measurements["cpu_utilization_peak_percent"] == 40  # Recovery sample only primes CPU.
    assert event.measurements["cpu_utilization_p50_percent"] == 30
    assert event.measurements["gpu_vram_idle_bytes"] == 100
    assert event.measurements["gpu_vram_peak_bytes"] == 300
    assert event.measurements["disk_used_before_bytes"] == 500
    assert event.measurements["disk_used_change_bytes"] == -100
    await second.close()


@run_async
async def test_recovery_without_checkpoint_never_fabricates_idle_baseline(tmp_path):
    instance, _, sink, _ = monitor(tmp_path, [sample(80, vram=500), sample(20, vram=300)])
    await instance.recover(["running"])
    await instance.project_finished("running")
    event = sink.events[0]
    assert event.attributes["baseline_available"] is False
    assert event.measurements["gpu_vram_idle_bytes"] is None
    assert event.measurements["gpu_vram_peak_delta_bytes"] is None
    assert event.measurements["disk_used_before_bytes"] is None
    assert event.measurements["disk_used_change_bytes"] is None
    assert event.measurements["cpu_utilization_peak_percent"] == 20
    await instance.close()


@run_async
async def test_recovery_keeps_terminal_project_until_cleanup_notification(tmp_path):
    first, _, sink, _ = monitor(tmp_path, [sample()])
    await first.project_started("cleanup-pending")
    await first.close()
    second, _, _, _ = monitor(tmp_path, [sample(20)], sink=sink)
    await second.recover([])
    assert sink.events == [] and second._window.active == {"cleanup-pending"}
    await second.project_finished("cleanup-pending")
    assert len(sink.events) == 1
    await second.close()


@run_async
async def test_queue_failure_keeps_frozen_summary_separate_from_next_window(tmp_path):
    instance, _, sink, _ = monitor(tmp_path, [sample(20)])
    sink.fail = True
    await instance.project_started("first")
    await instance.project_finished("first")
    frozen = instance._pending[0].copy()
    await instance.project_started("second")
    assert instance._window.window_id != frozen["attributes"]["window_id"]
    assert instance._pending[0] == frozen
    sink.fail = False
    await instance.project_finished("second")
    assert len(sink.events) == 2
    assert sink.events[0].event_id == frozen["event_id"]
    assert sink.events[0].occurred_at == frozen["occurred_at"]
    assert dict(sink.events[0].measurements) == frozen["measurements"]
    assert sink.events[1].event_id != sink.events[0].event_id
    assert not instance._pending
    await instance.close()


@run_async
async def test_crash_after_commit_before_checkpoint_cleanup_retries_identical_event(tmp_path):
    store = await SQLiteTelemetryStore.open(tmp_path / "telemetry.sqlite")

    class CommitThenFail:
        def emit(self, event):
            store.emit(event)

        async def flush(self, **kwargs):
            await store.flush(**kwargs)
            raise OSError("lost commit acknowledgment")

    first, _, _, _ = monitor(tmp_path, [sample(20)], sink=CommitThenFail())
    await first.project_started("p1")
    await first.project_finished("p1")
    first._stop.set()
    if first._task is not None:
        await first._task
    assert len(first._pending) == 1
    frozen = first._pending[0]
    recovered, _, _, _ = monitor(tmp_path, [sample(20)], sink=store)
    await recovered.recover([])
    page = await store.query(AccessScope(user_id="u", workspace_id="w"))
    assert len(page.records) == 1
    event = page.records[0].event
    assert event.event_id == frozen["event_id"] and event.occurred_at == frozen["occurred_at"]
    assert dict(event.measurements) == frozen["measurements"]
    assert not recovered._pending
    await recovered.close()
    await store.close()


@run_async
async def test_no_gpu_and_failed_probe_do_not_create_zero_measurements_or_error_rows(tmp_path, caplog):
    unavailable = ResourceSample(host={"system_ram_available_bytes": 1000}, gpu_reason="no_devices")
    instance, _, sink, _ = monitor(
        tmp_path, [unavailable, OSError("private details"), OSError("private details")]
    )
    await instance.project_started("p1")
    await capture(instance)
    await instance.project_finished("p1")
    assert len(sink.events) == 1
    event = sink.events[0]
    assert event.outcome == "partial"
    for name in (
        "gpu_vram_peak_bytes",
        "gpu_vram_idle_bytes",
        "gpu_vram_peak_delta_bytes",
        "gpu_utilization_peak_percent",
        "cpu_utilization_peak_percent",
        "disk_used_after_bytes",
    ):
        assert event.measurements[name] is None
    assert event.measurements["system_ram_available_min_bytes"] == 1000
    assert caplog.text.count("reason=resource_probe_failed") == 1
    assert "private details" not in caplog.text
    await instance.close()


@run_async
async def test_gpu_topology_change_invalidates_idle_delta(tmp_path):
    instance, _, sink, _ = monitor(tmp_path, [sample(), sample(20, vram=500, uuid="GPU-2")])
    await instance.project_started("p1")
    await instance.project_finished("p1")
    assert sink.events[0].attributes["gpu_topology_changed"] is True
    assert sink.events[0].measurements["gpu_vram_peak_delta_bytes"] is None
    await instance.close()


@run_async
async def test_multigpu_utilization_max_and_memory_sum_require_complete_samples(tmp_path):
    baseline = ResourceSample(
        host={"system_ram_available_bytes": 1000}, gpu=(GPUReading("1", 10, 100), GPUReading("2", 20, 200))
    )
    final = ResourceSample(
        host={"system_ram_available_bytes": 900, "cpu_utilization_percent": 20},
        gpu=(GPUReading("1", 80, 200), GPUReading("2", 30, 500)),
    )
    instance, _, sink, _ = monitor(tmp_path, [baseline, final])
    await instance.project_started("p1")
    await instance.project_finished("p1")
    event = sink.events[0]
    assert event.measurements["gpu_utilization_peak_percent"] == 80
    assert event.measurements["gpu_vram_peak_bytes"] == 700
    assert event.measurements["gpu_vram_peak_delta_bytes"] == 400
    await instance.close()


@run_async
async def test_corrupt_checkpoint_is_reported_partial_and_replaced(tmp_path):
    state = tmp_path / "state"
    state.mkdir()
    (state / "resource-monitoring.json").write_text("not json")
    instance, _, sink, _ = monitor(tmp_path, [sample(20)])
    await instance.project_started("p1")
    await instance.project_finished("p1")
    assert sink.events[0].attributes["partial"] is True
    assert "resource_checkpoint_unavailable" in sink.events[0].attributes["unavailable_reason"]
    assert json.loads((state / "resource-monitoring.json").read_text())["schema_version"] == 1
    await instance.close()


@run_async
async def test_cancelled_final_sample_can_be_retried(tmp_path, monkeypatch):
    instance, _, sink, _ = monitor(tmp_path, [sample(20)])
    await instance.project_started("p1")
    original = instance._capture
    began = asyncio.Event()

    async def blocked(**kwargs):
        began.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(instance, "_capture", blocked)
    task = asyncio.create_task(instance.project_finished("p1"))
    await began.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert instance._window.active == {"p1"}
    monkeypatch.setattr(instance, "_capture", original)
    await instance.project_finished("p1")
    assert len(sink.events) == 1
    await instance.close()


@run_async
async def test_disk_failure_is_null_and_monitor_does_not_raise(tmp_path):
    instance, _, sink, _ = monitor(tmp_path, [sample(20)])

    def failure(path):
        raise OSError("private path details")

    instance._disk_usage = failure
    await instance.project_started("p1")
    await instance.project_finished("p1")
    assert sink.events[0].measurements["disk_used_before_bytes"] is None
    assert sink.events[0].measurements["disk_used_after_bytes"] is None
    assert sink.events[0].measurements["disk_used_change_bytes"] is None
    await instance.close()


@run_async
async def test_idle_retry_delivers_pending_summary_without_new_samples(tmp_path):
    instance, source, sink, _ = monitor(tmp_path, [sample(20)])
    instance._interval = 0.02
    sink.fail = True
    await instance.project_started("p1")
    await instance.project_finished("p1")
    assert sink.events == []
    calls = source.calls
    sink.fail = False
    await asyncio.sleep(0.08)
    assert len(sink.events) == 1 and source.calls == calls
    assert not instance._pending
    await instance.close()


@run_async
async def test_repeated_probe_timeouts_keep_only_one_inflight_observation(tmp_path, monkeypatch):
    instance, source, sink, _ = monitor(tmp_path, [sample(20)])
    original = source.sample
    release = threading.Event()

    def blocked():
        value = original()
        release.wait(2)
        return value

    monkeypatch.setattr(source, "sample", blocked)
    monkeypatch.setattr(monitoring, "_PROBE_TIMEOUT", 0.01)
    try:
        await instance.project_started("p1")
        for _ in range(5):
            await capture(instance)
        assert source.calls == 1
        assert instance._probe_task is not None and not instance._probe_task.done()
        release.set()
        await instance._probe_task
        await capture(instance)
        assert source.calls == 2  # The late sample is discarded, then a fresh observation is taken.
        await instance.project_finished("p1")
        assert sink.events[0].measurements["failed_sample_count"] == 6
        assert sink.events[0].attributes["baseline_available"] is False
    finally:
        release.set()
        await instance.close()


@run_async
async def test_cancelled_checkpoint_load_can_retry_original_window(tmp_path, monkeypatch):
    first, _, sink, _ = monitor(tmp_path, [sample(20)])
    await first.project_started("p1")
    original_id = first._window.window_id
    await first.close()
    second, _, _, _ = monitor(tmp_path, [sample(20)], sink=sink)
    read_state = second._read_state
    began, release = threading.Event(), threading.Event()

    def blocked():
        began.set()
        release.wait(2)
        return read_state()

    monkeypatch.setattr(second, "_read_state", blocked)
    task = asyncio.create_task(second.recover(["p1"]))
    assert await asyncio.to_thread(began.wait, 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert second._loaded is False
    release.set()
    monkeypatch.setattr(second, "_read_state", read_state)
    await second.recover(["p1"])
    await second.project_finished("p1")
    assert sink.events[0].attributes["window_id"] == original_id
    await second.close()


@pytest.mark.parametrize(
    "field,value",
    [
        ("ram_min", "500"),
        ("vram_peak", -1),
        ("disk_before", float("nan")),
        ("partial", "false"),
        ("started_at", "2026-01-01T00:00:00"),
        ("gpu_ids", ["duplicate", "duplicate"]),
    ],
)
def test_invalid_checkpoint_scalars_are_rejected(field, value):
    snapshot = _Window("window", "2026-01-01T00:00:00Z").serialize()
    snapshot[field] = value
    with pytest.raises(Exception):
        _Window.restore(snapshot)


def test_loop_shutdown_does_not_wait_for_stuck_probe(tmp_path, monkeypatch):
    release = threading.Event()
    instance, source, _, _ = monitor(tmp_path, [sample(20)])
    original = source.sample

    def blocked():
        release.wait(2)
        return original()

    monkeypatch.setattr(source, "sample", blocked)
    monkeypatch.setattr(monitoring, "_PROBE_TIMEOUT", 0.01)

    async def run():
        await instance.project_started("p1")
        await asyncio.wait_for(instance.close(), 0.2)

    started = time.monotonic()
    try:
        asyncio.run(run())
        assert time.monotonic() - started < 1
        assert not release.is_set()
    finally:
        release.set()


@run_async
async def test_checkpoint_read_timeout_preserves_unread_existing_state(tmp_path, monkeypatch):
    first, _, _, _ = monitor(tmp_path, [sample(20)])
    await first.project_started("old-project")
    await first.close()
    path = tmp_path / "state" / "resource-monitoring.json"
    original = path.read_bytes()
    second, _, sink, _ = monitor(tmp_path, [sample(20)])
    release = threading.Event()
    read_state = second._read_state

    def blocked():
        release.wait(2)
        return read_state()

    monkeypatch.setattr(second, "_read_state", blocked)
    monkeypatch.setattr(monitoring, "_IO_TIMEOUT", 0.01)
    try:
        await second.project_started("new-project")
        await second.project_finished("new-project")
        await second.close()
        assert second._io_disabled is True
        assert path.read_bytes() == original
        assert sink.events[0].attributes["partial"] is True
    finally:
        release.set()
