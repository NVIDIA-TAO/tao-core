# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The system health check, the system snapshot and what the worker accounting logs when it fails."""

import asyncio
import logging
import sqlite3
import threading
import time

import pytest

from khai.core.contracts.scope import AccessScope
from khai.core.errors import ProviderError
from khai.core.telemetry import TelemetryRecorder
from khai.integrations.compute.workers import accounting as accounting_module
from khai.integrations.compute.workers.accounting import WorkerAccounting
from khai.integrations.telemetry import resource_monitoring as monitoring
from khai.integrations.telemetry import resources as system
from khai.integrations.telemetry.resource_monitoring import ResourceMonitoring, SystemHealth
from khai.integrations.telemetry.resources import ResourceSample

HEALTHY = {"MemTotal": 100 * 1024 * 1024, "MemAvailable": 80 * 1024 * 1024, "Dirty": 0, "Writeback": 0}


def _hold_write_lock(path):
    holder = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
    holder.execute("BEGIN IMMEDIATE")
    holder.execute("UPDATE clock SET expired=expired")
    return holder


def _short_busy_timeout(monkeypatch, timeouts):
    real = sqlite3.connect

    def connect(path, timeout=5.0, **options):
        return real(path, timeout=timeouts.get(threading.current_thread().name, 0.2), **options)

    monkeypatch.setattr(accounting_module.sqlite3, "connect", connect)


@pytest.fixture
def healthy(monkeypatch):
    """A machine with plenty of RAM, no pressure and no pending writes, whatever this one has."""
    monkeypatch.setattr(system, "meminfo", lambda: dict(HEALTHY))
    monkeypatch.setattr(system, "pressure_values", lambda: {"io.full": {"avg60": 0.0}})
    monkeypatch.setattr(system, "writeback_limits", lambda: {"dirty_ratio": 20})


async def _probe_written(health):
    """Wait until no write of the probe file is under way: ``close`` leaves the file to one that is."""
    while health._write is not None and not health._write.done():
        await asyncio.sleep(0.001)


def _messages(caplog):
    return [record for record in caplog.records if record.getMessage().startswith("System health")]


def test_snapshot_describes_the_machine_and_the_watched_files(tmp_path):
    database = tmp_path / "accounting.sqlite"
    WorkerAccounting(database).tick(1.0)

    text = system.snapshot(tmp_path, system.state_files(tmp_path), stacks=True)

    for section in (
        "pressure:",
        "memory:",
        "writeback limits:",
        f"disk of {tmp_path}:",
        "files: accounting.sqlite=",
        "sqlite locks:",
        "also open by:",
        "tasks waiting on the disk (D state):",
        "python threads:",
        "test_snapshot_describes_the_machine_and_the_watched_files",
    ):
        assert section in text


def test_posix_locks_names_the_process_holding_a_sqlite_write_lock(tmp_path):
    database = tmp_path / "accounting.sqlite"
    WorkerAccounting(database).tick(1.0)
    holder = _hold_write_lock(database)
    try:
        locks = system.posix_locks(system.state_files(tmp_path))
    finally:
        holder.rollback()
        holder.close()

    # In WAL mode SQLite's write lock is byte 120 of the -shm file.
    assert any(
        line.startswith("accounting.sqlite-shm: ") and "WRITE" in line and "WAL write lock" in line
        for line in locks
    ), locks


def test_a_locked_accounting_database_logs_the_sqlite_error_and_what_else_was_running(
    tmp_path, monkeypatch, caplog
):
    database = tmp_path / "accounting.sqlite"
    accounting = WorkerAccounting(database)
    accounting.tick(1.0)
    # The thread "waiter" waits up to 2 s for the lock (and gets it once the lock is released); the
    # call under test gives up after 0.2 s, while "waiter" is still waiting.
    _short_busy_timeout(monkeypatch, {"waiter": 2.0})
    holder = _hold_write_lock(database)
    waiting = threading.Thread(target=accounting.tick, args=(2.0,), name="waiter")
    try:
        waiting.start()
        time.sleep(0.1)
        with caplog.at_level(logging.ERROR, logger=accounting_module.__name__):
            with pytest.raises(ProviderError) as raised:
                accounting.tick(3.0)
    finally:
        holder.rollback()
        holder.close()
        waiting.join()

    assert raised.value.code == "worker_accounting_unavailable"
    assert isinstance(raised.value.__cause__, sqlite3.OperationalError)
    failure = next(record.getMessage() for record in caplog.records if "failed after" in record.getMessage())
    assert "Worker accounting tick failed after" in failure
    assert "database is locked" in failure
    assert "SQLITE_BUSY" in failure
    assert "'BEGIN IMMEDIATE'" in failure
    assert "waiter: tick for" in failure
    assert "WAL write lock" in failure
    assert "python threads:" in failure


def test_a_slow_accounting_operation_is_logged(tmp_path, monkeypatch, caplog):
    database = tmp_path / "accounting.sqlite"
    accounting = WorkerAccounting(database)
    accounting.tick(1.0)
    monkeypatch.setattr(accounting_module, "_SLOW_SECONDS", 0.2)
    _short_busy_timeout(monkeypatch, {"MainThread": 5.0})
    holder = _hold_write_lock(database)
    release = threading.Timer(0.4, lambda: (holder.rollback(), holder.close()))
    release.start()
    try:
        with caplog.at_level(logging.WARNING, logger=accounting_module.__name__):
            accounting.tick(2.0)
    finally:
        release.join()

    messages = [record.getMessage() for record in caplog.records]
    slow = [message for message in messages if "Worker accounting tick took" in message]
    assert slow and "last statement" in slow[0], slow


def test_a_healthy_system_is_logged_on_the_first_check_and_then_every_third(tmp_path, healthy, caplog):
    database = tmp_path / "state"
    database.mkdir()
    WorkerAccounting(database / "accounting.sqlite").tick(1.0)
    health = SystemHealth(tmp_path, "worker", databases=(database,))
    sample = ResourceSample(host={"cpu_utilization_percent": 12.0, "system_ram_available_bytes": 2**34})

    async def scenario():
        with caplog.at_level(logging.INFO, logger=monitoring.__name__):
            for _ in range(4):
                assert await health.check(sample) == []
        assert health.path.stat().st_size == 4096  # overwritten in place, never grown
        await health.close()

    asyncio.run(scenario())

    logged = _messages(caplog)
    assert [record.levelno for record in logged] == [logging.INFO, logging.INFO]  # checks 1 and 4
    first = logged[0].getMessage()
    assert first.startswith("System health (worker): normal\ncheck 1; probe ")
    assert "cpu 12%; ram available 16.0 GiB" in first
    assert "files: accounting.sqlite=" in first and "python threads:" not in first
    assert "check 4;" in logged[1].getMessage()
    assert "disk activity since the last check:" in logged[1].getMessage()
    assert not health.path.exists()


def test_an_abnormal_system_is_logged_at_each_check_with_the_reasons_and_the_threads(
    tmp_path, healthy, monkeypatch, caplog
):
    monkeypatch.setattr(system, "meminfo", lambda: {**HEALTHY, "MemAvailable": 5 * 1024 * 1024})
    monkeypatch.setattr(system, "pressure_values", lambda: {"io.full": {"avg60": 35.0}})
    health = SystemHealth(tmp_path, "gateway")

    async def scenario():
        with caplog.at_level(logging.INFO, logger=monitoring.__name__):
            first = await health.check()
            second = await health.check()
        await health.close()
        return first, second

    first, second = asyncio.run(scenario())

    assert first == second == ["low RAM: 5120 MiB of 102400 MiB available", "IO stall: io.full avg60=35.0%"]
    logged = _messages(caplog)
    assert [record.levelno for record in logged] == [logging.WARNING, logging.WARNING]
    message = logged[0].getMessage()
    assert message.startswith("System health (gateway): ABNORMAL: low RAM: 5120 MiB")
    assert "python threads:" in message


def test_pending_writes_near_the_kernels_limit_are_abnormal(tmp_path, healthy, monkeypatch):
    # dirty_ratio 20 of 80 GiB available: writers wait at 16 GiB of pending writes; 14 GiB is near it.
    pending = {"Dirty": 10 * 1024 * 1024, "Writeback": 4 * 1024 * 1024}
    monkeypatch.setattr(system, "meminfo", lambda: {**HEALTHY, **pending})
    health = SystemHealth(tmp_path, "worker", print_every=100)

    reasons = asyncio.run(health.check())

    assert reasons == ["pending writes near the kernel's limit: Dirty+Writeback 14336 MiB of 16384 MiB"]


def test_a_stuck_write_is_reported_until_it_finishes_without_starting_another(tmp_path, healthy, monkeypatch):
    gate = threading.Event()
    writes = []
    real_fsync = monitoring.os.fsync

    def stalled_fsync(descriptor):
        writes.append(descriptor)
        gate.wait(5)
        real_fsync(descriptor)

    monkeypatch.setattr(monitoring.os, "fsync", stalled_fsync)
    health = SystemHealth(tmp_path, "worker", wait_seconds=0.2)

    async def scenario():
        first = await health.check()
        second = await health.check()
        gate.set()
        await asyncio.sleep(0.2)
        third = await health.check()
        await health.close()
        return first, second, third

    first, second, third = asyncio.run(scenario())

    assert first == [f"IO stall: a 4 KiB write+fsync in {tmp_path} unfinished after 0 s"]
    (stuck,) = second
    assert stuck.startswith(f"IO stall: a 4 KiB write+fsync in {tmp_path} has been stuck")
    assert third == []
    assert len(writes) == 2  # the stuck one, then the third check's


def test_a_slow_write_is_abnormal(tmp_path, healthy, monkeypatch):
    real_fsync = monitoring.os.fsync

    def slow_fsync(descriptor):
        time.sleep(0.3)
        real_fsync(descriptor)

    monkeypatch.setattr(monitoring.os, "fsync", slow_fsync)
    health = SystemHealth(tmp_path, "worker", slow_seconds=0.1)

    (reason,) = asyncio.run(health.check())

    assert reason.startswith(f"IO slow: a 4 KiB write+fsync in {tmp_path} took 0.")


def test_the_gateway_health_check_runs_from_start_until_close(tmp_path, healthy, caplog):
    health = SystemHealth(tmp_path, "gateway", interval_seconds=0.05, print_every=1)

    async def scenario():
        with caplog.at_level(logging.INFO, logger=monitoring.__name__):
            await health.start()
            await asyncio.sleep(0.3)
            await _probe_written(health)
            await health.close()
            checks = health.checks
            await asyncio.sleep(0.15)
        return checks

    checks = asyncio.run(scenario())

    assert checks >= 2 and health.checks == checks  # no check after close
    assert len(_messages(caplog)) >= checks - 1  # close may cancel the last check before it logs
    assert not health.path.exists()


def test_the_resource_monitor_checks_health_without_a_project_and_after_a_window_ends(tmp_path, healthy):
    class Sink:
        def __init__(self):
            self.events = []

        def emit(self, event):
            self.events.append(event)

    class Sampler:
        calls = 0

        def sample(self):
            Sampler.calls += 1
            return ResourceSample(host={"cpu_utilization_percent": 5.0, "system_ram_available_bytes": 1000})

    sink = Sink()
    recorder = TelemetryRecorder(sink, AccessScope(user_id="u", workspace_id="w"), source_id="worker-1")
    health = SystemHealth(tmp_path, "worker")
    instance = ResourceMonitoring(
        recorder, disk_path=tmp_path, state_dir=tmp_path / "state", sampler=Sampler(), health=health
    )

    async def scenario():
        instance._interval = 0.05
        await instance.start()
        await asyncio.sleep(0.02)
        assert health.checks == 1  # the first check runs at once, with no Project
        await instance.project_started("p1")
        await asyncio.sleep(0.12)
        await instance.project_finished("p1")
        during = health.checks
        await asyncio.sleep(0.15)
        assert health.checks > during  # the loop keeps checking after the window ended
        await _probe_written(health)
        await instance.close()
        checks = health.checks
        await asyncio.sleep(0.1)
        assert health.checks == checks

    asyncio.run(scenario())

    assert [event.event_name for event in sink.events] == ["resource.summary"]
    assert not health.path.exists()


def test_log_snapshot_is_rate_limited_per_reason(tmp_path, caplog):
    reason = f"test-{time.monotonic()}"
    with caplog.at_level(logging.WARNING, logger=system.__name__):
        system.log_snapshot(reason, tmp_path, every=60)
        system.log_snapshot(reason, tmp_path, every=60)

    assert sum(reason in record.getMessage() for record in caplog.records) == 1
