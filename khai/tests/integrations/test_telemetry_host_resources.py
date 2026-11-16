# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixture tests for native resource formulas, ABI buffers and unavailable fields.

Fake native functions validate supplied buffers; these tests do not establish
Windows/Linux hardware compatibility or replace native-platform smoke tests.
"""

import ctypes
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from khai.integrations.telemetry import host_resources as host


def _process_stat(user=200, system=50):
    fields = ["S"] + ["0"] * 21
    fields[11], fields[12] = str(user), str(system)
    fields[20], fields[21] = "1048576", "23"
    return "42 (name with a ) parenthesis) " + " ".join(fields)


def _linux(monkeypatch, files):
    monkeypatch.setattr(host.sys, "platform", "linux")
    monkeypatch.setattr(host.os, "cpu_count", lambda: 4)
    monkeypatch.setattr(host.os, "sysconf", lambda name: 100 if name == "SC_CLK_TCK" else 4096)

    def read(path, **kwargs):
        value = files[path]
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(host, "_read_proc", read)
    times = iter([10.0, 12.0, 14.0, 16.0])
    return host.HostResourceProbe(clock=lambda: next(times))


def test_linux_units_guest_counters_and_cpu_deltas(monkeypatch):
    files = {
        "/proc/stat": "cpu 100 10 20 1000 50 5 5 10 40 2\n",
        "/proc/meminfo": "MemTotal: 10000 kB\nMemAvailable: 4000 kB\n",
        "/proc/self/stat": _process_stat(),
    }
    probe = _linux(monkeypatch, files)
    first = probe.sample()
    assert first == {
        "cpu_utilization_percent": None,
        "process_cpu_percent": None,
        "system_ram_total_bytes": 10000 * 1024,
        "system_ram_available_bytes": 4000 * 1024,
        "system_ram_used_bytes": 6000 * 1024,
        "process_rss_bytes": 23 * 4096,
        "process_vms_bytes": 1048576,
        "logical_cpu_count": 4,
    }
    files["/proc/stat"] = "cpu 140 10 30 1040 60 10 5 10 60 8\n"
    files["/proc/self/stat"] = _process_stat(250, 100)
    second = probe.sample()
    assert second["cpu_utilization_percent"] == pytest.approx(100 * 55 / 105)
    assert second["process_cpu_percent"] == 50
    assert probe.measurement_source == "linux_procfs"
    assert probe.unavailable_reason is None


@pytest.mark.parametrize("memory", ["MemTotal: 10000 kB\n", "MemTotal: 10000 kB\nMemAvailable: 20 MB\n"])
def test_missing_available_memory_is_not_fabricated_from_free(monkeypatch, memory):
    files = {
        "/proc/stat": OSError(),
        "/proc/meminfo": memory + "MemFree: 1000 kB\n",
        "/proc/self/stat": "malformed",
    }
    result = _linux(monkeypatch, files).sample()
    assert result["system_ram_total_bytes"] == 10000 * 1024
    for name in (
        "cpu_utilization_percent",
        "system_ram_available_bytes",
        "system_ram_used_bytes",
        "process_cpu_percent",
        "process_rss_bytes",
        "process_vms_bytes",
    ):
        assert result[name] is None


def test_all_linux_reads_failing_raises_and_recovery_restarts_baselines(monkeypatch):
    files = {path: OSError() for path in ("/proc/stat", "/proc/meminfo", "/proc/self/stat")}
    files["/proc/self/stat"] = _process_stat()
    probe = _linux(monkeypatch, files)
    probe.sample()
    files["/proc/self/stat"] = _process_stat(250, 100)
    assert probe.sample()["process_cpu_percent"] == 50
    files["/proc/self/stat"] = OSError()
    with pytest.raises(OSError):
        probe.sample()
    assert probe.unavailable_reason == "resource_probe_failed"
    files["/proc/self/stat"] = _process_stat()
    assert probe.sample()["process_cpu_percent"] is None
    assert probe.unavailable_reason is None


def test_non_ascii_process_name_preserves_numeric_counters(monkeypatch, tmp_path):
    path = tmp_path / "process_stat"
    path.write_bytes(_process_stat().replace("name with", "café with").encode("utf-8"))
    read_proc = host._read_proc

    def read(path_name, **kwargs):
        if path_name == "/proc/self/stat":
            return read_proc(str(path), **kwargs)
        raise OSError()

    monkeypatch.setattr(host, "_read_proc", read)
    monkeypatch.setattr(host.os, "sysconf", lambda name: 100 if name == "SC_CLK_TCK" else 4096)
    snapshot = host._LinuxReader().read()
    assert snapshot.process_seconds == 2.5
    assert snapshot.rss == 23 * 4096
    assert snapshot.vms == 1048576


def test_proc_reads_are_bounded_and_cpu_reads_only_first_line(tmp_path):
    path = tmp_path / "counter"
    path.write_bytes(b"cpu 1 2 3 4\n" + b"x" * (host._MAX_PROC_BYTES + 1))
    assert host._read_proc(str(path), first_line=True) == "cpu 1 2 3 4\n"
    with pytest.raises(ValueError, match="read limit"):
        host._read_proc(str(path))
    path.write_bytes(b"x" * (host._MAX_PROC_BYTES + 1))
    with pytest.raises(ValueError, match="read limit"):
        host._read_proc(str(path), first_line=True)


def _probe_with_snapshots(monkeypatch, snapshots, times=(10.0, 12.0, 14.0)):
    monkeypatch.setattr(host.os, "cpu_count", lambda: 4)
    values, clock = iter(snapshots), iter(times)
    probe = host.HostResourceProbe(clock=lambda: next(clock))
    probe._reader = SimpleNamespace(read=lambda: next(values))
    return probe


@pytest.mark.parametrize(
    "before,after,idle_before,idle_after",
    [
        ((100, 100), (90, 200), 100, 200),  # Individual counter resets, despite larger total.
        ((100, 100), (100, 100), 100, 100),  # Zero interval.
        ((100, 100), (110, 110), 100, 130),  # Idle delta exceeds total delta.
        ((100, 100), (110, 110), 100, 90),  # Idle counter reset.
        ((100, 100), (110, 110, 110), 100, 110),
    ],
)
def test_invalid_cpu_deltas_are_null(monkeypatch, before, after, idle_before, idle_after):
    probe = _probe_with_snapshots(
        monkeypatch,
        [
            host._Snapshot(cpu_times=before, idle_ticks=idle_before),
            host._Snapshot(cpu_times=after, idle_ticks=idle_after),
        ],
    )
    assert probe.sample()["cpu_utilization_percent"] is None
    assert probe.sample()["cpu_utilization_percent"] is None


@pytest.mark.parametrize("seconds,elapsed", [(9, 2), (30, 2), (12, 0), (float("nan"), 2)])
def test_invalid_process_cpu_deltas_are_null(monkeypatch, seconds, elapsed):
    probe = _probe_with_snapshots(
        monkeypatch,
        [
            host._Snapshot(process_seconds=10),
            host._Snapshot(process_seconds=seconds),
        ],
        times=(10, 10 + elapsed),
    )
    probe.sample()
    assert probe.sample()["process_cpu_percent"] is None


def test_counter_reset_reestablishes_baseline_and_process_can_exceed_100(monkeypatch):
    probe = _probe_with_snapshots(
        monkeypatch,
        [
            host._Snapshot(cpu_times=(100, 100), idle_ticks=100, process_seconds=10),
            host._Snapshot(cpu_times=(10, 10), idle_ticks=10, process_seconds=1),
            host._Snapshot(cpu_times=(20, 20), idle_ticks=20, process_seconds=5),
        ],
    )
    probe.sample()
    reset = probe.sample()
    assert reset["cpu_utilization_percent"] is None
    assert reset["process_cpu_percent"] is None
    recovered = probe.sample()
    assert recovered["cpu_utilization_percent"] == 50
    assert recovered["process_cpu_percent"] == 200


def test_samples_from_different_threads_share_cpu_baselines(monkeypatch):
    probe = _probe_with_snapshots(
        monkeypatch,
        [
            host._Snapshot(cpu_times=(100, 100), idle_ticks=100, process_seconds=10),
            host._Snapshot(cpu_times=(110, 130), idle_ticks=130, process_seconds=11),
        ],
    )
    primed, release = threading.Event(), threading.Event()

    def first_sample():
        result = probe.sample()
        primed.set()
        assert release.wait(2)
        return threading.get_ident(), result

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(first_sample)
        try:
            assert primed.wait(2)
            thread_id, result = pool.submit(lambda: (threading.get_ident(), probe.sample())).result(2)
        finally:
            release.set()
        first_id, initial = first.result(2)
    assert first_id != thread_id
    assert initial["cpu_utilization_percent"] is None
    assert result["cpu_utilization_percent"] == 25
    assert result["process_cpu_percent"] == 50


def test_process_change_and_cpu_count_change_reprime(monkeypatch):
    for changed in ("pid", "cpus"):
        probe = _probe_with_snapshots(
            monkeypatch,
            [
                host._Snapshot(cpu_times=(100, 100), idle_ticks=100, process_seconds=10),
                host._Snapshot(cpu_times=(110, 130), idle_ticks=130, process_seconds=11),
            ],
        )
        monkeypatch.setattr(host.os, "getpid", lambda: 10)
        probe.sample()
        if changed == "pid":
            monkeypatch.setattr(host.os, "getpid", lambda: 11)
        else:
            monkeypatch.setattr(host.os, "cpu_count", lambda: 8)
        result = probe.sample()
        assert result["cpu_utilization_percent"] is None
        assert result["process_cpu_percent"] is None


def test_inconsistent_memory_is_null(monkeypatch):
    probe = _probe_with_snapshots(monkeypatch, [host._Snapshot(total=100, available=110, rss=-1, vms=500)])
    result = probe.sample()
    assert result["system_ram_total_bytes"] == 100
    assert result["system_ram_available_bytes"] is None
    assert result["system_ram_used_bytes"] is None
    assert result["process_rss_bytes"] is None
    assert result["process_vms_bytes"] == 500


def test_unsupported_platform_does_not_load_native_libraries(monkeypatch):
    monkeypatch.setattr(host.sys, "platform", "unknown")
    monkeypatch.setattr(host.ctypes, "CDLL", lambda *a, **k: pytest.fail("Unexpected native load"))
    probe = host.HostResourceProbe()
    with pytest.raises(OSError):
        probe.sample()
    assert probe.unavailable_reason == "unsupported_platform"


class _NativeFunction:
    def __init__(self, function):
        self.function = function

    def __call__(self, *args):
        return self.function(*args)


def _native_library(**functions):
    return SimpleNamespace(**{name: _NativeFunction(function) for name, function in functions.items()})


def test_macos_native_buffers_units_and_host_right_release(monkeypatch):
    released = []

    def statistics(port, flavor, buffer, count):
        assert port == 41
        if flavor == 3:
            assert count._obj.value == 4
            buffer[:] = [100, 50, 200, 10]
        else:
            assert flavor == 2 and count._obj.value == 15
            buffer[0], buffer[2], buffer[14] = 100, 200, 25
        return 0

    def sysctl(name, value, size, new, new_size):
        assert name == b"hw.memsize" and size._obj.value == 8
        assert new is None and new_size == 0
        value._obj.value = 10_000_000
        return 0

    def process(pid, flavor, arg, buffer, size):
        assert flavor == 4 and arg == 0 and size == 96
        buffer._obj.resident_size = 123456
        buffer._obj.virtual_size = 987654
        return size

    library = _native_library(
        mach_host_self=lambda: 41,
        mach_task_self=lambda: 42,
        mach_port_deallocate=lambda task, port: released.append((task, port)) or 0,
        host_statistics=statistics,
        sysctlbyname=sysctl,
        proc_pidinfo=process,
    )
    monkeypatch.setattr(host.ctypes, "CDLL", lambda *a, **k: library)
    monkeypatch.setattr(host.os, "sysconf", lambda name: 16384)
    monkeypatch.setattr(host.time, "process_time", lambda: 1.25)
    sample = host._MacReader().read()
    assert sample.cpu_times == (100, 50, 200, 10) and sample.idle_ticks == 200
    assert sample.total == 10_000_000
    assert sample.available == (100 + 200) * 16384  # Speculative pages already in free.
    assert sample.rss == 123456 and sample.vms == 987654
    assert sample.process_seconds == 1.25
    assert released == [(42, 41)]


def test_macos_failed_or_short_native_results_are_not_zero_measurements(monkeypatch):
    library = _native_library(
        mach_host_self=lambda: 41,
        mach_task_self=lambda: 42,
        mach_port_deallocate=lambda *a: 0,
        host_statistics=lambda *a: 5,
        sysctlbyname=lambda *a: -1,
        proc_pidinfo=lambda *a: 32,
    )
    monkeypatch.setattr(host.ctypes, "CDLL", lambda *a, **k: library)
    monkeypatch.setattr(host.time, "process_time", lambda: 2.0)
    sample = host._MacReader().read()
    assert sample.cpu_times is None and sample.idle_ticks is None
    assert sample.total is None and sample.available is None
    assert sample.rss is None and sample.vms is None
    assert sample.process_seconds == 2.0


def _windows(monkeypatch, *, fail=False, groups=1):
    def set_time(pointer, ticks):
        pointer._obj.low = ticks & 0xFFFFFFFF
        pointer._obj.high = ticks >> 32

    def system_times(idle, kernel, user):
        for pointer, value in ((idle, 1 << 33), (kernel, (1 << 33) + 200), (user, 100)):
            set_time(pointer, value)
        return not fail

    def process_times(handle, creation, exit_time, kernel, user):
        assert handle == 0x1234567812345678
        set_time(kernel, 10_000_000)
        set_time(user, 20_000_000)
        return not fail

    def memory(buffer):
        assert buffer._obj.length == 64
        buffer._obj.total, buffer._obj.available = 100_000_000, 25_000_000
        return not fail

    def process_memory(handle, buffer, size):
        assert handle == 0x1234567812345678
        assert size == ctypes.sizeof(host._ProcessMemory)
        buffer._obj.rss, buffer._obj.commit = 123456, 987654
        return not fail

    kernel = _native_library(
        GetSystemTimes=system_times,
        GetProcessTimes=process_times,
        GlobalMemoryStatusEx=memory,
        GetCurrentProcess=lambda: 0x1234567812345678,
        GetActiveProcessorGroupCount=lambda: groups,
    )
    psapi = _native_library(GetProcessMemoryInfo=process_memory)
    monkeypatch.setattr(
        host.ctypes, "WinDLL", lambda name, **k: kernel if name == "kernel32" else psapi, raising=False
    )
    return host._WindowsReader(), kernel


def test_windows_native_filetimes_memory_and_pointer_width(monkeypatch):
    reader, kernel = _windows(monkeypatch)
    sample = reader.read()
    assert sample.cpu_times == (200, 100, 1 << 33)
    assert sample.idle_ticks == 1 << 33  # Idle is already included in kernel time.
    assert sample.process_seconds == 3.0
    assert sample.total == 100_000_000 and sample.available == 25_000_000
    assert sample.rss == 123456 and sample.vms == 987654
    assert kernel.GetCurrentProcess.restype is ctypes.c_void_p
    assert kernel.GetProcessTimes.argtypes[0] is ctypes.c_void_p


def test_windows_failed_native_calls_return_missing_fields(monkeypatch):
    reader, _ = _windows(monkeypatch, fail=True)
    assert reader.read() == host._Snapshot()


def test_windows_multigroup_cpu_is_not_mislabeled_as_whole_host(monkeypatch):
    reader, _ = _windows(monkeypatch, groups=2)
    sample = reader.read()
    assert sample.cpu_times is None and sample.idle_ticks is None
    assert sample.process_seconds == 3.0
    assert sample.rss == 123456
