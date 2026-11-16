# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host resource measurements using the standard library and native OS interfaces.

CPU percentages use consecutive samples from this probe, regardless of the calling
thread. Process CPU uses one logical CPU as 100%. RAM used is total minus available;
on macOS available means free plus inactive pages. Windows VMS is process commit
charge (the historical Windows ``vms`` convention), not reserved address space.
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any

_MAX_PROC_BYTES = 65536


@dataclass
class _Snapshot:
    cpu_times: tuple[int, ...] | None = None
    idle_ticks: int | None = None
    total: int | None = None
    available: int | None = None
    process_seconds: float | None = None
    rss: int | None = None
    vms: int | None = None


def _read_proc(path: str, *, first_line: bool = False) -> str:
    with Path(path).open("rb") as source:
        data = source.readline(_MAX_PROC_BYTES + 1) if first_line else source.read(_MAX_PROC_BYTES + 1)
    if len(data) > _MAX_PROC_BYTES:
        raise ValueError("Resource counter exceeds read limit")
    # The ignored process-name field may contain arbitrary bytes; counters are ASCII.
    return data.decode("ascii", errors="surrogateescape")


def _nonnegative(value: int | None) -> int | None:
    return value if value is not None and value >= 0 else None


class _LinuxReader:
    def read(self) -> _Snapshot:
        result = _Snapshot()
        try:
            fields = _read_proc("/proc/stat", first_line=True).split()
            if len(fields) < 5 or fields[0] != "cpu":
                raise ValueError("Invalid aggregate CPU counters")
            # guest/guest_nice are already included in user/nice; do not count twice.
            counters = tuple(int(value) for value in fields[1:9])
            if any(value < 0 for value in counters):
                raise ValueError("Negative CPU counters")
            result.cpu_times = counters
            result.idle_ticks = counters[3] + (counters[4] if len(counters) > 4 else 0)
        except (OSError, ValueError):
            pass
        try:
            for line in _read_proc("/proc/meminfo").splitlines():
                fields = line.split()
                if fields and fields[0] in {"MemTotal:", "MemAvailable:"}:
                    if len(fields) != 3 or fields[2] != "kB":
                        continue
                    value = _nonnegative(int(fields[1]))
                    if value is not None:
                        if fields[0] == "MemTotal:":
                            result.total = value * 1024
                        else:
                            result.available = value * 1024
        except (OSError, ValueError):
            pass
        try:
            # comm may contain spaces and parentheses; the final ')' precedes state.
            text = _read_proc("/proc/self/stat")
            _, separator, tail = text.rpartition(")")
            fields = tail.split()
            if not separator or len(fields) < 22:
                raise ValueError("Invalid process counters")
            user, system = int(fields[11]), int(fields[12])  # fields 14, 15
            ticks = os.sysconf("SC_CLK_TCK")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if ticks > 0 and min(user, system) >= 0:
                result.process_seconds = (user + system) / ticks
            result.vms = _nonnegative(int(fields[20]))  # field 23: bytes
            rss_pages = _nonnegative(int(fields[21]))  # field 24: pages
            if rss_pages is not None and page_size > 0:
                result.rss = rss_pages * page_size
        except (OSError, ValueError):
            pass
        return result


def _bind(library: Any, name: str, result: Any, *arguments: Any) -> Any:
    function = getattr(library, name)
    function.restype = result
    function.argtypes = list(arguments)
    return function


class _MacTaskInfo(ctypes.Structure):
    # PROC_PIDTASKINFO: six 64-bit quantities followed by twelve 32-bit counters.
    _fields_ = [
        ("virtual_size", ctypes.c_uint64),
        ("resident_size", ctypes.c_uint64),
        ("total_user", ctypes.c_uint64),
        ("total_system", ctypes.c_uint64),
        ("threads_user", ctypes.c_uint64),
        ("threads_system", ctypes.c_uint64),
        ("other_counters", ctypes.c_int32 * 12),
    ]


class _MacReader:
    def __init__(self) -> None:
        library = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
        uint = ctypes.c_uint32
        self._host_self = _bind(library, "mach_host_self", uint)
        self._task_self = _bind(library, "mach_task_self", uint)
        self._deallocate = _bind(library, "mach_port_deallocate", ctypes.c_int, uint, uint)
        self._statistics = _bind(
            library,
            "host_statistics",
            ctypes.c_int,
            uint,
            ctypes.c_int,
            ctypes.POINTER(uint),
            ctypes.POINTER(uint),
        )
        self._sysctl = _bind(
            library,
            "sysctlbyname",
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p,
            ctypes.c_size_t,
        )
        self._process = _bind(
            library,
            "proc_pidinfo",
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_int,
        )

    def read(self) -> _Snapshot:
        result = _Snapshot()
        host = self._host_self()
        if host:
            try:
                # HOST_CPU_LOAD_INFO, CPU_STATE: user, system, idle, nice.
                cpu = (ctypes.c_uint32 * 4)()
                count = ctypes.c_uint32(len(cpu))
                if self._statistics(host, 3, cpu, ctypes.byref(count)) == 0 and count.value == 4:
                    result.cpu_times = tuple(cpu)
                    result.idle_ticks = cpu[2]
                # HOST_VM_INFO has fifteen 32-bit fields; only the page counts are used.
                vm = (ctypes.c_uint32 * 15)()
                count = ctypes.c_uint32(len(vm))
                if self._statistics(host, 2, vm, ctypes.byref(count)) == 0 and count.value >= 4:
                    page_size = os.sysconf("SC_PAGE_SIZE")
                    if page_size > 0:
                        result.available = (vm[0] + vm[2]) * page_size
            finally:
                # mach_host_self acquires a send right on every call.
                self._deallocate(self._task_self(), host)
        total = ctypes.c_uint64()
        size = ctypes.c_size_t(ctypes.sizeof(total))
        if self._sysctl(b"hw.memsize", ctypes.byref(total), ctypes.byref(size), None, 0) == 0:
            if size.value == ctypes.sizeof(total):
                result.total = total.value
        process = _MacTaskInfo()
        size_bytes = ctypes.sizeof(process)
        if self._process(os.getpid(), 4, 0, ctypes.byref(process), size_bytes) == size_bytes:
            result.rss = process.resident_size
            result.vms = process.virtual_size
        # Python's process_time uses the native process CPU clock, including all threads.
        result.process_seconds = time.process_time()
        return result


class _FileTime(ctypes.Structure):
    _fields_ = [("low", ctypes.c_uint32), ("high", ctypes.c_uint32)]

    @property
    def ticks(self) -> int:
        return (self.high << 32) | self.low


class _MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_uint32),
        ("load", ctypes.c_uint32),
        ("total", ctypes.c_uint64),
        ("available", ctypes.c_uint64),
        ("total_pagefile", ctypes.c_uint64),
        ("available_pagefile", ctypes.c_uint64),
        ("total_virtual", ctypes.c_uint64),
        ("available_virtual", ctypes.c_uint64),
        ("available_extended", ctypes.c_uint64),
    ]


class _ProcessMemory(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint32),
        ("page_faults", ctypes.c_uint32),
        ("peak_rss", ctypes.c_size_t),
        ("rss", ctypes.c_size_t),
        ("peak_paged_pool", ctypes.c_size_t),
        ("paged_pool", ctypes.c_size_t),
        ("peak_nonpaged_pool", ctypes.c_size_t),
        ("nonpaged_pool", ctypes.c_size_t),
        ("commit", ctypes.c_size_t),
        ("peak_commit", ctypes.c_size_t),
    ]


class _WindowsReader:
    def __init__(self) -> None:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        pointer = ctypes.POINTER(_FileTime)
        self._system_times = _bind(kernel, "GetSystemTimes", ctypes.c_int, pointer, pointer, pointer)
        self._process_times = _bind(
            kernel,
            "GetProcessTimes",
            ctypes.c_int,
            ctypes.c_void_p,
            pointer,
            pointer,
            pointer,
            pointer,
        )
        self._memory = _bind(kernel, "GlobalMemoryStatusEx", ctypes.c_int, ctypes.POINTER(_MemoryStatus))
        self._current_process = _bind(kernel, "GetCurrentProcess", ctypes.c_void_p)
        self._process_memory = _bind(
            psapi,
            "GetProcessMemoryInfo",
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.POINTER(_ProcessMemory),
            ctypes.c_uint32,
        )
        self._group_count = _bind(kernel, "GetActiveProcessorGroupCount", ctypes.c_uint16)

    def read(self) -> _Snapshot:
        result = _Snapshot()
        idle, kernel, user = _FileTime(), _FileTime(), _FileTime()
        # GetSystemTimes covers just the calling thread's group on multi-group hosts.
        if self._group_count() == 1 and self._system_times(
            ctypes.byref(idle),
            ctypes.byref(kernel),
            ctypes.byref(user),
        ):
            if kernel.ticks >= idle.ticks:
                result.cpu_times = (kernel.ticks - idle.ticks, user.ticks, idle.ticks)
                result.idle_ticks = idle.ticks
        memory = _MemoryStatus()
        memory.length = ctypes.sizeof(memory)
        if self._memory(ctypes.byref(memory)):
            result.total, result.available = memory.total, memory.available
        handle = self._current_process()  # Pseudo-handle: must not be closed.
        creation, exit_time, kernel, user = (_FileTime() for _ in range(4))
        if self._process_times(
            handle,
            ctypes.byref(creation),
            ctypes.byref(exit_time),
            ctypes.byref(kernel),
            ctypes.byref(user),
        ):
            result.process_seconds = (kernel.ticks + user.ticks) / 10_000_000
        process = _ProcessMemory()
        process.size = ctypes.sizeof(process)
        if self._process_memory(handle, ctypes.byref(process), process.size):
            result.rss, result.vms = process.rss, process.commit
        return result


class HostResourceProbe:
    """Sample host CPU/RAM and this process without optional dependencies.

    Unavailable individual measurements are ``None``. The first CPU percentages,
    counter resets and invalid deltas are also ``None``. If no resource counters
    can be read, ``sample`` raises ``OSError`` and sets ``unavailable_reason``.
    Native calls use fixed-size buffers; Linux reads at most 64 KiB per proc file.
    No commands, network calls, polling or subprocesses are started.
    """

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._reader: _LinuxReader | _MacReader | _WindowsReader | None = None
        self._lock = threading.Lock()
        self._previous: tuple[_Snapshot, float, int | None, int] | None = None
        self._platform = sys.platform
        self.measurement_source = {
            "linux": "linux_procfs",
            "darwin": "macos_native",
            "win32": "windows_native",
        }.get(self._platform, "native_os")
        self.unavailable_reason: str | None = None

    def sample(self) -> dict[str, int | float | None]:
        """Return one sample; serialize reads and baselines across worker threads."""
        with self._lock:
            self.unavailable_reason = None
            try:
                if self._reader is None:
                    readers = {"linux": _LinuxReader, "darwin": _MacReader, "win32": _WindowsReader}
                    if self._platform not in readers:
                        self.unavailable_reason = "unsupported_platform"
                        raise OSError("Host resource platform is unsupported")
                    self._reader = readers[self._platform]()
                current = self._reader.read()
            except (OSError, ValueError, AttributeError):
                self._previous = None
                self.unavailable_reason = self.unavailable_reason or "resource_probe_failed"
                raise OSError("Native host resource probe failed") from None
            if all(value is None for value in vars(current).values()):
                self._previous = None
                self.unavailable_reason = "resource_probe_failed"
                raise OSError("No host resource counters are available")
            now, pid = self._clock(), os.getpid()
            cpus = os.cpu_count()
            cpus = cpus if cpus is not None and cpus > 0 else None
            cpu_percent = process_percent = None
            if self._previous is not None:
                previous, then, previous_cpus, previous_pid = self._previous
                if previous_pid == pid and previous_cpus == cpus:
                    cpu_percent = self._cpu_percent(previous, current)
                    before, after = previous.process_seconds, current.process_seconds
                    if before is not None and after is not None and now > then:
                        percent = 100 * (after - before) / (now - then)
                        if isfinite(percent) and 0 <= percent and (cpus is None or percent <= 100 * cpus):
                            process_percent = percent
            self._previous = (current, now, cpus, pid)
            total, available = _nonnegative(current.total), _nonnegative(current.available)
            if total == 0:
                total = None
            if total is not None and available is not None and available > total:
                available = None
            return {
                "cpu_utilization_percent": cpu_percent,
                "system_ram_total_bytes": total,
                "system_ram_available_bytes": available,
                "system_ram_used_bytes": total - available
                if total is not None and available is not None
                else None,
                "process_cpu_percent": process_percent,
                "process_rss_bytes": _nonnegative(current.rss),
                "process_vms_bytes": _nonnegative(current.vms),
                "logical_cpu_count": cpus,
            }

    @staticmethod
    def _cpu_percent(previous: _Snapshot, current: _Snapshot) -> float | None:
        before, after = previous.cpu_times, current.cpu_times
        if before is None or after is None or len(before) != len(after):
            return None
        if previous.idle_ticks is None or current.idle_ticks is None:
            return None
        deltas = [end - start for start, end in zip(before, after)]
        total = sum(deltas)
        idle = current.idle_ticks - previous.idle_ticks
        if total <= 0 or any(value < 0 for value in deltas) or not 0 <= idle <= total:
            return None
        return 100 * (total - idle) / total
