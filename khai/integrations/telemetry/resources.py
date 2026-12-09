# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded raw host/device probes; sampling never writes telemetry events.

``ResourceSampler`` reads CPU, RAM and GPU counters for the resource monitor's aggregates. The system
state readers below (``pressure_values``, ``meminfo``, ``diskstats``, ``posix_locks``, ``stuck_tasks``,
``snapshot``...) describe the machine for the logs: kernel pressure, pending writes, the disk's
counters, a folder's SQLite files and who holds their locks, tasks stuck in the kernel and every Python
thread's stack. They only read ``/proc`` and ``/sys``; a source they cannot read is reported in the
text, never raised.
"""

from __future__ import annotations

import asyncio
import csv
import io
import logging
import os
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from typing import Any

from khai.integrations.telemetry.host_resources import HostResourceProbe

_MAX_GPU_BYTES = 65536
_LOGGER = logging.getLogger(__name__)
_MAX_STUCK_TASKS = 40
_MAX_STACK_LINES = 400
# What SQLite's locks on a WAL database's -shm file mean, by byte offset (123 and later: readers).
_WAL_LOCKS = {"120": " (WAL write lock)", "121": " (checkpoint lock)", "122": " (recovery lock)"}
_last_logged: dict[str, float] = {}
_last_logged_lock = threading.Lock()


def _gpu_command(args: list[str], *, timeout: float, **kwargs: Any) -> subprocess.CompletedProcess[str]:
    """Read at most 64 KiB; drain no unbounded output into memory or disk."""
    started = time.monotonic()
    output = bytearray()
    stopped = threading.Event()
    process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
    assert process.stdout is not None
    descriptor = process.stdout.fileno()

    def read() -> None:
        try:
            while not stopped.is_set() and len(output) <= _MAX_GPU_BYTES:
                chunk = os.read(descriptor, _MAX_GPU_BYTES + 1 - len(output))
                if not chunk:
                    return
                output.extend(chunk)
        except OSError:
            return  # Main thread closed the pipe during timeout cleanup.

    reader = threading.Thread(target=read, name="khai-resource-gpu-read", daemon=True)
    try:
        reader.start()
        reader.join(timeout)
        oversized = len(output) > _MAX_GPU_BYTES
        if reader.is_alive() or oversized:
            if oversized:
                raise ValueError("GPU probe output exceeds limit")
            raise subprocess.TimeoutExpired(args, timeout)
        remaining = max(0.001, timeout - (time.monotonic() - started))
        process.wait(timeout=remaining)
        return subprocess.CompletedProcess(args, process.returncode, output.decode("utf-8", errors="replace"))
    finally:
        stopped.set()
        try:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=1)
        finally:
            process.stdout.close()
            reader.join(timeout=0.1)


@dataclass(frozen=True)
class GPUReading:
    """One visible device; null counters are unavailable, not zero."""

    uuid: str
    utilization_percent: float | None
    vram_used_bytes: float | None


@dataclass(frozen=True)
class ResourceSample:
    """An ephemeral sample consumed only by the resource monitor's aggregates."""

    host: dict[str, int | float | None] = field(default_factory=dict)
    gpu: tuple[GPUReading, ...] = ()
    host_source: str = "native_os"
    host_reason: str | None = None
    gpu_reason: str | None = None


class ResourceSampler:
    """Read raw measurements synchronously, without timers, stores or event sinks."""

    def __init__(
        self,
        *,
        gpu_timeout_seconds: float = 2,
        gpu_command: Callable[..., Any] = _gpu_command,
        host_probe: HostResourceProbe | None = None,
    ) -> None:
        if (
            isinstance(gpu_timeout_seconds, bool)
            or not isfinite(gpu_timeout_seconds)
            or not 0 < gpu_timeout_seconds <= 10
        ):
            raise ValueError("GPU sample timeout must be between zero and ten seconds")
        self._gpu_timeout = gpu_timeout_seconds
        self._gpu_command = gpu_command
        self._host_probe = host_probe if host_probe is not None else HostResourceProbe()

    def sample(self) -> ResourceSample:
        """Collect one host/device snapshot; invoke off the event loop."""
        host: dict[str, int | float | None] = {}
        try:
            host = self._host_probe.sample()
            host_reason = self._host_probe.unavailable_reason
        except (OSError, ValueError):
            host_reason = getattr(self._host_probe, "unavailable_reason", None) or "resource_probe_failed"
        gpu, gpu_reason = self._sample_gpu()
        return ResourceSample(
            host=host,
            gpu=gpu,
            host_source=getattr(self._host_probe, "measurement_source", "native_os"),
            host_reason=host_reason,
            gpu_reason=gpu_reason,
        )

    def _sample_gpu(self) -> tuple[tuple[GPUReading, ...], str | None]:
        try:
            response = self._gpu_command(
                [
                    "nvidia-smi",
                    "--query-gpu=uuid,utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=self._gpu_timeout,
                check=False,
            )
        except FileNotFoundError:
            return (), "nvidia_smi_unavailable"
        except subprocess.TimeoutExpired:
            return (), "gpu_probe_timeout"
        except ValueError:
            return (), "gpu_probe_oversized"
        except OSError:
            return (), "gpu_probe_failed"
        if len(response.stdout) > _MAX_GPU_BYTES:
            return (), "gpu_probe_oversized"
        if response.returncode != 0:
            return (), "gpu_probe_failed"
        readings: list[GPUReading] = []
        seen: set[str] = set()
        for row in csv.reader(io.StringIO(response.stdout)):
            if len(row) != 3:
                return (), "gpu_probe_invalid"
            uuid, utilization, used = (value.strip() for value in row)
            if not uuid or uuid in seen:
                return (), "gpu_probe_invalid"
            seen.add(uuid)
            percent = self._number(utilization)
            readings.append(
                GPUReading(
                    uuid=uuid,
                    utilization_percent=percent if percent is None or percent <= 100 else None,
                    vram_used_bytes=self._number(used, 1024 * 1024),
                )
            )
        return (tuple(readings), None) if readings else ((), "no_devices")

    @staticmethod
    def _number(value: str, multiplier: float = 1) -> float | None:
        try:
            number = float(value) * multiplier
            return number if isfinite(number) and number >= 0 else None
        except ValueError:
            return None


def _read(path: str | Path, limit: int = 1 << 20) -> str | None:
    try:
        with open(path, encoding="utf-8", errors="replace") as source:
            return source.read(limit)
    except OSError:
        return None


def pressure_values() -> dict[str, dict[str, float]]:
    """``/proc/pressure`` by ``<kind>.<some|full>`` (io, memory, cpu): ``avg10``, ``avg60`` and
    ``avg300`` in percent, ``total`` in seconds. Empty where the kernel has no pressure information."""
    values: dict[str, dict[str, float]] = {}
    for kind in ("io", "memory", "cpu"):
        for line in (_read(f"/proc/pressure/{kind}") or "").splitlines():
            parts = line.split()
            if not parts:
                continue
            fields: dict[str, float] = {}
            for item in parts[1:]:
                name, _, value = item.partition("=")
                try:
                    fields[name] = float(value) / 1e6 if name == "total" else float(value)
                except ValueError:
                    pass
            values[f"{kind}.{parts[0]}"] = fields
    return values


def pressure_text(values: dict[str, dict[str, float]] | None = None) -> str:
    values = pressure_values() if values is None else values
    if not values:
        return "unavailable"
    return "; ".join(
        f"{name} avg10={fields.get('avg10', '?')} avg60={fields.get('avg60', '?')} "
        f"total={fields.get('total', 0):.1f}s"
        for name, fields in values.items()
    )


def meminfo() -> dict[str, int]:
    """Selected ``/proc/meminfo`` values in KiB."""
    wanted = ("MemTotal", "MemAvailable", "Cached", "Dirty", "Writeback", "WritebackTmp", "SwapFree")
    values: dict[str, int] = {}
    for line in (_read("/proc/meminfo") or "").splitlines():
        name, _, rest = line.partition(":")
        if name in wanted:
            try:
                values[name] = int(rest.split()[0])
            except (IndexError, ValueError):
                pass
    return values


def memory_text(values: dict[str, int] | None = None) -> str:
    values = meminfo() if values is None else values
    return " ".join(f"{name}={value / 1024:.0f}MiB" for name, value in values.items()) or "unavailable"


def writeback_limits() -> dict[str, int]:
    """The kernel's write-back limits (``vm.dirty_*``); a limit it does not show is left out."""
    limits = {}
    for name in ("dirty_ratio", "dirty_background_ratio", "dirty_bytes", "dirty_background_bytes"):
        try:
            limits[name] = int((_read(f"/proc/sys/vm/{name}") or "").strip())
        except ValueError:
            pass
    return limits


def dirty_limit_bytes(memory: dict[str, int], limits: dict[str, int]) -> int | None:
    """Pending writes (``Dirty`` + ``Writeback``) at which the kernel makes writers wait: ``dirty_bytes``,
    else ``dirty_ratio`` percent of the available memory (an approximation of the kernel's own base)."""
    if limits.get("dirty_bytes"):
        return limits["dirty_bytes"]
    if "dirty_ratio" in limits and "MemAvailable" in memory:
        return memory["MemAvailable"] * 1024 * limits["dirty_ratio"] // 100
    return None


def _devices(path: Path) -> list[str]:
    """The block device holding ``path`` (``major:minor``) and, for a partition, its disk."""
    try:
        device = os.stat(path).st_dev
    except OSError:
        return []
    numbers = f"{os.major(device)}:{os.minor(device)}"
    found = [numbers]
    try:
        real = Path(os.path.realpath(f"/sys/dev/block/{numbers}"))
        if (real / "partition").exists():
            parent = (_read(real.parent / "dev") or "").strip()
            if parent:
                found.append(parent)
    except OSError:
        pass
    return found


def diskstats(path: Path) -> dict[str, dict[str, Any]]:
    """``/proc/diskstats`` counters for the device(s) holding ``path``, keyed by ``major:minor``."""
    wanted = _devices(path)
    stats: dict[str, dict[str, Any]] = {}
    for line in (_read("/proc/diskstats") or "").splitlines():
        fields = line.split()
        if len(fields) < 14 or f"{fields[0]}:{fields[1]}" not in wanted:
            continue
        try:
            numbers = [int(value) for value in fields[3:14]]
        except ValueError:
            continue
        stats[f"{fields[0]}:{fields[1]}"] = {
            "name": fields[2],
            "writes": numbers[4],
            "sectors_written": numbers[6],
            "write_ms": numbers[7],
            "in_flight": numbers[8],
            "io_ms": numbers[9],
        }
    return stats


def disk_rates(before: dict[str, dict[str, Any]], after: dict[str, dict[str, Any]], seconds: float) -> str:
    """Each device's write rate, busy share, average write time and writes in flight between two
    ``diskstats`` readings ``seconds`` apart."""
    parts = []
    for key, value in after.items():
        old = before.get(key)
        if old is None or seconds <= 0:
            continue
        writes = value["writes"] - old["writes"]
        written = (value["sectors_written"] - old["sectors_written"]) * 512 / 2**20
        busy = (value["io_ms"] - old["io_ms"]) / (seconds * 1000) * 100
        wait = (value["write_ms"] - old["write_ms"]) / writes if writes > 0 else 0.0
        parts.append(
            f"{value['name']} write {written / seconds:.1f} MiB/s, busy {busy:.0f}%, "
            f"avg write {wait:.1f} ms, in_flight {value['in_flight']}"
        )
    return "; ".join(parts) or "unavailable"


def _files_text(paths: Sequence[Path]) -> str:
    parts = []
    for path in paths:
        try:
            details = os.stat(path)
        except OSError as error:
            parts.append(f"{path.name}=({error.strerror})")
            continue
        changed = time.strftime("%H:%M:%S", time.localtime(details.st_mtime))
        parts.append(f"{path.name}={details.st_size}B@{changed}")
    return " ".join(parts) or "none"


def _command(pid: str) -> str:
    comm = (_read(f"/proc/{pid}/comm") or "?").strip()
    return f"{pid}({comm})"


def posix_locks(paths: Sequence[Path]) -> list[str]:
    """``/proc/locks`` entries on ``paths`` (SQLite takes POSIX locks): who holds or waits for them."""
    inodes = {}
    for path in paths:
        try:
            details = os.stat(path)
        except OSError:
            continue
        key = f"{os.major(details.st_dev):02x}:{os.minor(details.st_dev):02x}:{details.st_ino}"
        inodes[key] = path.name
    found = []
    for line in (_read("/proc/locks") or "").splitlines():
        fields = line.split()
        # "1: POSIX  ADVISORY  WRITE 1234 fd:01:567 1073741824 1073741825"; a waiter has "->" first.
        offset = 1 if len(fields) > 1 and fields[1] == "->" else 0
        if len(fields) < 8 + offset:
            continue
        name = inodes.get(fields[5 + offset])
        if name is not None:
            waiting = "waits for " if offset else ""
            meaning = _WAL_LOCKS.get(fields[6 + offset], "") if name.endswith("-shm") else ""
            found.append(
                f"{name}: {_command(fields[4 + offset])} {waiting}{fields[3 + offset]} "
                f"{fields[1 + offset]} bytes {fields[6 + offset]}-{fields[7 + offset]}{meaning}"
            )
    return found


def open_by(paths: Sequence[Path]) -> list[str]:
    """Other processes with one of ``paths`` open (only processes this account may inspect)."""
    targets = {str(path) for path in paths}
    own = str(os.getpid())
    found = []
    try:
        pids = [entry for entry in os.listdir("/proc") if entry.isdigit() and entry != own]
    except OSError:
        return found
    for pid in pids:
        try:
            for fd in os.listdir(f"/proc/{pid}/fd"):
                try:
                    target = os.readlink(f"/proc/{pid}/fd/{fd}")
                except OSError:
                    continue
                if target in targets:
                    found.append(f"{_command(pid)} has {Path(target).name}")
        except OSError:
            continue
    return found


def stuck_tasks(limit: int = _MAX_STUCK_TASKS) -> list[str]:
    """Threads in uninterruptible sleep (state D: usually waiting for the disk), with their wait channel."""
    found = []
    try:
        pids = [entry for entry in os.listdir("/proc") if entry.isdigit()]
    except OSError:
        return found
    for pid in pids:
        try:
            tids = os.listdir(f"/proc/{pid}/task")
        except OSError:
            continue
        for tid in tids:
            stat = _read(f"/proc/{pid}/task/{tid}/stat", 4096)
            if not stat or ")" not in stat:
                continue
            comm = stat[stat.find("(") + 1 : stat.rfind(")")]
            state = stat[stat.rfind(")") + 2 : stat.rfind(")") + 3]
            if state != "D":
                continue
            wchan = (_read(f"/proc/{pid}/task/{tid}/wchan", 256) or "?").strip() or "?"
            found.append(f"pid={pid} tid={tid} {comm} wchan={wchan}")
            if len(found) >= limit:
                found.append("(more not listed)")
                return found
    return found


def thread_stacks() -> str:
    """Every Python thread's stack in this process, innermost frame last."""
    names = {thread.ident: thread.name for thread in threading.enumerate()}
    lines = []
    for ident, frame in sys._current_frames().items():
        lines.append(f"--- thread {names.get(ident, '?')} ({ident})")
        lines.extend(line.rstrip() for line in traceback.format_stack(frame))
    if len(lines) > _MAX_STACK_LINES:
        lines = lines[:_MAX_STACK_LINES] + ["(stacks truncated)"]
    return "\n".join(lines)


def asyncio_tasks(loop: asyncio.AbstractEventLoop | None = None) -> str:
    """The event loop's pending tasks and where each is suspended; call it on the loop's thread."""
    try:
        tasks = asyncio.all_tasks(loop)
    except RuntimeError:
        return "no running event loop"
    lines = []
    for task in sorted(tasks, key=lambda item: item.get_name()):
        frames = task.get_stack(limit=3)
        where = " <- ".join(f"{frame.f_code.co_name}:{frame.f_lineno}" for frame in frames) or "?"
        lines.append(f"{task.get_name()} {getattr(task.get_coro(), '__qualname__', '?')} at {where}")
    return "\n".join(lines) or "none"


def state_files(*directories: Path) -> list[Path]:
    """The SQLite databases of the folders with their ``-wal``/``-shm`` companions."""
    found: list[Path] = []
    for directory in dict.fromkeys(directories):
        try:
            found.extend(
                sorted(path for path in directory.iterdir() if ".sqlite" in path.name or path.suffix == ".db")
            )
        except OSError:
            continue
    return found


def snapshot(watched: Path, files: Iterable[Path] = (), *, stacks: bool = False) -> str:
    """A multi-line description of the machine now, for the folder ``watched`` and its ``files``:
    kernel pressure, memory and pending writes, the write-back limits, the disk's counters, the load,
    the files with who holds and who else has them open, tasks stuck in the kernel and, with
    ``stacks``, every Python thread's stack."""
    files = tuple(files)
    started = time.monotonic()
    disk = "; ".join(
        f"{value['name']} in_flight={value['in_flight']} writes={value['writes']} "
        f"written={value['sectors_written'] * 512 / 2**30:.1f}GiB write_ms={value['write_ms']} "
        f"io_ms={value['io_ms']}"
        for value in diskstats(watched).values()
    )
    limits = " ".join(f"{name}={value}" for name, value in writeback_limits().items())
    sections = [
        f"pressure: {pressure_text()}",
        f"memory: {memory_text()}",
        f"writeback limits: {limits or 'unavailable'}",
        f"disk of {watched}: {disk or 'unavailable'}",
        f"loadavg: {(_read('/proc/loadavg') or '?').strip()}",
    ]
    if files:
        sections.append(f"files: {_files_text(files)}")
        sections.append("sqlite locks: " + ("; ".join(posix_locks(files)) or "none"))
        sections.append("also open by: " + ("; ".join(open_by(files)) or "nobody else"))
    sections.append("tasks waiting on the disk (D state): " + ("; ".join(stuck_tasks()) or "none"))
    if stacks:
        sections.append("python threads:\n" + thread_stacks())
    sections.append(f"(snapshot took {time.monotonic() - started:.2f} s)")
    return "\n".join(sections)


def log_snapshot(
    reason: str, watched: Path, *, detail: str = "", every: float = 30, stacks: bool = False
) -> None:
    """Log a ``snapshot`` of ``watched`` and its SQLite files for ``reason`` (with ``detail``) at
    WARNING, at most once per ``every`` seconds per reason. Blocking: call it off the event loop."""
    now = time.monotonic()
    with _last_logged_lock:
        last = _last_logged.get(reason)
        if last is not None and now - last < every:
            return
        _last_logged[reason] = now
    try:
        text = snapshot(watched, state_files(watched), stacks=stacks)
    except Exception as error:  # diagnostics never change behaviour
        text = f"snapshot failed: {error!r}"
    _LOGGER.warning("System snapshot (%s%s):\n%s", reason, f"; {detail}" if detail else "", text)
