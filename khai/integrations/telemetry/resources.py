# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded raw host/device probes; sampling never writes telemetry events."""

from __future__ import annotations

import csv
import io
import os
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from math import isfinite
from typing import Any

from khai.integrations.telemetry.host_resources import HostResourceProbe

_MAX_GPU_BYTES = 65536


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
