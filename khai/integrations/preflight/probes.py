# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only, bounded target GPU prerequisite probes; never install software."""

import os
import re
import selectors
import subprocess
import time
from collections.abc import Callable, Mapping

from khai.core.errors import CapabilityError, ProviderError

_PROBE_TIMEOUT = 10
_PROBE_BYTES = 65536
_UUID = re.compile(r"GPU-[0-9a-fA-F-]+")
_VERSION = re.compile(r"[0-9]+(?:\.[0-9]+){1,3}")


def run_gpu_probe(argv: tuple[str, ...]) -> str:
    """Run one fixed diagnostic with bounded output/time and sanitized errors."""
    try:
        process = subprocess.Popen(
            argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )
    except FileNotFoundError:
        code = "nvidia_driver_missing" if argv[0] == "nvidia-smi" else "nvidia_toolkit_missing"
        raise CapabilityError(code, "Install the required NVIDIA prerequisite explicitly") from None
    except OSError:
        raise ProviderError(
            "gpu_probe_unavailable", "Cannot execute the GPU prerequisite probe"
        ) from None
    assert process.stdout is not None
    deadline = time.monotonic() + _PROBE_TIMEOUT
    output = bytearray()
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not selector.select(remaining):
                    raise ProviderError("gpu_probe_timeout", "GPU prerequisite probe timed out")
                chunk = os.read(process.stdout.fileno(), min(8192, _PROBE_BYTES + 1 - len(output)))
                if not chunk:
                    break
                output.extend(chunk)
                if len(output) > _PROBE_BYTES:
                    raise ProviderError("gpu_probe_output_limit", "GPU prerequisite output is too large")
        try:
            status = process.wait(timeout=max(0.001, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            raise ProviderError("gpu_probe_timeout", "GPU prerequisite probe timed out") from None
        if status:
            code = (
                "nvidia_driver_unavailable" if argv[0] == "nvidia-smi" else "nvidia_toolkit_unavailable"
            )
            raise CapabilityError(code, "NVIDIA prerequisite is installed but not operational")
        try:
            return output.decode("utf-8")
        except UnicodeError:
            raise ProviderError(
                "gpu_probe_invalid_output", "GPU prerequisite output is invalid"
            ) from None
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()
        process.stdout.close()


def require_gpu_prerequisites(
    devices: tuple[str, ...],
    engine_info: Mapping,
    *,
    probe: Callable[[tuple[str, ...]], str] = run_gpu_probe,
) -> None:
    """Check host driver/inventory and configured NVIDIA Docker prerequisites.

    No GPU request means no NVIDIA probes. This verifies prerequisites, not CUDA
    compatibility of an arbitrary image; actual operation execution proves that.
    Explicit indices, full GPU UUIDs and ``all`` are supported; MIG selectors are
    rejected until their enumeration is implemented.
    """
    if not devices:
        return
    raw = probe(("nvidia-smi", "--query-gpu=index,uuid,driver_version", "--format=csv,noheader,nounits"))
    inventory: dict[str, str] = {}
    for line in raw.splitlines():
        fields = [value.strip() for value in line.split(",")]
        if (
            len(fields) != 3
            or not fields[0].isdigit()
            or _UUID.fullmatch(fields[1]) is None
            or _VERSION.fullmatch(fields[2]) is None
            or fields[0] in inventory
            or fields[1] in inventory
        ):
            raise ProviderError("gpu_inventory_invalid", "NVIDIA GPU inventory is invalid")
        inventory[fields[0]] = inventory[fields[1]] = fields[1]
    if not inventory:
        raise CapabilityError("nvidia_gpu_unavailable", "No accessible NVIDIA GPU was reported")
    if devices != ("all",):
        if any(device not in inventory for device in devices):
            raise CapabilityError("gpu_device_unavailable", "A requested NVIDIA GPU is not available")
        if len({inventory[device] for device in devices}) != len(devices):
            raise CapabilityError("duplicate_gpu_device", "GPU selectors reference the same device")
    probe(("nvidia-container-cli", "--version"))
    runtimes = engine_info.get("Runtimes")
    if not isinstance(runtimes, Mapping) or not isinstance(runtimes.get("nvidia"), Mapping):
        raise CapabilityError(
            "nvidia_runtime_not_configured", "Configure the NVIDIA runtime for Docker and recheck"
        )
