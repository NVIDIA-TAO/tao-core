# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only, bounded target GPU prerequisite probes; never install software."""

import os
import re
import selectors
import subprocess
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from khai.core.contracts.workers import MAX_READINESS_ERROR_CHARS
from khai.core.errors import CapabilityError, KhaiError, ProviderError

_PROBE_TIMEOUT = 10
_PROBE_BYTES = 65536
_UUID = re.compile(r"GPU-[0-9a-fA-F-]+")
_VERSION = re.compile(r"[0-9]+(?:\.[0-9]+){1,3}")

# The GPUs a worker reports in its readiness check: every field one GPU may leave unreported
GPU_INVENTORY_QUERY = ("nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits")
MAX_GPUS = 64  # a listing of more GPUs than this reads as invalid, not real
MAX_GPU_TEXT_CHARS = 128  # a GPU's model name is kept to this many printable characters
# What nvidia-smi prints for a value a GPU does not report (an integrated GPU's memory; most fields of a
# Jetson's partial nvidia-smi)
_NOT_REPORTED = frozenset(
    {"", "n/a", "[n/a]", "not supported", "[not supported]", "unknown error", "[unknown error]"}
    | {"insufficient permissions", "[insufficient permissions]"}
)
MEMINFO = Path("/proc/meminfo")  # MemTotal: the system memory an integrated GPU shares
BOARD_MODEL = Path("/proc/device-tree/model")  # a Jetson's board, e.g. NVIDIA Jetson AGX Orin Developer Kit
TEGRA_RELEASE = Path("/etc/nv_tegra_release")  # present on a Jetson (L4T)
_MIB = 1024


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


def read_system_file(path: Path) -> str | None:
    """A small system file's text (``/proc``, ``/etc``), or None when it cannot be read."""
    try:
        with path.open("rb") as file:
            return file.read(_PROBE_BYTES).decode("utf-8", "replace")
    except OSError:
        return None


def gpu_inventory(
    probe: Callable[[tuple[str, ...]], str] = run_gpu_probe,
    read: Callable[[Path], str | None] = read_system_file,
) -> tuple[list[dict[str, Any]], str | None]:
    """The worker's GPU inventory for a readiness reply: ``[{index, model, memory_mb}]`` as
    ``nvidia-smi --query-gpu=index,name,memory.total`` reports them (``GPU_INVENTORY_QUERY``), read
    so that any field may be missing, from data-center GPUs to integrated ones.

    - A GPU whose memory nvidia-smi does not report has none of its own (DGX Spark's GB10, Jetson
      Thor and Orin use the system's): its memory is the system memory (``MEMINFO``'s ``MemTotal``).
    - A GPU nvidia-smi gives no name (a Jetson's partial nvidia-smi) is named after its board
      (``BOARD_MODEL``), else ``NVIDIA GPU``.
    - Where nvidia-smi is missing or cannot list a GPU (a Jetson before JetPack 6), a Jetson
      (``TEGRA_RELEASE``, or a ``Jetson`` board) lists its one integrated GPU: the board model and
      the system memory.

    Never raises: a probe error or an unreadable listing gives ``([], why)`` — the reply's
    ``gpu_probe_error``, the failed probe's ``code: message`` (``nvidia_driver_missing`` or
    ``nvidia_driver_unavailable`` without a working driver, ``nvidia_gpu_unavailable`` when nothing
    lists a GPU, ``gpu_inventory_invalid`` for a listing that cannot be read).
    """
    try:
        raw = probe(GPU_INVENTORY_QUERY)
    except KhaiError as error:
        jetson = _jetson_gpu(read)
        if jetson is not None:
            return [jetson], None
        return [], f"{error.code}: {error.message}"[:MAX_READINESS_ERROR_CHARS]
    gpus = _inventory(raw, read)
    if gpus is None:
        return [], "gpu_inventory_invalid: NVIDIA GPU inventory is invalid"
    if not gpus:
        jetson = _jetson_gpu(read)
        if jetson is None:
            return [], "nvidia_gpu_unavailable: No accessible NVIDIA GPU was reported"
        return [jetson], None
    return gpus, None


def _inventory(raw: str, read: Callable[[Path], str | None]) -> list[dict[str, Any]] | None:
    """The GPUs of one ``GPU_INVENTORY_QUERY`` listing, by index; None when it cannot be read."""
    lines = [line for line in raw.splitlines() if line.strip()]
    if len(lines) > MAX_GPUS:
        return None
    gpus = []
    for position, line in enumerate(lines):
        fields = [value.strip() for value in line.split(",")]
        if len(fields) < 3:
            return None
        index, name, memory = fields[0], ",".join(fields[1:-1]).strip(), fields[-1]
        if name.lower() in _NOT_REPORTED:
            name = _board_model(read) or "NVIDIA GPU"
        if not name or not name.isprintable():
            return None
        shared = not memory.isdigit()  # no memory of its own: the GPU shares the system's
        memory_mb = int(memory) if memory.isdigit() else (_system_memory_mib(read) or 0)
        gpus.append(
            {
                "index": int(index) if index.isdigit() else position,
                "model": name[:MAX_GPU_TEXT_CHARS],
                "memory_mb": memory_mb,
                **({"shared_memory": True} if shared else {}),
            }
        )
    if len({gpu["index"] for gpu in gpus}) != len(gpus):
        return None
    return sorted(gpus, key=lambda gpu: gpu["index"])


def _jetson_gpu(read: Callable[[Path], str | None]) -> dict[str, Any] | None:
    """A Jetson's one integrated GPU (its board model, the system memory it shares); None elsewhere."""
    model = _board_model(read)
    if read(TEGRA_RELEASE) is None and not (model and "jetson" in model.lower()):
        return None
    return {
        "index": 0,
        "model": (model or "NVIDIA Jetson")[:MAX_GPU_TEXT_CHARS],
        "memory_mb": _system_memory_mib(read) or 0,
        "shared_memory": True,
    }


def _board_model(read: Callable[[Path], str | None]) -> str | None:
    """The device tree's board model (a Jetson's), printable; None without one."""
    model = (read(BOARD_MODEL) or "").replace("\x00", "").strip()
    return model if model and model.isprintable() else None


def _system_memory_mib(read: Callable[[Path], str | None]) -> int | None:
    """The system memory in MiB (``MemTotal``), or None when it cannot be read."""
    for line in (read(MEMINFO) or "").splitlines():
        name, _, value = line.partition(":")
        if name.strip() == "MemTotal":
            amount, _, unit = value.strip().partition(" ")
            if amount.isdigit() and unit.strip().lower() == "kb":
                return int(amount) // _MIB
    return None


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
