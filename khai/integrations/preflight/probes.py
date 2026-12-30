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

from khai.core.contracts.worker_channels import MAX_GPU_TEXT_CHARS, MAX_GPUS, GpuInfo
from khai.core.errors import CapabilityError, ConflictError, KhaiError, ProviderError

_PROBE_TIMEOUT = 10
_PROBE_BYTES = 65536
_UUID = re.compile(r"GPU-[0-9a-fA-F-]+")
_VERSION = re.compile(r"[0-9]+(?:\.[0-9]+){1,3}")

# The GPUs a worker advertises when it registers: every field one GPU may leave unreported
GPU_INVENTORY_QUERY = ("nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits")
# The memory in use on each GPU: how a worker sees that a program it did not start runs there
GPU_USE_QUERY = ("nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits")
# An idle GPU keeps some memory for its driver, and a workstation's desktop a little more. A GPU with more
# than this in use has a program on it.
GPU_IN_USE_MIB = 2048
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


def require_free_gpus(
    devices: tuple[str, ...], *, probe: Callable[[tuple[str, ...]], str] = run_gpu_probe
) -> None:
    """``gpu_in_use`` when a program holds memory on one of ``devices`` (indexes, UUIDs or ``all``), more
    than ``GPU_IN_USE_MIB``. A GPU that reports no memory of its own counts as free: nothing can be told
    about it."""
    if not devices:
        return
    busy = {}
    for line in probe(GPU_USE_QUERY).splitlines():
        fields = [value.strip() for value in line.split(",")]
        if len(fields) != 3:
            raise ProviderError("gpu_inventory_invalid", "NVIDIA GPU inventory is invalid")
        index, uuid, used = fields
        if (devices == ("all",) or index in devices or uuid in devices) and used.isdigit():
            if int(used) > GPU_IN_USE_MIB:
                busy[index] = int(used)
    if busy:
        held = ", ".join(f"GPU {index} ({used / _MIB:.1f} GiB)" for index, used in busy.items())
        raise ConflictError(
            "gpu_in_use",
            f"A program that KHAI did not start uses memory on {held}",
            {"used_mib": busy},
            retryable=True,
        )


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
) -> tuple[GpuInfo, ...]:
    """Every GPU of this machine, by index, as a worker advertises them when it registers: its name and
    total memory as nvidia-smi lists them (``GPU_INVENTORY_QUERY``), read so that any field may be missing,
    from data-center GPUs to integrated ones.

    - A GPU whose memory nvidia-smi does not report has none of its own (DGX Spark's GB10, Jetson Thor and
      Orin use the system's): its memory is the system memory (``MEMINFO``'s ``MemTotal``), marked
      ``shared_memory``.
    - A GPU nvidia-smi gives no name (a Jetson's partial nvidia-smi) is named after its board
      (``BOARD_MODEL``), else ``NVIDIA GPU``. One that shares the system's memory has the name of its board
      before its own (``NVIDIA Jetson AGX Orin Developer Kit, Orin (nvgpu)``): a step can ask for the board.
    - Where nvidia-smi is missing or cannot list a GPU (a Jetson before JetPack 6), a Jetson
      (``TEGRA_RELEASE``, or a ``Jetson`` board) lists its one integrated GPU: the board model and the
      system memory.

    Otherwise the probe's error: ``nvidia_driver_missing`` or ``nvidia_driver_unavailable`` without a
    working driver, ``nvidia_gpu_unavailable`` when nothing lists a GPU, ``gpu_inventory_invalid`` for a
    listing that cannot be read.
    """
    try:
        raw = probe(GPU_INVENTORY_QUERY)
    except KhaiError:
        jetson = _jetson_gpu(read)
        if jetson is None:
            raise
        return (jetson,)
    gpus: list[GpuInfo] = []
    lines = [line for line in raw.splitlines() if line.strip()]
    if len(lines) > MAX_GPUS:
        raise ProviderError("gpu_inventory_invalid", "NVIDIA GPU inventory is invalid")
    for position, line in enumerate(lines):
        fields = [value.strip() for value in line.split(",")]
        if len(fields) < 3:
            raise ProviderError("gpu_inventory_invalid", "NVIDIA GPU inventory is invalid")
        index, name, memory = fields[0], ",".join(fields[1:-1]).strip(), fields[-1]
        if name.lower() in _NOT_REPORTED:
            name = _board_model(read) or "NVIDIA GPU"
        own = memory.isdigit()
        board = None if own else _board_model(read)
        if board and board.lower() not in name.lower():
            name = f"{board}, {name}"
        try:
            gpus.append(
                GpuInfo(
                    index=int(index) if index.isdigit() else position,
                    name=name[:MAX_GPU_TEXT_CHARS],
                    memory_mib=int(memory) if own else _system_memory_mib(read),
                    shared_memory=not own,
                )
            )
        except KhaiError:
            raise ProviderError("gpu_inventory_invalid", "NVIDIA GPU inventory is invalid") from None
    if len({gpu.index for gpu in gpus}) != len(gpus):
        raise ProviderError("gpu_inventory_invalid", "NVIDIA GPU inventory is invalid")
    if not gpus:
        jetson = _jetson_gpu(read)
        if jetson is None:
            raise CapabilityError("nvidia_gpu_unavailable", "No accessible NVIDIA GPU was reported")
        return (jetson,)
    return tuple(sorted(gpus, key=lambda gpu: gpu.index))


def _jetson_gpu(read: Callable[[Path], str | None]) -> GpuInfo | None:
    """A Jetson's one integrated GPU (its board model, the system memory it shares); None elsewhere."""
    model = _board_model(read)
    if read(TEGRA_RELEASE) is None and not (model and "jetson" in model.lower()):
        return None
    name = (model or "NVIDIA Jetson")[:MAX_GPU_TEXT_CHARS]
    return GpuInfo(index=0, name=name, memory_mib=_system_memory_mib(read), shared_memory=True)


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
