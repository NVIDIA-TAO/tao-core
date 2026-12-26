# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Registration identity for worker-initiated host connections, and the GPUs a worker offers.

Presence identifies a connected worker, not Project/container readiness or authentication.
Transport security and connection ownership are implemented by providers.

Registration version 2 added the worker's GPUs (``gpus``, or ``gpu_error`` when it could list none),
which the host plans and routes by: a plan runs on a worker that has a GPU of its type
(``has_gpu_type``, by ``gpu_matches``). Version 3 added the worker's machine (``machine_id``,
``machine_identity``), by which the host tells a worker on its own machine. Version 4 added whether the worker
can run the scripts of agents (``sandbox_error``). Peers of different versions reject each other's
registration, so the host and its workers upgrade together.
"""

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from khai.core.contracts._wire import WireRecord
from khai.core.contracts.scope import AccessScope
from khai.core.errors import ValidationError
from khai.core.validation import require_non_empty

REGISTRATION_VERSION = 4
# systemd's machine ID: the same for every process of one machine (and its system services), another on
# another machine. Only its digest (``machine_identity``) leaves the machine.
MACHINE_ID_FILE = Path("/etc/machine-id")
_MACHINE_DIGEST = re.compile(r"[0-9a-f]{64}")
# A registration lists at most MAX_GPUS GPUs, each named in at most MAX_GPU_TEXT_CHARS characters.
MAX_GPUS = 64
MAX_GPU_TEXT_CHARS = 128
NO_SANDBOXES = "it was set up without sandboxes for the scripts of agents"
MAX_SANDBOX_ERROR_CHARS = 512
_WORDS = re.compile(r"[a-z0-9]+")


def _require_gpu_text(value: str, name: str) -> None:
    """A GPU name or error code: nonempty printable text of at most ``MAX_GPU_TEXT_CHARS`` characters."""
    if not value.strip() or len(value) > MAX_GPU_TEXT_CHARS or not value.isprintable():
        raise ValidationError(
            "invalid_worker_gpus", f"{name} must be printable text of 1 to {MAX_GPU_TEXT_CHARS} characters"
        )


@dataclass(frozen=True, kw_only=True)
class GpuInfo(WireRecord):
    """One GPU a worker has: its ``index``, its ``name`` as the driver reports it (``NVIDIA A100 80GB
    PCIe``, ``NVIDIA GB10``; a Jetson's board model when the driver names none) and its total memory in
    MiB (``memory_mib``; None when not known). A GPU without memory of its own (DGX Spark, Jetson) uses the
    system's: ``memory_mib`` is then the system memory, which the CPU shares, and ``shared_memory`` is
    true."""

    WIRE_VERSION: ClassVar[int] = REGISTRATION_VERSION

    index: int
    name: str
    memory_mib: int | None = None
    shared_memory: bool = False

    def _validate(self) -> None:
        _require_gpu_text(self.name, "A GPU name")
        if self.index < 0 or (self.memory_mib is not None and self.memory_mib < 0):
            raise ValidationError("invalid_worker_gpus", "A GPU needs a nonnegative index and memory")


@dataclass(frozen=True, kw_only=True)
class WorkerRegistration(WireRecord):
    """Configured worker identity, a new identifier for each process lifetime, and the worker's GPUs.

    Hosts match these claims against configured enrollment. This is identity
    routing within a trusted environment, not proof of authentication.
    instance_id changes on process restart; Project/Job identities do not.
    ``gpus``: each GPU the worker listed when it started, by index; ``gpu_error``: why it could list
    none (an error code; ``gpus`` is then empty). ``machine_id``: the worker's machine
    (``machine_identity``; None when it could not read it), which the host compares with its own to know
    a worker on its own machine. ``sandbox_error``: why the worker cannot run the scripts of agents, in words
    that follow its name; None when it can.
    """

    WIRE_VERSION: ClassVar[int] = REGISTRATION_VERSION

    worker_id: str
    instance_id: str
    scope: AccessScope
    target_id: str
    gpus: tuple[GpuInfo, ...] = ()
    gpu_error: str | None = None
    machine_id: str | None = None
    sandbox_error: str | None = NO_SANDBOXES

    def _validate(self) -> None:
        if self.machine_id is not None and _MACHINE_DIGEST.fullmatch(self.machine_id) is None:
            raise ValidationError("invalid_worker_identity", "A machine_id is a SHA-256 hex digest")
        for name in ("worker_id", "instance_id", "target_id"):
            value = getattr(self, name)
            require_non_empty(name, value)
            if len(value) > 256 or any(ord(char) < 32 or ord(char) == 127 for char in value):
                raise ValidationError("invalid_worker_identity", "Worker identity is invalid")
        indexes = [gpu.index for gpu in self.gpus]
        if len(self.gpus) > MAX_GPUS or len(set(indexes)) != len(indexes):
            raise ValidationError(
                "invalid_worker_gpus", f"A worker lists at most {MAX_GPUS} GPUs, each index once"
            )
        if self.gpu_error is not None:
            _require_gpu_text(self.gpu_error, "gpu_error")
            if self.gpus:
                raise ValidationError(
                    "invalid_worker_gpus", "A worker that lists its GPUs gives no gpu_error"
                )
        why = self.sandbox_error
        if why is not None and (
            not why.strip() or len(why) > MAX_SANDBOX_ERROR_CHARS or not why.isprintable()
        ):
            raise ValidationError(
                "invalid_worker_sandboxes",
                f"sandbox_error must be printable text of 1 to {MAX_SANDBOX_ERROR_CHARS} characters",
            )


def machine_identity(path: Path = MACHINE_ID_FILE) -> str | None:
    """This machine, as a worker registration names it (``machine_id``): the SHA-256 of KHAI's prefix and
    systemd's machine ID (``path``), so the ID itself is not sent; None when it cannot be read or is empty.
    Read on each call."""
    try:
        machine = path.read_text(encoding="ascii").strip()
    except (OSError, UnicodeDecodeError):
        return None
    if not machine:
        return None
    return hashlib.sha256(f"khai-machine:{machine}".encode()).hexdigest()


def same_machine(registration: WorkerRegistration, machine_id: str | None) -> bool:
    """Whether the worker runs on the machine ``machine_id`` names (``machine_identity`` of the host);
    False when either is unknown."""
    return machine_id is not None and registration.machine_id == machine_id


def gpu_matches(name: str, gpu_type: str) -> bool:
    """Whether the GPU named ``name`` is of ``gpu_type``: each word of the type (letters and digits) is a
    whole word of the name, or several consecutive ones written together, in the same order, ignoring
    case. ``A100`` matches ``NVIDIA A100 80GB PCIe`` and ``NVIDIA A100-SXM4-40GB`` but not ``NVIDIA A10``;
    ``Jetson Orin`` matches ``NVIDIA Jetson AGX Orin Developer Kit``; ``H100 PCIe`` matches ``NVIDIA H100
    80GB PCIe``; ``RTX PRO4500`` matches ``NVIDIA RTX PRO 4500 Blackwell Server Edition``."""
    words = _WORDS.findall(gpu_type.lower())
    named = _WORDS.findall(name.lower())
    start = 0
    for word in words:
        ends = (
            end
            for begin in range(start, len(named))
            for end in range(begin + 1, len(named) + 1)
            if "".join(named[begin:end]) == word
        )
        start = next(ends, -1)  # the next word is looked for after this one
        if start < 0:
            return False
    return bool(words)


def gpu_types(registration: WorkerRegistration) -> tuple[str, ...]:
    """The worker's GPU names, each once, in index order."""
    ordered = sorted(registration.gpus, key=lambda gpu: gpu.index)
    return tuple(dict.fromkeys(gpu.name for gpu in ordered))


def has_gpu_type(registration: WorkerRegistration, gpu_type: str) -> bool:
    """Whether one of the worker's GPUs is of ``gpu_type`` (``gpu_matches``)."""
    return any(gpu_matches(gpu.name, gpu_type) for gpu in registration.gpus)


def has_gpu_devices(
    registration: WorkerRegistration, devices: Sequence[int], gpu_type: str | None = None
) -> bool:
    """Whether the worker lists a GPU at each index of ``devices`` (host indexes, ``nvidia-smi``'s), each
    of ``gpu_type`` when one is given (``gpu_matches``)."""
    listed = {gpu.index: gpu for gpu in registration.gpus}
    return all(
        index in listed and (gpu_type is None or gpu_matches(listed[index].name, gpu_type))
        for index in devices
    )


def gpu_indexes(registration: WorkerRegistration, gpu_type: str | None = None) -> tuple[int, ...]:
    """The host indexes of the worker's GPUs of ``gpu_type`` (every GPU when None), in index order."""
    return tuple(
        sorted(gpu.index for gpu in registration.gpus if gpu_type is None or gpu_matches(gpu.name, gpu_type))
    )


def has_gpu_count(registration: WorkerRegistration, count: int, gpu_type: str | None = None) -> bool:
    """Whether the worker lists at least ``count`` GPUs of ``gpu_type`` (any GPUs when None)."""
    return len(gpu_indexes(registration, gpu_type)) >= count
