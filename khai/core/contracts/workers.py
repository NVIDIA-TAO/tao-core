# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Versioned messages between compute plugins and WorkerService.

Transport implementations, including the messages a worker sends its host on its own
initiative, remain in integrations. These envelopes carry generic operation requests and
lifecycle evidence, never scientific CV payload schemas.

Schema version 2 added object transfers to Jobs (``JobSpec.pre_transfers`` and
``JobSpec.post_transfers``). Schema version 3 added the mount check (``CHECK_MOUNTS``): the host
asks whether the worker sees the folders a Project would mount as the host does. Schema version 4
added the readiness check (``CHECK_READINESS``): whether the worker could run a Project's container
now (its Docker holds the image, or can pull it with the registry login it has; the NVIDIA driver,
the GPUs the container asks for and the NVIDIA Container Toolkit), and the free space of the disk
holding its state. Schema version 5 added a Job's credentials (``ContainerSpec.credentials``): the
worker asks its host for their values when it starts the Job's operation. Every field is always
serialized, so peers of different versions reject each other's messages; upgrade the host and its
workers together.
"""

import hashlib
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, ClassVar

from khai.core.contracts._wire import WireRecord
from khai.core.contracts.compute_projects import ProjectHandle, ProjectKey, ProjectSnapshot, ProjectSpec
from khai.core.contracts.jobs import (
    JobAdmission,
    JobHandle,
    JobKey,
    JobLogs,
    JobResult,
    JobSnapshot,
    JobSpec,
)
from khai.core.errors import ErrorInfo, ValidationError
from khai.core.validation import require_non_empty

WORKER_MESSAGE_VERSION = 5
MAX_REQUEST_ID_CHARS = 256
# The mount check: the host writes a random token into this file of each folder it would mount, and
# the worker returns what it reads there (at most MAX_MOUNT_TOKEN_CHARS characters).
MOUNT_CHECK_FILE = ".khai-mount-check"
MAX_MOUNT_TOKEN_CHARS = 256
# The readiness check's checks: the worker's Docker holds the container's pinned image, or can pull it
# with the registry login it has (READINESS_IMAGE); the NVIDIA driver, the GPUs the container asks for
# and the NVIDIA Container Toolkit with Docker's nvidia runtime (READINESS_GPU). A failed check's
# reason is at most MAX_READINESS_ERROR_CHARS characters.
READINESS_IMAGE = "image"
READINESS_GPU = "gpu"
READINESS_CHECKS = (READINESS_IMAGE, READINESS_GPU)
MAX_READINESS_ERROR_CHARS = 2048
# A readiness reply may also carry the worker's GPU inventory (``gpus``, ``gpu_probe_error``) and
# its machine (``machine_id``): optional, so a reply without them (a worker older than the field)
# reads as "GPU facts unknown" / "machine unknown".
READINESS_GPU_FIELDS = ("gpus", "gpu_probe_error", "machine_id")


@dataclass(frozen=True, kw_only=True)
class WorkerGpu(WireRecord):
    """One GPU of a worker's inventory (``CHECK_READINESS``'s ``gpus``): its index, model name and
    total memory in MB, as ``nvidia-smi --query-gpu=index,name,memory.total`` reports them.
    ``shared_memory``: the GPU has no memory of its own (a DGX Spark, a Jetson) and ``memory_mb``
    is the system's, which the CPU shares."""

    index: int
    model: str
    memory_mb: int
    shared_memory: bool = False

    def _validate(self) -> None:
        if self.index < 0 or self.memory_mb < 0 or not self.model.strip() or "\x00" in self.model:
            raise ValidationError(
                "invalid_worker_reply", "A reported GPU needs an index, a model name and a memory size"
            )


def require_request_id(value: str, code: str) -> None:
    """Require a nonempty RPC correlation identity of bounded length; raise ``code`` otherwise."""
    require_non_empty("request_id", value)
    if len(value) > MAX_REQUEST_ID_CHARS or "\x00" in value:
        raise ValidationError(
            code, f"Request identity must be at most {MAX_REQUEST_ID_CHARS} characters and contain no NUL"
        )


class WorkerAction(str, Enum):
    PREPARE_PROJECT = "prepare_project"
    LOOKUP_PROJECT = "lookup_project"
    GET_PROJECT = "get_project"
    CLOSE_PROJECT = "close_project"
    CANCEL_PROJECT = "cancel_project"
    SUBMIT = "submit"
    ADMISSION = "admission"
    LOOKUP = "lookup"
    GET = "get"
    RESULT = "result"
    CANCEL = "cancel"
    LOGS = "logs"
    CHECK_MOUNTS = "check_mounts"
    CHECK_READINESS = "check_readiness"


@dataclass(frozen=True, kw_only=True)
class WorkerRequest(WireRecord):
    """One correlated command; only its action-specific payload may be supplied.

    request_id correlates an RPC attempt. Project or Job/submission identity
    supplies idempotency across attempts; a new request_id creates no new
    authorization and must not launch duplicate work.

    ``CHECK_MOUNTS`` names, in ``project_spec``, a Project whose mounts the worker checks as it
    would admit them; the Project is neither prepared nor needs to exist. It never carries a token:
    the worker reads each mount source's ``MOUNT_CHECK_FILE`` itself. ``CHECK_READINESS`` names, in
    ``project_spec``, a Project whose container the worker checks it could run now; nothing is
    prepared, pulled or changed.
    """

    WIRE_VERSION: ClassVar[int] = WORKER_MESSAGE_VERSION

    request_id: str
    action: WorkerAction
    spec: JobSpec | None = None
    handle: JobHandle | None = None
    key: JobKey | None = None
    submission_key: str | None = None
    project_spec: ProjectSpec | None = None
    project_handle: ProjectHandle | None = None
    project_key: ProjectKey | None = None
    tail: int = 100
    max_bytes: int = 65536

    def _validate(self) -> None:
        require_request_id(self.request_id, "invalid_worker_request")
        if not 0 <= self.tail <= 10000 or not 1 <= self.max_bytes <= 262144:
            raise ValidationError("invalid_log_limits", "Worker log limits exceed the supported bounds")
        supplied = {
            name
            for name in (
                "spec",
                "handle",
                "key",
                "submission_key",
                "project_spec",
                "project_handle",
                "project_key",
            )
            if getattr(self, name) is not None
        }
        expected = {"handle"}
        if self.action is WorkerAction.SUBMIT:
            expected = {"spec"}
        elif self.action is WorkerAction.LOOKUP:
            expected = {"key", "submission_key"}
        elif self.action in (
            WorkerAction.PREPARE_PROJECT,
            WorkerAction.CHECK_MOUNTS,
            WorkerAction.CHECK_READINESS,
        ):
            expected = {"project_spec"}
        elif self.action is WorkerAction.LOOKUP_PROJECT:
            expected = {"project_key"}
        elif self.action in (
            WorkerAction.GET_PROJECT,
            WorkerAction.CLOSE_PROJECT,
            WorkerAction.CANCEL_PROJECT,
        ):
            expected = {"project_handle"}
        if supplied != expected:
            raise ValidationError("invalid_worker_request", "Worker action has missing or unrelated payload")
        if self.submission_key is not None:
            require_non_empty("submission_key", self.submission_key)
            if "\x00" in self.submission_key:
                raise ValidationError("invalid_worker_request", "Submission key cannot contain NUL")
        if self.action is not WorkerAction.LOGS and (self.tail != 100 or self.max_bytes != 65536):
            raise ValidationError("invalid_worker_request", "Log bounds apply only to the logs action")


@dataclass(frozen=True, kw_only=True)
class WorkerReply(WireRecord):
    """Correlated command outcome, with safe errors distinct from missing records.

    A successful LOOKUP or LOOKUP_PROJECT may have no handle; a successful RESULT
    may have no terminal result yet; ADMISSION may have no recorded receipt.
    Transport errors must never become those null successes. Other successful
    actions require their explicit response record.

    A successful CHECK_MOUNTS answers each mount source in exactly one of ``mount_tokens`` (the
    text of its ``MOUNT_CHECK_FILE``) and ``mount_errors`` (why it cannot be mounted or read: an
    error code).

    A successful CHECK_READINESS gives ``readiness_errors``, why each failed check of
    ``READINESS_CHECKS`` fails (empty when every check passed), and ``free_bytes``, the bytes free
    on the disk holding the worker's state, which the host compares with the space it requires.
    """

    WIRE_VERSION: ClassVar[int] = WORKER_MESSAGE_VERSION

    request_id: str
    action: WorkerAction
    handle: JobHandle | None = None
    admission: JobAdmission | None = None
    snapshot: JobSnapshot | None = None
    result: JobResult | None = None
    logs: JobLogs | None = None
    error: ErrorInfo | None = None
    project_handle: ProjectHandle | None = None
    project_snapshot: ProjectSnapshot | None = None
    mount_tokens: Mapping[str, str] | None = None
    mount_errors: Mapping[str, str] | None = None
    readiness_errors: Mapping[str, str] | None = None
    free_bytes: int | None = None
    # ``gpus``: the worker's GPU inventory, when the worker reports one; absent (``None``) reads as
    # "GPU facts unknown", ``()`` with ``gpu_probe_error`` as "probed, none found". ``machine_id``:
    # the worker's machine (``machine_identity``), which the host compares with its own to know a
    # worker on its own machine; absent: not known.
    gpus: tuple[WorkerGpu, ...] | None = None
    gpu_probe_error: str | None = None
    machine_id: str | None = None

    def _validate(self) -> None:
        require_request_id(self.request_id, "invalid_worker_reply")
        supplied = {
            name
            for name in (
                "handle",
                "admission",
                "snapshot",
                "result",
                "logs",
                "project_handle",
                "project_snapshot",
                "mount_tokens",
                "mount_errors",
                "readiness_errors",
                "free_bytes",
                "gpus",
                "gpu_probe_error",
            )
            if getattr(self, name) is not None
        }
        if self.error is not None:
            if supplied:
                raise ValidationError(
                    "invalid_worker_reply", "A worker error cannot accompany a success payload"
                )
            return
        expected = {
            WorkerAction.PREPARE_PROJECT: {"project_handle"},
            WorkerAction.LOOKUP_PROJECT: {"project_handle"},
            WorkerAction.GET_PROJECT: {"project_snapshot"},
            WorkerAction.CLOSE_PROJECT: {"project_snapshot"},
            WorkerAction.CANCEL_PROJECT: {"project_snapshot"},
            WorkerAction.SUBMIT: {"handle"},
            WorkerAction.ADMISSION: {"admission"},
            WorkerAction.LOOKUP: {"handle"},
            WorkerAction.GET: {"snapshot"},
            WorkerAction.RESULT: {"result"},
            WorkerAction.CANCEL: {"snapshot"},
            WorkerAction.LOGS: {"logs"},
            WorkerAction.CHECK_MOUNTS: {"mount_tokens", "mount_errors"},
            WorkerAction.CHECK_READINESS: {"readiness_errors", "free_bytes"},
        }[self.action]
        if self.action is WorkerAction.CHECK_READINESS:
            # ``gpus``/``gpu_probe_error`` are additive: a reply without them reads as unknown.
            if expected <= supplied <= expected | set(READINESS_GPU_FIELDS):
                self._validate_readiness_check()
                return
        elif supplied == expected:
            if self.action is WorkerAction.CHECK_MOUNTS:
                self._validate_mount_check()
            return
        if not supplied and self.action in (
            WorkerAction.LOOKUP,
            WorkerAction.RESULT,
            WorkerAction.ADMISSION,
            WorkerAction.LOOKUP_PROJECT,
        ):
            return
        raise ValidationError("invalid_worker_reply", "Worker action has missing or unrelated reply payload")

    def _validate_mount_check(self) -> None:
        """Each source answered once, with bounded text."""
        answers = {**self.mount_tokens, **self.mount_errors}
        if len(answers) != len(self.mount_tokens) + len(self.mount_errors) or any(
            len(text) > MAX_MOUNT_TOKEN_CHARS or "\x00" in text for text in answers.values()
        ):
            raise ValidationError(
                "invalid_worker_reply", "A mount check answers each source once with bounded text"
            )

    def _validate_readiness_check(self) -> None:
        """Known checks only, each failure with nonempty bounded text, and a byte count."""
        if (
            not set(self.readiness_errors) <= set(READINESS_CHECKS)
            or any(
                not text.strip() or len(text) > MAX_READINESS_ERROR_CHARS or "\x00" in text
                for text in self.readiness_errors.values()
            )
            or self.free_bytes < 0
            or (
                self.gpu_probe_error is not None
                and (
                    not self.gpu_probe_error.strip()
                    or len(self.gpu_probe_error) > MAX_READINESS_ERROR_CHARS
                    or "\x00" in self.gpu_probe_error
                )
            )
            or (self.machine_id is not None and _MACHINE_DIGEST.fullmatch(self.machine_id) is None)
        ):
            raise ValidationError(
                "invalid_worker_reply",
                "A readiness check answers known checks with bounded reasons and the free bytes",
            )


# systemd's machine ID: the same for every process of one machine (and its system services), another on
# another machine. Only its digest (``machine_identity``) leaves the machine.
MACHINE_ID_FILE = Path("/etc/machine-id")
_MACHINE_DIGEST = re.compile(r"[0-9a-f]{64}")
_WORDS = re.compile(r"[a-z0-9]+")


def machine_identity(path: Path = MACHINE_ID_FILE) -> str | None:
    """This machine, as a worker's readiness reply names it (``machine_id``): the SHA-256 of KHAI's
    prefix and systemd's machine ID (``path``), so the ID itself is not sent; None when it cannot be
    read or is empty. Read on each call."""
    try:
        machine = path.read_text(encoding="ascii").strip()
    except (OSError, UnicodeDecodeError):
        return None
    if not machine:
        return None
    return hashlib.sha256(f"khai-machine:{machine}".encode()).hexdigest()


def same_machine(worker: Mapping[str, Any], machine_id: str | None) -> bool:
    """Whether the worker runs on the machine ``machine_id`` names (``machine_identity`` of the host):
    ``worker``'s recorded ``machine_id`` is it; False when either is unknown."""
    return machine_id is not None and worker.get("machine_id") == machine_id


def gpu_matches(name: str, gpu_type: str) -> bool:
    """Whether the GPU named ``name`` is of ``gpu_type``: each word of the type (letters and digits) is a
    whole word of the name, in the same order, ignoring case. ``A100`` matches ``NVIDIA A100 80GB PCIe``
    and ``NVIDIA A100-SXM4-40GB`` but not ``NVIDIA A10``; ``Jetson Orin`` matches ``NVIDIA Jetson AGX Orin
    Developer Kit``; ``H100 PCIe`` matches ``NVIDIA H100 80GB PCIe``."""
    words = _WORDS.findall(gpu_type.lower())
    named = iter(_WORDS.findall(name.lower()))
    return bool(words) and all(word in named for word in words)


def gpu_types(gpus: Iterable[Mapping[str, Any]]) -> tuple[str, ...]:
    """The models of a worker's GPU inventory (its recorded ``gpus``, each ``{index, model, ...}``),
    each once, in index order."""
    ordered = sorted(gpus, key=lambda gpu: gpu.get("index", 0))
    return tuple(dict.fromkeys(gpu["model"] for gpu in ordered if gpu.get("model")))


def has_gpu_type(gpus: Iterable[Mapping[str, Any]], gpu_type: str) -> bool:
    """Whether one of the inventory's GPUs is of ``gpu_type`` (``gpu_matches``)."""
    return any(gpu_matches(gpu.get("model") or "", gpu_type) for gpu in gpus)


def has_gpu_devices(
    gpus: Iterable[Mapping[str, Any]], devices: Iterable[int], gpu_type: str | None = None
) -> bool:
    """Whether the inventory lists a GPU at each index of ``devices`` (host indexes, ``nvidia-smi``'s),
    each of ``gpu_type`` when one is given (``gpu_matches``)."""
    listed = {gpu.get("index"): gpu for gpu in gpus}
    return all(
        index in listed and (gpu_type is None or gpu_matches(listed[index].get("model") or "", gpu_type))
        for index in devices
    )
