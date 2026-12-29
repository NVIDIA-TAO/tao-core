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
worker asks its host for their values when it starts the Job's operation. Schema version 6 added
what a container for one workflow step needs: GPUs of its own (``ProjectSpec.exclusive_gpus`` and
the readiness check ``READINESS_GPU_FREE``), and over object storage only its own files
(``ContainerSpec.data_mounts`` and ``JobSpec.links``). Schema version 7 added a running Job's progress
(``PROGRESS``, ``ContainerSpec.progress_file``) and a way to ask one Job to end
(``ContainerSpec.cancel_file``, which ``CANCEL`` creates). Schema version 8 added a sandbox on the worker for
the scripts of an agent (``OPEN_SANDBOX``, ``RUN_CODE``, ``GET_CODE`` and ``READ_FILE``, see
``khai.core.contracts.sandboxes``). Schema version 10 added the pull of an image by its tag or digest
(``PULL_IMAGE``, see ``khai.core.contracts.images``). Every field is always serialized, so peers of different
versions reject each other's messages; upgrade the host and its workers together.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import ClassVar

from khai.core.contracts._wire import WireRecord
from khai.core.contracts.compute_projects import ProjectHandle, ProjectKey, ProjectSnapshot, ProjectSpec
from khai.core.contracts.images import ImageState, is_image
from khai.core.contracts.jobs import (
    JobAdmission,
    JobHandle,
    JobKey,
    JobLogs,
    JobResult,
    JobSnapshot,
    JobSpec,
)
from khai.core.contracts.sandboxes import MAX_PART_BYTES, CodeResult, CodeRun, FilePart, require_run_id
from khai.core.errors import ErrorInfo, ValidationError
from khai.core.validation import require_non_empty

WORKER_MESSAGE_VERSION = 10
MAX_REQUEST_ID_CHARS = 256
# The mount check: the host writes a random token into this file of each folder it would mount, and
# the worker returns what it reads there (at most MAX_MOUNT_TOKEN_CHARS characters).
MOUNT_CHECK_FILE = ".khai-mount-check"
MAX_MOUNT_TOKEN_CHARS = 256
# The readiness check's checks: the worker's Docker holds the container's pinned image, or can pull it
# with the registry login it has (READINESS_IMAGE); the NVIDIA driver, the GPUs the container asks for
# and the NVIDIA Container Toolkit with Docker's nvidia runtime (READINESS_GPU); and, for a Project with
# ``exclusive_gpus``, that nothing else uses those GPUs now (READINESS_GPU_FREE). A failed check's
# reason is at most MAX_READINESS_ERROR_CHARS characters.
READINESS_IMAGE = "image"
READINESS_GPU = "gpu"
READINESS_GPU_FREE = "gpu_free"
READINESS_CHECKS = (READINESS_IMAGE, READINESS_GPU, READINESS_GPU_FREE)
MAX_READINESS_ERROR_CHARS = 2048
MAX_PROGRESS_CHARS = 8192  # one line of a Job's progress file; a longer one is not handed out
MAX_FILE_DATA_CHARS = 4 * ((MAX_PART_BYTES + 2) // 3)  # a part of a file, in base64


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
    PROGRESS = "progress"
    CHECK_MOUNTS = "check_mounts"
    CHECK_READINESS = "check_readiness"
    PULL_IMAGE = "pull_image"
    OPEN_SANDBOX = "open_sandbox"
    RUN_CODE = "run_code"
    GET_CODE = "get_code"
    READ_FILE = "read_file"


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
    prepared, pulled or changed. ``PULL_IMAGE`` asks for ``image``, named by its tag or its digest, before a
    Project needs it. The host repeats it until the worker has it or says why not.

    ``OPEN_SANDBOX``, ``RUN_CODE``, ``GET_CODE`` and ``READ_FILE`` name an active Project
    (``project_handle``). Its sandbox for the scripts of an agent has the image, the files (all of them only
    to read) and the GPUs of its container, and is deleted before the Project ends. ``OPEN_SANDBOX`` is
    repeated until the sandbox is ready. ``RUN_CODE`` starts ``code`` once, however often it is sent;
    ``GET_CODE`` asks about the script ``code_id``. ``READ_FILE`` reads ``file_part``.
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
    code: CodeRun | None = None
    code_id: str | None = None
    file_part: FilePart | None = None
    image: str | None = None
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
                "code",
                "code_id",
                "file_part",
                "image",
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
            WorkerAction.OPEN_SANDBOX,
        ):
            expected = {"project_handle"}
        elif self.action is WorkerAction.RUN_CODE:
            expected = {"project_handle", "code"}
        elif self.action is WorkerAction.GET_CODE:
            expected = {"project_handle", "code_id"}
        elif self.action is WorkerAction.READ_FILE:
            expected = {"project_handle", "file_part"}
        elif self.action is WorkerAction.PULL_IMAGE:
            expected = {"image"}
        if supplied != expected:
            raise ValidationError("invalid_worker_request", "Worker action has missing or unrelated payload")
        if self.submission_key is not None:
            require_non_empty("submission_key", self.submission_key)
            if "\x00" in self.submission_key:
                raise ValidationError("invalid_worker_request", "Submission key cannot contain NUL")
        if self.code_id is not None:
            require_run_id(self.code_id)
        if self.image is not None and not is_image(self.image):
            raise ValidationError("invalid_container_image", "This is no name of a container image")
        if self.action is not WorkerAction.LOGS and (self.tail != 100 or self.max_bytes != 65536):
            raise ValidationError("invalid_worker_request", "Log bounds apply only to the logs action")


@dataclass(frozen=True, kw_only=True)
class WorkerReply(WireRecord):
    """Correlated command outcome, with safe errors distinct from missing records.

    A successful LOOKUP or LOOKUP_PROJECT may have no handle; a successful RESULT
    may have no terminal result yet; ADMISSION may have no recorded receipt; PROGRESS
    may have no line yet. Transport errors must never become those null successes.
    Other successful actions require their explicit response record.

    A successful CHECK_MOUNTS answers each mount source in exactly one of ``mount_tokens`` (the
    text of its ``MOUNT_CHECK_FILE``) and ``mount_errors`` (why it cannot be mounted or read: an
    error code).

    A successful CHECK_READINESS gives ``readiness_errors``, why each failed check of
    ``READINESS_CHECKS`` fails (empty when every check passed), and ``free_bytes``, the bytes free
    on the disk holding the worker's state, which the host compares with the space it requires.

    A successful PULL_IMAGE says how far the image is (``image_state``), also when the pull has failed.

    A successful OPEN_SANDBOX says whether the sandbox is ready (``sandbox_ready``) or still being made.
    RUN_CODE and GET_CODE answer with what is known of the script so far (``code_result``), READ_FILE with
    the part of the file in base64 (``file_data``; shorter than asked for only at the file's end).
    """

    WIRE_VERSION: ClassVar[int] = WORKER_MESSAGE_VERSION

    request_id: str
    action: WorkerAction
    handle: JobHandle | None = None
    admission: JobAdmission | None = None
    snapshot: JobSnapshot | None = None
    result: JobResult | None = None
    logs: JobLogs | None = None
    progress: str | None = None
    error: ErrorInfo | None = None
    project_handle: ProjectHandle | None = None
    project_snapshot: ProjectSnapshot | None = None
    mount_tokens: Mapping[str, str] | None = None
    mount_errors: Mapping[str, str] | None = None
    readiness_errors: Mapping[str, str] | None = None
    free_bytes: int | None = None
    sandbox_ready: bool | None = None
    code_result: CodeResult | None = None
    file_data: str | None = None
    image_state: ImageState | None = None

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
                "progress",
                "project_handle",
                "project_snapshot",
                "mount_tokens",
                "mount_errors",
                "readiness_errors",
                "free_bytes",
                "sandbox_ready",
                "code_result",
                "file_data",
                "image_state",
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
            WorkerAction.PROGRESS: {"progress"},
            WorkerAction.CHECK_MOUNTS: {"mount_tokens", "mount_errors"},
            WorkerAction.CHECK_READINESS: {"readiness_errors", "free_bytes"},
            WorkerAction.PULL_IMAGE: {"image_state"},
            WorkerAction.OPEN_SANDBOX: {"sandbox_ready"},
            WorkerAction.RUN_CODE: {"code_result"},
            WorkerAction.GET_CODE: {"code_result"},
            WorkerAction.READ_FILE: {"file_data"},
        }[self.action]
        if supplied == expected:
            if self.action is WorkerAction.PROGRESS:
                self._validate_progress()
            elif self.action is WorkerAction.CHECK_MOUNTS:
                self._validate_mount_check()
            elif self.action is WorkerAction.CHECK_READINESS:
                self._validate_readiness_check()
            elif self.action is WorkerAction.READ_FILE and len(self.file_data) > MAX_FILE_DATA_CHARS:
                raise ValidationError(
                    "invalid_worker_reply", f"A part of a file has at most {MAX_PART_BYTES} bytes"
                )
            return
        if not supplied and self.action in (
            WorkerAction.LOOKUP,
            WorkerAction.RESULT,
            WorkerAction.ADMISSION,
            WorkerAction.LOOKUP_PROJECT,
            WorkerAction.PROGRESS,
        ):
            return
        raise ValidationError("invalid_worker_reply", "Worker action has missing or unrelated reply payload")

    def _validate_progress(self) -> None:
        """One line of text, bounded."""
        if (
            not self.progress.strip()
            or len(self.progress) > MAX_PROGRESS_CHARS
            or "\x00" in self.progress
            or "\n" in self.progress
        ):
            raise ValidationError("invalid_worker_reply", "A Job's progress is one bounded line of text")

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
        ):
            raise ValidationError(
                "invalid_worker_reply",
                "A readiness check answers known checks with bounded reasons and the free bytes",
            )
