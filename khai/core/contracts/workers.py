# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Versioned messages between compute plugins and WorkerService.

Transport implementations, including the messages a worker sends its host on its own
initiative, remain in integrations. These envelopes carry generic operation requests and
lifecycle evidence, never scientific CV payload schemas.

Schema version 2 added object transfers to Jobs (``JobSpec.pre_transfers`` and
``JobSpec.post_transfers``). Schema version 3 added the mount check (``CHECK_MOUNTS``): the host
asks whether the worker sees the folders a Project would mount as the host does. Every field is
always serialized, so peers of different versions reject each other's messages; upgrade the host and
its workers together.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import ClassVar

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

WORKER_MESSAGE_VERSION = 3
MAX_REQUEST_ID_CHARS = 256
# The mount check: the host writes a random token into this file of each folder it would mount, and
# the worker returns what it reads there (at most MAX_MOUNT_TOKEN_CHARS characters).
MOUNT_CHECK_FILE = ".khai-mount-check"
MAX_MOUNT_TOKEN_CHARS = 256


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


@dataclass(frozen=True, kw_only=True)
class WorkerRequest(WireRecord):
    """One correlated command; only its action-specific payload may be supplied.

    request_id correlates an RPC attempt. Project or Job/submission identity
    supplies idempotency across attempts; a new request_id creates no new
    authorization and must not launch duplicate work.

    ``CHECK_MOUNTS`` names, in ``project_spec``, a Project whose mounts the worker checks as it
    would admit them; the Project is neither prepared nor needs to exist. It never carries a token:
    the worker reads each mount source's ``MOUNT_CHECK_FILE`` itself.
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
        elif self.action in (WorkerAction.PREPARE_PROJECT, WorkerAction.CHECK_MOUNTS):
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
        }[self.action]
        if supplied == expected:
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
