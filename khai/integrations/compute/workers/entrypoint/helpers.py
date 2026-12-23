# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Module helpers of the worker entrypoint: the Job-output forwarding, the journal-change
log lines, the small error/mount/engine predicates and the async settle/accepted plumbing
the ``ExecutionWorker`` mixin modules share."""
import asyncio
import logging
import os
import re
import stat
import time
from collections.abc import Awaitable, Callable, Coroutine, Iterable, Iterator
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar

from khai.core.contracts.compute_projects import (
    ProjectSnapshot,
    ProjectState,
)
from khai.core.contracts.jobs import (
    JobHandle,
    JobSnapshot,
    JobState,
)
from khai.core.contracts.workers import (
    MAX_MOUNT_TOKEN_CHARS,
)
from khai.core.errors import (
    ErrorCategory,
    ErrorInfo,
    KhaiError,
    ProviderError,
    ValidationError,
)
from khai.integrations.compute.object_url_messages import CredentialReply, CredentialRequest

if TYPE_CHECKING:
    pass

_LOGGER = logging.getLogger(__name__)
# Worker state is shared with its group so any member who re-runs setup can run the
# service; setgid keeps journals in that group whoever creates them.
STATE_DIRECTORY_MODE = 0o2770
STATE_FILE_MODE = 0o660
# How often a Job's task checks whether its ended container operation has exited.
_OPERATION_EXIT_POLL_SECONDS = 0.5
_RESOURCE_HOOK_TIMEOUT_SECONDS = 10.0
_RESOURCE_FINISH_RETRY_SECONDS = 1.0
# Asks the host for the value of one credential of a Job (``WorkerConnection.resolve_credential``).
CredentialResolver = Callable[[CredentialRequest], Awaitable[CredentialReply]]




def _shared_with_this_account(details: os.stat_result) -> bool:
    """Whether this account may write the entry and no one outside its owner and group can.

    The standard-library-only installer applies the same rule to the target root.
    """
    if details.st_mode & stat.S_IWOTH:
        return False
    if details.st_uid == os.getuid():
        return True
    in_group = details.st_gid in {os.getegid(), *os.getgroups()}
    return in_group and bool(details.st_mode & stat.S_IWGRP)


# A Job's output, written to this service's log (``ExecutionWorker.forward_output``): what
# ``journalctl -u khai-worker`` shows of the operations, next to the Jobs' states.
JOB_OUTPUT = logging.getLogger(f"{__name__}.job_output")
MAX_OUTPUT_LINE_CHARS = 2000  # a longer line is cut
MAX_OUTPUT_LINES_PER_MINUTE = 1200  # per Job; the lines past it are only counted, so a chatty Job
# cannot crowd the worker's own records out of the journal (journald rate-limits the service)
MAX_PENDING_OUTPUT_BYTES = 64 * 1024  # an unended line kept beyond this keeps its end only
OUTPUT_MASK = "[masked]"
_TERMINAL_CODES = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b[()][0-9A-Za-z]")


def _forwarded(handle: JobHandle, stream: Iterable[bytes], secrets: Iterable[str]) -> Iterator[bytes]:
    """``stream``'s chunks, unchanged, each line of them written to ``JOB_OUTPUT`` on the way (see
    ``ExecutionWorker``): ``Job <plan>/<project>/<run>/<job> output: <line>``, the ``secrets``
    masked; the lines past ``MAX_OUTPUT_LINES_PER_MINUTE`` are counted and their number logged."""
    execution = handle.key.execution
    ids = (execution.plan_id, execution.project_id, execution.run_id, execution.job_id)
    name = "/".join(str(part or "-") for part in ids)
    masks = sorted({value for value in secrets if value}, key=len, reverse=True)
    pending, window, sent, left_out = b"", time.monotonic(), 0, 0

    def report_left_out() -> None:
        if left_out:
            JOB_OUTPUT.warning(
                "Job %s output: %d lines left out of this log (more than %d a minute);"
                " the Job's logs keep them",
                name,
                left_out,
                MAX_OUTPUT_LINES_PER_MINUTE,
            )

    def write(raw: bytes) -> None:
        nonlocal window, sent, left_out
        text = raw.decode("utf-8", "replace").rstrip("\r").rsplit("\r", 1)[-1]
        text = _TERMINAL_CODES.sub("", text).rstrip()
        if not text:
            return
        for value in masks:
            text = text.replace(value, OUTPUT_MASK)
        now = time.monotonic()
        if now - window >= 60:
            report_left_out()
            window, sent, left_out = now, 0, 0
        if sent >= MAX_OUTPUT_LINES_PER_MINUTE:
            left_out += 1
            return
        sent += 1
        JOB_OUTPUT.info("Job %s output: %s", name, text[:MAX_OUTPUT_LINE_CHARS])

    try:
        for chunk in stream:
            yield chunk
            *lines, pending = (pending + chunk).split(b"\n")
            for line in lines:
                write(line)
            if len(pending) > MAX_PENDING_OUTPUT_BYTES:
                pending = pending.rsplit(b"\r", 1)[-1][-MAX_PENDING_OUTPUT_BYTES:]
    finally:
        write(pending)
        report_left_out()


# States an operator should look at: the outcome failed or is no longer known.
_ATTENTION_PROJECT_STATES = frozenset({ProjectState.FAILED, ProjectState.UNKNOWN})
_ATTENTION_JOB_STATES = frozenset({JobState.FAILED, JobState.UNKNOWN})
# Docker container IDs are logged in their usual short form.
_SHORT_CONTAINER_ID = 12


def _log_project_change(snapshot: ProjectSnapshot, previous: ProjectState) -> None:
    """Record a Project state change by identifiers and codes only."""
    key = snapshot.handle.key
    _LOGGER.log(
        logging.WARNING if snapshot.state in _ATTENTION_PROJECT_STATES else logging.INFO,
        "Project %s/%s: %s -> %s (container=%s stop_reason=%s error=%s)",
        key.plan_id,
        key.project_id,
        previous.value,
        snapshot.state.value,
        (snapshot.container_id or "-")[:_SHORT_CONTAINER_ID],
        snapshot.stop_reason or "-",
        snapshot.error.code if snapshot.error else "-",
    )


def _log_job_change(snapshot: JobSnapshot, previous: JobState) -> None:
    """Record a Job state change by identifiers, exit code and error code only."""
    execution = snapshot.handle.key.execution
    _LOGGER.log(
        logging.WARNING if snapshot.state in _ATTENTION_JOB_STATES else logging.INFO,
        "Job %s/%s/%s/%s: %s -> %s (exit_code=%s error=%s)",
        execution.plan_id,
        execution.project_id,
        execution.run_id,
        execution.job_id,
        previous.value,
        snapshot.state.value,
        "-" if snapshot.exit_code is None else snapshot.exit_code,
        snapshot.error.code if snapshot.error else "-",
    )


def _error(code: str, message: str, *, retryable: bool = False, details: dict | None = None) -> ErrorInfo:
    return ErrorInfo(
        code=code,
        message=message,
        category=ErrorCategory.PROVIDER,
        retryable=retryable,
        details=details or {},
    )


def _mount_token(path: Path) -> str:
    """The text of a mount check file, a regular file opened without following a symlink or waiting on
    a FIFO: ``mount_token_missing`` when there is none, ``mount_token_unreadable`` when it cannot be
    read as a token."""
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        raise ValidationError("mount_token_missing", "The mount source holds no mount check file") from None
    except OSError:
        raise ValidationError("mount_token_unreadable", "The mount check file cannot be read") from None
    try:
        with os.fdopen(descriptor, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise OSError("not a regular file")
            text = stream.read(MAX_MOUNT_TOKEN_CHARS + 1).decode("ascii")
    except (OSError, UnicodeError):
        text = None
    if text is None or len(text) > MAX_MOUNT_TOKEN_CHARS or "\x00" in text:
        raise ValidationError("mount_token_unreadable", "The mount check file holds no token")
    return text


def _engine_unavailable(error: KhaiError) -> bool:
    """Recognize engine uncertainty without hiding durable-state or validation faults."""
    return isinstance(error, ProviderError) and error.code in {
        "docker_transport_error",
        "docker_outcome_unknown",
        "docker_unavailable",
        "docker_cleanup_pending",
        "project_cleanup_pending",
        "container_logs_unavailable",
    }


_P = ParamSpec("_P")
_T = TypeVar("_T")


async def _settle(operation: Coroutine[Any, Any, _T]) -> _T:
    """Finish accepted effects and persistence before propagating caller cancellation.

    Cancelling an asyncio waiter cannot cancel a running engine/SQLite thread.
    Keep its owning operation and lifecycle lock alive until the bounded calls
    finish, so another command cannot stop a container before a late start.
    """
    task = asyncio.create_task(operation)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
            except Exception:
                _LOGGER.debug("Drained a failed task while its waiter was cancelled", exc_info=True)
                break
        if not task.cancelled():
            task.exception()  # Retrieve failures even when the caller has departed.
        raise


def _accepted(operation: Callable[_P, Coroutine[Any, Any, _T]]) -> Callable[_P, Coroutine[Any, Any, _T]]:
    @wraps(operation)
    async def wrapped(*args: _P.args, **kwargs: _P.kwargs) -> _T:
        return await _settle(operation(*args, **kwargs))

    return wrapped
