# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A session's record on disk: ``<root>/sessions/<gear>/<job id>.json``, with its lock and its
cancel marker beside it.

The record holds the session's job, its state (``SessionState``) and what its driver saved while it
advanced. One driver at a time advances a session across processes (``SessionRecords.exclusive``).
A cancel is the ``<job id>.cancel`` marker file, which record saves never overwrite.
"""

import fcntl
import json
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from khai.core.cv.container import JobState
from khai.core.cv.validation import atomic_json
from khai.core.cv.vocab import ErrorCode, StopCause
from khai.harness.cv.errors import RunCancelled
from khai.harness.cv.gear_result import current_record

SESSIONS_DIR = "sessions"
# What a session's driver is doing while it saves ``opening``: checking the worker, opening the containers.
OPENING_WORKER, OPENING_CONTAINERS, OPENING_VLM = "worker", "containers", "vlm"
# A running session's ``resume`` value marking how it is resumed: an answered decision, whose
# containers may still be warm (``site/warm.py``).
RESUME_DECISION = "decision"
# The record's flag: ``_resume`` sets it on a session its rate-limited gap analysis or a killed Job
# ended (the error code of the step to retry), and the driver retries that step once (``_recover``).
RETRY_ON_RESUME = "retry_on_resume"
RETRIED_ON_RESUME = (
    ErrorCode.VLM_RATE_LIMITED.value,
    ErrorCode.JOB_KILLED.value,
    ErrorCode.WORKER_ACCOUNTING_UNAVAILABLE.value,
)  # a resumed session runs its step failed with one again


class SessionState:
    SUBMITTED = "submitted"
    RUNNING = "running"
    AWAITING_DECISION = "awaiting_decision"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


JOB_STATES = {
    SessionState.SUCCEEDED: JobState.SUCCEEDED,
    SessionState.FAILED: JobState.FAILED,
    SessionState.CANCELLED: JobState.CANCELLED,
}


@dataclass(frozen=True)
class SessionCancel:
    """The run control of a session's staging Jobs: ``check_cancelled`` raises ``RunCancelled`` once
    the session's cancel was requested (``requested``), so the Job that runs is cancelled."""

    requested: Callable[[], bool]

    def check_cancelled(self) -> None:
        if self.requested():
            raise RunCancelled(StopCause.CANCEL_REQUESTED.value, "The gear session was asked to stop")


@dataclass(frozen=True)
class SessionRecords:
    """The session records of the stages of one name: ``folder`` (``<root>/sessions/<gear>``) holds
    each session's record, lock and cancel marker; ``gear``: the stages' name."""

    folder: Path
    gear: str

    def path(self, job_id: str) -> Path:
        return self.folder / f"{job_id}.json"

    def cancel_control(self, job_id: str) -> SessionCancel:
        """A cancel is the ``<job id>.cancel`` marker file, which record saves never overwrite (or an older
        record's ``cancel`` field)."""
        marker = self.cancel_marker(job_id)
        return SessionCancel(lambda: marker.is_file() or bool((self.load(job_id) or {}).get("cancel")))

    def cancel_marker(self, job_id: str) -> Path:
        return self.folder / f"{job_id}.cancel"

    def load(self, job_id: str) -> dict[str, Any] | None:
        """The session's record, one written before the request was one envelope included
        (``gear_result.current_record``); None for an unknown session."""
        path = self.path(job_id)
        return current_record(json.loads(path.read_text()), self.gear) if path.is_file() else None

    def save(self, job_id: str, record: Mapping[str, Any]) -> None:
        atomic_json(self.path(job_id), record)

    @contextmanager
    def exclusive(self, job_id: str) -> Iterator[bool]:
        """Whether this driver holds the session's lock (another process may be advancing it)."""
        self.folder.mkdir(parents=True, exist_ok=True)
        with open(self.folder / f"{job_id}.lock", "w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
                return
            yield True


def past_deadline(decision: Mapping[str, Any]) -> bool:
    """Whether a parked decision is past its deadline (the run then stops unanswered on resume)."""
    deadline = decision.get("decision_deadline")
    return deadline is not None and time.time() > deadline
