# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The DEFT runner's workspace on the harness host (``<workspace>/.khai/``): run state, events, control,
reports and a local object cache. Host-side and CV-owned; GPU work runs as Jobs through ExecutionPort in the
operation container.
"""

from enum import Enum
from typing import Optional

from pydantic import ConfigDict, Field

from khai.core.cv.document import Document

# Every file and directory name, defined once (``FILES`` documents each).
RUNS_DIR, OBJECTS_DIR, WORK_DIR = "runs", "objects", "work"
RUN_FILE, EVENTS_FILE, CONTROL_FILE, LOCK_FILE, RESULT_FILE = (
    "run.json",
    "events.jsonl",
    "control.json",
    "lock",
    "result.json",
)
REPORTS_DIR = "reports"
# Runner-private files, named once all the same.
KEYS_DIR, KEYS_LOCK_FILE, RECEIPT_FILE = "keys", ".lock", "receipt.json"
OPERATION_LOG_FILE, EXPORT_MANIFEST_FILE = "operation.log", "manifest.json"

_RUN = f"{RUNS_DIR}/<run_id>"
FILES = {
    f"{_RUN}/{RUN_FILE}": "runner state (atomic replace)",
    f"{_RUN}/{EVENTS_FILE}": "one khai.core.cv.schema.events.RunEvent per line, seq strictly increasing"
    " (append only); read by cursor",
    f"{_RUN}/{CONTROL_FILE}": "Control: the stop / pause / continue request Runner.cancel / pause /"
    " continue_run writes; the runner writes its heartbeat",
    f"{_RUN}/{LOCK_FILE}": "one runner process per run",
    f"{_RUN}/{RESULT_FILE}": "the host's run result as JSON with the CV payload (terminal)",
    f"{_RUN}/{REPORTS_DIR}/<name>.json": "reports (``REPORTS``: manifest, root cause, search)",
    f"{OBJECTS_DIR}/<sha256>": "local scratch / cache of objects by sha256, verified on read"
    " (shared data is the Storage Controller's)",
    f"{WORK_DIR}/<run_id>/": "runner-private step workspaces (not part of the contract)",
}


class ControlRequest(str, Enum):
    """What ``control.json`` asks the runner to do: ``continue`` (the default, or a withdrawn pause),
    ``pause`` at the next safe point, or ``cancel`` (never withdrawn).
    """

    CONTINUE = "continue"
    PAUSE = "pause"
    CANCEL = "cancel"


class Control(Document):
    """``runs/<run_id>/control.json`` (``khai.cv.control.v1``): the host runner's pause, cancel and continue
    write the ``request``; the process advancing the run writes its ``heartbeat`` (epoch seconds) and
    ``owner_pid`` (``None`` once it lets go). Keyword construction; Python values are coerced, not only JSON.
    """

    model_config = ConfigDict(strict=False)
    request: ControlRequest
    command_id: Optional[str] = Field(None, min_length=1)
    reason: Optional[str] = None
    grace_s: Optional[float] = Field(None, ge=0)
    heartbeat: Optional[float] = None
    owner_pid: Optional[int] = None


class RunStatus(str, Enum):
    """A run's status as a host reports it (the engine's ``vocab.RunState``, mapped by the harness runner)."""

    READY = "ready"
    RUNNING = "running"
    PAUSED = "paused"
    AWAITING_DECISION = "awaiting_decision"  # a decision point is open
    SUCCEEDED = "succeeded"  # with kpi_status met or unmet
    FAILED = "failed"
    CANCELLED = "cancelled"  # confirmed stopped


# runs/<run_id>/reports/<name>.json -> its schema (``khai.core.cv.schema.SCHEMAS``)
REPORTS = {"manifest": "run-manifest.v1", "rootcause": "root-cause-report.v1", "search": "search-report.v1"}

__all__ = [
    "CONTROL_FILE",
    "EVENTS_FILE",
    "EXPORT_MANIFEST_FILE",
    "FILES",
    "KEYS_DIR",
    "KEYS_LOCK_FILE",
    "LOCK_FILE",
    "OBJECTS_DIR",
    "OPERATION_LOG_FILE",
    "RECEIPT_FILE",
    "REPORTS",
    "REPORTS_DIR",
    "RESULT_FILE",
    "RUNS_DIR",
    "RUN_FILE",
    "WORK_DIR",
    "Control",
    "ControlRequest",
    "RunStatus",
]
