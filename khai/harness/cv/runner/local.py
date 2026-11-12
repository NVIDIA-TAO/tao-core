# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A local backend for development and tests: each Job runs as ``khai-op run`` in a child process on this
machine.

Each Job has its own folder ``<root>/<job_id>/`` laid out as in the operation container (contract v2,
``khai.core.cv.container``): ``job.json``, ``inputs/<sha256>``, ``outputs/`` (``result.json``,
``manifest.json``), ``progress.jsonl`` and the ``cancel`` file. ``LocalOperations`` is both the
``ExecutionPort`` (submit / status / result / cancel by Job id) and the ``JobFiles`` (stage / outputs)
the runner's ``OperationClient`` takes. ``command`` is the ``khai-op`` to run, for example the khai.cv
environment's: this process never imports the operation package. Production runs the same Jobs in the
compute Project's container (khai.integrations) instead.

A cancel writes the Job's ``cancel`` file; a process still running one cancel poll later
(``packs.container.cancel_poll_s`` plus ``runner.engine.process_poll_s``) is terminated, as stopping the
compute Project's container would. A Job's exit code is kept in its folder once its process ends. A
process this object did not start (an earlier host process) cannot be re-attached: such a Job is read
from its ``result.json``, or reported failed when it has none. A failed process's error ends with the
last lines of its ``process.log``, bounded, with secret-looking values masked.
"""

import json
import os
import re
import shutil
import signal
import subprocess
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from khai.core.cv.container import (
    CANCEL_FILE,
    INPUTS_DIR,
    JOB_FILE,
    OUTPUTS_DIR,
    RESULT_FILE,
    Exit,
    JobState,
    JobStatus,
)
from khai.core.cv.defaults import load as load_defaults
from khai.core.cv.validation import atomic_json
from khai.harness.cv.runner.operations import OperationPorts

EXIT_FILE = "exit_code"  # <job folder>/exit_code: the ended process's exit code
PROCESS_LOG = "process.log"  # <job folder>/process.log: the child's stdout and stderr
LOST = "the local khai-op process ended without a result (started by an earlier host process)"
# A failed process's error ends with the last lines of its output (its traceback), bounded.
LOG_TAIL_LINES = 12
LOG_TAIL_CHARS = 1500
SECRET = re.compile(
    r"(?i)((?:api[_-]?key|token|secret|password|authorization)\s*[=:]\s*)\S+|bearer\s+\S+|sk-[\w-]{8,}"
)
STATES = {Exit.SUCCEEDED: JobState.SUCCEEDED, Exit.CANCELLED: JobState.CANCELLED}
RESULT_STATES = {"succeeded": JobState.SUCCEEDED, "cancelled": JobState.CANCELLED}


class LocalOperations:
    """Jobs as ``khai-op run`` child processes in folders under ``root`` (``command``: the ``khai-op``
    to run); both the ``ExecutionPort`` and the ``JobFiles``.
    """

    def __init__(self, root: str | Path, command: Sequence[str] = ("khai-op",)) -> None:
        self.root, self.command = Path(root).resolve(), tuple(command)
        self._processes: dict[str, subprocess.Popen] = {}
        self._cancelled: dict[str, float] = {}  # Job id -> when its cancel was asked (monotonic)
        defaults = load_defaults()
        self._stop_after = (
            defaults["packs"]["container"]["cancel_poll_s"]
            + defaults["runner"]["engine"]["process_poll_s"]
        )

    def folder(self, job_id: str) -> Path:
        """The Job's folder."""
        return self.root / job_id

    # JobFiles
    def stage(self, job_id: str, files: Mapping[str, Path]) -> None:
        """Link (or copy) each ``sha256 -> file`` into the Job's ``inputs/``; an object already there
        is kept.
        """
        inputs = self.folder(job_id) / INPUTS_DIR
        inputs.mkdir(parents=True, exist_ok=True)
        for sha256, source in files.items():
            target = inputs / sha256
            if target.exists():
                continue
            try:
                os.link(source, target)
            except OSError:
                shutil.copyfile(source, target)

    def outputs(self, job_id: str) -> Path:
        """The Job's outputs folder."""
        return self.folder(job_id) / OUTPUTS_DIR

    # ExecutionPort
    def submit(self, job_id: str, job: Mapping[str, Any]) -> None:
        """Write ``job.json`` and start ``khai-op run``; a Job id this backend already has is left
        alone.
        """
        folder = self.folder(job_id)
        if (folder / JOB_FILE).is_file():
            return
        folder.mkdir(parents=True, exist_ok=True)
        atomic_json(folder / JOB_FILE, dict(job))
        argv = [
            *self.command,
            "run",
            "--job",
            str(folder / JOB_FILE),
            "--inputs",
            str(folder / INPUTS_DIR),
            "--outputs",
            str(folder / OUTPUTS_DIR),
        ]
        with (folder / PROCESS_LOG).open("wb") as log:
            self._processes[job_id] = subprocess.Popen(
                argv, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )

    def status(self, job_id: str) -> JobStatus | None:
        """The Job's state from its process and exit code; ``None`` for a Job this backend never had."""
        folder = self.folder(job_id)
        if not (folder / JOB_FILE).is_file():
            return None
        code = self._exit_code(job_id)
        if code is None:
            process = self._processes.get(job_id)
            if process is None:
                return self._from_result(job_id)
            if not self._overdue(job_id):
                return JobStatus(JobState.RUNNING)
            code = self._stop(job_id, process)
        state = STATES.get(code, JobState.FAILED)
        error = None
        if state is not JobState.SUCCEEDED:
            tail = self._log_tail(job_id)
            error = f"khai-op exited {code}" + (f"; its last output: {tail}" if tail else "")
        return JobStatus(state, error, self._gpu_seconds(job_id))

    def _log_tail(self, job_id: str) -> str:
        """The last lines of the Job's ``process.log``, bounded, with secret-looking values masked."""
        log = self.folder(job_id) / PROCESS_LOG
        if not log.is_file():
            return ""
        lines = [line.strip() for line in log.read_text(errors="replace").splitlines() if line.strip()]
        tail = " | ".join(lines[-LOG_TAIL_LINES:])[-LOG_TAIL_CHARS:]
        return SECRET.sub(lambda match: f"{match.group(1) or ''}[redacted]", tail)

    def result(self, job_id: str) -> Mapping[str, Any]:
        """The Job's ``result.json``."""
        return json.loads((self.outputs(job_id) / RESULT_FILE).read_text())

    def cancel(self, job_id: str) -> None:
        """Ask the Job to stop at its next safe point (its ``cancel`` file); the process confirms by
        ending.
        """
        folder = self.folder(job_id)
        if folder.is_dir():
            (folder / CANCEL_FILE).touch()
            self._cancelled.setdefault(job_id, time.monotonic())

    def _overdue(self, job_id: str) -> bool:
        """A cancel was asked and the process has had one cancel poll to stop by itself."""
        asked = self._cancelled.get(job_id)
        return asked is not None and time.monotonic() - asked > self._stop_after

    def _stop(self, job_id: str, process: subprocess.Popen) -> int:
        """Terminate a process group that did not stop after its cancel (SIGTERM, then SIGKILL after
        the grace, so the Job's own child processes stop too), then record it cancelled.
        """
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(self._stop_after)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        _atomic_text(self.folder(job_id) / EXIT_FILE, str(int(Exit.CANCELLED)))
        return int(Exit.CANCELLED)

    def _exit_code(self, job_id: str) -> int | None:
        """The ended process's exit code, kept in the Job's folder; ``None`` while it runs or when
        unknown.
        """
        saved = self.folder(job_id) / EXIT_FILE
        if saved.is_file():
            return int(saved.read_text())
        process = self._processes.get(job_id)
        if process is None or process.poll() is None:
            return None
        _atomic_text(saved, str(process.returncode))
        return process.returncode

    def _from_result(self, job_id: str) -> JobStatus:
        """A Job whose process this object did not start: its ``result.json`` says how it ended."""
        result = self.outputs(job_id) / RESULT_FILE
        if not result.is_file():
            return JobStatus(JobState.FAILED, LOST)
        state = RESULT_STATES.get(json.loads(result.read_text()).get("status"), JobState.FAILED)
        return JobStatus(
            state, None if state is JobState.SUCCEEDED else "see result.json", self._gpu_seconds(job_id)
        )

    def _gpu_seconds(self, job_id: str) -> float:
        """The GPU time ``result.json`` reports (``usage.gpu_seconds``); 0 when it reports none."""
        result = self.outputs(job_id) / RESULT_FILE
        if not result.is_file():
            return 0.0
        usage = json.loads(result.read_text()).get("usage") or {}
        return float(usage.get("gpu_seconds") or 0.0)


def _atomic_text(path: Path, text: str) -> None:
    """Write ``text`` atomically (temp file, then replace) so a crash never leaves a partial file."""
    pending = path.with_name(f"{path.name}.pending")
    pending.write_text(text)
    os.replace(pending, path)


def local_ports(root: str | Path, command: Sequence[str] = ("khai-op",)) -> OperationPorts:
    """Both ports of the ``OperationClient`` on one ``LocalOperations`` under ``root``."""
    local = LocalOperations(root, command)
    return OperationPorts(local, local)


__all__ = ["LocalOperations", "local_ports"]
