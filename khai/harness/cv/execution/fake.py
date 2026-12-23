# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Scripted in-memory backends for tests and the local demo. They run nothing.

A scenario says what each job reports::

    {"polls_to_finish": 1, "gpu_seconds_per_job": 600,
     "models": {"example-model": {"evaluate": {"metrics": {"miou": 0.93}},
                                  "latency": {"metrics": {"latency_ms": 80}},
                                  "train": {"error": "out of memory"}}},
     "sessions": {"example-model-b2": {"student": "student-s",
                                       "metrics": {"miou": 0.91, "latency_ms": 24}}}}

Operation Jobs are keyed by model id (the binding's architecture) and recipe step name (the last
part of the job id); gear sessions (every stage of an attempt after its first) by the model the
session runs on (the site binding id). Jobs without an entry succeed with no metrics; a scenario
without a ``sessions`` section scripts no session, and every session request then fails with
``UNSCRIPTED_REASON``. With a ``state_file`` the jobs survive between processes; without one they
live only in memory.
"""

import json
from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from khai.core.cv.container import JobState, JobStatus
from khai.core.cv.schema import workflow_id
from khai.core.cv.schema.packs import CONTRACT_VERSION
from khai.core.errors import NotFoundError
from khai.harness.cv.documents import SCHEMA_VERSION

DEFAULT_COUNT = 10
SESSIONS = "sessions"  # the scenario's section of the gear sessions, by site binding id
UNSCRIPTED_REASON = (
    "The scenario scripts no gear session: no stage after an attempt's first can run on the"
    " scripted backends without its sessions section."
)
_FILES = {
    "evaluate": {"measurements": "measurements.json"},
    "train": {"checkpoint": "model.ckpt"},
    "mine": {"report": "gap_report.json", "selection": "selection.json", "rows": "selected.jsonl"},
    "profile": {"measurements": "latency.json"},
}
_COUNTED = ("mine",)


class _ScriptedBackend(ABC):
    """An ``ExecutionPort`` whose jobs finish after a fixed number of status polls."""

    def __init__(self, scenario: Mapping[str, Any], state_file: Path | None = None) -> None:
        self._scenario = scenario
        self._polls_to_finish = scenario.get("polls_to_finish", 1)
        self._gpu_seconds = scenario.get("gpu_seconds_per_job", 0.0)
        self._state_file = state_file
        self._jobs: dict[str, dict[str, Any]] = self._load()
        self.submitted: list[str] = []
        self.cancelled: list[str] = []

    def submit(self, job_id: str, job: Mapping[str, Any]) -> None:
        if job_id in self._jobs:
            return
        self.submitted.append(job_id)
        self._jobs[job_id] = {"job": dict(job), "polls": 0, "state": JobState.QUEUED}
        self._save()

    def status(self, job_id: str) -> JobStatus | None:
        record = self._jobs.get(job_id)
        if record is None:
            return None
        if not record["state"].terminal:
            record["polls"] += 1
            record["state"] = self._state_after_poll(job_id, record)
            self._save()
        charged = self._gpu_seconds if record["state"].terminal else 0.0
        return JobStatus(
            state=record["state"], error=self._script(job_id).get("error"), gpu_seconds=charged
        )

    def result(self, job_id: str) -> Mapping[str, Any]:
        record = self._jobs.get(job_id)
        if record is None or record["state"] is not JobState.SUCCEEDED:
            raise NotFoundError("no_result", f"Job {job_id} has no result", {"job_id": job_id})
        return self._result(record["job"], self._script(job_id))

    def cancel(self, job_id: str) -> None:
        record = self._jobs.get(job_id)
        if record is not None and not record["state"].terminal:
            self.cancelled.append(job_id)
            record["state"] = JobState.CANCELLED
            self._save()

    def job_timings(self, job_id: str) -> dict[str, dict[str, Any]]:
        """The scenario's Job timing totals scripted for this job's step (``job_timings``)."""
        step = job_id.rsplit(".", 1)[-1]
        scripted = self._scenario.get("job_timings", {}).get(step)
        return {step: dict(scripted)} if scripted else {}

    def placement(self, job_id: str) -> dict[str, Any] | None:
        """The scenario's placement scripted for this job's step (``placement``: the worker it ran
        on and the image it ran in); None for a step the scenario scripts none for."""
        step = job_id.rsplit(".", 1)[-1]
        scripted = self._scenario.get("placement", {}).get(step)
        return dict(scripted) if scripted else None

    def _state_after_poll(self, job_id: str, record: Mapping[str, Any]) -> JobState:
        if record["polls"] < self._polls_to_finish:
            return JobState.RUNNING
        return JobState.FAILED if "error" in self._script(job_id) else JobState.SUCCEEDED

    def _load(self) -> dict[str, dict[str, Any]]:
        if self._state_file is None or not self._state_file.is_file():
            return {}
        stored = json.loads(self._state_file.read_text())
        return {
            job_id: {**record, "state": JobState(record["state"])} for job_id, record in stored.items()
        }

    def _save(self) -> None:
        if self._state_file is None:
            return
        stored = {
            job_id: {**record, "state": record["state"].value} for job_id, record in self._jobs.items()
        }
        self._state_file.write_text(json.dumps(stored, sort_keys=True))

    @abstractmethod
    def _script(self, job_id: str) -> Mapping[str, Any]: ...

    @abstractmethod
    def _result(self, job: Mapping[str, Any], script: Mapping[str, Any]) -> dict[str, Any]: ...


class ScriptedExecution(_ScriptedBackend):
    """Operation Jobs: results are ``PackResult`` documents. ``task_profiles`` maps each model id to
    the task profile its results report.
    """

    def __init__(
        self,
        scenario: Mapping[str, Any],
        task_profiles: Mapping[str, str],
        state_file: Path | None = None,
    ) -> None:
        super().__init__(scenario, state_file)
        self._task_profiles = dict(task_profiles)

    def _script(self, job_id: str) -> Mapping[str, Any]:
        job = self._jobs[job_id]["job"]
        step = job_id.rsplit(".", 1)[-1]
        return self._scenario.get("models", {}).get(job["model"], {}).get(step, {})

    def _result(self, job: Mapping[str, Any], script: Mapping[str, Any]) -> dict[str, Any]:
        result = {
            "contract_version": CONTRACT_VERSION,
            "operation": job["operation"],
            "model": job["model"],
            "task_profile": self._task_profiles[job["model"]],
            "status": "succeeded",
            **_FILES.get(job["operation"], {}),
        }
        if job["operation"] in _COUNTED:
            result["count"] = DEFAULT_COUNT
        if script.get("metrics"):
            result["metrics"] = dict(script["metrics"])
        return result


class ScriptedSessions(_ScriptedBackend):
    """A stand-in for the gear sessions of every stage after an attempt's first, whatever the
    stage's gear: each request reports what the scenario scripts for its model binding (a
    delivered ``student`` and the final ``metrics``). Without the scenario's ``sessions`` section
    every request fails with ``UNSCRIPTED_REASON``, so the loop returns the decision to the plan
    supervisor instead of pretending a stage ran.
    """

    def _script(self, job_id: str) -> Mapping[str, Any]:
        if SESSIONS not in self._scenario:
            return {"error": UNSCRIPTED_REASON}
        return self._scenario[SESSIONS].get(self._jobs[job_id]["job"]["binding"], {})

    def _result(self, job: Mapping[str, Any], script: Mapping[str, Any]) -> dict[str, Any]:
        """The session's result (``khai.core.cv.schema.gears.GearResult``) for the request ``job``."""
        result: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "status": "succeeded",
            "gear": job["gear"],
            # ``GearResult.workflow`` is the id; the request's may be a config (a ``{step: ...}``
            # or custom workflow expands to one)
            "workflow": workflow_id(job),
            "metrics": dict(script.get("metrics", {})),
        }
        if "student" in script:
            result["model_id"] = script["student"]
            result["checkpoint"] = f"{job['output']}/{script['student']}.ckpt"
        return result
