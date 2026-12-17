# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Scripted in-memory backends for tests and the local demo. They run nothing.

A scenario says what each job reports::

    {"polls_to_finish": 1, "gpu_seconds_per_job": 600,
     "models": {"segformer": {"evaluate": {"metrics": {"miou": 0.93}},
                              "latency": {"metrics": {"latency_ms": 80}},
                              "train": {"error": "out of memory"}}},
     "model_gear": {"segformer-b2": {"student": "student-s",
                                     "metrics": {"miou": 0.91, "latency_ms": 24}}},
     "benchmark": {"winner": 0.9, "baseline": 0.85, "of": 500}}

Operation Jobs are keyed by model id (the binding's architecture) and recipe step name (the last
part of the job id); Model Gear runs by teacher (the site binding id); the final benchmark is one per
plan (``benchmark``: the KPI metric's score of the winner and the baseline, or an ``error``). Jobs
without an entry succeed with no metrics. With a ``state_file`` the jobs survive between processes;
without one they live only in memory.
"""

import json
from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from khai.core.cv.container import JobState, JobStatus
from khai.core.cv.schema.packs import CONTRACT_VERSION
from khai.core.errors import NotFoundError

DEFAULT_COUNT = 10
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


class ScriptedModelGear(_ScriptedBackend):
    """A stand-in for the Model Gear: reports the scripted student for each teacher."""

    def _script(self, job_id: str) -> Mapping[str, Any]:
        teacher = self._jobs[job_id]["job"]["teacher"]["model_id"]
        return self._scenario.get("model_gear", {}).get(teacher, {})

    def _result(self, job: Mapping[str, Any], script: Mapping[str, Any]) -> dict[str, Any]:
        result: dict[str, Any] = {"status": "succeeded", "metrics": dict(script.get("metrics", {}))}
        if "student" in script:
            result["student"] = {"model_id": script["student"]}
            result["checkpoint"] = f"{job['output']}/{script['student']}.ckpt"
        return result


class ScriptedBenchmark(_ScriptedBackend):
    """A stand-in for the final benchmark: reports the scenario's ``benchmark`` scores for the job's
    metric."""

    def _script(self, job_id: str) -> Mapping[str, Any]:
        return self._scenario.get("benchmark", {})

    def _result(self, job: Mapping[str, Any], script: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "status": "succeeded",
            "metric": job["request"]["metric"],
            "winner": script.get("winner"),
            "baseline": script.get("baseline", script.get("winner")),
            "of": script.get("of"),
        }
