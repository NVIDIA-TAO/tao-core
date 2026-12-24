# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A plan's workflow segments and the workers they run on: each segment's allowance is its plan's
GPU-hours over the GPUs it gets there, the segments of an attempt share it whatever worker each ran on, and
the plan's end closes its containers on every one of them."""

from types import SimpleNamespace

import pytest

from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import GpuInfo, WorkerRegistration
from khai.core.errors import ProviderError
from khai.harness.cv.context import CvContext
from khai.harness.cv.gear_session import GearSite, SessionState
from khai.harness.cv.segment_session import SegmentSessions, segment_job_id

RTX = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
PLAN = "plan-1"
NAMES = ("baseline", "round-1", "round-2")


class Worker:
    """One worker's compute: the wall seconds of the plan's Jobs there, and the plans it was told to end."""

    def __init__(self, worker_id, seconds=0.0):
        self.worker_id, self.seconds, self.ended, self.lost = worker_id, seconds, [], False

    def call(self, work, *timeout):
        if self.lost:
            raise ProviderError("worker_disconnected", "The worker is gone", retryable=True)
        return work(self)

    def execution_usage(self, plan_id, project_id):
        assert (plan_id, project_id) == (PLAN, "r1")
        return self.seconds

    def close_plan(self, plan_id):
        self.ended.append(("close", plan_id))

    def cancel_plan(self, plan_id):
        self.ended.append(("cancel", plan_id))


class Workers:
    """The gateway's compute over several workers (``WorkerComputes``)."""

    ROUTES_WORKERS = True

    def __init__(self, **gpus):
        self.computes = {worker_id: Worker(worker_id) for worker_id in gpus}
        self.registered = [
            WorkerRegistration(
                worker_id=worker_id,
                instance_id=f"{worker_id}-boot",
                scope=AccessScope(user_id="user", workspace_id="workspace"),
                target_id=f"{worker_id}-host",
                gpus=tuple(GpuInfo(index=index, name=RTX, memory_mib=97_887) for index in range(count)),
            )
            for worker_id, count in gpus.items()
        ]
        self.timings = SimpleNamespace(worker_wait_seconds=0.0, poll_seconds=0.01)

    def workers(self):
        return tuple(worker for worker in self.registered if not self.computes[worker.worker_id].lost)

    def for_worker(self, worker_id):
        return self.computes[worker_id]


def sessions_on(tmp_path, workers):
    return SegmentSessions(GearSite(CvContext(None), tmp_path, workers))


def ran(sessions, name, worker_id, gpus, *, state=SessionState.SUCCEEDED, seconds=None):
    """Save the session of segment ``name`` as it ran on ``worker_id`` with ``gpus`` GPUs; ``seconds``: the
    attempt's GPU seconds it measured when it ended (as ``_usage`` counted them, unless given)."""
    job = {
        "plan_id": PLAN,
        "revision": 1,
        "segment": {"segment": name},
        "after": list(NAMES[: NAMES.index(name)]),
        "budget": {"gpu_hours": 4.0},
        "budget_counts_gpus": True,
        "budget_gpus": gpus,
        "worker_id": worker_id,
    }
    record = {"job": job, "state": state, "preflight": {"worker_id": worker_id}}
    job_id = segment_job_id(PLAN, 1, name)
    sessions._save(job_id, record)
    record["gpu_seconds"] = sessions._usage(record) if seconds is None else seconds
    sessions._save(job_id, record)
    return job_id


def segment_request(**changes):
    return {
        "plan_id": PLAN,
        "revision": 1,
        "segment": {"segment": "baseline", "steps": []},
        "after": [],
        "binding": "teacher",
        "checkpoint": {"source": "hf://google/model@main", "file": "model.safetensors"},
        "config": {},
        "data": {},
        "kpi": {},
        "methods": {},
        "budget": {"gpu_hours": 2.0},
        "ops": ["evaluate"],
        "rounds": 1,
        **changes,
    }


@pytest.fixture
def submitted(tmp_path, monkeypatch):
    """The job a segment session is saved with once submitted (its driver never runs)."""
    monkeypatch.setattr(SegmentSessions, "_drive", lambda self, job_id: None)

    def submit(compute=None, **changes):
        sessions = SegmentSessions(GearSite(CvContext(None), tmp_path, compute, gpus=8))
        sessions.submit("s1", segment_request(**changes))
        return sessions._load("s1")["job"]

    return submit


def test_a_segments_allowance_is_its_plans_gpu_hours_over_its_gpus(submitted):
    job = submitted(gpu_count=2, budget_counts_gpus=True)
    assert (job["budget_gpus"], job["execution_budget_seconds"]) == (2, 3600.0)  # 2 GPU-hours on 2 GPUs


def test_a_segment_of_a_plan_whose_budget_counts_no_gpus_keeps_its_wall_time(submitted):
    job = submitted()
    assert (job.get("budget_gpus"), job["execution_budget_seconds"]) == (None, 7200.0)


def test_an_attempts_segments_share_one_allowance_whatever_worker_each_ran_on(tmp_path):
    """Each worker's wall time times the GPUs the plan had there; a segment that goes back to a worker does
    not count its earlier time there twice."""
    workers = Workers(a=2, b=8)
    sessions = sessions_on(tmp_path, workers)
    workers.computes["a"].seconds = 100.0
    first = ran(sessions, "baseline", "a", 2)
    workers.computes["b"].seconds = 50.0
    second = ran(sessions, "round-1", "b", 8)
    workers.computes["a"].seconds = 130.0  # 30 s more on the first worker
    third = ran(sessions, "round-2", "a", 2)

    used = [sessions._load(job_id)["gpu_seconds"] for job_id in (first, second, third)]
    assert used == [200.0, 200.0 + 400.0, 260.0 + 400.0]
    assert sessions.status(third).gpu_seconds == 660.0  # read again: nothing is counted twice


def test_what_a_segment_used_on_a_worker_that_is_gone_still_counts(tmp_path):
    """The worker is not asked (it would be waited for): its segment's session measured it when it ended."""
    workers = Workers(a=2, b=2)
    sessions = sessions_on(tmp_path, workers)
    workers.computes["a"].seconds = 100.0
    ran(sessions, "baseline", "a", 2)
    workers.computes["a"].lost = True
    workers.computes["b"].seconds = 10.0
    second = ran(sessions, "round-1", "b", 2)

    assert sessions._load(second)["gpu_seconds"] == 220.0


def test_the_plans_end_closes_its_containers_on_every_worker_its_segments_ran_on(tmp_path):
    workers = Workers(a=2, b=2, c=2)
    sessions = sessions_on(tmp_path, workers)
    job_ids = [ran(sessions, name, worker, 2) for name, worker in zip(NAMES, ("a", "b", "a"))]

    sessions.close(job_ids)

    ended = {worker_id: worker.ended for worker_id, worker in workers.computes.items()}
    assert ended == {"a": [("close", PLAN)], "b": [("close", PLAN)], "c": []}  # each once


def test_an_earlier_worker_that_is_gone_does_not_hold_up_the_plans_end(tmp_path):
    """A call to a lost worker waits for it to come back: only the last segment's worker is waited for (a
    worker without its gateway stops its containers by itself)."""
    workers = Workers(a=2, b=2)
    sessions = sessions_on(tmp_path, workers)
    job_ids = [ran(sessions, name, worker, 2) for name, worker in zip(NAMES, ("a", "b"))]
    workers.computes["a"].lost = True
    asked = []
    workers.computes["a"].call = lambda work, *timeout: asked.append(work)

    sessions.close(job_ids)

    assert asked == [] and workers.computes["b"].ended == [("close", PLAN)]


def test_closing_a_plan_whose_segments_chose_no_worker_asks_none(tmp_path):
    workers = Workers(a=2)
    sessions = sessions_on(tmp_path, workers)
    job_id = segment_job_id(PLAN, 1, "baseline")
    sessions._save(job_id, {"job": {"plan_id": PLAN, "revision": 1}, "state": SessionState.FAILED})

    sessions.close([job_id, segment_job_id(PLAN, 1, "round-1")])  # the second was never recorded

    assert workers.computes["a"].ended == []
