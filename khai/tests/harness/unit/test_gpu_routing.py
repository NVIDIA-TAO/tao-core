# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A plan's GPU type: drafts check it against the workers registered with the gateway (or give it the
first registered worker's), approval keeps the one proposed, and each gear session runs on a worker with a
GPU of the type."""

from types import SimpleNamespace
from unittest import mock

import pytest
from harness_support import Harness, site, task

from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import GpuInfo, WorkerRegistration, has_gpu_type
from khai.core.errors import ConflictError, ProviderError, ValidationError
from khai.harness.cv.context import CvContext
from khai.harness.cv.data_gear import DataGearSessions
from khai.harness.cv.gear_session import GearSite, _resumable, routes
from khai.harness.cv.task import PlanCompiler

A100, GB10 = "NVIDIA A100 80GB PCIe", "NVIDIA GB10"


def registered(worker_id, *names, error=None):
    """A worker's registration with one GPU of each name (or none and ``error``)."""
    shared = {GB10}
    return WorkerRegistration(
        worker_id=worker_id,
        instance_id=f"{worker_id}-boot",
        scope=AccessScope(user_id="user", workspace_id="workspace"),
        target_id=f"{worker_id}-host",
        gpus=tuple(
            GpuInfo(index=index, name=name, memory_mib=81920 if name not in shared else 122_571,
                    shared_memory=name in shared)
            for index, name in enumerate(names)
        ),
        gpu_error=error,
    )


def compiler(*workers):
    return PlanCompiler(site(), workers=lambda: workers)


# --- drafts


def test_a_draft_without_a_gpu_type_gets_the_first_registered_workers_gpu():
    workers = (
        registered("w0", error="nvidia_driver_missing"), registered("w1", A100), registered("w2", GB10)
    )
    draft = compiler(*workers).draft(task())

    assert draft["task"]["gpu_type"] == A100
    assert (
        f"gpu_type: {A100} (worker w1's: the first worker registered with the gateway that lists its GPUs)"
        in draft["defaults_applied"]
    )
    assert draft["summary"]["gpu"] == {
        "type": A100,
        "workers": ["w1"],
        "count": 1,
        "count_basis": "every_gpu_of_worker",
    }


def test_a_gpu_type_a_registered_worker_has_is_kept_in_the_users_words():
    workers = (registered("w1", A100), registered("w2", GB10), registered("w3", GB10))
    draft = compiler(*workers).draft(task(gpu_type="gb10"))

    assert draft["task"]["gpu_type"] == "gb10"
    assert not [line for line in draft["defaults_applied"] if line.startswith("gpu_type")]
    assert draft["summary"]["gpu"] == {
        "type": "gb10",
        "workers": ["w2", "w3"],
        "count": 1,
        "count_basis": "every_gpu_of_worker",
    }


def test_a_gpu_type_no_registered_worker_has_is_refused_with_the_gpus_registered():
    workers = (registered("w1", A100, A100), registered("w2", GB10), registered("w3", A100))
    with pytest.raises(ValidationError) as refused:
        compiler(*workers).draft(task(gpu_type="H100"))

    assert refused.value.code == "gpu_type_unavailable"
    assert refused.value.info.message == (
        "No worker registered with the gateway has H100 GPUs; the GPUs registered now: "
        f"{A100} (w1, w3); {GB10} (w2)"
    )
    assert refused.value.info.to_dict()["details"] == {  # as the tool returns them
        "gpu_type": "H100",
        "available": [
            {
                "gpu_type": A100,
                "memory_gib": 80.0,
                "shared_memory": False,
                "workers": ["w1", "w3"],
                "gpu_count": {"w1": 2, "w3": 1},
            },
            {
                "gpu_type": GB10,
                "memory_gib": 119.7,
                "shared_memory": True,
                "workers": ["w2"],
                "gpu_count": {"w2": 1},
            },
        ],
    }


@pytest.mark.parametrize("workers", [(), (registered("w0", error="nvidia_driver_missing"),)])
@pytest.mark.parametrize("gpu_type", [None, "A100"])
def test_without_a_registered_worker_that_lists_a_gpu_nothing_is_drafted(workers, gpu_type):
    value = task(gpu_type=gpu_type) if gpu_type else task()
    with pytest.raises(ConflictError) as refused:
        compiler(*workers).draft(value)

    assert refused.value.code == "no_gpu_worker"
    assert refused.value.info.message.endswith("Start a worker with a GPU, then ask again")


def test_a_site_without_workers_checks_and_chooses_no_gpu_type():
    """No worker listener (the scripted demo, a gateway without gear execution): drafts as before."""
    assert "gpu_type" not in PlanCompiler(site()).draft(task())["task"]
    draft = PlanCompiler(site()).draft(task(gpu_type="H100"))
    assert draft["task"]["gpu_type"] == "H100"
    assert "gpu" not in draft["summary"]
    assert "workers" not in PlanCompiler(site()).input_requirements()


@pytest.mark.parametrize("gpu_type", ["", "-", "x" * 129])
def test_a_gpu_type_names_a_gpu(gpu_type):
    with pytest.raises(ValidationError) as refused:
        compiler(registered("w1", A100)).draft(task(gpu_type=gpu_type))
    assert refused.value.code == "invalid_task"


def test_the_catalog_lists_the_registered_workers_with_their_gpus():
    workers = (registered("w1", A100), registered("w0", error="nvidia_driver_missing"))
    planning = compiler(*workers).input_requirements()

    assert planning["workers"] == [
        {
            "worker_id": "w1",
            "gpus": [{"index": 0, "name": A100, "memory_gib": 80.0, "shared_memory": False}],
        },
        {"worker_id": "w0", "gpus": [], "gpu_error": "nvidia_driver_missing"},
    ]


# --- approval


def test_an_approved_plan_runs_on_the_gpu_its_proposal_showed(tmp_path):
    """The first registered worker changed since the proposal (a worker restarted, so it registered last):
    the plan keeps the GPU type the user approved, while a registered worker still has it."""
    harness, workers = Harness(tmp_path), [registered("w1", A100), registered("w2", GB10)]
    service = harness.reopen(harness.execution, workers=lambda: tuple(workers))
    proposed = service.propose_plan("propose-1", task())
    assert proposed["task"]["gpu_type"] == A100

    workers.reverse()
    plan_id = service.approve_plan("approve-1")["plan_id"]

    assert service._store.plan(plan_id).spec["source_task"]["gpu_type"] == A100


def test_approval_is_refused_once_no_registered_worker_has_the_proposals_gpu(tmp_path):
    harness, workers = Harness(tmp_path), [registered("w1", A100)]
    service = harness.reopen(harness.execution, workers=lambda: tuple(workers))
    service.propose_plan("propose-1", task())

    workers[:] = [registered("w2", GB10)]
    with pytest.raises(ValidationError) as refused:
        service.approve_plan("approve-1")

    assert refused.value.code == "gpu_type_unavailable"
    assert service.proposal()["proposal"]["task"]["gpu_type"] == A100  # still waiting: nothing was created
    assert service.status()["plans"] == []


def test_the_plans_gpu_type_is_kept_with_its_request_and_given_to_its_stages(tmp_path):
    harness = Harness(tmp_path)
    plan_id = harness.create(task(gpu_type="A100"))
    plan = harness.service._store.plan(plan_id)

    assert plan.spec["source_task"]["gpu_type"] == "A100"
    stage = harness.service._store.stages(plan_id)[0]
    assert harness.service._inputs(plan, stage).gpu_type == "A100"


# --- gear sessions


class Workers:
    """The gateway's compute over several workers (``WorkerComputes``), registered in this order."""

    ROUTES_WORKERS = True

    def __init__(self, *registered_workers):
        self.registered = list(registered_workers)
        self.timings = SimpleNamespace(worker_wait_seconds=0.0, poll_seconds=0.01)
        self.computes = {}

    def workers(self):
        return tuple(self.registered)

    def with_gpu_type(self, gpu_type):
        matching = (
            worker for worker in self.registered if gpu_type is None or has_gpu_type(worker, gpu_type)
        )
        return next(matching, None)

    def for_worker(self, worker_id):
        return self.computes.setdefault(worker_id, SimpleNamespace(worker_id=worker_id))


def sessions_on(tmp_path, workers, **job):
    sessions = DataGearSessions(GearSite(CvContext(None), tmp_path, workers))
    sessions._save("s1", {"job": {"plan_id": "plan-1", "revision": 1, **job}, "state": "submitted"})
    return sessions


def test_a_session_runs_on_the_first_registered_worker_with_its_plans_gpu_type(tmp_path):
    workers = Workers(registered("w1", A100), registered("w2", GB10), registered("w3", GB10))
    sessions = sessions_on(tmp_path, workers, gpu_type="GB10")

    job = sessions._bound("s1", "r1")

    assert job["worker_id"] == "w2"
    assert sessions._load("s1")["job"]["worker_id"] == "w2"
    assert sessions._budget_site(job).compute is workers.computes["w2"]  # every Job of it goes there
    assert sessions._budget_site({"budget": {"gpu_hours": 1.0}, **job}).compute is workers.computes["w2"]


def test_a_session_stays_on_the_worker_its_preflight_check_passed_on(tmp_path):
    """Its Projects and Jobs are there: it stays, even when that worker is gone (it then waits for it)."""
    workers = Workers(registered("w2", GB10), registered("w3", GB10))
    sessions = sessions_on(tmp_path, workers, gpu_type="GB10", worker_id="w3")
    sessions._save("s1", {**sessions._load("s1"), "preflight": {"worker_id": "w3"}})

    workers.registered = [registered("w2", GB10)]

    assert sessions._bound("s1", "r1")["worker_id"] == "w3"


def test_a_session_no_check_passed_for_chooses_its_worker_again(tmp_path):
    workers = Workers(registered("w2", GB10))
    sessions = sessions_on(tmp_path, workers, gpu_type="GB10", worker_id="w9")  # chosen, then left

    assert sessions._bound("s1", "r1")["worker_id"] == "w2"


def test_a_session_recorded_before_workers_were_chosen_stays_on_the_worker_it_checked(tmp_path):
    workers = Workers(registered("w1", A100), registered("w2", A100))
    sessions = sessions_on(tmp_path, workers)
    sessions._save("s1", {**sessions._load("s1"), "preflight": {"worker_id": "w2"}})

    assert sessions._bound("s1", "r1")["worker_id"] == "w2"


def test_without_a_worker_with_the_plans_gpu_type_the_session_fails_its_preflight_check(tmp_path):
    """After the worker wait: resumable like any failed preflight check, naming what is registered."""
    workers = Workers(registered("w1", A100), registered("w0", error="nvidia_driver_missing"))
    sessions = sessions_on(tmp_path, workers, gpu_type="H100")

    with pytest.raises(ProviderError) as failed:
        sessions._bound("s1", "r1")

    assert failed.value.code == "worker_preflight_failed"
    assert _resumable({"error_code": failed.value.code})
    assert failed.value.info.message == (
        "No worker with H100 GPUs is registered for plan plan-1 (waited 0 s); registered:"
        f" w1: {A100}; w0: no GPU listed. Start a worker with H100 GPUs, then resume the plan"
    )
    assert failed.value.info.to_dict()["details"]["available"] == {"w1": [A100], "w0": []}
    assert "worker_id" not in sessions._load("s1")["job"]


def test_a_session_that_chose_no_worker_has_nothing_to_release_or_count(tmp_path):
    """It ran nothing: no Project to close and no worker time, and no worker is asked."""
    sessions = sessions_on(tmp_path, Workers(), budget={"gpu_hours": 1.0})
    record = {**sessions._load("s1"), "gpu_seconds": 5.0, "state": "failed"}

    sessions._release(record)  # Workers has no ``call``: asking a worker would raise

    assert sessions._usage(record) == 5.0
    assert sessions._settled(record) is True


def test_only_a_compute_over_several_workers_routes():
    assert routes(Workers())
    assert not routes(mock.MagicMock())  # a single worker's compute, a test double
    assert not routes(None)
