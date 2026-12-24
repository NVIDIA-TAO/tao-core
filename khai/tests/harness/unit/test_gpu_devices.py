# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A plan's GPUs (``gpu_devices``: host indexes, or ``gpu_count``: how many): drafts check them against the
workers registered with the gateway, the plan's stages and gear sessions carry them, each session runs on a
worker that has them, its containers get only them (which they number 0..n-1) and its bindings train on all
of them; the GPU-hour budget counts each of them (GPUs x hours), and a session saved before counts wall
time."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from harness_support import Harness, site, task

from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import (
    GpuInfo,
    WorkerRegistration,
    has_gpu_count,
    has_gpu_devices,
    has_gpu_type,
)
from khai.core.errors import ProviderError, ValidationError
from khai.harness.cv.context import CvContext
from khai.harness.cv.data_gear import DataGearSessions, _with_gpus
from khai.harness.cv.gear_session import GearSite
from khai.harness.cv.jobs import pin_gpus
from khai.harness.cv.runner.staging import _check_gpus
from khai.harness.cv.task import PlanCompiler

RTX, A100 = "NVIDIA RTX PRO 6000 Blackwell Server Edition", "NVIDIA A100 80GB PCIe"


def registered(worker_id, *names):
    """A worker's registration with one GPU of each name, indexed in order."""
    return WorkerRegistration(
        worker_id=worker_id,
        instance_id=f"{worker_id}-boot",
        scope=AccessScope(user_id="user", workspace_id="workspace"),
        target_id=f"{worker_id}-host",
        gpus=tuple(GpuInfo(index=index, name=name, memory_mib=97_887) for index, name in enumerate(names)),
    )


def compiler(*workers):
    return PlanCompiler(site(), workers=lambda: workers)


# --- the worker contract


def test_a_worker_has_gpus_when_it_lists_one_of_the_type_at_each_index():
    worker = registered("w1", A100, RTX, RTX)
    assert has_gpu_devices(worker, [1, 2])
    assert has_gpu_devices(worker, [1, 2], "RTX PRO 6000")
    assert not has_gpu_devices(worker, [0, 1], "RTX PRO 6000")  # GPU 0 is an A100
    assert not has_gpu_devices(worker, [2, 3])  # no GPU 3


# --- drafts


def test_a_draft_keeps_the_gpus_a_registered_worker_has_and_shows_them():
    workers = (registered("w1", RTX), registered("w2", *[RTX] * 8))
    draft = compiler(*workers).draft(task(gpu_type="RTX PRO 6000", gpu_devices=[0, 4]))

    assert draft["task"]["gpu_devices"] == [0, 4]
    assert draft["summary"]["gpu"] == {
        "type": "RTX PRO 6000",
        "workers": ["w2"],
        "devices": [0, 4],
        "count": 2,
        "count_basis": "gpu_devices",
    }


def test_a_draft_that_names_its_gpus_but_no_type_gets_their_type():
    workers = (registered("w1", A100), registered("w2", *[RTX] * 8))
    draft = compiler(*workers).draft(task(gpu_devices=[0, 1]))

    assert draft["task"]["gpu_type"] == RTX  # w1 has a GPU 0 but no GPU 1: w2's GPUs 0 and 1
    workers = (registered("w1", A100, A100), registered("w2", *[RTX] * 8))
    draft = compiler(*workers).draft(task(gpu_devices=[5, 6]))

    assert draft["task"]["gpu_type"] == RTX
    assert f"gpu_type: {RTX} (the type of GPUs 5, 6 on worker w2, the first worker registered with them)" in (
        draft["defaults_applied"]
    )


@pytest.mark.parametrize("gpu_type", [None, "A100"])
def test_gpus_no_registered_worker_has_are_refused_with_the_gpus_registered(gpu_type):
    workers = (registered("w1", RTX, RTX), registered("w2", A100))
    value = task(gpu_devices=[1, 2], **({"gpu_type": gpu_type} if gpu_type else {}))
    with pytest.raises(ValidationError) as refused:
        compiler(*workers).draft(value)

    assert refused.value.code == "gpu_devices_unavailable"
    of_type = f" {gpu_type}" if gpu_type else ""
    assert refused.value.info.message == (
        f"No worker registered with the gateway has{of_type} GPUs at indexes 1, 2; the GPUs registered now:"
        f" w1: 0 {RTX}, 1 {RTX}; w2: 0 {A100}"
    )
    details = refused.value.info.to_dict()["details"]
    assert (details["gpu_devices"], details["gpu_type"]) == ([1, 2], gpu_type)
    assert [gpu["index"] for gpu in details["available"]["w1"]] == [0, 1]


def test_gpus_of_another_type_than_the_plans_are_refused():
    workers = (registered("w1", A100, RTX),)
    with pytest.raises(ValidationError) as refused:
        compiler(*workers).draft(task(gpu_type="A100", gpu_devices=[0, 1]))
    assert refused.value.code == "gpu_devices_unavailable"


@pytest.mark.parametrize("devices", [[], [-1], [0, 0], ["all"], list(range(65))])
def test_gpu_devices_name_distinct_gpu_indexes(devices):
    with pytest.raises(ValidationError) as refused:
        compiler(registered("w1", RTX)).draft(task(gpu_devices=devices))
    assert refused.value.code == "invalid_task"


def test_a_draft_without_gpus_shows_none_and_runs_on_every_gpu():
    draft = compiler(registered("w1", *[RTX] * 8)).draft(task())
    assert "gpu_devices" not in draft["task"]
    assert "devices" not in draft["summary"]["gpu"]


# --- the plan's stages and gear sessions


def test_the_plans_gpus_are_kept_with_its_request_and_given_to_its_stages(tmp_path):
    harness = Harness(tmp_path)
    plan_id = harness.create(task(gpu_devices=[2, 3]))
    plan = harness.service._store.plan(plan_id)

    assert plan.spec["source_task"]["gpu_devices"] == [2, 3]
    stage = harness.service._store.stages(plan_id)[0]
    assert harness.service._inputs(plan, stage).gpu_devices == (2, 3)


class Workers:
    """The gateway's compute over several workers (``WorkerComputes``), registered in this order."""

    ROUTES_WORKERS = True

    def __init__(self, *registered_workers):
        self.registered = list(registered_workers)
        self.timings = SimpleNamespace(worker_wait_seconds=0.0, poll_seconds=0.01)
        self.computes = {}

    def workers(self):
        return tuple(self.registered)

    def with_gpu_type(self, gpu_type, gpu_devices=None, *, gpu_count=None):
        return next(
            (
                worker
                for worker in self.registered
                if (gpu_type is None or has_gpu_type(worker, gpu_type))
                and (not gpu_devices or has_gpu_devices(worker, gpu_devices, gpu_type))
                and (not gpu_count or has_gpu_count(worker, gpu_count, gpu_type))
            ),
            None,
        )

    def for_worker(self, worker_id):
        return self.computes.setdefault(worker_id, SimpleNamespace(worker_id=worker_id))


def sessions_on(tmp_path, workers, **job):
    sessions = DataGearSessions(GearSite(CvContext(None), tmp_path, workers, gpus=8))
    sessions._save("s1", {"job": {"plan_id": "plan-1", "revision": 1, **job}, "state": "submitted"})
    return sessions


def test_a_session_runs_on_the_first_registered_worker_with_its_plans_gpus(tmp_path):
    workers = Workers(registered("w1", RTX, RTX), registered("w2", *[RTX] * 8))
    sessions = sessions_on(tmp_path, workers, gpu_type="RTX PRO 6000", gpu_devices=[4, 5])

    job = sessions._bound("s1", "r1")

    assert job["worker_id"] == "w2"
    site = sessions._budget_site(job)
    assert (site.compute, site.gpu_devices, site.gpus) == (workers.computes["w2"], (4, 5), 2)


def test_without_a_worker_with_the_plans_gpus_the_session_fails_its_preflight_check(tmp_path):
    workers = Workers(registered("w1", RTX, RTX))
    sessions = sessions_on(tmp_path, workers, gpu_type="RTX PRO 6000", gpu_devices=[4, 5])

    with pytest.raises(ProviderError) as failed:
        sessions._bound("s1", "r1")

    assert failed.value.code == "worker_preflight_failed"
    assert failed.value.info.message.startswith(
        "No worker with RTX PRO 6000 GPUs at indexes 4, 5 is registered for plan plan-1"
    )
    assert failed.value.info.to_dict()["details"]["gpu_devices"] == [4, 5]


def test_a_session_without_gpus_gets_the_sites_gpus(tmp_path):
    sessions = sessions_on(tmp_path, Workers(registered("w1", RTX)), gpu_type="RTX PRO 6000")
    site = sessions._budget_site(sessions._bound("s1", "r1"))
    assert (site.gpu_devices, site.gpus) == (None, 8)


def test_a_session_saved_before_its_budget_counted_gpus_keeps_its_allowance(tmp_path):
    """A session saved with its allowance and no ``budget_gpus`` keeps it: its wall time is charged as
    approved, whatever the GPUs."""
    budget = {"budget": {"gpu_hours": 2.0}, "execution_budget_seconds": 7200.0, "execution_budget_group": "g"}
    workers = Workers(registered("w1", *[RTX] * 8))
    pinned = sessions_on(tmp_path / "a", workers, gpu_devices=[0, 1], **budget)
    every = sessions_on(tmp_path / "b", workers, **budget)

    sites = [sessions._budget_site(sessions._bound("s1", "r1")) for sessions in (pinned, every)]

    assert [(site.execution_budget_seconds, site.execution_budget_group) for site in sites] == [
        (7200.0, "g"),
        (7200.0, "g"),
    ]
    assert [site.gpu_devices for site in sites] == [(0, 1), None]


# --- the bindings' configuration


def test_a_binding_on_the_plans_gpus_runs_each_gpu_section_on_all_of_them():
    config = {
        "train": {"num_gpus": 8, "gpu_ids": list(range(8)), "num_epochs": 3},
        "evaluate": {"batch_size": 4},
        "inference": {"num_gpus": 1, "gpu_ids": [0]},
        "export": {"gpu_id": 0},
        "custom": {"num_gpus": 4},
        "model": {"arch": "vit"},
    }
    pinned = pin_gpus(config, 2)

    for name in ("train", "evaluate", "inference", "custom"):
        assert (pinned[name]["num_gpus"], pinned[name]["gpu_ids"]) == (2, [0, 1]), name
    assert pinned["train"]["num_epochs"] == 3
    assert pinned["export"] == {"gpu_id": 0} and pinned["model"] == {"arch": "vit"}
    assert "gpu_ids" not in pin_gpus({"model": {}}, 2)["model"]  # sections it does not have stay out
    assert config["train"]["num_gpus"] == 8  # the binding's own configuration is unchanged


def test_staging_checks_the_bindings_training_as_it_runs_on_the_plans_gpus():
    """A catalog binding that trains on 8 GPUs runs on a plan's 2 (``pin_gpus``); on a site with 2 GPUs
    and no plan GPUs it is still refused."""
    host = SimpleNamespace(binding=SimpleNamespace(id="siglip2", config={"train": {"num_gpus": 8}}))

    _check_gpus(host, 2, pinned=True)
    with pytest.raises(Exception) as refused:
        _check_gpus(host, 2)
    assert "trains on 8 GPUs" in str(refused.value)


# --- a GPU count (``gpu_count``): how many GPUs of one worker the plan gets


def test_a_draft_keeps_a_gpu_count_a_registered_worker_has_and_shows_it_with_its_budget():
    workers = (registered("w1", RTX), registered("w2", *[RTX] * 8))
    draft = compiler(*workers).draft(task(gpu_type="RTX PRO 6000", gpu_count=4))

    assert draft["task"]["gpu_count"] == 4
    assert draft["summary"]["gpu"] == {
        "type": "RTX PRO 6000",
        "workers": ["w2"],
        "count": 4,
        "count_basis": "gpu_count",
    }
    budget = draft["summary"]["execution_constraints"]["budget"]
    assert (budget["multiplied_by_gpu_count"], budget["gpu_count"], budget["gpu_count_basis"]) == (
        True,
        4,
        "gpu_count",
    )
    assert "10 GPU-hours (active-Job hours x GPUs; the plan uses 4 GPUs)" in draft["summary"][
        "execution_disclosure"
    ]


def test_a_draft_that_asks_for_a_gpu_count_but_no_type_gets_the_type_of_a_worker_with_that_many():
    workers = (registered("w1", A100), registered("w2", RTX, RTX))
    draft = compiler(*workers).draft(task(gpu_count=2))

    assert draft["task"]["gpu_type"] == RTX
    assert f"gpu_type: {RTX} (worker w2's: the first worker registered with 2 GPUs of one type)" in (
        draft["defaults_applied"]
    )


@pytest.mark.parametrize("gpu_type", [None, "RTX PRO 6000"])
def test_a_gpu_count_no_registered_worker_has_is_refused_with_the_most_per_instance(gpu_type):
    workers = (registered("w1", RTX, RTX), registered("w2", A100))
    with pytest.raises(ValidationError) as refused:
        compiler(*workers).draft(task(gpu_count=4, **({"gpu_type": gpu_type} if gpu_type else {})))

    assert refused.value.code == "gpu_count_unavailable"
    of_type = f" {gpu_type}" if gpu_type else ""
    assert refused.value.info.message == (
        f"No worker registered with the gateway has 4{of_type} GPUs: a plan runs on one instance, which has"
        f" at most 2{of_type} GPUs per instance now; the GPUs registered now: w1: 2 x {RTX}; w2: 1 x {A100}"
    )
    details = refused.value.info.to_dict()["details"]
    assert (details["gpu_count"], details["max_gpus_per_instance"]) == (4, 2)


def test_a_gpu_count_and_gpu_devices_that_disagree_are_refused():
    with pytest.raises(ValidationError) as refused:
        compiler(registered("w1", *[RTX] * 4)).draft(task(gpu_count=3, gpu_devices=[0, 1]))
    assert refused.value.code == "invalid_task"
    issues = refused.value.detail["issues"]
    assert any("gpu_count is 3 but gpu_devices names 2 GPUs" in issue for issue in issues)


def test_a_draft_without_a_gpu_count_counts_every_gpu_of_its_worker():
    draft = compiler(registered("w1", *[RTX] * 8)).draft(task())

    assert (draft["summary"]["gpu"]["count"], draft["summary"]["gpu"]["count_basis"]) == (
        8,
        "every_gpu_of_worker",
    )
    disclosure = draft["summary"]["execution_disclosure"]
    assert "the plan uses every GPU of the worker it runs on (8 now)" in disclosure


def test_a_multi_instance_request_is_refused_with_the_most_gpus_one_instance_has():
    workers = (registered("w1", RTX, RTX), registered("w2", *[A100] * 4))
    with pytest.raises(ValidationError) as refused:
        compiler(*workers).draft(task(model={"id": "teacher-a", "config": {"train": {"num_nodes": 4}}}))

    issues = refused.value.detail["issues"]
    assert any("runs a plan on a single instance" in issue for issue in issues)
    assert (
        f"gpu_count: a plan runs on one instance with at most 4 GPUs per instance (worker w2: 4 x {A100});"
        " ask for up to 4 GPUs on one instance instead"
    ) in issues


def test_the_plans_gpu_count_and_budget_basis_are_given_to_its_stages(tmp_path):
    harness = Harness(tmp_path)
    plan_id = harness.create(task(gpu_count=2))
    plan = harness.service._store.plan(plan_id)
    stage = harness.service._store.stages(plan_id)[0]

    inputs = harness.service._inputs(plan, stage)
    assert (inputs.gpu_count, inputs.budget_counts_gpus) == (2, True)
    budget = harness.service.status(plan_id)["budget"]
    assert (budget["gpu_count"], budget["gpu_count_basis"]) == (2, "gpu_count")

    # a plan approved before its GPU-hours counted GPUs keeps counting wall time
    old = dict(plan.spec, execution_constraints={"budget": {"multiplied_by_gpu_count": False}})
    assert harness.service._inputs(replace(plan, spec=old), stage).budget_counts_gpus is False


def test_a_session_with_a_gpu_count_gets_that_many_gpus_of_its_type_and_its_allowance_over_them(tmp_path):
    workers = Workers(registered("w1", RTX), registered("w2", A100, *[RTX] * 4))
    sessions = sessions_on(
        tmp_path,
        workers,
        gpu_type="RTX PRO 6000",
        gpu_count=2,
        budget={"gpu_hours": 2.0},
        budget_counts_gpus=True,
        execution_budget_group="g",
        execution_budget_seconds=3600.0,
        budget_gpus=2,
    )

    job = sessions._bound("s1", "r1")

    assert (job["worker_id"], job["gpu_devices"], job["budget_gpus"]) == ("w2", [1, 2], 2)
    site = sessions._budget_site(job)
    assert (site.gpu_devices, site.gpus) == ((1, 2), 2)
    # 2 GPU-hours over 2 GPUs: 1 hour of wall time on the worker
    allowance = (site.execution_budget_seconds, site.execution_budget_group, site.legacy_budget)
    assert allowance == (3600.0, "g", False)
    assert sessions._load("s1")["job"]["gpu_devices"] == [1, 2]  # saved before any Job


def test_without_a_worker_with_the_plans_gpu_count_the_session_fails_its_preflight_check(tmp_path):
    workers = Workers(registered("w1", RTX, RTX))
    sessions = sessions_on(tmp_path, workers, gpu_type="RTX PRO 6000", gpu_count=4)

    with pytest.raises(ProviderError) as failed:
        sessions._bound("s1", "r1")

    assert failed.value.info.message.startswith(
        "No worker with 4 RTX PRO 6000 GPUs is registered for plan plan-1"
    )
    assert failed.value.info.to_dict()["details"]["gpu_count"] == 4


def test_a_session_on_every_gpu_counts_its_workers_gpus_once_it_chose_it(tmp_path):
    """Without a GPU count or GPUs, the allowance waits for the worker (no Job is submitted before):
    4 GPU-hours on a worker with 8 GPUs are 30 minutes of wall time."""
    workers = Workers(registered("w1", *[RTX] * 8))
    job = {"budget": {"gpu_hours": 4.0}, "budget_counts_gpus": True, "execution_budget_group": "g"}
    sessions = sessions_on(tmp_path, workers, gpu_type="RTX PRO 6000", **job)
    assert sessions._budget_site(sessions._load("s1")["job"]).legacy_budget is True  # nothing to submit yet

    site = sessions._budget_site(sessions._bound("s1", "r1"))

    assert sessions._load("s1")["job"]["budget_gpus"] == 8
    assert (site.gpu_devices, site.execution_budget_seconds, site.legacy_budget) == (None, 1800.0, False)


def test_a_session_on_one_worker_counts_the_plans_gpus_when_submitted(tmp_path):
    sessions = DataGearSessions(GearSite(CvContext(None), tmp_path, SimpleNamespace(), gpus=4))
    counted = {"budget_counts_gpus": True}

    assert sessions._submitted_gpus({**counted, "gpu_count": 2}) == 2
    assert sessions._submitted_gpus({**counted, "gpu_devices": [0, 1, 2]}) == 3
    assert sessions._submitted_gpus(counted) == 4  # every GPU: the site's
    assert sessions._submitted_gpus({"gpu_count": 2}) is None  # a plan whose budget counts no GPUs


def test_a_sessions_gpu_hours_are_its_wall_time_times_its_gpus(tmp_path):
    """The worker measures wall time; the plan is charged it times the GPUs its budget counts, and a
    session saved before (no ``budget_gpus``) is charged the wall time alone."""
    workers = Workers(registered("w1", *[RTX] * 8))
    measured = SimpleNamespace(call=lambda work, *timeout: 1800.0)
    workers.computes["w1"] = measured
    job = {"budget": {"gpu_hours": 4.0}, "worker_id": "w1"}
    counted = sessions_on(tmp_path / "a", workers, **job, budget_gpus=2)
    saved_before = sessions_on(tmp_path / "b", workers, **job)

    assert counted._usage(counted._load("s1")) == 3600.0
    assert saved_before._usage(saved_before._load("s1")) == 1800.0


def test_a_data_gear_round_records_the_gpus_its_budget_counts():
    rounds = [{"iteration": 0, "decisions": []}, {"iteration": 1, "cost": {"execution_seconds": 60.0}}]

    assert _with_gpus(rounds, 4)[1]["cost"] == {"execution_seconds": 60.0, "gpus": 4}
    assert _with_gpus(rounds, 4)[0] == rounds[0]
    assert _with_gpus(rounds, None) == rounds  # a session whose budget counts no GPUs
