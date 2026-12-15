# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A plan's GPUs (``gpu_devices``: host indexes): drafts check them against the workers registered with
the gateway, the plan's stages and gear sessions carry them, each session runs on a worker that has them,
its containers get only them (which they number 0..n-1) and its bindings train on all of them; the GPU-hour
budget counts wall time as for a plan on every GPU."""

from types import SimpleNamespace

import pytest
from harness_support import Harness, site, task

from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import GpuInfo, WorkerRegistration, has_gpu_devices, has_gpu_type
from khai.core.errors import ProviderError, ValidationError
from khai.core.validation import thaw_json
from khai.harness.cv.context import CvContext
from khai.harness.cv.data_gear import DataGearSessions
from khai.harness.cv.gear_session import GearSite
from khai.harness.cv.runner.staging import _check_gpus, pin_gpus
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
    assert draft["summary"]["gpu"] == {"type": "RTX PRO 6000", "workers": ["w2"], "devices": [0, 4]}


def test_a_draft_and_its_refusal_list_the_sites_gpus():
    """What the CV agent resolves "this device" and a required GPU memory against (``site_gpus``)."""
    workers = (registered("w1", RTX), registered("w2", RTX, A100))
    site_gpus = [
        {"gpu_type": RTX, "memory_gib": 95.6, "shared_memory": False, "workers": ["w1", "w2"],
         "gpu_count": {"w1": 1, "w2": 1}},
        {"gpu_type": A100, "memory_gib": 95.6, "shared_memory": False, "workers": ["w2"],
         "gpu_count": {"w2": 1}},
    ]
    assert compiler(*workers).draft(task())["site_gpus"] == site_gpus
    with pytest.raises(ValidationError) as refused:
        compiler(*workers).draft(task(kpi={"objectives": [{"metric": "miou"}]}))
    assert refused.value.code == "invalid_task"
    assert refused.value.detail["issues"] and thaw_json(refused.value.detail["site_gpus"]) == site_gpus
    assert "site_gpus" not in PlanCompiler(site()).draft(task())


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

    def with_gpu_type(self, gpu_type, gpu_devices=None):
        return next(
            (
                worker
                for worker in self.registered
                if (gpu_type is None or has_gpu_type(worker, gpu_type))
                and (not gpu_devices or has_gpu_devices(worker, gpu_devices, gpu_type))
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


def test_the_budget_of_a_session_on_2_gpus_is_the_same_as_on_every_gpu(tmp_path):
    """The allowance is wall time: the GPUs a plan names change neither it nor its group."""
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
