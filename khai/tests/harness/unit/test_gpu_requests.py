# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The GPUs of a request: their type (``gpu_type``), which ones (``gpu_devices``: host indexes) or how many
(``gpu_count``). A draft checks them against the workers registered with the gateway, or gives the request the
type of the first registered worker. The settings of a model are changed so that it trains on all of them."""

import pytest
from harness_support import site, task

from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import GpuInfo, OutdatedWorker, WorkerRegistration, has_gpu_devices
from khai.core.errors import ConflictError, ValidationError
from khai.core.worker_version import WORKER_SERVICE_VERSION
from khai.harness.cv.jobs import pin_gpus
from khai.harness.cv.task import PlanCompiler

A100, GB10 = "NVIDIA A100 80GB PCIe", "NVIDIA GB10"
RTX = "NVIDIA RTX PRO 6000 Blackwell Server Edition"


def registered(worker_id, *names, error=None):
    """A worker's registration with one GPU of each name (or none and ``error``)."""
    shared = {GB10}
    return WorkerRegistration(
        worker_id=worker_id,
        instance_id=f"{worker_id}-boot",
        scope=AccessScope(user_id="user", workspace_id="workspace"),
        target_id=f"{worker_id}-host",
        gpus=tuple(
            GpuInfo(
                index=index,
                name=name,
                memory_mib=81920 if name not in shared else 122_571,
                shared_memory=name in shared,
            )
            for index, name in enumerate(names)
        ),
        gpu_error=error,
    )


def compiler(*workers, outdated=()):
    return PlanCompiler(site(), workers=lambda: workers, outdated=lambda: outdated)


# --- the type


def test_a_draft_without_a_gpu_type_gets_the_first_registered_workers_gpu():
    workers = (
        registered("w0", error="nvidia_driver_missing"),
        registered("w1", A100),
        registered("w2", GB10),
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
        "count_basis": "gpus_of_first_worker",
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
        "count_basis": "gpus_of_first_worker",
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


# --- workers with another version of the worker service

H200 = "NVIDIA H200"
OLD = OutdatedWorker(worker_id="A", gpus=registered("A", H200).gpus, service_version="v0.9")
OLD_TEXT = (
    "The worker A with 1 x NVIDIA H200 has version v0.9 of the worker service, and this gateway needs"
    f" {WORKER_SERVICE_VERSION}. KHAI cannot use it. Upgrade the worker service on that machine"
)


def test_a_draft_warns_of_an_outdated_worker_and_runs_elsewhere():
    draft = compiler(registered("w1", A100), outdated=(OLD,)).draft(task())

    assert draft["task"]["gpu_type"] == A100
    [warning] = [one for one in draft["summary"]["warnings"] if one["code"] == "worker_outdated"]
    assert warning["message"].startswith(OLD_TEXT)
    assert warning["details"]["worker_id"] == "A" and warning["details"]["service_version"] == "v0.9"
    without = compiler(registered("w1", A100)).draft(task())
    assert without["task"] == draft["task"]
    assert "worker_outdated" not in [one["code"] for one in without["summary"].get("warnings", [])]


@pytest.mark.parametrize(
    ("workers", "wanted", "code"),
    [
        ((), {}, "no_gpu_worker"),
        ((registered("w1", A100),), {"gpu_type": "H200"}, "gpu_type_unavailable"),
        ((registered("w1", A100),), {"gpu_count": 2}, "gpu_count_unavailable"),
    ],
)
def test_a_refusal_names_the_outdated_workers(workers, wanted, code):
    with pytest.raises((ConflictError, ValidationError)) as error:
        compiler(*workers, outdated=(OLD,)).draft(task(**wanted))
    assert error.value.code == code
    assert OLD_TEXT in error.value.info.message
    assert [one["worker_id"] for one in error.value.info.details["outdated_workers"]] == ["A"]


def test_the_catalog_lists_outdated_workers_apart_and_only_when_there_are_some():
    planning = compiler(registered("w1", A100), outdated=(OLD,)).input_requirements()
    assert [one["worker_id"] for one in planning["workers"]] == ["w1"]
    [old] = planning["outdated_workers"]
    assert (old["worker_id"], old["service_version"], old["gpus"][0]["name"]) == ("A", "v0.9", H200)
    assert old["problem"] and old["advice"]
    assert "outdated_workers" not in compiler(registered("w1", A100)).input_requirements()


# --- which GPUs (``gpu_devices``)


def test_a_worker_has_gpus_when_it_lists_one_of_the_type_at_each_index():
    worker = registered("w1", A100, RTX, RTX)
    assert has_gpu_devices(worker, [1, 2])
    assert has_gpu_devices(worker, [1, 2], "RTX PRO 6000")
    assert not has_gpu_devices(worker, [0, 1], "RTX PRO 6000")  # GPU 0 is an A100
    assert not has_gpu_devices(worker, [2, 3])  # no GPU 3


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
    assert (
        f"gpu_type: {RTX} (the type of GPUs 5, 6 on worker w2, the first worker registered with them)"
        in (draft["defaults_applied"])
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
    assert (
        "10 GPU-hours (active-Job hours x GPUs; the plan uses 4 GPUs)"
        in draft["summary"]["execution_disclosure"]
    )


def test_a_draft_that_asks_for_a_gpu_count_but_no_type_gets_the_type_of_a_worker_with_that_many():
    workers = (registered("w1", A100), registered("w2", RTX, RTX))
    draft = compiler(*workers).draft(task(gpu_count=2))

    assert draft["task"]["gpu_type"] == RTX
    assert (
        f"gpu_type: {RTX} (worker w2's: the first worker registered with 2 GPUs of one type)"
        in (draft["defaults_applied"])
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


def test_a_draft_without_a_gpu_count_counts_the_gpus_of_the_first_worker():
    draft = compiler(registered("w1", *[RTX] * 8)).draft(task())

    assert (draft["summary"]["gpu"]["count"], draft["summary"]["gpu"]["count_basis"]) == (
        8,
        "gpus_of_first_worker",
    )
    disclosure = draft["summary"]["execution_disclosure"]
    assert "the plan uses 8 GPUs" in disclosure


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


# --- the settings of the model


def test_a_binding_on_the_plans_gpus_runs_each_gpu_section_on_all_of_them():
    config = {
        "train": {"num_gpus": 8, "gpu_ids": list(range(8)), "num_epochs": 3},
        "evaluate": {"num_gpus": 1, "gpu_ids": [0], "batch_size": 4},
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
    assert config["train"]["num_gpus"] == 8  # the binding's own configuration is unchanged


def test_a_model_without_settings_for_gpus_gets_none():
    """Such a model runs on one GPU (SegFormer and most others of the PyTorch image). It refuses settings that
    it does not have."""
    config = {"train": {"epochs": 3}, "evaluate": {"batch_size": 4}, "model": {"backbone": "mit_b0"}}
    assert pin_gpus(config, 2) == config
