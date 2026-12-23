# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A plan's GPUs (``gpu_devices``: host indexes): drafts check them against the recorded worker
inventories, the plan's stages and gear sessions carry them, each session runs on a worker its
recorded inventory does not rule out and gets only those GPUs (numbered 0..n-1 inside the container,
``pin_gpus``); the GPU-hour budget counts wall time as for a plan on every GPU.

Ported from release tao-khai 15ae54ce, onto our recorded-readiness model: the facts live in
``workers.json`` (``worker_facts``), not the registration, and a stale record never strands a Job —
``workers.eligible`` keeps every candidate rather than failing the session when none matches, the
draft's ``gpu_devices_unavailable`` being the check that refuses.
"""

import dataclasses
from types import SimpleNamespace

import pytest
from harness_support import site, task

from khai.core.contracts.workers import has_gpu_devices
from khai.core.errors import ValidationError
from khai.harness.cv.runner.staging import _check_gpus, pin_gpus
from khai.harness.cv.site import workers
from khai.harness.cv.site.site import budget_site
from khai.harness.cv.task import PlanCompiler

RTX, A100 = "NVIDIA RTX PRO 6000 Blackwell Server Edition", "NVIDIA A100 80GB PCIe"


def recorded(worker_id, *names):
    """A worker as ``worker_facts`` lists it: one GPU of each name, indexed in order."""
    inventory = [
        {"index": index, "model": name, "memory_mb": 97_887} for index, name in enumerate(names)
    ]
    return {
        "id": worker_id,
        "gpus": len(inventory),
        "gpu_model": inventory[0]["model"] if inventory else None,
        "inventory": inventory,
        "machine_id": None,
    }


def compiler(*workers_):
    return PlanCompiler(site(), resources={"workers": list(workers_)})


def gtask(**changes):
    """A task with a generic ``local GPU`` device (resolved to the workers' model): the
    ``deployment.device`` check does not interfere with the GPU asks these tests exercise."""
    return task(
        deployment={"device": "local GPU", "runtime": "trt", "precision": "int8"}, **changes
    )


# --- the worker contract


def test_an_inventory_has_gpus_when_it_lists_one_of_the_type_at_each_index():
    inventory = recorded("w1", A100, RTX, RTX)["inventory"]
    assert has_gpu_devices(inventory, [1, 2])
    assert has_gpu_devices(inventory, [1, 2], "RTX PRO 6000")
    assert not has_gpu_devices(inventory, [0, 1], "RTX PRO 6000")  # GPU 0 is an A100
    assert not has_gpu_devices(inventory, [2, 3])  # no GPU 3


# --- drafts


def test_a_draft_keeps_the_gpus_a_recorded_worker_has_and_shows_them():
    workers_ = (recorded("w1", RTX), recorded("w2", *[RTX] * 8))
    draft = compiler(*workers_).draft(gtask(gpu_type="RTX PRO 6000", gpu_devices=[0, 4]))

    assert draft["task"]["gpu_devices"] == [0, 4]
    assert draft["summary"]["gpu"] == {
        "type": "RTX PRO 6000",
        "workers": ["w2"],
        "devices": [0, 4],
    }


def test_a_draft_that_names_its_gpus_but_no_type_gets_their_type():
    workers_ = (recorded("w1", A100), recorded("w2", *[RTX] * 8))
    draft = compiler(*workers_).draft(gtask(gpu_devices=[0, 1]))

    assert draft["task"]["gpu_type"] == RTX  # w1 has a GPU 0 but no GPU 1: w2's GPUs 0 and 1
    workers_ = (recorded("w1", A100, A100), recorded("w2", *[RTX] * 8))
    draft = compiler(*workers_).draft(gtask(gpu_devices=[5, 6]))

    assert draft["task"]["gpu_type"] == RTX
    assert (
        f"gpu_type: {RTX} (the type of GPUs 5, 6 on worker w2, the first worker with a recorded"
        " inventory listing them)" in draft["defaults_applied"]
    )


@pytest.mark.parametrize("gpu_type", [None, "A100"])
def test_gpus_no_recorded_worker_has_are_refused_with_the_gpus_recorded(gpu_type):
    workers_ = (recorded("w1", RTX, RTX), recorded("w2", A100))
    value = gtask(gpu_devices=[1, 2], **({"gpu_type": gpu_type} if gpu_type else {}))
    with pytest.raises(ValidationError) as refused:
        compiler(*workers_).draft(value)

    assert refused.value.code == "gpu_devices_unavailable"
    of_type = f" {gpu_type}" if gpu_type else ""
    assert refused.value.info.message == (
        f"No worker registered with the gateway has{of_type} GPUs at indexes 1, 2; the GPUs"
        f" registered now: w1: 0 {RTX}, 1 {RTX}; w2: 0 {A100}"
    )
    details = refused.value.info.to_dict()["details"]
    assert (details["gpu_devices"], details["gpu_type"]) == ([1, 2], gpu_type)
    assert [gpu["index"] for gpu in details["available"]["w1"]] == [0, 1]


def test_gpus_of_another_type_than_the_plans_are_refused():
    workers_ = (recorded("w1", A100, RTX),)
    with pytest.raises(ValidationError) as refused:
        compiler(*workers_).draft(gtask(gpu_type="A100", gpu_devices=[0, 1]))
    assert refused.value.code == "gpu_devices_unavailable"


@pytest.mark.parametrize("devices", [[], [-1], [0, 0], ["all"], list(range(65))])
def test_gpu_devices_name_distinct_gpu_indexes(devices):
    with pytest.raises(ValidationError) as refused:
        compiler(recorded("w1", RTX)).draft(gtask(gpu_devices=devices))
    assert refused.value.code == "invalid_task"


def test_a_draft_without_gpus_shows_none_and_runs_on_every_gpu():
    draft = compiler(recorded("w1", *[RTX] * 8)).draft(gtask())
    assert "gpu_devices" not in draft["task"]
    assert "devices" not in draft["summary"]["gpu"]


# --- the session's site


@dataclasses.dataclass(frozen=True)
class _Site:
    """The site fields ``budget_site`` rewrites, standing in for ``ExecutionSite``."""

    gpu_type: str | None
    gpu_devices: tuple | None
    gpus: int
    execution_budget_seconds: float | None = None
    execution_budget_group: str | None = None


def test_a_session_on_the_plans_gpus_gets_only_them(tmp_path):
    """The containers of a plan's sessions see its ``gpu_devices`` alone (``gpus`` their count); one
    without them sees every GPU the site has."""
    base = _Site(gpu_type=None, gpu_devices=None, gpus=8)

    pinned = budget_site(base, {"gpu_type": "RTX", "gpu_devices": [4, 5]})
    assert (pinned.gpu_type, pinned.gpu_devices, pinned.gpus) == ("RTX", (4, 5), 2)

    plain = budget_site(base, {"gpu_type": "RTX"})
    assert (plain.gpu_devices, plain.gpus) == (None, 8)


def test_the_worker_choice_rules_out_workers_without_the_plans_gpus(tmp_path):
    """``workers.eligible`` keeps the candidates whose recorded inventory lists a GPU of the plan's
    type at each of its indexes — and keeps every one when none does (the record may be stale)."""
    root = tmp_path / "exec"
    for worker_id, models in (("w1", (RTX, RTX)), ("w2", tuple([RTX] * 8))):
        registration = SimpleNamespace(worker_id=worker_id, instance_id=f"{worker_id}-boot")
        workers.record_readiness(root, registration, recorded(worker_id, *models)["inventory"], None)

    assert workers.eligible(root, ("w1", "w2"), "RTX PRO 6000", [4, 5]) == ("w2",)
    assert workers.eligible(root, ("w1", "w2"), "RTX PRO 6000") == ("w1", "w2")
    # no recorded worker has them: all stay — a stale record never strands a Job
    assert workers.eligible(root, ("w1", "w2"), "RTX PRO 6000", [8, 9]) == ("w1", "w2")


def test_the_budget_of_a_session_on_2_gpus_is_the_same_as_on_every_gpu(tmp_path):
    """The allowance is wall time: the GPUs a plan names change neither it nor its group."""
    base = _Site(gpu_type=None, gpu_devices=None, gpus=8)
    job = {"gpu_devices": [0, 1]}
    budget = {"budget": {"gpu_hours": 2.0}, "execution_budget_seconds": 7200.0,
              "execution_budget_group": "g"}

    pinned = budget_site(base, {**budget, **job})
    every = budget_site(base, dict(budget))

    for pinned_or_every in (pinned, every):
        assert (pinned_or_every.execution_budget_seconds, pinned_or_every.execution_budget_group) == (
            7200.0,
            "g",
        )
    assert (pinned.gpu_devices, every.gpu_devices) == ((0, 1), None)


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
    """A catalog binding that trains on 8 GPUs runs on a plan's 2 (``pin_gpus``); on a site with 2
    GPUs and no plan GPUs it is still refused."""
    host = SimpleNamespace(
        binding=SimpleNamespace(id="siglip2", config={"train": {"num_gpus": 8}})
    )

    _check_gpus(host, 2, pinned=True)
    with pytest.raises(Exception) as refused:
        _check_gpus(host, 2)
    assert "trains on 8 GPUs" in str(refused.value)
