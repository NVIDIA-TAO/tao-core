# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A plan's GPU type: drafts check it against the workers whose last readiness check recorded a GPU
inventory (``worker_facts``), or give it the first recorded worker's; approval keeps the one proposed
as long as a recorded worker still has it, and each gear session runs on a worker its recorded
inventory does not rule out (``workers.eligible``).

Ported from release tao-khai 62f0b87b, onto our recorded-readiness model: the facts live in
``workers.json`` under the execution root (each readiness check rewrites them), not in the
registration — which stays version 1 here.
"""

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import pytest
from harness_session_support import SessionHarness, data, stage_request
from harness_support import site, task

from khai.core.contracts.workers import gpu_types, has_gpu_type
from khai.core.errors import ConflictError, ValidationError
from khai.harness.cv.recipes import SESSION_STAGE, StageInputs
from khai.harness.cv.site import workers
from khai.harness.cv.site.site import budget_site
from khai.harness.cv.task import PlanCompiler

A100, GB10 = "NVIDIA A100 80GB PCIe", "NVIDIA GB10"


def gtask(**changes):
    """A task whose device asks for any worker (``local GPU`` is generic — the draft resolves it to
    the workers' GPU model, so the ``deployment.device`` check never interferes with the
    GPU-routing asks these tests exercise)."""
    return task(
        deployment={"device": "local GPU", "runtime": "trt", "precision": "int8"}, **changes
    )


def recorded(worker_id, *models, machine_id=None):
    """A worker as ``worker_facts`` lists it: one GPU of each model, indexed in order (GB10's memory
    is the system's, marked shared)."""
    gpus = [
        {
            "index": index,
            "model": model,
            "memory_mb": 122_571 if model == GB10 else 81920,
            **({"shared_memory": True} if model == GB10 else {}),
        }
        for index, model in enumerate(models)
    ]
    return {
        "id": worker_id,
        "gpus": len(gpus),
        "gpu_model": gpus[0]["model"] if gpus else None,
        "inventory": gpus,
        "machine_id": machine_id,
    }


def unlisted(worker_id):
    """A worker whose last readiness reply carried no inventory (its GPU probe failed or it has
    none): the facts are unknown."""
    return {"id": worker_id, "gpus": None, "gpu_model": None, "inventory": None, "machine_id": None}


def compiler(*workers_):
    return PlanCompiler(site(), resources={"workers": list(workers_)})


@dataclasses.dataclass(frozen=True)
class _Site:
    """The site fields ``budget_site`` rewrites, standing in for ``ExecutionSite``."""

    gpu_type: str | None
    gpu_devices: tuple | None
    gpus: int


def _gear_request(value):
    """The first stage's gear session request of a drafted ``value`` task (``recipes``)."""
    gears = PlanCompiler(site()).draft(value)["first_gears"]
    stage = {
        "gear": gears["gear"],
        "workflow": gears["workflow"],
        "settings": gears["gears"][gears["gear"]],
    }
    inputs = StageInputs(gears, None, Path("/tmp/x"), "plan-1", 1, **stage)
    return SESSION_STAGE[0].job(inputs, {})


# --- the worker contract


def test_an_inventory_has_a_gpu_type_when_one_of_its_gpus_is_of_it():
    mixed = recorded("w1", "NVIDIA L4", A100, "NVIDIA L4")["inventory"]
    assert gpu_types(mixed) == ("NVIDIA L4", A100)  # each once, by index
    assert has_gpu_type(mixed, "L4") and has_gpu_type(mixed, "A100")
    assert not has_gpu_type(mixed, "H100")


# --- drafts


def test_a_draft_without_a_gpu_type_gets_the_first_recorded_workers_gpu():
    workers_ = (unlisted("w0"), recorded("w1", A100), recorded("w2", GB10))
    draft = compiler(*workers_).draft(gtask())

    assert draft["task"]["gpu_type"] == A100
    assert (
        f"gpu_type: {A100} (worker w1's: the first worker with a recorded GPU inventory)"
        in draft["defaults_applied"]
    )
    assert draft["summary"]["gpu"] == {"type": A100, "workers": ["w1"]}


def test_a_gpu_type_a_recorded_worker_has_is_kept_in_the_users_words():
    workers_ = (recorded("w1", A100), recorded("w2", GB10), recorded("w3", GB10))
    draft = compiler(*workers_).draft(gtask(gpu_type="gb10"))

    assert draft["task"]["gpu_type"] == "gb10"
    assert not [line for line in draft["defaults_applied"] if line.startswith("gpu_type")]
    assert draft["summary"]["gpu"] == {"type": "gb10", "workers": ["w2", "w3"]}


def test_a_gpu_type_no_recorded_worker_has_is_refused_with_the_gpus_recorded():
    workers_ = (recorded("w1", A100, A100), recorded("w2", GB10), recorded("w3", A100))
    with pytest.raises(ValidationError) as refused:
        compiler(*workers_).draft(gtask(gpu_type="H100"))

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


@pytest.mark.parametrize("workers_", [(unlisted("w0"),), (unlisted("w0"), unlisted("w1"))])
@pytest.mark.parametrize("gpu_type", [None, "A100"])
def test_without_a_recorded_worker_that_lists_a_gpu_nothing_is_drafted(workers_, gpu_type):
    """Recorded workers exist but none lists a GPU — the plan's GPU type cannot be checked or chosen."""
    value = gtask(gpu_type=gpu_type) if gpu_type else gtask()
    with pytest.raises(ConflictError) as refused:
        compiler(*workers_).draft(value)

    assert refused.value.code == "no_gpu_worker"
    assert refused.value.info.message.endswith("Start a worker with a GPU, then ask again")


def test_a_site_without_recorded_workers_checks_and_chooses_no_gpu_type():
    """No ``resources`` (no execution site): the GPU facts are unknown — drafts as before."""
    draft = PlanCompiler(site()).draft(gtask())
    assert "gpu_type" not in draft["task"]
    assert "gpu" not in draft["summary"]
    draft = PlanCompiler(site()).draft(gtask(gpu_type="H100"))
    assert draft["task"]["gpu_type"] == "H100"
    assert "workers" not in PlanCompiler(site()).input_requirements()


@pytest.mark.parametrize("gpu_type", ["", "-", "x" * 129])
def test_a_gpu_type_names_a_gpu(gpu_type):
    with pytest.raises(ValidationError) as refused:
        compiler(recorded("w1", A100)).draft(gtask(gpu_type=gpu_type))
    assert refused.value.code == "invalid_task"


def test_the_catalog_lists_the_recorded_workers_with_their_gpus():
    workers_ = (recorded("w1", A100), unlisted("w0"))
    planning = compiler(*workers_).input_requirements()

    assert planning["workers"] == [
        {
            "worker_id": "w1",
            "gpus": [{"index": 0, "name": A100, "memory_gib": 80.0, "shared_memory": False}],
        },
        {"worker_id": "w0", "gpus": []},
    ]


def test_a_task_naming_its_gpu_indexes_gets_their_type_from_a_worker_that_has_them():
    """``gpu_devices`` without a type: the draft gives the type of the GPUs at those indexes on the
    first recorded worker listing them; the summary shows the devices."""
    workers_ = (recorded("w1", A100, GB10), recorded("w2", GB10))
    draft = compiler(*workers_).draft(gtask(gpu_devices=[1]))

    assert draft["task"]["gpu_type"] == GB10
    assert (
        f"gpu_type: {GB10} (the type of GPUs 1 on worker w1, the first worker with a recorded"
        " inventory listing them)" in draft["defaults_applied"]
    )
    assert draft["summary"]["gpu"] == {"type": GB10, "workers": ["w1"], "devices": [1]}


def test_gpu_devices_no_recorded_worker_has_are_refused_with_each_workers_gpus():
    workers_ = (recorded("w1", A100, A100), recorded("w2", GB10))
    with pytest.raises(ValidationError) as refused:
        compiler(*workers_).draft(gtask(gpu_type="gb10", gpu_devices=[2]))

    assert refused.value.code == "gpu_devices_unavailable"
    assert refused.value.info.message == (
        "No worker registered with the gateway has gb10 GPUs at indexes 2; the GPUs registered now: "
        f"w1: 0 {A100}, 1 {A100}; w2: 0 {GB10}"
    )
    details = refused.value.info.to_dict()["details"]
    assert (details["gpu_devices"], details["gpu_type"]) == ([2], "gb10")
    assert details["available"]["w2"] == [
        {"index": 0, "name": GB10, "memory_gib": 119.7, "shared_memory": True}
    ]


# --- approval


def _harness(tmp_path, *workers_):
    return SessionHarness(tmp_path, execution={"workers": [dict(worker) for worker in workers_]})


def _session_task(**changes):
    """A ``deft_mining`` task as the ScriptedSite serves (its ``pas`` binding), with a generic
    ``local GPU`` device the draft resolves to the workers' model, plus the GPU asks."""
    return stage_request(
        "deft_mining",
        data=data("proxy", "mining_pool", "benchmark", "calibration"),
        kpi={"objectives": [{"metric": "retrieval_map", "target": 0.9}]},
        decisions={"answerer": "policy"},
        **{"deployment": {"device": "local GPU", "runtime": "ort"}, **changes},
    )


def test_an_approved_plan_runs_on_the_gpu_its_proposal_showed(tmp_path):
    """The recorded workers' order changed since the proposal (a worker re-checked, so it was recorded
    last): the plan keeps the GPU type the user approved — it is part of the task whose digest
    approval pins — while a recorded worker still has it."""
    harness = _harness(tmp_path, recorded("w1", A100), recorded("w2", GB10))
    proposed = harness.service.propose_plan(
        "propose-1", dict(harness.service.draft_task(_session_task())["task"])
    )
    assert proposed["task"]["gpu_type"] == A100

    harness.service._state.compiler._resources["workers"].reverse()  # w2 recorded first now
    plan_id = harness.service.approve_plan("approve-1")["plan_id"]

    assert harness.service._state.store.plan(plan_id).spec["source_task"]["gpu_type"] == A100


def test_approval_is_refused_once_no_recorded_worker_has_the_proposals_gpu(tmp_path):
    """The approved task's GPU type is checked again at approval (``create_plan`` re-checks): gone
    from every recorded worker's inventory, it is ``gpu_type_unavailable`` — the proposal waits."""
    harness = _harness(tmp_path, recorded("w1", A100))
    draft = harness.service.draft_task(
        _session_task(gpu_type="a100 pcie", deployment={"device": "a100", "runtime": "ort"})
    )
    harness.service.propose_plan("propose-1", dict(draft["task"]), draft["digest"])

    # w1 re-checked with another card of the type: the device still answers, the type is gone
    harness.service._state.compiler._resources["workers"] = [
        recorded("w2", "NVIDIA A100-SXM4-40GB")
    ]
    with pytest.raises(ValidationError) as refused:
        harness.service.approve_plan("approve-1")

    assert refused.value.code == "gpu_type_unavailable"
    # still waiting: nothing was created
    assert harness.service.proposal()["proposal"]["task"]["gpu_type"] == "a100 pcie"


def test_the_plans_gpu_type_is_kept_with_its_request_and_given_to_its_gear(tmp_path):
    harness = SessionHarness(tmp_path)
    value = _session_task(gpu_type="A100")
    draft = harness.service.draft_task(value)
    plan_id = harness.service.create_plan("create-1", value, draft["digest"])["plan_id"]
    plan = harness.service._state.store.plan(plan_id)

    assert plan.spec["source_task"]["gpu_type"] == "A100"
    assert plan.spec["gears"]["gpu_type"] == "A100"


# --- worker choice


def test_the_plan_runs_on_a_worker_its_recorded_inventory_does_not_rule_out(tmp_path):
    """``workers.eligible`` narrows the candidates to the workers whose recorded inventory has a GPU
    of the plan's type (and at its ``gpu_devices``): a worker the record knows nothing about stays —
    unknown is not absent; a recorded list without a match disqualifies it."""
    root = tmp_path / "exec"
    for worker_id, inventory in (
        ("w1", recorded("w1", A100)["inventory"]),
        ("w2", recorded("w2", GB10)["inventory"]),
    ):
        registration = SimpleNamespace(worker_id=worker_id, instance_id=f"{worker_id}-boot")
        workers.record_readiness(root, registration, inventory, None)

    # w0 was never recorded: its facts are unknown, so it stays
    assert workers.eligible(root, ("w0", "w1", "w2"), "gb10") == ("w0", "w2")
    assert workers.eligible(root, ("w0", "w1", "w2"), "A100") == ("w0", "w1")
    assert workers.eligible(root, ("w0", "w1", "w2"), None) == ("w0", "w1", "w2")
    # a recorded empty inventory disqualifies like a mismatch
    registration = SimpleNamespace(worker_id="w3", instance_id="w3-boot")
    workers.record_readiness(root, registration, [], None)
    assert workers.eligible(root, ("w2", "w3"), "gb10") == ("w2",)
    # no eligible worker recorded: all stay — a stale record never strands a Job
    assert workers.eligible(root, ("w1", "w2"), "H100") == ("w1", "w2")


def test_the_budget_site_carries_the_plans_gpus_to_the_worker_choice(tmp_path):
    """Each Job's worker is chosen among the eligible ones (``site.worker_for``), the containers
    getting only the plan's GPUs when it names them — wall time counts as for a plan on every GPU."""
    base = _Site(gpu_type=None, gpu_devices=None, gpus=8)

    budgeted = budget_site(base, {"gpu_type": "A100", "gpu_devices": [4, 5]})
    assert (budgeted.gpu_type, budgeted.gpu_devices, budgeted.gpus) == ("A100", (4, 5), 2)

    plain = budget_site(base, {})
    assert (plain.gpu_type, plain.gpu_devices, plain.gpus) == (None, None, 8)


def test_the_session_job_of_a_plan_with_no_gpus_names_none(tmp_path):
    """A plan without GPUs sends no ``gpu_type``/``gpu_devices``; one with them sends both to the
    gear session, which chooses its worker and pins the devices from them."""
    request = _gear_request(gtask(gpu_type="A100", gpu_devices=[0, 1]))
    assert (request["gpu_type"], request["gpu_devices"]) == ("A100", [0, 1])

    request = _gear_request(gtask())
    assert "gpu_type" not in request and "gpu_devices" not in request
