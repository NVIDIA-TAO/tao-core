# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where the steps of a pipeline run: a worker that the user names, or any worker with a type of GPU. It is
part of what the user approves."""

import pytest
from container_support import Machine
from cv_gateway_support import Folder
from pipeline_support import CARDS, MASTER, READ, SCORE, TRAIN, SignDesk
from workflow_support import RTX, worker

from khai.harness.cv.pipelines.request import compiled

THOR = "NVIDIA Jetson AGX Thor Developer Kit"
ON_JETSON = {READ: {"worker": "jetson"}, SCORE: {"gpu_type": "Jetson Thor"}}


@pytest.fixture
def desk(tmp_path):
    """A site with a worker for the training and a Jetson. ``files``: see ``write_skills``."""
    return lambda **files: SignDesk(tmp_path, worker("trainer", RTX, RTX), worker("jetson", THOR), **files)


def needs(desk, **request):
    """What each step needs, as the engine gets it."""
    draft = desk.draft(**request)
    task = draft["task"]
    answers = {"start_model": None, "epochs": 2} | {f"data.{name}": one for name, one in desk.signs.items()}
    lock = compiled(desk.pipeline, task, answers, draft["files"], 2, desk.pipeline.on(desk.offer)).workflow
    return {step.uses: step.requirements for step in lock.every_step}


# ---- the workflow ------------------------------------------------------------------------------------------
def test_the_steps_go_where_the_user_wants_them(desk):
    found = needs(desk(), place=ON_JETSON, gpu_type="RTX PRO 6000")
    assert (found[TRAIN].get("worker"), found[TRAIN]["gpu_type"]) == (None, "RTX PRO 6000")
    assert (found[READ]["worker"], found[READ].get("gpu_type")) == ("jetson", None)
    assert (found[SCORE]["gpu"], found[SCORE]["gpu_type"]) == (0, "Jetson Thor")


def test_the_place_of_the_user_goes_before_the_one_of_the_card(desk):
    card = CARDS[READ].replace("requirements: {gpu: 1}", "requirements: {gpu: 1, gpu_type: RTX}")
    site = desk(sign_read=card)
    assert needs(site)[READ]["gpu_type"] == "RTX"
    assert needs(site, place={READ: {"gpu_type": "Thor"}})[READ]["gpu_type"] == "Thor"


def test_a_pipeline_can_ask_the_user_for_the_worker(desk):
    asks = "  epochs: {type: integer, min: 1, max: 10, default: 2}\n  test_on: {type: string}\n"
    card = MASTER[: MASTER.index("  epochs:")] + asks
    read = CARDS[READ].replace("requirements: {gpu: 1}", 'requirements: {gpu: 1, worker: "${plan.test_on}"}')
    site = desk(master=card, sign_read=read)
    steps = site.draft(values={"test_on": "jetson"})["summary"]["execution_constraints"]["steps"]
    assert steps["read"]["worker"] == "jetson"
    [problem] = site.refused(values={"test_on": "thor-9"})
    assert problem.endswith("the step read needs the worker thor-9 (it is not connected)")


def test_a_plan_runs_each_step_on_its_worker(sign_gateway):
    """The Jetson has none of the gateway's folders, so its files go through the gateway."""
    trainer, jetson = Machine("trainer", RTX, RTX), Machine("jetson", THOR, shared=False, here=False)
    gateway = sign_gateway(trainer, jetson)
    plan_id = gateway.start(place=ON_JETSON, gpu_type="RTX")
    assert gateway.finish(plan_id)["status"] == "completed"
    [run] = gateway.engine_store.runs(plan_id)
    ran = {one.key.step: one.worker_id for one in gateway.engine_store.tries(run.run_id)}
    assert ran == {"train": "trainer", "read": "jetson", "score": "jetson"}
    assert Folder(gateway, plan_id).read("results/scores.json")["accuracy"] == 4 / 6


# ---- the proposal ------------------------------------------------------------------------------------------
def test_a_proposal_shows_where_single_steps_run(desk):
    summary = desk().draft(place=ON_JETSON, gpu_type="RTX")["summary"]
    steps = summary["execution_constraints"]["steps"]
    shown = {name: (one.get("worker"), one.get("gpu_type")) for name, one in steps.items()}
    assert shown == {"train": (None, None), "read": ("jetson", None), "score": (None, "Jetson Thor")}
    said = "read runs on the worker jetson; score runs on a worker with Jetson Thor GPUs."
    assert said in summary["execution_disclosure"]


@pytest.mark.parametrize("place", [None, {}])
def test_a_request_can_leave_the_place_open(desk, place):
    site = desk()
    assert site.draft(place=place, gpu_type="RTX")["digest"] == site.draft(gpu_type="RTX")["digest"]


@pytest.mark.parametrize(
    "place, expected",
    [
        ({"sign-raed": {"worker": "jetson"}}, "place.sign-raed: sign-reader has no such step card. It has"),
        ({READ: {}}, "name a worker, a gpu_type or both"),
        ({READ: {"machine": "jetson"}}, "machine"),
        ({READ: {"worker": "thor-9"}}, "the step read needs the worker thor-9 (it is not connected)"),
        ({TRAIN: {"worker": "jetson"}}, "the step train needs a worker with 2 GPUs (the worker jetson does"),
        ({SCORE: {"gpu_type": "H200"}}, "the step score needs a worker with a H200 GPU (none of the"),
    ],
)
def test_a_place_that_cannot_be_is_refused_before_the_approval(desk, place, expected):
    assert any(expected in issue for issue in desk().refused(place=place, gpu_type="RTX"))


def test_a_worker_that_has_left_makes_the_proposal_stale(desk):
    site = desk()
    draft = site.draft(place=ON_JETSON, gpu_type="RTX")
    site.workers.pop()
    assert "the worker jetson (it is not connected)" in site.requests.stale(draft)["message"]


# ---- a change of the plan ----------------------------------------------------------------------------------
def test_another_place_needs_a_new_approval(desk):
    site = desk()
    before = site.draft(place=ON_JETSON, gpu_type="RTX")
    spec = site.plan(before).spec
    changed = site.requests.changed(before, {"place": {READ: None}})
    assert site.requests.costs_more(spec, site.requests.draft(changed)) == [
        "the place of sign-read changes from the worker jetson to any worker of the plan"
    ]
    changed = site.requests.changed(before, {"place": {READ: {"gpu_type": "Thor"}}})
    assert changed["place"] == {READ: {"gpu_type": "Thor"}, SCORE: ON_JETSON[SCORE]}
