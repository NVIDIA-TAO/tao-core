# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pipelines without a ready workflow file: the user approves the step cards and the limits, and the plan
supervisor writes a file from these cards, a different one for each plan if it likes. The steps are those of
``pipeline_support``."""

from dataclasses import replace

import pytest
import yaml
from cv_gateway_support import Folder
from pipeline_support import (
    CARDS,
    LOOP,
    LOOP_MASTER,
    MASTER,
    PIPELINE,
    READ,
    SCORE,
    TRAIN,
    WORKFLOW,
    SignDesk,
)
from plan_support import ANNA
from workflow_support import RTX, worker

from khai.core.errors import ConflictError, ValidationError
from khai.harness.cv.pipelines.kit import PipelineKit, allowed, plan_values
from khai.harness.cv.pipelines.trial import why_not
from khai.harness.workflow.compile import compile_workflow

STEPS = "steps: [sign-train, sign-read, sign-score]\n"
COMPOSED = {"master": f"{MASTER}{STEPS}", "workflow": None}
WITH_ROUNDS = {"master": f"{LOOP_MASTER}{STEPS}", "workflow": None}
THOR = "NVIDIA Jetson AGX Thor"


def written(text, plan_id):
    """The file that a supervisor could write for a plan."""
    document = yaml.safe_load(text)
    document["metadata"] = {"name": "signs", "plan": plan_id, "gear": PIPELINE, "skill": PIPELINE}
    return document


def trained_twice(plan_id):
    """A file that uses one step card twice: the second training goes on from the first one."""
    document = written(WORKFLOW, plan_id)
    train, read, score = document["steps"]
    more = {**train, "id": "more", "inputs": {**train["inputs"], "start": "${steps.train.outputs.model}"}}
    read["inputs"]["model"] = "${steps.more.outputs.model}"
    document["steps"] = [train, more, read, score]
    document["deliver"] = {"scores": "${steps.score.outputs.scores}"}
    return document


@pytest.fixture
def desk(tmp_path):
    return lambda *workers, **files: SignDesk(tmp_path, *workers, **{**COMPOSED, **files})


def compiled(desk, document, answers=None):
    """A file, compiled as for a plan of this site."""
    pipeline = desk.pipeline
    values = plan_values(pipeline.asks, {"data.signs": "/data/signs", **(answers or {})}, FILES)
    offer = pipeline.on(desk.offer)
    return compile_workflow(document, allowed(pipeline, "plan-1", values), offer, PipelineKit())


FILES = {
    f"data.{name}": {"uri": f"file:///{name}", "sha256": str(number) * 64, "schema": "file"}
    for number, name in enumerate(("train_list", "check_list", "truth"))
}


def problems(desk, document, answers=None):
    with pytest.raises(ValidationError) as refused:
        compiled(desk, document, answers)
    return list(refused.value.detail["problems"])


# ---- whole plans -------------------------------------------------------------------------------------------
@pytest.mark.parametrize("write, seen", [(lambda plan_id: written(WORKFLOW, plan_id), 4), (trained_twice, 8)])
def test_the_supervisor_puts_the_steps_together(sign_gateway, write, seen):
    gateway = sign_gateway(files=COMPOSED)
    plan_id = gateway.start()
    [choice] = gateway.view(plan_id)["next_gears"]
    assert (choice["gear"], choice["skill"], choice["start_from"]) == (PIPELINE, PIPELINE, "")
    assert list(choice["change"]) == [
        "Write the whole file yourself, from these step cards only: sign-train, sign-read and sign-score",
        "It may have no loop",
    ]
    gateway.run(plan_id, PIPELINE, write(plan_id))
    gateway.carry_on(plan_id)
    view = gateway.view(plan_id)
    assert view["status"] == "completed", view["reason"]
    scores = Folder(gateway, plan_id).read("results/scores.json")
    assert scores["accuracy"] == min(seen, 6) / 6
    steps = [one["step"] for one in Folder(gateway, plan_id).read("report.json")["steps"]]
    assert steps == [step["id"] for step in write(plan_id)["steps"]]


def test_a_composed_file_can_have_a_loop_with_the_approved_rounds(sign_gateway):
    gateway = sign_gateway(files=WITH_ROUNDS)
    plan_id = gateway.start(values={"rounds": 2})
    [choice] = gateway.view(plan_id)["next_gears"]
    assert choice["change"][1] == "It may have one loop, with max_rounds: ${plan.rounds}, which is 2"
    gateway.run(plan_id, PIPELINE, written(LOOP, plan_id))
    gateway.carry_on(plan_id)
    view = gateway.view(plan_id)
    assert (view["status"], view["gears"][0]["rounds"]) == ("completed", 2)
    assert Folder(gateway, plan_id).read("results/model.signs") == {"seen": 4}


def test_the_user_hears_which_steps_the_plan_can_use(sign_gateway):
    gateway = sign_gateway(files=COMPOSED)
    plan_id = gateway.start()
    [(_, text)] = gateway.told(plan_id)
    cards = "sign-train, sign-read and sign-score"
    assert f"KHAI puts its steps together from {cards}, and may use each of them more than once." in text
    assert "at most 2 GPU-hours" in text


def test_a_failed_step_can_be_repaired_with_another_file(sign_gateway):
    """The finished step does not run again."""
    gateway = sign_gateway(files=COMPOSED)
    plan_id = gateway.start()
    wrong = written(WORKFLOW, plan_id)
    wrong["steps"][2]["inputs"]["truth"] = "${plan.data.check_list}"  # it has no texts to compare with
    gateway.run(plan_id, PIPELINE, wrong)
    gateway.carry_on(plan_id)
    assert gateway.status(plan_id) == "awaiting_decision"
    answer = gateway.compile(plan_id, PIPELINE, written(WORKFLOW, plan_id))
    gateway.service.run(ANNA, gateway.key(), plan_id, answer["version"])
    gateway.carry_on(plan_id)
    assert gateway.status(plan_id) == "completed"
    [run] = gateway.engine_store.runs(plan_id)
    assert [one.key.step for one in gateway.engine_store.tries(run.run_id)].count("train") == 1


def test_a_new_plan_can_start_from_the_file_of_the_earlier_one(sign_gateway):
    gateway = sign_gateway(files=COMPOSED)
    first = gateway.start()
    gateway.run(first, PIPELINE, trained_twice(first))
    gateway.carry_on(first)
    second = gateway.start(continues=first, values={"epochs": 1})
    [choice] = gateway.view(second)["next_gears"]
    assert choice["earlier_file"]["plan_id"] == first


# ---- what a file may have ----------------------------------------------------------------------------------
def test_a_file_with_another_step_is_refused(desk):
    site, document = desk(), written(WORKFLOW, "plan-1")
    pipeline = site.pipelines[PIPELINE]
    site.pipelines[PIPELINE] = replace(pipeline, steps={TRAIN: pipeline.steps[TRAIN]})
    assert problems(site, document)[0] == f"read: the approved plan does not allow {READ}. It allows {TRAIN}"


def test_the_rounds_of_a_loop_are_the_approved_ones(desk):
    site, document = desk(**WITH_ROUNDS), written(LOOP, "plan-1")
    assert compiled(site, document, {"rounds": 3, "epochs": 1}).workflow.loop.max_rounds == 3
    document["steps"][0]["loop"]["max_rounds"] = 9
    assert problems(site, document, {"rounds": 3, "epochs": 1}) == [
        "rounds.max_rounds: is 9, but the approved plan says 3. Use ${plan.rounds}"
    ]


def test_without_a_question_for_the_rounds_there_is_no_loop(desk):
    assert problems(desk(), written(LOOP, "plan-1"), {"epochs": 1, "rounds": 3})[0].startswith("rounds")


def test_a_setting_has_the_users_answer_or_the_default_and_nothing_else(desk):
    site, document = desk(), written(WORKFLOW, "plan-1")

    def train(document):
        return compiled(site, document, {"epochs": 5}).workflow.steps[0].settings

    assert train(document) == {"epochs": 5}
    document["steps"][0]["with"] = {"epochs": 7}
    [problem] = problems(site, document, {"epochs": 5})
    assert problem == "train: epochs is 7, but the plan was approved with 1. Leave the line out"
    del document["steps"][0]["with"]
    assert train(document) == {"epochs": 1}


def test_a_composed_file_has_no_steps_under_final(desk):
    document = written(WORKFLOW, "plan-1")
    document["final"] = [document["steps"].pop()]
    del document["deliver"]["scores"]
    found = problems(desk(), document, {"epochs": 1})
    assert "score: only KHAI's own gears have steps under final. Put it under steps" in found


# ---- the proposal ------------------------------------------------------------------------------------------
def test_a_proposal_shows_the_steps_that_the_plan_can_use(desk):
    site = desk()
    [row] = site.requests.catalog()
    assert row["composed"] is True and "why_not" not in row
    draft = site.draft()
    constraints = draft["summary"]["execution_constraints"]
    assert constraints["composed"] is True and "rounds" not in constraints
    assert {name: one["gpus"] for name, one in constraints["steps"].items()} == {TRAIN: 2, READ: 1, SCORE: 0}
    assert "results" not in draft["summary"]
    assert site.requests.stale(draft) is None
    new = site.plan(draft)
    assert new.spec["pipeline"]["file"] is None
    assert new.spec["pipeline"]["uses"] == [TRAIN, READ, SCORE]


def test_a_proposal_has_the_rounds_that_the_user_wants(desk):
    site = desk(**WITH_ROUNDS)
    constraints = site.draft(values={"rounds": 4})["summary"]["execution_constraints"]
    assert constraints["rounds"] == {"maximum": 4}


def test_a_changed_step_card_needs_a_new_proposal(desk):
    site = desk()
    draft = site.draft()
    site.rewrite(**COMPOSED, sign_score=f"{CARDS[SCORE]}requirements: {{gpu: 1}}\n")
    assert site.requests.stale(draft)["code"] == "pipeline_changed"
    with pytest.raises(ConflictError):
        site.plan(draft)


def test_each_step_has_a_worker_of_its_own_kind(desk):
    """Training on one kind of GPU, reading on another: the proposal needs a worker for each."""
    needs = f"requirements: {{gpu: 1, gpu_type: {THOR}}}"
    card = CARDS[READ].replace("requirements: {gpu: 1}", needs)
    site = desk(worker("w1", RTX, RTX), worker("jetson", THOR), sign_read=card)
    draft = site.draft(gpu_type=RTX)
    assert site.requests.stale(draft) is None
    site.workers.pop()
    assert any(THOR in text and "sign-read" in text for text in site.refused(gpu_type=RTX))


# ---- what can be wrong with the pipeline -------------------------------------------------------------------
def test_a_composed_pipeline_with_a_ready_file_is_refused(desk):
    with pytest.raises(
        ValidationError, match="workflow.yaml says which steps there are. Leave one of the two"
    ):
        desk(workflow=WORKFLOW)


def test_a_step_card_says_itself_what_the_user_is_asked(desk):
    """The supervisor writes the file, so only the cards can name the values of the plan that they need."""
    site = desk(sign_train=CARDS[TRAIN].replace("default: 1}", 'default: "${plan.speed}"}'))
    assert why_not(site.pipeline, site.offer) == []
    assert site.pipeline.asks["speed"] == {"required": True, "type": "integer", "min": 1, "max": 20}


def test_a_step_card_that_reads_what_nobody_can_ask_for(desk):
    site = desk(sign_train=CARDS[TRAIN].replace('"--epochs=${with.epochs}"', '"--epochs=${plan.speed}"'))
    [problem] = why_not(site.pipeline, site.offer)
    assert problem == (
        "the step card sign-train reads ${plan.speed}, but no step card says what that is. Write the question"
        " under asks in the SKILL.md: speed: {type: …}, or a format"
    )


def test_a_pipeline_without_the_image_of_a_step_cannot_use_it(desk):
    site = desk(images={"other": "registry.example/other:v1"})
    assert len(why_not(site.pipeline, site.offer)) == 3
    assert "the master skill names no image signs" in site.refused()[0]


def test_a_step_card_that_the_site_does_not_have(desk):
    site = desk(master=MASTER + "steps: [sign-train, label]\n")
    assert why_not(site.pipeline, site.offer) == ["SKILL.md: steps: this site has no step card label"]
