# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""From a request for a pipeline to the approved plan (``khai.harness.cv.pipelines.request``), and what a
change of one costs (``khai.harness.cv.pipelines.changes``)."""

from dataclasses import replace
from pathlib import Path

import pytest
from container_support import IMAGE
from cv_plan_support import PLAN_ID, endpoint
from cv_request_support import cv_context, ran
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
    ask,
)
from workflow_support import A100, RTX, worker

from khai.core.contracts.worker_channels import OutdatedWorker
from khai.core.errors import ConflictError, SchemaVersionError, ValidationError
from khai.core.workflow.cards import GPU_SANDBOX
from khai.core.workflow.names import Reason, RunState
from khai.harness.cv.approval import proposal_notices
from khai.harness.cv.defaults import SiteDefaults
from khai.harness.cv.methods import VISION_MODEL
from khai.harness.cv.pipelines.request import PIPELINE_CHANGED
from khai.harness.cv.pipelines.work import PipelineWork

# A worker that has another version of KHAI
OLD = OutdatedWorker(worker_id="A", gpus=worker("A", RTX).gpus, service_version="v0.9")
IN_ROUNDS = {"master": LOOP_MASTER, "workflow": LOOP}
NO_GPUS = {
    "sign_train": CARDS[TRAIN].replace("gpu: plan", "gpu: 0"),
    "sign_read": CARDS[READ].replace("gpu: 1", "gpu: 0"),
}
FAILURE = {"step": "score", "round": 0, "message": "no truth", "cause": "program_error"}
AGENT = """
description: Look at the signs that were read wrong.
task:
  type: agent
  tools: [read_input, submit_result]
inputs: {found: {format: signs.found}, truth: {format: file}}
outputs: {scores: {type: json}}
"""
AGENT_WITH_A_GPU = AGENT.replace("tools: [", "image: signs\n  tools: [exec_python, ").replace(
    "inputs:", "requirements: {sandbox: gpu, gpu: 1}\ninputs:"
)
# A pipeline with one step, which an agent does in the gateway
ONE_AGENT = {
    "master": "description: Look at a list.",
    "workflow": """
apiVersion: khai.workflow/v1
kind: Workflow
metadata: {name: sign-reader, plan: plan-2b8c40, gear: sign-reader, skill: sign-reader}
steps:
  - {id: look, uses: sign-score, inputs: {rows: "${plan.rows}"}}
deliver: {note: "${steps.look.outputs.note}"}
""",
    "sign_score": """
description: Look at a list.
task: {type: agent, tools: [read_input, submit_result]}
inputs: {rows: {format: file}}
outputs: {note: {type: string}}
""",
}


# ---- the proposal ------------------------------------------------------------------------------------------
def test_a_request_is_completed_and_says_what_was_added(signs):
    draft = signs.draft()
    assert draft["task"] == {
        "schema_version": 1,
        "pipeline": PIPELINE,
        "values": {"data": signs.signs, "epochs": 2},
        "budget": {"gpu_hours": 2, "wall_clock_s": 360_000},
        "gpu_type": RTX,
    }
    assert draft["defaults_applied"] == [
        "schema_version = 1 (request schema)",
        "values.epochs = 2 (the default of sign-reader)",
        "budget.wall_clock_s = 360000 (planner.budget)",
        f"gpu_type: {RTX} (worker w1's: the first worker registered with the gateway that lists its GPUs)",
    ]
    assert signs.requests.draft(draft["task"])["digest"] == draft["digest"]


def test_a_proposal_shows_all_that_the_user_approves(signs):
    summary = signs.draft()["summary"]
    assert summary["pipeline"] == {
        "name": PIPELINE,
        "description": "Learn to read signs, and score it.",
    }
    assert summary["values"] == {"data": signs.signs, "epochs": 2}
    assert set(summary["files"]) == {"data.train_list", "data.check_list", "data.truth"}
    assert summary["results"] == ["model", "scores"]
    assert (summary["deft_model"], summary["deft_base_url"]) == ("a-vision-model", "http://vision.example/v1")
    assert summary["budget"] == "2 GPU hours (GPUs x hours), a maximum runtime of 100 hours"
    assert summary["gpu"] == {
        "type": RTX,
        "workers": ["w1"],
        "count": 2,
        "count_basis": "gpus_of_first_worker",
    }
    limits = summary["execution_constraints"]
    train = {"uses": TRAIN, "description": "Train a reader of signs.", "type": "docker", "image": "signs"}
    assert limits["steps"]["train"] == {**train, "gpus": 2}
    assert [(name, one["gpus"]) for name, one in limits["steps"].items()] == [
        ("train", 2),
        ("read", 1),
        ("score", 0),
    ]
    assert limits["budget"]["gpu_count"] == 2
    assert (limits["servers"], "rounds" in limits) == ({}, False)
    assert limits["images"] == {"signs": IMAGE}
    assert summary["execution_disclosure"] == (
        "The plan may use at most 2 GPU-hours (hours x GPUs; train gets 2 GPUs and read gets 1 GPU) and 100"
        " hours from its start. When a limit is reached, KHAI stops what runs. That takes a moment, so it can"
        " use a little more. Its steps are train, read and score. The workers pull "
        f"{IMAGE}."
    )


def test_the_rounds_of_a_loop_are_a_limit_too(signs):
    signs.rewrite(**IN_ROUNDS)
    summary = signs.draft(values={"rounds": 4})["summary"]
    assert summary["execution_constraints"]["rounds"] == {"maximum": 4}
    assert ", 100 hours from its start and 4 rounds." in summary["execution_disclosure"]
    assert list(summary["execution_constraints"]["steps"]) == ["rounds.train", "rounds.read", "rounds.score"]


def test_a_proposal_says_whose_the_run_time_is(signs):
    def source(**changes):
        return signs.draft(**changes)["summary"]["execution_constraints"]["runtime"]["source"]

    assert (source(), source(budget={"gpu_hours": 2, "wall_clock_s": 7200})) == ("default", "request")


def test_the_site_can_have_a_budget_of_its_own(signs):
    signs.defaults = SiteDefaults({"request": {"budget": {"gpu_hours": 5, "wall_clock_s": 7200}}})
    task = {"pipeline": PIPELINE, "values": {"data": signs.signs}, "budget": {"wall_clock_s": 3600}}
    draft = signs.requests.draft(task)
    assert draft["task"]["budget"] == {"gpu_hours": 5, "wall_clock_s": 3600}
    assert "budget.gpu_hours = 5 (default)" in draft["defaults_applied"]


def test_a_proposal_is_another_one_when_a_file_or_the_pipeline_is(signs):
    """The digest names what the user approves. The request alone says nothing of either."""
    first = signs.draft()
    truth = Path(signs.signs["truth"])
    truth.write_text(truth.read_text().replace("stop", "halted"))
    second = signs.draft()
    signs.rewrite(workflow=WORKFLOW.replace("  scores:", "  numbers:"))
    third = signs.draft()
    assert first["task"] == second["task"] == third["task"]
    assert len({first["digest"], second["digest"], third["digest"]}) == 3


def test_a_short_run_time_gets_a_warning(signs):
    [warning] = signs.draft(budget={"gpu_hours": 1, "wall_clock_s": 600})["summary"]["warnings"]
    assert warning["code"] == "short_runtime"


def test_a_step_that_an_agent_does_is_named(signs):
    signs.rewrite(sign_score=AGENT)
    summary = signs.draft()["summary"]
    assert summary["execution_constraints"]["steps"]["score"]["type"] == "agent"
    assert "Its steps are train, read and score. An agent does score." in summary["execution_disclosure"]


def test_the_proposal_says_who_uses_the_model_of_the_supervisor(signs):
    """Which agents there are depends on the steps, so the sentence for KHAI's own gears would be wrong."""

    def notice():
        return proposal_notices(signs.draft())["proposal"]

    where = f"configured to use {signs.draft()['summary']['deft_model']} at "
    assert notice().startswith(f"The plan supervisor is {where}")
    signs.rewrite(sign_score=AGENT)
    assert notice().startswith(f"The plan supervisor and the agents that do score are {where}")


def test_the_servers_that_the_steps_call_are_shown(signs):
    signs.rewrite(sign_read=CARDS[READ].replace("{gpu: 1}", "{gpu: 1, network: [vision_model]}"))
    draft = signs.draft()
    limits = draft["summary"]["execution_constraints"]
    server = {"model": "a-vision-model", "base_url": "http://vision.example/v1"}
    assert limits["servers"] == {VISION_MODEL: server}
    assert limits["steps"]["read"]["servers"] == [VISION_MODEL]
    assert draft["summary"]["execution_disclosure"].count(" read calls vision_model.") == 1


# ---- GPUs --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("asked", "count", "basis"),
    [
        ({"gpu_count": 1}, 1, "gpu_count"),
        ({"gpu_devices": [1]}, 1, "gpu_devices"),
        ({"gpu_devices": [0, 1]}, 2, "gpu_devices"),
        ({}, 2, "gpus_of_first_worker"),
    ],
)
def test_the_user_says_how_many_gpus_a_step_with_those_of_the_plan_gets(signs, asked, count, basis):
    summary = signs.draft(**asked)["summary"]
    assert summary["execution_constraints"]["steps"]["train"]["gpus"] == count
    assert (summary["gpu"]["count"], summary["gpu"]["count_basis"]) == (count, basis)


def test_step_cards_can_fix_the_number_of_gpus(signs):
    signs.rewrite(sign_train=CARDS[TRAIN].replace("gpu: plan", "gpu: 2"))
    summary = signs.draft()["summary"]
    assert summary["gpu"]["count_basis"] == "step_cards"
    assert summary["execution_constraints"]["budget"]["gpu_count"] == 2
    assert signs.refused(gpu_count=1) == [
        "gpu_count: the step train needs 2 GPUs, so the plan cannot do with 1"
    ]


def test_a_pipeline_without_gpus_asks_for_none(signs):
    signs.rewrite(**NO_GPUS)
    signs.workers = [worker("w1")]  # it has no GPU
    draft = signs.draft()
    assert "gpu_type" not in draft["task"]
    assert "gpu" not in draft["summary"]
    assert draft["summary"]["execution_constraints"]["budget"]["gpu_count"] == 0
    assert "(hours x GPUs; no step uses a GPU)" in draft["summary"]["execution_disclosure"]
    assert signs.refused(gpu_type=RTX, gpu_count=2) == [
        "gpu_type: no step of sign-reader uses a GPU",
        "gpu_count: no step of sign-reader uses a GPU",
    ]


@pytest.mark.parametrize(
    ("asked", "code"),
    [
        ({"gpu_type": "H200"}, "gpu_type_unavailable"),
        ({"gpu_count": 3}, "gpu_count_unavailable"),
        ({"gpu_devices": [2]}, "gpu_devices_unavailable"),
    ],
)
def test_gpus_that_no_worker_has_are_refused(signs, asked, code):
    with pytest.raises(ValidationError) as refused:
        signs.draft(**asked)
    assert refused.value.code == code


def test_a_site_without_workers_plans_nothing(signs):
    signs.workers = []
    with pytest.raises(ConflictError) as refused:
        signs.draft()
    assert refused.value.code == "no_gpu_worker"
    signs.rewrite(**NO_GPUS)
    assert signs.refused() == [
        f"workflow: the step {name} needs a worker (none is connected)" for name in ("train", "read", "score")
    ]


def test_a_step_can_need_another_kind_of_gpu_than_the_others(signs):
    signs.rewrite(sign_read=CARDS[READ].replace("{gpu: 1}", "{gpu: 1, gpu_type: A100}"))
    [issue] = signs.refused()
    assert issue == (
        "workflow: the step read needs a worker with a A100 GPU (none of the connected workers has that)"
    )
    signs.workers.append(worker("w2", A100))
    assert signs.draft()["summary"]["execution_constraints"]["steps"]["read"]["gpu_type"] == "A100"


# ---- what is refused ---------------------------------------------------------------------------------------
def test_everything_that_is_wrong_is_told_at_once(signs):
    data = {**signs.signs, "truth": str(signs.data / "nowhere")}
    task = {
        **ask(data, values={"epochs": 0}),
        "budget": {"gpu_hours": 1, "wall_clock_s": 5},
        "gpu_type": "H200",
    }
    with pytest.raises(ValidationError) as refused:
        signs.requests.draft(task)
    assert refused.value.code == "invalid_task"
    found = [issue.partition(":")[0] for issue in refused.value.detail["issues"]]
    assert found == ["values/epochs", "values/data/truth", "budget/wall_clock_s", "gpu_type"]
    assert refused.value.detail["gpu"]["code"] == "gpu_type_unavailable"
    assert list(refused.value.detail["defaults_applied"]) == ["schema_version = 1 (request schema)"]


@pytest.mark.parametrize("task", [None, "sign-reader", [], 3])
def test_a_request_is_a_mapping(signs, task):
    with pytest.raises(ValidationError) as refused:
        signs.requests.draft(task)
    [issue] = refused.value.detail["issues"]
    assert issue == "<root>: a request for a pipeline is a JSON object with pipeline and values"


def test_a_field_of_khais_own_gears_is_told_apart(signs):
    issues = signs.refused(model={"id": "siglip2"}, colour="red")
    text = "a request for a pipeline has no such field. The answers to its questions go under values"
    assert issues == [f"model: {text}", f"colour: {text}"]


@pytest.mark.parametrize(
    ("changes", "begin"),
    [
        ({"budget": {"gpu_hours": -1}}, "budget.gpu_hours: "),
        ({"budget": {"hours": 1}}, "budget"),
        ({"gpu_devices": [0, 0]}, "gpu_devices must name each GPU once"),
        ({"gpu_devices": [0], "gpu_count": 2}, "gpu_count is 2 but gpu_devices names 1 GPUs"),
        ({"values": "all of them"}, "values: "),
        ({"schema_version": 2}, "schema_version: "),
    ],
)
def test_a_request_has_its_form(signs, changes, begin):
    task = {**ask(signs.signs), **changes}
    with pytest.raises(ValidationError) as refused:
        signs.requests.draft(task)
    [issue] = refused.value.detail["issues"]
    assert begin in issue


def test_empty_fields_count_as_left_out(signs):
    draft = signs.draft(gpu_type=None, gpu_devices=None, budget={"gpu_hours": 2, "wall_clock_s": None})
    assert draft["digest"] == signs.draft()["digest"]


def test_a_pipeline_that_the_site_does_not_have(signs):
    [issue] = signs.refused(pipeline="pose-finetune")
    assert issue == "pipeline: this site has no pipeline pose-finetune. It has sign-reader"
    signs.pipelines = {}
    assert signs.refused() == ["pipeline: this site has no pipeline sign-reader. It has none"]


def test_a_pipeline_with_a_problem_makes_no_plan(signs):
    signs.rewrite(workflow="")
    [issue] = signs.refused()
    assert issue == (
        "pipeline: no plan can use sign-reader on this site: its workflow.yaml, which connects its steps, is"
        " empty"
    )


def test_an_answer_has_to_fit_the_step_that_reads_it(signs):
    signs.rewrite(master=MASTER.replace("max: 10", "max: 100"))
    assert signs.refused(values={"epochs": 50}) == [
        "workflow: train.epochs: must be at most 20, not 50",
    ]


# ---- the approval ------------------------------------------------------------------------------------------
def test_the_plan_keeps_what_the_user_has_approved(signs):
    draft = signs.draft(gpu_count=1)
    new = signs.plan(draft)
    spec = new.spec
    assert (spec["plan_id"], spec["schema_version"], spec["revision"]) == (PLAN_ID, 2, 1)
    assert (spec["source_task"], spec["task_digest"]) == (draft["task"], draft["digest"])
    assert spec["defaults_applied"] == draft["defaults_applied"]
    assert spec["pipeline"]["file"] == signs.pipeline.written_for(PLAN_ID)
    assert spec["pipeline"]["asks"] == signs.pipeline.asks
    assert spec["execution_constraints"] == draft["summary"]["execution_constraints"]
    assert not {"parent_plan_id", "replan_reason"} & set(spec)
    limits = new.limits
    assert (limits.gpu_seconds, limits.wall_seconds, limits.final_gpu_seconds) == (7200, 360_000, 0)
    assert limits.gpus == 1
    assert new.resolved["steps"][TRAIN] == {"version": "1.0.0", "image": IMAGE}
    assert new.servers["vlm_endpoint"] == signs.context.vlm_endpoint


def test_a_changed_plan_names_the_one_before_it(signs):
    spec = signs.plan(plan_id="plan-0", reason="more epochs").spec
    assert (spec["parent_plan_id"], spec["replan_reason"]) == ("plan-0", "more epochs")


def test_a_plan_of_a_newer_khai_is_not_read(signs):
    spec = {**signs.plan().spec, "schema_version": 3}
    with pytest.raises(SchemaVersionError, match=f"A newer KHAI has written the plan {PLAN_ID}"):
        PipelineWork.of_plan(spec)


def test_a_draft_stays_good_while_nothing_changes(signs):
    draft = signs.draft()
    assert signs.requests.stale(draft) is None
    signs.rewrite(master=MASTER.replace("Learn to read signs, and score it.", "Read signs."))  # only its text
    assert signs.requests.stale(draft) is None


def test_a_draft_is_stale_when_the_pipeline_is_another_one(signs):
    draft = signs.draft()
    signs.rewrite(
        workflow=WORKFLOW.replace('"${plan.epochs}"', "2"), master=MASTER.replace("  epochs", "  # epochs")
    )
    stale = signs.requests.stale(draft)
    assert stale["code"] == PIPELINE_CHANGED
    assert stale["message"].startswith(
        "The pipeline sign-reader has changed on this site. Propose the plan again"
    )
    with pytest.raises(ConflictError) as refused:
        signs.plan(draft)
    assert refused.value.code == PIPELINE_CHANGED
    signs.pipelines = {}
    assert signs.requests.stale(draft)["message"].startswith(
        "This site has no pipeline sign-reader any more."
    )


def test_a_draft_is_stale_when_a_step_of_the_pipeline_is_no_program_any_more(signs):
    draft = signs.draft()
    as_job = (
        CARDS[SCORE]
        .replace(
            'command: [python, "${skill.dir}/signs.py", score, "--rows=${inputs.truth}",'
            ' "--found=${inputs.found}",\n    "--out=${step.outputs}"]',
            'job: {operation: evaluate, request: {found: "${inputs.found}", truth: "${inputs.truth}"}}',
        )
        .replace("path: scores.json", "from: result.scores")
        .replace("path: accuracy.json", "from: result.accuracy")
    )
    signs.rewrite(sign_score=as_job.replace("path: perfect.json", "from: result.perfect"))
    stale = signs.requests.stale(draft)
    assert stale["code"] == PIPELINE_CHANGED


def test_a_draft_is_stale_when_the_pipeline_can_not_run_any_more(signs):
    """The card of a step says now that it needs a method of KHAI's own plans, and does the same as before."""
    draft = signs.draft()
    signs.rewrite(sign_score=f"{CARDS[SCORE]}params_from: plan.methods.mining\n")
    stale = signs.requests.stale(draft)
    assert stale["code"] == PIPELINE_CHANGED
    assert stale["message"].startswith(
        "This site cannot run the pipeline sign-reader any more: the step card sign-score: its settings"
    )


def test_a_draft_is_stale_when_the_pipeline_has_lost_an_image(signs):
    draft = signs.draft()
    signs.rewrite(images={"tools": IMAGE})
    stale = signs.requests.stale(draft)
    assert stale["code"] == PIPELINE_CHANGED
    assert stale["message"].startswith(
        "This site cannot run the pipeline sign-reader any more: train: the master skill names no image"
        " signs."
    )
    assert len(stale["details"]["problems"]) == 3


def test_a_proposal_warns_of_a_worker_that_a_person_has_to_upgrade(signs):
    """KHAI runs no step there, so the user has to hear why."""
    signs.site["outdated"] = (OLD,)
    [warning] = [one for one in signs.draft()["summary"]["warnings"] if one["code"] == "worker_outdated"]
    assert warning["message"].startswith(f"The worker A with 1 x {RTX} ")
    assert "Upgrade the worker service on that machine" in warning["message"]
    assert warning["details"]["service_version"] == "v0.9"


def test_a_refusal_names_the_outdated_worker_that_has_the_gpu(signs):
    signs.site |= {"workers": (), "outdated": (OLD,)}
    with pytest.raises(ConflictError, match="The worker A with 1 x .* KHAI cannot use it") as refused:
        signs.draft()
    assert refused.value.code == "no_gpu_worker"
    assert [one["worker_id"] for one in refused.value.detail["outdated_workers"]] == ["A"]


def test_a_draft_is_stale_when_an_image_has_another_address(signs):
    """The user has approved this image, and a new one can do something else."""
    draft = signs.draft()
    signs.rewrite(images={"signs": "registry.example/signs:v2"})
    stale = signs.requests.stale(draft)
    assert stale["code"] == PIPELINE_CHANGED
    assert stale["message"].startswith("The images of the pipeline sign-reader have other addresses now.")
    plan = signs.plan(draft)
    again = signs.requests.draft(signs.requests.changed(draft, {}))
    assert signs.requests.costs_more(plan.spec, again) == [
        f"the image signs changes from {IMAGE} to registry.example/signs:v2"
    ]


def test_a_draft_is_stale_when_a_file_is_another_one(signs):
    draft = signs.draft()
    truth = Path(signs.signs["truth"])
    text = truth.read_text()
    truth.write_text(text.replace("stop", "halted"))
    stale = signs.requests.stale(draft)
    assert (stale["code"], stale["details"]) == ("file_changed", {"path": str(truth)})
    assert stale["message"].startswith(
        f"The file {truth} (values.data.truth) has changed since this plan was proposed."
    )
    truth.unlink()
    assert signs.requests.stale(draft)["code"] == "file_changed"
    truth.write_text(text)
    assert signs.requests.stale(draft) is None


def test_a_draft_is_stale_when_the_site_has_another_server_or_model(signs):
    signs.rewrite(sign_read=CARDS[READ].replace("{gpu: 1}", "{gpu: 1, network: [vision_model]}"))
    draft = signs.draft()
    other = {**endpoint(VISION_MODEL), "model": "another-model"}
    signs.context = cv_context(signs.data, signs.models, vlm_endpoint=other)
    assert signs.requests.stale(draft)["code"] == "deft_profile_changed"
    draft = signs.draft()
    signs.context = cv_context(signs.data, signs.models)
    draft["summary"].update(deft_model="a-vision-model", deft_base_url="http://vision.example/v1")
    assert signs.requests.stale(draft)["code"] == "servers_changed"


def test_a_draft_is_stale_when_no_worker_has_its_gpus(signs):
    draft, named = signs.draft(), signs.draft(gpu_devices=[1])
    signs.workers = [worker("w1", RTX)]
    stale = signs.requests.stale(draft)
    assert stale["code"] == "gpu_count_unavailable"
    assert stale["message"].startswith(f"the step train needs a worker with 2 {RTX} GPUs (none of")
    assert signs.requests.stale(named)["code"] == "gpu_count_unavailable"


def test_a_worker_that_is_away_can_come_back_before_the_approval(signs):
    draft, workers = signs.draft(), signs.workers
    signs.workers = []
    assert signs.requests.stale(draft) is None
    with pytest.raises(ConflictError) as refused:
        signs.plan(draft)
    assert refused.value.code == "no_gpu_worker"
    assert refused.value.message == (
        "No worker is connected now, and train, read and score would wait for one. Approve the plan again"
        " when a worker is there"
    )
    signs.workers = workers
    assert signs.plan(draft).spec["plan_id"] == PLAN_ID


def test_an_agent_with_a_gpu_waits_for_a_worker_too(signs):
    signs.rewrite(sign_score=AGENT_WITH_A_GPU)
    signs.site = {"sandboxes": frozenset({GPU_SANDBOX})}
    [issue] = signs.refused()
    assert issue.startswith("workflow: the step score needs a worker that can run the scripts of its agent")
    signs.workers = [replace(one, sandbox_error=None) for one in signs.workers]
    draft = signs.draft()
    signs.workers = []
    with pytest.raises(ConflictError, match="train, read and score would wait for one"):
        signs.plan(draft)


def test_a_pipeline_that_only_agents_of_the_gateway_do_needs_no_worker(signs):
    signs.rewrite(**ONE_AGENT)
    signs.workers = []
    task = {"pipeline": PIPELINE, "values": {"rows": signs.signs["truth"]}, "budget": {"gpu_hours": 1}}
    draft = signs.requests.draft(task)
    assert signs.requests.stale(draft) is None
    assert signs.plan(draft).limits.gpus is None


def test_the_gpus_that_the_user_has_named_are_all_that_a_plan_uses_at_once(signs):
    assert signs.plan(signs.draft(gpu_devices=[1])).limits.gpus == 1
    assert signs.plan(signs.draft(gpu_devices=[0, 1])).limits.gpus == 2
    assert signs.plan(signs.draft()).limits.gpus is None


# ---- a change of a plan ------------------------------------------------------------------------------------
def changed(signs, change, **before):
    """The approved plan of a request, and the draft with ``change`` in it."""
    draft = signs.draft(**before)
    return signs.plan(draft).spec, signs.requests.draft(signs.requests.changed(draft, change))


def reasons(signs, change, **before):
    """Why the user has to approve a change."""
    return signs.requests.costs_more(*changed(signs, change, **before))


def test_a_change_only_touches_what_it_names(signs):
    draft = signs.draft(values={"epochs": 3})
    task = signs.requests.changed(draft, {"values": {"data": {"truth": "/data/other"}}, "gpu_count": 1})
    assert task["values"] == {"data": {**signs.signs, "truth": "/data/other"}, "epochs": 3}
    assert (task["gpu_count"], task["gpu_type"], task["pipeline"]) == (1, RTX, PIPELINE)
    assert draft["task"]["values"]["data"] == signs.signs  # the draft itself stays as it is


def test_an_answer_can_be_taken_out(signs):
    model = signs.data / "reader.signs"
    model.write_text('{"seen": 2}')
    draft = signs.draft(values={"start_model": str(model), "epochs": 3})
    task = signs.requests.changed(draft, {"values": {"start_model": None, "epochs": None}})
    values = signs.requests.draft(task)["task"]["values"]
    assert values == {"data": signs.signs, "epochs": 2}  # the card has a default for one of them


def test_an_answer_that_is_a_mapping_is_replaced_whole(signs):
    card = f"{MASTER}  more: {{type: object, required: false}}\n"
    noted = CARDS[TRAIN].replace("params: {", "params: {note: {type: object, required: false}, ")
    noted = noted.replace('"--out=${step.outputs}"]', '"--out=${step.outputs}", "${with.note}"]')
    file = WORKFLOW.replace('{epochs: "${plan.epochs}"}', '{epochs: "${plan.epochs}", note: "${plan.more}"}')
    signs.rewrite(master=card, workflow=file, sign_train=noted)
    draft = signs.draft(values={"more": {"a": 1, "b": 2}})
    task = signs.requests.changed(draft, {"values": {"more": {"a": 3}}})
    assert task["values"]["more"] == {"a": 3}


def test_a_run_time_that_khai_had_added_is_not_taken_for_the_users(signs):
    added = signs.requests.changed(signs.draft(), {"budget": {"gpu_hours": 3}})
    assert added["budget"] == {"gpu_hours": 3}
    draft = signs.draft(budget={"gpu_hours": 2, "wall_clock_s": 7200})
    own = signs.requests.changed(draft, {"budget": {"gpu_hours": 3}})
    assert own["budget"] == {"gpu_hours": 3, "wall_clock_s": 7200}


def test_an_empty_change_gives_the_same_request(signs):
    draft = signs.draft()
    assert signs.requests.draft(signs.requests.changed(draft, {}))["digest"] == draft["digest"]


@pytest.mark.parametrize("change", ["more epochs", None, ["epochs"]])
def test_a_change_that_is_no_request_is_refused(signs, change):
    with pytest.raises(ValidationError) as refused:
        signs.requests.changed(signs.draft(), change)
    assert refused.value.code == "invalid_change"


def test_answers_that_are_no_mapping_are_told_when_the_plan_is_proposed(signs):
    task = signs.requests.changed(signs.draft(), {"values": ["epochs"]})
    with pytest.raises(ValidationError) as refused:
        signs.requests.draft(task)
    [issue] = refused.value.detail["issues"]
    assert issue.startswith("values: ")


def test_another_pipeline_needs_a_plan_of_its_own(signs):
    with pytest.raises(ValidationError) as refused:
        signs.requests.changed(signs.draft(), {"pipeline": "pose-finetune"})
    assert refused.value.code == "invalid_change"
    assert refused.value.message == (
        "This plan is for the pipeline sign-reader. Another pipeline needs a plan of its own"
    )
    for same in (PIPELINE, None):
        assert signs.requests.changed(signs.draft(), {"pipeline": same})["pipeline"] == PIPELINE


@pytest.mark.parametrize(
    "change",
    [
        {"budget": {"gpu_hours": 1}},
        {"budget": {"wall_clock_s": 3600}},
        {"values": {"rounds": 1}},
        {"gpu_count": 1},
        {},
    ],
    ids=["GPU-hours", "time", "rounds", "GPUs", "nothing"],
)
def test_a_change_that_only_makes_the_plan_smaller(signs, change):
    signs.rewrite(**IN_ROUNDS)
    before = {"budget": {"gpu_hours": 2, "wall_clock_s": 7200}, "gpu_count": 2, "values": {"rounds": 3}}
    found = reasons(signs, change, **before)
    if "values" in change:  # an answer can mean anything, so the user sees a new one
        assert found == ["rounds changes from 3 to 1"]
    else:
        assert found == []


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"budget": {"gpu_hours": 3}}, ["the GPU budget goes from 2 to 3 GPU-hours"]),
        ({"budget": {"wall_clock_s": 14_400}}, ["the longest run time goes from 2 hours to 4 hours"]),
        ({"values": {"epochs": 1}}, ["epochs changes from 2 to 1"]),
        (
            {"values": {"rounds": 4}},
            ["the loop has at most 4 rounds instead of 2", "rounds changes from 2 to 4"],
        ),
        (
            {"gpu_count": 2},
            [
                "rounds.train gets 2 GPUs instead of 1",
                "the GPUs that its steps may have at the same time change from 1 to 2",
            ],
        ),
        (
            {"gpu_count": None},
            [
                "rounds.train gets 2 GPUs instead of 1",
                "the GPUs that its steps may have at the same time change from 1 to any number",
            ],
        ),
        (
            {"gpu_devices": [1]},
            ["the GPUs that it may use changes from nothing to 1"],
        ),
    ],
)
def test_a_change_that_can_cost_more_or_does_something_new_says_what_it_is(signs, change, why):
    signs.rewrite(**IN_ROUNDS)
    before = {"budget": {"gpu_hours": 2, "wall_clock_s": 7200}, "gpu_count": 1, "values": {"epochs": 2}}
    assert reasons(signs, change, **before) == why


def test_another_kind_of_gpu_is_a_change(signs):
    signs.workers.append(worker("w2", A100, A100))
    assert reasons(signs, {"gpu_type": A100}) == [f"the type of its GPUs changes from {RTX} to {A100}"]


def test_a_file_with_another_content_is_a_change(signs):
    draft = signs.draft()
    plan = signs.plan(draft)
    truth = Path(signs.signs["truth"])
    truth.write_text(truth.read_text().replace("stop", "halt"))
    again = signs.requests.draft(signs.requests.changed(draft, {"budget": {"gpu_hours": 1}}))
    assert signs.requests.costs_more(plan.spec, again) == [
        f"the file {truth} (data.truth) has another content now"
    ]


def test_another_pipeline_of_the_same_name_is_a_change(signs):
    draft = signs.draft()
    plan = signs.plan(draft)
    signs.rewrite(master=MASTER.replace("default: 2", "default: 3"))
    again = signs.requests.draft(signs.requests.changed(draft, {}))
    assert signs.requests.costs_more(plan.spec, again) == [
        "the pipeline sign-reader is another one on this site now"
    ]


def test_another_server_is_a_change(signs):
    signs.rewrite(sign_read=CARDS[READ].replace("{gpu: 1}", "{gpu: 1, network: [vision_model]}"))
    draft = signs.draft()
    plan = signs.plan(draft)
    other = {**endpoint(VISION_MODEL), "model": "another-model"}
    signs.context = cv_context(signs.data, signs.models, vlm_endpoint=other)
    [why] = signs.requests.costs_more(plan.spec, signs.requests.draft(signs.requests.changed(draft, {})))
    assert why.startswith("the server vision_model changes from a-vision-model")
    assert "to another-model" in why


# ---- a new plan that goes on from an ended one -------------------------------------------------------------
def ended(signs, *runs, **task):
    """A plan that has ended, with its draft."""
    draft = signs.draft(**task)
    return signs.facts(signs.plan(draft), *runs), draft


def test_the_user_hears_how_far_the_ended_plan_has_come(signs):
    before, draft = ended(signs, ran(PIPELINE, reason=Reason.BUDGET.value))
    new = signs.requests.draft(signs.requests.changed(draft, {"budget": {"gpu_hours": 5}}))
    found, warnings = signs.requests.continued(before, new)
    assert found == {
        "gears": [{"gear": PIPELINE, "reason": "budget", "why": "the GPU budget was used up first"}],
        "different": ["the GPU budget goes from 2 to 5 GPU-hours"],
    }
    assert warnings == []


def test_a_plan_that_has_done_everything_leaves_nothing_new(signs):
    before, draft = ended(signs, ran(PIPELINE, reason=Reason.COMPLETED.value))
    _, [warning] = signs.requests.continued(before, draft)
    assert warning["code"] == "nothing_new"
    assert warning["message"].startswith(f"The plan {PLAN_ID} has done all of this work already, with the")
    # a larger budget alone changes nothing about that
    more = signs.requests.draft(signs.requests.changed(draft, {"budget": {"gpu_hours": 5}}))
    assert [one["code"] for one in signs.requests.continued(before, more)[1]] == ["nothing_new"]
    other = signs.requests.draft(signs.requests.changed(draft, {"values": {"epochs": 5}}))
    assert signs.requests.continued(before, other)[1] == []


@pytest.mark.parametrize(
    "run",
    [
        {"reason": Reason.WALL_CLOCK.value},
        {"reason": Reason.USER.value, "state": RunState.CANCELLED},
        {"reason": Reason.SUPERVISOR.value},
        {"reason": Reason.COMPLETED.value, "detail": {"failures": [FAILURE]}},
    ],
    ids=["time", "user", "supervisor", "failure"],
)
def test_a_plan_that_was_cut_short_has_something_left_to_do(signs, run):
    before, draft = ended(signs, ran(PIPELINE, **run))
    assert signs.requests.continued(before, draft)[1] == []


def test_a_plan_that_never_began_has_all_left_to_do(signs):
    before, draft = ended(signs)
    assert signs.requests.continued(before, draft) == ({"gears": [], "different": []}, [])


def test_another_number_of_gpus_does_finished_work_again(signs):
    before, draft = ended(signs, ran(PIPELINE, reason=Reason.BUDGET.value), gpu_count=2)
    new = signs.requests.draft(signs.requests.changed(draft, {"gpu_count": 1}))
    _, [warning] = signs.requests.continued(before, new)
    assert (warning["code"], warning["details"]) == ("gpu_count_changed", {"train": {"before": 2, "now": 1}})
    assert f"train would not have the same number of GPUs as in {PLAN_ID}" in warning["message"]


# ---- the settings that the user has agreed to --------------------------------------------------------------
AGREED = {TRAIN: {"epochs": 1}, SCORE: {"strict": True}}


def test_the_settings_of_the_plan_before_still_hold(signs):
    before = signs.facts(signs.plan(), settings=AGREED).plan
    more = signs.requests.changed(signs.draft(), {"budget": {"gpu_hours": 5}})
    kept = signs.requests.kept_settings(before, signs.requests.draft(more))
    assert kept == {TRAIN: {"epochs": 1}}  # the other card has no such setting


def test_a_setting_of_a_step_that_the_pipeline_has_no_more_falls_away(signs):
    before = signs.facts(signs.plan(), settings={READ: {"epochs": 1}, SCORE: {"epochs": 1}}).plan
    without = WORKFLOW[: WORKFLOW.index("  - id: score")] + WORKFLOW[WORKFLOW.index("deliver:") :]
    signs.rewrite(
        master=MASTER.replace(", truth: file", "").replace(", sign-score", ""),
        workflow=without.replace("  scores: ${steps.score.outputs.scores}\n", ""),
    )
    data = {name: path for name, path in signs.signs.items() if name != "truth"}
    assert signs.requests.kept_settings(before, signs.requests.draft(ask(data))) == {}


def test_a_new_answer_comes_before_an_old_setting(signs):
    before = signs.facts(signs.plan(), settings={TRAIN: {"epochs": 1}}).plan
    other = signs.requests.draft(signs.requests.changed(signs.draft(), {"values": {"epochs": 5}}))
    assert signs.requests.kept_settings(before, other) == {}
    # also when the step card itself reads the answer
    train = CARDS[TRAIN].replace("max: 20, default: 1", 'max: 20, default: "${plan.epochs}"')
    signs.rewrite(workflow=WORKFLOW.replace('    with: {epochs: "${plan.epochs}"}\n', ""), sign_train=train)
    before = signs.facts(signs.plan(), settings={TRAIN: {"epochs": 1}}).plan
    other = signs.requests.draft(signs.requests.changed(signs.draft(), {"values": {"epochs": 5}}))
    assert signs.requests.kept_settings(before, other) == {}


# ---- the catalog -------------------------------------------------------------------------------------------
def test_the_catalog_says_what_to_ask_the_user(signs):
    [row] = signs.requests.catalog()
    assert row["pipeline"] == PIPELINE
    assert row["asks"] == {
        "start_model": {
            "format": "signs.model",
            "description": "the reader to go on from",
            "required": False,
        },
        "data": {
            "signs": {"format": "folder"},
            "train_list": {"format": "file"},
            "check_list": {"format": "file"},
            "truth": {"format": "file"},
        },
        "epochs": {
            "type": "integer",
            "min": 1,
            "max": 10,
            "default": 2,
            "description": "how often the reader sees each sign",
        },
    }
    train = {"uses": TRAIN, "description": "Train a reader of signs.", "type": "docker", "image": "signs"}
    assert row["steps"][0] == {**train, "gpus": "plan"}
    assert "why_not" not in row


def test_the_catalog_says_why_no_plan_can_use_a_pipeline(signs):
    signs.rewrite(images={"tools": IMAGE})
    [row] = signs.requests.catalog()
    assert row["why_not"][0] == "workflow.yaml: train: the master skill names no image signs. It has tools"
    signs.pipelines = {}
    assert signs.requests.catalog() == []


def test_the_terms_of_a_plan_are_those_of_its_proposal(signs):
    draft = signs.draft()
    summary = draft["summary"]
    assert signs.requests.terms(signs.plan(draft).spec) == {
        name: summary[name] for name in ("execution_constraints", "execution_disclosure")
    }
