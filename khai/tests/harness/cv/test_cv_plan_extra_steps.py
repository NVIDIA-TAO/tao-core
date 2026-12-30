# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a request says about steps of the site's own skills: completed, checked against the site and the work,
and shown to the user with everything that they do."""

from dataclasses import replace

import pytest
from cv_plan_support import IMAGES, SERVERS
from cv_request_support import cv_request
from workflow_support import A100, RTX, worker

from khai.core.cv.vocab import ArtifactSchema
from khai.core.errors import ValidationError
from khai.core.workflow.names import StepType
from khai.harness.cv.methods import IMAGE_CHECKER, VISION_MODEL
from khai.harness.cv.plan.extra_steps import (
    ExtraSteps,
    approved_settings,
    approved_steps,
    servers_of,
    to_add,
)
from khai.harness.cv.plan.spec import PlannedWork
from khai.harness.workflow.compile import ApprovedStep

CHECK = """
name: label-check
description: Remove mined rows whose caption does not fit the image.
task:
  type: docker
  image: tools
  command: [check, "${inputs.selection}", "${inputs.pool}", "${with.min_score}", "${with.words}"]
requirements: {gpu: 1, network: [vision_model], secrets: [vision_model]}
inputs: {selection: {format: khai.selection}, pool: {format: khai.dataset.v1}}
params:
  min_score: {type: number, min: 0, max: 1, default: 0.25, description: The lowest score of a row that stays}
  words: {type: string, default: "${plan.model}"}
outputs: {selection: {format: khai.selection, path: selection.json}}
"""
ADVICE = """
name: advice
description: Look at the failures, and say what they have in common.
task: {type: agent, tools: [exec_python, submit_result]}
requirements: {sandbox: gateway}
inputs: {gaps: {format: khai.gap-analysis}}
params: {language: {type: string, enum: [en, de], description: The language of the note.}}
outputs: {note: {type: string}}
"""
ASK = {"uses": "label-check", "purpose": "Check the captions of the mined rows"}
NOTE = {"uses": "advice", "purpose": "A note", "settings": {"language": "en"}}
SCORE = {"workflow": {"intent": {"evaluate": True}}, "roles": ("proxy",)}  # a plan that only scores a model
MINE = {"workflow": {"intent": {"mine": True}}, "kpi": None}  # one that mines once, and trains nothing
SEEN = {
    "purpose": "Check the captions of the mined rows",
    "settings": {"words": "${plan.model}", "min_score": 0.25},
    "type": "docker",
    "image": "tools",
    "servers": [VISION_MODEL],
    "gpus": 1,
}


@pytest.fixture
def site(desk):
    """A site with these two skills. It can run agents."""
    desk.own_skills(CHECK, ADVICE, sandboxes=frozenset({"gateway"}))
    return desk


def with_card(desk, *changes, card=CHECK, **offer):
    """The site with this card changed: each change is a text and what takes its place."""
    for old, new in changes:
        assert old in card
        card = card.replace(old, new)
    desk.own_skills(card, **offer)
    return desk


def shown(draft):
    """What the user sees of the steps."""
    return draft["summary"]["execution_constraints"].get("extra_steps")


# ---- what the user sees ------------------------------------------------------------------------------------
def test_a_request_only_names_a_step_and_says_what_it_is_for(site):
    draft = site.draft(extra_steps=[ASK])
    assert draft["task"]["extra_steps"] == [{**ASK, "settings": {"min_score": 0.25}}]
    assert "extra_steps.label-check.min_score = 0.25 (its step card)" in draft["defaults_applied"]
    assert shown(draft) == {"label-check": SEEN}
    text = draft["summary"]["execution_disclosure"]
    assert (
        'It also runs label-check, a step that this site has added: "Check the captions of the mined rows"'
        " (min_score 0.25; 1 GPU; it calls vision_model)."
    ) in text


def test_a_value_of_the_user_is_never_replaced(site):
    draft = site.draft(extra_steps=[{**ASK, "settings": {"min_score": 0.5, "words": "hats"}}])
    assert draft["task"]["extra_steps"][0]["settings"] == {"min_score": 0.5, "words": "hats"}
    assert not [line for line in draft["defaults_applied"] if line.startswith("extra_steps")]
    assert shown(draft)["label-check"]["settings"] == {"min_score": 0.5, "words": "hats"}


def test_a_step_that_an_agent_does_says_so(site):
    draft = site.draft(extra_steps=[{**NOTE, "purpose": "A note."}])
    assert shown(draft) == {
        "advice": {"purpose": "A note.", "settings": {"language": "en"}, "type": "agent", "gpus": 0}
    }
    text = draft["summary"]["execution_disclosure"]
    assert 'a step that this site has added: "A note" (language en; no GPU; an agent does it).' in text


def test_a_plan_without_such_a_step_says_nothing_about_one(site):
    draft = site.draft()
    assert "extra_steps" not in draft["task"] and shown(draft) is None
    assert "this site has added" not in draft["summary"]["execution_disclosure"]


def test_the_gpus_of_the_plan_count_for_a_step_that_takes_them_all(desk):
    site = with_card(desk, ("gpu: 1", "gpu: plan"))
    assert shown(site.draft(extra_steps=[ASK]))["label-check"]["gpus"] == 2
    assert shown(site.draft(extra_steps=[ASK], gpu_count=1))["label-check"]["gpus"] == 1


def test_the_servers_that_only_such_a_step_calls_are_among_those_of_the_plan(desk):
    desk.own_skills("""
name: advice
description: Ask a server about the model.
task: {type: docker, image: tools, command: [ask, "${inputs.score}"]}
requirements: {network: [image_checker]}
inputs: {score: {format: khai.evaluation}}
outputs: {note: {type: string, path: note.json}}
""")
    constraints = desk.draft(extra_steps=[{"uses": "advice", "purpose": "A note"}], **SCORE)["summary"][
        "execution_constraints"
    ]
    server = SERVERS[IMAGE_CHECKER]
    assert constraints["servers"] == {IMAGE_CHECKER: {"model": server.model, "base_url": server.url}}
    assert desk.draft(**SCORE)["summary"]["execution_constraints"]["servers"] == {}


# ---- what a request cannot ask for -------------------------------------------------------------------------
NO_SUCH_STEP = ": this site has no such step of its own. It has advice, label-check"
NOT_THIS = {
    "a step that nobody has": ({"uses": "words"}, NO_SUCH_STEP),
    "a step of KHAI": ({"uses": "data-gear/mine"}, NO_SUCH_STEP),
    "a setting that it does not have": (
        {"settings": {"score": 1}},
        "/score: the step has no such setting. It has min_score, words",
    ),
    "a value outside its limits": ({"settings": {"min_score": 2}}, "/min_score: must be at most 1, not 2"),
    "a value of another type": (
        {"settings": {"min_score": "high"}},
        "/min_score: must be a number, not high",
    ),
    "an empty value": (
        {"settings": {"min_score": None}},
        "/min_score: is empty. Give it a value, or leave the setting out",
    ),
    "a reference": (
        {"settings": {"words": "${plan.task}"}},
        "/words: must be a plain value, not ${plan.task}",
    ),
    "no value where the card has none": (
        {"uses": "advice"},
        "/language: needs a value (The language of the note), because the step card has no default for it",
    ),
}


@pytest.mark.parametrize("step, why", NOT_THIS.values(), ids=NOT_THIS)
def test_a_wrong_wish_is_refused_before_anybody_approves_it(site, step, why):
    asked = {**ASK, **step}
    assert site.refused(extra_steps=[asked]) == [f"extra_steps/{asked['uses']}{why}"]


def test_every_problem_is_told_at_once(site):
    steps = [{**ASK, "settings": {"min_score": 2, "score": 1}}, {"uses": "advice", "purpose": "A note"}]
    found = site.refused(extra_steps=steps, gears={"hpo": {"space": {"params": {"no.such": None}}}})
    assert [one.split(":")[0] for one in found] == [
        "gears/hpo/space",
        "extra_steps/label-check/min_score",
        "extra_steps/label-check/score",
        "extra_steps/advice/language",
    ]


def test_a_site_without_skills_of_its_own_says_who_can_add_them(desk):
    assert desk.refused(extra_steps=[ASK]) == [
        "extra_steps/label-check: this site has no steps of its own. An admin adds them as skills in"
        " khai/skills"
    ]
    assert desk.requests.extra_steps.catalog() == []


SITES = {
    "no image": ({"images": IMAGES}, f"the master skill names no image tools. It has {', '.join(IMAGES)}"),
    "no server": ({"servers": frozenset()}, "this site has no server vision_model"),
    "no containers": ({"runs": frozenset({StepType.CODE})}, "this site cannot run docker steps"),
}


@pytest.mark.parametrize("offer, why", SITES.values(), ids=SITES)
def test_a_step_that_the_site_cannot_run_is_refused(desk, offer, why):
    site = with_card(desk, **offer)
    [problem] = site.refused(extra_steps=[ASK])
    assert problem.replace(" and ", ", ") == f"extra_steps/label-check: {why}"


def test_a_step_of_the_site_gets_nothing_from_khai_by_itself(desk):
    """KHAI fills in such a value only for its own steps, so the step would never get what it needs."""
    changes = [
        ("{format: khai.dataset.v1}", "{format: khai.dataset.v1, added_by: khai}"),
        ("words: {type: string", "words: {added_by: khai, type: string"),
    ]
    nothing = "is for KHAI to add, but KHAI adds nothing to a step of the site"
    assert with_card(desk, *changes).refused(extra_steps=[ASK]) == [
        f"extra_steps/label-check: its input pool {nothing}",
        f"extra_steps/label-check: its setting words {nothing}",
    ]


# ---- its place in the work ---------------------------------------------------------------------------------
def test_a_step_needs_another_one_that_gives_what_it_reads(site):
    """The rows of a loop come from its mining. A plan that only scores a model mines nothing."""
    [problem, *_] = site.refused(extra_steps=[ASK], **SCORE)
    assert problem == (
        "extra_steps/label-check: its input selection takes khai.selection, but no other step of this work"
        " gives that"
    )
    assert shown(site.draft(extra_steps=[ASK], **MINE))


def test_one_such_step_can_read_what_another_one_gives(desk):
    words = """
name: words
description: Count the words.
task: {type: docker, image: tools, command: [words, "${inputs.pool}"]}
inputs: {pool: {format: khai.dataset.v1}}
outputs: {words: {format: my.words, path: words.json}}
"""
    reads = CHECK.replace("pool: {format: khai.dataset.v1}", "pool: {format: my.words}")
    desk.own_skills(reads, words)
    [problem] = desk.refused(extra_steps=[ASK])
    assert problem.endswith("its input pool takes my.words, but no other step of this work gives that")
    draft = desk.draft(extra_steps=[ASK, {"uses": "words", "purpose": "Count"}])
    assert set(shown(draft)) == {"label-check", "words"}


def test_a_step_can_read_a_file_inside_the_result_of_another_one(desk):
    """The file with the rows is a part of what the mining gives."""
    rows = ArtifactSchema.TRAINING_SAMPLES.value
    site = with_card(desk, ("khai.selection}, pool", f"{rows}}}, pool"))
    assert shown(site.draft(extra_steps=[ASK], **MINE))
    [problem] = site.refused(extra_steps=[ASK], **SCORE)
    assert problem.endswith(f"its input selection takes {rows}, but no other step of this work gives that")


@pytest.mark.parametrize("required", ["false", "in_loop"])
def test_an_input_that_may_be_left_out_needs_no_other_step(desk, required):
    change = ("{format: khai.selection}, pool", f"{{format: my.rows, required: {required}}}, pool")
    assert shown(with_card(desk, change).draft(extra_steps=[ASK]))


def test_a_model_and_a_folder_can_come_from_the_plan_itself(desk):
    changes = [("khai.selection}, pool", "folder}, pool"), ("khai.dataset.v1", "model-checkpoint")]
    assert shown(with_card(desk, *changes).draft(extra_steps=[ASK]))


def test_a_step_that_comes_after_another_one_needs_that_one(desk):
    changes = [
        ("inputs:", "after: [data-gear/mine]\ninputs:"),
        ("khai.selection}, pool", "khai.evaluation}, pool"),
    ]
    site = with_card(desk, *changes)
    assert shown(site.draft(extra_steps=[ASK]))
    assert site.refused(extra_steps=[ASK], **SCORE) == [
        "extra_steps/label-check: it comes after a step that uses data-gear/mine, but this work has no such"
        " step"
    ]


def test_a_step_for_new_images_needs_a_site_that_can_make_them(desk):
    site = with_card(desk, ("khai.selection}, pool", "khai.generated-rows}, pool"))
    assert shown(site.draft(extra_steps=[ASK]))
    desk.change(sdg_endpoint=None)
    assert site.refused(extra_steps=[ASK]) == [
        "extra_steps/label-check: its input selection takes khai.generated-rows, but no other step of this"
        " work gives that"
    ]


# ---- the values of the plan that its card names ------------------------------------------------------------
VALUES = {
    "of the Model Gear": (
        "${plan.deployment}",
        "it needs ${plan.deployment}, but the plan has no such value",
    ),
    "of a role that it does not have": ("${plan.data.training}", "it needs ${plan.data.training}, but the"),
    "the test set": ("${plan.data.benchmark}", "it reads the test set (${plan.data.benchmark}), which only"),
    "all data": (
        "${plan.data}",
        "it reads the test set (${plan.data}), which only the score at the end may do",
    ),
    "a folder in its command": (
        "${plan.data.proxy}",
        "its command reads ${plan.data.proxy}, which is no text and no number. It has to be an input of the"
        " step",
    ),
    "a file in its command": ("${plan.start_checkpoint}", "its command reads ${plan.start_checkpoint}, wh"),
    "all methods in its command": ("${plan.methods}", "its command reads ${plan.methods}, which is no text"),
}


@pytest.mark.parametrize("value, why", VALUES.values(), ids=VALUES)
def test_a_card_reads_only_what_a_data_gear_has_and_may_give(desk, value, why):
    [problem] = with_card(desk, ("${plan.model}", value)).refused(extra_steps=[ASK])
    assert problem.startswith(f"extra_steps/label-check: {why}")


def test_without_a_test_set_an_agent_may_read_all_data(desk):
    note = {"uses": "advice", "purpose": "A note"}
    words = ("{type: string, enum: [en, de], ", '{type: object, default: "${plan.data}", ')
    site = with_card(desk, words, card=ADVICE, sandboxes=frozenset({"gateway"}))
    assert shown(site.draft(extra_steps=[note], roles=("proxy", "mining_pool")))
    [problem] = site.refused(extra_steps=[note])
    assert problem.startswith("extra_steps/advice: it reads the test set (${plan.data})")


@pytest.mark.parametrize("value", ["${plan.methods.mining}", "${plan.epochs}", "${plan.task}"])
def test_a_command_can_read_a_name_and_a_number_of_the_plan(desk, value):
    assert shown(with_card(desk, ("${plan.model}", value)).draft(extra_steps=[ASK]))


def test_only_a_loop_has_a_number_of_rounds(desk):
    site = with_card(desk, ("${plan.model}", "${plan.rounds}"))
    assert shown(site.draft(extra_steps=[ASK]))
    [problem] = site.refused(extra_steps=[ASK], **MINE)
    assert problem.endswith("it needs ${plan.rounds}, but the plan has no such value for it")


# ---- the workers -------------------------------------------------------------------------------------------
def test_a_step_that_needs_more_gpus_than_the_user_allows_is_refused(desk):
    site = with_card(desk, ("gpu: 1", "gpu: 2"))
    assert shown(site.draft(extra_steps=[ASK]))["label-check"]["gpus"] == 2
    assert site.refused(extra_steps=[ASK], gpu_count=1) == [
        "extra_steps/label-check: it takes 2 GPUs, but the plan may use only 1 (gpu_count)"
    ]


@pytest.mark.parametrize(
    "needs, why",
    [
        ("gpu: 3", "a worker with 3 RTX PRO 6000 GPUs (none of the connected workers has that)"),
        ("gpu: 1, gpu_type: A100", "a worker with a A100 GPU (none of the connected workers has that)"),
    ],
)
def test_a_step_that_no_connected_worker_can_run_is_refused(desk, needs, why):
    site = with_card(desk, ("gpu: 1", needs))
    site.workers = [worker("w1", RTX, RTX)]
    [problem] = site.refused(extra_steps=[ASK], gpu_type="RTX PRO 6000")
    assert problem == f"extra_steps/label-check: it needs {why}"
    site.workers = [worker("w1", RTX, RTX), worker("w2", RTX, RTX, RTX), worker("w3", A100)]
    assert shown(site.draft(extra_steps=[ASK], gpu_type="RTX PRO 6000"))


def test_an_agent_with_a_gpu_needs_a_worker_that_can_run_its_scripts(desk):
    changes = [("type: agent", "type: agent, image: tools"), ("sandbox: gateway", "sandbox: gpu, gpu: 1")]
    site = with_card(desk, *changes, card=ADVICE, sandboxes=frozenset({"gpu"}))
    [problem] = site.refused(extra_steps=[NOTE])
    assert problem.startswith("extra_steps/advice: it needs a worker that can run the scripts of its agent")
    site.workers = [replace(one, sandbox_error=None) for one in site.workers]
    assert shown(site.draft(extra_steps=[NOTE]))["advice"]["image"] == "tools"


# ---- the approval ------------------------------------------------------------------------------------------
def test_the_plan_keeps_what_the_user_has_seen(site):
    """Also when somebody changes the step card between the proposal and the approval."""
    request = cv_request(site.data, extra_steps=[ASK])
    draft = site.requests.draft(request)
    with_card(site, ("default: 0.25", "default: 0.75"))
    spec = site.create(request, draft).spec
    work = PlannedWork.of_plan(spec, site.context.workflows)
    assert work.extra_steps == {"label-check": SEEN}
    assert spec["source_task"]["extra_steps"][0]["settings"] == {"min_score": 0.25}
    assert shown(site.draft(extra_steps=[ASK]))["label-check"]["settings"]["min_score"] == 0.75


ANOTHER = {"verifier": {"model": "another", "base_url": "http://other.example/v1"}}


@pytest.mark.parametrize("now", [ANOTHER, {}], ids=["another one", "none any more"])
def test_another_server_for_such_a_step_makes_a_proposal_stale(desk, now):
    site = with_card(desk, ("vision_model", "image_checker"))
    draft, without = site.draft(extra_steps=[ASK], **MINE), site.draft(**MINE)
    assert site.requests.stale(draft) is None
    site.change(sdg_endpoint=now)
    assert site.requests.stale(without) is None  # nothing else in this work calls it
    stale = site.requests.stale(draft)
    assert stale["code"] == "servers_changed"
    assert "image_checker was a-checking-model at" in stale["message"]
    assert ("another" in stale["message"]) == bool(now)


def test_a_step_that_is_gone_by_the_time_of_the_approval_is_refused(site):
    """The gateway was started again without the skill."""
    request = cv_request(site.data, extra_steps=[ASK])
    draft = site.requests.draft(request)
    site.own_skills(ADVICE, sandboxes=frozenset({"gateway"}))
    with pytest.raises(ValidationError) as refused:
        site.create(request, draft)
    [issue] = refused.value.detail["issues"]
    assert issue == "extra_steps/label-check: this site has no such step of its own. It has advice"


# ---- the catalog -------------------------------------------------------------------------------------------
def test_the_catalog_lists_every_step_with_what_can_be_set(site):
    advice, check = sorted(site.requests.extra_steps.catalog(), key=lambda one: one["uses"])
    assert check == {
        "uses": "label-check",
        "description": "Remove mined rows whose caption does not fit the image.",
        "settings": {
            "min_score": {
                "type": "number",
                "min": 0,
                "max": 1,
                "default": 0.25,
                "description": "The lowest score of a row that stays",
            },
            "words": {"type": "string", "default": "${plan.model}"},
        },
        "type": "docker",
        "image": "tools",
        "servers": [VISION_MODEL],
        "gpus": 1,
    }
    assert advice["settings"]["language"]["needs_value"] is True
    assert "why_not" not in advice


def test_the_catalog_says_why_a_step_cannot_run_now(desk):
    desk.own_skills(CHECK, ADVICE, images=IMAGES)
    rows = {one["uses"]: one["why_not"] for one in desk.requests.extra_steps.catalog()}
    assert rows["advice"] == ["this site has no gateway sandbox for the scripts of its agent"]
    [why] = rows["label-check"]
    assert why.startswith("the master skill names no image tools. It has ")


def test_the_catalog_leaves_out_a_pipelines_step_that_no_deft_loop_can_run(desk):
    """Its image is in the master skill of the pipeline, so nothing is wrong with it."""
    desk.own_skills(CHECK, ADVICE, images=IMAGES)
    steps = desk.requests.extra_steps
    left = ExtraSteps(["label-check", "advice"], steps._offer, in_pipelines=["label-check"])
    assert [one["uses"] for one in left.catalog()] == ["advice"]


def test_a_setting_that_khai_gives_a_step_is_not_for_the_user(desk):
    of_khai = "  round_seed: {type: integer, added_by: khai, required: false}\n"
    site = with_card(desk, ("outputs:", f"{of_khai}outputs:"), ("${with.words}", "${with.round_seed}"))
    [row] = site.requests.extra_steps.catalog()
    assert set(row["settings"]) == {"min_score", "words"}
    assert set(shown(site.draft(extra_steps=[ASK]))["label-check"]["settings"]) == {"min_score", "words"}
    assert site.refused(extra_steps=[{**ASK, "settings": {"round_seed": 1}}]) == [
        "extra_steps/label-check/round_seed: the step has no such setting. It has min_score, words"
    ]


def test_a_site_without_an_offer_has_no_steps():
    assert ExtraSteps(["label-check"]).catalog() == []


# ---- the approved plan -------------------------------------------------------------------------------------
def test_the_workflow_file_gets_the_steps_as_they_were_approved(site):
    work = site.work(extra_steps=[{**ASK, "purpose": "Check  the\ncaptions."}])
    assert approved_steps(work) == {
        "label-check": ApprovedStep("Check  the\ncaptions.", StepType.DOCKER, 1, frozenset({VISION_MODEL}))
    }
    assert approved_settings(work) == {"label-check": {"min_score": 0.25}}  # the plan says the other one
    assert to_add(work) == (
        "Add a step that uses label-check: Check the captions. Its skill says where it goes",
    )
    assert servers_of(work) == [VISION_MODEL]
    assert (approved_steps(site.work()), approved_settings(site.work()), to_add(site.work())) == ({}, {}, ())
