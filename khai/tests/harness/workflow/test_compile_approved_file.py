# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A workflow file that the user has approved as it is (``Approved.file``): the supervisor's file has to be
the same one, and what it says counts, also where a step card has another default."""

from copy import deepcopy
from dataclasses import replace

import pytest
from compile_support import _HEAD, OFFER, PLAN, compiled, inner, plan_values, problems
from workflow_support import RTX, worker

from khai.core.errors import ValidationError
from khai.core.workflow.cards import parse_cards
from khai.core.workflow.files import parse_workflow
from khai.harness.workflow.compile import OwnSettings, compile_workflow, settings_problems
from khai.harness.workflow.documents import read_yaml

CARD = """
name: toy-fit
description: Fit a model to two lists.
steps:
  fit:
    task:
      type: docker
      image: tools
      command:
        [fit, "${inputs.model}", "${inputs.train}", "${inputs.check}", "${with.epochs}", "${with.speed}",
        "${with.note}"]
    requirements: {gpu: plan}
    inputs: {train: {format: file}, check: {format: file}, model: {format: toy.model, required: false}}
    params:
      epochs: {type: integer, min: 1, max: 50, default: 5}
      speed: {type: number, default: 0.5}
      note: {type: string, required: false}
    outputs: {model: {format: toy.model, path: model.bin}, good: {type: boolean, path: good.json}}
    stop_if: [{value: "${outputs.good}", equals: true, reason: good_enough}]
  score:
    task: {type: docker, image: tools, command: [score, "${inputs.model}", "${inputs.check}"]}
    inputs: {model: {format: toy.model}, check: {format: file}}
    outputs: {score: {type: number, path: score.json}}
"""
FILE = """
apiVersion: khai.workflow/v1
kind: Workflow
metadata: {name: fit, plan: plan-1, gear: toy-pipeline, skill: toy-pipeline}
steps:
  - id: first
    uses: toy-fit/fit
    inputs: {train: "${plan.data.train}", check: "${plan.data.check}"}
    with: {epochs: "${plan.epochs}", note: from the file}
  - id: score
    uses: toy-fit/score
    inputs: {model: "${steps.first.outputs.model}", check: "${plan.data.check}"}
deliver:
  model: ${steps.first.outputs.model}
  score: ${steps.score.outputs.score}
"""
LOOP = """
apiVersion: khai.workflow/v1
kind: Workflow
metadata: {name: fit, plan: plan-1, gear: toy-pipeline}
steps:
  - id: rounds
    loop:
      max_rounds: 3
      vars: {model: {start: null, next: "${steps.fit.outputs.model}"}}
      steps:
        - id: fit
          uses: toy-fit/fit
          inputs: {train: "${plan.data.train}", check: "${plan.data.check}", model: "${vars.model}"}
deliver: {model: "${vars.model}"}
"""


def stored(name):
    return {"uri": f"file:///store/{name}", "sha256": "b" * 64, "schema": "file", "name": name}


class NoKit:
    """A field of work that adds nothing to a file."""

    def settings(self, card, approved):
        return OwnSettings()

    def fields(self, kind):
        return None

    def finish(self, draft, approved):
        return []

    def settings_problem(self, card, settings):
        return None


SITE = replace(
    OFFER,
    cards={card.uses: card for card in parse_cards(read_yaml(_HEAD + CARD, "skill.yaml"), "toy-fit")},
    workers=(worker("w1", RTX, RTX),),
)
VALUES = {"data": {"train": stored("train.txt"), "check": stored("check.txt")}, "epochs": 9, "more": 4}
KINDS = {"data.train": "file", "data.check": "file"}


def the_file(text=FILE):
    return read_yaml(text, "workflow.yaml")


def allowed(text=FILE, **changes):
    """A plan that was approved with the whole file."""
    file = parse_workflow(the_file(text))
    plan = replace(PLAN, gear="toy-pipeline", values=VALUES, kinds=KINDS, rounds=None, file=file)
    return replace(plan, skills=frozenset({"toy-fit"}), **changes)


def lock(document=None, *, text=FILE, offer=SITE, **changes):
    document = the_file(text) if document is None else document
    return compile_workflow(document, allowed(text, **changes), offer, NoKit()).document


def said(document=None, **options):
    """What is wrong with the supervisor's file, and the sentence above the list."""
    with pytest.raises(ValidationError) as refused:
        lock(document, **options)
    assert refused.value.code == "invalid_workflow_file"
    return list(refused.value.detail["problems"]), refused.value.message.splitlines()[0]


def step(document, id):
    return inner(document, id)


# ---- the approved file itself
def test_what_an_approved_file_says_counts_more_than_the_defaults_of_the_cards():
    first, _ = lock()["steps"]
    assert first["with"] == {"epochs": 9, "speed": 0.5, "note": "from the file"}
    assert first["inputs"]["train"] == stored("train.txt")
    assert first["requirements"]["gpu"] == 2


def test_without_an_approved_file_the_supervisor_cannot_change_a_default():
    found, _ = said(the_file(), file=None)
    assert found == [
        "first: epochs is 9, but the plan was approved with 5. Leave the line out",
        "first: note is from the file, but the approved plan does not set it. Leave the line out, or ask the"
        " user to change the plan",
    ]


def test_an_approved_value_still_has_to_fit_its_rule():
    found, _ = said(values={**VALUES, "epochs": 99})
    assert found == ["first.epochs: must be at most 50, not 99"]


def test_an_empty_value_of_the_plan_leaves_the_default_of_the_card():
    assert lock(values={**VALUES, "epochs": None})["steps"][0]["with"]["epochs"] == 5


@pytest.mark.parametrize("rounds, expected", [(3, 3), ("${plan.more}", 4)])
def test_an_approved_file_says_itself_how_many_rounds_its_loop_has(rounds, expected):
    text = LOOP.replace("max_rounds: 3", f"max_rounds: {rounds}")
    assert lock(text=text)["steps"][0]["loop"]["max_rounds"] == expected


def test_the_rounds_of_an_approved_file_need_a_value_that_the_plan_has():
    found, _ = said(text=LOOP.replace("max_rounds: 3", "max_rounds: ${plan.rounds}"))
    assert found == [
        "rounds.max_rounds: ${plan.rounds}: the approved plan has no value rounds. It has data, epochs and"
        " more"
    ]


# ---- another file than the approved one
def test_the_lines_under_metadata_are_the_supervisors():
    document = the_file()
    document["metadata"] = {"name": "another name", "plan": "plan-1", "gear": "toy-pipeline"}
    assert lock(document)["metadata"]["name"] == "another name"


def test_inputs_that_have_changed_places_are_noticed():
    """Both are files, so nothing else would notice it."""
    document = the_file()
    step(document, "first")["inputs"] = {"train": "${plan.data.check}", "check": "${plan.data.train}"}
    found, above = said(document)
    assert found == [
        "first.inputs.train is ${plan.data.check}, but the user has approved ${plan.data.train}",
        "first.inputs.check is ${plan.data.train}, but the user has approved ${plan.data.check}",
    ]
    assert above == (
        "The user has approved the file of toy-pipeline as it is, and this one is different. Take it as it"
        " is, and change only the lines under metadata. Nothing was started."
    )


def test_every_line_that_was_changed_added_or_left_out_is_named():
    document = the_file()
    first, score = step(document, "first"), step(document, "score")
    first["with"] = {"epochs": 9, "speed": 2}
    first["uses"] = "toy-fit/score"
    del score["inputs"]["check"]
    document["deliver"] = {"model": "${steps.first.outputs.model}", "more": "${steps.score.outputs.score}"}
    found, _ = said(document)
    assert found == [
        "first.uses is toy-fit/score, but the user has approved toy-fit/fit",
        "first.with.epochs is 9, but the user has approved ${plan.epochs}",
        "first.with.note is missing. The user has approved from the file",
        "score.inputs.check is missing. The user has approved ${plan.data.check}",
        "deliver.score is missing. The user has approved ${steps.score.outputs.score}",
        "first.with.speed is 2, but the approved file has no such line",
        "deliver.more is ${steps.score.outputs.score}, but the approved file has no such line",
    ]


def test_the_steps_and_their_order_are_the_approved_ones():
    document = the_file()
    document["steps"].pop()
    assert said(document)[0] == ["the steps are first, but the user has approved first, score"]
    document = the_file()
    document["final"] = [document["steps"].pop()]
    assert said(document)[0] == ["the steps are first, final.score, but the user has approved first, score"]


def test_the_loop_of_an_approved_file_is_compared_too():
    document = the_file(LOOP)
    loop = document["steps"][0]["loop"]
    loop.update({"max_rounds": 5, "at_once": 2, "allow_failed": 1})
    loop["vars"]["model"]["start"] = "${gears.data.model}"
    loop["steps"][0]["with"] = {"speed": 1}
    found, _ = said(document, text=LOOP)
    assert found == [
        "rounds.max_rounds is 5, but the user has approved 3",
        "rounds.at_once is 2, but the user has approved 1",
        "rounds.allow_failed is 1, but the user has approved 0",
        "rounds.vars.model.start is ${gears.data.model}, but the user has approved None",
        "rounds.fit.with.speed is 1, but the approved file has no such line",
    ]


def test_the_final_steps_of_an_approved_file_are_compared_too():
    approved = the_file()
    approved["final"] = [approved["steps"].pop()]
    del approved["deliver"]["score"]
    document = deepcopy(approved)
    document["final"][0]["inputs"]["check"] = "${plan.data.train}"
    file = parse_workflow(approved)
    assert said(document, file=file)[0] == [
        "final.score.inputs.check is ${plan.data.train}, but the user has approved ${plan.data.check}"
    ]
    assert lock(approved, file=file)["final"][0]["id"] == "score"


# ---- settings that the user has agreed to since
def test_a_setting_that_the_user_has_agreed_to_replaces_the_line_of_the_file():
    agreed = {"toy-fit/fit": {"epochs": 3, "speed": 0.1}}
    document = the_file()
    del step(document, "first")["with"]["epochs"]
    assert lock(document, settings=agreed)["steps"][0]["with"] == {
        "epochs": 3,
        "speed": 0.1,
        "note": "from the file",
    }
    step(document, "first")["with"]["epochs"] = 3
    assert lock(document, settings=agreed)["steps"][0]["with"]["epochs"] == 3


def test_a_line_that_says_something_else_than_what_the_user_has_agreed_to_is_refused():
    found, _ = said(the_file(), settings={"toy-fit/fit": {"epochs": 3}})
    assert found == ["first: epochs is 9, but the approved plan says 3. Leave the line out"]


def test_a_setting_of_another_step_card_changes_nothing_here():
    document = the_file()
    del step(document, "first")["with"]["epochs"]
    found, _ = said(document, settings={"toy-fit/score": {"epochs": 3}})
    assert "first.with.epochs is missing. The user has approved ${plan.epochs}" in found


def test_the_user_can_be_asked_for_a_setting_of_a_step_of_the_file():
    plan = allowed()
    assert settings_problems({"toy-fit/fit": {"epochs": 3}}, plan, SITE, NoKit()) == []
    assert settings_problems({"toy-fit/fit": {"epochs": 0}}, plan, SITE, NoKit()) == [
        "toy-fit/fit: epochs must be at least 1, not 0"
    ]


# ---- the site
def test_what_the_site_lacks_is_said_without_the_advice_to_change_the_file():
    found, _ = said(offer=replace(SITE, images={}))
    assert found == [
        f"{name}: the master skill names no image tools. It has nothing" for name in ("first", "score")
    ]


def test_other_plans_still_get_the_advice():
    document = deepcopy(read_yaml(FILE, "workflow.yaml"))
    del document["steps"][0]["with"]
    document["metadata"]["gear"] = "data"
    found = problems(
        document,
        offer=replace(SITE, images={}),
        kit=NoKit(),
        values=plan_values(**VALUES),
        kinds=KINDS,
        skills=frozenset({"toy-fit"}),
    )
    assert found[0] == "first: the master skill names no image tools. It has nothing. Leave the step out"
    assert compiled(document, offer=SITE, kit=NoKit(), values=VALUES, kinds=KINDS, skills={"toy-fit"})
