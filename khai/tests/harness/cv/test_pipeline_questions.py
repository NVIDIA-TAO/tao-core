# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the user is asked for a master skill (``khai.harness.cv.pipelines.questions``): the step cards say it,
and the front matter has the rest."""

import pytest
import yaml
from pipeline_support import CARDS, LOOP, LOOP_MASTER, MASTER, PIPELINE, READ, SCORE, TRAIN, WORKFLOW

from khai.core.errors import ValidationError
from khai.core.workflow.cards import parse_cards
from khai.core.workflow.files import parse_workflow
from khai.core.workflow.masters import parse_master
from khai.harness.cv.pipelines.questions import questions_of

FILE, FOLDER = {"required": True, "format": "file"}, {"required": True, "format": "folder"}
EPOCHS = {"required": True, "type": "integer", "min": 1, "max": 20, "default": 1}
DERIVED = {
    "data.signs": FOLDER,
    "data.train_list": FILE,
    "start_model": {"required": False, "format": "signs.model"},
    "epochs": EPOCHS,
    "data.check_list": FILE,
    "data.truth": FILE,
}


def asked(asks=None, workflow=WORKFLOW, steps=None, given=(), **cards):
    """The questions of a pipeline. ``asks``: YAML of that section. ``cards``: other step cards."""
    texts = {**CARDS, **{name.replace("_", "-"): text for name, text in cards.items()}}
    head = {"apiVersion": "khai.skill/v1", "version": "1.0.0"}
    every = {
        name: parse_cards({**head, "name": name, **yaml.safe_load(text)}, name)[0]
        for name, text in texts.items()
    }
    meta = {"name": PIPELINE, "description": "Read signs."}
    meta |= {"asks": yaml.safe_load(asks)} if asks else {}
    meta |= {"steps": steps} if steps else {}
    master = parse_master(meta, workflow is not None)
    file = parse_workflow(yaml.safe_load(workflow)) if workflow else None
    return questions_of(master, file, every, given)


def problems(**options):
    with pytest.raises(ValidationError) as refused:
        asked(**options)
    assert refused.value.code == "invalid_master_skill"
    return list(refused.value.detail["problems"])


# ---- from the step cards -----------------------------------------------------------------------------------
def test_nobody_has_to_write_the_questions_down():
    assert asked() == DERIVED


def test_the_text_of_a_question_is_that_of_the_step_card():
    train = CARDS[TRAIN].replace("max: 20,", "max: 20, description: how often it sees each sign,")
    assert asked(sign_train=train)["epochs"]["description"] == "how often it sees each sign"


def test_a_step_card_can_read_a_value_itself():
    train = CARDS[TRAIN].replace("default: 1}", 'default: "${plan.epochs}"}')
    without = WORKFLOW.replace('    with: {epochs: "${plan.epochs}"}\n', "")
    found = asked(workflow=without, sign_train=train)
    assert found["epochs"] == {"required": True, "type": "integer", "min": 1, "max": 20}


def test_without_a_file_the_step_cards_say_everything():
    train = CARDS[TRAIN].replace("default: 1}", 'default: "${plan.epochs}"}')
    found = asked(workflow=None, steps=[TRAIN], sign_train=train)
    assert found == {"epochs": {"required": True, "type": "integer", "min": 1, "max": 20}}


def test_the_number_of_rounds_is_a_question_of_the_loop():
    found = asked(workflow=LOOP)
    assert found["rounds"]["type"] == "integer"
    assert found["rounds"]["min"] == 1
    assert "start_model" not in found


def test_a_value_that_two_steps_take_in_the_same_way_is_asked_once():
    """One of them cannot do without it, so the user has to give it."""
    file = WORKFLOW.replace('model: "${steps.train.outputs.model}"', 'model: "${plan.start_model}"')
    assert asked(workflow=file)["start_model"] == {"required": True, "format": "signs.model"}


def test_the_name_of_a_file_of_the_user_is_no_question_of_its_own():
    noted = CARDS[TRAIN].replace("params: {", "params: {note: {type: string}, ")
    file = WORKFLOW.replace('"${plan.epochs}"}', '"${plan.epochs}", note: "${plan.data.train_list.name}"}')
    assert asked(workflow=file, sign_train=noted) == DERIVED


def test_what_khai_gives_itself_is_no_question():
    found = asked(given=("data", "start_model"))
    assert list(found) == ["epochs"]
    assert asked(given=("data.truth",)).keys() == DERIVED.keys() - {"data.truth"}


# ---- from the front matter ---------------------------------------------------------------------------------
def test_the_front_matter_adds_questions_and_has_the_last_word():
    asks = "{epochs: {type: integer, max: 10, default: 2}, colour: {type: string, required: false}}"
    found = asked(asks=asks)
    assert found["epochs"] == {"required": True, "type": "integer", "max": 10, "default": 2}
    assert found["colour"] == {"required": False, "type": "string"}
    assert {**found, "epochs": EPOCHS}.items() >= DERIVED.items()
    assert list(found)[:2] == ["epochs", "colour"]


def test_a_question_without_a_text_has_that_of_the_step_card():
    train = CARDS[TRAIN].replace("max: 20,", "max: 20, description: of the card,")
    asks = "{epochs: {type: integer, default: 2%s}}"
    assert asked(asks=asks % "", sign_train=train)["epochs"]["description"] == "of the card"
    own = asked(asks=asks % ", description: its own", sign_train=train)
    assert own["epochs"]["description"] == "its own"


@pytest.mark.parametrize("master, workflow", [(MASTER, WORKFLOW), (LOOP_MASTER, LOOP)])
def test_a_front_matter_with_every_question_needs_nothing_from_the_cards(master, workflow):
    asks = yaml.safe_load(master)["asks"]
    names = [f"{name}.{one}" for name in ("data",) for one in asks[name]] + [*(asks.keys() - {"data"})]
    assert set(asked(asks=yaml.safe_dump(asks), workflow=workflow)) == set(names)


# ---- what nobody can tell ----------------------------------------------------------------------------------
def test_two_steps_that_take_something_else_need_a_line_in_the_front_matter():
    score = CARDS[SCORE].replace("inputs: {", "params: {strict: {type: integer, max: 3}}\ninputs: {")
    file = WORKFLOW.replace(
        "    uses: sign-score\n", '    uses: sign-score\n    with: {strict: "${plan.epochs}"}\n'
    )
    [problem] = problems(workflow=file, sign_score=score)
    assert problem == (
        "workflow.yaml: train.with.epochs and workflow.yaml: score.with.strict do not take the same for"
        " ${plan.epochs}. Write under asks in the SKILL.md what the user is asked: epochs: {type: …}, or a"
        " format"
    )
    found = asked(workflow=file, sign_score=score, asks="{epochs: {type: integer, max: 3}}")
    assert found["epochs"] == {"required": True, "type": "integer", "max": 3}


def test_a_value_inside_a_text_needs_a_line_in_the_front_matter():
    read = CARDS[READ].replace(
        '"--out=${step.outputs}"', '"--out=${step.outputs}", "--like=${plan.data.like}"'
    )
    [problem] = problems(sign_read=read)
    assert problem == (
        "the step card sign-read reads ${plan.data.like}, but no step card says what that is. Write the"
        " question under asks in the SKILL.md: data: {like: {type: …}, or a format}"
    )
    assert asked(sign_read=read, asks="{data: {like: string}}")["data.like"]["type"] == "string"
