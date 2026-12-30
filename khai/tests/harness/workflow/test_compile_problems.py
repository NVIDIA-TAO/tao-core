# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the compile step says about a wrong workflow file: every problem at once, each with what to change."""

from dataclasses import replace

import pytest
from compile_support import (
    _HEAD,
    OFFER,
    PLAN,
    ToyKit,
    compiled,
    inner,
    plan_values,
    problems,
    workflow,
)

from khai.core.errors import ValidationError
from khai.core.workflow.cards import parse_cards
from khai.core.workflow.names import StepType
from khai.harness.workflow.compile import OwnSettings
from khai.harness.workflow.documents import read_yaml


def loop_of(document):
    """The lines under ``loop:``."""
    return next(step["loop"] for step in document["steps"] if "loop" in step)


def changed(id, part, **lines):
    """The right file with some lines of one step changed; None takes a line out."""
    document = workflow()
    step = inner(document, id)
    step[part] = {name: value for name, value in {**step.get(part, {}), **lines}.items() if value is not None}
    return document


def with_step(**step):
    """The right file with one more step before the loop."""
    document = workflow()
    document["steps"].insert(-1, step)
    return document


# ---- all at once


def test_every_problem_is_listed_in_words_that_say_what_to_change():
    document = workflow()
    del inner(document, "find")["inputs"]["used"]
    inner(document, "train")["with"]["epochs"] = 3
    inner(document, "evaluate")["inputs"]["data"] = "${steps.test_set.outputs.data}"
    with pytest.raises(ValidationError) as refused:
        compiled(document)
    assert refused.value.message == (
        "3 problems found. Nothing was started.\n"
        '1. rounds.find: input "used" is missing. Inside a loop it must be connected.'
        " Add this line:  used: ${vars.rows}\n"
        "2. rounds.train: epochs is 3, but the approved plan says 1. Use ${plan.epochs}\n"
        "3. rounds.evaluate: the test set may not enter this step"
    )


def test_a_wrong_form_is_told_before_anything_else():
    document = workflow()
    document["steps"][0]["usess"] = "toy-data/take"
    with pytest.raises(ValidationError, match='train_set: there is no field "usess" here'):
        compiled(document)


# ---- steps and inputs

ONE_LINE = {
    "a card that nobody has": (
        with_step(id="more", uses="toy-paint"),
        "more: there is no step card toy-paint. The plan allows toy-data/take, toy-data/compare",
    ),
    "a skill with several steps": (
        with_step(id="more", uses="toy-data"),
        "more: there is no step card toy-data. The cards of toy-data are toy-data/take and toy-data/compare",
    ),
    "an input that the card does not have": (
        changed("baseline", "inputs", labels="${steps.train_set.outputs.data}"),
        'baseline: toy-score takes no input "labels". It takes model and data',
    ),
    "a missing input that several values fit": (
        changed("baseline", "inputs", data=None),
        'baseline: input "data" is missing.',
    ),
    "a missing input that one value fits": (
        changed("target", "inputs", score=None),
        'target: input "score" is missing. Add this line:  score: ${steps.baseline.outputs.score}',
    ),
    "an input that KHAI connects": (
        changed("find", "inputs", held_out="${steps.test_set.outputs.data}"),
        'rounds.find: KHAI itself connects the input "held_out". Leave the line out',
    ),
    "another format": (
        changed("evaluate", "inputs", model="${steps.collect.outputs.rows}"),
        "rounds.evaluate.model: takes toy.model, but ${steps.collect.outputs.rows} is toy.rows",
    ),
    "a part of a value whose format nobody knows": (
        changed("evaluate", "inputs", model="${vars.best.values.model}"),
        "rounds.evaluate.model: takes toy.model, but ${vars.best.values.model} is a value of no known format",
    ),
    "a field that a format does not have": (
        changed("evaluate", "inputs", model="${vars.best.modell}"),
        "rounds.evaluate.model: ${vars.best.modell}: toy.score has no field modell. It has model and values",
    ),
    "a field of a value that has none": (
        changed("evaluate", "inputs", model="${vars.rows.model}"),
        "${vars.rows.model}: toy.rows has no field model. It has no fields that a file can read",
    ),
    "a step that is not there": (
        changed("baseline", "inputs", data="${steps.trainset.outputs.data}"),
        "baseline.data: ${steps.trainset.outputs.data}: the file has no step trainset",
    ),
    "a later step": (
        changed("compare", "inputs", other="${steps.baseline.outputs.score}"),
        "${steps.baseline.outputs.score}: baseline comes later in the file, so it has no result yet",
    ),
    "its own result": (
        changed("train", "inputs", rows="${steps.train.outputs.model}"),
        "${steps.train.outputs.model}: a step cannot read its own result",
    ),
    "an output that is not there": (
        changed("compare", "inputs", one="${steps.train_set.outputs.dataset}"),
        "${steps.train_set.outputs.dataset}: train_set has no output dataset. It has data",
    ),
    "an output without the word outputs": (
        changed("compare", "inputs", one="${steps.train_set.data}"),
        "${steps.train_set.data}: an output is written as ${steps.train_set.outputs.<name>}",
    ),
    "the loop as if it were a step": (
        changed("best_on_test", "inputs", model="${steps.rounds.outputs.best}"),
        "${steps.rounds.outputs.best}: rounds is the loop. Read the values it carries: ${vars.<name>}",
    ),
    "a step of the loop from outside": (
        changed("best_on_test", "inputs", model="${steps.train.outputs.model}"),
        "${steps.train.outputs.model}: train is a step of the loop. Only a value under vars brings its",
    ),
    # ---- the plan, earlier gears, the round
    "a value that the plan does not have": (
        changed("baseline", "inputs", model="${plan.start_modell}"),
        "baseline.model: ${plan.start_modell}: the approved plan has no value start_modell. It has model,",
    ),
    "a value that a group of the plan does not have": (
        changed("baseline", "inputs", model="${plan.data.tran}"),
        "baseline.model: ${plan.data.tran}: the approved plan has no value data.tran. It has data.train and"
        " data.test",
    ),
    "a value of the plan of another kind": (
        changed("baseline", "inputs", model="${plan.data.train}"),
        "baseline.model: takes toy.model, but ${plan.data.train} is folder",
    ),
    "a value of the plan that is no file": (
        changed("baseline", "inputs", model="${plan.words}"),
        "baseline.model: takes toy.model, but ${plan.words} is a value of no known format",
    ),
    "an earlier gear in the first one": (
        changed("baseline", "inputs", model="${gears.data.best.model}"),
        "${gears.data.best.model}: this file cannot read a gear data. No gear has run before it",
    ),
    "the round outside the loop": (
        changed("baseline", "inputs", data="${loop.round}"),
        "${loop.round}: only a step of the loop has a round",
    ),
    "something else of the loop": (
        changed("collect", "inputs", found="${loop.rounds}"),
        "${loop.rounds}: of the loop, a step can read only ${loop.round}",
    ),
    "a value of the loop before it has run": (
        changed("baseline", "inputs", model="${vars.best.model}"),
        "baseline.model: ${vars.best.model}: the loop has not run yet at this place",
    ),
    "a value that the loop does not carry": (
        changed("find", "inputs", used="${vars.used}"),
        "rounds.find.used: ${vars.used}: the loop carries no used. It carries best and rows",
    ),
    # ---- settings
    "a setting that is not there": (
        changed("find", "with", widht=3),
        'rounds.find: toy-find has no setting "widht". It has method, max_rows, width and depth',
    ),
    "a setting that KHAI fills in": (
        changed("keep", "with", strict=False),
        'rounds.keep: KHAI itself sets "strict". Leave the line out',
    ),
    "another value than the default": (
        changed("find", "with", width=30),
        "rounds.find: width is 30, but the plan was approved with 25. Leave the line out",
    ),
    "another method than the approved one": (
        changed("find", "with", method="far"),
        "rounds.find: method is far, but the approved plan says near. Use ${plan.methods.find}",
    ),
    "a value for a setting that the plan leaves empty": (
        changed("find", "with", max_rows=500),
        "rounds.find: max_rows is 500, but the approved plan does not set it. Leave the line out, or ask",
    ),
    "a setting that the file has to choose": (
        changed("train_set", "with", role=None),
        'train_set: the setting "role" is missing. It is one of train and test',
    ),
    "a choice that is none": (
        changed("train_set", "with", role="tests"),
        "train_set.role: must be one of train, test, not tests",
    ),
    "a step that chooses what the plan says": (
        changed("train", "with", epochs="${steps.advice.outputs.max_rows}"),
        "rounds.train.epochs: the approved plan says 1, so no step can choose it. Leave the line out",
    ),
    "a step that chooses a setting of the method": (
        changed("find", "with", width="${steps.advice.outputs.max_rows}"),
        "rounds.find.width: only the approved plan can change this setting. Leave the line out",
    ),
    "a setting made of a reference and text": (
        changed("find", "with", max_rows="${steps.advice.outputs.max_rows}0"),
        "rounds.find.max_rows: must be a plain value, or one reference and nothing else",
    ),
    "a setting of another type": (
        changed("find", "with", max_rows="${steps.advice.outputs.note}"),
        "rounds.find.max_rows: takes integer, but ${steps.advice.outputs.note} is string",
    ),
    "a plan value in a setting that is not there": (
        changed("train", "with", epochs="${plan.epoch}"),
        "rounds.train.epochs: ${plan.epoch}: the approved plan has no value epoch.",
    ),
    "a setting that can change the result": (
        changed("train", "with", runtime={"batch_size": 8}),
        "rounds.train: batch_size can change the result, so it must be in the approved plan. The runtime",
    ),
    "a runtime setting that a step gives": (
        changed("train", "with", runtime={"loaders": "${steps.advice.outputs.max_rows}"}),
        "rounds.train.loaders: must be a plain value",
    ),
    "runtime settings that are no list of settings": (
        changed("train", "with", runtime=4),
        "rounds.train.runtime: must be a mapping of settings",
    ),
    "runtime settings of a step that has none": (
        changed("baseline", "with", runtime={"loaders": 4}),
        "baseline: toy-score has no runtime settings. Leave the line out",
    ),
}


@pytest.mark.parametrize(("document", "text"), ONE_LINE.values(), ids=ONE_LINE.keys())
def test_one_wrong_line_is_one_problem(document, text):
    found = problems(document)
    assert len(found) == 1, found
    assert text in found[0]


@pytest.mark.parametrize(
    ("name", "names"),
    [
        ("data.val.imags", "data.val.images and data.val.rows"),
        ("data.val.images.first", "data.val.images and data.val.rows"),
        ("data.tran.images", "data.train and data.val"),
        ("files.data.train", "data and rounds"),
    ],
)
def test_a_wrong_name_of_the_plan_gets_the_names_of_the_group_that_it_is_in(name, names):
    values = {"data": {"train": "/data/train", "val": {"images": "/data/val", "rows": 3}}, "rounds": 2}
    document = changed("baseline", "inputs", model=f"${{plan.{name}}}")
    found = [text for text in problems(document, values=values) if text.startswith("baseline.model: ")]
    assert found == [
        f"baseline.model: ${{plan.{name}}}: the approved plan has no value {name}. It has {names}"
    ]


# ---- the loop


def test_the_number_of_rounds_is_the_approved_one():
    document = workflow()
    loop_of(document)["max_rounds"] = 5
    assert problems(document) == ["rounds.max_rounds: is 5, but the approved plan says 2. Use ${plan.rounds}"]
    loop_of(document)["max_rounds"] = 2
    assert compiled(document).workflow.loop.max_rounds == 2


@pytest.mark.parametrize(
    ("name", "value", "text"),
    [
        ("max_rounds", "${steps.baseline.outputs.value}", "must be a whole number, or a value of the plan"),
        ("max_rounds", "${plan.words}", "must be a whole number, not some text"),
        ("at_once", 0, "must be at least 1, not 0"),
        ("at_once", 65, "must be at most 64, not 65"),
        ("allow_failed", "${plan.failed}", "the approved plan has no value failed"),
    ],
)
def test_a_number_of_the_loop_has_to_make_sense(name, value, text):
    document = workflow()
    loop_of(document)[name] = value
    (found,) = problems(document)
    assert found.startswith(f"rounds.{name}: ")
    assert text in found


def test_a_gear_without_rounds_has_no_loop():
    assert problems(workflow(), rounds=None) == [
        "rounds: the approved plan has no rounds for this gear, so there can be no loop"
    ]


@pytest.mark.parametrize(
    ("start", "following", "text"),
    [
        (
            None,
            "${steps.baseline.outputs.score}",
            "rounds.vars.best.next: ${steps.baseline.outputs.score} is no result of a step of the loop",
        ),
        (
            "${plan.start_model}",
            "${steps.keep.outputs.best}",
            "rounds.vars.best.start: ${plan.start_model} is no result of a step before the loop, or of",
        ),
        (
            "${steps.train_set.outputs.data}",
            "${steps.keep.outputs.best}",
            "rounds.vars.best: starts as toy.data, but goes on as toy.score",
        ),
        (
            "${steps.keep.outputs.best}",
            "${steps.keep.outputs.best}",
            "rounds.vars.best.start: ${steps.keep.outputs.best}: keep is a step of the loop.",
        ),
    ],
    ids=["next from outside", "a start of the plan", "two formats", "a start from inside"],
)
def test_a_value_of_the_loop_goes_from_round_to_round_in_one_format(start, following, text):
    document = workflow()
    loop_of(document)["vars"]["best"] = {"start": start, "next": following}
    assert text in problems(document)[0]


# ---- the last lines


@pytest.mark.parametrize(
    ("value", "text"),
    [
        ("${steps.best_on_test.outputs.score}", "nothing outside final can read a score of the test set"),
        ("${plan.start_model}", "only the result of a step can be handed on"),
        ("${steps.keep.outputs.best}", "keep is a step of the loop"),
    ],
)
def test_only_results_outside_the_loop_and_the_test_set_are_handed_on(value, text):
    document = workflow()
    document["deliver"]["best"] = value
    (found,) = problems(document)
    assert found.startswith("deliver.best: ")
    assert text in found


def test_the_file_belongs_to_one_gear_of_one_plan():
    document = workflow()
    document["metadata"].update(plan="plan-2", gear="hpo")
    assert problems(document) == [
        "metadata: plan is plan-2, but this file is for plan-1",
        "metadata: gear is hpo, but this file is for data",
    ]


# ---- what the plan and the site do not have


def test_the_plan_says_which_skills_a_file_may_use():
    found = problems(workflow(), skills=frozenset({"toy-data", "toy-score", "toy-best", "toy-find"}))
    assert found[0] == (
        "rounds.advice: the approved plan does not allow toy-advice. It allows toy-data/take,"
        " toy-data/compare, toy-score, toy-find, toy-best/check and toy-best/keep"
    )
    # what the missing cards would give is no problem of its own
    assert len(found) == 3


def test_a_plan_without_a_value_that_a_card_needs():
    values = plan_values()
    del values["target"]
    assert problems(workflow(), values=values) == [
        "target: toy-best/check needs ${plan.target}, but the approved plan has no such value",
        "rounds.keep: toy-best/keep needs ${plan.target}, but the approved plan has no such value",
    ]


TRY = """
name: toy-try-out
description: Try a model.
task:
  type: docker
  image: tools
  command: [try, "${inputs.model}", LINE, "--rounds=${plan.rounds}", "${with.words}"]
  env: {WORDS: "${plan.words}"}
inputs: {model: {format: toy.model}}
params: {words: {type: string, default: "${plan.words}"}}
outputs: {report: {type: json, path: report.json}}
"""


def reading(line, card=TRY):
    """A file with a step whose command reads ``line`` of the plan, and what the compile step needs for it."""
    [own] = parse_cards(read_yaml(_HEAD + card.replace("LINE", f'"{line}"'), "skill.yaml"), "toy-try-out")
    document = with_step(id="try", uses=own.uses, inputs={"model": "${plan.start_model}"})
    return document, {
        "offer": replace(OFFER, cards={**OFFER.cards, own.uses: own}),
        "skills": PLAN.skills | {own.skill},
        "values": plan_values(names=["a", "b"]),
    }


@pytest.mark.parametrize(
    "line, value",
    [("${plan.epochs}", 1), ("--epochs=${plan.epochs}", "--epochs=1"), ("${plan.words}", "some text")],
)
def test_a_command_can_read_a_plain_value_of_the_plan(line, value):
    document, options = reading(line)
    lock = compiled(document, **options).document
    assert inner(lock, "try")["task"]["command"][2] == value


A_FILE, A_LIST = "a file or a folder", "which is no text and no number"


@pytest.mark.parametrize(
    "line, what",
    [
        ("${plan.start_model}", f"{A_FILE} (toy.model)"),
        ("${plan.start_model.uri}", f"{A_FILE} (toy.model)"),
        ("${plan.data.train}", f"{A_FILE} (folder)"),
        ("${plan.data}", A_LIST),
        ("${plan.names}", A_LIST),
    ],
)
def test_a_command_gets_a_file_or_a_list_only_as_an_input(line, what):
    """The container has only the files of the inputs, and a path of this machine means nothing there."""
    for written in (line, f"--read={line}"):
        document, options = reading(written)
        assert problems(document, **options) == [
            f"try: the command of toy-try-out reads {line}, {what}. Its card has to take it as an input"
        ]


def test_neither_the_environment_nor_a_setting_can_be_a_file():
    card = TRY.replace('default: "${plan.words}"', 'default: "${plan.data.test}"')
    card = card.replace('WORDS: "${plan.words}"', 'WORDS: "${plan.data.train}"')
    document, options = reading("${plan.epochs}", card)
    assert problems(document, **options) == [
        f"try: the command of toy-try-out reads {one}, {A_FILE} (folder). Its card has to take it as an input"
        for one in ("${plan.data.train}", "${plan.data.test}")
    ]


def test_an_input_that_is_empty_in_the_plan():
    found = problems(workflow(), values=plan_values(start_model=None))
    assert found[0] == (
        "baseline.model: ${plan.start_model} is empty in the approved plan, but the step needs it"
    )


def test_a_value_of_the_plan_that_breaks_the_rule_of_a_card():
    found = problems(workflow(), values=plan_values(epochs=101))
    assert found == [
        "rounds.train: the approved plan does not fit toy-train/train: epochs must be at most 100, not 101"
    ]


def test_an_approved_setting_that_a_card_does_not_have():
    found = problems(workflow(), settings={"toy-find": {"speed": 3}})
    assert found == ["rounds.find: the approved plan sets speed, which toy-find does not have"]


def test_no_step_replaces_a_value_that_the_user_approved():
    found = problems(workflow(), settings={"toy-find": {"max_rows": 400}})
    assert found == [
        "rounds.find.max_rows: the approved plan says 400, so no step can choose it. Leave the line out"
    ]
    found = problems(workflow(), settings={"toy-find": {"max_rows": None}})
    assert found == [
        "rounds.find.max_rows: the approved plan leaves it empty, so no step can choose it."
        " Leave the line out"
    ]


@pytest.mark.parametrize(
    ("lacks", "text"),
    [
        (
            {"images": {"tools": "x"}},
            "baseline: the master skill names no image gpu_tools. It has tools. Leave the step out",
        ),
        (
            {"code_problem": lambda skill, name: f"no {name}" if name == "toy.keep" else None},
            "rounds.keep: no toy.keep. Leave the step out",
        ),
        (
            {"runs": frozenset({StepType.DOCKER, StepType.CODE})},
            "rounds.advice: this site cannot run agent steps. Leave the step out",
        ),
        (
            {"sandboxes": frozenset({"gpu"})},
            "rounds.advice: this site has no gateway sandbox for the scripts of its agent. Leave the step"
            " out",
        ),
    ],
)
def test_the_site_lacks_something(lacks, text):
    assert text in problems(workflow(), offer=replace(OFFER, **lacks))


def test_what_counts_when_a_step_fails_must_fit_its_card():
    """The values may come from the plan, so they are known only now."""
    advice = OFFER.cards["toy-advice"]

    def used(**use):
        on_error = {"use": {"max_rows": None, "note": "none", **use}}
        card = replace(advice, body={**advice.body, "on_error": on_error})
        return replace(OFFER, cards={**OFFER.cards, "toy-advice": card})

    place = "rounds.advice: on_error of the card toy-advice: "
    assert problems(workflow(), offer=used(max_rows=0)) == [f"{place}max_rows must be at least 1, not 0"]
    assert problems(workflow(), offer=used(note="${plan.rounds}")) == [f"{place}note must be text, not 2"]
    steps = compiled(workflow(), offer=used(max_rows="${plan.rounds}", note="${plan.words}")).workflow
    [advice] = [step for step in steps.every_step if step.id == "advice"]
    assert advice.on_error == {"use": {"max_rows": 2, "note": "some text"}}


def test_the_site_lacks_a_server():
    document = with_step(id="draw", uses="toy-draw", inputs={"score": "${steps.baseline.outputs.score}"})
    assert compiled(document).workflow.steps[-2].requirements["network"] == ["painter"]
    assert problems(document, offer=replace(OFFER, servers=frozenset())) == [
        "draw: this site has no server painter. Leave the step out"
    ]


def test_a_card_that_runs_only_after_another_one():
    document = workflow()
    document["steps"] = [step for step in document["steps"] if step["id"] != "compare"]
    assert problems(document) == ["rounds.find: a step that uses toy-data/compare must come before it"]


def test_a_gear_that_hands_on_something_else():
    document = changed("train", "inputs", model="${gears.data.best.model}")
    assert problems(document, gears={"hpo": {"best": "toy.score"}}) == [
        "rounds.train.model: ${gears.data.best.model}: this file cannot read a gear data. It can read hpo"
    ]
    assert problems(document, gears={"data": {"rows": "toy.rows"}}) == [
        "rounds.train.model: ${gears.data.best.model}: the gear data hands on rows, and nothing else"
    ]


def test_a_kit_that_forgets_a_value_is_told():
    class Forgetful(ToyKit):
        def finish(self, draft, approved):
            return []

    assert problems(workflow(), kit=Forgetful()) == ['rounds.keep: KHAI has no value for "strict"']


def test_a_kit_may_not_know_a_format():
    class Unsure(ToyKit):
        def fields(self, kind):
            return None

        def settings(self, card, approved):
            return OwnSettings(super().settings(card, approved).rules)

    # ``model`` of a score can be anything now, so it does not fit the input that wants a model
    found = problems(workflow(), kit=Unsure())
    assert found == [
        "best_on_test.model: takes toy.model, but ${vars.best.model} is a value of no known format"
    ]
