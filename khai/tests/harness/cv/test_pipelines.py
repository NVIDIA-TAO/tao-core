# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The pipelines of a site (``khai.harness.cv.pipelines.pipeline``): what is wrong with one, what of it the
user has approved, and whether plans can use it here (``khai.harness.cv.pipelines.trial``)."""

from dataclasses import replace

import pytest
from pipeline_support import CARDS, LOOP, LOOP_MASTER, MASTER, PIPELINE, READ, SCORE, TRAIN, WORKFLOW

from khai.core.errors import ValidationError
from khai.harness.cv.pipelines.pipeline import pipeline_in
from khai.harness.cv.pipelines.trial import why_not

GEARS = {"data", "hpo", "model"}  # of the site


def with_line(text, *lines):
    """A step card of ``pipeline_support`` with more lines at its end."""
    return "\n".join([CARDS[text].rstrip(), *lines, ""])


def test_a_site_has_the_pipelines_among_its_skills(signs):
    assert list(signs.pipelines) == [PIPELINE]
    pipeline = signs.pipeline
    assert (pipeline.name, pipeline.problems) == (PIPELINE, ())
    assert list(pipeline.steps) == [TRAIN, READ, SCORE]
    names = {"name": PIPELINE, "plan": "plan-1", "gear": PIPELINE, "skill": PIPELINE}
    assert pipeline.written_for("plan-1")["metadata"] == names
    assert pipeline.file("plan-1").metadata == names
    assert why_not(pipeline, signs.offer) == []


# ---- what is wrong with a pipeline -------------------------------------------------------------------------
def test_a_pipeline_needs_a_workflow_file(signs):
    signs.rewrite(workflow="")
    assert signs.pipeline.problems == ("its workflow.yaml, which connects its steps, is empty",)
    with pytest.raises(ValidationError, match="steps: is missing. Without a workflow.yaml it says"):
        signs.rewrite(workflow=None)


@pytest.mark.parametrize(
    ("workflow", "problem"),
    [
        ("steps: [", "sign-reader/workflow.yaml is not valid YAML"),
        ("- one\n- two\n", "workflow.yaml: the file must be a mapping"),
        (WORKFLOW.replace("    uses: sign-read\n", ""), 'workflow.yaml: read: "uses" is missing'),
        (WORKFLOW.replace("gear: sign-reader", "gear: data"), "workflow.yaml: metadata: gear must be sign-r"),
        (
            WORKFLOW.replace("skill: sign-reader", "skill: data-gear"),
            "workflow.yaml: metadata: skill must be sign",
        ),
    ],
)
def test_a_wrong_workflow_file_is_a_problem_of_the_pipeline_alone(signs, workflow, problem):
    signs.rewrite(workflow=workflow)
    [found] = signs.pipeline.problems
    assert found.startswith(problem)
    assert why_not(signs.pipeline, signs.offer) == [found]
    assert signs.pipeline.fingerprint  # a plan that was approved before asks for it


@pytest.mark.parametrize("name", ["data", "data-2", "hpo", "model-3", "benchmark"])
def test_a_pipeline_cannot_have_the_name_of_a_gear_of_khai(signs, name):
    master = replace(signs.pipeline.master, name=name)
    found = pipeline_in(signs.folder / "own" / PIPELINE, master, signs.cards, GEARS).problems
    assert found[0] == f"KHAI's own plans use the name {name}, so its skill needs another one"


@pytest.mark.parametrize("name", ["model-card", "dataset", "hpo-of-mine", "data-2-3"])
def test_another_name_that_begins_like_one_is_free(signs, name):
    master = replace(signs.pipeline.master, name=name)
    found = pipeline_in(signs.folder / "own" / PIPELINE, master, signs.cards, GEARS).problems
    assert not [text for text in found if "needs another one" in text]


def test_only_khais_own_gears_have_steps_under_final(signs):
    signs.rewrite(
        workflow=WORKFLOW.replace("  - id: score", "final:\n  - id: score").replace(
            "\n  scores: ${steps.score.outputs.scores}", ""
        )
    )
    assert signs.pipeline.problems == (
        "workflow.yaml: only KHAI's own gears have steps under final. Put them under steps",
    )


def test_a_step_without_a_card_is_a_problem(signs):
    """The questions are not talked about: without the card nobody knows what the step takes."""
    signs.rewrite(workflow=WORKFLOW.replace("uses: sign-read", "uses: label"))
    assert signs.pipeline.problems == ("workflow.yaml: read uses label, but this site has no such step card",)


def test_a_pipeline_has_no_images_of_models(signs):
    signs.rewrite(master=MASTER.rstrip() + "\nmodels: {reader: signs}\n")
    [problem] = signs.pipeline.problems
    assert problem.startswith("SKILL.md: models: a pipeline has none.")


CODE = """
description: A rule of KHAI.
task: {type: code, function: deft.collect}
inputs: {found: {format: signs.found}, truth: {format: file}}
outputs: {scores: {type: json}}
"""
JOB = """
description: A Job.
task:
  type: docker
  image: signs
  job: {operation: evaluate, request: {found: "${inputs.found}", truth: "${inputs.truth}"}}
inputs: {found: {format: signs.found}, truth: {format: file}}
outputs: {scores: {type: json, from: result.metrics}}
"""


@pytest.mark.parametrize(
    ("card", "problem"),
    [
        (CODE, "it is a rule of KHAI's own gears. A step of a pipeline runs a command, or an agent does it"),
        (JOB, "its job needs a model and methods, which only KHAI's own plans have. Give the step a command"),
        (
            with_line(SCORE, "params_from: plan.methods.mining"),
            "its settings come from a method (params_from), which only KHAI's own plans have",
        ),
    ],
)
def test_a_step_that_only_khais_own_plans_can_run_is_no_part_of_a_pipeline(signs, card, problem):
    signs.rewrite(sign_score=card)
    assert f"the step card sign-score: {problem}" in signs.pipeline.problems


def test_khai_adds_nothing_to_a_step_of_a_pipeline(signs):
    hers = CARDS[SCORE].replace("truth: {format: file}}", "truth: {format: file, added_by: khai}}")
    signs.rewrite(sign_score=hers)
    assert signs.pipeline.problems == (
        "the step card sign-score: its input truth is for KHAI to add, but KHAI adds nothing to a step of the"
        " site",
    )


# ---- the questions and those that read the answers ---------------------------------------------------------
def test_a_question_that_no_step_reads_is_a_problem(signs):
    signs.rewrite(master=MASTER + "  speed: number\n")
    assert signs.pipeline.unread == ("speed",)
    assert why_not(signs.pipeline, signs.offer) == ["SKILL.md: asks.speed: no step reads the answer"]


def test_a_misspelled_question_is_named_too(signs):
    """A step reads another name, so KHAI would ask for that one too. The author hears of the question that
    nobody reads."""
    signs.rewrite(workflow=WORKFLOW.replace("plan.data.truth", "plan.data.thruth"))
    assert why_not(signs.pipeline, signs.offer) == ["SKILL.md: asks.data.truth: no step reads the answer"]


def test_every_place_of_a_file_can_read_an_answer(signs):
    signs.rewrite(master=LOOP_MASTER, workflow=LOOP)
    assert (signs.pipeline.problems, signs.pipeline.unread) == ((), ())  # ``rounds`` is only of the loop
    whole_group = WORKFLOW.replace(
        'with: {epochs: "${plan.epochs}"}', 'with: {epochs: 1, note: "${plan.more}"}'
    )
    noted = CARDS[TRAIN].replace("params: {", "params: {note: {type: object, required: false}, ")
    noted = noted.replace('"--out=${step.outputs}"]', '"--out=${step.outputs}", "${with.note}"]')
    more = MASTER[: MASTER.index("  epochs")] + "  more: {speed: number, name: string}\n"
    signs.rewrite(master=more, workflow=whole_group, sign_train=noted)
    assert (signs.pipeline.problems, signs.pipeline.unread) == ((), ())


def test_a_step_can_read_the_name_of_a_file_of_the_user(signs):
    card = MASTER.replace("  epochs:", "  notes: file\n  epochs:")
    noted = CARDS[TRAIN].replace("params: {", "params: {note: {type: string}, ")
    noted = noted.replace('"--out=${step.outputs}"]', '"--out=${step.outputs}", "${with.note}"]')
    file = WORKFLOW.replace('"${plan.epochs}"}', '"${plan.epochs}", note: "${plan.notes.name}"}')
    signs.rewrite(master=card, workflow=file, sign_train=noted)
    assert signs.pipeline.problems == ()
    assert why_not(signs.pipeline, signs.offer) == []


def test_a_loop_cannot_begin_with_an_answer(signs):
    """The author hears only that, and not also that no step reads the answer."""
    card = LOOP_MASTER.replace("asks:", "asks:\n  start_model: {format: signs.model, required: false}")
    file = LOOP.replace("model: {start: null", 'model: {start: "${plan.start_model}"')
    signs.rewrite(master=card, workflow=file)
    assert signs.pipeline.problems == ()
    assert why_not(signs.pipeline, signs.offer) == [
        "workflow.yaml: rounds.vars.model.start: ${plan.start_model} is no result of a step before the loop,"
        " or of an earlier gear"
    ]


def test_a_step_card_can_read_an_answer_itself(signs):
    train = CARDS[TRAIN].replace("max: 20, default: 1", 'max: 20, default: "${plan.epochs}"')
    signs.rewrite(workflow=WORKFLOW.replace('    with: {epochs: "${plan.epochs}"}\n', ""), sign_train=train)
    assert signs.pipeline.problems == ()
    assert why_not(signs.pipeline, signs.offer) == []


@pytest.mark.parametrize("form", ["khai.selection", "khai.dataset.v1", "khai.evaluation"])
def test_nobody_can_give_what_only_khais_own_steps_make(signs, form):
    signs.rewrite(master=MASTER.replace("truth: file", f"truth: {form}"))
    assert signs.pipeline.problems == (
        f"the user is asked for data.truth, but {form} is what KHAI's own steps make of files, so a user"
        " cannot give one",
    )


def test_a_user_can_give_a_model(signs):
    train = CARDS[TRAIN].replace("signs.model, required", "model-checkpoint, required")
    signs.rewrite(master=MASTER.replace("signs.model", "model-checkpoint"), sign_train=train)
    assert signs.pipeline.problems == ()


def test_a_step_takes_a_folder_only_as_an_input(signs):
    noted = CARDS[TRAIN].replace("params: {", "params: {note: {type: json, required: false}, ")
    noted = noted.replace('"--out=${step.outputs}"]', '"--out=${step.outputs}", "${with.note}"]')
    text = "a folder. A step has to take a folder as an input"
    for reads in ("plan.data.signs", "plan.data"):
        file = WORKFLOW.replace('"${plan.epochs}"}', '"${plan.epochs}", note: "${' + reads + '}"}')
        signs.rewrite(workflow=file, sign_train=noted)
        assert signs.pipeline.problems == (f"workflow.yaml: train.with.note reads ${{{reads}}}, {text}",)
    own = noted.replace("{type: json, required: false}", '{type: json, default: "${plan.data.signs}"}')
    signs.rewrite(sign_train=own)
    assert signs.pipeline.problems == (
        f"the step card sign-train: params.note reads ${{plan.data.signs}}, {text}",
    )


# ---- what the user has approved ----------------------------------------------------------------------------
@pytest.mark.parametrize(
    "files",
    [
        {"master": MASTER.replace("Learn to read signs, and score it.", "Read signs.")},
        {"master": MASTER.replace("the reader to go on from", "a model")},
        {"images": {"signs": "registry.example/signs:v2"}},
        {"workflow": WORKFLOW.replace("name: sign-reader, plan: plan-2b8c40", "name: mine, plan: plan-0")},
        {"sign_train": CARDS[TRAIN].replace("image: signs", "image: signs_2")},
        {"sign_train": CARDS[TRAIN].replace("timeout: 1h", "timeout: 2h")},
        {"sign_train": CARDS[TRAIN].replace("signs.py", "signs2.py")},
        {"sign_train": CARDS[TRAIN].replace("Train a reader of signs.", "Train.")},
    ],
    ids=["text", "question", "address", "metadata", "image", "time", "command", "step"],
)
def test_the_admin_can_repair_a_pipeline_that_a_user_has_approved(signs, files):
    before = signs.pipeline.fingerprint
    signs.rewrite(**files)
    assert signs.pipeline.fingerprint == before


@pytest.mark.parametrize(
    "files",
    [
        {"master": MASTER.replace("default: 2", "default: 3")},
        {"master": MASTER.replace("required: false", "required: true")},
        {"workflow": WORKFLOW.replace('with: {epochs: "${plan.epochs}"}', "with: {epochs: 2}")},
        {"workflow": WORKFLOW.replace("  scores:", "  numbers:")},
        {"sign_train": CARDS[TRAIN].replace("gpu: plan", "gpu: 1")},
        {"sign_train": CARDS[TRAIN].replace("max: 20, default: 1", "max: 20, default: 2")},
        {"sign_read": CARDS[READ].replace("{gpu: 1}", "{gpu: 1, network: [vision_model]}")},
        {"sign_score": CARDS[SCORE].replace("equals: true", "equals: false")},
        {"sign_score": CARDS[SCORE].replace("scores: {type: json,", "scores: {type: object,")},
        {
            "sign_score": CARDS[SCORE].replace(
                "truth: {format: file}", "truth: {format: file, required: false}"
            )
        },
        {"sign_score": with_line(SCORE, "after: [sign-read]")},
        {"sign_score": with_line(SCORE, "on_error: {use: {scores: {}, accuracy: 0, perfect: false}}")},
    ],
    ids=[
        "default",
        "required",
        "setting",
        "result",
        "gpus",
        "param",
        "server",
        "stop",
        "output",
        "input",
        "after",
        "failure",
    ],
)
def test_what_a_pipeline_does_is_what_the_user_has_approved(signs, files):
    before = signs.pipeline.fingerprint
    signs.rewrite(**files)
    assert signs.pipeline.fingerprint != before


# ---- whether plans can use it here -------------------------------------------------------------------------
def test_a_pipeline_that_does_not_name_an_image_cannot_run(signs):
    signs.rewrite(images={"tools": "registry.example/tools:v1"})
    assert why_not(signs.pipeline, signs.offer) == [
        f"workflow.yaml: {step}: the master skill names no image signs. It has tools"
        for step in ("train", "read", "score")
    ]


def test_a_question_has_to_fit_what_reads_the_answer(signs):
    signs.rewrite(master=MASTER.replace("{type: integer, min: 1, max: 10, default: 2,", "{type: string,"))
    assert why_not(signs.pipeline, signs.offer) == [
        "workflow.yaml: train.epochs: must be a whole number, not text"
    ]
    signs.rewrite(master=MASTER.replace("train_list: file", "train_list: signs.list"))
    assert why_not(signs.pipeline, signs.offer) == [
        "workflow.yaml: train.rows: takes file, but ${plan.data.train_list} is signs.list"
    ]


def test_a_file_can_read_inside_a_value_whose_format_khai_knows(signs):
    """``khai.selection`` has the list of its rows. Nobody knows what is in a format of the site."""
    picked = "rows: {format: khai.selection, path: rows.json}"
    read = CARDS[READ].replace("path: found.jsonl}}", f"path: found.jsonl}}, {picked}}}")
    score = CARDS[SCORE].replace("inputs: {", "inputs: {rows: {format: training-samples.jsonl}, ")
    score = score.replace('"--out=${step.outputs}"]', '"--out=${step.outputs}", "--model=${inputs.rows}"]')
    with_rows = 'inputs: {rows: "${steps.read.outputs.rows.%s}", found: '
    file = WORKFLOW.replace("inputs: {found: ", with_rows)
    signs.rewrite(workflow=file % "training_manifest", sign_read=read, sign_score=score)
    assert why_not(signs.pipeline, signs.offer) == []
    signs.rewrite(workflow=file % "colour", sign_read=read, sign_score=score)
    [problem] = why_not(signs.pipeline, signs.offer)
    assert "outputs.rows.colour}: khai.selection has no field colour. It has schema_version, count" in problem
    inside = WORKFLOW.replace("scores: ${steps.score.outputs.scores}", "x: ${steps.read.outputs.found.x}")
    signs.rewrite(workflow=inside)
    assert why_not(signs.pipeline, signs.offer) == []


def test_the_answers_of_the_trial_fit_the_steps_where_the_user_can_give_such_ones(signs):
    # 20 epochs are too many for the step, and 0 too few: a user who asks for them hears of it then
    signs.rewrite(master=MASTER.replace("min: 1, max: 10, default: 2", "min: 0, max: 100"))
    assert why_not(signs.pipeline, signs.offer) == []
    signs.rewrite(master=MASTER.replace("min: 1, max: 10, default: 2", "enum: [0, 50, 7]"))
    assert why_not(signs.pipeline, signs.offer) == []
    signs.rewrite(master=MASTER.replace("min: 1, max: 10, default: 2", "enum: [0, 50]"))
    assert why_not(signs.pipeline, signs.offer) == ["workflow.yaml: train.epochs: must be at least 1, not 0"]


def test_the_default_of_a_question_has_to_fit_what_reads_the_answer(signs):
    """Without this, every user who does not answer the question would be refused. The message names only the
    question whose default is wrong."""
    card = MASTER.replace("max: 10, default: 2", "max: 100, default: 50")
    signs.rewrite(
        master=card.replace("  epochs:", "  pause: {type: integer, default: 3}\n  epochs:"),
        workflow=WORKFLOW.replace("with: {", 'with: {pause: "${plan.pause}", '),
        sign_train=CARDS[TRAIN].replace("epochs: {", "pause: {type: integer, max: 9, default: 0}, epochs: {"),
    )
    assert why_not(signs.pipeline, signs.offer) == [
        "workflow.yaml: train.epochs: must be at most 20, not 50 (with the default of epochs)"
    ]


def test_the_answers_of_the_trial_also_fit_a_card_that_reads_them_itself(signs):
    train = CARDS[TRAIN].replace("min: 1, max: 20, default: 1", 'min: 5, max: 20, default: "${plan.epochs}"')
    file = WORKFLOW.replace('    with: {epochs: "${plan.epochs}"}\n', "")
    signs.rewrite(
        master=MASTER.replace("min: 1, max: 10, default: 2", "min: 0"), workflow=file, sign_train=train
    )
    assert why_not(signs.pipeline, signs.offer) == []


@pytest.mark.parametrize(
    ("question", "input"),
    [
        ("type: number, min: 2.5", "type: number"),
        ("type: number, max: -2.5", "type: number"),
        ("type: integer, min: 2.5", "type: integer"),
        ("type: integer, max: -2.5", "type: integer"),
        ("type: number, min: 2.5", "type: integer"),
        ("type: number, max: -2.5", "type: integer"),
        ("type: string, enum: [low, high]", "type: string"),
        ("type: boolean", "type: boolean"),
        ("type: array", "type: array"),
        ("type: object", "type: object"),
    ],
)
def test_the_trial_finds_an_answer_that_an_input_takes(signs, question, input):
    score = CARDS[SCORE].replace("inputs: {", f"inputs: {{limit: {{{input}}}, ")
    score = score.replace('"--out=${step.outputs}"]', '"--out=${step.outputs}", "${inputs.limit}"]')
    signs.rewrite(
        master=MASTER.replace("  epochs:", f"  limit: {{{question}}}\n  epochs:"),
        workflow=WORKFLOW.replace("inputs: {found: ", 'inputs: {limit: "${plan.limit}", found: '),
        sign_score=score,
    )
    assert why_not(signs.pipeline, signs.offer) == []


def test_every_number_of_a_loop_can_be_a_question(signs):
    # no round, and no step at the same time, make no loop, but no failure at all is a right answer
    numbers = "      at_once: ${plan.at_once}\n      allow_failed: ${plan.failed}\n      vars:"
    questions = "  at_once: {type: integer, min: 0}\n  failed: {type: integer, min: -5, max: 0}\n"
    card = LOOP_MASTER.replace("min: 1, max: 9, default: 2", "min: 0") + questions
    signs.rewrite(master=card, workflow=LOOP.replace("      vars:", numbers))
    assert signs.pipeline.problems == ()
    assert why_not(signs.pipeline, signs.offer) == []


def test_a_step_that_needs_the_answer_to_an_open_question_is_a_problem(signs):
    signs.rewrite(sign_train=CARDS[TRAIN].replace("signs.model, required: false", "signs.model"))
    assert why_not(signs.pipeline, signs.offer) == [
        "workflow.yaml: train.start: ${plan.start_model} is empty in the approved plan, but the step needs it"
        " (without an answer to start_model)"
    ]
