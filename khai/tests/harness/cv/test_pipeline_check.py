# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``check_skills`` for a pipeline of a site and its steps, before a gateway loads them."""

import shutil
from pathlib import Path

import pytest
from container_support import IMAGE
from cv_gateway_support import site_config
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
    write_skills,
)
from skill_support import with_own

from khai.core.errors import ValidationError
from khai.harness.cv.findings import ERROR, NOTE, OK
from khai.harness.cv.pipelines.pipeline import read_pipelines
from khai.harness.cv.pipelines.trial import why_not
from khai.harness.cv.skill_check import check_skills
from khai.harness.workflow.compile import Offer
from khai.harness.workflow.skills import SkillFolders

READABLE = "an agent can read it"
LOADED = "the gateway loads this skill when it starts"
IMAGES = f"its images: signs is {IMAGE}"
STEPS = "steps: [sign-train, sign-read, sign-score]\n"
RUNS = (
    "runs sign-train, sign-read and sign-score. The user has to give data.signs, data.train_list,"
    " data.check_list and data.truth, and can give start_model and epochs"
)


class Site:
    """A site whose folder with skills, ``root``, is a copy of KHAI's own. ``files``: what an admin has
    written into the folder ``new`` (``write_skills``). ``is_loaded``: the skills were copied to ``root``."""

    def __init__(self, folder: Path, is_loaded: bool = True, **files) -> None:
        self.new = write_skills(folder / "new", **files)
        self.root = with_own(folder / "skills", [self.new] if is_loaded else [])
        self.config = site_config(folder)

    def check(self, folder=None):
        return check_skills(self.config, folder, self.root)


@pytest.fixture
def site(tmp_path):
    return lambda **options: Site(tmp_path, **options)


def lines(found, *levels):
    """The answer as tuples, all of it or only these levels."""
    return [(one.level, one.about, one.text) for one in found if not levels or one.level in levels]


def of(found, name):
    """What the answer says of one skill, except whether the gateway loads it."""
    about, place = (name, f"{name}/skill.yaml"), (LOADED, "Then check it again")
    return [(one.level, one.text) for one in found if one.about in about and not one.text.endswith(place)]


# ---- a pipeline that is right ------------------------------------------------------------------------------
def test_a_pipeline_and_its_steps_have_no_mistake(site):
    assert lines(site().check()) == [
        (OK, "sign-read/SKILL.md", READABLE),
        (OK, "sign-read", "runs a program in the image signs (1 GPU)"),
        (OK, "sign-read", LOADED),
        (OK, "sign-reader/SKILL.md", READABLE),
        (OK, "sign-reader", RUNS),
        (OK, "sign-reader", IMAGES),
        (OK, "sign-reader", LOADED),
        (OK, "sign-score/SKILL.md", READABLE),
        (OK, "sign-score", "runs a program in the image signs (no GPU)"),
        (OK, "sign-score", LOADED),
        (OK, "sign-train/SKILL.md", READABLE),
        (OK, "sign-train", "runs a program in the image signs (epochs 1; as many GPUs as the plan gets)"),
        (OK, "sign-train", LOADED),
    ]


def test_one_with_a_loop(site):
    found = site(master=LOOP_MASTER, workflow=LOOP).check()
    assert lines(found, ERROR) == []
    assert of(found, PIPELINE)[0][1].endswith("and data.truth, and can give epochs and rounds")


def test_one_whose_file_the_supervisor_writes(site):
    found = site(master=f"{MASTER}{STEPS}", workflow=None).check()
    assert lines(found, ERROR) == []
    [(level, text), _] = of(found, PIPELINE)
    assert (level, text) == (OK, RUNS.replace("runs", "the plan supervisor writes its workflow file from", 1))


# A pipeline with one step, whose program takes one file and one setting
COUNT = """
description: Count the rows.
task:
  type: docker
  image: signs
  command: [python, "${skill.dir}/signs.py", "${inputs.rows}", "${with.epochs}", "${step.outputs}"]
inputs: {rows: {format: file}}
params: {epochs: {type: integer}}
outputs: {model: {format: signs.model, path: model.signs}}
timeout: 1h
"""
ONE_STEP = """
apiVersion: khai.workflow/v1
kind: Workflow
metadata: {name: sign-reader, plan: plan-2b8c40, gear: sign-reader}
steps:
  - {id: train, uses: sign-train, inputs: {rows: "${plan.rows}"}, with: {epochs: 3}}
deliver: {model: "${steps.train.outputs.model}"}
"""
ONE_MASTER = """
description: Count the rows of a list.
asks: {rows: %s}
"""


@pytest.mark.parametrize(
    "question, text",
    [
        ("file", "The user has to give rows"),
        ("{format: file, default: /data/rows.jsonl}", "The user can give rows"),
    ],
)
def test_it_says_only_what_there_is_to_say(site, question, text):
    found = site(master=ONE_MASTER % question, workflow=ONE_STEP, sign_train=COUNT).check()
    assert of(found, PIPELINE) == [(OK, f"runs sign-train. {text}"), (OK, IMAGES)]


def test_a_pipeline_gives_its_steps_what_a_user_would_give_a_loop(site):
    """A setting without a default, and a file that no step makes. The step says nothing about its place,
    because the file of the pipeline has it."""
    one = {"master": ONE_MASTER % "file", "workflow": ONE_STEP, "sign_train": COUNT}
    found = site(**one).check()
    runs = "runs a program in the image signs (the pipeline has to give epochs; no GPU)"
    assert of(found, TRAIN) == [(OK, runs)]
    # Without the pipeline, the same card is for a step of the DEFT loop
    found = site(**one, sign_score=COUNT).check()
    assert of(found, SCORE) == [
        (ERROR, "its input rows takes file, but no step gives that."),
        (ERROR, "the master skill names no image signs. It has pytorch, data_services, deploy, pytorch_int8"
            " and deploy_jetson"),
        (NOTE, "SKILL.md has no YAML with this step, so the plan supervisor must guess where it goes"),
    ]


def test_a_step_can_read_an_answer_itself(site):
    """A plan of KHAI has no such value, but a plan with this pipeline has."""
    train = CARDS[TRAIN].replace("default: 1", 'default: "${plan.epochs}"')
    workflow = WORKFLOW.replace('    with: {epochs: "${plan.epochs}"}\n', "")
    found = site(workflow=workflow, sign_train=train).check()
    assert lines(found, ERROR) == []
    assert "(epochs ${plan.epochs}; " in of(found, TRAIN)[0][1]


# ---- before the site knows it ------------------------------------------------------------------------------
def test_it_says_where_to_copy_the_folders(site):
    """The pipeline has its images with it. A step alone would be for the plans of KHAI's own gears."""
    one = site(is_loaded=False)
    found = one.check(one.new)
    assert lines(found, ERROR) == []
    assert of(found, PIPELINE) == [(OK, RUNS), (OK, IMAGES)]
    text = f"the gateway does not load this skill yet. Copy its folder to {one.root}"
    assert [line for line in lines(found) if " gateway " in line[2]] == [
        (NOTE, READ, f"{text}. Then check it again"),
        (NOTE, PIPELINE, f"{text}, together with sign-train, sign-read and sign-score. Then check it again"),
        (NOTE, SCORE, f"{text}. Then check it again"),
        (NOTE, TRAIN, f"{text}. Then check it again"),
    ]


def test_one_skill_is_checked_with_those_beside_it(site):
    """An admin copies the whole folder, so the steps are there when the gateway loads the pipeline."""
    one = site(is_loaded=False)
    parts = [one.check(one.new / name) for name in (READ, PIPELINE, SCORE, TRAIN)]
    assert [line for part in parts for line in part] == one.check(one.new)


def test_a_folder_beside_it_that_nobody_can_open_does_not_matter(site):
    """A skill can lie anywhere before the site has it, such as in a folder for everybody."""
    one = site(is_loaded=False)
    whole = one.check(one.new / PIPELINE)
    (one.new / "private").mkdir(mode=0)
    try:
        assert one.check(one.new / PIPELINE) == whole
    finally:
        (one.new / "private").chmod(0o700)


def test_a_pipeline_can_use_steps_that_the_site_has_already(site):
    one = site()
    shutil.rmtree(one.root / PIPELINE)
    for name in (READ, SCORE, TRAIN):
        shutil.rmtree(one.new / name)
    assert lines(one.check(one.new))[1:] == [
        (OK, PIPELINE, RUNS),
        (OK, PIPELINE, IMAGES),
        (
            NOTE,
            PIPELINE,
            f"the gateway does not load this skill yet. Copy its folder to {one.root}. Then check it again",
        ),
    ]


def test_an_image_that_the_pipeline_does_not_name(site):
    """Each step says so, and also the pipeline: no plan can use it."""
    found = site(images={"other": IMAGE}).check()
    text = "the master skill names no image signs. It has other"
    assert lines(found, ERROR) == [
        (ERROR, READ, text),
        *((ERROR, PIPELINE, f"workflow.yaml: {step}: {text}") for step in ("train", "read", "score")),
        *((ERROR, name, text) for name in (SCORE, TRAIN)),
    ]


# ---- mistakes ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "files, text",
    [
        ({"workflow": ""}, "its workflow.yaml, which connects its steps, is empty"),
        (
            {"workflow": WORKFLOW.replace("id: read", "id: read it")},
            "workflow.yaml: read it.id: must be a short name of small letters, digits, - and _",
        ),
        (
            {"workflow": WORKFLOW.replace("uses: sign-score", "uses: sign-scor")},
            "workflow.yaml: score uses sign-scor, but this site has no such step card",
        ),
        (
            {"workflow": WORKFLOW.replace('truth: "${plan.data.truth}"', 'truth: "${plan.data.thruth}"')},
            "SKILL.md: asks.data.truth: no step reads the answer",
        ),
        (
            {"master": MASTER.replace("max: 10, default: 2", "max: 100, default: 50")},
            "train.epochs: must be at most 20, not 50 (with the default of epochs)",
        ),
        (
            {"master": MASTER.replace("train_list: file", "train_list: signs.list")},
            "workflow.yaml: train.rows: ",
        ),
    ],
    ids=["empty file", "form", "card", "value", "default", "format"],
)
def test_a_mistake_in_a_pipeline(site, files, text):
    one = site(**files)
    found = lines(one.check(), ERROR)
    assert found
    assert {about for _, about, _ in found} == {PIPELINE}
    assert text in " | ".join(one[2] for one in found)
    assert of(one.check(), PIPELINE) == [(ERROR, one[2]) for one in found]


def test_a_wrong_front_matter_keeps_the_gateway_from_starting(site):
    one = site(is_loaded=False, master=MASTER.replace("epochs: {type: integer", "epochs: {type: whole"))
    found = one.check(one.new)
    [(_, about, text)] = lines(found, ERROR)
    assert (about, "asks.epochs.type" in text) == ("sign-reader/SKILL.md", True)
    # Nobody knows its steps now, so nothing is said about where they go
    assert of(found, READ) == [(OK, "runs a program in the image signs (1 GPU)")]
    with pytest.raises(ValidationError, match="The front matter of the skill sign-reader has problems"):
        check_skills(one.config, None, with_own(one.root, [one.new]))


def test_a_wrong_step_card_is_repaired_first(site):
    """Without it nobody can say what is right with the pipeline."""
    one = site(is_loaded=False, sign_train=CARDS[TRAIN].replace("timeout: 1h", "time: 1h"))
    found = one.check(one.new)
    [pipeline, step] = lines(found, ERROR)
    assert step[1] == "sign-train/skill.yaml"
    assert "time" in step[2]
    assert of(found, TRAIN) == [(ERROR, step[2])]
    text = "it uses sign-train, whose skill.yaml is wrong. Repair that first"
    assert pipeline[1:] == (PIPELINE, text)
    # The same when the skill has several step cards, and the pipeline uses one of them
    file = one.new / PIPELINE / "workflow.yaml"
    file.write_text(file.read_text().replace("uses: sign-train", "uses: sign-train/fast"))
    assert of(one.check(one.new), PIPELINE) == [(ERROR, text)]


def test_a_misspelled_format_of_a_step(site):
    """The pipeline does not use this input, so only the card itself can show it."""
    read = CARDS[READ].replace(
        "inputs: {signs", "inputs: {old: {format: signs.modle, required: false}, signs"
    )
    read = read.replace('"--out=${step.outputs}"', '"--out=${step.outputs}", "${inputs.old}"')
    found = site(sign_read=read).check()
    assert lines(found, ERROR) == [
        (ERROR, READ, "its input old takes signs.modle, but no step gives that. Do you mean signs.model?")
    ]


def test_the_check_and_the_gateway_agree(site):
    """What the gateway tells an agent about the pipeline (``why_not``) is what the check says."""
    one = site(master=MASTER.replace("train_list: file", "train_list: signs.list"))
    skills = SkillFolders(one.root)
    offer = Offer(cards=skills.cards(), fingerprint=str)
    said = why_not(read_pipelines(skills, skills.cards())[PIPELINE], offer)
    assert said
    assert [text for _, _, text in lines(one.check(), ERROR)] == said
