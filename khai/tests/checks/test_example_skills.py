# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The skills in ``khai/examples/``, which somebody copies into ``khai/skills`` to add a step or a pipeline.
An agent knows them only from their ``SKILL.md``, so that has to match the cards beside it.

``skills/`` and ``third-path/`` each have a step for the DEFT loop, which
``tests/harness/cv/test_cv_plans_extra_steps.py`` runs in whole plans. ``pose-pipeline/`` has a pipeline with
its steps (``tests/harness/cv/test_pose_example.py``)."""

import re
from pathlib import Path

import pytest
from skill_support import with_own

from khai.harness.cv.pipelines.pipeline import read_pipelines
from khai.harness.skills import SKILLS_ROOT, load_skills
from khai.harness.workflow.documents import read_yaml
from khai.harness.workflow.skills import SkillFolders, read_ready_file

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
STEPS, THIRD_PATH, PIPELINE = (EXAMPLES / name for name in ("skills", "third-path", "pose-pipeline"))
ALL = (STEPS, THIRD_PATH, PIPELINE)
OF_SITES = SkillFolders(*ALL)
FOLDERS, CARDS = OF_SITES.folders(), OF_SITES.cards()
PIPELINES = read_pipelines(OF_SITES, CARDS)
LOOP_STEPS = sorted(SkillFolders(STEPS, THIRD_PATH).folders())


def text_of(skill):
    return (FOLDERS[skill] / "SKILL.md").read_text()


def test_a_gateway_accepts_the_examples_beside_its_own_skills(tmp_path):
    assert {"label-check", "image-edit", "pose-finetune", "pose-train"} <= FOLDERS.keys()
    assert {card.skill for card in CARDS.values()} | OF_SITES.masters().keys() == FOLDERS.keys()
    root = with_own(tmp_path / "skills", ALL)
    assert FOLDERS.keys() <= load_skills(root).skills.keys()
    together = SkillFolders(root)
    assert CARDS.keys() <= together.cards().keys()
    assert read_pipelines(together, together.cards()).keys() == PIPELINES.keys() == {"pose-finetune"}


@pytest.mark.parametrize("uses", CARDS)
def test_a_skill_explains_everything_on_its_step_card(uses):
    card, text = CARDS[uses], text_of(uses)
    assert f"`{uses}`" in text
    for what, names in (("Input", card.inputs), ("Setting", card.params), ("Output", card.outputs)):
        for name in names:
            assert f"| {what} `{name}` |" in text, name
    # the user reads the texts of the card itself, before the plan runs
    assert all(rule.get("description") for rule in card.params.values())


@pytest.mark.parametrize("skill", FOLDERS)
def test_the_files_that_a_skill_names_are_there(skill):
    card, text = FOLDERS[skill] / "skill.yaml", text_of(skill)
    commands = card.read_text() if card.is_file() else ""  # a pipeline has no step card
    named = re.findall(r"\$\{skill\.dir\}/([\w./-]+)", commands)
    named += re.findall(r"\bscripts/[\w./-]+\w", text)
    programs = {str(one.relative_to(FOLDERS[skill])) for one in FOLDERS[skill].glob("scripts/*.py")}
    assert set(named) == programs


# ---- steps for the DEFT loop -------------------------------------------------------------------------------
@pytest.mark.parametrize("skill", LOOP_STEPS)
def test_a_skill_shows_where_its_step_goes(skill):
    """The first YAML in it has the new step, and the steps of the DEFT loop that read it."""
    ready = read_yaml((SKILLS_ROOT / "data-gear" / "workflow.yaml").read_text(), "workflow.yaml")
    loop = next(step["loop"]["steps"] for step in ready["steps"] if "loop" in step)
    there = {step["id"]: step for step in loop}
    new, *readers = read_yaml(re.search(r"```yaml\n(.*?)```", text_of(skill), re.DOTALL)[1], skill)
    assert CARDS[new["uses"]].skill == skill
    assert set(new["inputs"]) <= CARDS[new["uses"]].inputs.keys()
    assert readers
    for step in readers:
        ready_step = there[step["id"]]
        assert step["uses"] == ready_step["uses"]
        # it leaves out no input, and adds none that the card does not have
        known = SkillFolders(SKILLS_ROOT).cards()[step["uses"]].inputs.keys()
        assert ready_step["inputs"].keys() <= step["inputs"].keys() <= known
        changed = {
            name: value for name, value in step["inputs"].items() if value != ready_step["inputs"].get(name)
        }
        assert changed and all(value.startswith(f"${{steps.{new['id']}.") for value in changed.values())


# ---- pipelines ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", PIPELINES)
def test_a_pipeline_explains_its_questions_its_steps_and_its_results(name):
    asks, file, text = PIPELINES[name].asks, read_ready_file(FOLDERS[name]), text_of(name)
    # the agent that talks with the user reads only the card
    assert all(rule.get("description") for rule in asks.values())
    steps = [f"`{step['id']}` (`{step['uses']}`)" for step in file["steps"]]
    for one in (*(f"`{thing}`" for thing in (*asks, *file["deliver"])), *steps):
        assert one in text, one
    assert set(re.findall(r"\$\{plan\.([\w.]+)\}", text)) <= asks.keys()
