# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The skills that KHAI's plan supervisor writes workflow files with. What a ``SKILL.md`` says there has to
match the step cards and the ready files beside it: the supervisor knows a gear only from its skill."""

import re
from pathlib import Path

import pytest

from khai.core.workflow.names import Reason
from khai.harness.skills import skill_files
from khai.harness.workflow.documents import read_yaml
from khai.harness.workflow.skills import SkillFolders

SKILLS = Path(__file__).resolve().parents[2] / "skills"
CARDS = SkillFolders(SKILLS).cards()
# The skill of each gear, with the reasons on its step cards that never end its loop: in a search, a trial
# that brings no better model says nothing about the next one
GEARS = {"data-gear": set(), "hpo-gear": {"no_gain"}, "model-gear": set()}
OF_ENGINE = {Reason.MAX_ROUNDS.value, Reason.BUDGET.value, Reason.WALL_CLOCK.value}


def _for_supervisor(skill):
    """The part "In KHAI" of a skill that has one; a skill without it is for KHAI alone."""
    text = (SKILLS / skill / "SKILL.md").read_text()
    part = re.search(r"^## In KHAI\n(.*?)(?=^## |\Z)", text, re.MULTILINE | re.DOTALL)
    return part.group(1) if part else text


def test_every_step_card_is_explained_in_its_skill():
    for uses, card in CARDS.items():
        assert f"`{uses}`" in _for_supervisor(card.skill), uses


def test_every_skill_with_a_ready_file_is_the_skill_of_a_gear():
    assert {path.parent.name for path in SKILLS.glob("*/workflow.yaml")} == set(GEARS)


@pytest.mark.parametrize("skill", GEARS)
def test_the_skill_of_a_gear_lists_every_ready_file(skill):
    files = {name for name in skill_files(SKILLS / skill) if name.endswith(".yaml")}
    assert set(re.findall(r"`(workflow\.yaml|workflows/[\w-]+\.yaml)`", _for_supervisor(skill))) == files


@pytest.mark.parametrize(("skill", "never"), GEARS.items())
def test_the_skill_of_a_gear_lists_every_reason_for_which_its_loop_ends(skill, never):
    document = read_yaml((SKILLS / skill / "workflow.yaml").read_text(), "workflow.yaml")
    loop = next(step["loop"] for step in document["steps"] if "loop" in step)
    used = {step["uses"] for step in (*document["steps"], *loop["steps"]) if "uses" in step}
    own = {rule["reason"] for uses in used for rule in CARDS[uses].body.get("stop_if", ())}
    table = _for_supervisor(skill).split("| Reason | Meaning |\n")[1].split("\n\n")[0]
    first_cells = re.findall(r"^\| (`.*?) \|", table, re.MULTILINE)
    assert set(re.findall(r"`(\w+)`", " ".join(first_cells))) == (own - never) | OF_ENGINE
