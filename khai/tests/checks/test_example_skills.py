# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The skills in ``khai/examples/skills/``, which a site copies to make steps of its own. The plan supervisor
knows such a step only from its ``SKILL.md``, so that has to match the step card beside it.
(``tests/harness/cv/test_cv_plans_extra_steps.py`` runs them in whole plans.)"""

import re
from pathlib import Path

import pytest

from khai.harness.skills import SKILLS_ROOT, load_skills
from khai.harness.workflow.documents import read_yaml
from khai.harness.workflow.skills import SkillFolders

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "skills"
SKILLS = sorted(path.name for path in EXAMPLES.iterdir() if path.is_dir())
CARDS = SkillFolders(EXAMPLES).cards()


def test_a_gateway_accepts_the_examples_beside_its_own_skills():
    assert SKILLS and {card.skill for card in CARDS.values()} == set(SKILLS)
    assert set(SKILLS) <= set(load_skills(SKILLS_ROOT, EXAMPLES).skills)
    assert CARDS.keys() <= SkillFolders(SKILLS_ROOT, EXAMPLES).cards().keys()


@pytest.mark.parametrize("uses", CARDS)
def test_a_skill_explains_everything_on_its_step_card(uses):
    card = CARDS[uses]
    text = (EXAMPLES / card.skill / "SKILL.md").read_text()
    for name in (uses, *card.inputs, *card.params, *card.outputs):
        assert f"`{name}`" in text, name


@pytest.mark.parametrize("skill", SKILLS)
def test_the_files_that_a_step_card_runs_are_there(skill):
    named = re.findall(r"\$\{skill\.dir\}/([\w./-]+)", (EXAMPLES / skill / "skill.yaml").read_text())
    assert named and all((EXAMPLES / skill / name).is_file() for name in named)


@pytest.mark.parametrize("skill", SKILLS)
def test_a_skill_shows_where_its_step_goes(skill):
    """The first YAML in it has the new step, and the steps of the DEFT loop that read it."""
    ready = read_yaml((SKILLS_ROOT / "deft" / "workflow.yaml").read_text(), "workflow.yaml")
    loop = next(step["loop"]["steps"] for step in ready["steps"] if "loop" in step)
    there = {step["id"]: step for step in loop}
    shown = re.search(r"```yaml\n(.*?)```", (EXAMPLES / skill / "SKILL.md").read_text(), re.DOTALL)[1]
    new, *readers = read_yaml(shown, skill)
    assert CARDS[new["uses"]].skill == skill
    assert set(new["inputs"]) <= CARDS[new["uses"]].inputs.keys()
    assert readers
    for step in readers:
        assert (step["uses"], step["inputs"].keys()) == (
            there[step["id"]]["uses"],
            there[step["id"]]["inputs"].keys(),
        )
        changed = {
            name: value
            for name, value in step["inputs"].items()
            if value != there[step["id"]]["inputs"][name]
        }
        assert changed and all(value.startswith(f"${{steps.{new['id']}.") for value in changed.values())
