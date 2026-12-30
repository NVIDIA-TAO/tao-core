# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Skills in the folder of a master skill, as the steps of a gear are: their names, files and step cards."""

import pytest

from khai.core.errors import ValidationError
from khai.harness.workflow.skill_code import SkillCode
from khai.harness.workflow.skills import SkillFolders
from khai.harness.workflow.steps import StepFailed

GEAR = """---
name: data-gear
description: The loop.
images: {tools: "registry.example/tools:v1"}
gear: data
steps: [data-gear/mine]
---

How the loop works.
"""
ONE = """apiVersion: khai.skill/v1
name: mine
version: 1.0.0
description: Finds rows.
task: {type: docker, image: tools, command: [mine]}
outputs: {rows: {type: json, path: rows.json}}
"""
TWO = """apiVersion: khai.skill/v1
name: keep-best
version: 1.0.0
description: Compares two models.
steps:
  check: {task: {type: code, function: "rules.py:check"}, outputs: {best: {type: json}}}
  keep: {task: {type: code, function: "rules.py:keep"}, outputs: {best: {type: json}}}
"""


def add(folder, text, card=None, **files):
    folder.mkdir()
    (folder / "SKILL.md").write_text(text)
    if card is not None:
        (folder / "skill.yaml").write_text(card)
    for name, content in files.items():
        (folder / f"{name}.py").write_text(content)


def text_of(name):
    return f"---\nname: {name}\ndescription: How to.\n---\n\nHow to {name}.\n"


@pytest.fixture
def root(tmp_path):
    add(tmp_path / "data-gear", GEAR, gear="NAME = 'gear'\n")
    add(tmp_path / "data-gear" / "mine", text_of("mine"), ONE)
    rules = "def keep(call):\n    return 1\n"
    add(tmp_path / "data-gear" / "keep-best", text_of("keep-best"), TWO, rules=rules)
    return tmp_path


def test_a_step_has_the_names_of_both_folders(root):
    folders = SkillFolders(root)
    assert list(folders.folders()) == ["data-gear", "data-gear/keep-best", "data-gear/mine"]
    cards = folders.cards()
    assert list(cards) == ["data-gear/keep-best/check", "data-gear/keep-best/keep", "data-gear/mine"]
    assert cards["data-gear/keep-best/keep"].skill == "data-gear/keep-best"
    assert list(folders.masters()) == ["data-gear"]


@pytest.mark.parametrize(
    ("uses", "skill"),
    [("data-gear/mine", "data-gear/mine"), ("data-gear/keep-best/keep", "data-gear/keep-best")],
)
def test_the_folders_say_which_skill_a_step_is_from(root, uses, skill):
    assert SkillFolders(root).skill_of(uses) == skill


def test_a_step_whose_skill_is_gone(root):
    with pytest.raises(StepFailed, match="This site has no skill for the step deft-mine"):
        SkillFolders(root).skill_of("deft-mine")


def test_a_gear_and_its_steps_each_have_their_own_files(root):
    folders = SkillFolders(root)
    before = {name: folders.fingerprint(name) for name in folders.folders()}
    assert list(folders.files({"fingerprint": before["data-gear"]}, "data-gear")) == ["SKILL.md", "gear.py"]
    (root / "data-gear" / "mine" / "more.py").write_text("print()")
    after = {name: folders.fingerprint(name) for name in folders.folders()}
    assert [name for name in before if before[name] != after[name]] == ["data-gear/mine"]


def test_the_code_of_a_step_inside_a_gear(root):
    code = SkillCode(SkillFolders(root))
    assert code.function("data-gear/keep-best", "rules.py:keep")(None) == 1
    assert code.get("data-gear", "gear.py:NAME") == "gear"


def test_two_steps_with_one_name_are_refused(root):
    (root / "data-gear" / "skill.yaml").write_text(
        TWO.replace("name: keep-best", "name: data-gear").replace("  check: ", "  mine: ")
    )
    with pytest.raises(ValidationError, match="data-gear and data-gear/mine both have a step card"):
        SkillFolders(root).cards()


def test_a_master_skill_cannot_be_inside_another(root):
    (root / "data-gear" / "mine" / "workflow.yaml").write_text("steps: []")
    with pytest.raises(ValidationError, match="data-gear/mine is a master skill inside another") as refused:
        SkillFolders(root).masters()
    assert refused.value.code == "invalid_master_skill"
