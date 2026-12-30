# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The code of skills in KHAI's own process (``khai.harness.workflow.skill_code``)."""

import os
import sys
from dataclasses import dataclass

import pytest

from khai.core.errors import ValidationError
from khai.harness.workflow.skill_code import SkillCode, split_reference
from khai.harness.workflow.skills import SkillFolders
from khai.harness.workflow.steps.code import skill_rules


@pytest.fixture
def write(tmp_path):
    """Write a file of a skill, by its path below the folder of all skills."""

    def write(path, text):
        file = tmp_path / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)

    return write


@pytest.fixture
def code(tmp_path):
    return SkillCode(SkillFolders(tmp_path))


def refused(call, *arguments):
    with pytest.raises(ValidationError) as error:
        call(*arguments)
    assert error.value.code == "invalid_skill_code"
    return error.value.message


def test_a_function_of_a_skill_runs_in_this_process(write, code):
    write("keep-best/scripts/rules.py", "import os\ndef process():\n    return os.getpid()\n")
    assert code.function("keep-best", "scripts/rules.py:process")() == os.getpid()


def test_two_skills_can_have_files_with_one_name(write, code):
    write("first/rules.py", "def name():\n    return 'first'\n")
    write("second/rules.py", "def name():\n    return 'second'\n")
    assert [code.function(skill, "rules.py:name")() for skill in ("first", "second")] == ["first", "second"]


def test_the_files_of_a_skill_import_each_other(write, code):
    write("search/scripts/sampler.py", "LIMIT = 3\n")
    write("search/scripts/propose.py", "from .sampler import LIMIT\ndef limit():\n    return LIMIT\n")
    assert code.function("search", "scripts/propose.py:limit")() == 3


def test_a_changed_skill_is_loaded_anew_and_the_old_function_stays_as_it_was(write, code):
    write("search/sampler.py", "LIMIT = 3\n")
    write("search/propose.py", "from .sampler import LIMIT\ndef limit():\n    return LIMIT\n")
    old = code.function("search", "propose.py:limit")
    write("search/sampler.py", "LIMIT = 40\n")  # another length, so no cached file can stand for it
    assert (code.function("search", "propose.py:limit")(), old()) == (40, 3)


def test_an_unchanged_skill_is_loaded_once(write, code):
    write("search/propose.py", "MADE = []\n")
    assert code.get("search", "propose.py:MADE") is code.get("search", "propose.py:MADE")


def test_the_same_skill_in_another_folder_is_not_mixed_up(write, tmp_path):
    for root in ("one", "two"):
        write(f"{root}/search/propose.py", "WHERE = __file__\n")
    found = [
        SkillCode(SkillFolders(tmp_path / root)).get("search", "propose.py:WHERE") for root in ("one", "two")
    ]
    assert ["/one/" in found[0], "/two/" in found[1]] == [True, True]


def test_loading_leaves_the_search_path_of_python_alone(write, code):
    write("search/json.py", "LIMIT = 3\n")
    before = list(sys.path)
    assert code.get("search", "json.py:LIMIT") == 3
    import json

    assert sys.path == before and json.loads("1") == 1


@pytest.mark.parametrize(
    "text, said",
    [
        ("def other():\n    pass\n", "rules.py has no keep"),
        ("keep = 1\n", "rules.py:keep is no function"),
        ("def keep(:\n", "rules.py cannot be loaded: SyntaxError"),
        ("import no_such_package_of_khai\n", "rules.py cannot be loaded: ModuleNotFoundError"),
        ("raise RuntimeError('no luck')\n", "rules.py cannot be loaded: RuntimeError: no luck"),
    ],
)
def test_wrong_code_is_named_with_its_skill(write, code, text, said):
    write("keep-best/rules.py", text)
    message = refused(code.function, "keep-best", "rules.py:keep")
    assert message.startswith("The code of the skill keep-best: ") and said in message
    assert code.problem("keep-best", "rules.py:keep") == message


def test_code_that_was_repaired_loads(write, code):
    write("keep-best/rules.py", "def keep(:\n")
    refused(code.function, "keep-best", "rules.py:keep")
    write("keep-best/rules.py", "def keep():\n    return True\n")
    assert code.problem("keep-best", "rules.py:keep") is None


def test_a_skill_or_a_file_that_is_not_there(write, code):
    write("keep-best/rules.py", "")
    assert "there is no such skill" in refused(code.get, "keep", "rules.py:keep")
    assert "it has no file more.py" in refused(code.get, "keep-best", "more.py:keep")


@pytest.mark.parametrize(
    "reference",
    [
        "deft.keep_best",
        "rules.py",
        "rules.py:",
        "../rules.py:keep",
        "/rules.py:keep",
        "my-rules.py:keep",
        None,
    ],
)
def test_only_a_file_in_the_skill_can_be_named(reference):
    assert "names no code of a skill" in refused(split_reference, reference)


def test_a_reference_has_a_file_and_a_name():
    assert split_reference("scripts/keep_best.py:keep_best") == ("scripts/keep_best.py", "keep_best")


# ---- as the rule of a ``code`` step ------------------------------------------------------------------------
@dataclass(frozen=True)
class Step:
    """As much of a compiled step as the search for its rule reads."""

    uses: str
    skill: dict
    task: dict


def test_a_step_gets_its_rule_from_the_files_that_it_was_compiled_with(write, code):
    write("keep-best/scripts/rules.py", "def keep(call):\n    return {'better': True}\n")
    skill = {"version": "1.0.0", "fingerprint": code.folders.fingerprint("keep-best")}
    step = Step("keep-best/keep", skill, {"function": "scripts/rules.py:keep"})
    assert skill_rules(code)(step)(None) == {"better": True}
    write("keep-best/scripts/rules.py", "def keep(call):\n    return {'better': False}\n")
    assert "Compile it again" in refused(skill_rules(code), step)
