# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Master skills: what the front matter of one says, and the mistakes that are found in it."""

import copy

import pytest

from khai.core.errors import ValidationError
from khai.core.workflow.masters import is_master, parse_master

DIGEST = "sha256:" + "a" * 64
POSE = {
    "name": "pose-finetune",
    "description": "Fine-tune a pose model\nand score it.",
    "images": {"pose": "ghcr.io/example/pose:v1.2", "tools": f"example/tools@{DIGEST}"},
    "asks": {
        "start_checkpoint": {"format": "pose-heads", "description": "The model to start from"},
        "data": {"images": "folder", "train_list": "file"},
        "epochs": {"type": "integer", "min": 1, "max": 50, "default": 5},
        "note": {"type": "string", "required": False},
        "seed": "integer",
    },
}


def read(has_workflow=True, **changes):
    return parse_master({**copy.deepcopy(POSE), **changes}, has_workflow)


def mistakes(has_workflow=True, **changes):
    with pytest.raises(ValidationError) as refused:
        read(has_workflow, **changes)
    assert refused.value.code == "invalid_master_skill"
    return list(refused.value.detail["problems"])


# ---- what it says ------------------------------------------------------------------------------------------
def test_a_master_skill_says_its_images_and_what_the_user_is_asked():
    master = read()
    assert (master.name, master.description) == ("pose-finetune", "Fine-tune a pose model and score it.")
    assert (master.images, master.models, master.gear, master.code) == (POSE["images"], {}, None, None)
    assert master.asks == {
        "start_checkpoint": {"format": "pose-heads", "description": "The model to start from"},
        "data.images": {"format": "folder"},
        "data.train_list": {"format": "file"},
        "epochs": {"type": "integer", "min": 1, "max": 50, "default": 5},
        "note": {"type": "string", "required": False},
        "seed": {"type": "integer"},
    }


def test_a_skill_is_a_master_skill_when_it_has_a_workflow_or_one_of_the_fields():
    plain = {"name": "plan-command", "description": "How to talk."}
    assert not is_master(plain, has_workflow=False)
    assert is_master(plain, has_workflow=True)
    for name in ("images", "models", "asks", "steps", "gear", "code"):
        assert is_master({**plain, name: None}, has_workflow=False)


def test_a_workflow_file_alone_makes_a_master_skill():
    master = parse_master({"name": "pose", "description": "Score."}, has_workflow=True)
    assert (master.images, master.asks, master.steps, master.is_composed) == ({}, {}, (), False)


def test_a_gear_can_have_code():
    master = read(gear="pose", code="gear.py", models={"foundationpose": "pose"})
    assert (master.gear, master.code, master.models) == ("pose", "gear.py", {"foundationpose": "pose"})


# ---- the steps ---------------------------------------------------------------------------------------------
def test_without_a_workflow_file_it_says_which_step_cards_there_are():
    master = read(has_workflow=False, steps=["pose-train", "pose-tools/score"])
    assert (master.steps, master.is_composed) == (("pose-train", "pose-tools/score"), True)
    assert mistakes(has_workflow=False) == [
        "steps: is missing. Without a workflow.yaml it says which step cards a plan may use"
    ]
    assert mistakes(steps=["pose-train"]) == [
        "steps: workflow.yaml says which steps there are. Leave one of the two out"
    ]


def test_the_plan_supervisor_can_ask_for_whole_rounds():
    steps = {"has_workflow": False, "steps": ["pose-train"]}
    assert read(**steps, asks={"rounds": {"type": "integer", "min": 1, "max": 5}}).asks["rounds"]["max"] == 5
    for rounds in ("number", "file", {"a": "integer"}):
        assert mistakes(**steps, asks={"rounds": rounds}) == [
            "asks.rounds: must be an integer: it is the number of rounds of the loop"
        ]


# ---- the images --------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "address",
    [
        "ghcr.io/nvidia-tao/tao-pytorch:v1.0",
        "localhost:5000/tools:latest",
        "python:3.12-slim",
        f"ghcr.io/nvidia-tao/tao-pytorch@{DIGEST}",
        f"ghcr.io/nvidia-tao/tao-pytorch:v1.0@{DIGEST}",
    ],
)
def test_an_image_has_its_full_address(address):
    assert read(images={"pytorch": address}).images == {"pytorch": address}


@pytest.mark.parametrize(
    "address",
    [
        "ghcr.io/nvidia-tao/tao-pytorch",  # which version of it?
        "ghcr.io/nvidia-tao/tao-pytorch@sha256:abc",
        "https://ghcr.io/nvidia-tao/tao-pytorch:v1.0",
        "ghcr.io/Tools/one:v1",
        "tools:v1 --privileged",
        "tools:v1\n",
        "-v:v1",
        "",
        None,
        3,
    ],
)
def test_another_address_is_refused(address):
    [problem] = mistakes(images={"pytorch": address})
    assert problem.startswith("images.pytorch")


# ---- mistakes ----------------------------------------------------------------------------------------------
def test_a_field_that_there_is_not_is_refused():
    [problem] = mistakes(uses=["pose-train"])
    assert problem == (
        'there is no field "uses" here (the fields are: asks, code, description, gear, images, models, name,'
        " steps)"
    )


@pytest.mark.parametrize("gear", ["Pose", "pose-2", "pose gear", "", 3])
def test_a_gear_has_a_name_that_a_plan_can_count(gear):
    """The second search of a plan is ``hpo-2``."""
    [problem] = mistakes(gear=gear)
    assert problem.startswith("gear")


@pytest.mark.parametrize("code", ["/gear.py", "../gear.py", "gear", "scripts/../../gear.py", "my-gear.py"])
def test_the_code_is_a_python_file_of_the_skill(code):
    [problem] = mistakes(gear="pose", code=code)
    assert problem.startswith("code")


def test_only_a_gear_has_code():
    assert mistakes(code="gear.py") == ["code: only a gear has it. Say with gear: what its name is in a plan"]


@pytest.mark.parametrize(
    "value, expected",
    [
        ({}, "asks.x: must not be empty"),
        (None, "asks.x: must be one word, such as folder or integer, or a rule with a type or a format"),
        ("", "asks.x: must be one word, such as folder or integer, or a rule with a type or a format"),
        ({"a": {"b": "file"}}, "asks.x.a: a group of questions cannot have another group in it"),
        (
            {"a": 3},
            "asks.x.a: must be one word, such as folder or integer, or a rule with a type or a format",
        ),
        ({"type": "integer", "format": "file"}, "asks.x: a question must have either a type or a format"),
        ({"min": 1, "max": 3}, "asks.x: a question must have either a type or a format"),
        ({"format": "file", "enum": ["a"]}, "asks.x.enum: only a question with a type can have it"),
        ({"type": "string", "min": 1}, "asks.x.min: only a number can have it"),
        ({"type": "integer", "enum": [1, "two"]}, "asks.x.enum: must be a whole number, not two"),
        ({"type": "integer", "max": 3, "default": 4}, "asks.x.default: must be at most 3, not 4"),
        ({"type": "string", "enum": ["a"], "default": "b"}, "asks.x.default: must be one of a, not b"),
        (
            {"format": "folder", "default": "data"},
            "asks.x.default: must be the full path of a file or a folder of this site",
        ),
        (
            {"type": "integer", "default": 1, "required": False},
            "asks.x: a question with a default is never empty, so drop required",
        ),
    ],
)
def test_a_wrong_question_is_refused(value, expected):
    assert mistakes(asks={"x": value}) == [expected]


def test_a_wrong_field_of_a_question_names_the_right_ones():
    (found,) = mistakes(asks={"x": {"type": "integer", "maximum": 3}})
    assert found.startswith('asks.x: there is no field "maximum" here (the fields are: default, ')


def test_a_question_needs_a_name_that_a_workflow_file_can_use():
    wrong = "a question has a name of letters, digits, - and _, and it starts with a letter"
    assert mistakes(asks={"a.b": "file", "data": {"9x": "file"}}) == [
        f"asks.a.b: {wrong}",
        f"asks.data.9x: {wrong}",
    ]


def test_all_mistakes_are_listed_at_once():
    found = mistakes(owner="me", images={"pose": "pose"}, asks={"epochs": {"min": 1}, "a b": "file"})
    assert [one.partition(":")[0] for one in found[:2]] == [found[0].partition(":")[0], "images.pose"]
    assert '"owner"' in found[0]
    assert found[2:] == [
        "asks.epochs: a question must have either a type or a format",
        "asks.a b: a question has a name of letters, digits, - and _, and it starts with a letter",
    ]


def test_a_file_can_have_a_default():
    master = read(asks={"model": {"format": "file", "default": "/models/start.pth"}})
    assert master.asks["model"]["default"] == "/models/start.pth"
