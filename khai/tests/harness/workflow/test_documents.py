# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The YAML of workflow files and step cards: how a value is read, what is refused, and how a file is
written."""

import pytest

from khai.core.errors import ValidationError
from khai.harness.workflow.documents import LARGE, MAX_BYTES, read_yaml, write_yaml

ONE = {"x": 1}


def refused(text):
    """Why a file is refused."""
    with pytest.raises(ValidationError) as failed:
        read_yaml(text, "workflow.yaml")
    assert failed.value.code == "invalid_yaml"
    return failed.value.message


# ---- reading -----------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "text, value",
    [
        ("{on: [worker_lost], off: no, yes: y}", {"on": ["worker_lost"], "off": "no", "yes": "y"}),
        ("[true, False, null, ~, ]", [True, False, None, None]),
        ("[1, -2, 1e-4, 0.5, .5, 1_000]", [1, -2, 1e-4, 0.5, 0.5, "1_000"]),
        ("[2026-12-24, 12:30, 0x10]", ["2026-12-24", "12:30", "0x10"]),
        ("{a: &one {x: 1}, b: *one, c: {<<: *one, y: 2}}", {"a": ONE, "b": ONE, "c": {**ONE, "y": 2}}),
        ("a:\n", {"a": None}),
    ],
    ids=["on is a word", "true and null", "numbers", "dates are text", "anchors", "nothing"],
)
def test_plain_values_are_read_by_the_rules_of_yaml_1_2(text, value):
    assert read_yaml(text, "workflow.yaml") == value


def test_a_mistake_is_told_with_its_line():
    text = refused("a: 1\nb: [1, 2\nc: 3\n")
    assert text.startswith("workflow.yaml is not valid YAML at line 3, column 2: ")


def test_the_same_name_twice_is_refused():
    """The first value would be lost without a word."""
    text = refused("steps:\n  - id: a\n    uses: x\n    uses: y\n")
    assert text == 'workflow.yaml is not valid YAML at line 4, column 5: "uses" is there twice'
    assert "a key must be plain text" in refused("{[1, 2]: 3}")


@pytest.mark.parametrize("text", ["!!python/object/apply:os.system [ls]", "a: !anything 1"])
def test_a_file_builds_plain_values_only(text):
    assert "is not valid YAML" in refused(text)


def test_a_small_file_cannot_become_a_huge_one():
    assert "is larger than" in refused("a: " + "x" * MAX_BYTES)
    levels = ["a0: &a0 [x, x, x, x, x, x, x, x, x, x]"]
    levels += [f"a{n}: &a{n} [{', '.join([f'*a{n - 1}'] * 10)}]" for n in range(1, 8)]
    assert "unfolds into more than" in refused("\n".join(levels))
    assert "recursive" in refused("&all {inside: *all}")


# ---- writing -----------------------------------------------------------------------------------------------
def test_a_written_file_keeps_the_order_and_is_read_as_the_same_value():
    value = {"kind": "Workflow", "a": {"on": ["x"], "when": "no"}, "text": "two\nlines", "empty": None}
    text = write_yaml(value, comment="Made by KHAI.\nDo not change it.")
    assert text.startswith("# Made by KHAI.\n# Do not change it.\nkind: Workflow\n")
    assert read_yaml(text, "workflow.yaml") == value


def test_a_large_value_that_many_places_hold_is_written_once():
    """The settings of a model have hundreds of lines, and each step that runs it has them."""
    settings = {"layers": {f"layer-{number}": number for number in range(LARGE)}}
    value = {"train": {"config": settings}, "evaluate": {"config": settings}}
    text = write_yaml(value)
    assert text.count("layer-7:") == 1 and text.count("&id") == 1 and text.count("*id") == 1
    assert read_yaml(text, "workflow.yaml") == value


def test_a_small_value_is_written_where_it_is_used():
    """A reader does not have to look it up."""
    small = {"max_attempts": 2, "on": ["worker_lost"]}
    text = write_yaml({"a": {"retry": small}, "b": {"retry": small}, "c": [small["on"], small["on"]]})
    assert "&" not in text and "*" not in text and text.count("max_attempts: 2") == 2
