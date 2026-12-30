# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plain values under their rules, and which of them are the same."""

import pytest

from khai.core.workflow.values import same, shown, value_problem


@pytest.mark.parametrize(
    "value, rule, expected",
    [
        (3, {"type": "integer", "min": 1, "max": 3}, None),
        (1, {"type": "integer", "min": 1, "max": 3}, None),
        (3.5, {"type": "integer"}, "must be a whole number, not 3.5"),
        (True, {"type": "number"}, "must be a number, not true"),
        (1, {"type": "boolean"}, "must be true or false, not 1"),
        ({}, {"type": "array"}, "must be a list, not {}"),
        ("c", {"type": "string", "enum": ["a", "b"]}, "must be one of a, b, not c"),
        (0, {"type": "integer", "min": 1}, "must be at least 1, not 0"),
        (9, {"type": "integer", "max": 3}, "must be at most 3, not 9"),
        ({"any": "thing"}, {"format": "khai.selection"}, None),
        ([1], {"type": "json"}, None),
    ],
)
def test_a_value_fits_its_rule_or_the_message_says_why_not(value, rule, expected):
    assert value_problem(value, rule) == expected


@pytest.mark.parametrize(
    "one, other, equal",
    [
        (1, 1.0, True),
        (1, True, False),
        (0, False, False),
        ({"a": [1, 2]}, {"a": (1.0, 2)}, True),
        ({"a": 1}, {"a": 1, "b": None}, False),
        ([1, 2], [2, 1], False),
        ("a", "a", True),
        (None, None, True),
        (None, 0, False),
    ],
)
def test_values_are_the_same_when_their_json_is(one, other, equal):
    assert same(one, other) is equal and same(other, one) is equal


def test_a_long_value_is_cut_off_in_a_message():
    assert shown(False) == "false" and shown("x" * 80) == "x" * 80
    assert shown("x" * 81) == "x" * 79 + "…" and shown("abcdef", 4) == "abc…"
