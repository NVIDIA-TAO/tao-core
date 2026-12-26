# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""References of the workflow files: what they may look like and how their values are put in."""

import pytest

from khai.core.errors import ValidationError
from khai.core.workflow.references import (
    Reference,
    fill,
    fill_known,
    has_reference,
    look_up,
    reference_problems,
    references,
    whole,
)

SCOPE = {
    "plan": {"rounds": 2, "model": "siglip2-pas", "data": {"proxy": "/data/proxy"}},
    "steps": {"gap": {"outputs": {"gaps": {"failures": [{"id": "f1"}, {"id": "f2"}]}, "ledger": None}}},
    "loop": {"round": 3},
}


def test_every_reference_is_found_in_order():
    value = {"a": "${plan.rounds}", "b": ["x ${loop.round} ${plan.model}", {"c": 5}], "d": None}
    assert [str(reference) for reference in references(value)] == [
        "${plan.rounds}",
        "${loop.round}",
        "${plan.model}",
    ]
    assert has_reference(value) and not has_reference({"a": "plain", "b": 1})


@pytest.mark.parametrize(
    "text",
    [
        "${plan.rounds + 1}",
        "${}",
        "${plan}",
        "${elsewhere.x}",
        "${plan..x}",
        "${ plan.rounds }",
        "${plan.rounds",
    ],
)
def test_a_reference_is_a_plain_path_from_a_known_source(text):
    with pytest.raises(ValidationError, match=r"\$\{"):
        list(references(text))
    assert len(reference_problems({"a": [text], "b": "${plan.rounds}"})) == 1


def test_whole_is_one_reference_and_nothing_around_it():
    assert whole("${steps.gap.outputs.gaps}") == Reference("steps", ("gap", "outputs", "gaps"))
    assert whole("round-${loop.round}") is None
    assert whole(5) is None


def test_look_up_goes_through_mappings_and_lists_and_ends_empty():
    gaps = SCOPE["steps"]["gap"]["outputs"]["gaps"]
    assert look_up(gaps, ("failures", "1", "id")) == "f2"
    assert look_up(gaps, ("failures", "2", "id")) is None
    assert look_up(gaps, ("missing", "x")) is None
    assert look_up(None, ("x",)) is None


def test_fill_keeps_the_type_of_a_whole_reference_and_writes_the_others_as_text():
    template = {
        "rounds": "${plan.rounds}",
        "name": "round-${loop.round} of ${plan.model}",
        "gaps": "${steps.gap.outputs.gaps}",
        "literal": [1, True, "x"],
    }
    assert fill(template, SCOPE) == {
        "rounds": 2,
        "name": "round-3 of siglip2-pas",
        "gaps": {"failures": [{"id": "f1"}, {"id": "f2"}]},
        "literal": [1, True, "x"],
    }


def test_fill_leaves_out_what_is_empty_and_uses_the_fallback():
    template = {
        "ledger": "${steps.gap.outputs.ledger}",
        "list": ["${steps.gap.outputs.ledger}", "${plan.rounds}"],
        "used": {"value": "${steps.gap.outputs.ledger.used}", "or": 0.0},
        "kept": {"value": "${plan.rounds}", "or": 9},
    }
    assert fill(template, SCOPE) == {"list": [2], "used": 0.0, "kept": 2}


def test_fill_refuses_text_around_an_empty_value():
    with pytest.raises(ValidationError) as refused:
        fill("round-${steps.gap.outputs.ledger}", SCOPE)
    assert refused.value.code == "empty_reference"


def test_fill_puts_in_what_given_makes_of_each_value():
    scope = {"inputs": {"pool": {"uri": "file:///x", "role": "pool"}, "top": 5}}
    template = {
        "whole": "${inputs.pool}",
        "in text": "--pool=${inputs.pool}",
        "part": "${inputs.pool.role}",
        "number": "--top=${inputs.top}",
        "none": "${inputs.other}",
    }

    def given(reference, value):
        return f"/files/{reference.path[-1]}" if isinstance(value, dict) else value

    assert fill(template, scope, given=given) == {
        "whole": "/files/pool",
        "in text": "--pool=/files/pool",
        "part": "pool",
        "number": "--top=5",
    }


def test_fill_known_puts_in_only_the_sources_it_is_given():
    template = {
        "rounds": "${plan.rounds}",
        "missing": "${plan.patience}",
        "later": "${steps.gap.outputs.gaps}",
        "text": "${plan.model} in round ${loop.round}",
    }
    assert fill_known(template, {"plan": SCOPE["plan"]}) == {
        "rounds": 2,
        "missing": None,
        "later": "${steps.gap.outputs.gaps}",
        "text": "siglip2-pas in round ${loop.round}",
    }
