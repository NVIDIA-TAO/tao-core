# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run-local method choices use image contracts, not a fixed vocabulary or shared mutable defaults."""

from copy import deepcopy

import pytest

from khai.core.cv.resolved import Uses, method_choices, resolve
from khai.core.errors import ValidationError

MODULE = "example-plugin-module"
CONTRACTS = {
    f"{MODULE}.first": {
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["limit"],
            "properties": {"limit": {"type": "integer", "minimum": 1}},
        },
        "defaults": {"limit": 2},
    },
    f"{MODULE}.second": {
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["ratio"],
            "properties": {"ratio": {"type": "number", "minimum": 0, "maximum": 1}},
        },
        "defaults": {"ratio": 0.5},
    },
}
DEFAULTS = {"methods": {MODULE: {"default": "first", "first": {"limit": 4}}}}


def test_run_methods_resolve_from_the_selected_plugins_contract_without_changing_the_site():
    before = deepcopy(DEFAULTS)
    choices = method_choices(DEFAULTS, {MODULE: {"name": "second"}}, CONTRACTS)
    assert choices == {MODULE: {"name": "second", "params": {"ratio": 0.5}}}
    assert DEFAULTS == before
    assert resolve(DEFAULTS, Uses((MODULE,)), methods=CONTRACTS)["options"]["methods"] == {
        MODULE: {"name": "first", "params": {"limit": 4}}
    }


def test_a_run_choice_is_preserved_in_jobs_but_step_configuration_can_specialize_it():
    choices = method_choices(
        DEFAULTS, {MODULE: {"name": "first", "params": {"limit": 8}}}, CONTRACTS
    )
    assert resolve(DEFAULTS, Uses((MODULE,)), methods=CONTRACTS, choices=choices)["options"] == {
        "methods": {MODULE: {"name": "first", "params": {"limit": 8}}}
    }
    specialized = resolve(
        DEFAULTS, Uses((MODULE,)), {"configuration": {"limit": 6}},
        methods=CONTRACTS, choices=choices,
    )
    assert specialized["options"]["methods"][MODULE]["params"] == {"limit": 6}
    assert choices[MODULE]["params"] == {"limit": 8}


@pytest.mark.parametrize("spec", [
    {"name": "missing"},
    {"name": "first", "params": {"limit": 0}},
    {"name": "second", "params": {"limit": 3}},
])
def test_unknown_or_invalid_request_methods_are_refused(spec):
    with pytest.raises(ValidationError):
        method_choices(DEFAULTS, {MODULE: spec}, CONTRACTS)
