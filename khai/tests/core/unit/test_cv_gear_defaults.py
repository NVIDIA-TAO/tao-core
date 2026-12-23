# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A gear's own defaults: declared in its ``gear.yaml`` (``defaults: {values, schema}``), read
through ``Declarations.gear_defaults`` with the site's overrides of them, which the CV defaults
keep under one generic key (``gears.<gear name>.<key>``). The toy gears here are no gear of any
repo: tao-khai reads their values from the documents alone.
"""

import pytest

from khai.core.cv.defaults import GEARS, load
from khai.core.cv.workflows.declarations import Declarations

SPLIT_SCHEMA = {
    "type": "object",
    "minProperties": 1,
    "additionalProperties": {"type": "number", "minimum": 0, "maximum": 1},
}
SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["budget_splits", "checks"],
    "properties": {
        "budget_splits": SPLIT_SCHEMA,
        "checks": {"type": "integer", "minimum": 1},
        "labels": {"type": "array", "items": {"type": "string"}},
    },
}
SPLIT = {"toy_work": 0.7, "toy_spare": 0.3}
UNFIT = "does not fit the gear's defaults.schema"


def gear(name: str, values: dict) -> dict:
    """One ``capabilities.gears`` entry: a ``gear.yaml`` that declares ``values`` as its defaults."""
    declared = {"name": name, "title": name, "defaults": {"values": values, "schema": SCHEMA}}
    return {"gear": declared}


def declared(split: dict = SPLIT) -> Declarations:
    """Two toy gears with defaults (the first one's split is ``split``), a gear without any and
    an image-only entry (no ``gear.yaml``)."""
    gears = {
        "toy_gear": gear("toy_gear", {"budget_splits": split, "checks": 2}),
        "other_gear": gear("other_gear", {"budget_splits": {"only": 1.0}, "checks": 5}),
        "plain_gear": {"gear": {"name": "plain_gear", "title": "Plain"}},
        "toy_image": {},
    }
    return Declarations.model_validate({"gears": gears})


def test_a_gears_defaults_are_the_values_its_document_declares():
    assert declared().gear_defaults("toy_gear") == {"budget_splits": SPLIT, "checks": 2}
    assert declared().gear_defaults("other_gear")["budget_splits"] == {"only": 1.0}


def test_another_document_gives_another_split_with_the_same_code():
    changed = {"toy_work": 0.4, "toy_spare": 0.6}

    assert declared(changed).gear_defaults("toy_gear")["budget_splits"] == changed


def test_the_values_read_are_a_copy():
    declarations = declared()
    declarations.gear_defaults("toy_gear")["budget_splits"]["toy_work"] = 0.0

    assert declarations.gear_defaults("toy_gear")["budget_splits"] == SPLIT


@pytest.mark.parametrize("name", ["train", "plain_gear", "toy_image", None])
def test_a_name_that_is_no_gear_with_defaults_has_none(name):
    """A stage of steps that are no gear's is named after its workflow: it has no gear defaults,
    whatever the site overrides for the gears."""
    overrides = {"toy_gear": {"checks": 4}}

    assert declared().gear_defaults(name, overrides) == {}


def test_a_site_override_replaces_the_value_of_its_key_whole():
    overrides = {"toy_gear": {"budget_splits": {"only": 1.0}}, "other_gear": {"checks": 9}}

    merged = declared().gear_defaults("toy_gear", overrides)

    assert merged == {"budget_splits": {"only": 1.0}, "checks": 2}  # no part of the declared split stays
    assert declared().gear_defaults("other_gear", overrides)["checks"] == 9


def test_an_override_may_set_a_key_the_schema_knows_and_the_values_leave_out():
    merged = declared().gear_defaults("toy_gear", {"toy_gear": {"labels": ["a"]}})

    assert merged["labels"] == ["a"]


def test_the_site_overrides_are_checked_against_the_installed_gears():
    declared().check_gear_overrides({})
    declared().check_gear_overrides({"toy_gear": {"checks": 3}, "other_gear": {"budget_splits": SPLIT}})


@pytest.mark.parametrize("name", ["absent_gear", "plain_gear", "toy_image"])
def test_an_override_for_a_gear_that_declares_no_defaults_is_refused(name):
    """Naming the gear and the gears that do declare defaults."""
    with pytest.raises(ValueError) as refused:
        declared().check_gear_overrides({name: {"checks": 3}})

    assert str(refused.value) == (
        f"gears.{name}: no installed gear of that name declares defaults (gear.yaml defaults);"
        " the gears that do are ['other_gear', 'toy_gear']"
    )


@pytest.mark.parametrize(
    ("values", "issue"),
    [
        ({"checks": 0}, f"checks {UNFIT} (minimum)"),
        ({"budget_splits": {"toy_work": 2}}, f"budget_splits.toy_work {UNFIT} (maximum)"),
        ({"budget_splits": {}}, f"budget_splits {UNFIT} (minProperties)"),
        ({"chekcs": 3}, f"chekcs {UNFIT} (additionalProperties)"),
    ],
)
def test_a_value_the_gears_schema_refuses_is_refused(values, issue):
    """Where the overrides are checked and where the gear's defaults are read, with the same
    error: the gear, the key and the schema issue."""
    for call in (
        lambda: declared().check_gear_overrides({"toy_gear": values}),
        lambda: declared().gear_defaults("toy_gear", {"toy_gear": values}),
    ):
        with pytest.raises(ValueError) as refused:
            call()
        assert str(refused.value) == f"gears.toy_gear: {issue}"


def test_a_site_may_give_an_empty_method_override_but_not_an_undeclared_module():
    configured = declared()
    empty = configured.gear_defaults("toy_gear", {"toy_gear": {"methods": {}}})
    assert empty == configured.gear_defaults("toy_gear")
    for call in (configured.check_gear_overrides, lambda value: configured.gear_defaults("toy_gear", value)):
        with pytest.raises(ValueError, match=r"gears.toy_gear.methods.unknown.*declares no default method"):
            call({"toy_gear": {"methods": {"unknown": "choice"}}})


def test_the_cv_defaults_keep_a_sites_gear_overrides_as_given():
    """They are checked against the gear's schema where its documents are installed, not here."""
    overrides = {"toy_gear": {"budget_splits": {"only": 1.0}}, "absent_gear": {"anything": [1]}}

    assert load()[GEARS] == {}
    assert load({GEARS: overrides})[GEARS] == overrides


@pytest.mark.parametrize(
    ("old", "key"),
    [
        (
            {"planner": {"deployment": {"budget_splits": {"toy_gear": SPLIT}}}},
            "planner.deployment.budget_splits is not a value of this document"
            ".*Override it under gears.<gear name>.budget_splits",
        ),
        (
            {"limits": {"student_id_chars": 32}},
            "limits.student_id_chars is not a value of this document"
            ".*Override it under gears.<gear name>.student_id_chars",
        ),
        (
            {"planner": {"datasets": {"embedding_roles": ["proxy"]}}},
            "planner.datasets.embedding_roles is not a value of this document"
            ".*Override it under gears.<gear name>.embedding_roles",
        ),
    ],
)
def test_the_override_key_a_gears_value_had_before_is_refused_naming_the_new_key(old, key):
    with pytest.raises(ValueError, match=key):
        load(old)
