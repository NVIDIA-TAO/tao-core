# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``catalog`` action (``CvService.catalog``) tells an agent what a request on the site may
name: beside the model bindings, the workflows (the catalog's workflow rows) and the gears (what
each addresses, its default workflow, its guide), both read from the installed describe
documents. On the toy site (``toy_site_support``): a gear's rows are there while its image is
installed and gone once it is removed.
"""

from collections.abc import Iterator
from typing import Any

import pytest
from toy_site_support import BINDING, TOY, TOY_SYSTEM, ToyGateway

from khai.core.cv.workflows.declarations import builtin
from khai.core.cv.workflows.declarations import installed as install_declarations

PROFILE = "embedding.retrieval.v1"  # the toy model's task profile
OTHER_PROFILE = "segmentation.semantic.v1"
WORKFLOW_KEYS = frozenset(
    {"id", "name", "description", "gears", "dataset_roles", "settings", "required_settings", "models"}
)
GEAR_KEYS = ("addresses", "workflow", "guide")


@pytest.fixture
def gateway(tmp_path) -> Iterator[ToyGateway]:
    """A gateway with its model image alone, in a process that has loaded no gear's declarations."""
    with install_declarations(builtin()):
        yield ToyGateway(tmp_path / "site")


def catalog(gateway: ToyGateway, task_profile: str | None = None) -> dict[str, Any]:
    with gateway.service() as service:
        return service.catalog(task_profile)


def test_a_site_without_a_gear_lists_no_workflow_and_no_gear(gateway):
    listed = catalog(gateway)

    assert (listed["workflows"], listed["gears"]) == ([], [])
    assert [row["id"] for row in listed["models"]] == [BINDING]


def test_an_installed_gears_workflows_are_rows_that_name_the_gear(gateway):
    gateway.install(TOY)

    rows = {row["id"]: row for row in catalog(gateway)["workflows"]}

    declared = TOY.document()["capabilities"]["gears"]["toy_gear"]["workflows"]
    assert sorted(rows) == sorted(declared)
    assert {tuple(row["gears"]) for row in rows.values()} == {("toy_gear",)}


def test_a_workflow_row_says_what_a_request_needs_to_name_it(gateway):
    gateway.install(TOY)

    row = next(row for row in catalog(gateway)["workflows"] if row["id"] == "toy_count_flow")

    declared = TOY.document()["capabilities"]["gears"]["toy_gear"]["workflows"]["toy_count_flow"]
    assert WORKFLOW_KEYS <= set(row)
    assert (row["name"], row["description"]) == (declared["title"], declared["description"])
    assert (row["settings"], row["dataset_roles"]) == (declared["settings"], ["proxy"])
    assert row["models"] == [BINDING]


def test_each_installed_gear_is_described_by_its_gear_yaml(gateway):
    gateway.install(TOY)
    gateway.install(TOY_SYSTEM)

    gears = catalog(gateway)["gears"]

    declared = [
        next(iter(image.document()["capabilities"]["gears"].values()))["gear"]
        for image in (TOY, TOY_SYSTEM)
    ]
    assert [gear["addresses"] for gear in gears] == [["task"], ["system"]]
    assert gears == [{"gear": gear["name"]} | {key: gear[key] for key in GEAR_KEYS} for gear in declared]


def test_a_removed_gears_rows_are_gone(gateway):
    gateway.install(TOY)
    gateway.install(TOY_SYSTEM)

    gateway.remove(TOY)
    listed = catalog(gateway)

    assert [row["id"] for row in listed["workflows"]] == ["toy_system_flow"]
    assert [gear["gear"] for gear in listed["gears"]] == ["toy_system_gear"]


def test_a_task_profile_keeps_the_workflows_its_bindings_can_run(gateway):
    gateway.install(TOY)

    own, other = catalog(gateway, PROFILE), catalog(gateway, OTHER_PROFILE)

    assert len(own["workflows"]) == len(catalog(gateway)["workflows"])
    assert (other["models"], other["workflows"]) == ([], [])
    assert other["gears"] == own["gears"]
