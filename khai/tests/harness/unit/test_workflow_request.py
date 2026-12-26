# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A request's ``workflow`` is a predefined workflow's id, ``{"intent": {...}}`` alone, or a workflow config
with its ``id``: a draft refuses another object (as an agent may write it) naming the shape it meant,
rather than failing inside the planner."""

import pytest
from harness_support import site, task

from khai.core.cv.schema.request import Request
from khai.core.errors import ValidationError
from khai.harness.cv.task import PlanCompiler


def refused(workflow):
    """The issues a draft of a task with ``workflow`` is refused with (``invalid_intent``)."""
    with pytest.raises(ValidationError) as caught:
        PlanCompiler(site()).draft(task(workflow=workflow))
    assert caught.value.code == "invalid_intent"
    return " ".join(caught.value.info.to_dict()["details"]["issues"])


def test_an_intent_with_other_fields_beside_it_says_to_move_them():
    issues = refused({"intent": {"analyze": True}, "iterations": 3})
    assert 'an intent is {"intent": {...}} alone; move iterations out of the workflow' in issues


def test_intent_fields_not_wrapped_in_intent_say_to_wrap_them():
    issues = refused({"analyze": True, "evaluate": True})
    assert 'wrap the steps in intent: {"intent": {analyze, evaluate: ...}}' in issues


def test_a_settings_block_inside_the_workflow_says_to_put_it_at_the_top_level():
    issues = refused({"deft_mining": {"iterations": 3}})
    assert "give the predefined workflow's id as text (workflow: deft_mining)" in issues
    assert "not inside the workflow" in issues


@pytest.mark.parametrize("workflow", [{"name": "deft_mining"}, {"id": "", "rounds": 2}, {"id": 3}])
def test_any_other_object_without_an_id_names_every_accepted_shape(workflow):
    issues = refused(workflow)
    assert "is neither an intent" in issues
    assert "deft_mining" in issues


def test_a_predefined_workflow_and_an_intent_are_still_drafted():
    assert PlanCompiler(site()).draft(task(workflow="deft_mining"))["task"]["workflow"] == "deft_mining"
    composed = PlanCompiler(site()).draft(task(workflow={"intent": {"evaluate": True, "analyze": True}}))
    assert composed["task"]["workflow"]["id"].startswith("user_")


@pytest.mark.parametrize(
    ("block", "value", "what"),
    [
        ("gears", {"hpo": {"trials": 4}}, "other gears than the Data Gear"),
        (
            "extra_steps",
            [{"uses": "label-check", "purpose": "Check the captions"}],
            "steps of its own skills",
        ),
    ],
)
def test_only_plans_that_run_as_workflows_have_more_than_the_data_gear_of_khai(block, value, what):
    with pytest.raises(ValidationError) as caught:
        PlanCompiler(site()).draft(task(**{block: value}))
    site_ = 'a site that runs its plans as workflows ("plans": "workflows" in its site.json)'
    assert caught.value.info.to_dict()["details"]["issues"] == [f"{block}: only {site_} can run {what}"]


def test_the_request_check_refuses_a_workflow_object_without_an_id():
    """Below the draft (another caller of the request schema), the check refuses it too."""
    with pytest.raises(ValueError, match="your own workflow config with its text 'id'"):
        request = {"schema_version": 1, "workflow": {"name": "x"}, "task": "t", "data": {"proxy": "/d"}}
        Request.check(request, "request")
