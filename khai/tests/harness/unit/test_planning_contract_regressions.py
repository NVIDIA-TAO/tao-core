# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Planning from discovered defaults without repair calls or promised outcomes."""

import copy
import json
from unittest import mock

import pytest
from harness_support import TEACHER_A, judgment, task, teacher
from jsonschema import Draft202012Validator

from khai.core.errors import ValidationError
from khai.harness.agents.khai_cv_tool import _input_schema
from khai.harness.cv.defaults import SiteDefaults
from khai.harness.cv.loop.actions import ACTIONS
from khai.harness.cv.registries.catalog import entries
from khai.harness.cv.task import PlanCompiler


def _defaults():
    return SiteDefaults(
        {
            "request": {
                "deployment": {"device": "local", "runtime": "trt", "precision": "fp16"},
                "budget": {"gpu_hours": 8},
            }
        }
    )


def test_first_draft_discovers_configured_workflow_and_preserves_user_locations(harness):
    compiler = PlanCompiler(harness.context, _defaults())
    discovery = compiler.input_requirements("segmentation.semantic.v1")
    assert discovery["defaults"]["workflow"] == "deft_mining"
    assert discovery["required_without_default"] == []
    workflow = discovery["defaults"]["workflow"]
    partial = {
        "model": {"id": TEACHER_A},
        "data_root": "/datasets/pas user data",
        "kpi": {"objectives": [{"metric": "miou", "target": 0.913}]},
        "deployment": {"runtime": "trt"},
        "budget": {"gpu_hours": 3.5},
        workflow: {"iterations": 2},
    }
    tool_schema = _input_schema(ACTIONS["task-draft"])
    Draft202012Validator(tool_schema).validate({"task": partial, "provided": []})
    assert "$ref" not in json.dumps(tool_schema)
    original = copy.deepcopy(partial)
    draft = compiler.draft(partial)
    assert partial == original
    assert draft["task"]["schema_version"] == 1
    assert draft["task"]["workflow"] == workflow
    assert draft["task"][workflow]["iterations"] == 2
    assert draft["task"]["deployment"]["device"] == "local"
    assert draft["task"]["budget"]["gpu_hours"] == 3.5
    assert draft["task"]["kpi"]["objectives"][0]["target"] == 0.913
    assert draft["task"]["data"]["proxy"]["uri"] == "/datasets/pas user data/proxy"
    assert any("the data gear's declared workflow" in note for note in draft["defaults_applied"])


def test_discovery_does_not_invent_device_and_validation_still_requires_it(harness):
    compiler = PlanCompiler(harness.context)
    assert "deployment.device" in compiler.input_requirements()["required_without_default"]
    incomplete = task(deployment={"runtime": "trt"})
    with pytest.raises(ValidationError) as error:
        compiler.draft(incomplete)
    assert error.value.code == "invalid_task"
    assert any("device" in issue for issue in error.value.detail["issues"])


def test_workflow_resolution_uses_context_and_site_priority_not_a_hardcoded_choice(harness):
    context = harness.context
    declared = {"a_gear": {"addresses": ["task"], "workflow": "deft"}}
    with mock.patch("khai.harness.cv.defaults.offered_gears", return_value=declared):
        assert PlanCompiler(context).input_requirements()["defaults"]["workflow"] == "deft"
        own = SiteDefaults({"request": {"workflow": "deft_mining"}})
        assert PlanCompiler(context, own).input_requirements()["defaults"]["workflow"] == "deft_mining"
    given = own.complete({"workflow": "unknown"}, context)
    assert given.task["workflow"] == "unknown"
    with pytest.raises(ValidationError):
        PlanCompiler(context, own).draft(task(workflow="unknown"))


def test_discovery_uses_profile_defaults_and_does_not_expose_method_configuration(harness):
    defaults = SiteDefaults(
        {
            "request": {
                "deployment": {"device": "global", "runtime": "trt"},
                "methods": {"gap_analysis": {"params": {"secret": "not-for-catalog"}}},
            },
            "profiles": {"segmentation.semantic.v1": {"deployment": {"device": "profile"}}},
        }
    )
    info = PlanCompiler(harness.context, defaults).input_requirements("segmentation.semantic.v1")
    assert info["defaults"]["deployment"]["device"] == "profile"
    assert "not-for-catalog" not in json.dumps(info)
    assert "budget.gpu_hours" not in info["required_without_default"]  # planner.budget: 200 GPU-hours
    assert info["defaults"]["budget"] == {"gpu_hours": 200, "wall_clock_s": 360000}  # 100 hours


def test_approval_facts_distinguish_limits_and_targets_from_guaranteed_outcomes(harness):
    summary = PlanCompiler(harness.context).draft(task(deft_mining={"iterations": 2}))["summary"]
    facts = summary["execution_constraints"]
    assert facts["rounds"]["maximum"] == 2
    assert facts["rounds"]["all_rounds_guaranteed"] is False
    assert "no_gain" in facts["rounds"]["early_stop_reasons"]
    assert facts["budget"]["limit_hours"] == 10
    assert facts["budget"]["multiplied_by_gpu_count"] is False
    assert facts["budget"]["exact_cutoff_guaranteed"] is False
    assert facts["deployment"]["target"]["runtime"] == "trt"
    assert facts["deployment"]["artifact_guaranteed"] is False


def test_workflow_settings_are_not_lost_when_workflow_comes_from_context(harness):
    defaults = _defaults()
    defaults.values["request"]["deft_mining"] = {"iterations": 7}
    value = task()
    value.pop("workflow")
    draft = PlanCompiler(harness.context, defaults).draft(value)
    assert draft["task"]["deft_mining"]["iterations"] == 7
    assert draft["summary"]["loop"]["rounds"] == 7


def test_task_tool_accepts_nested_completion_and_its_own_canonical_output(harness):
    defaults = _defaults()
    defaults.values["request"]["methods"] = {"mining": {"name": "knn_embedding"}}
    defaults.values["request"]["deft_mining"] = {"deployment": {"device": "local"}}
    partial = task(
        methods={"mining": {"params": {"max_samples": 3}}},
        deft_mining={"deployment": {"runtime": "trt"}},
    )
    validator = Draft202012Validator(_input_schema(ACTIONS["task-draft"]))
    validator.validate({"task": partial, "provided": []})
    compiler = PlanCompiler(harness.context, defaults)
    draft = compiler.draft(partial)
    validator.validate({"task": draft["task"], "provided": []})
    assert compiler.draft(draft["task"])["digest"] == draft["digest"]
    assert draft["task"]["methods"]["mining"]["name"] == "knn_embedding"


def test_approval_and_queued_acknowledgment_keep_checked_execution_conditions(harness):
    proposed = harness.service.propose_plan("proposal", task(deft_mining={"iterations": 2}), None)
    approved = harness.service.approve_plan("approve")
    facts = proposed["summary"]["execution_constraints"]
    notice = proposed["summary"]["execution_disclosure"]
    assert approved["execution_constraints"] == facts
    assert approved["execution_disclosure"] == notice
    assert facts["budget"]["enforcement_status"] == "unverified"
    assert "Original plan configuration: up to 2 rounds" in notice
    assert "does not guarantee an artifact" in notice
    assert "not verified" in notice
    queued = harness.service.queue()["queued"][0]
    assert queued["execution_disclosure"] == notice
    harness.service.start("start", approved["plan_id"], "executor")
    messages = harness.service.queue()["to_report"]
    submitted = next(item for item in messages if item["event"] == "submitted")
    assert notice in submitted["text"]
    status = harness.reconcile_until_decision(approved["plan_id"])
    # An unmet quality gate does not turn the requested TRT deployment into delivered evidence.
    assert status["execution_constraints"]["deployment"]["artifact_guaranteed"] is False
    assert status["execution_constraints"] == facts


def test_revised_teacher_rounds_do_not_make_original_approval_facts_look_current(harness):
    plan_id = harness.create(task(deft_mining={"iterations": 2}))
    status = harness.reconcile_until_decision(plan_id)
    original = status["execution_constraints"]
    harness.service.propose(
        "next-teacher",
        plan_id,
        {
            "judgment": judgment(status),
            "gears": teacher(settings={"iterations": 7}),
            "reason": "the next teacher uses a different round setting",
        },
    )
    current = harness.service.status(plan_id)
    spec = harness.service.plan_revisions(plan_id)["spec"]
    assert spec["gears"]["gears"]["data_gear"]["iterations"] == 7
    assert current["execution_constraints"] == original
    assert original["rounds"]["maximum"] == 2
    assert original["rounds"]["basis"] == "initial_approved_task"
    assert "Original plan configuration: up to 2 rounds" in current["execution_disclosure"]
    assert "later revisions may change this setting" in current["execution_disclosure"]


def test_the_catalog_marks_the_workflows_a_plan_cannot_run_yet(harness):
    """A workflow row is ``built`` only when every step type it uses has a build list or a layout; else
    ``not_built_steps`` names them: a plan that uses an unbuilt step fails ``not_implemented`` before
    any Job runs."""
    workflows = {
        row["id"]: row for row in entries(harness.context) if row["kind"] == "workflows"
    }
    assert workflows["deft_mining"]["built"] is True and "not_built_steps" not in workflows["deft_mining"]
    assert workflows["deft"]["built"] is False
    assert set(workflows["deft"]["not_built_steps"]) == {"augment", "generate", "auto_label", "verify"}
    # the Model Gear's fit ladder is not built either: neither of its workflows can run yet
    assert workflows["compress"]["not_built_steps"] == ["fit", "measure_students"]
    assert workflows["quantize"]["not_built_steps"] == ["fit"]


def test_the_catalog_marks_the_steps_a_plan_cannot_run_yet(harness):
    """Each ``steps`` row of the catalog says whether a plan can run the step type (``built``) and,
    when it cannot, what it still needs (``not_built``); an unbuilt step type is listed even though
    no described image offers its operation."""
    steps_rows = {row["id"]: row for row in entries(harness.context) if row["kind"] == "steps"}
    for unbuilt in ("augment", "generate", "auto_label", "verify"):
        assert steps_rows[unbuilt]["built"] is False and steps_rows[unbuilt]["not_built"]
    for built in ("analyze", "check", "mine", "route", "check_pool"):
        assert steps_rows[built]["built"] is True and "not_built" not in steps_rows[built]
    workflows = {row["id"]: row for row in entries(harness.context) if row["kind"] == "workflows"}
    assert workflows["deft"]["built"] is False
    assert workflows["deft_mining"]["built"] is True
