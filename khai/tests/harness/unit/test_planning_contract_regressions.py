# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Planning from discovered defaults without repair calls or promised outcomes."""

import copy
import json
from dataclasses import replace

import pytest
from harness_support import TEACHER_A, dataset_folder, judgment, task, teacher
from jsonschema import Draft202012Validator
from test_gpu_routing import A100, registered

from khai.core.errors import ValidationError
from khai.harness.agents.khai_cv_tool import _input_schema
from khai.harness.cv.defaults import SiteDefaults
from khai.harness.cv.loop.actions import ACTIONS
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


def test_first_draft_discovers_configured_workflow_and_preserves_user_locations(harness, tmp_path):
    root = tmp_path / "pas user data"
    for role in ("proxy", "mining_pool"):  # the benchmark is used if present
        dataset_folder(root, role)
    compiler = PlanCompiler(harness.context, _defaults())
    discovery = compiler.input_requirements("segmentation.semantic.v1")
    assert discovery["defaults"]["workflow"] == "deft_mining"
    assert discovery["required_without_default"] == []
    workflow = discovery["defaults"]["workflow"]
    partial = {
        "model": {"id": TEACHER_A},
        "data_root": str(root),
        "kpi": {"objectives": [{"metric": "miou", "target": 0.913}]},
        "deployment": {"runtime": "trt"},
        "budget": {"gpu_hours": 3.5},
        workflow: {"iterations": 2},
    }
    tool_schema = _input_schema(ACTIONS["task-draft"])
    Draft202012Validator(tool_schema).validate({"task": partial})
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
    assert draft["task"]["data"]["proxy"]["uri"] == f"{root}/proxy"
    assert any("planner.workflows.data_gear" in note for note in draft["defaults_applied"])


def test_discovery_does_not_invent_device_and_validation_still_requires_it(harness):
    compiler = PlanCompiler(harness.context)
    assert "deployment.device" in compiler.input_requirements()["required_without_default"]
    incomplete = task(deployment={"runtime": "trt"})
    with pytest.raises(ValidationError) as error:
        compiler.draft(incomplete)
    assert error.value.code == "invalid_task"
    assert any("device" in issue for issue in error.value.detail["issues"])


def test_one_draft_names_the_missing_device_and_kpi_target_together(harness):
    """QAA-073: a draft refused for the deployment device no default gives also names the KPI target
    it lacks, so the user is asked for both in one reply."""
    no_target = {"objectives": [{"metric": "miou"}]}
    with pytest.raises(ValidationError) as error:
        PlanCompiler(harness.context).draft(task(deployment={"runtime": "trt"}, kpi=no_target))

    assert error.value.code == "invalid_task"
    assert list(error.value.detail["issues"]) == [
        "deployment.device: the deployment target needs a device, and no default is configured",
        "kpi/objectives: at least one objective needs a target",
    ]
    assert list(error.value.detail["required_without_default"]) == ["deployment.device"]

    written = {"runtime": "trt", "precision": "FP16"}  # and a value written wrong in the same target
    with pytest.raises(ValidationError) as error:
        PlanCompiler(harness.context).draft(task(deployment=written, kpi=no_target))
    issues = list(error.value.detail["issues"])
    assert issues[0].startswith("deployment.device: ")
    assert issues[1].startswith("deployment: Invalid deployment: precision: ")
    assert issues[2] == "kpi/objectives: at least one objective needs a target"


def test_one_draft_names_a_missing_deployment_with_teacher_and_gpu_issues(harness):
    """Loop, teacher and GPU type issues come in one ``invalid_task`` refusal: none hides another."""
    workers = (registered("w1", A100),)
    partial = task(
        kpi={"objectives": [{"metric": "miou"}]},
        model={"id": TEACHER_A, "preset": "no-such-preset"},
        gpu_type="H100",
    )
    partial.pop("deployment")
    with pytest.raises(ValidationError) as error:
        PlanCompiler(harness.context, workers=lambda: workers).draft(partial)

    assert error.value.code == "invalid_task"
    issues = list(error.value.detail["issues"])
    assert issues[:2] == [
        "deployment: the plan needs a deployment target (device and runtime)",
        "kpi/objectives: at least one objective needs a target",
    ]
    assert any(issue.startswith("model/preset: ") for issue in issues)
    assert issues[-1].startswith("gpu_type: No worker registered with the gateway has H100 GPUs")
    required = list(error.value.detail["required_without_default"])
    assert required == ["deployment.device", "deployment.runtime"]
    gpu = error.value.info.to_dict()["details"]["gpu"]
    assert (gpu["code"], [item["gpu_type"] for item in gpu["available"]]) == ("gpu_type_unavailable", [A100])


def test_a_request_that_does_not_validate_names_every_invalid_field(harness):
    partial = task(budget={"gpu_hours": "ten"}, deployment={"device": "local", "runtime": "TensorRT"})
    with pytest.raises(ValidationError) as error:
        PlanCompiler(harness.context).draft(partial)

    issues = error.value.detail["issues"]
    assert len(issues) == 2, issues
    assert issues[0].startswith("<root>: Invalid request: budget.gpu_hours: ")
    assert issues[1].startswith("<root>: Invalid request: deployment.runtime: ")


def test_workflow_resolution_uses_context_and_site_priority_not_a_hardcoded_choice(harness):
    cv_defaults = copy.deepcopy(harness.context.defaults)
    cv_defaults["planner"]["workflows"]["data_gear"] = "deft"
    context = replace(harness.context, defaults=cv_defaults)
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
    assert facts["budget"]["multiplied_by_gpu_count"] is True  # GPU-hours: GPUs x hours
    # no worker is known: every GPU of the worker it runs on, counted when a gear session starts there
    assert (facts["budget"]["gpu_count"], facts["budget"]["gpu_count_basis"]) == (None, "every_gpu_of_worker")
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
    validator.validate({"task": partial})
    compiler = PlanCompiler(harness.context, defaults)
    draft = compiler.draft(partial)
    validator.validate({"task": draft["task"]})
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
            "gears": teacher(data_gear={"iterations": 7}),
            "reason": "the next teacher uses a different round setting",
        },
    )
    current = harness.service.status(plan_id)
    spec = harness.service.plan_revisions(plan_id)["spec"]
    assert spec["gears"]["data_gear"]["iterations"] == 7
    assert current["execution_constraints"] == original
    assert original["rounds"]["maximum"] == 2
    assert original["rounds"]["basis"] == "initial_approved_task"
    assert "Original plan configuration: up to 2 rounds" in current["execution_disclosure"]
    assert "later revisions may change this setting" in current["execution_disclosure"]
