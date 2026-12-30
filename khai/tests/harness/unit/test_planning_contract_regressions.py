# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Planning from discovered defaults without repair calls or promised outcomes."""

import copy
import json
from dataclasses import replace

import pytest
from harness_support import TEACHER_A, dataset_folder, task
from jsonschema import Draft202012Validator
from test_gpu_requests import A100, registered

from khai.core.errors import ValidationError
from khai.harness.cv.defaults import SiteDefaults
from khai.harness.cv.site_requests import request_schema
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


def test_first_draft_discovers_configured_workflow_and_preserves_user_locations(context, tmp_path):
    root = tmp_path / "pas user data"
    for role in ("proxy", "mining_pool"):  # the benchmark is used if present
        dataset_folder(root, role)
    compiler = PlanCompiler(context, _defaults())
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
    tool_schema = request_schema()
    Draft202012Validator(tool_schema).validate(partial)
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


def test_discovery_does_not_invent_device_and_validation_still_requires_it(context):
    compiler = PlanCompiler(context)
    assert "deployment.device" in compiler.input_requirements()["required_without_default"]
    incomplete = task(deployment={"runtime": "trt"})
    with pytest.raises(ValidationError) as error:
        compiler.draft(incomplete)
    assert error.value.code == "invalid_task"
    assert any("device" in issue for issue in error.value.detail["issues"])


def test_one_draft_names_the_missing_device_and_kpi_target_together(context):
    """QAA-073: a draft refused for the deployment device no default gives also names the KPI target
    it lacks, so the user is asked for both in one reply."""
    no_target = {"objectives": [{"metric": "miou"}]}
    with pytest.raises(ValidationError) as error:
        PlanCompiler(context).draft(task(deployment={"runtime": "trt"}, kpi=no_target))

    assert error.value.code == "invalid_task"
    assert list(error.value.detail["issues"]) == [
        "deployment.device: the deployment target needs a device, and no default is configured",
        "kpi/objectives: at least one objective needs a target",
    ]
    assert list(error.value.detail["required_without_default"]) == ["deployment.device"]

    written = {"runtime": "trt", "precision": "FP16"}  # and a value written wrong in the same target
    with pytest.raises(ValidationError) as error:
        PlanCompiler(context).draft(task(deployment=written, kpi=no_target))
    issues = list(error.value.detail["issues"])
    assert issues[0].startswith("deployment.device: ")
    assert issues[1].startswith("deployment: Invalid deployment: precision: ")
    assert issues[2] == "kpi/objectives: at least one objective needs a target"


def test_one_draft_names_a_missing_deployment_with_teacher_and_gpu_issues(context):
    """Loop, teacher and GPU type issues come in one ``invalid_task`` refusal: none hides another."""
    workers = (registered("w1", A100),)
    partial = task(
        kpi={"objectives": [{"metric": "miou"}]},
        model={"id": TEACHER_A, "preset": "no-such-preset"},
        gpu_type="H100",
    )
    partial.pop("deployment")
    with pytest.raises(ValidationError) as error:
        PlanCompiler(context, workers=lambda: workers).draft(partial)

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


def test_a_request_that_does_not_validate_names_every_invalid_field(context):
    partial = task(budget={"gpu_hours": "ten"}, deployment={"device": "local", "runtime": "TensorRT"})
    with pytest.raises(ValidationError) as error:
        PlanCompiler(context).draft(partial)

    issues = error.value.detail["issues"]
    assert len(issues) == 2, issues
    assert issues[0].startswith("<root>: Invalid request: budget.gpu_hours: ")
    assert issues[1].startswith("<root>: Invalid request: deployment.runtime: ")


def test_workflow_resolution_uses_context_and_site_priority_not_a_hardcoded_choice(context):
    cv_defaults = copy.deepcopy(context.defaults)
    cv_defaults["planner"]["workflows"]["data_gear"] = "deft"
    context = replace(context, defaults=cv_defaults)
    assert PlanCompiler(context).input_requirements()["defaults"]["workflow"] == "deft"
    own = SiteDefaults({"request": {"workflow": "deft_mining"}})
    assert PlanCompiler(context, own).input_requirements()["defaults"]["workflow"] == "deft_mining"
    given = own.complete({"workflow": "unknown"}, context)
    assert given.task["workflow"] == "unknown"
    with pytest.raises(ValidationError):
        PlanCompiler(context, own).draft(task(workflow="unknown"))


def test_discovery_uses_profile_defaults_and_does_not_expose_method_configuration(context):
    defaults = SiteDefaults(
        {
            "request": {
                "deployment": {"device": "global", "runtime": "trt"},
                "methods": {"gap_analysis": {"params": {"secret": "not-for-catalog"}}},
            },
            "profiles": {"segmentation.semantic.v1": {"deployment": {"device": "profile"}}},
        }
    )
    info = PlanCompiler(context, defaults).input_requirements("segmentation.semantic.v1")
    assert info["defaults"]["deployment"]["device"] == "profile"
    assert "not-for-catalog" not in json.dumps(info)
    assert "budget.gpu_hours" not in info["required_without_default"]  # planner.budget: 200 GPU-hours
    assert info["defaults"]["budget"] == {"gpu_hours": 200, "wall_clock_s": 360000}  # 100 hours


def test_approval_facts_distinguish_limits_and_targets_from_guaranteed_outcomes(context):
    summary = PlanCompiler(context).draft(task(deft_mining={"iterations": 2}))["summary"]
    facts = summary["execution_constraints"]
    assert facts["rounds"]["maximum"] == 2
    assert facts["rounds"]["all_rounds_guaranteed"] is False
    assert "no_gain" in facts["rounds"]["early_stop_reasons"]
    assert facts["budget"]["limit_hours"] == 10
    assert facts["budget"]["multiplied_by_gpu_count"] is True  # GPU-hours: GPUs x hours
    # no worker is known: every GPU of the worker it runs on, counted when a step starts there
    assert (facts["budget"]["gpu_count"], facts["budget"]["gpu_count_basis"]) == (None, "every_gpu_of_worker")
    assert facts["budget"]["exact_cutoff_guaranteed"] is False
    assert facts["deployment"]["target"]["runtime"] == "trt"
    assert facts["deployment"]["artifact_guaranteed"] is False


def test_workflow_settings_are_not_lost_when_workflow_comes_from_context(context):
    defaults = _defaults()
    defaults.values["request"]["deft_mining"] = {"iterations": 7}
    value = task()
    value.pop("workflow")
    draft = PlanCompiler(context, defaults).draft(value)
    assert draft["task"]["deft_mining"]["iterations"] == 7
    assert draft["summary"]["loop"]["rounds"] == 7
