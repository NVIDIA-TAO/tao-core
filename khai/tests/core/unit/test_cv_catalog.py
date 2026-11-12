# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CV catalog data, predefined gear workflows, schemas, requests and defaults."""

import json
from pathlib import Path

import pytest
import yaml
from jsonschema import Draft202012Validator

import khai.core.cv
from khai.core.cv.defaults import default_method, load, method_params
from khai.core.cv.schema import (
    KINDS,
    SCHEMAS,
    MethodInfo,
    MethodSpec,
    PlanRevision,
    Request,
    Workflow,
    WorkflowRef,
    export_schemas,
    kind_schemas,
    normalize,
    run_digest,
)
from khai.core.cv.schema.methods import PARAMS
from khai.core.cv.vocab import ComponentKind, TaskCategory
from khai.core.cv.workflows.definitions import predefined_workflows, settings_schema, workflow_names
from khai.core.cv.workflows.steps import step_gives, step_needs, step_roles, steps

LOOP = {
    "id": "mine_only",
    "version": 1,
    "title": "t",
    "description": "d",
    "settings": {"n": {"type": "integer"}},
    "baseline": [{"step": "evaluate"}],
    "round": [{"step": "train", "data": "training"}],
    "rounds": {"$setting": "n"},
}
REQUEST = {
    "schema_version": 1,
    "workflow": "deft",
    "deft": {"iterations": 2},
    "task": "segmentation.semantic.v1",
    "model": {"candidates": ["segformer", "oneformer"]},
    "data": {"val": "/v", "test": "/t", "pool": {"real": "/p"}},
    "kpi": {"metric": "miou", "target": 0.4},
}


def test_every_task_profile_is_valid_and_filed_by_category(catalog_tasks):
    assert catalog_tasks
    assert len({profile.id for profile in catalog_tasks.values()}) == len(catalog_tasks)
    for name, profile in catalog_tasks.items():
        assert profile.category == Path(name).parent.name
        assert profile.category in TaskCategory.values()
        Draft202012Validator.check_schema(profile.annotation.row_schema)
        Draft202012Validator.check_schema(profile.options_schema)
        assert len({metric.id for metric in profile.metrics}) == len(profile.metrics)
        assert all("." in kind for kind in profile.gap_analysis.failure_kinds)


def test_every_model_manifest_satisfies_its_schema_and_tasks_exist(catalog_manifests, catalog_tasks):
    tasks = {profile.id: profile for profile in catalog_tasks.values()}
    assert len({row["id"] for row in catalog_manifests.values()}) == len(catalog_manifests)
    for folder, manifest in catalog_manifests.items():
        assert manifest["id"].replace("-", "_") == folder
        Draft202012Validator(manifest["config_schema"]).validate(manifest["defaults"])
        assert set(manifest["tasks"]) <= set(tasks)
        assert manifest["data_format"] in {tasks[task].annotation.data_format for task in manifest["tasks"]}


def test_steps_name_known_kinds_and_valid_option_schemas():
    for name, step in steps().items():
        assert step.kind in {kind.value for kind in KINDS}
        Draft202012Validator.check_schema(step.describe(name)["options"] or {})


def test_predefined_workflows_are_the_gear_workflows_at_version_1():
    workflows = predefined_workflows()
    assert sorted(workflows) == ["compress", "deft", "deft_mining", "evaluate", "train"]
    assert {workflow["version"] for workflow in workflows.values()} == {1}
    assert all("stages" not in workflow for workflow in workflows.values())
    assert workflow_names()["evaluation"] == "evaluate"
    schema = settings_schema(workflows["compress"])
    Draft202012Validator.check_schema(schema)
    assert schema["properties"]["deployment"]["properties"]["runtime"]["enum"] == ["trt", "ort"]


def test_a_selection_policy_may_leave_the_embedding_space_to_the_plan():
    policy = settings_schema(predefined_workflows()["deft_mining"])["properties"]["selection_policy"]
    validator = Draft202012Validator(policy)
    assert validator.is_valid({"top_k": 10, "max_samples": 100, "similarity_threshold": 0.3})
    limits = {"max_samples": 100, "similarity_threshold": 0.3}
    assert not validator.is_valid({"embedding_space": None, "top_k": 10, **limits})
    assert not validator.is_valid({"embedding_space": "siglip2.image.v1", **limits})


def test_deft_mining_is_deft_with_mining_as_the_only_fix():
    deft, mining = predefined_workflows()["deft"], predefined_workflows()["deft_mining"]
    unbuilt = {"augment", "generate", "auto_label", "verify"}
    assert [step["step"] for step in mining["round"]] == [
        step["step"] for step in deft["round"] if step["step"] not in unbuilt
    ]
    shape = ("baseline", "rounds", "stops")
    assert [mining[key] for key in shape] == [deft[key] for key in shape]
    assert set(deft["settings"]) <= set(mining["settings"])
    # the default data-gear workflow until generation is built
    assert load()["planner"]["workflows"]["data_gear"] == "deft_mining"


def test_deft_is_the_data_gear_loop_ending_with_the_checker():
    deft = predefined_workflows()["deft"]
    assert [step["step"] for step in deft["round"]] == [
        "check_pool",
        "predict",
        "analyze",
        "route",
        "mine",
        "augment",
        "generate",
        "auto_label",
        "verify",
        "train",
        "evaluate",
        "keep_best",
        "check",
    ]
    assert deft["baseline"][-1]["step"] == "check"
    assert {steps()[step["step"]].gear for step in deft["round"]} == {"data_gear"}


def test_compress_is_one_model_gear_loop():
    compress = predefined_workflows()["compress"]
    assert [step["step"] for step in compress["gate"]] == ["fit"]
    assert [step["step"] for step in compress["round"]][:2] == ["search_student", "measure_students"]
    assert [step["step"] for step in compress["final"]][-1] == "student_eval"


def test_a_config_is_checked_against_the_catalog():
    Workflow.check(LOOP)
    cases = {
        "unknown option": {**LOOP, "baseline": [{"step": "evaluate", "colour": "red"}]},
        "undeclared setting": {**LOOP, "rounds": {"$setting": "m"}},
        "slot nobody gave": {**LOOP, "baseline": [], "round": [{"step": "keep_best"}]},
        "option of the wrong type": {**LOOP, "baseline": [{"step": "evaluate", "role": "holdout"}]},
        "stages": {**LOOP, "stages": [{"id": "a"}]},
        "no rounds": {key: value for key, value in LOOP.items() if key != "rounds"},
        "unknown step": {**LOOP, "baseline": [{"step": "teleport"}]},
        "a step id twice in a part": {**LOOP, "baseline": [{"step": "evaluate"}, {"step": "evaluate"}]},
        "a required option missing": {**LOOP, "round": [{"step": "route"}]},
        "an undeclared setting inside a mapping option": {
            **LOOP,
            "round": [{"step": "mine", "policy": {"embedding_space": {"$setting": "m"}}}],
        },
    }
    for case, config in cases.items():
        with pytest.raises(ValueError):
            Workflow.check(config)


@pytest.mark.parametrize(
    "settings, required",
    [
        ({"n": {"type": "integer", "default": "three"}}, []),  # default of another type
        ({"n": {"type": "integer", "minimum": 5, "maximum": 1}}, []),  # minimum above maximum
        ({"n": {"type": "integer", "enum": [1, 2], "default": 3}}, []),  # default outside the enum
        ({"n": {"type": "integer", "minimum": 1, "default": 0}}, []),  # default below the minimum
        ({"n": {"type": "integr"}}, []),  # not a JSON Schema type
        ({"n": 5}, []),  # not a schema at all
        ({"n": {"$type": "nope"}}, []),  # unknown named type
        ({"n": {"type": "integer"}, "p": {"$type": "selection_policy", "default": {"top_k": "x"}}}, []),
        ({"n": {"type": "integer"}, "p": {"$type": "role", "type": "integer"}}, []),  # $type overridden
        ({"n": {"type": "integer"}}, ["missing"]),  # a required setting that is not declared
        ({"n": {"type": "string"}}, []),  # rounds from a text setting
    ],
)
def test_malformed_or_type_incompatible_settings_are_rejected(settings, required):
    with pytest.raises(ValueError, match="setting"):
        Workflow.check({**LOOP, "settings": settings, "required_settings": required})


def test_a_setting_must_fit_the_step_options_that_refer_to_it():
    train = {"step": "train", "data": "training", "epochs": {"$setting": "e"}}
    Workflow.check(
        {**LOOP, "settings": {**LOOP["settings"], "e": {"type": "integer", "default": 2}}, "round": [train]}
    )
    for spec in ({"type": "string"}, {"type": "integer", "default": 0}, {"$type": "role"}):
        with pytest.raises(ValueError, match="setting e"):
            Workflow.check({**LOOP, "settings": {**LOOP["settings"], "e": spec}, "round": [train]})


def test_the_gate_and_final_parts_wire_slots_in_order():
    config = {
        **LOOP,
        "gate": [{"step": "evaluate", "id": "gate_eval"}],
        "final": [{"step": "keep_best", "id": "last"}],
        "round": [
            {"step": "train", "data": "training"},
            {"step": "evaluate", "id": "again", "of": "candidate"},
        ],
    }
    Workflow.check(config)
    with pytest.raises(ValueError, match="needs"):
        Workflow.check({**config, "gate": [{"step": "keep_best"}]})


def test_optional_and_named_slots_resolve_against_the_options():
    assert step_needs({"step": "evaluate", "of": "candidate"}) == ["candidate"]
    assert "selection" in step_needs({"step": "train", "data": "selection"})
    assert "selection" not in step_needs({"step": "train", "data": "training"})
    assert step_gives({"step": "evaluate"}) == ["evaluation"]
    assert "training" in step_roles({"step": "train", "data": "training"})
    # A deployment check times its checkpoint on samples of a role (the proxy set unless the workflow says).
    assert step_roles({"step": "check_deployment"}) == {"proxy"}
    assert step_roles({"step": "check_deployment", "role": "benchmark"}) == {"benchmark"}


def test_every_published_schema_exports_as_valid_json_schema(tmp_path):
    names = export_schemas(tmp_path)
    assert names == sorted(SCHEMAS)
    for name in names:
        Draft202012Validator.check_schema(json.loads((tmp_path / f"{name}.json").read_text()))


def test_documents_are_checked_as_json_and_returned_unchanged():
    ref = {"id": "deft", "version": 2, "sha256": "a" * 64, "source": "predefined"}
    assert WorkflowRef.check(ref) is ref
    for bad in ({**ref, "source": "elsewhere"}, {**ref, "version": "2"}, {**ref, "extra": 1}):
        with pytest.raises(ValueError):
            WorkflowRef.check(bad)


def test_run_digest_covers_only_the_identifying_fields():
    spec = {
        "workflow": "deft",
        "workflow_version": 1,
        "settings": {"iterations": 2},
        "binding": "segformer",
    }
    assert run_digest(spec) == run_digest({**spec, "plan_id": "p1", "revision": 2, "budget": {}})
    assert run_digest(spec) != run_digest({**spec, "settings": {"iterations": 3}})


def test_plan_revisions_are_the_base_then_decision_and_changes():
    base = {
        "schema_version": 1,
        "plan_id": "plan-1",
        "revision": 1,
        "created_at": "2026-01-01T00:00:00Z",
        "goal": {
            "request": {"schema_version": 1, "workflow": "deft", "task": "t.v1", "data": {"proxy": "/v"}},
            "task_digest": "a" * 64,
        },
        "agreement": {
            "workflow": "deft",
            "gear": "data_gear",
            "model": {"binding": "segformer"},
            "candidates": ["segformer"],
            "budget": {"gpu_hours": 4},
        },
    }
    PlanRevision.check(base)
    second = {
        "schema_version": 1,
        "plan_id": "plan-1",
        "revision": 2,
        "created_at": "2026-01-02T00:00:00Z",
        "decision": {"by": "user", "command": "replan", "reason": "smaller budget"},
        "changes": {"budget": {"gpu_hours": 2}},
    }
    PlanRevision.check(second)
    for bad in (
        {**base, "decision": second["decision"]},
        {**second, "revision": 1},
        {**base, "mode": "compare"},
    ):
        with pytest.raises(ValueError):
            PlanRevision.check(bad)


def test_every_component_kind_has_a_request_and_result():
    assert set(KINDS) == set(ComponentKind)
    request, result = kind_schemas("analyzer")
    Draft202012Validator.check_schema(request)
    assert "failures" in result["properties"]


def test_normalize_canonicalizes_roles_settings_and_kpi():
    value = normalize(REQUEST)
    assert sorted(value["data"]) == ["benchmark", "mining_pool", "proxy"]
    assert value["data"]["benchmark"]["sealed"]
    assert value["deft"] == {"iterations": 2}
    assert value["kpi"]["objectives"][0]["task"] == "segmentation.semantic.v1"
    assert "max_candidates" not in value["model"]
    assert normalize({**REQUEST, "model": {"id": "segformer"}})["model"] == {
        "candidates": ["segformer"],
        "max_candidates": 1,
    }


def test_the_canonical_form_is_itself_a_valid_request_and_normalizing_is_idempotent():
    evaluate = {**{k: v for k, v in REQUEST.items() if k != "deft"}, "workflow": "evaluation"}
    for request in (REQUEST, evaluate, {**evaluate, "evaluation": {}}):
        value = normalize(request)
        assert Request.check(value) is value
        assert normalize(value) == value
    assert normalize(evaluate)["workflow"] == "evaluate"
    assert normalize(evaluate)["evaluate"] == {}
    assert "nope" not in normalize({**evaluate, "workflow": "nope"})


def test_normalize_returns_a_copy_and_treats_null_blocks_as_omitted():
    request = json.loads(json.dumps(REQUEST))
    normalize(request)
    assert request == REQUEST
    value = normalize({**REQUEST, "model": None, "kpi": None})
    assert value["model"] == {}
    assert "kpi" not in value


def test_a_null_model_id_or_candidates_counts_as_omitted():
    for model in ({"id": None}, {"candidates": None}, {"id": None, "checkpoint": "hf://x"}):
        value = normalize({**REQUEST, "model": model})
        assert None not in value["model"].values()
        assert "candidates" not in value["model"]
        assert Request.check(value) is value


def test_max_candidates_is_bounded_inclusively_by_the_limit():
    limit = {"limits": {"candidates": 2}}
    model = {"candidates": ["a", "b"]}
    assert (
        normalize({**REQUEST, "model": {**model, "max_candidates": 2}}, defaults=limit)["model"][
            "max_candidates"
        ]
        == 2
    )
    with pytest.raises(ValueError, match="at most 2"):
        normalize({**REQUEST, "model": {**model, "max_candidates": 3}}, defaults=limit)


def test_request_blocks_roles_and_limits_are_enforced():
    evaluate = {**{k: v for k, v in REQUEST.items() if k != "deft"}, "workflow": "evaluate"}
    assert normalize({**evaluate, "evaluation": {}})["evaluate"] == {}
    cases = [
        {**REQUEST, "train": {}},
        {**REQUEST, "deploy": {}},
        {**REQUEST, "colour": {}},
        {**evaluate, "evaluate": {}, "evaluation": {}},
        {**REQUEST, "data": {"holdout": "/h"}},
        {**REQUEST, "data": {"val": "/a", "proxy": "/b"}},
        {**REQUEST, "model": {"candidates": ["a"], "max_candidates": 99}},
        {**REQUEST, "data": {"proxy": {"real": "/p"}}},
        {**REQUEST, "kpi": {"objectives": [{"metric": "miou"}, {"metric": "miou"}]}},
    ]
    for request in cases:
        with pytest.raises(ValueError):
            normalize(request)


def test_defaults_name_a_workflow_per_gear_and_split_budgets_per_gear():
    defaults = load()
    assert defaults["planner"]["workflows"] == {"data_gear": "deft_mining", "model_gear": "compress"}
    assert set(defaults["planner"]["deployment"]["budget_splits"]) == {"data_gear", "model_gear"}
    assert "workflow_stages" not in defaults["limits"]
    defaults["planner"]["selection"]["k"] = 99
    assert load()["planner"]["selection"]["k"] == 3


def test_overrides_merge_by_key_and_replace_a_split_whole():
    tuned = load({"planner": {"selection": {"k": 5}}, "runner": {"operations": {"timeout_s": 3600}}})
    assert (tuned["planner"]["selection"]["k"], tuned["limits"]["candidates"]) == (5, 10)
    split = {"search": 0.25, "distill": 0.75}
    tuned = load({"planner": {"deployment": {"budget_splits": {"model_gear": split}}}})
    assert tuned["planner"]["deployment"]["budget_splits"]["model_gear"] == split
    assert tuned["planner"]["deployment"]["budget_splits"]["data_gear"] == {"teacher": 0.9, "reserve": 0.1}
    rounded = {"teacher": 0.7, "search": 0.2, "reserve": 0.1}
    load({"planner": {"deployment": {"budget_splits": {"data_gear": rounded}}}})
    assert load({"planner": {"selection": {"k": 10}}})["planner"]["selection"]["k"] == 10


@pytest.mark.parametrize(
    "bad",
    [
        {"planner": {"selection": {"orientation": "speed"}}},
        {"planner": {"deployment": {"budget_splits": {"data_gear": {"teacher": 0.5, "search": 0.499}}}}},
        {"planner": {"deployment": {"budget_splits": {"stop": {"reserve": 1.0}}}}},
        {"planner": {"deployment": {"budget_splits": {"deploy": {"reserve": 1.0}}}}},
        {"planner": {"workflows": {"model_gear": "deploy"}}},
        {"planner": {"selection": {"k": 11}}},
        {"limits": {"workflow_stages": 4}},
        {"unknown": {}},
    ],
)
def test_invalid_overrides_are_rejected(bad):
    with pytest.raises(ValueError):
        load(bad)


def test_every_method_has_defaults_and_request_params_are_validated():
    for module, methods in PARAMS.items():
        assert default_method(module) in methods
        for name in methods:
            method_params(module, name)
    assert method_params("distill", "logit_kd", {"kd_weight": 0})["kd_weight"] == 0
    for module, name, params in (
        ("distill", "logit_kd", {"kd_weight": 2}),
        ("distill", "no_such_method", None),
    ):
        with pytest.raises(ValueError):
            method_params(module, name, params)
    assert MethodSpec.check({"name": "knn_embedding"}) == {"name": "knn_embedding"}
    MethodInfo.check(
        {"module": "mining", "name": "knn_embedding", "params_schema": {}, "requires": ["embed_one"]}
    )


def test_every_shipped_yaml_file_is_strict_json():
    cv = Path(khai.core.cv.__file__).parent
    for path in sorted(cv.rglob("*.yaml")):
        json.dumps(yaml.safe_load(path.read_text(encoding="utf-8")), allow_nan=False)


def test_coco_area_ranges_grow_and_only_the_last_is_unbounded():
    coco = load()["packs"]["scoring"]["coco"]
    assert list(coco["area_ranges"].values())[-1] is None
    for ranges in ({"small": None, "large": 10}, {"small": 10, "large": 5}, {"small": 0}):
        with pytest.raises(ValueError):
            load({"packs": {"scoring": {"coco": {**coco, "area_ranges": ranges}}}})
