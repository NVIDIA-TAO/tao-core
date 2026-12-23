# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CV catalog data, predefined gear workflows, schemas, requests and defaults."""

import json
from pathlib import Path

import pytest
import yaml
from jsonschema import Draft202012Validator

import khai.core.cv
from khai.core.cv.defaults import load
from khai.core.cv.kinds import TASK_CONTRACT
from khai.core.cv.request import normalize
from khai.core.cv.resolved import default_method, method_choice, methods_table
from khai.core.cv.schema import (
    KINDS,
    SCHEMAS,
    Agreement,
    MethodInfo,
    MethodSpec,
    PlanRevision,
    Request,
    RunModel,
    RunResult,
    WorkflowRef,
    export_schemas,
    kind_schemas,
    run_digest,
)
from khai.core.cv.schema.metrics import MetricDefinition, definition_digest
from khai.core.cv.schema.tasks import Metric, TaskContractRef, TaskProfile
from khai.core.cv.vocab import ComponentKind
from khai.core.cv.workflows.declarations import declarations
from khai.core.cv.workflows.definitions import (
    check_workflow,
    predefined_workflows,
    settings_schema,
    workflow_names,
)
from khai.core.cv.workflows.steps import step_gives, step_needs, step_roles, steps

# the gears of the describe fixtures the suite installs: text, as their documents declare them
DATA_GEAR, MODEL_GEAR, HPO_GEAR = "data_gear", "model_gear", "hpo_gear"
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


def test_steps_have_a_kind_text_and_valid_option_schemas():
    """A step type's ``kind`` is its gear's own text: nothing branches on it, and its
    components carry their own schemas."""
    for name, step in steps().items():
        assert isinstance(step.kind, str) and step.kind
        Draft202012Validator.check_schema(step.describe(name)["options"] or {})


def test_predefined_workflows_report_their_declared_versions():
    workflows = predefined_workflows()
    assert sorted(workflows) == ["compress", "deft", "deft_mining", "evaluate", "hpo", "quantize", "train"]
    assert {name: workflow["version"] for name, workflow in workflows.items()} == {
        name: 2 if name in {"deft", "deft_mining"} else 1 for name in workflows
    }
    assert all("stages" not in workflow for workflow in workflows.values())
    assert workflow_names()["evaluation"] == "evaluate"
    schema = settings_schema(workflows["compress"])
    Draft202012Validator.check_schema(schema)
    assert schema["properties"]["deployment"]["properties"]["runtime"]["enum"] == ["trt", "ort"]


def test_mining_workflow_keeps_only_artifact_context_not_method_parameters():
    schema = settings_schema(predefined_workflows()["deft_mining"])
    assert "selection_policy" not in schema["properties"]
    validator = Draft202012Validator(schema["properties"]["embedding_space"])
    assert validator.is_valid("siglip2.image.v1")
    assert not validator.is_valid(None)
    assert not validator.is_valid("")


def test_deft_mining_is_deft_with_mining_as_the_only_fix():
    deft, mining = predefined_workflows()["deft"], predefined_workflows()["deft_mining"]
    unbuilt = {"augment", "generate", "auto_label", "verify"}
    assert [step["step"] for step in mining["round"]] == [
        step["step"] for step in deft["round"] if step["step"] not in unbuilt
    ]
    shape = ("baseline", "rounds", "stops")
    assert [mining[key] for key in shape] == [deft[key] for key in shape]
    assert set(deft["settings"]) <= set(mining["settings"])


def test_deft_is_the_data_gear_loop_ending_with_the_checker():
    deft = predefined_workflows()["deft"]
    assert [step["step"] for step in deft["round"]] == [
        "check_pool",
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
    assert "deft" in declarations().gears[DATA_GEAR].workflows


def test_compress_is_one_model_gear_loop():
    compress = predefined_workflows()["compress"]
    assert [step["step"] for step in compress["gate"]] == ["fit"]
    assert [step["step"] for step in compress["round"]][:2] == ["search_student", "measure_students"]
    assert [step["step"] for step in compress["final"]][-1] == "student_eval"


def test_a_steps_gear_is_its_declaration():
    # the model's base operations are part of no gear (``gear: null`` in the model image's
    # declaration); every other step type is filed under its gear
    gearless = ("evaluate", "predict", "infer", "export", "train", "keep_best")
    assert {steps()[name].gear for name in gearless} == {None}
    assert {steps()[name].gear for name in ("mine", "check", "auto_label")} == {DATA_GEAR}
    assert {steps()[name].gear for name in ("distill", "fit")} == {MODEL_GEAR}
    # the deploy image is the model gear's second image: its steps are filed ``model_gear``
    assert {steps()[name].gear for name in ("compile", "check_deployment")} == {MODEL_GEAR}


def test_a_workflow_may_use_the_steps_of_several_gears():
    """The catalog no longer limits a workflow to one gear's steps: which images offer them is the
    host's ``Offers.missing`` question (a workflow with a missing step is not listed)."""
    assert check_workflow(LOOP) is LOOP
    mined = {**LOOP, "round": [{"step": "train", "data": "training"}, {"step": "check_pool"}]}
    assert check_workflow(mined) is mined
    mixed = {**LOOP, "round": [{"step": "check_pool"}, {"step": "propose_trial"}]}
    assert check_workflow(mixed) is mixed


def test_a_predefined_workflows_gear_is_its_declaration():
    gears = {
        workflow: name for name, entry in declarations().gears.items() for workflow in entry.workflows
    }
    assert gears["deft"] == DATA_GEAR
    assert gears["compress"] == MODEL_GEAR
    assert gears["hpo"] == HPO_GEAR
    assert {gears[name] for name in ("train", "evaluate")} == {MODEL_GEAR}


def test_the_defaults_name_no_workflow_per_gear():
    """A stage's workflow is its own, else its gear's ``gear.yaml`` ``workflow``: the defaults have
    no branch-to-workflow table."""
    assert "workflows" not in load()["planner"]
    with pytest.raises(ValueError):
        load({"planner": {"workflows": {"model_gear": "compress"}}})


def test_a_config_is_checked_against_the_catalog():
    check_workflow(LOOP)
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
            check_workflow(config)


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
        check_workflow({**LOOP, "settings": settings, "required_settings": required})


def test_a_setting_must_fit_the_step_options_that_refer_to_it():
    train = {"step": "train", "data": "training", "epochs": {"$setting": "e"}}
    check_workflow(
        {**LOOP, "settings": {**LOOP["settings"], "e": {"type": "integer", "default": 2}}, "round": [train]}
    )
    for spec in ({"type": "string"}, {"type": "integer", "default": 0}, {"$type": "role"}):
        with pytest.raises(ValueError, match="setting e"):
            check_workflow({**LOOP, "settings": {**LOOP["settings"], "e": spec}, "round": [train]})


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
    check_workflow(config)
    with pytest.raises(ValueError, match="needs"):
        check_workflow({**config, "gate": [{"step": "keep_best"}]})


def test_optional_and_named_slots_resolve_against_the_options():
    assert step_needs({"step": "evaluate", "of": "candidate"}) == ["candidate"]
    assert "selection" in step_needs({"step": "train", "data": "selection"})
    assert "selection" not in step_needs({"step": "train", "data": "training"})
    assert step_gives({"step": "evaluate"}) == ["evaluation"]
    assert "training" in step_roles({"step": "train", "data": "training"})
    # Compiled-engine latency requires the compile result, not dataset samples.
    assert step_roles({"step": "check_deployment"}) == set()
    assert step_needs({"step": "check_deployment"}) == ["engine"]
    assert step_roles({"step": "checkpoint_measure"}) == {"proxy"}
    assert step_needs({"step": "checkpoint_measure"}) == ["checkpoint"]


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
    assert run_digest(spec) == run_digest(
        {
            **spec,
            "plan_id": "p1",
            "revision": 2,
            "budget": {},
            "skipped_datasets": {"benchmark": "s3://r/benchmark"},
        }
    )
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


def test_every_kind_tao_khai_registers_has_a_request_and_result():
    # a ``decision`` is a gear's: its request and result are the schemas its image describes;
    # the bound model's ``score`` (``enhancer``) carries its own contract
    assert set(KINDS) == {ComponentKind.CHECKPOINT_SELECTOR, ComponentKind.KPI_CHECKER}
    request, result = kind_schemas("checkpoint-selector")
    Draft202012Validator.check_schema(request)
    assert "accepted" in result["properties"]


def test_a_gears_kind_has_no_contract_in_tao_khai():
    """A gear's component carries its own schemas (``components.yaml``): its kind is the gear's
    text, and asking tao-khai for its contract is refused naming the kind."""
    for kind in ("toy-counter", "enhancer", "decision"):
        with pytest.raises(ValueError, match=f"No contract for component kind '{kind}'"):
            kind_schemas(kind)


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
    changed = {**REQUEST, "model": {"id": "segformer", "config": {"train": {"batch_size": 32}}}}
    for request in (REQUEST, evaluate, {**evaluate, "evaluation": {}}, changed):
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


def test_model_config_changes_the_one_model_given_by_id_or_by_its_canonical_form():
    config = {"train": {"batch_size": 32}}
    # model.id's canonical form: the id as the one candidate, max_candidates 1, the config kept.
    canonical = {"candidates": ["segformer"], "max_candidates": 1, "config": config}
    assert normalize({**REQUEST, "model": {"id": "segformer", "config": config}})["model"] == canonical
    assert normalize({**REQUEST, "model": canonical})["model"] == canonical
    # A block that may choose another model, or names none, cannot change one model's configuration.
    for model in (
        {"config": config},
        {"candidates": ["segformer", "oneformer"], "config": config},
        {"candidates": ["segformer", "oneformer"], "max_candidates": 1, "config": config},
        {"candidates": ["segformer"], "config": config},
        {"candidates": ["segformer"], "max_candidates": 2, "config": config},
        {"candidates": {"ids": ["segformer"]}, "max_candidates": 1, "config": config},
    ):
        with pytest.raises(ValueError, match="give model.id"):
            normalize({**REQUEST, "model": model})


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


def test_defaults_hold_no_value_a_gear_declares_itself():
    """A gear's own defaults are its ``gear.yaml``'s: the document holds no budget split and
    ships no override of a gear's default.
    """
    defaults = load()
    assert "deployment" not in defaults["planner"]
    assert defaults["gears"] == {}
    assert "student_id_chars" not in defaults["limits"]
    assert "embedding_roles" not in defaults["planner"]["datasets"]
    assert "workflow_stages" not in defaults["limits"]
    defaults["planner"]["selection"]["k"] = 99
    assert load()["planner"]["selection"]["k"] == 3


def test_overrides_merge_by_key_and_replace_a_list_whole():
    tuned = load({"planner": {"selection": {"k": 5}}, "runner": {"operations": {"timeout_s": 3600}}})
    assert (tuned["planner"]["selection"]["k"], tuned["limits"]["candidates"]) == (5, 10)
    tuned = load({"planner": {"datasets": {"image_extensions": [".png"]}}})
    assert tuned["planner"]["datasets"]["image_extensions"] == [".png"]
    assert load({"planner": {"selection": {"k": 10}}})["planner"]["selection"]["k"] == 10


@pytest.mark.parametrize(
    "bad",
    [
        {"planner": {"selection": {"orientation": "speed"}}},
        {"planner": {"deployment": {"budget_splits": {"toy_gear": {"toy_work": 0.9, "reserve": 0.1}}}}},
        {"planner": {"deployment": {}}},
        {"gears": {"toy_gear": 3}},
        {"gears": ["toy_gear"]},
        {"planner": {"workflows": {"model_gear": "deploy"}}},
        {"planner": {"selection": {"k": 11}}},
        {"limits": {"workflow_stages": 4}},
        {"unknown": {}},
    ],
)
def test_invalid_overrides_are_rejected(bad):
    with pytest.raises(ValueError):
        load(bad)


METHODS_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "methods"


def _method_contracts() -> dict:
    """Every method's described contract (``{"<module>.<method>": {"schema", "defaults"}}``): the
    fixtures the gear repos verify their declarations against."""
    return {path.stem: json.loads(path.read_text()) for path in METHODS_FIXTURES.glob("*.json")}


def test_every_method_has_defaults_and_request_params_are_validated():
    contracts = _method_contracts()
    by_module: dict[str, set[str]] = {}
    for key in contracts:
        module, name = key.split(".")
        by_module.setdefault(module, set()).add(name)
    for module, names in by_module.items():
        # the module's resolved default (the table's, else a ``module_default`` mark) is described
        assert (
            (methods_table(load()).get(module) or {}).get("default")
            or default_method(module, {}, contracts)[0]
        ) in names
        for name in names:
            method_choice(load(), module, {"method": {"name": name}}, methods=contracts)
    choice = method_choice(
        load(), "distill", {"method": {"name": "logit_kd", "params": {"kd_weight": 0}}},
        methods=contracts,
    )
    assert choice["params"]["kd_weight"] == 0
    for module, name, params in (
        ("distill", "logit_kd", {"kd_weight": 2}),
        ("distill", "no_such_method", None),
    ):
        with pytest.raises(ValueError):
            method_choice(
                load(), module, {"method": {"name": name, "params": params or {}}}, methods=contracts
            )
    for shapeless in ({"default": ""}, {"default": "m", "m": 3}):
        with pytest.raises(ValueError, match="methods.toy_scale"):
            load({"methods": {"toy_scale": shapeless}})
    assert load({"methods": {"toy_scale": {"default": "m"}}})["methods"]["toy_scale"] == {"default": "m"}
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


# ---- HPO gear -----------------------------------------------------------------------------------------
def test_hpo_is_the_hpo_gear_workflow():
    hpo = predefined_workflows()["hpo"]
    assert "hpo" in declarations().gears[HPO_GEAR].workflows
    assert [step["step"] for step in hpo["round"]] == [
        "propose_trial",
        "train",
        "evaluate",
        "keep_best",
    ]
    assert hpo["round"][1]["tuning"] == "hyperparameters"
    assert hpo["round_failures"] == {"max": {"$setting": "max_failed_trials"}}
    Draft202012Validator.check_schema(settings_schema(hpo))


def test_a_slot_placeholder_is_the_named_options_slot_or_omitted_when_null():
    step = {"step": "train", "data": "training"}
    assert step_needs(step) == ["checkpoint"]
    assert step_needs({**step, "of": "start"}) == ["start"]
    assert step_needs({**step, "tuning": "hyperparameters"}) == ["checkpoint", "hyperparameters"]
    assert step_needs({**step, "of": "start", "tuning": "hyperparameters"}) == [
        "start",
        "hyperparameters",
    ]


def test_round_failures_max_is_an_integer_or_a_declared_integer_setting():
    config = {
        **LOOP,
        "settings": {**LOOP["settings"], "m": {"type": "integer", "default": 2}},
    }
    check_workflow({**config, "round_failures": {"max": 2}})
    check_workflow({**config, "round_failures": {"max": {"$setting": "m"}}})
    for bad in (
        {"max": -1},
        {"max": {"$setting": "undeclared"}},
        {"max": {"$setting": "n"}},
    ):
        with pytest.raises(ValueError):
            check_workflow(
                {
                    **config,
                    "settings": {**config["settings"], "n": {"type": "string"}},
                    "round_failures": bad,
                }
            )


def test_a_train_request_and_run_result_may_carry_tuned_values():
    train = {
        "schema_version": 1,
        "checkpoint": {"uri": "/c", "sha256": "a" * 64, "schema": "model-checkpoint"},
        "validation": {"uri": "/v", "sha256": "b" * 64, "schema": "dataset"},
        "training": {"uri": "/t", "sha256": "c" * 64, "schema": "dataset"},
        "hyperparameters": {"train.lr": 0.001},
    }
    Draft202012Validator(declarations().components()["model.train"]["request"]).validate(train)
    result = {
        "schema_version": 1,
        "run_id": "run_1",
        "status": "succeeded",
        "kpi_status": "met",
        "outcome": "stop",
        "hyperparameters": {"train.lr": 0.001},
    }
    RunResult.check(result)


def test_a_run_models_config_carries_tuned_values_into_a_revision():
    RunModel.check({"binding": "b", "config": {"train.lr": 0.001}})
    agreement = {
        "workflow": "hpo",
        "gear": "hpo_gear",
        "model": {"binding": "segformer", "config": {"train.lr": 0.001}},
        "candidates": ["segformer"],
        "budget": {"gpu_hours": 4},
    }
    Agreement.check(agreement)


def test_metric_is_the_metric_definition_alias():
    """``schema.tasks.Metric`` is the core ``MetricDefinition`` the task profile's ``metrics`` hold."""
    assert Metric is MetricDefinition
    assert TaskProfile.model_fields["metrics"].annotation == list[MetricDefinition]


def test_a_metric_definitions_concern_defaults_to_task_and_normalizes_null():
    """``concern`` is ``"task"`` when the document leaves it out or stores v1's ``null``."""
    fields = {"id": "m", "description": "d", "direction": "maximize",
              "unit": "fraction", "aggregation": "mean"}
    assert MetricDefinition.parse(fields).concern == "task"
    assert MetricDefinition.parse({**fields, "concern": None}).concern == "task"
    assert MetricDefinition.parse({**fields, "concern": "data_quality"}).concern == "data_quality"


def test_a_task_concern_serializes_without_a_concern_key():
    """The default concern writes no ``concern`` key — absent, not ``null``, means "task" — so a
    stored document keeps v1's shape; a declared concern keeps its key."""
    fields = {"id": "m", "description": "d", "direction": "maximize",
              "unit": "fraction", "aggregation": "mean"}
    data = MetricDefinition.parse(fields).model_dump(mode="json")
    assert "concern" not in data
    declared = MetricDefinition.parse({**fields, "concern": "data_quality"}).model_dump(mode="json")
    assert declared["concern"] == "data_quality"


def test_definition_digest_is_stable_and_field_sensitive():
    """``definition_digest`` is the sha256 of the definition's canonical dump: identical for an
    equal copy, different when a field changes."""
    fields = {"id": "m", "description": "d", "direction": "maximize",
              "unit": "fraction", "aggregation": "mean"}
    definition = MetricDefinition.parse(fields)
    assert definition_digest(definition) == definition_digest(definition.model_copy(deep=True))
    changed = definition_digest(definition.model_copy(update={"unit": "pixels"}))
    assert changed != definition_digest(definition)


def test_the_task_contract_kind_is_registered():
    """``khai/task-contract@1`` is an exchange kind in the kinds table: the task profile is the
    staged document (the model stack produces it, the host stages it, the data gear reads it)."""
    assert TASK_CONTRACT == "khai/task-contract@1"
    assert set(TaskContractRef.model_fields) == {"sha256", "path"}
    # the kind's schema is the task profile's (the exchange document a Job's task_contract stages)
    assert TaskProfile.model_json_schema()["title"] is not None
