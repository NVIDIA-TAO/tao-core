# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import logging
from collections.abc import Mapping
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
from describe_fixtures import synthetic_context, synthetic_declarations, synthetic_documents
from gear_session_cases import HELDOUT, KPI, UNSEALED
from harness_cv_support import described_offers
from harness_session_support import TEACHER, ScriptedSite
from harness_support import (
    BINDINGS,
    LATENCY_GUARD,
    MODEL_A,
    MODEL_B,
    POLICY,
    PROFILE,
    TEACHER_A,
    TEACHER_B,
    WEAK,
    checkpoint,
    site,
    task,
    teacher,
)

from khai.core.cv.config import ConfigSpec
from khai.core.cv.config import installed as install_spec
from khai.core.cv.defaults import load as load_cv_defaults
from khai.core.cv.schema.gears import GearRequest
from khai.core.cv.workflows.declarations import declarations
from khai.core.cv.workflows.declarations import installed as install_declarations
from khai.core.errors import CapabilityError, KhaiError, ValidationError
from khai.harness.cv import request_checks
from khai.harness.cv.context import CvContext
from khai.harness.cv.defaults import SiteDefaults
from khai.harness.cv.gears import GearsContext, Teachers
from khai.harness.cv.loop.session import endpoint_defaults
from khai.harness.cv.planner.model_catalog import CvModelCatalog
from khai.harness.cv.recipes import GEAR_REQUEST_SCHEMA, SESSION_STAGE, StageInputs, StepOutput
from khai.harness.cv.registries import bindings
from khai.harness.cv.registries.bindings import BindingCatalog, refused_operations
from khai.harness.cv.registries.models import ModelRegistry, ModelSpec, catalog_specs
from khai.harness.cv.registries.tasks import default_tasks
from khai.harness.cv.registries.workflows import resolve_workflow
from khai.harness.cv.schema import schema_issues
from khai.harness.cv.sessions.build import Driver
from khai.harness.cv.sessions.sessions import GearSessions
from khai.harness.cv.task import COMPILER_VERSION, PlanCompiler, PlanHeader

HEADER = PlanHeader(plan_id="plan-1", compiled_at="2026-10-22T00:00:00Z")
[SESSION] = SESSION_STAGE  # the one step of a stage that is a gear session


def _issues(error: pytest.ExceptionInfo) -> list[str]:
    return [
        issue["message"] if isinstance(issue, Mapping) else issue
        for issue in error.value.detail["issues"]
    ]


def test_draft_summarizes_what_the_user_confirms(harness):
    draft = PlanCompiler(harness.context).draft(task())

    assert draft["summary"]["targets"] == {"kpi": "miou >= 0.9", "latency": "latency_ms <= 33.3"}
    assert draft["summary"]["deployment"] == "jetson-agx-orin (trt, int8)"
    assert draft["first_gears"]["model"] == {"model_id": TEACHER_A, "checkpoint": checkpoint("a")}
    assert draft["task"]["kpi"]["objectives"][0]["direction"] == "maximize"
    assert len(draft["digest"]) == 64


def test_a_field_equal_to_its_configured_default_is_defaulted_not_inferred(harness):
    """A value the requester restated that equals the configured task default belongs in
    `defaulted` (the proposal shows it as a default to correct), not `inferred`."""
    fields = PlanCompiler(harness.context).draft(
        task(budget={"gpu_hours": 200}), provided=[]
    )["fields"]
    assert "budget.gpu_hours" in fields["defaulted"]  # the CV defaults' planner.budget
    assert "budget.gpu_hours" not in fields["inferred"]

    given = PlanCompiler(harness.context).draft(
        task(budget={"gpu_hours": 2.0}), provided=["budget.gpu_hours"]
    )["fields"]
    assert "budget.gpu_hours" in given["provided"]


def test_a_draft_asks_every_missing_field_and_issue_in_one_message(harness):
    """`ask_user` is the deterministic reply a draft with open fields carries: every missing
    field with what to give for it — in the draft's result, and in a refusal's `details`."""
    draft = PlanCompiler(harness.context).draft(
        task(kpi={"objectives": [{"metric": "miou"}], "guards": [LATENCY_GUARD]}),
        provided=[],
    )
    assert "kpi.objectives" in draft["ask_user"]

    with pytest.raises(ValidationError) as refused:
        PlanCompiler(harness.context).draft(
            task(data={"benchmark": "s3://data/benchmark"}), provided=[]
        )
    ask = refused.value.detail["ask_user"]
    assert ask is not None
    for field in ("proxy", "mining_pool"):
        assert field in ask


def test_the_proposal_shows_the_teachers_methods_and_settings_and_the_request_changes_them(harness):
    compiler = PlanCompiler(harness.context)
    summary = compiler.draft(task())["summary"]
    assert summary["methods"] == {
        "gap_analysis": {"name": "task_metrics", "source": "default"},
        "mining": {"name": "knn_embedding", "source": "request"},
    }
    assert summary["model_config"] == {"model.variant": "fixture-v1", "train.num_gpus": 1}

    changed = compiler.draft(task(model={"id": TEACHER_A, "config": {"model": {"variant": "fixture-v2"}}}))

    assert changed["summary"]["model_config"]["model.variant"] == "fixture-v2"
    expected = {"model": {"variant": "fixture-v2"}, "train": {"num_gpus": 1}}  # over the default preset's
    first = changed["first_gears"]
    assert first["gears"][first["gear"]]["config"] == expected


def test_a_preset_sets_its_settings_under_the_requests_own_and_the_proposal_names_it(harness):
    compiler = PlanCompiler(harness.context)

    preset = compiler.draft(task(model={"id": TEACHER_A, "preset": "wide"}))
    four_gpus = {"train": {"num_gpus": 4}}
    both = compiler.draft(task(model={"id": TEACHER_A, "preset": "wide", "config": four_gpus}))

    assert preset["summary"]["model_preset"] == "wide"
    wide = {"model": {"variant": "fixture-v2"}, "train": {"num_gpus": 2}}
    stage = preset["first_gears"]["gears"][preset["first_gears"]["gear"]]
    assert stage["config"] == wide
    assert preset["summary"]["model_config"] == {"model.variant": "fixture-v2", "train.num_gpus": 2}
    assert both["summary"]["model_config"] == {"model.variant": "fixture-v2", "train.num_gpus": 4}
    assert compiler.draft(task())["summary"]["model_preset"] == "narrow"  # the first teacher's default
    assert "model_preset" not in compiler.draft(task(model={"id": TEACHER_B}))["summary"]  # no presets


def test_a_request_that_names_no_preset_runs_the_models_default_preset_the_same_way(harness):
    compiler = PlanCompiler(harness.context)

    default = compiler.draft(task(model={"id": TEACHER_A}))
    named = compiler.draft(task(model={"id": TEACHER_A, "preset": "narrow"}))

    assert default["task"]["model"]["preset"] == "narrow"
    assert "model.preset = narrow (default)" in default["defaults_applied"]
    assert default["summary"]["model_preset"] == "narrow"
    assert default["first_gears"] == named["first_gears"]
    assert default["digest"] == named["digest"]
    assert "model.preset = narrow (default)" not in named["defaults_applied"]


def manifest_site(**fields):
    """The fixture site (``site()``) with ``fields`` over the oneformer fixture model's manifest —
    the way the deployed siglip2-pas catalog states ``traits`` and its own ``methods``."""
    defaults = load_cv_defaults()
    specs = tuple(
        replace(spec, manifest={**spec.manifest, **fields})
        if spec.id == MODEL_B
        else spec
        for spec in catalog_specs()
    )
    models = ModelRegistry(specs, defaults=defaults)
    catalog = BindingCatalog(models, copy.deepcopy(BINDINGS), defaults=defaults)
    return CvContext(catalog, defaults=defaults, offers=described_offers())


def test_a_teachers_traits_choose_the_method_that_declares_itself_for_them():
    compiler = PlanCompiler(manifest_site(traits=["attribute_prompts"]))
    methods = compiler.draft(task(model={"id": TEACHER_B}))["summary"]["methods"]
    shipped = described_offers().methods()["gap_analysis.astra_attribute"]["defaults"]
    assert methods["gap_analysis"] == {
        "name": "astra_attribute",
        "source": "method",
        "vlm": {"model": shipped["model"], "base_url": shipped["base_url"], "source": "default"},
    }

    # The request still names its own, and so does the manifest's own ``methods``.
    named = {**task()["methods"], "gap_analysis": {"name": "task_metrics"}}
    methods = compiler.draft(task(model={"id": TEACHER_B}, methods=named))["summary"]["methods"]
    assert methods["gap_analysis"] == {"name": "task_metrics", "source": "request"}

    compiler = PlanCompiler(
        manifest_site(traits=["attribute_prompts"], methods={"gap_analysis": "deterministic_v2"})
    )
    methods = compiler.draft(task(model={"id": TEACHER_B}))["summary"]["methods"]
    assert methods["gap_analysis"] == {"name": "deterministic_v2", "source": "model"}


GATEWAY = {"model": "gateway-vlm", "base_url": "https://llm.example/v1/", "api_key_env": "KHAI_LLM_API_KEY"}


def gateway_site(harness):
    """The fixture site with the gateway's LLM endpoint: the methods that call one default to it."""
    overrides = endpoint_defaults(GATEWAY, described_offers().methods())
    return replace(
        harness.context, defaults=load_cv_defaults(overrides), llm_endpoint=dict(GATEWAY)
    )


def astra(**params):
    """The fixture task's methods with the Astra gap analysis, with ``params``."""
    method = {"name": "astra_attribute", **({"params": params} if params else {})}
    return {**task()["methods"], "gap_analysis": method}


def gap_analysis(compiler, methods):
    return compiler.draft(task(methods=methods))["summary"]["methods"]["gap_analysis"]


def test_the_proposal_names_the_vlm_its_gap_analysis_asks_and_whose_choice_it_is(harness):
    compiler = PlanCompiler(gateway_site(harness))
    assert gap_analysis(compiler, astra()) == {
        "name": "astra_attribute",
        "source": "request",
        # the model KHAI's own agents use, at their endpoint
        "vlm": {"model": "gateway-vlm", "base_url": GATEWAY["base_url"], "source": "gateway"},
    }
    chosen = gap_analysis(compiler, astra(model="user-vlm"))
    assert chosen["vlm"] == {"model": "user-vlm", "base_url": GATEWAY["base_url"], "source": "request"}
    # Without the gateway's endpoint: the method's own VLM.
    shipped = described_offers().methods()["gap_analysis.astra_attribute"]["defaults"]
    default = gap_analysis(PlanCompiler(harness.context), astra())
    assert default["vlm"] == {
        "model": shipped["model"],
        "base_url": shipped["base_url"],
        "source": "default",
    }
    # A gap analysis that asks no VLM names none: the task's metrics, or Astra with its verification off.
    assert "vlm" not in gap_analysis(compiler, task()["methods"])
    assert "vlm" not in gap_analysis(compiler, astra(verify=False))


@pytest.mark.parametrize(
    ("params", "path"),
    [
        ({"model": "user-vlm", "base_url": "https://other.example/v1"}, "base_url"),
        ({"api_key_env": "OTHER_KEY"}, "api_key_env"),
    ],
)
def test_a_vlm_away_from_the_gateways_endpoint_is_refused_before_it_is_proposed(harness, params, path):
    with pytest.raises(ValidationError) as refused:
        PlanCompiler(gateway_site(harness)).draft(task(methods=astra(**params)))

    issues = _issues(refused)
    assert any(issue.startswith(f"methods/gap_analysis/params/{path}: ") for issue in issues), issues


class VlmCheck:
    """The gateway's check of a VLM model at an endpoint: records each ``(model, base_url)`` it is
    asked, refuses the models in ``refused`` as the endpoint would."""

    def __init__(self, refused=()):
        self.asked, self.refused = [], set(refused)

    def __call__(self, model, base_url):
        self.asked.append((model, base_url))
        if model in self.refused:
            raise CapabilityError(
                "vlm_model_not_found",
                f"https://llm.example/v1 serves no model {model!r}; close matches: gcp/google/{model}",
            )


def test_a_draft_checks_the_vlm_model_the_user_chose_and_no_other(harness):
    check = VlmCheck()
    compiler = PlanCompiler(gateway_site(harness), vlm_check=check)
    compiler.draft(task(methods=astra(model="user-vlm")))
    compiler.draft(task(methods=astra()))  # the gateway's own model
    compiler.draft(task(methods=astra(model="unused-vlm", verify=False)))  # asks no VLM
    compiler.draft(task())  # the task's metrics
    assert check.asked == [("user-vlm", GATEWAY["base_url"])]


# The gap analysis' own VLM endpoint (onboarding's KHAI_VLM_*), beside the gateway's LLM endpoint.
VLM = {"model": "site-vlm", "base_url": "http://vlm.local:8000/v1", "api_key_env": "KHAI_VLM_API_KEY"}


def vlm_site(harness):
    """The fixture site with both gateway endpoints: the methods that call one default to the VLM's."""
    return replace(
        harness.context,
        defaults=load_cv_defaults(endpoint_defaults(VLM, described_offers().methods())),
        llm_endpoint=GATEWAY,
        vlm_endpoint=VLM,
    )


def test_with_its_own_vlm_endpoint_the_gap_analysis_asks_it_by_default_and_is_not_checked(harness):
    check = VlmCheck()
    draft = PlanCompiler(vlm_site(harness), vlm_check=check).draft(task(methods=astra()))
    gap = draft["summary"]["methods"]["gap_analysis"]
    assert gap["vlm"] == {"model": "site-vlm", "base_url": VLM["base_url"], "source": "gateway"}
    # our draft fills every param; the endpoint it asks is the VLM's, filled by the defaults
    params = draft["task"]["methods"]["gap_analysis"]["params"]
    assert {name: params[name] for name in VLM} == VLM
    assert check.asked == []  # as before: only the request's choice is checked


@pytest.mark.parametrize("params", [
    {"model": "other-vl"}, {"base_url": GATEWAY["base_url"]}, {"api_key_env": "KHAI_LLM_API_KEY"},
    {"base_url": "https://unconfigured.example/v1"},
])
def test_astra_rejects_plan_overrides_before_a_network_request(harness, params):
    check = VlmCheck()
    with pytest.raises(ValidationError) as refused:
        PlanCompiler(vlm_site(harness), vlm_check=check).draft(task(methods=astra(**params)))
    assert refused.value.code == "invalid_task"
    assert _issues(refused)[0].startswith("methods/gap_analysis/params/" + next(iter(params)))
    assert check.asked == []


def test_a_vlm_model_that_fails_its_check_is_an_issue_of_the_draft(harness):
    compiler = PlanCompiler(gateway_site(harness), vlm_check=VlmCheck(refused={"gemini-3.5-flash"}))
    with pytest.raises(ValidationError) as refused:
        compiler.draft(task(methods=astra(model="gemini-3.5-flash")))

    assert refused.value.code == "invalid_task"
    assert _issues(refused) == [
        "methods/gap_analysis/params/model: https://llm.example/v1 serves no model 'gemini-3.5-flash';"
        " close matches: gcp/google/gemini-3.5-flash"
    ]


def test_compiling_the_approved_task_does_not_check_its_vlm_model_again(harness):
    check = VlmCheck(refused={"user-vlm"})
    compiler = PlanCompiler(gateway_site(harness), vlm_check=check)
    compiler.compile(task(methods=astra(model="user-vlm")), None, HEADER)
    assert check.asked == []


def test_a_vlm_at_the_gateways_endpoint_and_key_is_accepted_and_none_is_checked_without_one(harness):
    same = astra(model="user-vlm", base_url="https://llm.example/v1", api_key_env="KHAI_LLM_API_KEY")
    assert gap_analysis(PlanCompiler(gateway_site(harness)), same)["vlm"]["model"] == "user-vlm"
    elsewhere = astra(base_url="https://other.example/v1", api_key_env="OTHER_KEY")
    assert gap_analysis(PlanCompiler(harness.context), elsewhere)["vlm"]["source"] == "default"


@pytest.mark.parametrize(
    ("context_factory", "method", "expected"),
    [
        (vlm_site, astra(), VLM),
        (vlm_site, astra(verify=False), VLM),
        (vlm_site, {"gap_analysis": {"name": "task_metrics"}}, VLM),
        (gateway_site, astra(), GATEWAY),
    ],
)
def test_deft_pins_the_same_endpoint_for_decisions_and_astra(
    harness, tmp_path, context_factory, method, expected
):
    context = context_factory(harness)
    gears = PlanCompiler(context).draft(task(methods=method))["first_gears"]
    site = ScriptedSite(tmp_path / "gears")
    request = {
        **SESSION.job(
            _first_stage(gears, tmp_path, workflow_version=gears["workflow_version"]), {}
        ),
        "binding": TEACHER,
        "checkpoint": site.start,
        "config": {},
        "kpi": KPI,
        "datasets": UNSEALED,
        "heldout": HELDOUT,
    }
    site.context = replace(
        site.context,
        defaults=context.defaults,
        llm_endpoint=context.llm_endpoint,
        vlm_endpoint=context.vlm_endpoint,
    )
    sessions = GearSessions(site, "data_gear")
    bound, providers = sessions._runner(request)
    spec = sessions.spec(request, Driver(bound, providers, object()))
    public = {key: expected[key] for key in ("model", "base_url")}
    assert spec["decision_endpoint"] == public
    if spec["methods"]["gap_analysis"]["name"] == "astra_attribute":
        assert {key: spec["methods"]["gap_analysis"]["params"][key] for key in expected} == expected


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ({"id": TEACHER_A, "config": {"train": {"num_gpus": "two"}}}, "model/config/train/num_gpus"),
        (
            {"id": TEACHER_A, "config": {"train": {"num_nodes": 4}}},
            "model/config/train/num_nodes: KHAI runs a plan on a single instance (one worker);"
            " training on 4 nodes needs 4",
        ),
        ({"candidates": [MODEL_A], "config": {"seed": 1}}, "model.config changes one model's configuration"),
        ({"candidates": [MODEL_A], "preset": "wide"}, "model.preset names one model's preset"),
        (
            {"id": TEACHER_A, "preset": "huge"},
            "model/preset: teacher-a has no preset 'huge' (its presets: narrow, wide)",
        ),
        (
            {"id": TEACHER_B, "preset": "wide"},
            "model/preset: teacher-b has no preset 'wide' (its presets: none)",
        ),
    ],
)
def test_a_model_config_change_or_preset_must_fit_the_model_and_name_one_model(harness, model, expected):
    with pytest.raises(ValidationError) as refused:
        PlanCompiler(harness.context).draft(task(model=model))

    assert any(expected in issue for issue in _issues(refused)), _issues(refused)


def test_a_declared_legacy_config_key_drops_out_of_the_planning_check(harness):
    """A stored config written while ``gap_options`` was a field still plans: the published
    ``legacy`` drops it before the override check; an undeclared key is still refused."""
    spec = next(
        spec for spec in catalog_specs(offers=described_offers()) if spec.id == MODEL_A
    )
    assert spec.configuration["legacy"]
    configured = spec.configure({"gap_options": {"vocab_dir": "/data/vocab"}})
    assert "gap_options" not in configured
    with pytest.raises(ValueError):
        spec.configure({"vocab_dir": "/data/vocab"})

    draft = PlanCompiler(harness.context).draft(
        task(model={"id": TEACHER_A, "config": {"gap_options": {"vocab_dir": "/v"}}})
    )
    assert draft is not None
    with pytest.raises(ValidationError) as refused:
        PlanCompiler(harness.context).draft(
            task(model={"id": TEACHER_A, "config": {"vocab_dir": "/v"}})
        )
    assert any("no field vocab_dir" in issue for issue in _issues(refused)), _issues(refused)


def test_checkpoint_measure_method_is_visible_on_the_proposal(harness):
    request = task()
    previous = request["workflow"]
    request.pop(previous, None)
    request["workflow"] = {"step": "checkpoint_measure", "options": {"deployment": request["deployment"]}}
    draft = PlanCompiler(harness.context).draft(request)
    measure = draft["summary"]["loop"]["component_methods"]["checkpoint.measure"]["measure"]
    assert measure == [{"name": "local_gpu"}]
    assert draft["first_gears"]["workflow_version"] == draft["task"]["workflow_version"]


def test_a_named_binding_is_the_first_teacher(harness):
    value = task(model={"id": TEACHER_B})

    assert PlanCompiler(harness.context).draft(value)["first_gears"]["model"]["model_id"] == TEACHER_B


def test_the_sites_priority_ranks_the_teachers(harness):
    """The first teacher and the catalog's order follow each binding's ``priority`` (larger first),
    then the binding id; without a priority a binding comes after every one that has one."""
    preferred = [
        {**binding, "priority": 10} if binding["id"] == TEACHER_B else binding for binding in BINDINGS
    ]
    context = site(preferred)

    assert PlanCompiler(context).draft(task())["first_gears"]["model"]["model_id"] == TEACHER_B
    assert PlanCompiler(harness.context).draft(task())["first_gears"]["model"]["model_id"] == TEACHER_A
    rows = CvModelCatalog(context).summaries()
    assert [row["id"] for row in rows][:2] == [TEACHER_B, TEACHER_A]
    assert (rows[0]["priority"], rows[1]["priority"]) == (10, None)


def test_a_binding_may_permit_export_but_no_operation_a_binding_cannot_register():
    exporting = {**BINDINGS[0], "operations": ["evaluate", "export", "predict", "train"]}
    # A legacy-four list restricts just them; the manifest's other operations stay permitted.
    assert site([exporting]).host(BINDINGS[0]["id"]).operations == (
        "embed",
        "evaluate",
        "export",
        "infer",
        "predict",
        "train",
    )
    with pytest.raises(KhaiError) as error:
        site([{**BINDINGS[0], "operations": ["evaluate", "quantize"]}])
    assert error.value.code == "invalid_binding"


def test_a_binding_refuses_only_the_model_operations_it_does_not_run():
    """A workflow's other operations (``quantize``, ``measure``, ...) are components' Jobs, which a
    binding neither permits nor refuses."""
    context = site()
    wanted = ["evaluate", "train", "quantize", "measure", "infer"]
    bound = declarations().bound_operations()  # the described model-stack ops a workflow could bind

    assert refused_operations(context.host(TEACHER_A), wanted, bound) == []
    assert refused_operations(context.host(WEAK), wanted, bound) == ["train"]
    bare = SimpleNamespace(operations=("evaluate",), binding=context.host(TEACHER_B).binding)
    assert refused_operations(bare, ["evaluate", "export"], bound) == ["export"]
    silent = SimpleNamespace(spec=SimpleNamespace(manifest={"operations": ["evaluate"]}))
    assert refused_operations(
        SimpleNamespace(operations=("evaluate",), binding=silent), wanted, bound
    ) == ["infer", "train"]


def test_a_binding_operations_list_of_only_the_legacy_four_keeps_its_v01_meaning(caplog):
    """``operations`` (deprecated, warned once) keeps its v0.1 meaning: a list of only
    ``predict``/``evaluate``/``train``/``export`` restricts just those — every other manifest
    operation (``embed``, ``infer``) stays permitted."""
    bindings._deprecated_keys_warned.clear()
    with caplog.at_level(logging.WARNING, logger="khai.harness.cv.registries.bindings"):
        host = site([{**BINDINGS[0], "operations": ["predict", "evaluate", "train"]}]).host(
            BINDINGS[0]["id"]
        )
        site([{**BINDINGS[0], "operations": ["predict", "evaluate", "train"]}])  # warned already
    assert set(host.operations) == {"predict", "evaluate", "train", "embed", "infer"}
    bound = declarations().bound_operations()
    assert refused_operations(host, ["predict", "infer", "embed"], bound) == []
    (warned,) = [
        record for record in caplog.records if record.getMessage() == "site.deprecated_key"
    ]
    assert (warned.khai_event_fields["key"], warned.khai_event_fields["replacement"]) == (
        "operations",
        "permitted_operations",
    )


def test_a_binding_operations_list_naming_another_operation_is_refused_with_the_hint():
    """``operations`` keeps only its v0.1 meaning: a name outside the four is ``invalid_binding``
    and says the exact set goes under ``permitted_operations``."""
    with pytest.raises(KhaiError) as error:
        site([{**BINDINGS[0], "operations": ["evaluate", "predict", "train", "embed"]}])
    assert error.value.code == "invalid_binding"
    assert "permitted_operations" in str(error.value)


def test_permitted_operations_is_the_exact_permitted_set():
    """``permitted_operations`` is the exact permitted set: ``infer`` unlisted is refused for a
    workflow that needs it, and a name the manifest does not offer is ``invalid_binding``."""
    host = site(
        [{**BINDINGS[0], "permitted_operations": ["evaluate", "predict", "train", "embed"]}]
    ).host(BINDINGS[0]["id"])
    assert set(host.operations) == {"evaluate", "predict", "train", "embed"}
    bound = declarations().bound_operations()
    assert refused_operations(host, ["embed", "infer"], bound) == ["infer"]
    for value in (
        {"permitted_operations": ["evaluate", "predict", "train", "embed", "measure"]},  # no manifest op
        {"permitted_operations": []},  # empty
        {"permitted_operations": ["predict", "predict"]},  # duplicate
        {"permitted_operations": ["predict"], "operations": ["predict"]},  # both keys
    ):
        with pytest.raises(KhaiError) as error:
            site([{**BINDINGS[0], **value}])
        assert error.value.code == "invalid_binding", value


def test_an_unchanged_v01_binding_keeps_its_digest():
    """A v0.1 ``operations: [the four]`` binding and ``permitted_operations`` naming the set it
    resolved to sign the same binding: the digest covers the resolved tuple, not the raw key."""
    manifest = set(site([]).host(BINDINGS[0]["id"]).operations)
    bindings._deprecated_keys_warned.clear()
    old = site([{**BINDINGS[0], "operations": ["evaluate", "export", "predict", "train"]}]).host(
        BINDINGS[0]["id"]
    )
    new = site(
        [{**BINDINGS[0], "permitted_operations": sorted(set(old.operations))}]
    ).host(BINDINGS[0]["id"])
    assert manifest == set(old.operations)  # the four plus every other manifest operation
    assert new.digest == old.digest


def test_a_workflow_with_component_operations_plans_on_a_binding_that_runs_its_model_operations():
    """``quantize`` needs evaluate and export of the binding; its ``quantize`` Job is a component's."""
    value = {
        "schema_version": 1,
        "workflow": "quantize",
        "task": PROFILE,
        "model": {"id": TEACHER_A},
        "data": {role: f"s3://data/{role}" for role in ("proxy", "calibration")},
        "budget": {"gpu_hours": 10},
    }
    exporting = {**BINDINGS[0], "operations": ["evaluate", "export", "predict", "train"]}

    assert PlanCompiler(site([exporting])).draft(value)["first_gears"]["workflow"] == "quantize"
    not_exporting = {**BINDINGS[0], "operations": ["evaluate", "predict", "train"]}
    with pytest.raises(ValidationError) as refused:
        PlanCompiler(site([not_exporting])).draft(value)
    assert any("does not permit every operation quantize needs" in issue for issue in _issues(refused))


@pytest.mark.parametrize("priority", ["high", float("nan"), True])
def test_a_binding_priority_must_be_a_finite_number(priority):
    with pytest.raises(KhaiError) as error:
        site([{**BINDINGS[0], "priority": priority}])

    assert error.value.code == "invalid_binding"


@pytest.mark.parametrize(
    ("kpi", "path"),
    [
        ({"objectives": [{"target": 0.5}]}, "kpi.objectives[0].metric"),
        ({"target": 0.5}, "kpi.metric"),
    ],
)
def test_a_target_without_a_metric_gets_the_tasks_primary_metric_marked_as_filled(harness, kpi, path):
    partial = {
        "schema_version": 1,
        "workflow": "deft_mining",
        "model": {"id": TEACHER_A},
        "data_root": "s3://data",
        "kpi": kpi,
    }
    defaults = SiteDefaults(
        {"request": {"budget": {"gpu_hours": 4}, "deployment": {"device": "local", "runtime": "trt"}}}
    )

    draft = PlanCompiler(harness.context, defaults).draft(partial)

    primary = harness.context.tasks.describe("segmentation.semantic.v1")["primary_metric"]
    assert draft["task"]["kpi"]["objectives"][0] == {
        "task": "segmentation.semantic.v1",
        "metric": primary,
        "target": 0.5,
        "direction": "maximize",
    }
    applied = draft["defaults_applied"]
    assert f'{path} = "{primary}" (the primary metric of segmentation.semantic.v1)' in applied
    assert 'task = "segmentation.semantic.v1" (the task of teacher-a)' in applied


def test_a_metric_the_task_gives_is_not_marked_as_filled(harness):
    draft = PlanCompiler(harness.context).draft(task())

    assert not any(
        "metric" in line for line in draft["defaults_applied"] if line.startswith("kpi")
    )


def test_site_defaults_fill_what_the_task_leaves_out_and_report_it(harness):
    defaults = SiteDefaults(
        {
            "request": {
                "budget": {"gpu_hours": 4},
                "deft_mining": {},
                "methods": {"mining": {"name": "knn_embedding", "params": POLICY}},
                "deployment": {"device": "local", "runtime": "trt"},
            },
            "profiles": {
                "segmentation.semantic.v1": {"kpi": {"objectives": [{"metric": "miou", "target": 0.7}]}}
            },
        }
    )
    partial = {
        "schema_version": 1,
        "workflow": "deft_mining",
        "model": {"id": TEACHER_A},
        "data_root": "s3://data",
    }

    draft = PlanCompiler(harness.context, defaults).draft(partial)

    assert draft["task"]["task"] == ["segmentation.semantic.v1"]
    assert draft["task"]["data"]["mining_pool"] == {"uri": "s3://data/mining_pool"}
    assert draft["task"]["budget"] == {"gpu_hours": 4, "wall_clock_s": 360000}  # planner.budget's runtime
    applied = draft["defaults_applied"]
    assert 'task = "segmentation.semantic.v1" (the task of teacher-a)' in applied
    assert 'budget = {"gpu_hours": 4} (default)' in applied
    assert "budget.wall_clock_s = 360000 (planner.budget)" in applied
    assert any(line.startswith("kpi = ") and "default for" in line for line in applied)
    assert any(line.startswith("deployment = ") for line in applied)


def test_a_plan_needs_a_deployment_target(harness):
    value = task()
    del value["deployment"]

    draft = PlanCompiler(harness.context).draft(value)

    assert {item["field"] for item in draft["missing"]} == {"deployment"}
    # approving the incomplete request anyway is still refused
    with pytest.raises(ValidationError) as refused:
        PlanCompiler(harness.context).check(value)

    assert any(issue.startswith("deployment:") for issue in _issues(refused))


def _train_task(**changes):
    """A ``train`` request: no deployment, and no KPI unless ``changes`` give one."""
    value = {
        "schema_version": 1,
        "workflow": "train",
        "task": PROFILE,
        "model": {"id": TEACHER_A},
        "data": {role: f"s3://data/{role}" for role in ("training", "proxy")},
        "budget": {"gpu_hours": 10},
    }
    return {**value, **changes}


NO_TARGET = {"objectives": [{"metric": "miou"}]}


def _evaluate_task(**changes):
    """An ``evaluate`` request: only the proxy, no deployment and no KPI unless ``changes`` give one."""
    value = {
        "schema_version": 1,
        "workflow": "evaluate",
        "task": PROFILE,
        "model": {"id": TEACHER_A},
        "data": {"proxy": "s3://data/proxy"},
        "budget": {"gpu_hours": 10},
    }
    return {**value, **changes}


@pytest.mark.parametrize(
    "value, roles",
    [
        (_evaluate_task(), {"proxy"}),
        (_train_task(), {"proxy", "training"}),
    ],
)
def test_a_plan_that_judges_nothing_needs_no_kpi_target_and_only_the_datasets_it_reads(
    harness, value, roles
):
    """A plan that keeps no candidate (its workflow runs no KPI checker) needs only the datasets
    it reads: no KPI target, no deployment target, no unread dataset."""
    request = {**value, "kpi": dict(NO_TARGET)}

    draft = PlanCompiler(harness.context).draft(request)

    assert set(draft["task"]["data"]) == roles
    assert draft["summary"]["targets"] == {}
    assert "deployment" not in draft["summary"]
    assert draft["missing"] == []


def test_a_plan_that_judges_nothing_may_leave_the_kpi_out(harness):
    """The request needs no KPI at all: the plan reports what it measures — the task's primary
    metric, with no target."""
    draft = PlanCompiler(harness.context).draft(_train_task())

    assert draft["summary"]["targets"] == {}
    assert all(
        objective.get("target") is None for objective in draft["task"]["kpi"]["objectives"]
    )
    assert draft["task"]["kpi"]["objectives"][0]["metric"] == "miou"


def test_a_plan_that_judges_a_candidate_still_needs_a_kpi_target(harness):
    with pytest.raises(ValidationError) as refused:
        PlanCompiler(harness.context).check(task(kpi=NO_TARGET))

    assert any(issue.startswith("kpi/objectives:") for issue in _issues(refused))


@pytest.mark.parametrize(
    "budget, filled",
    [
        (None, 'budget = {"gpu_hours": 200, "wall_clock_s": 360000}'),
        ({"wall_clock_s": 600}, "budget.gpu_hours = 200"),
    ],
)
def test_a_plan_without_gpu_hours_gets_the_planners_default_budget(harness, budget, filled):
    request = _train_task()
    del request["budget"]
    if budget is not None:
        request["budget"] = budget

    draft = PlanCompiler(harness.context).draft(request)

    assert draft["task"]["budget"]["gpu_hours"] == 200
    assert [line for line in draft["defaults_applied"] if line.startswith("budget")] == [
        f"{filled} (planner.budget)"
    ]


def test_a_deft_plan_without_a_kpi_is_asked_for_a_target(harness):
    request = task()
    del request["kpi"]

    draft = PlanCompiler(harness.context).draft(request)

    assert any(item["field"].startswith("kpi.objectives") for item in draft["missing"])
    with pytest.raises(ValidationError) as refused:
        PlanCompiler(harness.context).check(request)
    assert any(issue.startswith("kpi/objectives:") for issue in _issues(refused))


def test_a_null_deployment_counts_as_left_out(harness):
    """The agent writes "no deployment" as ``deployment: null``: training only drafts without one,
    and the DEFT loop asks for one instead of failing."""
    draft = PlanCompiler(harness.context).draft(_train_task(deployment=None))

    assert "deployment" not in draft["task"] and "deployment" not in draft["summary"]
    with pytest.raises(ValidationError) as refused:
        PlanCompiler(harness.context).check(task(deployment=None))
    assert any(issue.startswith("deployment:") for issue in _issues(refused))


@pytest.mark.parametrize(
    "workflow, roles, conditional",
    [
        ("evaluate", ["proxy"], []),
        ("train", ["proxy", "training"], []),
        ("deft_mining", ["mining_pool", "proxy"], ["benchmark"]),
    ],
)
def test_a_data_root_fills_only_the_roles_the_workflow_reads(
    harness, workflow, roles, conditional
):
    partial = task(workflow=workflow, data_root="s3://root/")
    del partial["data"]

    completed = SiteDefaults().complete(partial, harness.context)

    assert completed.task["data"] == {
        **{role: f"s3://root/{role}" for role in roles},
        **{
            role: {"uri": f"s3://root/{role}", "if_present": True}
            for role in conditional
        },
    }
    assert sorted(
        line.split(" ")[0] for line in completed.applied if line.startswith("data.")
    ) == [f"data.{role}" for role in sorted(roles + conditional)]
    assert [line for line in completed.applied if "used if present" in line] == [
        'data.benchmark = "s3://root/benchmark" (from the data root, used if present)'
    ] * len(conditional)


@pytest.mark.parametrize("workflow", [None, ["deft_mining"], 3])
def test_a_data_root_beside_a_workflow_that_is_none_fills_nothing_and_does_not_raise(
    harness, workflow
):
    """A workflow that is neither an id nor a config is the planner's to report
    (``invalid_workflow``); the data root expanded nothing for it."""
    partial = task(workflow=workflow, data_root="s3://root/")
    del partial["data"]

    completed = SiteDefaults().complete(partial, harness.context)

    assert completed.task["workflow"] == workflow
    assert not [line for line in completed.applied if "from the data root" in line]
    with pytest.raises(KhaiError) as refused:
        resolve_workflow(workflow, harness.context.workflows)
    assert refused.value.code == "invalid_workflow"


def test_a_data_root_beside_an_unknown_workflow_leaves_the_data_defaults_to_fill(harness):
    """An unknown workflow fills no role from the data root, and leaves no empty ``data`` behind
    that would keep the site's ``data`` default out (``data`` is filled whole)."""
    partial = task(workflow="no_such_workflow", data_root="s3://root/")
    del partial["data"]
    defaults = SiteDefaults({"request": {"data": {"proxy": "s3://site/proxy"}}})

    completed = defaults.complete(partial, harness.context)

    assert completed.task["data"] == {"proxy": "s3://site/proxy"}


def test_a_workflow_without_the_deployment_setting_or_the_checker_plans_without_either(harness):
    """Only the Data Gear loop (``deft``, ``deft_mining``) needs a deployment and a KPI target."""
    draft = PlanCompiler(harness.context).draft(_train_task())

    assert "deployment" not in draft["summary"]
    assert draft["summary"]["targets"] == {}
    assert "deployment" not in draft["first_gears"]
    # a training's steps are no gear's: its stage is named after the workflow
    assert (draft["first_gears"]["gear"], list(draft["first_gears"]["gears"])) == ("train", ["train"])
    assert draft["first_gears"]["kpi"] == {
        "objectives": [{"task": PROFILE, "metric": "miou", "direction": "maximize"}]
    }


def test_a_stage_of_steps_of_no_gear_has_no_gear_defaults_and_the_whole_budget(harness):
    """A training's stage is named after its workflow, which is no declared gear. It has no gear
    defaults, whatever the site overrides for the gears, so no split applies to it: the stage
    gets the plan's whole GPU budget, as it did when the gears' splits were CV defaults.
    """
    gears = PlanCompiler(harness.context).draft(_train_task())["first_gears"]
    overrides = {"model_gear": {"student_id_chars": 8}}

    assert gears["gear"] == "train"
    assert declarations().gear_defaults(gears["gear"], overrides) == {}
    assert gears["budget"] == {"gpu_hours": _train_task()["budget"]["gpu_hours"]}


def test_a_kpi_the_request_gives_is_the_plans_kpi_whatever_its_workflow(harness):
    kpi = {"objectives": [{"metric": "miou", "target": 0.9}]}

    draft = PlanCompiler(harness.context).draft(_train_task(kpi=kpi))

    assert draft["summary"]["targets"] == {"kpi": "miou >= 0.9"}
    assert draft["first_gears"]["kpi"] == draft["task"]["kpi"]


def _first_stage(gears, folder, **more) -> StageInputs:
    """The inputs of the first stage of ``gears``: its gear and that gear's settings."""
    stage = {"gear": gears["gear"], "workflow": gears["workflow"], "settings": gears["gears"][gears["gear"]]}
    return StageInputs(gears, None, folder, "plan-1", 1, **{**stage, **more})


def test_the_first_stages_job_is_the_session_request_of_the_plans_workflow(harness, tmp_path):
    gears = PlanCompiler(harness.context).draft(task())["first_gears"]
    stored = gears["gears"]["data_gear"]

    request = SESSION.job(_first_stage(gears, tmp_path), {})

    assert GearRequest.check(request, "request") is request
    assert (request["gear"], request["workflow"]) == ("data_gear", "deft_mining")
    assert "benchmark" not in request["datasets"]
    assert request["heldout"] == {"benchmark": gears["datasets"]["benchmark"]}
    assert {**request["datasets"], **request["heldout"]} == gears["datasets"]
    settings = {key: value for key, value in stored.items() if key not in {"config", "methods"}}
    assert request["settings"] == settings
    assert request["methods"] == stored["methods"]
    assert request["config"] == stored["config"]
    assert (request["binding"], request["checkpoint"]) == (
        gears["model"]["model_id"],
        gears["model"]["checkpoint"],
    )
    assert request["deployment"] == gears["deployment"]
    assert request["output"] == "plan-1/revision-1/data_gear"
    assert not {"teacher", "data_gear", "model_gear"} & set(request)


def test_the_request_names_the_workflow_the_plan_runs(harness, tmp_path):
    """The gears' workflow id, or the request's own reference (a config or one step) when given."""
    gears = PlanCompiler(harness.context).draft(task())["first_gears"]
    step = {"step": "export", "options": {}}

    request = SESSION.job(_first_stage(gears, tmp_path), {})
    alone = SESSION.job(_first_stage(gears, tmp_path, workflow=step), {})

    assert (request["workflow"], alone["workflow"]) == ("deft_mining", step)
    unnamed = {key: value for key, value in request.items() if key != "workflow"}
    assert any("workflow" in issue for issue in schema_issues(GEAR_REQUEST_SCHEMA, unnamed))


def test_a_workflow_without_a_deployment_setting_gets_its_settings_and_no_deployment(harness, tmp_path):
    """Its settings pass through unchanged, the epochs among them; its stage is named after the
    workflow, whose steps are no gear's."""
    gears = PlanCompiler(harness.context).draft(_train_task(train={"epochs": 3}))["first_gears"]

    request = SESSION.job(_first_stage(gears, tmp_path), {})

    assert GearRequest.check(request, "request") is request
    assert "deployment" not in request
    assert (request["gear"], request["workflow"]) == ("train", "train")
    assert (request["settings"], request["config"]) == (
        {"epochs": 3},
        {"model": {"variant": "fixture-v1"}, "train": {"num_gpus": 1}},  # the teacher's default preset
    )


def test_the_stage_outcome_lists_what_the_session_gave_beside_its_checkpoint(tmp_path):
    exported = [{"uri": "file:///objects/a", "sha256": "a" * 64, "schema": "model-onnx"}]
    plain = StepOutput(tmp_path, {"checkpoint": "file:///objects/c"})
    more = StepOutput(tmp_path, {"checkpoint": "file:///objects/c", "artifacts": {"exported": exported}})
    step = SESSION

    assert step.artifacts(plain) == {"checkpoint": "file:///objects/c"}
    assert step.artifacts(more) == {"checkpoint": "file:///objects/c", "slots": {"exported": exported}}


def test_the_next_stages_job_is_the_same_request_from_the_trained_checkpoint(harness, tmp_path):
    """The stage after the first names its own gear, workflow and settings (its ``next-stage``
    decision's), and starts from the checkpoint the first stage trained."""
    gears = PlanCompiler(harness.context).draft(task())["first_gears"]
    trained = (tmp_path / "trained.pth").as_uri()
    settings = {"search_rounds": 2}
    stage = {"gear": "model_gear", "workflow": "compress", "settings": settings, "checkpoint": trained}
    inputs = StageInputs(gears, None, tmp_path, "plan-1", 3, **stage)

    request = SESSION.job(inputs, {})

    assert GearRequest.check(request, "request") is request
    assert (request["gear"], request["workflow"]) == ("model_gear", "compress")
    assert "benchmark" not in request["datasets"]
    assert request["settings"] == settings
    assert request["config"] == gears["gears"]["data_gear"]["config"]
    assert request["deployment"] == gears["deployment"]
    assert (request["checkpoint"], request["kpi"], request["revision"]) == (trained, gears["kpi"], 3)
    assert request["output"] == "plan-1/revision-3/model_gear"


def test_the_plans_gpu_type_goes_with_both_gear_sessions(harness, tmp_path):
    """Each gear session's request carries the plan's GPU type and devices — its worker choice
    runs it on the plan's GPUs — whichever gear the stage is (the Data Gear's stage and the
    Model Gear's follow-up alike)."""
    gears = PlanCompiler(harness.context).draft(
        task(gpu_type="A100", gpu_devices=[0, 1])
    )["first_gears"]

    data_gear = SESSION.job(_first_stage(gears, tmp_path), {})
    model_gear = SESSION.job(
        _first_stage(
            gears,
            tmp_path,
            gear="model_gear",
            workflow="compress",
            settings=gears["gears"].get("model_gear") or {},
            checkpoint=(tmp_path / "trained.pth").as_uri(),
        ),
        {},
    )

    for request in (data_gear, model_gear):
        assert GearRequest.check(request, "request") is request
        assert (request["gpu_type"], request["gpu_devices"]) == ("A100", [0, 1])


def test_a_given_value_is_never_replaced_by_a_default(harness):
    defaults = SiteDefaults({"request": {"budget": {"gpu_hours": 4, "wall_clock_s": 600}}})

    draft = PlanCompiler(harness.context, defaults).draft(task())

    assert draft["task"]["budget"] == {"gpu_hours": 10, "wall_clock_s": 600}


@pytest.mark.parametrize(
    ("changes", "expected", "code"),
    [
        (
            {"kpi": {"objectives": [{"metric": "accuracy", "target": 0.9}]}},
            "has no metric accuracy",
            "unknown_metric",
        ),
        (
            {"kpi": {"objectives": [{"metric": "miou", "target": 150}]}},
            "Target 150 is outside miou bounds [0, 1]",
            "kpi_out_of_bounds",
        ),
        (
            {"kpi": {"objectives": [{"metric": "miou"}]}},
            "at least one objective needs a target",
            "invalid_task",
        ),
        (
            {"data": {"proxy": "s3://data/a", "mining_pool": "s3://data/a", "benchmark": "s3://b"}},
            "proxy and mining_pool overlap: both use s3://data/a",
            "data_overlap",
        ),
        ({"data": {"proxy": "s3://data/proxy"}}, "requires ['mining_pool']", "invalid_task"),
        ({"model": {"id": "ghost"}}, "No site binding serves", "invalid_task"),
        ({"model": {"id": WEAK}}, "does not permit every operation", "invalid_task"),
        ({"deft_mining": {"selection_policy": POLICY}}, "selection_policy", "invalid_task"),
    ],
)
def test_invalid_tasks_list_their_issues(harness, changes, expected, code):
    with pytest.raises(ValidationError) as error:
        PlanCompiler(harness.context).check(task(**changes))

    assert error.value.code == code
    assert any(expected in issue for issue in _issues(error)), _issues(error)


def test_compile_refuses_a_task_that_differs_from_the_confirmed_draft(harness):
    compiler = PlanCompiler(harness.context)
    confirmed = compiler.draft(task())["digest"]
    changed = task(kpi={"objectives": [{"metric": "miou", "target": 0.5}], "guards": [LATENCY_GUARD]})

    with pytest.raises(ValidationError) as error:
        compiler.compile(changed, confirmed, HEADER)

    assert error.value.code == "unconfirmed_task"


# The planner's mechanism tests run against the synthetic describe set (``describe/synthetic/`` —
# one model-stack-like and one deploy-like image), not the recorded documents: nothing below
# asserts on real gear content. ``toy_task`` is the ``fit`` workflow's request shape.

TOY_GUARD = {"task": "system", "metric": "toy_latency_ms", "max": 25}
TOY_TASK = {
    "schema_version": 1,
    "workflow": "fit",
    "fit": {},
    "task": "toy.detection.v1",
    "model": {"id": "toy"},
    "data": {role: f"s3://data/{role}" for role in ("proxy", "training", "benchmark")},
    "kpi": {"objectives": [{"metric": "toy_ap", "target": 0.8}], "guards": [TOY_GUARD]},
    "deployment": {"device": "jetson-agx-orin", "runtime": "trt", "precision": "int8"},
    "budget": {"gpu_hours": 10},
}


def toy_task(**changes: Any) -> dict[str, Any]:
    value = copy.deepcopy(TOY_TASK)
    value.update(changes)
    return value


@pytest.fixture
def toy_site():
    """The synthetic gear declarations installed for the request-validation path."""
    with install_declarations(synthetic_declarations()):
        yield


def test_an_objective_on_a_published_metric_takes_its_direction_and_needs_no_scorer(toy_site):
    # ``toy_latency_ms`` is a deployment metric the deploy-like image publishes, not a task metric
    # of the plan's task: a KPI objective may still name it, its direction comes from the published
    # definition, and being measured (not scored) it asks no scorer of any image
    context = synthetic_context(model=["scoring"])
    request = toy_task(kpi={
        "objectives": [{"task": "toy.detection.v1", "metric": "toy_latency_ms", "target": 33.3}],
        "guards": [TOY_GUARD],
    })
    completed = PlanCompiler(context).draft(request)["task"]
    assert completed["kpi"]["objectives"][0]["direction"] == "minimize"


def test_an_objective_needing_a_scorer_no_image_registers_is_refused(toy_site):
    context = synthetic_context(model=["scoring"])
    with pytest.raises(ValidationError) as error:
        PlanCompiler(context).check(toy_task())

    assert any(
        "no described image registers a scorer" in issue for issue in _issues(error)
    ), _issues(error)


def test_an_objective_naming_no_published_metric_is_refused(toy_site):
    changed = toy_task(kpi={
        "objectives": [{"metric": "ghost", "target": 0.9}],
        "guards": [TOY_GUARD],
    })
    with pytest.raises(ValidationError) as error:
        PlanCompiler(synthetic_context()).check(changed)

    assert any("has no metric ghost" in issue for issue in _issues(error)), _issues(error)


def test_a_given_direction_that_contradicts_the_published_definition_is_refused(toy_site):
    # ``toy_ap`` is published with direction maximize
    changed = toy_task(kpi={
        "objectives": [{"metric": "toy_ap", "target": 0.9, "direction": "minimize"}],
        "guards": [TOY_GUARD],
    })
    with pytest.raises(ValidationError) as error:
        PlanCompiler(synthetic_context()).check(changed)

    assert any("direction" in issue for issue in _issues(error)), _issues(error)


def test_one_task_id_under_two_digests_across_images_refuses_planning(toy_site):
    docs = synthetic_documents()
    contract = docs["model"]["capabilities"]["tasks"]["toy.detection.v1"]
    tampered = {**contract, "sha256": "f" * 64}
    docs["deploy"] = {
        **docs["deploy"],
        "capabilities": {
            **docs["deploy"]["capabilities"],
            "tasks": {"toy.detection.v1": tampered},
        },
    }
    # the offers join refuses a task contract under two digests before any planning
    with pytest.raises(ValidationError) as error:
        synthetic_context(documents=docs)

    assert error.value.code == "task_digest_conflict"


def test_a_plan_with_a_per_teacher_loop_time_is_a_valid_plan(harness):
    compiler = PlanCompiler(harness.context, SiteDefaults({"teacher": {"wall_clock_s": 3600}}))
    draft = compiler.draft(task())

    plan = compiler.compile(task(), draft["digest"], HEADER)

    assert draft["summary"]["loop"]["teacher_wall_clock_s"] == 3600
    assert plan["gears"]["budget"] == {"gpu_hours": 10, "wall_clock_s": 3600}


def test_the_plan_follows_the_plan_schema(harness):
    compiler = PlanCompiler(harness.context)

    plan = compiler.compile(task(), compiler.draft(task())["digest"], HEADER)

    assert (plan["plan_id"], plan["revision"], plan["compiler_version"]) == (
        "plan-1",
        1,
        COMPILER_VERSION,
    )
    assert plan["scope"] == {"max_teachers": 3, "order": "sequential"}
    gears = plan["gears"]
    assert gears["workflow"] == "deft_mining"
    assert gears["kpi"] == plan["source_task"]["kpi"]
    assert (gears["gear"], gears["deployment"]) == ("data_gear", task()["deployment"])
    stored = gears["gears"]["data_gear"]
    assert set(stored) == {"methods", "config", "iterations"}
    assert stored["iterations"] == request_checks.PLANNER_DEFAULT_ROUNDS
    assert stored["config"] == {"model": {"variant": "fixture-v1"}, "train": {"num_gpus": 1}}
    assert {key: stored["methods"]["mining"]["params"][key] for key in POLICY} == POLICY
    assert gears["budget"] == {"gpu_hours": 10}


def _context(harness, hours=10.0) -> GearsContext:
    return GearsContext(task=PlanCompiler(harness.context).draft(task())["task"], gpu_hours_left=hours)


def test_gears_copy_the_plan_fields_the_agent_cannot_change(harness):
    context = _context(harness)
    draft = teacher(budget={"gpu_hours": 2}, settings={"epochs": 3, "config": {"seed": 7}})

    gears = Teachers(harness.context).compile(draft, context)

    assert gears["datasets"] == context.task["data"]
    assert gears["kpi"] == context.task["kpi"]
    assert gears["budget"] == {"gpu_hours": 2}
    stored = gears["gears"]["data_gear"]
    assert {key: value for key, value in stored.items() if key != "methods"} == {
        "epochs": 3,
        "config": {"seed": 7},
        "iterations": request_checks.PLANNER_DEFAULT_ROUNDS,
    }
    assert stored["methods"] == context.task["methods"]
    assert gears["model"] == {"model_id": TEACHER_B, "checkpoint": checkpoint("b")}


def test_each_teacher_gets_the_sites_loop_time_unless_its_draft_gives_one(harness):
    context = _context(harness)
    teachers = Teachers(harness.context, wall_clock_s=3600)

    assert teachers.compile(teacher(), context)["budget"] == {"gpu_hours": 10.0, "wall_clock_s": 3600}
    own = teacher(budget={"gpu_hours": 2, "wall_clock_s": 600})
    assert teachers.compile(own, context)["budget"] == {"gpu_hours": 2, "wall_clock_s": 600}


@pytest.mark.parametrize("name", ["knn_embedding", "hybrid_mining"])
def test_a_teacher_method_override_wins_without_mutating_the_task(harness, name):
    context = _context(harness)
    draft = teacher(settings={"methods": {"mining": {"name": name, "params": {"max_samples": 3}}}})
    teachers = Teachers(harness.context)
    assert teachers.draft_issues(draft, context.task) == []
    resolved = teachers.compile(draft, context)["gears"]["data_gear"]["methods"]["mining"]
    assert resolved["name"] == name and resolved["params"]["max_samples"] == 3
    if name == "hybrid_mining":
        assert "top_k" not in resolved["params"]
    assert context.task["methods"]["mining"]["params"]["max_samples"] == POLICY["max_samples"]
    assert "wall_clock_s" not in Teachers(harness.context).compile(teacher(), context)["budget"]


def test_epochs_are_checked_against_the_bound_models_declared_range(harness):
    """The bound is the schema of the field the model's ``epochs_path`` names — not the workflow's
    setting (minimum only) and not the Tunable search range (HPO's, not validity's): 60 exceeds the
    oneformer fixture's Tunable high 50 but passes its schema maximum 100."""
    context = _context(harness)
    teachers = Teachers(harness.context)

    assert teachers.draft_issues(teacher(settings={"epochs": 40}), context.task) == []
    assert teachers.draft_issues(teacher(settings={"epochs": 60}), context.task) == []
    too_many = teachers.draft_issues(teacher(settings={"epochs": 500}), context.task)
    assert too_many == [
        "settings/epochs: teacher-b train.num_epochs: 500 is greater than the maximum of 100"
    ]


def test_an_epochs_path_that_is_no_field_of_the_config_schema_is_refused():
    """The describe check: a manifest's ``epochs_path`` must resolve in the model's described
    config schema; a path that is not a field is refused naming the model and the path."""
    manifest = next(spec.manifest for spec in catalog_specs() if spec.id == MODEL_B)
    with pytest.raises(ValueError, match=r"oneformer.*train\.no_such_field"):
        ModelSpec.from_manifest({**manifest, "epochs_path": "train.no_such_field"}, default_tasks())


def test_a_draft_may_start_from_another_checkpoint(harness):
    own = checkpoint("trained")
    draft = {"model": {"model_id": TEACHER_A, "checkpoint": own}}

    gears = Teachers(harness.context).compile(draft, _context(harness))

    assert gears["model"]["checkpoint"] == own


def test_a_binding_without_a_checkpoint_needs_one_in_the_draft(harness):
    context = site([{"id": "bare", "model": MODEL_A}])
    host = context.host("bare")  # and its catalog entry declares no checkpoint source
    bare = replace(host.binding, spec=replace(host.binding.spec, sources={}))
    context.bindings._bindings["bare"] = replace(host, binding=bare)
    teachers = Teachers(context)
    gears_context = _context(harness)

    assert any(
        "no starting checkpoint" in issue
        for issue in teachers.draft_issues(teacher("bare"), gears_context.task)
    )
    with_checkpoint = {"model": {"model_id": "bare", "checkpoint": checkpoint("c")}}
    assert teachers.draft_issues(with_checkpoint, gears_context.task) == []


@pytest.mark.parametrize(
    ("draft", "hours", "expected"),
    [
        (teacher("ghost"), 10.0, "unknown model 'ghost'"),
        (teacher(WEAK), 10.0, "does not permit every operation"),
        (teacher(TEACHER_A, settings={"config": {"seed": "x"}}), 10.0, "settings/config/seed"),
        (teacher(TEACHER_A, settings={"iterations": 0}), 10.0, "settings"),
        (teacher(TEACHER_A, data_gear={"iterations": 1}), 10.0, "data_gear"),
        (teacher(TEACHER_B, budget={"gpu_hours": 11}), 10.0, "at most 10 GPU hours"),
        (teacher(TEACHER_B), 0.0, "no GPU hours left"),
    ],
)
def test_gears_drafts_are_checked_against_the_site_and_the_budget(harness, draft, hours, expected):
    issues = Teachers(harness.context).revision_issues(draft, _context(harness, hours))

    assert any(expected in issue for issue in issues), issues


def test_a_default_model_block_never_merges_into_the_one_the_task_gives(harness):
    defaults = SiteDefaults({"request": {"model": {"candidates": [MODEL_A], "max_candidates": 2}}})

    draft = PlanCompiler(harness.context, defaults).draft(task(model={"id": TEACHER_B}))

    assert draft["task"]["model"] == {"candidates": [TEACHER_B], "max_candidates": 1}
    assert not any(line.startswith("model") for line in draft["defaults_applied"])


def test_the_default_task_registry_tracks_the_installed_declarations():
    """``default_tasks`` is process-cached: a registry built before the tasks' declaration was
    installed must not outlive the change — the cache resets with ``installed``/``plugin_specs``
    (a stale empty registry failed ``tests/system`` run after another suite in one process)."""
    first = default_tasks()
    with install_spec(ConfigSpec(name="probe")):
        rebuilt = default_tasks()
        assert rebuilt is not first
        assert rebuilt.ids() == first.ids()  # the declared tasks unchanged, a fresh registry
    assert default_tasks() is not rebuilt


def test_overlapping_dataset_locations_name_the_roles_and_paths(harness):
    """The same folder spelled two ways, or one role's folder inside another's, is one issue per pair."""
    with pytest.raises(ValidationError) as error:
        PlanCompiler(harness.context).check(
            task(
                data={
                    "proxy": "file:///d/val",
                    "mining_pool": "/d",
                    "benchmark": "/d/val/",
                }
            )
        )

    issues = _issues(error)
    assert any("proxy and benchmark overlap: both use /d/val" in issue for issue in issues), issues
    assert any(
        "proxy and mining_pool overlap: /d/val is inside /d" in issue for issue in issues
    ), issues
    assert any(
        "mining_pool and benchmark overlap: /d/val is inside /d" in issue for issue in issues
    ), issues

    with pytest.raises(ValidationError) as error:
        PlanCompiler(harness.context).check(
            task(
                data={
                    "proxy": "/d/pool/val",
                    "mining_pool": "/d/pool",
                    "benchmark": "s3://data/benchmark",
                }
            )
        )
    assert any(
        "proxy and mining_pool overlap: /d/pool/val is inside /d/pool" in issue
        for issue in _issues(error)
    ), _issues(error)


def test_sibling_folders_under_one_data_root_are_not_an_overlap(harness):
    PlanCompiler(harness.context).check(
        task(
            data={
                "proxy": "/d/proxy",
                "mining_pool": "/d/mining_pool",
                "benchmark": "/d/benchmark",
            }
        )
    )


# --- the optional benchmark (the workflow declares it; the draft warns when none is given)


def _without_benchmark(task_value: dict) -> dict:
    """``task_value`` with only the required DEFT roles given."""
    return {
        **task_value,
        "data": {"proxy": "s3://data/proxy", "mining_pool": "s3://data/mining_pool"},
    }


def test_a_deft_task_without_a_benchmark_is_valid_and_the_draft_warns(harness):
    draft = PlanCompiler(harness.context).draft(_without_benchmark(task()))

    assert draft["summary"]["warnings"] == [
        {
            "code": "no_benchmark",
            "message": (
                "No benchmark (held-out test set) given: the plan is judged on the proxy "
                "(validation) set only, and no samples are kept apart as a test set. Give "
                "a benchmark location to add one, or approve to run without it."
            ),
        }
    ]
    assert draft["summary"]["datasets"] == {
        "proxy": "s3://data/proxy",
        "mining_pool": "s3://data/mining_pool",
    }


def test_a_benchmark_given_if_present_warns_that_it_is_conditional(harness):
    value = task()
    value["data"]["benchmark"] = {"uri": "s3://root/benchmark", "if_present": True}

    draft = PlanCompiler(harness.context).draft(value)

    assert draft["summary"]["warnings"] == [
        {
            "code": "benchmark_if_present",
            "message": (
                "The benchmark is taken from s3://root/benchmark if that folder exists "
                "when the plan starts; without it the plan is judged on the proxy "
                "(validation) set only and no samples are kept apart as a test set."
            ),
        }
    ]


def test_if_present_on_a_required_role_is_refused(harness):
    value = task()
    value["data"]["proxy"] = {"uri": "s3://data/proxy", "if_present": True}

    with pytest.raises(ValidationError) as error:
        PlanCompiler(harness.context).draft(value)

    assert any("if_present" in issue for issue in _issues(error)), _issues(error)


def test_the_draft_warns_only_when_a_step_reads_a_benchmark_the_task_lacks(harness):
    compiler = PlanCompiler(harness.context)

    assert "warnings" not in compiler.draft(task())["summary"]  # the benchmark is given
    # A workflow whose steps read no benchmark role raises no warning without one
    # (`evaluate`/`train` declare it optional but read only proxy/training).
    evaluate = _without_benchmark(task(workflow="evaluate", kpi={"objectives": [{"metric": "miou"}]}))
    del evaluate["deployment"]
    del evaluate["data"]["mining_pool"]
    del evaluate["deft_mining"]
    assert "warnings" not in compiler.draft(evaluate)["summary"]


def test_a_deft_task_still_requires_the_mining_pool(harness):
    with pytest.raises(ValidationError) as error:
        PlanCompiler(harness.context).draft(
            task(data={"proxy": "s3://data/proxy", "benchmark": "s3://data/benchmark"})
        )

    assert any("mining_pool" in issue for issue in _issues(error)), _issues(error)


def test_a_custom_workflow_reading_benchmark_must_give_or_declare_it(harness):
    """A workflow whose steps read the benchmark that does not declare it optional requires one."""
    config = copy.deepcopy(resolve_workflow("deft_mining", harness.context.workflows).config)
    config["id"] = "custom_deft"
    del config["optional_roles"]
    value = _without_benchmark(task(workflow=config))
    del value["deft_mining"]

    with pytest.raises(ValidationError) as error:
        PlanCompiler(harness.context).draft(value)

    assert any("benchmark" in issue for issue in _issues(error)), _issues(error)
    # Declared optional, the same workflow is valid without a benchmark.
    config["id"] = "custom_deft_optional"
    config["optional_roles"] = ["benchmark"]
    value = _without_benchmark(task(workflow=config))
    del value["deft_mining"]
    assert "warnings" in PlanCompiler(harness.context).draft(value)["summary"]
