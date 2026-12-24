# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from harness_support import (
    BINDINGS,
    LATENCY_GUARD,
    MODEL_A,
    POLICY,
    TEACHER_A,
    TEACHER_B,
    WEAK,
    checkpoint,
    dataset_folder,
    site,
    task,
    teacher,
)

from khai.core.cv.defaults import load, method_params, with_methods
from khai.core.cv.schema.gears import DataGearRequest, ModelGearRequest
from khai.core.errors import CapabilityError, KhaiError, ValidationError
from khai.harness.cv.data_gear import DataGearSession, DataGearSessions, run_job
from khai.harness.cv.defaults import SiteDefaults
from khai.harness.cv.gear_session import GearSite
from khai.harness.cv.gears import GearsContext, Teachers
from khai.harness.cv.loop.session import endpoint_defaults
from khai.harness.cv.methods import pin_sdg
from khai.harness.cv.model_gear import ModelGearSession
from khai.harness.cv.model_gear import run_job as run_model_gear_job
from khai.harness.cv.plan.data import location
from khai.harness.cv.planner.model_catalog import CvModelCatalog
from khai.harness.cv.recipes import StageInputs
from khai.harness.cv.registries.workflows import resolve_workflow
from khai.harness.cv.task import COMPILER_VERSION, GENERATION_RULE, PAS_SDG_STEPS, PlanCompiler, PlanHeader

HEADER = PlanHeader(plan_id="plan-1", compiled_at="2026-10-22T00:00:00Z")


def _issues(error: pytest.ExceptionInfo) -> list[str]:
    return list(error.value.detail["issues"])


def test_draft_summarizes_what_the_user_confirms(harness):
    draft = PlanCompiler(harness.context).draft(task())

    assert draft["summary"]["targets"] == {"kpi": "miou >= 0.9", "latency": "latency_ms <= 33.3"}
    assert draft["summary"]["deployment"] == "jetson-agx-orin (trt, int8)"
    assert draft["first_gears"]["model"] == {"model_id": TEACHER_A, "checkpoint": checkpoint("a")}
    assert draft["task"]["kpi"]["objectives"][0]["direction"] == "maximize"
    assert len(draft["digest"]) == 64


def test_a_request_starts_its_first_teacher_from_its_own_checkpoint_file_by_its_sha256(harness, tmp_path):
    own = tmp_path / "trained.model"
    own.write_bytes(b"trained weights")
    reference = {
        "uri": own.as_uri(),
        "sha256": hashlib.sha256(b"trained weights").hexdigest(),
        "schema": "model-checkpoint",
    }
    compiler = PlanCompiler(harness.context)

    draft = compiler.draft(task(model={"id": TEACHER_A, "checkpoint": str(own)}))
    spec = compiler.compile(draft["task"], draft["digest"], HEADER)

    assert draft["task"]["model"]["checkpoint"] == str(own)  # the request keeps the path the user gave
    assert draft["first_gears"]["model"] == {"model_id": TEACHER_A, "checkpoint": reference}
    assert draft["summary"]["start_checkpoint"] == {"uri": reference["uri"], "sha256": reference["sha256"]}
    assert spec["gears"]["model"]["checkpoint"] == reference
    # Without one, the teacher starts from its binding's checkpoint, and the proposal names none.
    plain = compiler.draft(task(model={"id": TEACHER_A}))
    assert plain["first_gears"]["model"]["checkpoint"] == checkpoint("a")
    assert "start_checkpoint" not in plain["summary"]


def test_a_request_checkpoint_that_cannot_be_read_is_refused_before_anything_is_planned(harness, tmp_path):
    compiler = PlanCompiler(harness.context)

    with pytest.raises(ValidationError) as missing:
        compiler.draft(task(model={"id": TEACHER_A, "checkpoint": str(tmp_path / "missing.model")}))
    with pytest.raises(ValidationError) as source:
        compiler.draft(task(model={"id": TEACHER_A, "checkpoint": "hf://nvidia/x"}))

    assert (missing.value.code, source.value.code) == ("invalid_task", "invalid_task")
    assert [issue for issue in _issues(missing) if issue.startswith("model/checkpoint: ")] == [
        f"model/checkpoint: The checkpoint {tmp_path / 'missing.model'} is not a nonempty file the"
        " gateway can read on its machine"
    ]
    assert any(
        issue.startswith("model/checkpoint: ") and "only be a local file" in issue
        for issue in _issues(source)
    )


def test_a_dataset_folder_the_gateway_cannot_read_is_refused_before_anything_is_planned(harness, tmp_path):
    """No proposal over a dataset folder that is not there: each issue names the role, the folder and the
    cause (QAA-037, QAA-101). What a folder holds is staging's check: an empty one is not refused here."""
    missing, empty = tmp_path / "missingpool", tmp_path / "empty"
    empty.mkdir()
    data = {"proxy": dataset_folder(tmp_path, "proxy"), "mining_pool": str(missing), "benchmark": str(empty)}

    with pytest.raises(ValidationError) as error:
        PlanCompiler(harness.context).draft(task(data=data))

    assert error.value.code == "invalid_task"
    assert [issue for issue in _issues(error) if issue.startswith("data/")] == [
        f"data/mining_pool/uri: The mining_pool dataset folder {missing} does not exist on the gateway's"
        " machine. Give the folder that holds the mining_pool annotations.jsonl and images/",
    ]


def test_the_draft_summary_shows_each_local_datasets_source_sample_count_and_size(harness, tmp_path):
    """US-014 AC1 (QAA-036): the task shows each dataset's source, size and sample count."""
    proxy = Path(dataset_folder(tmp_path, "proxy"))
    (proxy / "images" / "s1.jpg").write_bytes(b"x" * 100)
    (proxy / "annotations.jsonl").write_text('{"sample_id": "s1"}\n{"sample_id": "s2"}\n')
    data = {"proxy": str(proxy), "mining_pool": "s3://data/mining_pool", "benchmark": "s3://data/benchmark"}

    summary = PlanCompiler(harness.context).draft(task(data=data))["summary"]

    manifest_bytes = len('{"sample_id": "s1"}\n{"sample_id": "s2"}\n')
    assert summary["dataset_facts"] == {
        "proxy": {
            "source": "path", "location": str(proxy), "samples": 2, "images": 1, "bytes": 100 + manifest_bytes
        }
    }  # a location the gateway cannot look at (s3://) has none


def test_a_dataset_folder_gone_since_the_proposal_is_refused_at_approval(harness, tmp_path):
    """Approval checks the folders again (QAA-096: nothing runs over a folder that is not there)."""
    data = {role: dataset_folder(tmp_path, role) for role in ("proxy", "mining_pool", "benchmark")}
    compiler = PlanCompiler(harness.context)
    draft = compiler.draft(task(data=data))
    (Path(data["mining_pool"]) / "annotations.jsonl").unlink()
    (Path(data["mining_pool"]) / "images").rmdir()
    Path(data["mining_pool"]).rmdir()

    with pytest.raises(ValidationError) as error:
        compiler.compile(draft["task"], draft["digest"], HEADER)

    assert error.value.code == "invalid_task"
    gone = "data/mining_pool/uri: The mining_pool dataset folder"
    assert any(issue.startswith(gone) for issue in _issues(error))


def test_a_missing_dataset_folder_is_reported_with_the_loops_own_issues(harness, tmp_path):
    missing = str(tmp_path / "missing")
    data = {"proxy": missing, "mining_pool": missing, "benchmark": dataset_folder(tmp_path, "benchmark")}

    with pytest.raises(ValidationError) as error:
        PlanCompiler(harness.context).check(task(data=data))

    issues = _issues(error)
    assert any("proxy and mining_pool overlap" in issue for issue in issues), issues
    assert [issue.split(":")[0] for issue in issues if "does not exist" in issue] == [
        "data/proxy/uri",
        "data/mining_pool/uri",
    ]


def test_a_benchmark_given_if_present_may_be_missing(harness, tmp_path):
    data = {
        "proxy": dataset_folder(tmp_path, "proxy"),
        "mining_pool": dataset_folder(tmp_path, "mining_pool"),
        "benchmark": {"uri": str(tmp_path / "benchmark"), "if_present": True},
    }

    draft = PlanCompiler(harness.context).draft(task(data=data))

    assert draft["task"]["data"]["benchmark"]["if_present"] is True


def test_the_proposal_shows_the_teachers_methods_and_settings_and_the_request_changes_them(harness):
    compiler = PlanCompiler(harness.context)
    summary = compiler.draft(task())["summary"]
    assert summary["methods"] == {
        "gap_analysis": {"name": "task_metrics", "source": "default"},
        "mining": {"name": "knn_embedding", "source": "request"},
    }
    assert summary["model_config"] == {"model.variant": "fixture-v1", "train.num_gpus": 1}  # its shown_config

    changed = compiler.draft(task(model={"id": TEACHER_A, "config": {"model": {"variant": "fixture-v2"}}}))

    assert changed["summary"]["model_config"]["model.variant"] == "fixture-v2"
    expected = {"model": {"variant": "fixture-v2"}, "train": {"num_gpus": 1}}  # over the default preset's
    assert changed["first_gears"]["data_gear"]["config"] == expected


def test_a_preset_sets_its_settings_under_the_requests_own_and_the_proposal_names_it(harness):
    compiler = PlanCompiler(harness.context)

    preset = compiler.draft(task(model={"id": TEACHER_A, "preset": "wide"}))
    four_gpus = {"train": {"num_gpus": 4}}
    both = compiler.draft(task(model={"id": TEACHER_A, "preset": "wide", "config": four_gpus}))

    assert preset["summary"]["model_preset"] == "wide"
    wide = {"model": {"variant": "fixture-v2"}, "train": {"num_gpus": 2}}
    assert preset["first_gears"]["data_gear"]["config"] == wide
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


GATEWAY = {"model": "gateway-vlm", "base_url": "https://llm.example/v1/", "api_key_env": "KHAI_LLM_API_KEY"}


def gateway_site(harness):
    """The fixture site with the gateway's LLM endpoint: the methods that call one default to it."""
    return replace(harness.context, defaults=load(endpoint_defaults(GATEWAY)), llm_endpoint=GATEWAY)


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
    # Without the gateway's endpoint: the CV defaults' own VLM.
    shipped = load()["methods"]["gap_analysis"]["astra_attribute"]
    default = gap_analysis(PlanCompiler(harness.context), astra())
    assert default["vlm"] == {"model": shipped["model"], "base_url": shipped["base_url"], "source": "default"}
    # A gap analysis that asks no VLM names none: the task's metrics, or Astra with its verification off.
    assert "vlm" not in gap_analysis(compiler, task()["methods"])
    assert "vlm" not in gap_analysis(compiler, astra(verify=False))


SDG = {  # the gateway's /model sdg services, as the synthetic method's params name them
    "generator": {"base_url": "http://generator.example/v1", "model": "z-image"},
    "verifier": {
        "base_url": "https://vlm.example/v1", "model": "pas-vlm", "api_key_env": "KHAI_SDG_VERIFIER_KEY",
    },
}
DEFT_VLM = {"model": "deft-vlm", "base_url": "https://deft.example/v1", "api_key_env": "KHAI_DEFT_API_KEY"}
ZIMAGE = {**task()["methods"], "synthetic": {"name": "zimage_t2i_v2"}}


def synthetic_data(context, request):
    return PlanCompiler(context).draft(request)["summary"]["synthetic_data"]


def test_the_proposal_says_the_rounds_may_generate_synthetic_data_with_what_and_how(harness):
    """With a synthetic method that can generate and /model sdg set, the proposal says the plan's rounds may
    generate synthetic data: the method, its algorithm, the text-to-image model and verifier a round that
    generates calls (never a key), how much a round makes and when a round generates."""
    context = replace(harness.context, sdg_endpoint=SDG, vlm_endpoint=DEFT_VLM)
    shown = synthetic_data(context, task(methods=ZIMAGE))

    assert (shown["used"], shown["method"], shown["source"]) == (True, "zimage_t2i_v2", "request")
    assert shown["text_to_image_model"] == {"model": "z-image", "base_url": "http://generator.example/v1"}
    assert shown["verifier"] == {"model": "pas-vlm", "base_url": "https://vlm.example/v1", "kind": "chat VLM"}
    assert shown["follow_up_vlm"] == {"model": "deft-vlm", "base_url": "https://deft.example/v1"}
    assert (shown["algorithm"], shown["when"]) == (list(PAS_SDG_STEPS), GENERATION_RULE)
    own = load()["methods"]["synthetic"]["zimage_t2i_v2"]  # the CV defaults' pilot size and count per group
    assert shown["per_round"] == (
        f"at most {own['candidates']} candidate images (a pilot run), aiming at {own['count']} images for "
        "each failure group it generates for"
    )
    assert "KHAI_SDG_VERIFIER_KEY" not in str(shown) and "KHAI_DEFT_API_KEY" not in str(shown)
    # A verifier without a model is a PAS verify service; without a DEFT VLM there is no follow-up check.
    service = {**SDG, "verifier": {"base_url": "https://verify.example"}}
    pilot = {**ZIMAGE, "synthetic": {"name": "zimage_t2i_v2", "params": {"candidates": 40}}}
    other = synthetic_data(replace(harness.context, sdg_endpoint=service), task(methods=pilot))
    assert other["verifier"] == {"base_url": "https://verify.example", "kind": "PAS verify service"}
    assert other["follow_up_vlm"] is None
    assert other["per_round"].startswith("at most 40 candidate images")  # the request's own pilot size


def test_the_proposal_says_plainly_when_the_plan_generates_no_synthetic_data_and_why(harness):
    with_sdg = replace(harness.context, sdg_endpoint=SDG)
    # /model sdg sets no text-to-image model and verifier
    assert synthetic_data(harness.context, task(methods=ZIMAGE)) == {
        "used": False,
        "method": "zimage_t2i_v2",
        "reason": "no text-to-image model and verifier are set (/model → sdg sets them), so every round "
        "mines the data pool",
    }
    # a synthetic method that cannot generate for a round
    copy = synthetic_data(with_sdg, task(methods={**ZIMAGE, "synthetic": {"name": "copy_paste"}}))
    assert copy["reason"].startswith("its synthetic method copy_paste cannot generate for a DEFT round")
    # neither the request nor the teacher names one
    plain = synthetic_data(with_sdg, task())
    assert (plain["used"], plain["method"]) == (False, None)
    assert plain["reason"] == (
        f"neither the request nor the model {TEACHER_A} names a synthetic method, so every round mines the "
        "data pool"
    )
    # a workflow without DEFT rounds
    evaluate = _without_benchmark(task(workflow="evaluate", kpi={"objectives": [{"metric": "miou"}]}))
    del evaluate["deployment"]
    del evaluate["data"]["mining_pool"]
    once = synthetic_data(with_sdg, evaluate)
    assert (once["used"], once["reason"]) == (False, "the workflow Evaluation has no DEFT rounds")


def test_the_proposal_shows_the_pas_teachers_own_synthetic_method(harness):
    """siglip2-pas names zimage_t2i_v2 itself (its catalog's ``methods``): the proposal shows it as the
    model's."""
    pas = {"id": "siglip2-pas", "model": "siglip2-pas", "checkpoint": checkpoint("pas")}
    context = replace(site([*BINDINGS, pas]), sdg_endpoint=SDG)
    request = task(task=["embedding.retrieval.v1"], model={"id": "siglip2-pas"}, methods={},
                   kpi={"objectives": [{"metric": "retrieval_map", "target": 0.9}]},
                   deployment={"device": "gpu", "runtime": "ort"})
    summary = PlanCompiler(context).draft(request)["summary"]
    shown = summary["synthetic_data"]
    assert (shown["used"], shown["method"], shown["source"]) == (True, "zimage_t2i_v2", "model")
    assert summary["methods"]["gap_analysis"]["name"] == "astra_attribute"  # the model's own, as before
    assert "synthetic" not in summary["methods"]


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
        harness.context, defaults=load(endpoint_defaults(VLM)), llm_endpoint=GATEWAY, vlm_endpoint=VLM
    )


def test_with_its_own_vlm_endpoint_the_gap_analysis_asks_it_by_default_and_is_not_checked(harness):
    check = VlmCheck()
    draft = PlanCompiler(vlm_site(harness), vlm_check=check).draft(task(methods=astra()))
    gap = draft["summary"]["methods"]["gap_analysis"]
    assert gap["vlm"] == {"model": "site-vlm", "base_url": VLM["base_url"], "source": "gateway"}
    assert "params" not in draft["task"]["methods"]["gap_analysis"]  # nothing filled: the defaults ask it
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
    ("model", "expected"),
    [
        ({"id": TEACHER_A, "config": {"train": {"num_gpus": "two"}}}, "model/config/train/num_gpus"),
        (
            {"id": TEACHER_A, "config": {"train": {"num_nodes": 4}}},
            "model/config/train/num_nodes: KHAI v0.1 runs a plan on a single instance (one worker);"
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
    assert site([exporting]).host(BINDINGS[0]["id"]).operations == ("evaluate", "export", "predict", "train")
    with pytest.raises(KhaiError) as error:
        site([{**BINDINGS[0], "operations": ["evaluate", "quantize"]}])
    assert error.value.code == "invalid_binding"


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

    assert not any("metric" in line for line in draft["defaults_applied"])


def test_site_defaults_fill_what_the_task_leaves_out_and_report_it(harness):
    defaults = SiteDefaults(
        {
            "request": {
                "budget": {"gpu_hours": 4},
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

    with pytest.raises(ValidationError) as refused:
        PlanCompiler(harness.context).draft(value)

    assert any(issue.startswith("deployment:") for issue in _issues(refused))


def host_binding(methods=None):
    """A host binding whose catalog entry declares ``methods`` (none by default)."""
    manifest = {"methods": methods} if methods else {}
    return SimpleNamespace(binding=SimpleNamespace(config={}, spec=SimpleNamespace(manifest=manifest)))


def test_the_data_gear_job_is_a_core_request_and_converts_back_to_the_run_settings(harness, tmp_path):
    gears = PlanCompiler(harness.context).draft(task())["first_gears"]
    inputs = StageInputs(gears, host_binding(), tmp_path, "plan-1", 1)

    envelope = DataGearSession().job(inputs, {})
    job = run_job(envelope)

    assert DataGearRequest.check(envelope["request"], "request") is envelope["request"]
    assert "benchmark" not in envelope["request"]["datasets"]
    assert envelope["heldout"] == {"benchmark": gears["datasets"]["benchmark"]}
    mining = envelope["request"]["data_gear"]["methods"]["mining"]
    assert mining["name"] == "knn_embedding"
    assert {key: mining["params"][key] for key in POLICY} == POLICY  # the request's, over the defaults
    assert job["methods"]["mining"] == mining
    assert "selection_policy" not in job["settings"]
    assert (job["binding"], job["checkpoint"]) == (
        gears["model"]["model_id"],
        gears["model"]["checkpoint"],
    )
    assert job["data"] == gears["datasets"]


def test_a_request_that_chooses_hybrid_mining_names_it_with_its_params(harness, tmp_path):
    """The request's ``hybrid_mining`` with the params it gives, the others the defaults' (exploration off
    without a prompt bank); the run gets the same method."""
    chosen = {"name": "hybrid_mining", "params": {"max_samples": 200, "neighbors_per_query": 4}}
    gears = PlanCompiler(harness.context).draft(task(methods={"mining": chosen}))["first_gears"]
    inputs = StageInputs(gears, host_binding(), tmp_path, "plan-1", 1)

    envelope = DataGearSession().job(inputs, {})
    job = run_job(envelope)

    mining = envelope["request"]["data_gear"]["methods"]["mining"]
    assert mining["name"] == "hybrid_mining"
    assert mining["params"] == {"max_samples": 200, "neighbors_per_query": 4}  # only the request's
    # completed over the defaults
    run = with_methods(load(), job["methods"])["methods"]["mining"]["hybrid_mining"]
    default_similarity = method_params("mining", "hybrid_mining")["min_similarity"]
    assert (run["max_samples"], run["min_similarity"]) == (200, default_similarity)
    assert job["methods"]["mining"] == mining
    other = {**mining, "name": "uncertainty"}
    unknown = {**envelope["request"], "data_gear": {**envelope["request"]["data_gear"]}}
    unknown["data_gear"]["methods"] = {"mining": other}
    with pytest.raises(KhaiError):
        run_job({**envelope, "request": unknown})


def test_the_teachers_catalog_methods_apply_unless_the_request_chooses_others(harness, tmp_path):
    """A catalog entry's ``methods`` (siglip2-pas: Astra) are the plan's unless its request names another."""
    own = host_binding({"gap_analysis": "astra_attribute"})
    gears = PlanCompiler(harness.context).draft(task())["first_gears"]
    inputs = StageInputs(gears, own, tmp_path, "plan-1", 1)
    data_gear = DataGearSession().job(inputs, {})["request"]["data_gear"]
    methods, proxy = data_gear["methods"], location(gears["datasets"]["proxy"]).removeprefix("file://")
    vocab = str(Path(proxy).parent / "vocab")  # the dataset's
    assert data_gear["config"]["gap_options"]["vocab_dir"] == vocab
    assert methods["gap_analysis"] == {"name": "astra_attribute", "params": {}}
    # completed over the site's defaults: a gateway's VLM endpoint and key variable stay the site's
    gateway = {"astra_attribute": {"model": "gw", "api_key_env": "KHAI_LLM_API_KEY"}}
    site = load({"methods": {"gap_analysis": gateway}})
    astra = with_methods(site, methods)["methods"]["gap_analysis"]["astra_attribute"]
    assert (astra["model"], astra["api_key_env"]) == ("gw", "KHAI_LLM_API_KEY")
    chosen = {"gap_analysis": {"name": "task_metrics"}}
    gears = PlanCompiler(harness.context).draft(task(methods=chosen))["first_gears"]
    inputs = StageInputs(gears, own, tmp_path, "plan-1", 1)
    methods = DataGearSession().job(inputs, {})["request"]["data_gear"]["methods"]
    assert methods["gap_analysis"]["name"] == "task_metrics"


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
    envelope = DataGearSession().job(StageInputs(gears, host_binding(), tmp_path, "plan-1", 1), {})
    sessions = DataGearSessions(GearSite(context, tmp_path))
    job = sessions.job(envelope)
    public = {key: expected[key] for key in ("model", "base_url")}
    assert job["decision_endpoint"] == public
    if job["methods"]["gap_analysis"]["name"] == "astra_attribute":
        assert {key: job["methods"]["gap_analysis"]["params"][key] for key in expected} == expected


def test_the_synthetic_method_writes_rows_in_the_datasets_pas_vocabulary(harness, tmp_path):
    """A catalog's ``zimage_t2i_v2`` (siglip2-pas) gets the dataset's PAS vocabulary folder, as Astra does."""
    own = host_binding({"gap_analysis": "astra_attribute", "synthetic": "zimage_t2i_v2"})
    gears = PlanCompiler(harness.context).draft(task())["first_gears"]
    envelope = DataGearSession().job(StageInputs(gears, own, tmp_path, "plan-1", 1), {})
    data_gear = envelope["request"]["data_gear"]
    proxy = location(gears["datasets"]["proxy"]).removeprefix("file://")
    vocab = str(Path(proxy).parent / "vocab")
    assert data_gear["methods"]["synthetic"] == {"name": "zimage_t2i_v2", "params": {"vocab_dir": vocab}}


def test_a_plans_synthetic_method_is_pinned_to_the_gateways_sdg_services_and_vlm():
    sdg = {
        "generator": {"base_url": "http://127.0.0.1:8091/v1", "model": "Tongyi-MAI/Z-Image-Turbo"},
        "verifier": {"base_url": "https://pas.example/v1", "api_key_env": "KHAI_SDG_KEY_V"},
    }
    vlm = {"model": "qwen3-vl", "base_url": "http://vlm.local:8000/v1", "api_key_env": "KHAI_DEFT_API_KEY"}
    astra_method = {"name": "astra_attribute", "params": {"verify": False}}
    methods = {"synthetic": {"name": "zimage_t2i_v2", "params": {"count": 5}}, "gap_analysis": astra_method}

    pin_sdg(SimpleNamespace(sdg_endpoint=sdg, vlm_endpoint=vlm), methods)

    assert methods["synthetic"] == {"name": "zimage_t2i_v2", "params": {"count": 5, **sdg, "vlm": vlm}}
    assert methods["gap_analysis"] == astra_method
    # services already pinned stay: a plan's Jobs call the services it started with
    moved = {name: {**endpoint, "base_url": "http://elsewhere/v1"} for name, endpoint in sdg.items()}
    pin_sdg(SimpleNamespace(sdg_endpoint=moved, vlm_endpoint=None), methods)
    assert methods["synthetic"]["params"] == {"count": 5, **sdg, "vlm": vlm}
    # without an SDG profile nothing is pinned, and another synthetic method is left alone
    bare = {"synthetic": {"name": "zimage_t2i_v2", "params": {}}}
    pin_sdg(SimpleNamespace(sdg_endpoint=None, vlm_endpoint=None), bare)
    assert bare == {"synthetic": {"name": "zimage_t2i_v2", "params": {}}}
    other = {"synthetic": {"name": "another", "params": {}}}
    pin_sdg(SimpleNamespace(sdg_endpoint=sdg, vlm_endpoint=vlm), other)
    assert other == {"synthetic": {"name": "another", "params": {}}}


def test_deterministic_v2_mines_only_with_its_own_gap_analysis(harness, tmp_path):
    """``deterministic_v2`` mining mines the gaps of the ``deterministic_v2`` gap analysis, which reads the
    dataset's PAS vocabulary; with any other gap analysis the run refuses it."""
    own = host_binding({"gap_analysis": "astra_attribute"})
    both = {"gap_analysis": {"name": "deterministic_v2"}, "mining": {"name": "deterministic_v2"}}
    gears = PlanCompiler(harness.context).draft(task(methods=both))["first_gears"]
    envelope = DataGearSession().job(StageInputs(gears, own, tmp_path, "plan-1", 1), {})
    data_gear = envelope["request"]["data_gear"]
    proxy = location(gears["datasets"]["proxy"]).removeprefix("file://")
    assert data_gear["config"]["gap_options"]["vocab_dir"] == str(Path(proxy).parent / "vocab")
    assert run_job(envelope)["methods"] == {"gap_analysis": {"name": "deterministic_v2", "params": {}},
                                            "mining": {"name": "deterministic_v2", "params": {}}}
    mining_only = {"mining": {"name": "deterministic_v2"}}
    gears = PlanCompiler(harness.context).draft(task(methods=mining_only))["first_gears"]
    envelope = DataGearSession().job(StageInputs(gears, own, tmp_path, "plan-1", 1), {})
    with pytest.raises(KhaiError) as refused:
        run_job(envelope)
    assert "astra_attribute" in refused.value.message


def test_the_model_gear_job_is_a_core_request_and_converts_back_to_the_run_settings(harness, tmp_path):
    gears = PlanCompiler(harness.context).draft(task())["first_gears"]
    teacher_uri = (tmp_path / "trained.pth").as_uri()
    inputs = StageInputs(gears, None, tmp_path, "plan-1", 3, trained_teacher=teacher_uri)

    envelope = ModelGearSession().job(inputs, {})
    job = run_model_gear_job(envelope)

    assert ModelGearRequest.check(envelope["request"], "request") is envelope["request"]
    assert "benchmark" not in envelope["request"]["datasets"]
    assert envelope["request"]["model_gear"]["search"] == [{"method": "catalog"}]
    assert job["settings"]["deployment"] == gears["model_gear"]["deployment"]
    assert job["settings"]["search_space"] == {"method": "catalog"}
    assert (job["teacher"], job["kpi"], job["revision"]) == (teacher_uri, gears["kpi"], 3)


def test_the_plans_gpu_type_goes_with_both_gear_sessions(harness, tmp_path):
    """Each gear session's request and job carry the plan's GPU type, which the session chooses its worker
    by; a plan without one sends none."""
    gears = PlanCompiler(harness.context).draft(task())["first_gears"]
    data = StageInputs(gears, host_binding(), tmp_path, "plan-1", 1, gpu_type="A100")
    model = replace(data, binding=None, trained_teacher=(tmp_path / "trained.pth").as_uri())

    envelope = DataGearSession().job(data, {})
    assert DataGearRequest.check(envelope["request"], "request")["gpu_type"] == "A100"
    assert run_job(envelope)["gpu_type"] == "A100"
    envelope = ModelGearSession().job(model, {})
    assert ModelGearRequest.check(envelope["request"], "request")["gpu_type"] == "A100"
    assert run_model_gear_job(envelope)["gpu_type"] == "A100"

    envelope = DataGearSession().job(replace(data, gpu_type=None), {})
    assert "gpu_type" not in envelope["request"]
    assert run_job(envelope)["gpu_type"] is None


def test_the_plans_gpus_go_with_both_gear_sessions(harness, tmp_path):
    """Each gear session's request and job carry the GPUs the plan names (host indexes), which its
    containers get; a plan without them sends none (its containers get every GPU)."""
    gears = PlanCompiler(harness.context).draft(task())["first_gears"]
    data = StageInputs(gears, host_binding(), tmp_path, "plan-1", 1, gpu_devices=(2, 3))
    model = replace(data, binding=None, trained_teacher=(tmp_path / "trained.pth").as_uri())

    envelope = DataGearSession().job(data, {})
    assert DataGearRequest.check(envelope["request"], "request")["gpu_devices"] == [2, 3]
    assert run_job(envelope)["gpu_devices"] == [2, 3]
    envelope = ModelGearSession().job(model, {})
    assert ModelGearRequest.check(envelope["request"], "request")["gpu_devices"] == [2, 3]
    assert run_model_gear_job(envelope)["gpu_devices"] == [2, 3]

    envelope = DataGearSession().job(replace(data, gpu_devices=None), {})
    assert "gpu_devices" not in envelope["request"]
    assert run_job(envelope)["gpu_devices"] is None


def test_the_plans_gpu_count_and_budget_basis_go_with_both_gear_sessions(harness, tmp_path):
    """Each gear session's request carries how many GPUs the plan asks for and its job whether the plan's
    GPU-hours count them (GPUs x hours); a plan approved before counts none."""
    gears = PlanCompiler(harness.context).draft(task())["first_gears"]
    data = StageInputs(gears, host_binding(), tmp_path, "plan-1", 1, gpu_count=2, budget_counts_gpus=True)
    model = replace(data, binding=None, trained_teacher=(tmp_path / "trained.pth").as_uri())

    envelope = DataGearSession().job(data, {})
    assert DataGearRequest.check(envelope["request"], "request")["gpu_count"] == 2
    assert (run_job(envelope)["gpu_count"], run_job(envelope)["budget_counts_gpus"]) == (2, True)
    envelope = ModelGearSession().job(model, {})
    assert ModelGearRequest.check(envelope["request"], "request")["gpu_count"] == 2
    job = run_model_gear_job(envelope)
    assert (job["gpu_count"], job["budget_counts_gpus"]) == (2, True)

    envelope = DataGearSession().job(replace(data, gpu_count=None, budget_counts_gpus=False), {})
    assert "gpu_count" not in envelope["request"] and "budget_counts_gpus" not in envelope
    assert (run_job(envelope)["gpu_count"], run_job(envelope)["budget_counts_gpus"]) == (None, False)


def test_a_given_value_is_never_replaced_by_a_default(harness):
    defaults = SiteDefaults({"request": {"budget": {"gpu_hours": 4, "wall_clock_s": 600}}})

    draft = PlanCompiler(harness.context, defaults).draft(task())

    assert draft["task"]["budget"] == {"gpu_hours": 10, "wall_clock_s": 600}


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        (
            {"kpi": {"objectives": [{"metric": "accuracy", "target": 0.9}]}},
            "has no metric accuracy; its metrics (with bounds) are miou [0, 1], pixel_accuracy [0, 1]",
        ),
        ({"kpi": {"objectives": [{"metric": "miou", "target": 1.5}]}}, "Target 1.5 is outside miou"),
        ({"kpi": {"objectives": [{"metric": "miou"}]}}, "at least one objective needs a target"),
        (
            {"data": {"proxy": "s3://data/a", "mining_pool": "s3://data/a", "benchmark": "s3://b"}},
            "proxy and mining_pool overlap: both use s3://data/a",
        ),
        ({"data": {"proxy": "s3://data/proxy"}}, "requires ['mining_pool']"),
        ({"model": {"id": "ghost"}}, "No site binding serves"),
        ({"model": {"id": WEAK}}, "does not permit every operation"),
        ({"methods": {"mining": {"name": "no_such_method"}}}, "methods"),
    ],
)
def test_invalid_tasks_list_their_issues(harness, changes, expected):
    with pytest.raises(ValidationError) as error:
        PlanCompiler(harness.context).check(task(**changes))

    assert error.value.code == "invalid_task"
    assert any(expected in issue for issue in _issues(error)), _issues(error)


def test_compile_refuses_a_task_that_differs_from_the_confirmed_draft(harness):
    compiler = PlanCompiler(harness.context)
    confirmed = compiler.draft(task())["digest"]
    changed = task(kpi={"objectives": [{"metric": "miou", "target": 0.5}], "guards": [LATENCY_GUARD]})

    with pytest.raises(ValidationError) as error:
        compiler.compile(changed, confirmed, HEADER)

    assert error.value.code == "unconfirmed_task"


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
    assert gears["model_gear"] == {"deployment": task()["deployment"], "settings": {}}
    assert gears["data_gear"] == {"config": {"model": {"variant": "fixture-v1"}, "train": {"num_gpus": 1}}}
    assert gears["methods"] == task()["methods"]
    assert gears["budget"] == {"gpu_hours": 10}


def _context(harness, hours=10.0) -> GearsContext:
    return GearsContext(task=PlanCompiler(harness.context).draft(task())["task"], gpu_hours_left=hours)


def test_gears_copy_the_plan_fields_the_agent_cannot_change(harness):
    context = _context(harness)
    draft = teacher(budget={"gpu_hours": 2}, data_gear={"epochs": 3, "config": {"seed": 7}})

    gears = Teachers(harness.context).compile(draft, context)

    assert gears["datasets"] == context.task["data"]
    assert gears["kpi"] == context.task["kpi"]
    assert gears["budget"] == {"gpu_hours": 2}
    assert gears["data_gear"] == {"epochs": 3, "config": {"seed": 7}}
    assert gears["methods"] == context.task["methods"]
    assert gears["model"] == {"model_id": TEACHER_B, "checkpoint": checkpoint("b")}


def test_each_teacher_gets_the_sites_loop_time_unless_its_draft_gives_one(harness):
    context = _context(harness)
    teachers = Teachers(harness.context, wall_clock_s=3600)

    assert teachers.compile(teacher(), context)["budget"] == {"gpu_hours": 10.0, "wall_clock_s": 3600}
    own = teacher(budget={"gpu_hours": 2, "wall_clock_s": 600})
    assert teachers.compile(own, context)["budget"] == {"gpu_hours": 2, "wall_clock_s": 600}
    assert "wall_clock_s" not in Teachers(harness.context).compile(teacher(), context)["budget"]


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
        (teacher(TEACHER_A, data_gear={"config": {"seed": "x"}}), 10.0, "data_gear/config/seed"),
        (teacher(TEACHER_A, data_gear={"iterations": 0}), 10.0, "data_gear"),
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


# --- the optional benchmark (the workflow declares it; the draft warns when none is given)


def _without_benchmark(task_value: dict) -> dict:
    """``task_value`` with only the required DEFT roles staged."""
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
                "(validation) set only, and no samples are kept apart as a test set. Give a "
                "benchmark location to add one, or approve to run without it."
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
                "The benchmark is taken from s3://root/benchmark if that folder exists when the "
                "plan starts; without it the plan is judged on the proxy (validation) set only "
                "and no samples are kept apart as a test set."
            ),
        }
    ]


def test_a_data_root_with_its_benchmark_folder_completes_like_the_roles_given_by_role(harness, tmp_path):
    """QAA-130: the same data gives the same task whether the agent writes ``data_root`` or each role's
    folder: a benchmark folder the gateway finds under the data root is recorded plainly (no
    ``if_present``, no conditional warning)."""
    root = tmp_path / "pas"
    roles = {role: dataset_folder(root, role) for role in ("proxy", "mining_pool", "benchmark")}
    by_root = {key: value for key, value in task().items() if key != "data"}
    compiler = PlanCompiler(harness.context)

    from_root = compiler.draft({**by_root, "data_root": f"{root}/"})
    by_role = compiler.draft(task(data=roles))

    assert from_root["task"]["data"] == by_role["task"]["data"]
    benchmark = from_root["task"]["data"]["benchmark"]
    assert benchmark["uri"] == roles["benchmark"] and "if_present" not in benchmark
    assert "warnings" not in from_root["summary"] and "warnings" not in by_role["summary"]
    assert f'data.benchmark = "{roles["benchmark"]}" (from the data root, found there)' in (
        from_root["defaults_applied"]
    )


def test_a_data_root_without_a_benchmark_folder_still_takes_it_if_present(harness, tmp_path):
    root = tmp_path / "pas"
    for role in ("proxy", "mining_pool"):
        dataset_folder(root, role)
    partial = {key: value for key, value in task().items() if key != "data"}

    draft = PlanCompiler(harness.context).draft({**partial, "data_root": str(root)})

    benchmark = draft["task"]["data"]["benchmark"]
    assert (benchmark["uri"], benchmark["if_present"]) == (f"{root}/benchmark", True)
    assert [warning["code"] for warning in draft["summary"]["warnings"]] == ["benchmark_if_present"]


def test_if_present_on_a_required_role_is_refused(harness):
    value = task()
    value["data"]["proxy"] = {"uri": "s3://data/proxy", "if_present": True}

    with pytest.raises(ValidationError) as error:
        PlanCompiler(harness.context).draft(value)

    assert any("if_present" in issue for issue in _issues(error)), _issues(error)


def test_the_draft_warns_only_when_a_step_reads_a_benchmark_the_task_lacks(harness):
    compiler = PlanCompiler(harness.context)

    assert "warnings" not in compiler.draft(task())["summary"]  # the benchmark is given
    # Mining only and evaluation read no benchmark role, so they raise no warning without one.
    mining = _without_benchmark(
        task(workflow={"intent": {"mine": True}}, kpi={"objectives": [{"metric": "miou"}]})
    )
    del mining["deployment"]
    assert "warnings" not in compiler.draft(mining)["summary"]
    evaluate = _without_benchmark(task(workflow="evaluate", kpi={"objectives": [{"metric": "miou"}]}))
    del evaluate["deployment"]
    del evaluate["data"]["mining_pool"]
    assert "warnings" not in compiler.draft(evaluate)["summary"]


def test_a_deft_task_still_requires_the_mining_pool(harness):
    with pytest.raises(ValidationError) as error:
        PlanCompiler(harness.context).draft(
            task(data={"proxy": "s3://data/proxy", "benchmark": "s3://data/benchmark"})
        )

    assert any("mining_pool" in issue for issue in _issues(error)), _issues(error)


def test_a_custom_workflow_reading_benchmark_must_give_or_declare_it(harness):
    """A workflow whose steps read the benchmark that does not declare it optional requires one."""
    config = deepcopy(resolve_workflow("deft_mining").config)
    config["id"] = "custom_deft"
    del config["optional_roles"]

    with pytest.raises(ValidationError) as error:
        PlanCompiler(harness.context).draft(_without_benchmark(task(workflow=config)))

    assert any("benchmark" in issue for issue in _issues(error)), _issues(error)
    # Declared optional, the same workflow is valid without a benchmark.
    config["id"] = "custom_deft_optional"
    config["optional_roles"] = ["benchmark"]
    assert "warnings" in PlanCompiler(harness.context).draft(
        _without_benchmark(task(workflow=config))
    )["summary"]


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


def test_sibling_folders_under_one_data_root_are_not_an_overlap(harness, tmp_path):
    roles = ("proxy", "mining_pool", "benchmark")
    data = {role: dataset_folder(tmp_path / "d", role) for role in roles}
    PlanCompiler(harness.context).check(task(data=data))
