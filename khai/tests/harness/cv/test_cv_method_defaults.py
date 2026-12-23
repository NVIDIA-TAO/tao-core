# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A module's default method: tao-khai ships none; the gear that uses the module declares it
(``gear.yaml`` ``methods``) and a site replaces it under ``methods.<module>.default`` or
``gears.<gear name>.methods.<module>`` — one of the two, never two different methods.
"""

from types import SimpleNamespace

import pytest
from describe_fixtures import declarations as fixture_declarations
from describe_fixtures import documents as describe_documents
from describe_fixtures import methods as fixture_methods
from describe_fixtures import model_registry

from khai.core.cv.defaults import default_values, load
from khai.core.cv.resolved import job_values, method_choice, methods_table
from khai.core.cv.workflows.declarations import Declarations, installed
from khai.core.errors import ValidationError
from khai.harness.cv.offers import ImageRouting, Offers
from khai.harness.cv.registries.models import BindingRequest
from khai.harness.cv.runner.steps.layout import method_defaults

# What the installed gears' ``gear.yaml`` ``methods`` sections declare: ``compile`` and
# ``measure`` name none — the deploy image marks its own ``module_default`` methods instead.
DECLARED = {
    "gap_analysis": "task_metrics",
    "mining": "knn_embedding",
    "auto_labeling": "model_pseudo_label",
    "augment": "guided_augment",
    "nas": "catalog_variant",
    "distill": "logit_kd",
    "quantize": "ptq_int8",
}


def _gear(name: str, methods: dict[str, str]) -> dict:
    return {"gear": {"name": name, "title": name, "methods": methods}, "steps": {}, "workflows": {}}


def test_tao_khai_ships_no_default_method():
    assert default_values()["methods"] == {}


def test_the_installed_gears_give_the_table_tao_khai_listed_before():
    table = methods_table(load())
    assert table == {module: {"default": method} for module, method in DECLARED.items()}
    assert fixture_declarations().method_defaults() == DECLARED


def test_without_a_gear_a_module_has_no_default_method():
    with installed(Declarations()):
        assert methods_table(load()) == {}
        # described methods marked ``module_default`` still choose their modules
        resolved = job_values(load(), fixture_methods())["options"]["methods"]
        assert sorted(resolved) == ["compile", "measure"]
        assert resolved["compile"]["name"] == "tensorrt"
        assert resolved["measure"]["name"] == "trt_latency"
        with pytest.raises(ValidationError) as raised:
            method_choice(load(), "mining", methods=fixture_methods())
    assert raised.value.code == "unknown_method"
    assert "gear.yaml methods" in raised.value.info.message


@pytest.mark.parametrize(
    "overrides",
    [
        {"methods": {"mining": {"default": "hybrid_mining"}}},
        {"gears": {"data_gear": {"methods": {"mining": "hybrid_mining"}}}},
        {  # the same method under both keys is one choice
            "methods": {"mining": {"default": "hybrid_mining"}},
            "gears": {"data_gear": {"methods": {"mining": "hybrid_mining"}}},
        },
    ],
)
def test_a_site_replaces_a_modules_default_method_under_either_key(overrides):
    defaults = load(overrides)
    fixture_declarations().check_gear_overrides(defaults["gears"])
    table = methods_table(defaults)
    assert table["mining"]["default"] == "hybrid_mining"
    assert {module: entry["default"] for module, entry in table.items() if module != "mining"} == {
        module: method for module, method in DECLARED.items() if module != "mining"
    }
    assert method_choice(defaults, "mining", methods=fixture_methods())["name"] == "hybrid_mining"


def test_a_sites_params_override_keeps_the_gears_default_method():
    defaults = load({"methods": {"mining": {"knn_embedding": {"top_k": 3}}}})
    assert methods_table(defaults)["mining"] == {"default": "knn_embedding", "knn_embedding": {"top_k": 3}}
    assert method_choice(defaults, "mining", methods=fixture_methods())["params"]["top_k"] == 3


def test_two_different_default_methods_for_one_module_are_refused_naming_both_keys():
    with pytest.raises(ValueError) as raised:
        load(
            {
                "methods": {"mining": {"default": "knn_embedding"}},
                "gears": {"data_gear": {"methods": {"mining": "hybrid_mining"}}},
            }
        )
    message = str(raised.value)
    assert "methods.mining.default" in message
    assert "gears.data_gear.methods.mining" in message


def test_a_gears_method_override_names_a_module_the_gear_declares():
    declared = fixture_declarations()
    with pytest.raises(ValueError, match=r"gears\.data_gear\.methods\.quantize"):
        declared.check_gear_overrides({"data_gear": {"methods": {"quantize": "ptq_fp16"}}})
    with pytest.raises(ValueError, match=r"gears\.data_gear\.methods\.mining: must name a method"):
        declared.check_gear_overrides({"data_gear": {"methods": {"mining": ""}}})
    with pytest.raises(ValueError, match=r"gears\.data_gear\.methods: expected a mapping"):
        declared.check_gear_overrides({"data_gear": {"methods": ["mining"]}})


def test_a_gears_own_defaults_do_not_carry_its_method_overrides():
    overrides = {"data_gear": {"methods": {"mining": "hybrid_mining"}}}
    declared = fixture_declarations()
    assert declared.gear_defaults("data_gear", overrides) == declared.gear_defaults("data_gear")
    assert "methods" not in declared.gear_defaults("data_gear", overrides)


def test_two_gears_declaring_a_default_for_one_module_are_refused():
    both = Declarations.model_validate(
        {"gears": {"one": _gear("one", {"mining": "a"}), "two": _gear("two", {"mining": "b"})}}
    )
    with pytest.raises(ValueError, match="two gears: one and two"):
        both.method_defaults()

# --- default_for / module_default (items 5, 6) -------------------------------------

PAS_MODEL = {"traits": ["attribute_prompts"]}


def _contracted(**extra) -> dict:
    """A described method entry the way ``capabilities.methods`` carries one."""
    return {"schema": {"type": "object", "properties": {}}, "defaults": {}, **extra}


def test_a_described_methods_default_for_matches_the_bound_models_facts():
    methods = fixture_methods()
    choice = method_choice(load(), "gap_analysis", methods=methods, model=PAS_MODEL)
    assert choice["name"] == "astra_attribute"
    assert methods["gap_analysis.astra_attribute"]["default_for"] == {"traits": ["attribute_prompts"]}


def test_default_for_does_not_match_a_model_without_the_fact():
    methods = fixture_methods()
    for model in ({}, {"traits": ["other"]}, {"traits": []}):
        assert method_choice(load(), "gap_analysis", methods=methods, model=model)[
            "name"
        ] == "task_metrics"


def test_request_site_and_manifest_still_beat_a_default_for_match():
    methods = fixture_methods()
    named = {"method": {"name": "task_metrics"}}
    assert (
        method_choice(load(), "gap_analysis", named, methods=methods, model=PAS_MODEL)["name"]
        == "task_metrics"
    )
    site = load({"methods": {"gap_analysis": {"default": "deterministic_v2"}}})
    assert (
        method_choice(site, "gap_analysis", methods=methods, model=PAS_MODEL)["name"]
        == "deterministic_v2"
    )
    manifest = {**PAS_MODEL, "methods": {"gap_analysis": "task_metrics"}}
    assert (
        method_choice(load(), "gap_analysis", methods=methods, model=manifest)["name"]
        == "task_metrics"
    )


def test_default_for_sits_above_the_gears_default():
    # The data gear declares ``gap_analysis: task_metrics``; a default_for match still wins.
    choice = method_choice(load(), "gap_analysis", methods=fixture_methods(), model=PAS_MODEL)
    assert choice["name"] == "astra_attribute"


def test_two_methods_claiming_one_models_default_are_refused():
    methods = {
        **fixture_methods(),
        "gap_analysis.other_attribute": _contracted(default_for={"traits": ["attribute_prompts"]}
        ),
    }
    with pytest.raises(ValidationError) as raised:
        method_choice(load(), "gap_analysis", methods=methods, model=PAS_MODEL)
    assert raised.value.code == "ambiguous_method_default"
    assert "astra_attribute" in raised.value.info.message
    assert "other_attribute" in raised.value.info.message


def test_a_method_marked_its_modules_default_resolves_below_the_gears():
    methods = fixture_methods()
    # ``compile``/``measure`` name no default in any gear.yaml or defaults: the deploy
    # image's own ``module_default`` marks choose them.
    assert method_choice(load(), "compile", methods=methods)["name"] == "tensorrt"
    assert method_choice(load(), "measure", methods=methods)["name"] == "trt_latency"


def test_a_gear_default_still_beats_a_methods_module_default_mark():
    methods = {**fixture_methods(), "compile.other": _contracted()}
    with installed(
        Declarations.model_validate({"gears": {"alt": _gear("alt", {"compile": "other"})}})
    ):
        assert method_choice(load(), "compile", methods=methods)["name"] == "other"


def test_a_site_default_still_beats_a_methods_module_default_mark():
    methods = fixture_methods()
    defaults = load({"methods": {"compile": {"default": "local_compile"}}})
    methods = {**methods, "compile.local_compile": _contracted()}
    assert method_choice(defaults, "compile", methods=methods)["name"] == "local_compile"


def test_two_marks_for_one_module_are_refused_naming_both_images():
    docs = describe_documents()
    marked = {
        **docs,
        "alt_deploy": {
            **docs["deploy"],
            "capabilities": {
                **docs["deploy"]["capabilities"],
                "methods": {
                    **docs["deploy"]["capabilities"]["methods"],
                    "compile.alt_tensorrt": _contracted(module_default=True),
                },
            },
        },
    }
    offers = Offers.from_documents(
        marked, ImageRouting("pytorch", tuple(marked), {})
    )
    with pytest.raises(ValidationError) as raised:
        offers.methods()
    assert raised.value.code == "ambiguous_method_default"
    assert "deploy" in raised.value.info.message
    assert "alt_deploy" in raised.value.info.message


def test_a_layouts_method_defaults_resolve_against_the_bound_model():
    """The layout state's ``defaults.methods`` (``runner.steps.layout.method_defaults``) applies
    the same order to the bound model as ``effective_methods``: siglip2-pas's manifest
    ``methods`` resolve ``gap_analysis`` to ``deterministic_v2`` when the run makes no choice,
    and the params are built for the resolved method — exactly the keys of its described
    contract's ``defaults`` (what ``method_choice`` fills them from)."""
    methods = fixture_methods()
    binding = model_registry().bind(BindingRequest("siglip2-pas"))
    plan = SimpleNamespace(defaults=load(), choices={}, methods=methods, binding=binding)
    gap = method_defaults(plan)["gap_analysis"]
    assert gap["default"] == "deterministic_v2"
    contract = methods["gap_analysis.deterministic_v2"]
    assert set(gap["deterministic_v2"]) == set(contract["defaults"])
    assert gap["deterministic_v2"] == contract["defaults"]


def test_a_layouts_method_defaults_use_the_run_choice_when_there_is_one():
    """A run choice still wins over the model's own ``methods`` and carries its params."""
    methods = fixture_methods()
    binding = model_registry().bind(BindingRequest("siglip2-pas"))
    choices = {"gap_analysis": {"name": "task_metrics", "params": {"minimum_support": 7}}}
    plan = SimpleNamespace(defaults=load(), choices=choices, methods=methods, binding=binding)
    gap = method_defaults(plan)["gap_analysis"]
    assert gap["default"] == "task_metrics"
    assert gap["task_metrics"]["minimum_support"] == 7
