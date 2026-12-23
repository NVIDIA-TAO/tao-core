# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Selection metadata and runtime configuration remain independent and compatible."""

import json
from pathlib import Path

import pytest
import yaml

from khai.core.cv import catalog
from khai.core.cv.config import load_model, loader, model_schema
from khai.core.cv.defaults import load
from khai.core.cv.schema.packs import ModelMetadata


def _probe_module():
    """The declared probe model's configuration module."""
    return loader._configuration("probe-model")


@pytest.mark.parametrize("model_id", ["probe-model"])
def test_model_configuration_returns_independent_json_values(model_id, declared_test_models):
    """Callers can modify resolved defaults and schemas without affecting later calls."""
    config = load_model(model_id, {"device": "cpu"})
    assert config["device"] == "cpu"
    config["model"].clear()
    assert load_model(model_id)["model"]
    schema = model_schema(model_id)
    schema["properties"].clear()
    assert model_schema(model_id)["properties"]
    assert json.loads(json.dumps(load_model(model_id))) == load_model(model_id)


def test_python_then_yaml_then_caller_override_precedence(tmp_path, monkeypatch, declared_test_models):
    """A recipe selects values over Python defaults; caller overrides take final precedence."""
    recipe = {"seed": 3, "model": {"variant": "recipe-v2"}}
    (tmp_path / "experiment.yaml").write_text(yaml.safe_dump(recipe))
    monkeypatch.setattr(_probe_module(), "__file__", str(tmp_path / "default_config.py"))
    loader._recipe.cache_clear()
    try:
        python_defaults = _probe_module().ExperimentConfig().model_dump(mode="json")
        assert python_defaults["seed"] == 7
        assert python_defaults["model"]["variant"] == "probe-v1"
        config = load_model("probe-model", {"seed": 11})
        assert config["seed"] == 11
        assert config["model"]["variant"] == "recipe-v2"
        assert config["options"]["top_k"] == python_defaults["options"]["top_k"]
    finally:
        loader._recipe.cache_clear()


@pytest.mark.parametrize("recipe", [[], None, {"unexpected": 1}, {"options": {"strength": "strong"}}])
def test_invalid_packaged_recipe_fails_before_execution(tmp_path, monkeypatch, recipe, declared_test_models):
    """Broken YAML recipes never become worker defaults."""
    (tmp_path / "experiment.yaml").write_text(yaml.safe_dump(recipe))
    monkeypatch.setattr(_probe_module(), "__file__", str(tmp_path / "default_config.py"))
    loader._recipe.cache_clear()
    try:
        with pytest.raises(ValueError):
            load_model("probe-model")
    finally:
        loader._recipe.cache_clear()


def _probe_presets(tmp_path, monkeypatch, presets):
    """Point the probe model at a folder with an empty recipe and ``presets`` (name -> file content)."""
    (tmp_path / "experiment.yaml").write_text(yaml.safe_dump({}))
    (tmp_path / loader.PRESETS_DIR).mkdir()
    for name, preset in presets.items():
        (tmp_path / loader.PRESETS_DIR / f"{name}.yaml").write_text(yaml.safe_dump(preset))
    monkeypatch.setattr(_probe_module(), "__file__", str(tmp_path / "default_config.py"))
    loader._reset_caches()


def test_a_models_default_preset_is_part_of_its_defaults(tmp_path, monkeypatch, declared_test_models):
    presets = {
        "one": {"description": "seed 3", "config": {"seed": 3}, "default": True},
        "two": {"description": "seed 4", "config": {"seed": 4}},
    }
    _probe_presets(tmp_path, monkeypatch, presets)
    try:
        assert load_model("probe-model")["seed"] == 3
        assert loader.model_recipe("probe-model")["presets"] == presets
    finally:
        loader._reset_caches()


VALID = {"description": "seed 3", "config": {"seed": 3}, "default": True}


@pytest.mark.parametrize(
    "presets",
    [
        {"broken": []},
        {"broken": {"config": {"seed": 1}, "default": True}},
        {"broken": {"description": "no config", "default": True}},
        {"broken": {"description": "unknown setting", "config": {"unexpected": 1}, "default": True}},
        {"broken": {"description": "wrong type", "config": {"seed": "one"}, "default": True}},
        {"broken": {"description": "default must be true", "config": {"seed": 1}, "default": False}},
        {"one": {"description": "no default", "config": {"seed": 1}}},
        {"one": VALID, "two": VALID},
        {"one": VALID, "two": {"description": "other setting", "config": {"model": {"variant": "x"}}}},
    ],
)
def test_an_invalid_preset_fails_before_any_request_uses_it(
    tmp_path, monkeypatch, presets, declared_test_models
):
    """A preset must describe itself and leave the model's configuration valid; a model has exactly one
    default preset, and all its presets set the same settings."""
    _probe_presets(tmp_path, monkeypatch, presets)
    try:
        with pytest.raises(ValueError):
            loader.model_recipe("probe-model")
    finally:
        loader._reset_caches()


def test_a_model_without_presets_has_none_in_its_recipe(declared_test_models):
    assert "presets" not in loader.model_recipe("probe-model")


@pytest.mark.parametrize("model_id", ["missing", "../probe-model", "probe_model", ""])
def test_model_configuration_requires_a_registered_public_id(model_id):
    """Configuration lookup never imports or reads paths supplied as model identifiers."""
    with pytest.raises(ValueError, match="Unknown model configuration"):
        load_model(model_id)


def test_merge_keeps_union_fields_whole_and_merges_plain_objects():
    """A composite field (``anyOf``/``oneOf``/``allOf``/``not``) is a complete document: an override replaces
    it, never merging keys of another member; plain object fields still merge by key.
    """
    schema = {"type": "object",
              "properties": {"adapters": {"anyOf": [{"$ref": "#/$defs/tower"}, {"type": "null"}]},
                             "options": {"type": "object"}},
              "$defs": {"tower": {"type": "object", "properties": {"vision": {"type": "object"},
                                                                  "text": {"type": "object"}}}}}
    base = {"adapters": {"vision": {"rank": 64, "alpha": 128}, "text": {"rank": 64, "alpha": 128}},
            "options": {"a": 1, "b": 2}}
    merged = loader.merge(base, {"adapters": {"vision": {"rank": 2, "alpha": 8}}, "options": {"b": 3}},
                          schema)
    assert merged == {"adapters": {"vision": {"rank": 2, "alpha": 8}}, "options": {"a": 1, "b": 3}}
    merged = loader.merge(base, {"adapters": {"vision": {"rank": 2, "alpha": 8}}})  # schema-less tower
    assert merged["adapters"]["text"] == {"rank": 64, "alpha": 128}                 # merges as before


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_model_configuration_rejects_nonfinite_values(value, declared_test_models):
    """The public resolver accepts finite JSON only."""
    with pytest.raises(ValueError):
        load_model("probe-model", {"options": {"strength": value}})


def test_deployment_defaults_overrides_and_independence():
    """The public deployment loader validates overrides and returns independent values."""
    overrides = {"planner": {"selection": {"k": 5}}}
    assert load(overrides)["planner"]["selection"]["k"] == 5
    assert overrides == {"planner": {"selection": {"k": 5}}}
    config = load()
    config["planner"]["selection"]["k"] = 99
    assert load()["planner"]["selection"]["k"] == 3
    with pytest.raises(ValueError):
        load({"planner": {"selection": {"k": 0}}})
    assert not (Path(catalog.__file__).parents[2] / "config").exists()


def test_metadata_cannot_store_runtime_defaults_or_invalid_parameter_counts(catalog_models):
    """Selection facts have their own schema; runtime values cannot drift into the catalog."""
    metadata = catalog_models["probe_model"]
    for change in ({"defaults": {}}, {"config_schema": {}}, {"parameter_count": 0}):
        with pytest.raises(ValueError):
            ModelMetadata.check({**metadata, **change})
    ModelMetadata.check({**metadata, "parameter_count": 100})
