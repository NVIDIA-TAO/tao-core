# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Selection metadata and runtime configuration remain independent and compatible."""

import json
from pathlib import Path

import pytest
import yaml

from khai.core.cv import catalog
from khai.core.cv.config import load_model, model_schema
from khai.core.cv.config.models import loader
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


@pytest.mark.parametrize("model_id", ["missing", "../probe-model", "probe_model", ""])
def test_model_configuration_requires_a_registered_public_id(model_id):
    """Configuration lookup never imports or reads paths supplied as model identifiers."""
    with pytest.raises(ValueError, match="Unknown model configuration"):
        load_model(model_id)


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
