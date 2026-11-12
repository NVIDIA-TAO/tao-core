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
from khai.core.cv.config.models.siglip2 import default_config as image_config
from khai.core.cv.defaults import load
from khai.core.cv.schema.packs import ModelMetadata

MODELS = ["dinov3", "mask-grounding-dino", "oneformer", "segformer", "siglip2", "siglip2-pas"]


def test_catalog_contains_metadata_without_runtime_recipes(catalog_models):
    """Packaged selection facts contain no runtime configuration."""
    assert {row["id"] for row in catalog_models.values()} == set(MODELS)
    for row in catalog_models.values():
        assert "defaults" not in row and "config_schema" not in row
        ModelMetadata.check(row)


@pytest.mark.parametrize("model_id", MODELS)
def test_model_configuration_returns_independent_json_values(model_id):
    """Callers can modify resolved defaults and schemas without affecting later calls."""
    config = load_model(model_id, {"device": "cpu"})
    assert config["device"] == "cpu"
    config["model"].clear()
    assert load_model(model_id)["model"]
    schema = model_schema(model_id)
    schema["properties"].clear()
    assert model_schema(model_id)["properties"]
    assert json.loads(json.dumps(load_model(model_id))) == load_model(model_id)


def test_python_then_yaml_then_caller_override_precedence(tmp_path, monkeypatch):
    """A recipe selects values over Python defaults; caller overrides take final precedence."""
    recipe = {
        "model": {"variant": "siglip2-g-384"},
        "train": {"num_epochs": 2},
        "dataset": {"train": {"batch_size": 16}},
    }
    (tmp_path / "experiment.yaml").write_text(yaml.safe_dump(recipe))
    monkeypatch.setattr(image_config, "__file__", str(tmp_path / "default_config.py"))
    loader._recipe.cache_clear()
    try:
        python_defaults = image_config.ExperimentConfig().model_dump(mode="json")
        assert python_defaults["model"]["variant"] == "siglip2-base-patch16-224"
        assert load_model("siglip2")["train"]["num_epochs"] == 2
        overrides = {"train": {"num_epochs": 5}}
        config = load_model("siglip2", overrides)
        assert config["model"]["variant"] == "siglip2-g-384"
        assert config["train"]["num_epochs"] == 5 and config["dataset"]["train"]["batch_size"] == 16
        assert config["train"]["optim"] == python_defaults["train"]["optim"]
        assert overrides == {"train": {"num_epochs": 5}}
    finally:
        loader._recipe.cache_clear()


@pytest.mark.parametrize("recipe", [[], None, {"unexpected": 1}, {"train": {"optim": {"vision_lr": -1}}}])
def test_invalid_packaged_recipe_fails_before_execution(tmp_path, monkeypatch, recipe):
    """Broken YAML recipes never become worker defaults."""
    (tmp_path / "experiment.yaml").write_text(yaml.safe_dump(recipe))
    monkeypatch.setattr(image_config, "__file__", str(tmp_path / "default_config.py"))
    loader._recipe.cache_clear()
    try:
        with pytest.raises(ValueError):
            load_model("siglip2")
    finally:
        loader._recipe.cache_clear()


@pytest.mark.parametrize("model_id", ["missing", "../siglip2", "siglip2_pas", ""])
def test_model_configuration_requires_a_registered_public_id(model_id):
    """Configuration lookup never imports or reads paths supplied as model identifiers."""
    with pytest.raises(ValueError, match="Unknown model configuration"):
        load_model(model_id)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_model_configuration_rejects_nonfinite_values(value):
    """The public resolver accepts finite JSON only."""
    with pytest.raises(ValueError):
        load_model("siglip2-pas", {"train": {"optim": {"vision_lr": value}}})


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
    metadata = catalog_models["siglip2"]
    for change in ({"defaults": {}}, {"config_schema": {}}, {"parameter_count": 0}):
        with pytest.raises(ValueError):
            ModelMetadata.check({**metadata, **change})
    ModelMetadata.check({**metadata, "parameter_count": 100})


def test_siglip2_variants_match_configured_release_choices(catalog_models):
    """The selectable variants agree with the releases accepted by each worker configuration."""
    for model_id in ("siglip2", "siglip2-pas"):
        allowed = model_schema(model_id)["$defs"]["SigLIP2ModelConfig"]["properties"]["variant"]["enum"]
        assert catalog_models[model_id.replace("-", "_")]["variants"] == allowed
    assert "text" not in load_model("siglip2")
    assert load_model("siglip2-pas")["model"]["text_max_length"] == 64
