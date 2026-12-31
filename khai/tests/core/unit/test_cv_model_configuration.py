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


def test_siglip2_pas_trains_with_its_default_lora_preset_unless_a_request_chooses_full_finetuning():
    """Both of siglip2-pas's ways to train are presets that set the same settings: ``lora`` (AS's TAO LoRA
    recipe: 512 samples per step on one GPU, no image augmentation), the default, is part of its defaults;
    ``full_finetune`` (TAO's full fine-tuning) replaces every one of them."""
    recipe = loader.model_recipe("siglip2-pas")
    presets = recipe["presets"]

    assert {name: bool(preset.get("default")) for name, preset in presets.items()} == {
        "full_finetune": False,
        "lora": True,
    }
    assert recipe["defaults"] == load_model("siglip2-pas", presets["lora"]["config"])
    assert loader._settings(presets["full_finetune"]["config"]) == loader._settings(presets["lora"]["config"])

    lora = recipe["defaults"]
    assert lora["peft"]["enabled"] is True
    for tower in ("vision", "text"):
        assert {key: lora["peft"][tower][key] for key in ("mode", "num_last_blocks", "rank", "alpha")} == {
            "mode": "lora",
            "num_last_blocks": 24,
            "rank": 64,
            "alpha": 128,
        }
    assert lora["train"]["optim"]["vision_lr"] == pytest.approx(9.13971426614473e-06)
    assert lora["train"]["optim"]["text_lr"] == pytest.approx(2.9080338560326244e-05)
    assert lora["train"]["precision"] == "fp16"
    assert lora["train"]["siglip_loss_mask_mode"] == "attribute_plus_accessory_match_positive"
    assert lora["dataset"]["train"]["batch_size"] * lora["train"]["accumulation_steps"] == 512
    assert lora["train"]["num_epochs"] == 5
    assert lora["dataset"]["augmentation"]["enabled"] is False

    full = load_model("siglip2-pas", presets["full_finetune"]["config"])

    assert full["peft"]["enabled"] is False
    assert full["train"]["optim"]["vision_lr"] == pytest.approx(1e-6)
    assert full["train"]["siglip_loss_mask_mode"] == "attribute_plus_accessory_match_ignore"
    assert (full["dataset"]["train"]["batch_size"], full["train"]["accumulation_steps"]) == (16, 1)
    assert full["dataset"]["augmentation"]["enabled"] is True


def test_siglip2_pas_is_exported_with_the_image_size_that_it_works_with():
    """It has a fixed resolution and takes no other one, so another size would stop every Model Gear."""
    config = load_model("siglip2-pas")
    size = config["model"]["image_size"]
    assert (config["export"]["input_height"], config["export"]["input_width"]) == (size, size)


def test_siglip2_augmentation_is_on_unless_switched_off():
    """``dataset.augmentation.enabled`` is a compatible addition: a SigLIP2 configuration that omits it augments."""
    from khai.core.cv.config.models.siglip2.dataset import SigLIP2AugmentationConfig

    assert SigLIP2AugmentationConfig().enabled is True
    assert SigLIP2AugmentationConfig(enabled=False).enabled is False


def test_siglip2_recipe_augmentation_and_lr_pulse_are_compatible_additions():
    """``crop``, ``horizontal_flip`` and ``optim.lr_pulse`` default to the earlier behaviour and are validated."""
    from khai.core.cv.config.models.siglip2.dataset import SigLIP2AugmentationConfig
    from khai.core.cv.config.models.siglip2.train import SigLIP2OptimConfig

    plain = SigLIP2AugmentationConfig()
    assert (plain.crop, plain.horizontal_flip) == (True, 0.0)
    assert SigLIP2OptimConfig().lr_pulse is None
    recipe = SigLIP2AugmentationConfig(crop=False, horizontal_flip=0.5, grayscale=0.1)
    assert (recipe.crop, recipe.horizontal_flip, recipe.grayscale) == (False, 0.5, 0.1)
    pulse = SigLIP2OptimConfig(lr_pulse={"start_step": 1464, "steps": 244, "factor": 20.0}).lr_pulse
    assert (pulse.start_step, pulse.steps, pulse.factor) == (1464, 244, 20.0)
    for build in (lambda: SigLIP2AugmentationConfig(horizontal_flip=1.5),
                  lambda: SigLIP2OptimConfig(lr_pulse={"start_step": 1, "steps": 0, "factor": 2.0}),
                  lambda: SigLIP2OptimConfig(lr_pulse={"start_step": 1, "steps": 5, "factor": 0.0})):
        with pytest.raises(ValueError):
            build()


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
