# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The configuration declarations: khai's built-in one (enabling siglip2-pas only), those of an operation
image, test-installed ones, enabled folders, duplicates and cache resets; no other repository's
``khai.config`` entry point is read."""

import importlib.metadata

import pytest

from khai.core.cv.catalog.reader import model_manifests
from khai.core.cv.config import ConfigSpec, installed, load_model, model_ids, spec, specs
from khai.core.cv.config.models.siglip2.default_config import ExperimentConfig as SigLIP2Experiment
from khai.core.cv.config.models.siglip2_pas.default_config import ExperimentConfig as PasExperiment
from khai.core.cv.config.spec import BUILT_IN

BUILT_IN_MODELS = ["siglip2_pas"]


def test_the_built_in_declaration_is_the_only_one():
    """Without a test-installed declaration the catalog and loader see khai's own model only."""
    assert specs() == (BUILT_IN,)
    assert sorted(model_manifests()) == BUILT_IN_MODELS
    assert model_ids() == ("siglip2-pas",)
    with pytest.raises(ValueError, match="Unknown model configuration"):
        load_model("probe-model")


def test_siglip2_is_filed_like_a_model_but_not_enabled():
    """``models/siglip2`` carries siglip2's catalog entry, defaults and recipe, as in tao-pytorch,
    but the built-in declaration enables ``siglip2_pas`` only: the loader and the catalog skip
    siglip2, whose sections PAS still extends."""
    assert BUILT_IN.enabled == ("siglip2_pas",)
    assert [BUILT_IN.enables(name) for name in ("siglip2_pas", "siglip2")] == [True, False]
    assert "siglip2" not in model_manifests()
    with pytest.raises(ValueError, match="Unknown model configuration: 'siglip2'"):
        load_model("siglip2")
    assert issubclass(PasExperiment, SigLIP2Experiment)


def test_a_declaration_enabling_siglip2_lists_it():
    """siglip2's folder is a complete model: enabled, its catalog entry and recipe validate and it
    loads as ``siglip2``."""
    with installed(ConfigSpec(name="probe", models=BUILT_IN.models, enabled=("siglip2",))):
        assert sorted(model_manifests()) == ["siglip2", *BUILT_IN_MODELS]
        assert load_model("siglip2")["model_name"] == "siglip2"


def test_enabling_a_folder_the_package_lacks_fails():
    """A misspelled enabled folder fails naming it instead of silently dropping the model."""
    with installed(ConfigSpec(name="test", models="test_models", enabled=("probe_modle",))):
        with pytest.raises(ValueError, match="test_models has no model package 'probe_modle'"):
            model_ids()


def test_an_installed_khai_config_entry_point_is_not_read(tmp_path, monkeypatch):
    """A distribution that publishes a ``khai.config`` entry point (tao-pytorch did) adds no
    declaration: its target is never loaded, and the catalog keeps the built-in models."""
    dist = tmp_path / "other_models-1.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: other-models\nVersion: 1.0\n")
    (dist / "entry_points.txt").write_text("[khai.config]\nother = no_such_module:CONFIG\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert [entry.name for entry in importlib.metadata.entry_points(group="khai.config")] == ["other"]
    specs.cache_clear()
    try:
        assert specs() == (BUILT_IN,)
        assert sorted(model_manifests()) == BUILT_IN_MODELS
    finally:
        specs.cache_clear()


@pytest.fixture
def image(monkeypatch):
    """The declarations of an operation image, a list that a test fills (``spec.reset`` makes it count)."""
    brought = []
    monkeypatch.setattr(spec, "_SOURCES", [lambda: brought])
    yield brought
    monkeypatch.undo()
    spec.reset()


def test_the_models_that_an_image_brings_are_declared_beside_khais_own(image):
    """``khai.op`` names them (``register_source``); they change when the active stacks do."""
    assert model_ids() == ("siglip2-pas",)
    image.append(ConfigSpec(name="image", models="test_models"))
    spec.reset()
    assert [one.name for one in specs()] == ["image", "khai"]
    assert model_ids() == ("probe-model", "siglip2-pas")
    assert model_manifests()["probe_model"]["defaults"]["seed"] == 9
    image.clear()
    spec.reset()
    assert model_ids() == ("siglip2-pas",)


def test_a_test_may_install_what_the_image_brings_too(image):
    """The suites of a repository run without its image and with it. Another one of that name is refused."""
    image.append(ConfigSpec(name="image", models="test_models"))
    with installed(ConfigSpec(name="image", models="test_models")):
        assert model_ids() == ("probe-model", "siglip2-pas")
    with installed(ConfigSpec(name="image")):
        with pytest.raises(ValueError, match="Duplicate configuration declaration 'image' from test_models"):
            specs()


def test_one_declaration_lists_its_models():
    """A declared models package contributes one manifest per model folder, beside the built-in."""
    with installed(ConfigSpec(name="test", models="test_models")):
        assert [spec.name for spec in specs()] == ["khai", "test"]
        assert sorted(model_manifests()) == ["probe_model", *BUILT_IN_MODELS]
        assert load_model("probe-model")["seed"] == 9


def test_a_declaration_without_models_contributes_nothing():
    """``models=None`` declares config ownership but no model packages."""
    with installed(ConfigSpec(name="empty")):
        assert sorted(model_manifests()) == BUILT_IN_MODELS


def test_two_declarations_with_the_same_name_fail():
    """A repeated declaration name fails naming the declaration; the built-in name is taken."""
    with installed(ConfigSpec(name="probe", models="test_models")):
        with installed(ConfigSpec(name="probe", models="test_models")):
            with pytest.raises(ValueError, match="Duplicate configuration declaration 'probe'"):
                specs()
    with installed(ConfigSpec(name="khai", models="test_models")):
        with pytest.raises(ValueError, match="Duplicate configuration declaration 'khai'"):
            specs()


def test_two_declarations_with_the_same_model_id_fail():
    """The same model id from two packages fails naming both."""
    with installed(ConfigSpec(name="first", models="test_models")):
        with installed(ConfigSpec(name="second", models="test_models")):
            with pytest.raises(ValueError, match="Duplicate model id: probe-model"):
                model_manifests()
            with pytest.raises(ValueError, match="declared by both"):
                load_model("probe-model")


def test_installed_resets_the_dependent_caches():
    """Leaving the block drops the declared models from every dependent cache."""
    with installed(ConfigSpec(name="test", models="test_models")):
        assert "probe_model" in model_manifests()
    assert sorted(model_manifests()) == BUILT_IN_MODELS
    with pytest.raises(ValueError, match="Unknown model configuration"):
        load_model("probe-model")
