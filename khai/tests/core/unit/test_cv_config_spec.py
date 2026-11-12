# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``khai.config`` declarations: discovery, duplicates and cache resets."""

import pytest

from khai.core.cv.catalog.reader import model_manifests
from khai.core.cv.config import ConfigSpec, installed, load_model, specs


def test_no_declaration_means_no_models():
    """Without a ``khai.config`` declaration the catalog and loader see no models."""
    assert specs() == ()
    assert model_manifests() == {}
    with pytest.raises(ValueError, match="Unknown model configuration"):
        load_model("probe-model")


def test_one_declaration_lists_its_models():
    """A declared models package contributes one manifest per model folder."""
    with installed(ConfigSpec(name="test", models="test_models")):
        assert [spec.name for spec in specs()] == ["test"]
        assert sorted(model_manifests()) == ["probe_model"]
        assert load_model("probe-model")["seed"] == 9


def test_a_declaration_without_models_contributes_nothing():
    """``models=None`` declares config ownership but no model packages."""
    with installed(ConfigSpec(name="empty")):
        assert model_manifests() == {}


def test_two_declarations_with_the_same_name_fail():
    """A repeated declaration name fails naming the declaration."""
    with installed(ConfigSpec(name="probe", models="test_models")):
        with installed(ConfigSpec(name="probe", models="test_models")):
            with pytest.raises(ValueError, match="Duplicate khai.config declaration 'probe'"):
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
    assert model_manifests() == {}
    with pytest.raises(ValueError, match="Unknown model configuration"):
        load_model("probe-model")
