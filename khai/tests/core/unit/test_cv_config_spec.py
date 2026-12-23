# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The configuration declarations: every model configuration lives in a stack plug-in's
``config_package``, test-installed and plug-in declarations join ``specs()``, enabled folders,
duplicates and cache resets are enforced; no other repository's ``khai.config`` entry point is
read."""

import importlib.metadata

import pytest

from khai.core.cv.catalog.reader import model_manifests, task_digest, task_profile, task_profiles
from khai.core.cv.config import ConfigSpec, installed, load_model, model_ids, specs
from khai.core.cv.config.spec import plugin_specs


def test_no_declaration_lists_no_model():
    """Without a plug-in or test-installed declaration the catalog and loader see no model."""
    assert specs() == ()
    assert model_manifests() == {}
    assert model_ids() == ()
    with pytest.raises(ValueError, match="Unknown model configuration"):
        load_model("probe-model")


@pytest.fixture
def subset_models_package(tmp_path, monkeypatch):
    """A models package with one enabled-ready and one other folder, for the block."""
    package = tmp_path / "subset_models"
    package.mkdir()
    (package / "__init__.py").write_text('"""Subset models package."""\n')
    for name in ("enabled_model", "disabled_model"):
        model = package / name
        model.mkdir()
        (model / "__init__.py").write_text('"""A model package."""\n')
        (model / "default_config.py").write_text(
            "from khai.core.cv.schema.common import Document\n\n\n"
            "class ExperimentConfig(Document):\n"
            "    seed: int = 1\n"
        )
        (model / "experiment.yaml").write_text("{}\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    return "subset_models"


def test_a_declaration_enabling_a_folder_lists_only_it(subset_models_package):
    """``enabled`` names the folders that are models: the other folder stays importable but is not
    discovered."""
    with installed(
        ConfigSpec(name="probe", models=subset_models_package, enabled=("enabled_model",))
    ):
        assert model_ids() == ("enabled-model",)
        assert load_model("enabled-model")["seed"] == 1
        with pytest.raises(ValueError, match="Unknown model configuration: 'disabled-model'"):
            load_model("disabled-model")


def test_enabling_a_folder_the_package_lacks_fails():
    """A misspelled enabled folder fails naming it instead of silently dropping the model."""
    with installed(ConfigSpec(name="test", models="test_models", enabled=("probe_modle",))):
        with pytest.raises(ValueError, match="test_models has no model package 'probe_modle'"):
            model_ids()


def test_an_installed_khai_config_entry_point_is_not_read(tmp_path, monkeypatch):
    """A distribution that publishes a ``khai.config`` entry point adds no declaration: its
    target is never loaded, and the catalog keeps the declared models only."""
    dist = tmp_path / "other_models-1.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: other-models\nVersion: 1.0\n")
    (dist / "entry_points.txt").write_text("[khai.config]\nother = no_such_module:CONFIG\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert [entry.name for entry in importlib.metadata.entry_points(group="khai.config")] == ["other"]
    specs.cache_clear()
    try:
        assert specs() == ()
        assert model_manifests() == {}
    finally:
        specs.cache_clear()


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
            with pytest.raises(ValueError, match="Duplicate configuration declaration 'probe'"):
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


def test_plug_in_declarations_join_the_specs():
    """``plugin_specs`` (what ``khai.op.plugins`` pushes for each plug-in ``config_package``)
    adds the plug-in's declaration beside the built-in and test-installed ones, and resets them
    when replaced."""
    try:
        plugin_specs((ConfigSpec(name="model", models="test_models"),))
        assert [spec.name for spec in specs()] == ["model"]
        assert "probe_model" in model_manifests()
        plugin_specs(())
        assert specs() == ()
        assert model_manifests() == {}
    finally:
        plugin_specs(())


def test_a_plug_in_declaration_named_like_a_test_installed_one_fails():
    """A plug-in declaration colliding on name with a test-installed one fails naming both
    origins."""
    try:
        plugin_specs((ConfigSpec(name="model", models="test_models"),))
        with installed(ConfigSpec(name="model", models="test_models")):
            with pytest.raises(ValueError, match="Duplicate configuration declaration 'model'"):
                specs()
    finally:
        plugin_specs(())


def test_no_declaration_lists_no_task():
    """Without a declaration naming a ``tasks`` package the reader holds no task profile."""
    assert task_profiles() == {}


def test_a_declaration_lists_its_tasks():
    """A declaration's ``tasks`` package contributes its ``<category>/<name>.yaml`` profiles,
    readable by id and by ``(category, name)``."""
    with installed(ConfigSpec(name="probe", tasks="test_tasks")):
        assert sorted(task_profiles()) == ["detection.probe.v1"]
        assert task_profiles()["detection.probe.v1"].category == "detection"
        assert task_profile("detection", "probe").id == "detection.probe.v1"


def test_the_same_tasks_package_declared_twice_reads_once():
    """Two declarations naming one ``tasks`` package read it once — it is the same package,
    not a duplicate id."""
    with installed(ConfigSpec(name="first", tasks="test_tasks")):
        with installed(ConfigSpec(name="second", tasks="test_tasks")):
            assert sorted(task_profiles()) == ["detection.probe.v1"]


def test_two_packages_with_the_same_task_id_fail():
    """A task id two ``tasks`` packages both define fails naming the id."""
    with installed(ConfigSpec(name="first", tasks="test_tasks")):
        with installed(ConfigSpec(name="second", tasks="test_tasks_b")):
            with pytest.raises(ValueError, match="Duplicate task profile id: detection.probe.v1"):
                task_profiles()


def test_task_digest_is_the_profiles_canonical_identity():
    """``task_digest`` is the sha256 of the profile's canonical dump — stable across copies and
    sensitive to a changed field."""
    with installed(ConfigSpec(name="probe", tasks="test_tasks")):
        profile = task_profile("detection", "probe")
        assert task_digest(profile) == task_digest(profile.model_copy(deep=True))
        other = profile.model_copy(update={"title": "Renamed"})
        assert task_digest(other) != task_digest(profile)
