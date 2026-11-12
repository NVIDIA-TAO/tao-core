# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The config layout keeps common values reusable and model recipes independently loadable."""

import importlib
import inspect
import subprocess
import sys
from pathlib import Path

import pytest

from khai.core.cv.config import CONFIG_DIR, load_model, models
from khai.core.cv.config.common import common_config
from khai.core.cv.config.models import loader


@pytest.mark.parametrize(
    "model_id,seed",
    [
        ("dinov3", 0),
        ("siglip2", 1234),
        ("siglip2-pas", 1234),
        ("segformer", 1234),
        ("oneformer", 123),
        ("mask-grounding-dino", 123),
    ],
)
def test_common_runtime_defaults_preserve_each_model_recipe(model_id, seed):
    """Sharing device/seed defaults preserves the seeds selected by individual models."""
    assert load_model(model_id)["device"] == "cuda"
    config = load_model(model_id)
    if model_id in {"siglip2", "siglip2-pas"}:
        assert config["train"]["seed"] == seed
        assert load_model(model_id, {"train": {"seed": 7}})["train"]["seed"] == 7
    else:
        assert config["seed"] == seed
        assert load_model(model_id, {"device": "cpu", "seed": 7})["seed"] == 7


def test_shared_config_sections_return_independent_values():
    """Editing a shared section cannot change subsequent model configuration."""
    defaults = common_config.RuntimeConfig().model_dump(mode="json")
    defaults["device"] = "cpu"
    defaults["task_options"]["ignored"] = True
    schema = common_config.RuntimeConfig.model_json_schema()
    schema["$defs"]["Device"]["enum"].clear()
    assert common_config.RuntimeConfig().device == "cuda"
    assert common_config.RuntimeConfig().task_options == {}
    fresh = common_config.RuntimeConfig.model_json_schema()
    assert fresh["$defs"]["Device"]["enum"] == ["cpu", "cuda"]


def test_model_specific_constraints_are_preserved():
    """PAS keeps explicit CUDA-device support and rejects unknown LoRA fields."""
    assert load_model("siglip2-pas", {"device": "cuda:1", "train": {"seed": 7}})["train"]["seed"] == 7
    with pytest.raises(ValueError):
        load_model("siglip2", {"device": "mps"})
    with pytest.raises(ValueError):
        load_model("siglip2-pas", {"model": {"lora": {"vision": {"rank": 2, "alpha": 8, "device": "cuda"}}}})


def test_configuration_paths_and_task_placeholder():
    """The public config root covers shared defaults, model recipes and the empty task package."""
    assert (CONFIG_DIR / "common/common_config.py").is_file()
    assert (CONFIG_DIR / "models/siglip2/experiment.yaml").is_file()
    assert (CONFIG_DIR / "models/siglip2_pas/experiment.yaml").is_file()
    assert sorted(p.name for p in (CONFIG_DIR / "tasks").glob("*.py")) == ["__init__.py"]


def test_model_package_classes_carry_the_model_prefix():
    """Every class defined in a model package (except ExperimentConfig) starts with the model prefix."""
    prefixes = {
        "dinov3": "DINOv3",
        "mask_grounding_dino": "MaskGroundingDino",
        "oneformer": "OneFormer",
        "segformer": "SegFormer",
        "siglip2": "SigLIP2",
        "siglip2_pas": "SigLIP2Pas",
    }
    for model_id, module in loader._configurations().items():
        package = module.__package__
        for py in Path(module.__file__).parent.glob("*.py"):
            source = importlib.import_module(f"{package}.{py.stem}")
            for name, cls in vars(source).items():
                if inspect.isclass(cls) and cls.__module__ == source.__name__ and name != "ExperimentConfig":
                    assert name.startswith(prefixes[model_id.replace("-", "_")]), f"{model_id}: {name}"


def test_model_packages_follow_the_role_layout():
    """Every model package holds exactly the TAO-style role files."""
    expected = {
        "__init__.py",
        "default_config.py",
        "experiment.yaml",
        "model.py",
        "dataset.py",
        "train.py",
        "deploy.py",
    }
    for model_id, module in loader._configurations().items():
        package = Path(module.__file__).parent
        files = {entry.name for entry in package.iterdir() if entry.is_file()}
        required = expected | ({"mining.py"} if model_id == "siglip2" else set())
        assert files == required, f"{model_id}: {sorted(files ^ required)}"


def test_discovered_models_cover_the_catalog(catalog_models):
    """Model ids come from package folder names; every catalog entry resolves to one."""
    assert sorted(loader._configurations()) == sorted(metadata["id"] for metadata in catalog_models.values())
    assert set(loader._configurations()) == {
        "dinov3",
        "mask-grounding-dino",
        "oneformer",
        "segformer",
        "siglip2",
        "siglip2-pas",
    }


@pytest.fixture
def discovered_broken_package(tmp_path, monkeypatch):
    """Add a model package without ExperimentConfig to discovery for one test."""
    package = tmp_path / "broken_model"
    package.mkdir()
    (package / "__init__.py").write_text('"""Temporary model package."""\n')
    (package / "default_config.py").write_text('"""A package missing ExperimentConfig."""\n')
    monkeypatch.setattr(models, "__path__", [*models.__path__, str(tmp_path)])
    loader._configurations.cache_clear()
    loader._recipe.cache_clear()
    yield
    loader._configurations.cache_clear()
    loader._recipe.cache_clear()
    for name in [name for name in sys.modules if ".broken_model" in name]:
        del sys.modules[name]


def test_discovery_fails_on_a_model_package_without_experiment_config(discovered_broken_package):
    """A discovered package must define default_config.ExperimentConfig or loading fails."""
    with pytest.raises(ValueError, match="broken_model.*ExperimentConfig"):
        loader._configurations()
    with pytest.raises(ValueError, match="broken_model"):
        load_model("anything")


@pytest.mark.parametrize(
    "module",
    [
        "khai.core.cv.config.common.common_config",
        "khai.core.cv.config.models.siglip2.default_config",
        "khai.core.cv.config.models.dinov3.default_config",
        "khai.core.cv.config.models.segformer.default_config",
        "khai.core.cv.config.models.oneformer.default_config",
        "khai.core.cv.config.models.mask_grounding_dino.default_config",
        "khai.core.cv.config.models.loader",
    ],
)
def test_configuration_import_order_needs_no_file_reads_or_model_frameworks(module):
    """Common-first and model-first imports stay independent of registry and GPU initialization."""
    script = """
import importlib
import importlib.abc
import sys
from pathlib import Path
from unittest.mock import patch
read_text = Path.read_text
def checked_read(path, *args, **kwargs):
    if ('khai', 'core') in zip(path.parts, path.parts[1:]) and path.suffix in {'.yaml', '.json'}:
        raise AssertionError(f'Import read package data: {path}')
    return read_text(path, *args, **kwargs)
class RejectOptionalImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(('khai.core.cv.catalog', 'khai.core.cv.workflows')):
            raise AssertionError(fullname)
        forbidden = {'torch', 'transformers', 'omegaconf', 'hydra', 'khai.cv', 'khai.harness'}
        if any(fullname == name or fullname.startswith(name + '.') for name in forbidden):
            raise AssertionError(fullname)
sys.meta_path.insert(0, RejectOptionalImports())
with patch.object(Path, 'read_text', checked_read):
    importlib.import_module(sys.argv[1])
from khai.core.cv.config import load_model
from khai.core.cv.defaults import load
assert load_model('siglip2')['device'] == 'cuda'
assert load()['planner']['selection']['k'] == 3
"""
    subprocess.run([sys.executable, "-c", script, module], check=True)
