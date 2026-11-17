# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The config loader discovers the declared model packages without the model repositories."""

import subprocess
import sys
from pathlib import Path

import pytest

from khai.core.cv.config import ConfigSpec, config_dirs, installed, load_model
from khai.core.cv.config.models import loader

FIXTURES_ROOT = Path(__file__).resolve().parents[1] / "fixtures"


def test_configuration_paths_cover_the_declared_models_package(declared_test_models):
    """The declared config folders are the models packages plus any common sibling: khai's built-in
    ``models`` and ``common`` first, then the test-installed ``test_models`` (no common sibling)."""
    built_in, common, test_models = config_dirs()
    assert (built_in.name, common.name, test_models.name) == ("models", "common", "test_models")
    assert built_in.parent == common.parent == Path(loader.__file__).resolve().parents[1]
    assert (built_in / "siglip2_pas" / "experiment.yaml").is_file()
    assert (common / "common_config.py").is_file()
    assert (test_models / "probe_model" / "experiment.yaml").is_file()


@pytest.fixture
def broken_models_package(tmp_path, monkeypatch):
    """Declare a models package whose model lacks ``ExperimentConfig`` for one test."""
    package = tmp_path / "broken_models"
    model = package / "broken_model"
    model.mkdir(parents=True)
    (package / "__init__.py").write_text('"""Broken models package."""\n')
    (model / "__init__.py").write_text('"""Broken model package."""\n')
    (model / "default_config.py").write_text('"""A package missing ExperimentConfig."""\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    with installed(ConfigSpec(name="broken", models="broken_models")):
        yield


def test_discovery_fails_on_a_model_package_without_experiment_config(broken_models_package):
    """A discovered package must define default_config.ExperimentConfig or loading fails."""
    with pytest.raises(ValueError, match="broken_model.*ExperimentConfig"):
        loader._configurations()
    with pytest.raises(ValueError, match="broken_model"):
        load_model("anything")


@pytest.mark.parametrize(
    "module",
    [
        "khai.core.cv.config",
        "khai.core.cv.config.spec",
        "khai.core.cv.config.models.loader",
    ],
)
def test_configuration_import_order_needs_no_file_reads_or_model_frameworks(module):
    """Config modules import without file reads, the catalog or GPU/model frameworks."""
    script = """
import importlib
import importlib.abc
import sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, sys.argv[2])
read_text = Path.read_text
def checked_read(path, *args, **kwargs):
    parts = path.parts
    under_core = any(parts[i] == 'khai' and parts[i + 1] == 'core' for i in range(len(parts) - 1))
    if under_core and path.suffix in {'.yaml', '.json'}:
        raise AssertionError(f'Import read package data: {path}')
    return read_text(path, *args, **kwargs)
class RejectOptionalImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(('khai.core.cv.catalog', 'khai.core.cv.workflows')):
            raise AssertionError(fullname)
        forbidden = {'torch', 'transformers', 'omegaconf', 'hydra'}
        parts = fullname.split('.')
        if parts[0] in forbidden or '.'.join(parts[:2]) in {'khai.op', 'khai.harness'}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, RejectOptionalImports())
with patch.object(Path, 'read_text', checked_read):
    importlib.import_module(sys.argv[1])
from khai.core.cv.config import ConfigSpec, installed, load_model
from khai.core.cv.defaults import load
with installed(ConfigSpec(name='test', models='test_models')):
    assert load_model('probe-model')['seed'] == 9
assert load()['planner']['selection']['k'] == 3
"""
    subprocess.run([sys.executable, "-c", script, module, str(FIXTURES_ROOT)], check=True)
