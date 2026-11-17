# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The built-in model configurations: ``khai.core.cv.config.models`` holds the loader and one
complete package per model, laid out like tao-pytorch's ``config/models`` (``siglip2`` and
``siglip2_pas`` today; the gear repositories' other models move here later),
``khai.core.cv.config.common`` holds building blocks only and ``khai.core.cv.catalog`` holds no
``models`` folder (a model's catalog entry sits beside its configuration). The loader treats every
package under ``models/`` that the built-in declaration enables (``siglip2_pas`` only) as a model
and the catalog reader reads its ``catalog.yaml``, so each model folder must carry both, enabled
or not, and nothing elsewhere may look like a model. Model ids also appear in prose and task
``source`` fields, so the check is structural, not a name scan."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "khai" / "core" / "cv" / "config"
CATALOG = ROOT / "khai" / "core" / "cv" / "catalog"
MODEL_FILES = ("__init__.py", "catalog.yaml", "default_config.py", "experiment.yaml")


def _model_folders():
    folders = (CONFIG / "models").iterdir()
    return sorted(path for path in folders if path.is_dir() and path.name != "__pycache__")


def test_every_models_folder_is_a_complete_model_package():
    folders = _model_folders()
    assert folders, "khai ships at least one built-in model"
    incomplete = {
        folder.name: [name for name in MODEL_FILES if not (folder / name).is_file()] for folder in folders
    }
    assert {name: missing for name, missing in incomplete.items() if missing} == {}


def test_nothing_outside_the_models_package_is_filed_as_a_model():
    assert not (CATALOG / "models").exists()
    filed = sorted(
        path.relative_to(CONFIG).as_posix()
        for name in ("catalog.yaml", "experiment.yaml")
        for path in (CONFIG / "common").rglob(name)
    )
    assert filed == []
