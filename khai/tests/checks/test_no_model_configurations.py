# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model configurations live in the gear repositories: ``khai.core.cv.config.models``
holds only the loader, ``khai.core.cv.catalog`` holds no ``models`` folder and
``khai.core.cv.config`` holds no ``common`` package. Model ids also appear in prose and task
``source`` fields, so the check is structural, not a name scan."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "khai" / "core" / "cv" / "config"
CATALOG = ROOT / "khai" / "core" / "cv" / "catalog"


def test_the_models_package_holds_no_model_packages():
    packages = [
        path.name
        for path in (CONFIG / "models").iterdir()
        if path.is_dir() and path.name != "__pycache__"
    ]
    assert packages == []


def test_the_catalog_and_config_hold_no_model_folders():
    assert not (CATALOG / "models").exists()
    assert not (CONFIG / "common").exists()
