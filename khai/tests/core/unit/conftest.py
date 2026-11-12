# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared CV catalog documents used to verify schemas and configuration compatibility."""

import sys
from pathlib import Path

import pytest
import yaml

from khai.core.cv import catalog
from khai.core.cv.catalog.reader import model_manifests, model_metadata
from khai.core.cv.config import ConfigSpec, installed
from khai.core.cv.schema.tasks import TaskProfile

CATALOG_ROOT = Path(catalog.__file__).parent
FIXTURES_ROOT = Path(__file__).resolve().parents[1] / "fixtures"
if str(FIXTURES_ROOT) not in sys.path:
    sys.path.insert(0, str(FIXTURES_ROOT))


@pytest.fixture
def declared_test_models():
    """Declare the tiny ``test_models`` package for the block (``installed`` resets the caches)."""
    with installed(ConfigSpec(name="test", models="test_models")):
        yield


@pytest.fixture
def catalog_models(declared_test_models):
    """The declared model entries by pack folder name, through the catalog reader."""
    return model_metadata()


@pytest.fixture
def catalog_tasks():
    """Parse task documents by relative file name, retaining their category folders."""
    root = CATALOG_ROOT / "tasks"
    return {
        str(path.relative_to(root)): TaskProfile.parse(yaml.safe_load(path.read_text()))
        for path in sorted(root.glob("*/*.yaml"))
    }


@pytest.fixture
def catalog_manifests(declared_test_models):
    """The declared model manifests composed from metadata and configuration recipes."""
    return model_manifests()
