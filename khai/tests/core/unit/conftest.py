# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared CV catalog documents used to verify schemas and configuration compatibility."""

from pathlib import Path

import pytest
import yaml

from khai.core.cv import catalog
from khai.core.cv.config import model_recipe
from khai.core.cv.schema.packs import PackManifest
from khai.core.cv.schema.tasks import TaskProfile

CATALOG_ROOT = Path(catalog.__file__).parent


@pytest.fixture
def catalog_models():
    """Read model documents by file stem without a production catalog loader."""
    return {
        path.stem: yaml.safe_load(path.read_text())
        for path in sorted((CATALOG_ROOT / "models").glob("*.yaml"))
    }


@pytest.fixture
def catalog_tasks():
    """Parse task documents by relative file name, retaining their category folders."""
    root = CATALOG_ROOT / "tasks"
    return {
        str(path.relative_to(root)): TaskProfile.parse(yaml.safe_load(path.read_text()))
        for path in sorted(root.glob("*/*.yaml"))
    }


@pytest.fixture
def catalog_manifests(catalog_models):
    """Compose contract fixtures from the shipped metadata and configuration recipes."""
    return {
        name: PackManifest.check({**metadata, **model_recipe(metadata["id"])})
        for name, metadata in catalog_models.items()
    }
