# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared CV catalog documents used to verify schemas and configuration compatibility."""

import sys
from pathlib import Path

import pytest
from describe_fixtures import declarations as fixture_declarations

from khai.core.cv.catalog.reader import model_manifests, model_metadata
from khai.core.cv.config import ConfigSpec, installed
from khai.core.cv.workflows.declarations import installed as install_declarations

FIXTURES_ROOT = Path(__file__).resolve().parents[1] / "fixtures"
if str(FIXTURES_ROOT) not in sys.path:
    sys.path.insert(0, str(FIXTURES_ROOT))


@pytest.fixture(autouse=True)
def _fixture_declarations():
    """The described images' gear declarations for the block: the step catalog and predefined
    workflows the CV contract tests read are the gears' declarations (as the host installs them
    from ``Offers``), not a gear package's."""
    with install_declarations(fixture_declarations()):
        yield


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
def catalog_manifests(declared_test_models):
    """The declared model manifests composed from metadata and configuration recipes."""
    return model_manifests()
