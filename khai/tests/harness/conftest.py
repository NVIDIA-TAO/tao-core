# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixtures shared by the harness suites (their helpers are on the pytest ``pythonpath``)."""

import contextlib

import pytest
from harness_support import site
from quick_disk import no_disk_waits

from khai.core.cv.config import ConfigSpec, installed
from khai.harness.cv.context import CvContext

# The default tier declares the tiny fixture models for the harness suites: the catalog-driven
# registries see the same ids the tests name beside khai's built-in model. The declaration
# is entered when this conftest is imported — module-level ``site()`` calls in the suites need it
# at collection time — and dropped when collection ends so the other suites of the same pytest
# session (the declaration tests of ``tests/core``) see the built-in declaration alone.
# During execution each module shares the declaration and its derived catalog.
_FIXTURE = ConfigSpec(name="test", models="fixture_models")
_COLLECTION_MODELS = contextlib.ExitStack()
_COLLECTION_MODELS.enter_context(installed(_FIXTURE))


@pytest.fixture
def context() -> CvContext:
    """The fixture site, which requests are planned on."""
    return site()


def pytest_collection_finish(session: pytest.Session) -> None:
    """Drop the collection-time declaration once every suite's modules are imported."""
    _COLLECTION_MODELS.close()


@pytest.fixture(scope="module", autouse=True)
def _fixture_models():
    with installed(_FIXTURE):
        yield


@pytest.fixture(scope="module", autouse=True)
def _quick_disk():
    with no_disk_waits():
        yield
