# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixtures shared by the harness suites (their helpers are on the pytest ``pythonpath``)."""

import contextlib
from pathlib import Path

import pytest
from harness_support import Harness

from khai.core.cv.config import ConfigSpec, installed

# The default tier declares the tiny fixture models for the harness suites: the catalog-driven
# registries see the same ids the tests name, without any gear package installed. The declaration
# is entered when this conftest is imported — module-level ``site()`` calls in the suites need it
# at collection time — and dropped when collection ends so the other suites of the same pytest
# session (the ``khai.config`` declaration tests of ``tests/core``) see the real installed set.
# It is entered again around each harness test for the calls made inside test bodies.
_FIXTURE = ConfigSpec(name="test", models="fixture_models")
_COLLECTION_MODELS = contextlib.ExitStack()
_COLLECTION_MODELS.enter_context(installed(_FIXTURE))


@pytest.fixture
def harness(tmp_path: Path) -> Harness:
    return Harness(tmp_path)


def pytest_collection_finish(session: pytest.Session) -> None:
    """Drop the collection-time declaration once every suite's modules are imported."""
    _COLLECTION_MODELS.close()


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    stack = contextlib.ExitStack()
    stack.enter_context(installed(_FIXTURE))
    item._fixture_models = stack


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item: pytest.Item) -> None:
    stack = getattr(item, "_fixture_models", None)
    if stack is not None:
        stack.close()
