# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixtures shared by the harness suites (their helpers are on the pytest ``pythonpath``)."""

import contextlib
from pathlib import Path

import pytest
from describe_fixtures import declarations as fixture_declarations
from harness_support import Harness

from khai.core.cv.config import ConfigSpec, installed
from khai.core.cv.workflows.declarations import installed as install_declarations

# The default tier declares the tiny fixture models and the fixture task profiles for the harness
# suites: the catalog-driven registries see the same ids the tests name beside khai's built-in
# model, and the task registries see the shared task profiles (``fixture_tasks`` mirrors the
# model stack's ``config/tasks`` documents for a run without the gear packages). The declaration
# is entered when this conftest is imported — module-level ``site()`` calls in the suites need it
# at collection time — and dropped when collection ends so the other suites of the same pytest
# session (the declaration tests of ``tests/core``) see the built-in declaration alone.
# It is entered again around each harness test for the calls made inside test bodies. The gear
# declarations of the described images' fixtures install the same way: the step catalog and the
# predefined workflows the suites compile are the gears' declarations, not a gear package's.
_FIXTURE = ConfigSpec(name="test", models="fixture_models", tasks="fixture_tasks")
_COLLECTION_MODELS = contextlib.ExitStack()
_COLLECTION_MODELS.enter_context(installed(_FIXTURE))
_COLLECTION_DECLARATIONS = contextlib.ExitStack()
_COLLECTION_DECLARATIONS.enter_context(install_declarations(fixture_declarations()))


@pytest.fixture
def harness(tmp_path: Path) -> Harness:
    return Harness(tmp_path)


def pytest_collection_finish(session: pytest.Session) -> None:
    """Drop the collection-time declarations once every suite's modules are imported."""
    _COLLECTION_MODELS.close()
    _COLLECTION_DECLARATIONS.close()


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    stack = contextlib.ExitStack()
    stack.enter_context(installed(_FIXTURE))
    stack.enter_context(install_declarations(fixture_declarations()))
    item._fixture_models = stack


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item: pytest.Item) -> None:
    stack = getattr(item, "_fixture_models", None)
    if stack is not None:
        stack.close()
