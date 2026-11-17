# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The system tier needs every gear package installed: the gear repositories' operation plug-ins
(``khai.stacks``). The gear rules are khai's own (``khai.harness.cv.runner.gears``), so no
``khai.gears`` entry point is needed or read.

Asked for by path (``pytest tests/system``), a missing gear package stops the run and names the
missing entry points. In a run of the whole suite (``pytest``), the tier is left out and one line
of the summary says why, so the other suites run in an environment without the gear packages.

khai reads only its built-in model configuration (``siglip2-pas``). The tier also runs tao-pytorch's
other models, whose configurations have not moved to khai yet, so it declares them itself: when
this conftest is configured (module-level calls at collection need them) until collection ends, and
again around each system test, like the harness suites' fixture models.
"""
import contextlib
import importlib
import importlib.metadata
import sys
from pathlib import Path

import pytest
from compute_jobs import close_all, close_since, open_count

from khai.core.cv.config import installed

REQUIRED = {
    "khai.stacks": ("data", "model", "deploy"),
}
GEAR_CONFIG = "khai_pytorch.config"  # the module whose ``CONFIG`` declares tao-pytorch's models
SYSTEM_DIR = Path(__file__).resolve().parent
_COLLECTION_MODELS = contextlib.ExitStack()

sys.path.insert(0, str(SYSTEM_DIR))  # cv_support importable as a plain module


def gear_models() -> contextlib.AbstractContextManager:
    """Declare tao-pytorch's model configurations (``khai_pytorch.config.CONFIG``) for a block."""
    return installed(importlib.import_module(GEAR_CONFIG).CONFIG)


def missing_entry_points() -> list[str]:
    """The required ``group:name`` entry points that no installed package provides."""
    return [f"{group}:{name}" for group, names in REQUIRED.items()
            for name in names
            if name not in {entry.name for entry in importlib.metadata.entry_points(group=group)}]


def asked_for_by_path(config: pytest.Config) -> bool:
    """Whether a command-line argument names this folder or a file in it."""
    for argument in config.args:
        path = Path(str(argument).split("::")[0])
        path = path if path.is_absolute() else Path(config.invocation_params.dir) / path
        resolved = path.resolve()
        if resolved == SYSTEM_DIR or SYSTEM_DIR in resolved.parents:
            return True
    return False


def pytest_configure(config: pytest.Config) -> None:
    missing = missing_entry_points()
    if missing and asked_for_by_path(config):
        pytest.exit(
            "the system tier needs every gear package installed; "
            f"missing entry points: {', '.join(missing)}",
            returncode=1,
        )
    if not missing:
        _COLLECTION_MODELS.enter_context(gear_models())


def pytest_collection_finish(session: pytest.Session) -> None:
    """Drop the collection-time declaration once every system module is imported."""
    _COLLECTION_MODELS.close()


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    stack = contextlib.ExitStack()
    stack.enter_context(gear_models())
    item._gear_models = stack


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item: pytest.Item) -> None:
    stack = getattr(item, "_gear_models", None)
    if stack is not None:
        stack.close()


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    """Leave this folder's tests out of a whole-suite run when a gear package is missing."""
    in_this_folder = collection_path.name != "conftest.py" and SYSTEM_DIR in collection_path.parents
    return True if in_this_folder and missing_entry_points() else None


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    missing = missing_entry_points()
    if missing:
        terminalreporter.write_line(
            f"tests/system not collected: missing entry points {', '.join(missing)}", yellow=True
        )


@pytest.fixture(autouse=True)
def _close_compute_jobs():
    """Cancel the Projects and stop the workers a test started (a class's shared one at session end)."""
    count = open_count()
    yield
    close_since(count)


@pytest.fixture(autouse=True, scope="session")
def _close_every_compute_job():
    yield
    close_all()
