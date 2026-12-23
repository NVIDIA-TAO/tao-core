# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The system tier needs every gear package installed: the gear repositories' operation plug-ins
(``khai.stacks``). The gear rules are the gears' own (each stack's ``gear/`` folder and decisions), so no
``khai.gears`` entry point is needed or read.

Asked for by path (``pytest tests/system``), a missing gear package stops the run and names the
missing entry points. In a run of the whole suite (``pytest``), the tier is left out and one line
of the summary says why, so the other suites run in an environment without the gear packages.

The model configurations the tier's modules read at collection are the plug-ins' own: the model
plug-in's ``config_package`` declares them, and ``khai.op.plugins.active`` pushes that declaration
when the plug-ins load, the way production does. The conftest loads them that way — ``reset`` then
``active``, so a ``plugin_specs`` an earlier suite left does not keep them out — rather than
installing a second declaration itself (two declarations of one model is a duplicate id). The
declarations are in place from configure time (collection imports the models) until collection
ends, and again around each system test; each time they are dropped again (``reset``), so the
other suites of a whole run see no plug-in declaration this tier loaded.
"""
import contextlib
import importlib.metadata
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from compute_jobs import close_all, close_since, open_count
from describe_fixtures import declarations as fixture_declarations

from khai.core.cv.workflows.declarations import installed as install_declarations
from khai.op import plugins

REQUIRED = {
    "khai.stacks": ("data", "model", "deploy"),
}
SYSTEM_DIR = Path(__file__).resolve().parent
_COLLECTION_MODELS = contextlib.ExitStack()

sys.path.insert(0, str(SYSTEM_DIR))  # cv_support importable as a plain module


@contextlib.contextmanager
def loaded_plugins() -> Iterator[None]:
    """Load the stack plug-ins as production does for a block: ``plugins.active`` pushes each
    plug-in's ``config_package`` as a configuration declaration. ``reset`` first drops the caches
    and the ``plugin_specs`` an earlier suite may have left (``plugin_specs(())`` empties them
    without touching ``active``'s cache, so ``active`` alone would not push them again); ``reset``
    after the block drops what it loaded."""
    plugins.reset()
    plugins.active()
    try:
        yield
    finally:
        plugins.reset()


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
        _COLLECTION_MODELS.enter_context(loaded_plugins())
        _COLLECTION_MODELS.enter_context(install_declarations(fixture_declarations()))


def pytest_collection_finish(session: pytest.Session) -> None:
    """Drop the collection-time declaration once every system module is imported."""
    _COLLECTION_MODELS.close()


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    stack = contextlib.ExitStack()
    stack.enter_context(loaded_plugins())
    stack.enter_context(install_declarations(fixture_declarations()))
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
