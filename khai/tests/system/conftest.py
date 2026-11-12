# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The system tier needs every gear package installed.

Asked for by path (``pytest tests/system``), a missing gear package stops the run and names the
missing entry points. In a run of the whole suite (``pytest``), the tier is left out and one line
of the summary says why, so the other suites run in an environment without the gear packages.
"""
import importlib.metadata
import sys
from pathlib import Path

import pytest
from compute_jobs import close_all, close_since, open_count

REQUIRED = {
    "khai.gears": ("data_gear", "model_gear", "model_gear_deploy", "hpo_gear"),
    "khai.stacks": ("data", "model", "deploy"),
}
SYSTEM_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(SYSTEM_DIR))  # cv_support importable as a plain module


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
