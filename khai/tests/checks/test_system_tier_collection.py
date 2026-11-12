# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Without the gear packages, a run of the whole suite leaves ``tests/system`` out and says so,
and a run that names ``tests/system`` stops with the missing entry points."""
import importlib.metadata
import subprocess
import sys
from pathlib import Path

import pytest

KHAI_DIR = Path(__file__).resolve().parents[2]
GEARS = {entry.name for entry in importlib.metadata.entry_points(group="khai.gears")}

REASON = "a gear package is installed: the system tier is collected"
pytestmark = pytest.mark.skipif(bool(GEARS), reason=REASON)


def collect(*arguments: str) -> subprocess.CompletedProcess:
    """``pytest --collect-only`` in the khai project folder, with ``arguments``."""
    command = [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", *arguments]
    return subprocess.run(command, cwd=KHAI_DIR, capture_output=True, text=True, check=False)


def test_the_whole_suite_collects_without_the_system_tier():
    result = collect()
    assert result.returncode == 0, result.stdout[-2000:]
    assert "tests/system not collected: missing entry points" in result.stdout
    assert "tests/system/" not in result.stdout.replace("tests/system not collected", "")


def test_naming_the_system_tier_stops_with_the_missing_entry_points():
    result = collect("tests/system")
    assert result.returncode == 1
    assert "the system tier needs every gear package installed" in result.stdout + result.stderr
    assert "khai.gears:data_gear" in result.stdout + result.stderr
