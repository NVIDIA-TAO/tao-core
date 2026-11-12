# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The default test tier needs no gear repository: no file under ``khai.core/tests``,
``khai.harness/tests`` or ``khai.op/tests`` imports a gear package (``khai_data_services``,
``khai_pytorch``, ``khai_deploy``, ``khai_automl``). Tests that need one live in the gear
repositories' own suites or in ``khai/tests/system/``."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TEST_DIRS = ("khai/tests/core", "khai/tests/harness", "khai/tests/op", "khai/tests/checks")
GEAR_NAMES = ("khai_data_services", "khai_pytorch", "khai_deploy", "khai_automl")


def _imported_modules(source):
    for node in ast.walk(ast.parse(source.read_text())):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.module


def test_default_tier_tests_import_no_gear_package():
    offenders = []
    for test_dir in TEST_DIRS:
        for path in sorted(ROOT.glob(f"{test_dir}/**/*.py")):
            for module in _imported_modules(path):
                for gear in GEAR_NAMES:
                    if module == gear or module.startswith(gear + "."):
                        offenders.append(f"{path.relative_to(ROOT)}: {module}")
    assert offenders == []
