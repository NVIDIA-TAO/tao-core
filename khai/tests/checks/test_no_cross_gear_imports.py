# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""No file under a gear repo's src/ or tests/ imports another gear's package."""
import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
GEARS = ("khai_data_services", "khai_pytorch", "khai_deploy", "khai_automl")
OWN = "khai.op"   # the shared runtime: imports no gear package
ALLOWED = {}           # the runtime imports nothing but khai.core


def _imports(source):
    for node in ast.walk(ast.parse(source.read_text())):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.module


class CrossGearTests(unittest.TestCase):
    def test_no_source_or_test_imports_another_gear_package(self):
        offenders = []
        for folder in ("khai/op", "khai/harness"):  # package dirs only (op tests import installed gears)
            for source in ROOT.rglob(f"{folder}/**/*.py"):
                for name in _imports(source):
                    for gear in GEARS:
                        if name == gear or name.startswith(gear + "."):
                            if not ALLOWED.get(OWN, False):
                                offenders.append(f"{source.relative_to(ROOT)}: {name}")
        self.assertEqual(offenders, [])
