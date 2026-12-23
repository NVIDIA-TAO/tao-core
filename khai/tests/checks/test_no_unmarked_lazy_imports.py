# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""No unexplained in-function imports outside the test suites.

An ``import`` inside a function, method or class body must say why it defers: a non-khai module
carries ``# optional: <extra or reason>`` on the import line (its package keeps importing without
the extra installed), and a ``khai`` import that an unavoidable cycle forces late carries
``# cycle: <modules>`` — a standalone setup script that fixes ``sys.path`` before its own package
resolves is optional for the same reason. Every other in-function import fails: khai modules
import at module top — their own third-party dependencies stay lazy inside, so a host install
without optional extras still imports them — and a provider picked by configuration resolves
through ``apps/bootstrap/providers.py``.
"""

import ast
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCES = [ROOT / name for name in ("core", "harness", "integrations", "apps", "op")]

SCOPED = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_OPTIONAL = re.compile(r"#\s*optional:", re.IGNORECASE)
_CYCLE = re.compile(r"#\s*cycle:", re.IGNORECASE)


def _nested_imports(tree):
    """Every ``import`` nested under a function, method or class body, as (lineno, module, line)."""
    hits = []

    def visit(node, in_scope):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.Import) and in_scope:
                hits.extend((child.lineno, child.end_lineno, alias.name) for alias in child.names)
            elif isinstance(child, ast.ImportFrom) and in_scope:
                module = child.module or ""
                hits.append(
                    (
                        child.lineno,
                        child.end_lineno,
                        f"khai{'.' if module else ''}{module}" if child.level else module,
                    )
                )
            visit(child, in_scope or isinstance(child, SCOPED))

    visit(tree, False)
    return hits


class LazyImportTests(unittest.TestCase):
    def test_an_import_inside_a_scope_says_why_it_defers(self):
        offenders = []
        for folder in SOURCES:
            for path in sorted(folder.rglob("*.py")):
                text = path.read_text(encoding="utf-8")
                lines = text.splitlines()
                for lineno, end_lineno, module in _nested_imports(ast.parse(text)):
                    statement = "\n".join(lines[lineno - 1 : end_lineno])
                    if not (_OPTIONAL.search(statement) or _CYCLE.search(statement)):
                        offenders.append(f"{path.relative_to(ROOT)}:{lineno}: {lines[lineno - 1].strip()}")
        self.assertEqual(offenders, [])
