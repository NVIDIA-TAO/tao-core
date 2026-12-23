# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""No ``import`` inside a function, method or class body in our code: ``khai/core/cv``,
``khai/harness/cv``, ``khai/op`` and their tests. Imports live at module top; deferred code is
named by a ``"package.module:attribute"`` reference resolved through ``khai.core.cv.loading.load``.
ENG's generic tests under ``khai/tests`` (apps, integrations, the non-CV core/harness files) are
not ours and are not scanned.
"""
import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OURS = ("khai/core/cv", "khai/harness/cv", "khai/op")
SCOPED = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
# Test directories wholly owned by our work; elsewhere a test file is ours when it imports one of
# OURS (``from khai.core import cv`` style imports resolve to the same packages).
TEST_DIRS = ("khai/tests/checks/", "khai/tests/op/", "khai/tests/system/", "khai/tests/harness/cv/",
             "khai/tests/harness/fixture_models/", "khai/tests/core/fixtures/")
OURS_PACKAGES = ("khai.core.cv", "khai.harness.cv", "khai.op")


def _nested_imports(tree):
    hits = []

    def visit(node, in_scope):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.Import, ast.ImportFrom)) and in_scope:
                hits.append((child.lineno, ast.unparse(child)))
            visit(child, in_scope or isinstance(child, SCOPED))

    visit(tree, False)
    return hits


def _imports_ours(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(alias.name == p or alias.name.startswith(p + ".") for p in OURS_PACKAGES):
                    return True
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            module = node.module
            if any(module == p or module.startswith(p + ".") for p in OURS_PACKAGES):
                return True
            for alias in node.names:
                candidate = f"{module}.{alias.name}"
                if any(candidate == p or candidate.startswith(p + ".") for p in OURS_PACKAGES):
                    return True
    return False


def _sources():
    for folder in OURS:
        yield from sorted((ROOT / folder).rglob("*.py"))
    for path in sorted((ROOT / "khai/tests").rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix() + "/"
        if rel.startswith(TEST_DIRS):
            yield path
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        if _imports_ours(tree):
            yield path


class NestedImportTests(unittest.TestCase):
    def test_no_import_inside_a_function_method_or_class(self):
        offenders = []
        for path in _sources():
            for lineno, text in _nested_imports(ast.parse(path.read_text(encoding="utf8"))):
                offenders.append(f"{path.relative_to(ROOT)}:{lineno}: {text}")
        self.assertEqual(offenders, [])
