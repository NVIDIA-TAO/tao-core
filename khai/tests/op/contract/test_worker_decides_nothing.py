# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The worker decides nothing from its own khai.core defaults: the host resolves every decision value into the Job.

* importing any khai.op module reads no defaults (checked with every defaults reader made to raise);
* only ``commands.py`` (a gear's command has no host, so it resolves the values itself, as the host does) and the
  worker-local modules (settings that describe the image: CUDA smoke tensor, distribution names, pack module
  digest, self-check timeouts) read the image's defaults, and only inside functions; ``core/resolved.py`` imports
  khai.core's schema models of those values to validate the Job's, nothing else.
"""
import ast
import os
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[4]
PACKS = Path(__file__).resolve().parents[3] / "op"
DEFAULTS = "khai.core.cv.defaults"
READERS = {"load", "method_params", "default_method"}
WORKER_LOCAL = {"loader.py", "cli.py", "container.py", "environment.py", "commands.py"}   # may call load(), in functions
SCHEMA_ONLY = {"resolved.py": {"Coco", "EmbeddingSpace", "RetrievalScoring", "Tolerance"}}  # may import these models only


def _imported(tree: ast.AST) -> dict[str, str]:
    """``{local name: imported name}`` of every ``from khai.core.cv.defaults import ...``."""
    names = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == DEFAULTS:
            names.update({alias.asname or alias.name: alias.name for alias in node.names})
    return names


def _module_level_calls(tree: ast.Module, names: set[str]) -> list[int]:
    """Lines where one of ``names`` is called outside any function (at import time)."""
    found = []

    def visit(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            return
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in names:
            found.append(node.lineno)
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(tree)
    return found


class WorkerDecidesNothingTests(unittest.TestCase):
    def test_only_worker_local_modules_read_defaults_and_only_inside_functions(self):
        violations = []
        for path in sorted(PACKS.rglob("*.py")):
            relative = path.relative_to(PACKS).as_posix()
            tree = ast.parse(path.read_text())
            imported = _imported(tree)
            if any(isinstance(n, ast.Import) and any(a.name == DEFAULTS for a in n.names) for n in ast.walk(tree)):
                violations.append(f"{relative}: import {DEFAULTS}")
            if not imported:
                continue
            if relative in SCHEMA_ONLY:
                extra = set(imported.values()) - SCHEMA_ONLY[relative]
                violations += [f"{relative}: imports {name} (schema models only)" for name in sorted(extra)]
            elif relative not in WORKER_LOCAL or set(imported.values()) - {"load"}:
                violations.append(f"{relative}: reads defaults ({', '.join(sorted(imported.values()))}); take the value from the Job")
            readers = {local for local, name in imported.items() if name in READERS}
            violations += [f"{relative}:{line} reads defaults at import" for line in _module_level_calls(tree, readers)]
        self.assertEqual(violations, [])

    def test_importing_every_packs_module_reads_no_defaults(self):
        """Every module imports with each defaults reader raising (modules needing an absent optional dependency,
        e.g. torch on a CPU host, are skipped: a missing module is not a defaults read)."""
        script = textwrap.dedent(f"""
            import importlib, pkgutil, sys
            import khai.core.cv.defaults as defaults

            def refuse(*args, **kwargs):
                raise RuntimeError("khai.op read khai.core defaults at import")

            for name in {sorted(READERS | {"_shipped"})!r}:
                setattr(defaults, name, refuse)
            import khai.op
            imported = 0
            for module in pkgutil.walk_packages(khai.op.__path__, "khai.op."):
                try:
                    importlib.import_module(module.name)
                    imported += 1
                except ModuleNotFoundError as error:
                    if (error.name or "").startswith("khai"):
                        raise
            print(imported)
        """)
        completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                                   env={**os.environ, "PYTHONPATH": str(SRC)})
        self.assertEqual(completed.returncode, 0, completed.stderr[-2000:])
        self.assertGreaterEqual(int(completed.stdout.strip()), 50)  # every module but optional-dependency skips


if __name__ == "__main__":
    unittest.main()
