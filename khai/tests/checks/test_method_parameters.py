# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Method params contracts live with their method: ``khai/core/cv/schema/methods/`` is gone —
``schema/methods.py`` keeps only ``MethodSpec``/``MethodInfo`` and every method's params model and
shipped defaults are declared on the method class in the stack plug-in that runs it (``khai.op``'s
``registry.Method.params_model``/``defaults``, reported by ``describe()`` under
``capabilities.methods``). No file under ``khai/core``, ``khai/harness`` or ``khai/op`` may import a
``schema.methods.<module>`` params submodule."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCHEMA = ROOT / "khai" / "core" / "cv" / "schema"
OURS = (ROOT / "khai" / "core", ROOT / "khai" / "harness", ROOT / "khai" / "op")


def _imports(path: Path) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module)
    return names


def test_the_schema_methods_package_is_gone():
    """``schema/methods.py`` (MethodSpec/MethodInfo) remains; the per-module params package does not."""
    assert not (SCHEMA / "methods").exists()
    assert (SCHEMA / "methods.py").is_file()


def test_no_file_imports_a_schema_methods_params_submodule():
    """``schema.methods`` itself stays (``MethodSpec``/``MethodInfo``); the gone per-module params
    submodules (``schema.methods.<module>``) may not be imported anywhere in our code."""
    offenders = []
    for root in OURS:
        for path in root.rglob("*.py"):
            if "__pycache__" in path.parts:
                continue
            for name in _imports(path):
                if name.startswith("khai.core.cv.schema.methods."):
                    offenders.append(f"{path.relative_to(ROOT)}: {name}")
    assert offenders == []
