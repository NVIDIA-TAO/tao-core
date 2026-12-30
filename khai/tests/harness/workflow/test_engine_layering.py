# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The engine knows nothing of CV: it runs any skill with a step card, and CV plugs into it."""

import ast
from pathlib import Path

import khai.core.workflow
import khai.harness.workflow

ALLOWED_CV = {"khai.core.cv.validation"}  # JSON digests and atomic files, which are not about CV


def _imports(folder: Path):
    for path in sorted(folder.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.module:
                yield path.name, node.module
            elif isinstance(node, ast.Import):
                yield from ((path.name, name.name) for name in node.names)


def test_the_engine_imports_no_cv_code():
    folders = [Path(package.__file__).parent for package in (khai.core.workflow, khai.harness.workflow)]
    wrong = [
        (file, module)
        for folder in folders
        for file, module in _imports(folder)
        if ".cv" in module and module not in ALLOWED_CV
    ]
    assert wrong == []


def test_the_formats_need_no_yaml_and_no_provider():
    modules = {module.split(".")[0] for _, module in _imports(Path(khai.core.workflow.__file__).parent)}
    assert not modules & {"yaml", "pydantic", "sqlite3", "docker"}
