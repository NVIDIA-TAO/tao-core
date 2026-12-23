# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Package layering: generic khai.core never imports khai.core.cv, pydantic or yaml; khai.core.cv imports only
the generic names it is allowed to (all present on khai.core main), so it works on plain main."""

import ast
import importlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "core"
CV_ONLY = {"pydantic", "yaml"}
# Every generic khai.core name khai.core.cv may import; each exists on khai.core main (76acf05). Adding a name
# here requires that name on main first.
CV_GENERIC_IMPORTS = {
    "khai.core.errors": {"KhaiError", "ValidationError"},
    "khai.core.lazy": {"lazy_exports"},
    "khai.core.validation": {"validate_json", "validate_schema"},
}


def imported_modules(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module)
    return names


def generic_sources() -> list[Path]:
    return [path for path in ROOT.rglob("*.py") if path.relative_to(ROOT).parts[0] != "cv"]


def test_generic_modules_never_import_cv():
    offenders = [
        f"{path.relative_to(ROOT)}: {name}"
        for path in generic_sources()
        for name in imported_modules(path)
        if name == "khai.core.cv" or name.startswith("khai.core.cv.")
    ]
    assert offenders == []


def test_generic_modules_never_import_pydantic_or_yaml():
    offenders = [
        f"{path.relative_to(ROOT)}: {name}"
        for path in generic_sources()
        for name in imported_modules(path)
        if name.split(".")[0] in CV_ONLY
    ]
    assert offenders == []


def test_cv_holds_no_generated_json_schema():
    assert sorted(path.name for path in (ROOT / "cv").rglob("*.json")) == []


def cv_generic_imports() -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for path in (ROOT / "cv").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                modules = {alias.name: {"*"} for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules = {node.module: {alias.name for alias in node.names}}
            else:
                continue
            for module, names in modules.items():
                is_generic = module == "khai.core" or module.startswith("khai.core.")
                if is_generic and not module.startswith("khai.core.cv"):
                    found.setdefault(module, set()).update(names)
    return found


def test_cv_imports_only_the_allowed_generic_names():
    found = cv_generic_imports()
    extra = {module: names - CV_GENERIC_IMPORTS.get(module, set()) for module, names in found.items()}
    assert {module: names for module, names in extra.items() if names} == {}


def test_the_allowed_generic_names_exist():
    for module, names in CV_GENERIC_IMPORTS.items():
        assert all(hasattr(importlib.import_module(module), name) for name in names)
