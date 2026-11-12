# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The khai.core.cv YAML data ships with the package: every file is matched by a package-data glob.

The check reads pyproject.toml and expands its globs the way setuptools does (relative to the package
directory, ``*`` within one path segment).
"""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]  # khai/: the project root and the `khai` package
PACKAGE = ROOT / "core"


def _package_data() -> list[str]:
    tomllib = pytest.importorskip("tomllib")
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return config["tool"]["setuptools"]["package-data"]["khai.core"]


def _cv_yaml_files() -> set[str]:
    return {path.relative_to(PACKAGE).as_posix() for path in (PACKAGE / "cv").rglob("*.yaml")}


def test_every_cv_yaml_file_is_matched_by_a_package_data_glob():
    packaged = {
        path.relative_to(PACKAGE).as_posix() for pattern in _package_data() for path in PACKAGE.glob(pattern)
    }

    assert _cv_yaml_files() - packaged == set()
