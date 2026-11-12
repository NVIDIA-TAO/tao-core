# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The shared repository must not name a gear package: `khai.core`, `khai.harness` and `khai.op` are
found through entry points, never by importing a gear's distribution (`khai_data_services`, `khai_pytorch`,
`khai_deploy`, `khai_automl`)."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SOURCES = (ROOT / "khai" / "core", ROOT / "khai" / "harness", ROOT / "khai" / "op")
GEAR_NAMES = ("khai_data_services", "khai_pytorch", "khai_deploy", "khai_automl")


def test_no_source_names_a_gear_package():
    pattern = re.compile(r"(?<!\w)(" + "|".join(GEAR_NAMES) + r")(?!\w)")
    offenders = []
    for source in SOURCES:
        for path in sorted(source.rglob("*")):
            if path.suffix not in (".py", ".yaml"):
                continue
            for line in path.read_text().splitlines():
                if pattern.search(line):
                    offenders.append(f"{path.relative_to(ROOT)}: {line.strip()[:60]}")
    assert offenders == []
