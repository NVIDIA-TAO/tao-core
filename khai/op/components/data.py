# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The annotation-row file helpers every op shares: ``child`` (path safety inside a root),
``read_jsonl`` / ``write_jsonl`` (one JSON object per line) and ``read_rows`` (a non-empty manifest).

``DataModule`` and ``SampleDataset`` — how a model turns rows into inputs — are the model stack's
components.
"""
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

Row = Mapping[str, Any]


def child(root: str | Path, relative: str | Path) -> Path:
    """A path inside ``root``; annotation file names may not escape their image directory."""
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Dataset asset escapes its directory")
    return path


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """The rows of a JSON-lines file; blank lines are skipped."""
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(path: str | Path, rows: Iterable[Row]) -> None:
    """Write ``rows`` as JSON lines (NaN and infinity are rejected)."""
    Path(path).write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))


def read_rows(path: str | Path) -> list[dict[str, Any]]:
    """The annotation rows of a manifest; an empty dataset is an error."""
    rows = read_jsonl(path)
    if not rows:
        raise ValueError("The dataset is empty")
    return rows
