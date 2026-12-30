# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a trial leaves behind: ``manifest.json``, one line in ``results.jsonl`` and the ``summary.md`` table."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

RESULTS, SUMMARY, MANIFEST = "results.jsonl", "summary.md", "manifest.json"
HARNESS = Path(__file__).resolve().parents[1]


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while block := stream.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def git_state(folder: str | Path) -> dict[str, Any]:
    """The commit of ``folder`` and whether it has uncommitted changes; nulls when it is not a git checkout."""

    def git(*arguments: str) -> str | None:
        try:
            done = subprocess.run(["git", "-C", str(folder), *arguments], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    status = git("status", "--porcelain")
    return {"commit": git("rev-parse", "HEAD"), "dirty": None if status is None else bool(status)}


def machine() -> dict[str, Any]:
    try:
        found = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                               capture_output=True, text=True, timeout=30)
        gpus = found.stdout.split("\n") if found.returncode == 0 else []
    except (OSError, subprocess.TimeoutExpired):
        gpus = []
    return {"platform": platform.platform(), "python": sys.version.split()[0],
            "gpus": [name.strip() for name in gpus if name.strip()]}


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def append_line(path: Path, value: Mapping[str, Any]) -> None:
    """Add one JSON line and push it to disk: a trial can cost hours of GPU time."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_lines(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def summary(results: Iterable[Mapping[str, Any]]) -> str:
    """The table of ``results`` by task, KHAI version and variant. Trials that a machine failure spoiled or that
    could not be scored are counted in their own columns and left out of every other number."""
    groups: dict[tuple, list] = defaultdict(list)
    for row in results:
        groups[row["task"], row["khai"], row["variant"]].append(row)
    lines = ["| Task | KHAI | Variant | Graded | F / W / T | mean s | mean gain | GPU-hours | Tokens | Infra "
             "| Not scored |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    provisional = False
    for (task, khai, variant), rows in sorted(groups.items()):
        graded = [row for row in rows if row["grade"] is not None]
        provisional |= any(row["provisional"] for row in graded)
        grades = " / ".join(str(sum(row["grade"] == grade for row in graded)) for grade in "FWT")
        infra = sum(row["infra_invalid"] for row in rows)
        cells = [task, khai, variant, len(graded), grades, _spread(row["s"] for row in graded),
                 _spread(row["gain"] for row in graded), _spread((row["cost"]["gpu_hours"] for row in graded), 2),
                 _spread((row["cost"]["tokens"] for row in graded), 0), infra, len(rows) - len(graded) - infra]
        lines.append("| " + " | ".join(map(str, cells)) + " |")
    lines += ["", "Means are over graded trials that have the number (n says how many when some do not); "
                  "± is the sample standard deviation. `-`: not measured."]
    if provisional:
        lines.append("Some grades are provisional: the task has no measured noise floor yet.")
    return "\n".join(lines) + "\n"


def _spread(values: Iterable[float | None], digits: int = 3) -> str:
    every = list(values)
    found = [value for value in every if value is not None]
    if not found:
        return "-"
    text = f"{statistics.fmean(found):.{digits}f}"
    if len(found) > 1:
        text += f" ± {statistics.stdev(found):.{digits}f}"
    return text if len(found) == len(every) else f"{text} (n={len(found)})"
