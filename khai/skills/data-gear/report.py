# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The part of ``report.md`` about the rounds of a Data Gear that its rounds summary has no room for."""

from collections.abc import Mapping
from typing import Any

from khai.harness.cv.plan.review import MAX_ROWS, REVIEW_NOTE
from khai.harness.cv.report.tables import fmt, note_lines, steps_text

NOTES = "Round notes"


def section(record: Mapping[str, Any], made: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """What the rounds summary of the report (``record.summary_table``) has no room for: why a round failed or
    who did it before, how many rows an agent let each round mine and why, and how each round split its
    failures between mining and generating. Nothing when there is nothing to say. ``made``: the rounds of the
    gear in the record."""
    lines = [*note_lines(made), *_review_lines(made)]
    chosen = {key: it["choice"] for key, it in made.items() if it.get("choice")}
    if chosen:
        lines += [
            "",
            "How each round split its failures between mining and generating, made by the loop code from the "
            "gap analysis's advice per failure group:",
            "",
            *(f"- {key}: {steps_text(one['actions'])}; {one['reason']}" for key, one in chosen.items()),
        ]
    return ["", f"## {NOTES}", *([""] if lines and lines[0] else []), *lines] if lines else []


def _review_lines(iterations: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """How many rows an agent let each round mine, and why."""
    found = {key: it["review"] for key, it in iterations.items() if it.get("review")}
    if not found:
        return []
    limits = {
        key: "no limit" if said[MAX_ROWS] is None else f"at most {fmt(said[MAX_ROWS])} rows"
        for key, said in found.items()
    }
    return [
        "",
        "How many rows each round was allowed to mine. An agent looked at the failures and decided it, and "
        "the reasons are its own words:",
        "",
        *(f"- {key}: {limits[key]}. {' '.join(said[REVIEW_NOTE].split())}" for key, said in found.items()),
    ]


__all__ = ["section"]
