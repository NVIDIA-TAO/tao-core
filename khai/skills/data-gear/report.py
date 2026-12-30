# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The part of ``report.md`` about the rounds of a Data Gear."""

from collections.abc import Mapping
from typing import Any

from khai.harness.cv.plan.review import MAX_ROWS, REVIEW_NOTE
from khai.harness.cv.report.record import rounds
from khai.harness.cv.report.tables import (
    METRIC_LABELS,
    change_pair,
    change_text,
    fmt,
    kept_text,
    note_lines,
    score_names,
    steps_text,
)


def section(record: Mapping[str, Any], made: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """The tables of the rounds: what each one aimed at, how it split its failures, and what came of it.
    ``made``: the rounds of the gear in the record."""
    metric = record["header"]["headline"]["metric"]
    lines = [
        "",
        "## Rounds",
        "",
        f"| Round | Aimed at | Asked | Added | Tuning {metric} | Change | GPU-hours | Kept |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, it in made.items():
        lines.append(
            f"| {key} | {it['aimed_at']} | {fmt(it['asked'])} | {fmt(it['added'])} "
            f"| {fmt(it['tuning'][0])} → {fmt(it['tuning'][1])}{change_text(it['change'])} "
            f"| {change_pair(it) if it.get('absolute_change') is not None else 'n/a'} "
            f"| {fmt(it['gpu_hours'])} | {kept_text(it)} |"
        )
    lines += note_lines(made)
    lines += _review_lines(made)
    chosen = {key: it["choice"] for key, it in made.items() if it.get("choice")}
    if chosen:
        lines += [
            "",
            "How each round split its failures between mining and generating, made by the loop code from the "
            "gap analysis's advice per failure group:",
            "",
            *(f"- {key}: {steps_text(one['actions'])}; {one['reason']}" for key, one in chosen.items()),
        ]
    table = rounds(record)
    if table:
        names = score_names(table, metric)
        lines += [
            "",
            "## Data and scores by round",
            "",
            "The samples (rows) each round added to training (pool rows mined, synthetic rows generated), "
            "the training set it trained on and its tuning-set scores after training; a start row scores the "
            "checkpoint the rounds started from. For a round that generated: the share of its generated "
            "images the verifier confirmed, of those it judged, and how long its generation step took.",
            "",
            "| Round | Choice | Mined | Generated | Added | Training set | Synthetic in it | Verifier pass "
            "| SDG time | " + "".join(f"{METRIC_LABELS.get(name, name)} | " for name in names) + "Kept |",
            "|---" * (10 + len(names)) + "|",
        ]
        for row in table:
            scores = [fmt(row["scores"].get(name)) for name in names]
            if "choice" not in row:  # a start row
                cells = [row["round"], *[""] * 8, *scores, ""]
            else:
                fields = ("mined", "generated", "added", "training_set", "synthetic")
                counts = [fmt(row[field]) for field in fields]
                verifier = _verifier(row["verifier_pass_rate"], row["verifier_judged"])
                minutes = "n/a" if row["generation_minutes"] is None else f"{row['generation_minutes']} min"
                sdg = [verifier, minutes]
                choice = "n/a" if row["choice"] is None else steps_text(row["choice"])
                cells = [row["round"], choice, *counts, *sdg, *scores, kept_text(row)]
            lines.append("| " + " | ".join(cells) + " |")
    return lines


def _review_lines(iterations: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Below the table of rounds: how many rows an agent let each one mine, and why."""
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


def _verifier(rate: float | None, judged: int | None) -> str:
    """A round's verifier pass rate with how many images it judged, e.g. ``40% of 5 judged``."""
    return "n/a" if rate is None else f"{rate:.0%} of {fmt(judged)} judged"


__all__ = ["section"]
