# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How ``report.md`` writes a number, a change, or a round in a table. The report itself (``record``) uses
these words, and so do the sections of the gears, which are in the skills (``khai.harness.cv.plan.gear``)."""

from collections.abc import Mapping, Sequence
from typing import Any

# The metrics of an image search, with the names of their columns. A sample of such a set is a query.
METRIC_LABELS = {"retrieval_map": "mAP", "recall_at_1": "rank-1", "recall_at_5": "rank-5"}


SCORE_COLUMNS = 4  # tuning-set metrics the report's table of rounds shows, the KPI first


def fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.3f}" if abs(value) < 100 else f"{value:,.0f}"
    return "n/a" if value is None else f"{value:,}" if isinstance(value, int) else str(value)


def nested(text: str) -> str:
    """A text of one or more lines as one item of a list: the lines after the first are indented."""
    return text.replace("\n", "\n  ")


def signed(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.3f}"


def change_text(change: Mapping[str, Any] | None) -> str:
    if not change:
        return ""
    return f" ({change['change']:+.3f} ± {change['ci95']:.3f}, {change['of']:,} searches)"


def change_pair(scores: Mapping[str, Any]) -> str:
    """``+0.070 (+10.0%)``: a record part's ``absolute_change`` and ``relative_change`` (set)."""
    relative = scores.get("relative_change")
    shown = "relative change n/a: the earlier score is 0" if relative is None else f"{relative:+.1%}"
    return f"{scores['absolute_change']:+.3f} ({shown})"


def kept_text(round: Mapping[str, Any]) -> str:
    """Whether the model of a round or a trial was kept."""
    return "failed" if round.get("failed") else yes(round["kept"])


def score_names(table: Sequence[Mapping[str, Any]], kpi: str) -> list[str]:
    """The metrics the report's table of rounds shows: the KPI first, then the others in the order the rounds
    reported them, at most ``SCORE_COLUMNS``."""
    names = [kpi]
    for row in table:
        names += [name for name in row["scores"] if name not in names]
    return names[:SCORE_COLUMNS]


def settings_text(settings: Mapping[str, Any]) -> str:
    """The training settings of a trial, in words."""
    values = {
        name: f"{one:.3g}" if isinstance(one, float) else str(one) for name, one in sorted(settings.items())
    }
    return ", ".join(f"{name} {value}" for name, value in values.items()) or "the settings of the plan"


def note_lines(iterations: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Below a table of rounds, trials or small copies: why some have failed, and which of them an earlier
    plan has done."""
    lines = [f"- {key} failed: {nested(it['failed'])}" for key, it in iterations.items() if it.get("failed")]
    done_in: dict[str, list[str]] = {}
    for key, it in iterations.items():
        if it.get("taken_from"):
            done_in.setdefault(" and ".join(it["taken_from"]), []).append(key)
    lines += [f"- {', '.join(keys)}: done in {plans}, not again here" for plans, keys in done_in.items()]
    return ["", *lines] if lines else []


def yes(value: Any) -> str:
    return "n/a" if value is None else "yes" if value else "no"


def steps_text(actions: Sequence[str]) -> str:
    """A round's router choice as the report shows it: ``mine``, ``generate``, ``mine + generate`` or
    ``neither`` (no failure to route)."""
    return " + ".join(actions) or "neither"


def rounds_section(title: str, metric: str, rounds: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """The section of a gear that has no other one: a row for each round, with its scores. ``metric``: the one
    that the plan is judged by. ``rounds``: the rounds of the gear in the record (``iterations``)."""
    names = [name for name in score_names([*rounds.values()], metric) if name != metric]
    lines = [
        "",
        f"## {title}",
        "",
        f"| Round | Tuning {metric}, best before → this round | "
        + "".join(f"{METRIC_LABELS.get(name, name)} | " for name in names)
        + "GPU-hours | Kept |",
        "|---" * (4 + len(names)) + "|",
    ]
    for key, one in rounds.items():
        before, after = one["tuning"]
        others = "".join(f"{fmt(one['scores'].get(name))} | " for name in names)
        lines.append(
            f"| {key} | {fmt(before)} → {fmt(after)}{change_text(one['change'])} | {others}"
            f"{fmt(one['gpu_hours'])} | {kept_text(one)} |"
        )
    return lines + note_lines(rounds)


__all__ = [
    "METRIC_LABELS",
    "SCORE_COLUMNS",
    "change_pair",
    "change_text",
    "fmt",
    "kept_text",
    "nested",
    "note_lines",
    "rounds_section",
    "score_names",
    "settings_text",
    "signed",
    "steps_text",
    "yes",
]
