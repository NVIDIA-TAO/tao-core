# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The root-cause report of one iteration, printed from the root-cause ledger the gap analysis wrote.

The data stack's Astra gap analysis writes ``root_cause_ledger.json`` (schema ``khai.root-cause-ledger.v1``)
each round: every failure group found so far (``RC-nn``), its model-error rate per round, whether it is
``fixed`` (its rate fell far enough, or it is gone and proved so by the round's VLM verdicts), ``open`` or ``review``
(the gap analysis says its failures look like label errors or cannot be told: for a person), and for an open one the
analysis's next-round suggestion, ``mine`` or
``generate``. This module only prints it: one table, a row per root cause, with its model-error rate in
every round (as a heat map reads: the rates fall round by round), the change since its first round and what to do
next (``fixed``, ``mine`` or ``sdg``) with the VLM's reason. It decides
nothing and reads nothing but the ledger it is given, so a round's report is the ledger as that round left it.
"""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "khai.root-cause-ledger.v1"
REPORT_FILE = "root_cause_report_round_{round:02d}.md"
NEXT_ACTION = {"mine": "mine", "generate": "sdg"}
REVIEW_ACTION = {"review_labels": "review labels", "check_visibility": "check visibility"}
ALL_FAILURES = "Rate of all failures of this type, not of model errors."
NO_REASON = "No longer found."


def check(ledger: Mapping[str, Any]) -> None:
    """Refuse a ledger of another schema (an older or newer one is not read as if it were this one)."""
    if ledger.get("schema_version") != SCHEMA_VERSION:
        found = ledger.get("schema_version")
        raise ValueError(f"root-cause ledger schema {found!r}, expected {SCHEMA_VERSION!r}")


def next_round(cause: Mapping[str, Any]) -> str:
    """``fixed``, ``mine`` or ``sdg`` for a cause; ``review labels`` or ``check visibility`` for one the gap analysis says is
    not a model error (for a person, nothing is mined for it); ``none`` for an open cause the analysis made no usable
    suggestion for (its VLM answer was unusable, or it did not verify): never guessed."""
    if cause["status"] == "fixed":
        return "fixed"
    if cause["status"] == "review":
        return REVIEW_ACTION.get((cause.get("suggestion") or {}).get("action"), "review")
    return NEXT_ACTION.get((cause.get("suggestion") or {}).get("action"), "none")


def _percent(rate: float) -> str:
    return f"{rate * 100:.1f}%"


def _cell(text: str) -> str:
    """``text`` made safe for a Markdown table cell."""
    return " ".join(text.split()).replace("|", "\\|")


def _checked(cause: Mapping[str, Any]) -> str:
    seen = cause.get("checked_in_latest")
    return f"{seen['confirmed']} of {seen['decided']} checked claims are model errors" if seen else ""


def _fixed_reason(cause: Mapping[str, Any]) -> str:
    """Why a fixed cause is fixed: its rate fell since the baseline, or the verdicts show it gone."""
    if cause.get("fixed_by") == "reduction":
        first, last = cause["attempts"][0]["model_error_rate"], cause["attempts"][-1]["model_error_rate"]
        return f"Fixed: model-error rate down {(first - last) / first * 100:.0f}% since the baseline."
    return f"Gone: {_checked(cause)}." if cause.get("checked_in_latest") else NO_REASON


def _unproven(cause: Mapping[str, Any]) -> str:
    return f"Not in the list, not proved gone ({_checked(cause) or 'not checked'})."


def _change(before: float | None, after: float | None) -> str:
    """The relative change of a rate (``+0%`` for none) or ``–`` when either rate is missing or the first is 0."""
    return f"{(after - before) / before * 100:+.0f}%" if before and after is not None else "–"


def _row(key: str, cause: Mapping[str, Any], latest: int) -> str:
    """One root cause: its model-error rate (% of the group's queries) in every round, the change since its first
    round, the next round's action and the reason."""
    review = cause["status"] == "review"
    metric = "violation_rate" if review else "model_error_rate"   # a review cause has no model errors: show all its failures
    rates = {attempt["round"]: attempt.get(metric, attempt["model_error_rate"]) for attempt in cause["attempts"]}
    first, last = cause["attempts"][0], cause["attempts"][-1]
    per_round = [_percent(rates[n]) if n in rates else "–" for n in range(1, latest + 1)]
    if cause["status"] == "fixed" and cause.get("fixed_by") != "reduction" and last["round"] != latest:
        per_round[-1] = "gone"   # proved gone in the latest round by the verdicts
    since = _change(rates[first["round"]], rates[last["round"]]) if first["round"] != last["round"] else "–"
    reason = (cause.get("suggestion") or {}).get("reason") or ""
    if review:
        reason = f"{ALL_FAILURES} {reason}".strip()
    elif cause["status"] == "fixed":
        reason = reason or _fixed_reason(cause)
    elif last["round"] != latest:   # open though the latest round does not list it: say why it is not fixed
        reason = f"{_unproven(cause)} {reason}".strip()
    cells = [key, _cell(cause["name"]), *per_round, since, next_round(cause), _cell(reason)]
    return "| " + " | ".join(cells) + " |"


def render(ledger: Mapping[str, Any]) -> str:
    """The report of the ledger's latest round: a one-line summary and the table of every root cause.

    Raises ``ValueError`` for a ledger of another schema.
    """
    check(ledger)
    latest, summary = ledger["latest_round"], ledger["summary"]
    counts = {"fixed": 0, "mine": 0, "sdg": 0, "none": 0, "review": 0}
    for cause in ledger["causes"].values():
        counts["review" if cause["status"] == "review" else next_round(cause)] += 1
    line = (
        f"{summary['found']} root causes: {counts['fixed']} fixed, {counts['mine']} mine, {counts['sdg']} sdg"
        + (f", {counts['review']} to review" if counts["review"] else "")
        + (f", {counts['none']} without a suggestion" if counts["none"] else "")
        + "."
    )
    pool = next((r.get("pool_used") for r in reversed(ledger["rounds"]) if r["round"] == latest), None)
    lines = [
        f"# Root-cause report, round {latest}",
        "",
        line,
        "",
        "Model-error rate (% of the queries that fail because of the model) in every round, from round 1; "
        "`–` is a round the group was not in the list of weak groups, `gone` a group proved gone in the latest round. "
        "*Change vs baseline* is the change from the first round the group was seen in to the last. A group marked "
        "`review labels` or `check visibility` is not a model error to mine for: its rates are all its failures, a person "
        "decides, and it is never called fixed."
        + (f" Mining pool used: {pool:.0%}." if pool is not None else ""),
        "",
        "| ID | Failure group | " + " | ".join(f"R{n}" for n in range(1, latest + 1))
        + " | Change vs baseline | Next round | Why (VLM) |",
        "|---|---|" + "---:|" * latest + "---:|---|---|",
        *(_row(key, cause, latest) for key, cause in ledger["causes"].items()),
        "",
    ]
    return "\n".join(lines)


def write(ledger: Mapping[str, Any], directory: Path) -> Path:
    """Print the ledger's report into ``directory`` as ``root_cause_report_round_<nn>.md`` (one file per
    round, kept) and return its path. It is written whole through a temporary file, so a reader never sees
    half of it."""
    text = render(ledger)
    path = Path(directory) / REPORT_FILE.format(round=ledger["latest_round"])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)
    return path


def read(path: Path) -> dict[str, Any]:
    """The ledger file at ``path``."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
