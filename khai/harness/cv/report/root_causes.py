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

``standing`` says where the root causes stand in the latest round, in groups: fixed, still improving with
mining (kept on ``mine``), plateaued and routed to generate (``sdg``), no longer among the weak groups but not
proved gone, for a person to review, and without a suggestion; ``standing_lines`` writes it in Markdown (the
report's summary above its table, and ``report.md``'s section about the root causes): the baseline of round 1,
each group with every cause's rate from its first round to its last, the largest one left, what to do next and
the caveats.
"""

import json
from collections import Counter
from collections.abc import Callable, Mapping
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


def _row(key: str, cause: Mapping[str, Any], latest: int) -> list[str]:
    """The cells of one root cause: its id and group, its model-error rate (% of the group's queries) in every
    round, the change since its first round, the next round's action and the reason."""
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
    return [key, _cell(cause["name"]), *per_round, since, next_round(cause), _cell(reason)]


# The groups of ``standing``, in the order the summary names them, with how it names them
GROUPS = {
    "fixed": "fixed",
    "mine": "still improving with mining (the router keeps them on mine)",
    "sdg": "plateaued and routed to generate (SDG)",
    "unseen": "no longer among the weak groups but not proved gone (still open)",
    "review": (
        "for a person to review (their rates are all failures of the type, not model errors; never called "
        "fixed)"
    ),
    "none": "without a usable suggestion",
}
BELOW_POOL = "pool_below_threshold"  # the source of a suggestion to mine while too little of the pool is used
BELOW_POOL_TEXT = ", because too little of the data pool was mined for generating to be worth it"
# How the table of causes names each group, in a word
SHORT = {"fixed": "fixed", "mine": "mine", "sdg": "SDG", "unseen": "not listed", "review": "review",
         "none": "no suggestion"}
CAVEATS = (
    "The rates are estimates from the claims that the gap analysis's VLM checked, not from every failing "
    "query.",
    "A cause is fixed when its rate has fallen by more than the gap analysis's `min_reduction` since its "
    "first round, or when the verdicts prove it gone.",
    "Generating is offered only after the gap analysis's `sdg_min_pool_used` share of the data pool is "
    "mined.",
    "Both thresholds are settings of the gap analysis, not checked here.",
)


def standing(ledger: Mapping[str, Any]) -> dict[str, Any]:
    """Where the root causes stand in the ledger's latest round: ``groups`` (``GROUPS``: each cause with its
    ``group`` name, its rate in its ``first`` and ``last`` round, their relative ``change`` (None with one
    round or a first rate of 0) and the ``reason`` of the next round), ``rounds`` (each round's failed tuning
    queries ``failed`` of ``queries``, ``pool_used``, its ``weak`` groups and the ``actions`` suggested for
    them), the ``baseline`` (round 1: the causes found and the
    actions suggested for them, and whether all went to mine because too little of the pool was used), the
    ``checked`` claims of the latest round's verdicts, and ``found``. Raises ``ValueError`` for a ledger of
    another schema."""
    check(ledger)
    latest, causes = ledger["latest_round"], ledger["causes"]
    groups: dict[str, list[dict[str, Any]]] = {name: [] for name in GROUPS}
    for key, cause in causes.items():
        review = cause["status"] == "review"
        metric = "violation_rate" if review else "model_error_rate"
        first, last = cause["attempts"][0], cause["attempts"][-1]
        before = first.get(metric, first["model_error_rate"])
        after = last.get(metric, last["model_error_rate"])
        unseen = cause["status"] == "open" and last["round"] != latest
        groups["review" if review else "unseen" if unseen else next_round(cause)].append(
            {
                "cause": key,
                "group": cause["name"],
                "first": before,
                "last": after,
                "rounds": (first["round"], last["round"]),
                "change": (after - before) / before if before and first is not last else None,
                "reason": (cause.get("suggestion") or {}).get("reason"),
            }
        )
    for listed in groups.values():
        listed.sort(key=lambda one: -one["last"])   # the largest left first
    first = ledger["rounds"][0]
    suggested = _suggestions(first)
    return {
        "found": len(causes),
        "latest_round": latest,
        "groups": groups,
        "rounds": [
            {
                "round": one["round"],
                "failed": one.get("failed_queries"),
                "queries": one.get("queries"),
                "pool_used": one.get("pool_used"),
                "weak": len(one.get("groups") or {}),
                "actions": dict(Counter(each.get("action") for each in _suggestions(one))),
            }
            for one in ledger["rounds"]
        ],
        "baseline": {
            "round": first["round"],
            "found": len(first.get("groups") or {}),
            "actions": dict(Counter(one.get("action") for one in suggested)),
            "below_pool": bool(suggested) and all(one.get("source") == BELOW_POOL for one in suggested),
        },
        "table": _table(ledger),
        "checked": sum(
            one.get("vlm_decided") or 0
            for cause in causes.values()
            for one in cause["attempts"]
            if one["round"] == latest
        ),
    }


def _suggestions(round_: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return list((round_.get("suggestions") or {}).values())


LISTED = 5  # the causes a sentence of the analysis names; the table has them all
LEGEND = (
    "A row marked `review labels` or `check visibility` is not a model error (the gap analysis found label "
    "errors or could not tell): its rate is of all its failures, it is for a person and never called fixed. "
    "Fixed: the rate fell by more than the gap analysis's `min_reduction` since the first round, or the "
    "verdicts prove the cause gone. Change vs baseline = (latest rate − first rate) / first rate, from the "
    "first round the group was seen in; R1 is the baseline, before any data was added. Negative = better. "
    "`–`: a round the group was not among the weak groups; `gone`: proved gone in the latest round."
)


def analysis_lines(standing: Mapping[str, Any], takeaway: str | None = None) -> list[str]:
    """The root cause analysis as Markdown: how many root causes the router tracks and the baseline of round
    1, then by the latest round how many are fixed, still improve with mining, have plateaued and go to
    generate (SDG), are no longer listed, or are for a person, each with its rates (the largest first); the
    largest left; the ``takeaway`` (what the rounds gained, from the run's report, when it has it) and what
    to do next; and the caveats."""
    rounds = {one["round"]: one for one in standing["rounds"]}
    base, latest, groups = standing["baseline"], standing["latest_round"], standing["groups"]
    start, end = rounds.get(base["round"]), rounds.get(latest)
    actions = " and ".join(f"{count} to *{action}*" for action, count in sorted(base["actions"].items()))
    lines = [
        f"The router tracks {standing['found']} root causes (RCs). Round {base['round']} sets the baseline: "
        f"{_failing(start)}; it finds {base['found']} RCs"
        + (f" and routes {actions}" if actions else "")
        + (BELOW_POOL_TEXT if base["below_pool"] else "")
        + ".",
        "",
        f"By round {latest}" + (f", {_failing(end)}" if end else "") + ":",
        "",
        *(f"- {bullet}" for bullet in _bullets(groups)),
    ]
    return [
        *lines, "", f"**Takeaway:** {_takeaway(groups, takeaway)}", "", f"**Caveats:** {_caveats(standing)}"
    ]


def _bullets(groups: Mapping[str, list[Mapping[str, Any]]]) -> list[str]:
    fixed, mine, sdg = groups["fixed"], groups["mine"], groups["sdg"]
    bullets = [
        f"**{_rcs(len(fixed))} fixed**" + (f" (their rate fell far enough, or they are proved gone): "
                                          f"{_named(fixed)}." if fixed else " yet."),
    ]
    if mine:
        bullets.append(f"**{_rcs(len(mine))} still improving with mining:** {_named(mine)}. The router keeps "
                       f"{_them(mine)} on *mine*.")
    if sdg:
        have, are = ("has", "is") if len(sdg) == 1 else ("have", "are")
        count = f"{len(sdg)} RC" if len(sdg) == 1 else f"{len(sdg)} RCs"
        bullets.append(f"**{count} {have} plateaued and {are} routed to generate (SDG):** {_named(sdg)}. "
                       "Their rates stopped moving, so mining more data is not helping.")
    if groups["unseen"]:
        bullets.append(f"**{_rcs(len(groups['unseen']))} no longer among the weak groups**, not proved gone: "
                       f"{_named(groups['unseen'])}.")
    if groups["review"]:
        review = groups["review"]
        bullets.append(f"**{_rcs(len(review))} marked for review:** {_named(review)}. Their rates count all "
                       "failures of that type, not model errors, so they are never called fixed.")
    if groups["none"]:
        unsure = groups["none"]
        bullets.append(f"**{_rcs(len(unsure))} without a usable suggestion:** {_named(unsure)}.")
    left = [one for name in ("mine", "sdg", "review", "none") for one in groups[name]]  # in the latest round
    if left:
        largest = max(left, key=lambda one: one["last"])
        bullets.append(f"**The largest remaining item is {largest['cause']}, \"{largest['group']}\"** "
                       f"({_rates(largest)}).")
    return bullets


def _takeaway(groups: Mapping[str, list[Mapping[str, Any]]], gained: str | None) -> str:
    steps = []
    if groups["sdg"]:
        sdg = groups["sdg"]
        steps.append(f"generating data for {', '.join(one['group'] for one in sdg[:3])}"
                     + (f" and {len(sdg) - 3} more plateaued RCs" if len(sdg) > 3 else ""))
    if groups["mine"]:
        steps.append(f"mining for the {len(groups['mine'])} that still improve")
    if groups["review"]:
        steps.append(f"a label review for {', '.join(one['cause'] for one in groups['review'])}")
    if groups["unseen"]:
        steps.append(f"checking that the {len(groups['unseen'])} no longer listed are gone")
    effort = ("the next effort should go to " + _joined(steps)) if steps else "every RC is fixed"
    return (f"{gained} " if gained else "") + effort[0].upper() + effort[1:] + "."


def _caveats(standing: Mapping[str, Any]) -> str:
    checked = standing["checked"]
    return (
        "the numbers are estimates"
        + (f" from the {checked:,} claims the VLM decided in round {standing['latest_round']}"
           if checked else "")
        + ", not from every failing query. The \"fixed\" and \"generate\" thresholds (`min_reduction`, "
        "`sdg_min_pool_used`) are settings of the gap analysis and are not confirmed here."
    )


def _named(listed: list[Mapping[str, Any]]) -> str:
    shown = [f"{one['group']} ({_rates(one)})" for one in listed[:LISTED]]
    more = len(listed) - LISTED
    return _joined([*shown, f"{more} more (see the table)"] if more > 0 else shown)


def _rates(one: Mapping[str, Any]) -> str:
    first_round, last_round = one["rounds"]
    if first_round == last_round:
        return f"{_percent(one['last'])}, round {last_round} only"
    change = f", {one['change'] * 100:+.0f}%".replace("-", "−") if one["change"] is not None else ""
    return f"{_percent(one['first'])} → {_percent(one['last'])}{change}"


def _rcs(count: int) -> str:
    return f"{count} RC is" if count == 1 else f"{count} RCs are"


def _them(listed: list[Any]) -> str:
    return "it" if len(listed) == 1 else "them"


def _joined(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1] if items else ""


def _failing(round_: Mapping[str, Any] | None) -> str:
    if not round_ or round_["failed"] is None or round_["queries"] is None:
        return "its failing queries are not known"
    share = f" ({round_['failed'] / round_['queries']:.1%})" if round_["queries"] else ""
    return f"{round_['failed']:,} of {round_['queries']:,} tuning queries fail{share}"


def _next_steps(groups: Mapping[str, list[Mapping[str, Any]]]) -> list[str]:
    """What to do next, from the groups: generate for the plateaued causes, mine the improving ones, a person
    for the rest."""
    steps = []
    if groups["sdg"]:
        largest = ", ".join(one["group"] for one in groups["sdg"][:3])
        plateaued = len(groups["sdg"])
        steps.append(f"Generate data (SDG) for the {plateaued} plateaued root causes, largest first: "
                     f"{largest}.")
    if groups["mine"]:
        steps.append(f"Keep mining the {len(groups['mine'])} that still improve.")
    if groups["review"]:
        review = len(groups["review"])
        steps.append(f"Have a person review the {review} marked for review: until then they cap the score.")
    if groups["none"]:
        steps.append(f"Look at the {len(groups['none'])} without a usable suggestion.")
    if groups["unseen"]:
        steps.append(f"Confirm that the {len(groups['unseen'])} no longer among the weak groups are gone.")
    return steps or ["Nothing: every root cause is fixed."]


def render(ledger: Mapping[str, Any]) -> str:
    """The report of the ledger's latest round: how many root causes go where, the table of every root cause
    round by round (as a heat map reads), then the analysis (``analysis_lines``).

    Raises ``ValueError`` for a ledger of another schema.
    """
    found = standing(ledger)
    lines = [
        f"# Root-cause report, round {ledger['latest_round']}",
        "",
        *table_lines(found["table"]),
        "",
        "## Root cause analysis",
        "",
        *analysis_lines(found),
        "",
    ]
    return "\n".join(lines)


def report_lines(standing: Mapping[str, Any],
                 extra: tuple[list[str], Callable[[str], list[str]]] | None = None) -> list[str]:
    """The root-cause report of the latest round under a heading of its own, for another report; ``extra`` as
    in ``table_lines``."""
    heading = f"### Root-cause report, round {standing['latest_round']}"
    return [heading, "", *table_lines(standing["table"], extra)]


NEXT_HEAD = "Next round"


def _table(ledger: Mapping[str, Any]) -> dict[str, Any]:
    """How many root causes go where and what the cells mean (``intro``), and the table of every root cause
    (``heads``, ``rows``: each with its ``group`` and its ``cells``): its model-error rate in every round, the
    change since its first round, the next round and the VLM's reason."""
    latest, summary = ledger["latest_round"], ledger["summary"]
    counts = {"fixed": 0, "mine": 0, "sdg": 0, "none": 0, "review": 0}
    for cause in ledger["causes"].values():
        counts["review" if cause["status"] == "review" else next_round(cause)] += 1
    line = (
        f"{summary['found']} root causes: {counts['fixed']} fixed, {counts['mine']} mine, {counts['sdg']} sdg"
        + (f", {counts['review']} to review" if counts["review"] else "")
        + (f", {counts['none']} without a suggestion" if counts["none"] else "")
        + ". Cells: model-error rate (% of the evaluable queries that fail because of the model); darker = "
        "higher."
    )
    pool = next((r.get("pool_used") for r in reversed(ledger["rounds"]) if r["round"] == latest), None)
    return {
        "intro": [line, LEGEND + (f" Mining pool used: {pool:.0%}." if pool is not None else "")],
        "heads": [
            "ID", "Failure group", "R1 (baseline)", *(f"R{n}" for n in range(2, latest + 1)),
            "Change vs baseline", NEXT_HEAD, "Why (VLM)",
        ],
        "rows": [
            {"group": cause["name"], "cells": _row(key, cause, latest)}
            for key, cause in ledger["causes"].items()
        ],
    }


def table_lines(table: Mapping[str, Any], extra: tuple[list[str], Callable[[str], list[str]]] | None = None,
                ) -> list[str]:
    """The table of every root cause as Markdown, below what its cells mean. ``extra``: more columns, put
    before the next round: their heads, and the cells of a failure group."""
    heads, at = list(table["heads"]), table["heads"].index(NEXT_HEAD)
    rows = [list(row["cells"]) for row in table["rows"]]
    if extra:
        more, cells_of = extra
        heads[at:at] = more
        for row, cells in zip(table["rows"], rows, strict=True):
            cells[at:at] = cells_of(row["group"])
    align = ["---" if index < 2 or index >= at + (len(extra[0]) if extra else 0) else "---:"
             for index in range(len(heads))]
    return [
        table["intro"][0],
        "",
        table["intro"][1],
        "",
        f"| {' | '.join(heads)} |",
        "|" + "|".join(align) + "|",
        *(f"| {' | '.join(cells)} |" for cells in rows),
    ]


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
