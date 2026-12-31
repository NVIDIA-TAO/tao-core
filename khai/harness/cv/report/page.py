# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``report.html``: a plan's run record (``report.json``) laid out as one page, written beside ``report.md``
each time the record is.

The first screen answers how the KPI stands against its target, why the plan stopped, which model to use and
what the plan has cost so far; then the KPI and the cost of each round, side by side, as a chart and a table;
then the causes, the cost in full, the next steps, what was not checked and how to go on. Every number and
word comes from the record (``khai.harness.cv.report.record``); this module only lays it out. The page is
self-contained (no script, no outside file) and follows the reader's light or dark setting.
"""

import re
from collections.abc import Iterable, Mapping
from html import escape
from typing import Any

from khai.harness.cv.report.record import (
    FIRST_SCREEN_ACTIONS,
    KEPT,
    NUMBER,
    RECORD_FILE,
    ROUNDS_SUMMARY,
    STEP_MODELS_COUNTED,
    SUMMARY_NOTE,
    TOP_CAUSES,
    first_screen,
    rounds_summary,
    summary_table,
    total_tokens,
)
from khai.harness.cv.report.tables import signed

STATUS_TONE = {"improved": "good", "open": "info", "paused": "warn", "hurt": "bad", "unclear": "muted"}
CHART_WIDTH, CHART_HEIGHT, CHART_PAD = 560, 200, 32

STYLE = """
:root{--bg:#fbfbfa;--card:#fff;--ink:#1d1d1f;--muted:#5f6368;--line:#e2e2e0;--accent:#2a7a3b;
--good:#2e7d32;--good-bg:#e8f3e8;--warn:#9a6700;--warn-bg:#fdf3dc;--bad:#b3261e;--bad-bg:#fbe9e7;
--info:#1a5fb4;--info-bg:#e7effa;--muted-bg:#efefed}
@media (prefers-color-scheme:dark){:root{--bg:#141414;--card:#1d1d1d;--ink:#ececec;--muted:#a5a5a5;
--line:#333;--accent:#8fd18f;--good:#7fcf83;--good-bg:#1f3321;--warn:#e9c16b;--warn-bg:#3a2f14;
--bad:#ff8a80;--bad-bg:#3d1f1c;--info:#8ab4f8;--info-bg:#1c2a3d;--muted-bg:#2a2a2a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1320px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:24px;margin:0 0 4px}
h2{font-size:18px;margin:32px 0 8px;padding-top:8px;border-top:1px solid var(--line)}
.sub{color:var(--muted);font-size:13px;margin-bottom:16px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px}
.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}
.tile{overflow-wrap:anywhere}
.outside td{color:var(--muted)}.total td{font-weight:650;border-top:2px solid var(--line)}
.summary td{white-space:nowrap}.heat{text-align:right;font-weight:600}
.change{font-weight:700;text-align:right}
.next{text-align:center;font-weight:600}.pink{color:#8a1c4a;background:#fbe3ec}
.steps th{background:#0f6000;color:#fff}.causes td{white-space:nowrap}
.causes td:last-child{white-space:normal;min-width:280px}.summary th,.summary td{padding:6px 6px}
.tile h3{font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted);margin:0 0 6px}
.big{font-size:24px;font-weight:650;font-variant-numeric:tabular-nums}
.badge{display:inline-block;border-radius:999px;padding:1px 9px;font-size:12px;font-weight:600}
.good{color:var(--good);background:var(--good-bg)}.warn{color:var(--warn);background:var(--warn-bg)}
.bad{color:var(--bad);background:var(--bad-bg)}.info{color:var(--info);background:var(--info-bg)}
.muted{color:var(--muted);background:var(--muted-bg)}
.caveat{border-left:4px solid var(--warn);background:var(--warn-bg);padding:10px 14px;border-radius:6px;
margin:12px 0}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--muted);font-weight:600;font-size:12px}td.n{text-align:right;white-space:nowrap}
.scroll{overflow-x:auto;background:var(--card);border:1px solid var(--line);border-radius:10px}
details{margin:8px 0}summary{cursor:pointer;color:var(--info)}
ol,ul{padding-left:22px}.note{color:var(--muted);font-size:13px}
svg{width:100%;max-width:720px;display:block}svg text{fill:var(--muted);font-size:11px}
svg .target{stroke:var(--muted);stroke-dasharray:4 4}svg .score{fill:none;stroke:var(--accent);stroke-width:2}
svg circle{stroke:var(--accent);stroke-width:2}svg .kept{fill:var(--accent)}svg .dropped{fill:var(--card)}
"""


# The sections of report.md that the page draws itself; it takes every other one as report.md has it
CAUSES = "What held it back"
OWN_SECTIONS = (CAUSES, "Cost", "Next steps", "Not checked", "Resume")


def render(record: Mapping[str, Any], markdown: str = "") -> str:
    """The page of ``record`` (a ``record.build`` record). ``markdown``: its ``report.md``, whose sections the
    page does not draw itself (``OWN_SECTIONS``; the sections of the gears, the outcome, the data) it shows as
    they are there, so that the page has all that ``report.md`` has."""
    header, texts = record["header"], first_screen(record)
    body = [
        f"<h1>{_e(texts['title'])}</h1>",
        f"<div class=sub>Record {_e(header['record_state'])}, {_e(header['generated_at'])} · status "
        f"{_e(header['status'])} · every number below is printed from {_e(RECORD_FILE)}</div>",
        _first_screen(record, texts),
        _chart(record),
        _by_round(record),
        _sections(markdown, CAUSES, before=True),
        _causes(record),
        _sections(markdown, CAUSES, before=False),
        _cost(record),
        _next(record),
        _list("Not checked", record["not_checked"]),
        f"<h2>Resume</h2><p>{_e(texts['resume'])}</p>",
    ]
    return (
        "<!doctype html><html lang=en><head><meta charset=utf-8>"
        "<meta name=viewport content='width=device-width,initial-scale=1'>"
        f"<title>KHAI run {_e(header['run_id'])}</title><style>{STYLE}</style></head>"
        f"<body><main>{''.join(part for part in body if part)}</main></body></html>\n"
    )


def _first_screen(record: Mapping[str, Any], texts: Mapping[str, str]) -> str:
    header = record["header"]
    met = header["target_met"]
    tone, word = ("good", "met") if met else ("muted", "no target") if met is None else ("warn", "not met")
    actions = record["next_actions"][:FIRST_SCREEN_ACTIONS]
    tiles = [
        _tile(
            f"{header['headline']['metric']} · tuning set",
            f"<div class=big>{_e(texts['kpi'])}</div><div>{_e(texts['target'])} {_badge(tone, word)}</div>"
            f"<div class=note>test set: {_e(texts['test_set'])}</div>",
        ),
        _tile("Why it stopped", f"<div>{_e(texts['why_stopped'])}</div>"),
        _tile("Model to use", f"<div>{_e(texts['model'])}</div>"),
        _tile(texts["cost_label"], _cost_tile(record)),
        _tile(
            "Next",
            "<ol>" + "".join(f"<li>{_action(one)}</li>" for one in actions) + "</ol>"
            if actions
            else "nothing for KHAI",
        ),
    ]
    note = header["stop"].get("planner_note")
    return (
        f"<div class=grid>{''.join(tiles)}</div>"
        f"<div class=caveat><b>Main caveat:</b> {_e(texts['main_caveat'])}</div>"
        + (f"<p class=note>Plan supervisor's note (its own words): {_e(note)}</p>" if note else "")
    )


def _cost_tile(record: Mapping[str, Any]) -> str:
    budget, cost = record["constraints"]["budget"], record["cost"]
    usage = cost.get("planning_model")
    tokens = (
        f"{_n(total_tokens(usage))} planning-model tokens in "
        f"{_n(usage['calls'])} calls"
        if usage
        else "planning-model tokens not recorded"
    )
    steps = cost.get("step_model")
    by_steps = (
        f"<div class=note>{_n(total_tokens(steps))} step-model tokens in "
        f"{_n(steps['calls'])} calls</div>"
        if steps
        else ""
    )
    return (
        f"<div class=big>{_f(budget['spent'])} GPU-h</div>"
        f"<div>of {_f(budget['limit'])} · {_f(cost.get('wall_hours'))} hours since it started</div>"
        f"<div class=note>{_e(tokens)}</div>{by_steps}"
    )


def _chart(record: Mapping[str, Any]) -> str:
    """The KPI on the tuning set after each round, with the target: kept rounds filled, the others hollow."""
    headline, iterations = record["header"]["headline"], record["iterations"]
    points = [("start", headline["start"], True)] + [
        (key, one["tuning"][1], one.get("kept") is not False) for key, one in iterations.items()
    ]
    target = headline["target"]
    values = [value for _, value, _ in points if value is not None] + ([target] if target is not None else [])
    if len(points) < 2 or len(values) < 2:
        return ""
    high = max(values) * 1.08 or 1.0  # the axis starts at 0, so the distance to the target reads true
    step = (CHART_WIDTH - 2 * CHART_PAD) / (len(points) - 1)

    def y(value: float) -> float:
        return CHART_HEIGHT - CHART_PAD - value / high * (CHART_HEIGHT - 2 * CHART_PAD)

    drawn = [
        (CHART_PAD + i * step, y(value), key, value, kept)
        for i, (key, value, kept) in enumerate(points)
        if value is not None
    ]
    line = " ".join(f"{x:.1f},{top:.1f}" for x, top, *_ in drawn)
    marks = "".join(
        f'<circle cx="{x:.1f}" cy="{top:.1f}" r="5" class="{"kept" if kept else "dropped"}">'
        f"<title>{_e(key)}: {_f(value)}{'' if kept else ' (not kept)'}</title></circle>"
        f'<text x="{x:.1f}" y="{CHART_HEIGHT - 8}" text-anchor="middle">{_e(key)}</text>'
        f'<text x="{x:.1f}" y="{top - 10:.1f}" text-anchor="middle">{_f(value)}</text>'
        for x, top, key, value, kept in drawn
    )
    goal = ""
    if target is not None:
        level = y(target)
        goal = (
            f'<line x1="{CHART_PAD}" x2="{CHART_WIDTH - CHART_PAD}" y1="{level:.1f}" y2="{level:.1f}" '
            f'class="target"></line><text x="{CHART_WIDTH - CHART_PAD}" y="{level - 6:.1f}" '
            f'text-anchor="end">target {_f(target)}</text>'
        )
    svg = (
        f'<svg viewBox="0 0 {CHART_WIDTH} {CHART_HEIGHT}" role="img" '
        f'aria-label="{_e(headline["metric"])} on the tuning set after each round">'
        f'{goal}<polyline points="{line}" class="score"></polyline>{marks}</svg>'
    )
    return (
        f"<h2>{_e(headline['metric'])} on the tuning set, round by round</h2>"
        f"<div class=tile>{svg}<div class=note>Filled: kept · hollow: not kept · dashed: the target</div>"
        "</div>"
    )


def _by_round(record: Mapping[str, Any]) -> str:
    """The rounds summary (``summary_table``): the start, the key numbers of each round, what it cost, and
    their total."""
    summary = rounds_summary(record)
    if summary is None:
        return ""
    table = summary_table(summary)
    kinds = table["kinds"]
    shown = []
    for row in table["rows"]:
        cells = row["cells"]
        if row["kind"] == "outside":
            first, last = table["planning"][0], table["planning"][-1]
            shown.append(
                f"<tr class=outside><td colspan={first}>{_e(cells[0])}</td>"
                + "".join(f"<td class=n>{_e(cell)}</td>" for cell in cells[first : last + 1])
                + f"<td colspan={len(cells) - last - 1}></td></tr>"
            )
            continue
        tds = []
        for cell, kind in zip(cells, kinds, strict=True):
            if kind == KEPT and row["kind"] == "round":
                tds.append(f"<td>{_kept(row)}</td>")
            else:
                tds.append(f"<td class=n>{_e(cell)}</td>" if kind == NUMBER else f"<td>{_e(cell)}</td>")
        kind = {"total": " class=total", "start": " class=outside"}.get(row["kind"], "")
        shown.append(f"<tr{kind}>{''.join(tds)}</tr>")
    head = "".join(f"<th>{_e(name)}</th>" for name in table["heads"])
    return (
        f"<h2>{_e(ROUNDS_SUMMARY)}</h2><div class=scroll><table class=summary><tr>{head}</tr>{''.join(shown)}"
        "</table></div>"
        f"<p class=note>{_e(SUMMARY_NOTE)} Planning model: {_e(_counted(record))}. "
        f"Step models: {_e(STEP_MODELS_COUNTED)}.</p>"
    )


def _usage_cells(usage: Mapping[str, Any] | None) -> str:
    """The calls and the tokens (input and output together) of a usage, as two cells; n/a when not counted."""
    if not usage:
        return "<td class=n>n/a</td><td class=n>n/a</td>"
    return (
        f"<td class=n>{_n(usage['calls'])}</td>"
        f"<td class=n>{_n(total_tokens(usage))}</td>"
    )


def _causes(record: Mapping[str, Any]) -> str:
    """The run's own causes, for a record without the gap analysis's ledger: with one, its root-cause report
    has their numbers (report.md's section II)."""
    base, causes = record["failure_base"], record["root_causes"]
    if not causes or record.get("root_cause_standing"):
        return ""

    def row(key: str, cause: Mapping[str, Any]) -> str:
        attempts = cause["attempts"]
        first = attempts[0]["group_map"][0] if attempts else None
        last = attempts[-1]["group_map"][1] if attempts else None
        denominator = cause.get("failed_queries")
        share = (
            f"{_pct(cause['share'])} ({_n(cause['failing'])} of {_n(denominator)} in {_e(cause['found_in'])})"
            if denominator is not None
            else f"n/a ({_n(cause['failing'])} affected in {_e(cause['found_in'])})"
        )
        return (
            f"<tr><td>{_e(key)}</td><td>{_e(cause['name'])}</td><td>{share}</td>"
            f"<td>{_f(first)} → {_f(last)}</td>"
            f"<td class=n>{_e(signed(attempts[-1]['gain_over_failed'] if attempts else None))}</td>"
            + (_usage_cells(cause.get("step_model")) if used else "")
            + f"<td>{_badge(STATUS_TONE.get(cause['status'], 'muted'), cause['status'])}"
            "</td></tr>"
        )

    used = any(cause.get("step_model") for cause in causes.values())
    head = (
        "<tr><th>Cause</th><th>Group</th><th>Share of failures</th><th>Group score, first → last</th>"
        "<th>Gain over mining seeds</th>"
        + ("<th>Step-model calls</th><th>Step-model tokens</th>" if used else "")
        + "<th>Status</th></tr>"
    )
    items = list(causes.items())
    rest = "".join(row(key, cause) for key, cause in items[TOP_CAUSES:])
    return (
        "<h2>What held it back</h2>"
        + (
            f"<p>Gap analysis found {_n(base['failed'])} failures among {_n(base['of'])} samples at the "
            f"start of {_e(base['round'])} ({_e(base['data_role'])} set). Groups can overlap. Outside all "
            "groups: "
            f"{_pct(record['unexplained_share'])}.</p>"
            if base
            else ""
        )
        + f"<div class=scroll><table>{head}{''.join(row(k, c) for k, c in items[:TOP_CAUSES])}</table></div>"
        + (
            f"<details><summary>{len(items) - TOP_CAUSES} more causes</summary><div class=scroll><table>"
            f"{head}"
            f"{rest}</table></div></details>"
            if rest
            else ""
        )
    )


def _sections(markdown: str, mark: str, *, before: bool) -> str:
    """The sections of ``report.md`` that the page does not draw itself, in its order: those ``before`` the
    section ``mark`` there, or those after it (all of them when it has no such section)."""
    shown, ahead = [], mark in [part.splitlines()[0][3:].strip() for part in _parts(markdown)]
    for part in _parts(markdown):
        title = part.splitlines()[0][3:].strip()
        ahead = ahead and title != mark
        if title not in OWN_SECTIONS and ahead == before:
            shown.append(_markdown(part))
    return "".join(shown)


def _parts(markdown: str) -> list[str]:
    """The ``## `` sections of a Markdown text."""
    return re.split(r"(?m)^(?=## )", markdown)[1:]


_ITEM = re.compile(r"^(- |\d+\. )")
_TABLE_RULE = re.compile(r"^\|(\s*:?-+:?\s*\|)+$")


def _markdown(text: str) -> str:
    """The Markdown of a section of ``report.md`` as HTML: headings, tables, lists and paragraphs, with bold,
    code and an italic line. Every text is escaped first."""
    out: list[str] = []
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        if not line.strip():
            index += 1
        elif line.startswith("#"):
            level = min(len(line) - len(line.lstrip("#")), 4)
            out.append(f"<h{level}>{_inline(line.lstrip('#').strip())}</h{level}>")
            index += 1
        elif line.startswith("|"):
            table = []
            while index < len(lines) and lines[index].startswith("|"):
                table.append(lines[index])
                index += 1
            out.append(_table(table))
        elif _ITEM.match(line):
            tag = "ul" if line.startswith("- ") else "ol"
            items: list[str] = []
            while index < len(lines) and (_ITEM.match(lines[index]) or lines[index].startswith("  ")):
                current = lines[index]
                if current.startswith("  ") and items:
                    items[-1] += "<br>" + _inline(current.strip())
                else:
                    items.append(_inline(_ITEM.sub("", current)))
                index += 1
            out.append(f"<{tag}>" + "".join(f"<li>{item}</li>" for item in items) + f"</{tag}>")
        else:
            words = []
            while index < len(lines) and lines[index].strip() and not lines[index].startswith(("#", "|")):
                words.append(lines[index].strip())
                index += 1
            out.append(f"<p>{_inline(' '.join(words))}</p>")
    return "".join(out)


def _table(lines: list[str]) -> str:
    rows = [
        [cell.strip().replace("\\|", "|") for cell in re.split(r"(?<!\\)\|", line.strip().strip("|"))]
        for line in lines
    ]
    has_head = len(lines) > 1 and _TABLE_RULE.match(lines[1].replace(" ", ""))
    head, body = (rows[0], rows[2:]) if has_head else ([], rows)
    shown = "".join(f"<th>{_inline(cell)}</th>" for cell in head)
    shown = f"<tr>{shown}</tr>" if shown else ""
    paint = _painter(head, body)
    shown += "".join(
        "<tr>" + "".join(f"<td{paint(row, index)}>{_inline(cell)}</td>" for index, cell in enumerate(row))
        + "</tr>"
        for row in body
    )
    kind = ""
    if head[:2] == ["Step", "Root cause addressed"]:
        kind = " class=steps"
    elif _is_causes(head):
        kind = " class=causes"
    return f"<div class=scroll><table{kind}>{shown}</table></div>"


_ROUND_HEAD = re.compile(r"R\d+( \(baseline\))?")
_RATE = re.compile(r"(\d+(?:\.\d+)?)%")
REVIEW_ROWS = ("review labels", "check visibility", "review")
NEXT_TONE = {
    "fixed": "good", "mine": "warn", "sdg": "pink", "none": "muted", **dict.fromkeys(REVIEW_ROWS, "info")
}


def _is_causes(head: list[str]) -> bool:
    """Whether a table is a root-cause report's: a column for each round and one for the next round."""
    return any(_ROUND_HEAD.fullmatch(cell) for cell in head) and "Next round" in head


def _painter(head: list[str], body: list[list[str]]):
    """How the cells of a root-cause report's table are painted, as a heat map reads: each rate of a round
    darker the higher it is (red; blue in a row that is not a model error), the next round in its colour and
    the change in bold. Nothing for any other table."""
    rounds = [index for index, cell in enumerate(head) if _ROUND_HEAD.fullmatch(cell)]
    if not _is_causes(head):
        return lambda row, index: ""
    action = head.index("Next round")
    change = next((index for index, cell in enumerate(head) if cell.startswith("Change vs baseline")), None)
    rates = [float(found[1]) for row in body for index in rounds if (found := _RATE.fullmatch(row[index]))]
    highest = max(rates, default=0.0) or 1.0

    def paint(row: list[str], index: int) -> str:
        if index == action:
            return f" class='next {NEXT_TONE.get(row[index], 'muted')}'"
        if index == change:
            return " class=change"
        found = _RATE.fullmatch(row[index]) if index in rounds else None
        if not found:
            return ""
        strength = 0.12 + 0.78 * float(found[1]) / highest
        hue = "26,95,180" if row[action] in REVIEW_ROWS else "198,40,40"
        ink = ";color:#fff" if strength > 0.5 else ""
        return f" class=heat style='background:rgba({hue},{strength:.2f}){ink}'"

    return paint


def _inline(text: str) -> str:
    """Bold, italic, code and a text that is all italic, in an escaped text."""
    shown = escape(text, quote=True)
    shown = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", shown)
    shown = re.sub(r"(?<![\w*])\*([^*\s][^*]*?)\*(?![\w*])", r"<i>\1</i>", shown)
    shown = re.sub(r"`([^`]+)`", r"<code>\1</code>", shown)
    return re.sub(r"^_(.+)_$", r"<i>\1</i>", shown)


def _cost(record: Mapping[str, Any]) -> str:
    cost, budget = record["cost"], record["constraints"]["budget"]
    usage = cost.get("planning_model")
    rows = [
        ("GPU-hours", f"{_f(budget['spent'])} of {_f(budget['limit'])} ({_f(budget['left'])} left)"),
        ("Hours since the plan started", _f(cost.get("wall_hours"))),
        ("Samples (rows) added to training", _n(cost.get("images_added"))),
        (
            "Planning model",
            f"{_n(usage['calls'])} calls, {_n(total_tokens(usage))} tokens"
            if usage
            else "not recorded",
        ),
    ]
    steps = cost.get("step_model")
    if steps:
        rows.append(
            (
                "Step models",
                f"{_n(steps['calls'])} calls, {_n(total_tokens(steps))} tokens",
            )
        )
    return (
        "<h2>Cost</h2><div class=scroll><table>"
        + "".join(f"<tr><th>{_e(name)}</th><td>{value}</td></tr>" for name, value in rows)
        + f"</table></div><p class=note>Tokens: {_e(_counted(record))}</p>"
    )


def _next(record: Mapping[str, Any]) -> str:
    actions = record["next_actions"]
    if not actions:
        return "<h2>Next steps</h2><p>Nothing for KHAI.</p>"
    return "<h2>Next steps</h2><ol>" + "".join(f"<li>{_action(one)}</li>" for one in actions) + "</ol>"


def _counted(record: Mapping[str, Any]) -> str:
    """Which model calls the tokens count."""
    usage = record["cost"].get("planning_model")
    return usage["counted"] if usage else "not recorded"


def _kept(one: Mapping[str, Any]) -> str:
    if one.get("failed"):
        return _badge("bad", "failed")
    if one.get("kept") is None:
        return "n/a"
    return _badge("good", "kept") if one["kept"] else _badge("muted", "not kept")


def _action(action: Mapping[str, Any]) -> str:
    return f"{_e(action['what'])} <span class=note>({_e(action['who'])})</span>"


def _list(title: str, items: Iterable[str]) -> str:
    return f"<h2>{_e(title)}</h2><ul>" + "".join(f"<li>{_e(item)}</li>" for item in items) + "</ul>"


def _tile(title: str, content: str) -> str:
    return f"<div class=tile><h3>{_e(title)}</h3>{content}</div>"


def _badge(tone: str, text: str) -> str:
    return f"<span class='badge {tone}'>{_e(text)}</span>"


def _e(value: Any) -> str:
    return escape("n/a" if value is None else str(value), quote=True)


def _f(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.3f}" if abs(value) < 100 else f"{value:,.0f}"
    return _n(value)


def _n(value: Any) -> str:
    return f"{value:,}" if isinstance(value, int) and not isinstance(value, bool) else _e(value)


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


__all__ = ["render"]
