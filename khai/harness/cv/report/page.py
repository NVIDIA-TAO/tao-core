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

from collections.abc import Iterable, Mapping
from html import escape
from typing import Any

from khai.harness.cv.report.record import (
    FIRST_SCREEN_ACTIONS,
    RECORD_FILE,
    STEP_MODELS_COUNTED,
    TOP_CAUSES,
    first_screen,
)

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
main{max-width:1040px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:24px;margin:0 0 4px}
h2{font-size:18px;margin:32px 0 8px;padding-top:8px;border-top:1px solid var(--line)}
.sub{color:var(--muted);font-size:13px;margin-bottom:16px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px}
.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}
.tile{overflow-wrap:anywhere}
.outside td{color:var(--muted)}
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


def render(record: Mapping[str, Any]) -> str:
    """The page of ``record`` (a ``record.build`` record)."""
    header, texts = record["header"], first_screen(record)
    body = [
        f"<h1>{_e(texts['title'])}</h1>",
        f"<div class=sub>Record {_e(header['record_state'])}, {_e(header['generated_at'])} · status "
        f"{_e(header['status'])} · every number below is printed from {_e(RECORD_FILE)}</div>",
        _first_screen(record, texts),
        _chart(record),
        _by_round(record),
        _causes(record),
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
        f"{_n(usage['input_tokens'] + usage['output_tokens'])} planning-model tokens in "
        f"{_n(usage['calls'])} calls"
        if usage
        else "planning-model tokens not recorded"
    )
    steps = cost.get("step_model")
    by_steps = (
        f"<div class=note>{_n(steps['input_tokens'] + steps['output_tokens'])} step-model tokens in "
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
    """The KPI of each round beside what the round cost."""
    iterations = record["iterations"]
    if not iterations:
        return ""
    metric = record["header"]["headline"]["metric"]
    outside = record["cost"].get("planning_model_outside_rounds")
    rows = "".join(
        f"<tr><td>{_e(key)}</td><td>{_e(one.get('gear'))}</td>"
        f"<td>{_f(one['tuning'][0])} → {_f(one['tuning'][1])}</td><td>{_change(one.get('change'))}</td>"
        f"{_cells(one['gpu_hours'], one.get('wall_hours'))}"
        f"{_usage_cells(one.get('planning_model'))}{_usage_cells(one.get('step_model'))}"
        f"<td>{_kept(one)}</td></tr>"
        for key, one in iterations.items()
    )
    if outside:
        rows = _outside("before the rounds", outside["before"]) + rows
        if any(outside["between"].values()):
            rows += _outside("between rounds", outside["between"])
        if outside["after"] is not None:
            rows += _outside("after the rounds", outside["after"])
    return (
        "<h2>KPI and cost by round</h2><div class=scroll><table><tr><th>Round</th><th>Gear</th>"
        f"<th>Tuning {_e(metric)}, before → after</th><th>Change ± 95%</th><th>GPU-hours</th><th>Hours</th>"
        "<th>Planning-model calls</th><th>Planning-model tokens, in / out</th><th>Step-model calls</th>"
        "<th>Step-model tokens, in / out</th><th>Kept</th></tr>"
        f"{rows}</table></div>"
        f"<p class=note>Planning model: {_e(_counted(record))}. Step models: {_e(STEP_MODELS_COUNTED)}.</p>"
    )


def _outside(name: str, usage: Mapping[str, Any]) -> str:
    """A row of the planning model's calls outside the rounds."""
    return f"<tr class=outside><td colspan=6>{_e(name)}</td>{_usage_cells(usage)}<td colspan=3></td></tr>"


def _usage_cells(usage: Mapping[str, Any] | None) -> str:
    """The calls and the tokens (input / output) of a usage, as two cells; n/a when it was not counted."""
    if not usage:
        return "<td class=n>n/a</td><td class=n>n/a</td>"
    return (
        f"<td class=n>{_n(usage['calls'])}</td>"
        f"<td class=n>{_n(usage['input_tokens'])} / {_n(usage['output_tokens'])}</td>"
    )


def _causes(record: Mapping[str, Any]) -> str:
    base, causes = record["failure_base"], record["root_causes"]
    if not causes:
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
            + (_usage_cells(cause.get("step_model")) if used else "")
            + f"<td>{_badge(STATUS_TONE.get(cause['status'], 'muted'), cause['status'])}"
            "</td></tr>"
        )

    used = any(cause.get("step_model") for cause in causes.values())
    head = (
        "<tr><th>Cause</th><th>Group</th><th>Share of failures</th><th>Group score, first → last</th>"
        + ("<th>Step-model calls</th><th>Step-model tokens, in / out</th>" if used else "")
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


def _cost(record: Mapping[str, Any]) -> str:
    cost, budget = record["cost"], record["constraints"]["budget"]
    usage = cost.get("planning_model")
    rows = [
        ("GPU-hours", f"{_f(budget['spent'])} of {_f(budget['limit'])} ({_f(budget['left'])} left)"),
        ("Hours since the plan started", _f(cost.get("wall_hours"))),
        ("Samples (rows) added to training", _n(cost.get("images_added"))),
        (
            "Planning model",
            f"{_n(usage['calls'])} calls, {_n(usage['input_tokens'])} input and {_n(usage['output_tokens'])} "
            "output tokens"
            if usage
            else "not recorded",
        ),
    ]
    steps = cost.get("step_model")
    if steps:
        rows.append(
            (
                "Step models",
                f"{_n(steps['calls'])} calls, {_n(steps['input_tokens'])} input and "
                f"{_n(steps['output_tokens'])} output tokens",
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


def _cells(*values: Any) -> str:
    return "".join(f"<td class=n>{_f(value)}</td>" for value in values)


def _change(change: Mapping[str, Any] | None) -> str:
    if not change or change.get("change") is None:
        return "n/a"
    return f"{change['change']:+.3f}" + (f" ± {_f(change['ci95'])}" if change.get("ci95") is not None else "")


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
