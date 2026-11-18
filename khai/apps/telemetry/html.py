# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline, escaped HTML presentation of a captured telemetry selection."""

from html import escape
import json
from typing import Any, Iterable, TextIO

from khai.apps.telemetry.snapshot import ReportSnapshot

PREVIEW_LIMIT = 50
_STYLE = """
:root{--bg:#fafafa;--paper:#fff;--ink:#202321;--muted:#666d68;--line:#e0e4df;
--green:#507c09;--accent:#76b900;--amber:#956100}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
header{background:var(--paper);border-bottom:1px solid var(--line)}
.wrap{max-width:1120px;margin:auto;padding:24px 28px}h1{font-size:26px;line-height:1.25;margin:8px 0 12px;
font-weight:650;letter-spacing:-.6px}h2{font-size:18px;margin:0 0 6px}h3{font-size:15px;margin:24px 0 8px}
p{margin:6px 0 14px}.eyebrow{font:12px/1.5 ui-monospace,SFMono-Regular,monospace;color:var(--muted)}
.brand{color:var(--green);font-weight:700}.tag{border:1px solid var(--line);border-radius:4px;padding:2px 6px}
a{color:var(--green);text-decoration:none}a:hover{text-decoration:underline}nav{display:flex;flex-wrap:wrap;
gap:8px 24px;font-size:13px;margin-top:16px}.cards{display:grid;grid-template-columns:repeat(4,1fr);
border:1px solid var(--line);border-radius:6px;background:var(--paper);overflow:hidden;margin-bottom:16px}
.card{padding:18px 20px;border-right:1px solid var(--line)}.card:last-child{border:0}
.card .value{font-size:29px;line-height:1.3;font-weight:650;margin:6px 0;overflow-wrap:anywhere}
.muted,.label{color:var(--muted)}.label{font-size:12px}.small{font-size:12px}.panel,details{background:var(--paper);
border:1px solid var(--line);border-radius:6px;overflow:hidden}.facts{margin:0}.facts>div{display:grid;
grid-template-columns:160px minmax(0,1fr);gap:16px;padding:10px 16px;border-top:1px solid var(--line)}
.facts>div:first-child{border:0}dt{color:var(--muted)}dd{margin:0;overflow-wrap:anywhere}
.notice{border-left:3px solid var(--amber);padding:12px 16px;margin:16px 0;background:var(--paper)}
section{margin:30px 0;scroll-margin-top:20px}.table-wrap{overflow-x:auto;border:1px solid var(--line);
border-radius:6px;background:var(--paper)}table{border-collapse:collapse;width:100%;text-align:left}
th,td{padding:10px 14px;border-bottom:1px solid var(--line);vertical-align:top;overflow-wrap:anywhere}
th{color:var(--muted);font-size:12px;font-weight:500}tbody tr:last-child td{border:0}
code{font:12px/1.5 ui-monospace,SFMono-Regular,monospace;overflow-wrap:anywhere}.status{font-size:12px;
font-weight:600}.error{color:#a3372b}.success{color:var(--green)}.unknown{color:var(--amber)}
summary{cursor:pointer;padding:12px 16px;font-weight:600}details{margin:10px 0}details>div{padding:0 16px 16px}
details .table-wrap{margin-top:12px}pre{white-space:pre-wrap;overflow-wrap:anywhere;word-break:break-word;
background:var(--bg);padding:14px;max-height:420px;overflow:auto;font:12px/1.5 ui-monospace,monospace}
.empty{padding:18px;color:var(--muted);background:var(--paper);border:1px dashed var(--line);border-radius:6px}
.preview{font-size:12px;color:var(--muted);margin:8px 0}.columns{display:grid;grid-template-columns:1fr 1fr;
gap:18px}.resource-title{font-weight:600}.resource-meta{margin:0 0 12px;color:var(--muted);font-size:12px}
footer{border-top:1px solid var(--line);color:var(--muted);font-size:12px;padding-top:20px;margin-top:32px}
@media(max-width:720px){.wrap{padding:20px 16px}.cards{grid-template-columns:1fr 1fr}.card{border-bottom:1px solid var(--line)}
.card .value{font-size:23px}.card:nth-child(2){border-right:0}.columns{grid-template-columns:1fr}.facts>div{grid-template-columns:1fr;gap:2px}
h1{font-size:23px}th,td{padding:9px 10px;min-width:90px}}
@media print{body{background:white}.wrap{max-width:none}nav,.download{display:none}
.cards,.panel,tr{break-inside:avoid}details{break-inside:avoid}.table-wrap{overflow:visible}}
"""


def _text(value: Any) -> str:
    return escape("Unavailable" if value is None else str(value), quote=True)


def _number(value: Any, unit: str = "") -> str:
    if type(value) not in (int, float):
        return "Unavailable"
    formatted = f"{value:,}" if isinstance(value, int) else f"{value:,.2f}".rstrip("0").rstrip(".")
    return _text(formatted + unit)


def _bytes(value: Any) -> str:
    if type(value) not in (int, float):
        return "Unavailable"
    return _number(value / (1024**3), " GiB")


def _duration(value: Any, *, milliseconds: bool = False) -> str:
    return _number(value / 1000 if milliseconds and type(value) in (int, float) else value, " s")


def _code(value: Any) -> str:
    return "<code>" + _text(value) + "</code>"


def _status(value: Any) -> str:
    color = {
        "success": "success",
        "succeeded": "success",
        "error": "error",
        "failure": "error",
        "failed": "error",
        "rejected": "error",
        "unknown": "unknown",
        "partial": "unknown",
    }.get(value, "")
    return f'<span class="status {color}">{_text(value)}</span>'


def _table(headers: tuple[str, ...], rows: Iterable[tuple[str, ...]]) -> str:
    body = "".join("<tr>" + "".join("<td>" + value + "</td>" for value in row) + "</tr>" for row in rows)
    if not body:
        return '<p class="empty">No matching observations in this selection.</p>'
    return (
        '<div class="table-wrap"><table><thead><tr>'
        + "".join('<th scope="col">' + _text(h) + "</th>" for h in headers)
        + "</tr></thead><tbody>"
        + body
        + "</tbody></table></div>"
    )


def _preview_note() -> str:
    return (
        f'<p class="preview">Up to {PREVIEW_LIMIT} rows shown, newest observations first. '
        "The JSON export retains every selected record.</p>"
    )


def _events(snapshot: ReportSnapshot, *names: str) -> list[dict[str, Any]]:
    return [
        record["event"] for record in snapshot.records(event_names=names, limit=PREVIEW_LIMIT, newest=True)
    ]


def _identity(event: dict[str, Any], *fields: str) -> str:
    pairs = [
        (name.removesuffix("_id").replace("_", " "), event.get(name)) for name in fields if event.get(name)
    ]
    return "<br>".join(_text(label) + ": " + _code(value) for label, value in pairs) or "Unavailable"


def _known(total: Any, subtotal: Any, missing: int) -> str:
    if total is not None:
        return _number(total)
    return (
        'Unavailable <span class="muted small">('
        + _number(subtotal)
        + " known; "
        + _number(missing)
        + " missing)</span>"
    )


def write_html(snapshot: ReportSnapshot, handle: TextIO, *, json_link: bool = False) -> None:
    """Render a bounded preview, with no executable event content or external assets."""
    meta, summary = snapshot.metadata, snapshot.summary
    turns, llm, execution = summary["turns"], summary["llm"], summary["execution"]
    write = handle.write
    write(
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
        "style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'\">"
        "<title>KHAI telemetry report</title><style>" + _STYLE + "</style></head><body>"
    )
    write(
        '<header><div class="wrap"><div class="eyebrow"><span class="brand">KHAI</span> · telemetry report '
        '<span class="tag">snapshot ' + _text(meta["highwater"]) + "</span></div>"
        '<h1>Execution and agent activity</h1><p class="muted">Measured observations from the selected telemetry history.</p>'
    )
    write('<div class="eyebrow">Exported ' + _text(meta["generated_at"]) + "</div>")
    write(
        '<nav aria-label="Report sections"><a href="#overview">Overview</a><a href="#agents">Agents &amp; models</a>'
        '<a href="#execution">Execution</a><a href="#quality">DEFT measurements</a>'
        '<a href="#resources">Resources</a><a href="#diagnostics">Diagnostics</a><a href="#records">Records</a></nav>'
    )
    write('</div></header><main class="wrap"><section id="overview"><div class="cards">')
    cards = (
        ("Recorded events", _number(summary["event_count"]), "Selected records, not tasks"),
        ("Completed turn observations", _number(turns["count"]), "Includes failed or cancelled turns"),
        ("Model calls", _number(llm["call_count"]), "Provider calls, including compaction"),
        (
            "GPU Job elapsed time",
            _duration(execution["gpu_execution_seconds"]),
            "Latest Project counters; independent of GPU count",
        ),
    )
    for title, value, note in cards:
        write(
            '<div class="card"><div class="label">'
            + _text(title)
            + '</div><div class="value">'
            + value
            + '</div><div class="small muted">'
            + _text(note)
            + "</div></div>"
        )
    write('</div><dl class="panel facts">')
    selected = meta["selection"]
    observed = summary["observed_range"]
    facts = (
        (
            "Date selection",
            _text(selected.get("start") or "Any start")
            + " → "
            + _text(selected.get("end") or "Any end")
            + " · "
            + _text(selected.get("timezone", "UTC")),
        ),
        (
            "Metadata filters",
            _code(json.dumps(selected.get("filters", {}), ensure_ascii=False, sort_keys=True)),
        ),
        ("Observed timestamps", _text(observed["start"]) + " → " + _text(observed["end"]) + " (UTC)"),
        (
            "Execution identities",
            _number(execution["project_count"])
            + " Projects · "
            + _number(execution["job_count"])
            + " Jobs with snapshots",
        ),
        (
            "Error observations",
            _number(summary["errors"]["count"])
            + " errors/failures · "
            + _number(summary["errors"]["unknown_count"])
            + " unknown outcomes",
        ),
    )
    for label, value in facts:
        write("<div><dt>" + _text(label) + "</dt><dd>" + value + "</dd></div>")
    write(
        "<div><dt>Execution accounting</dt><dd>"
        + _number(execution["accounting_uncertain_projects"])
        + " uncertain Projects · "
        + _number(execution["projects_missing_execution_seconds"])
        + " without elapsed counters</dd></div>"
    )
    write(
        '</dl><p class="notice"><strong>Coverage:</strong> this is a filtered telemetry snapshot, not a complete execution verdict. '
        "Filters, collection gaps or explicit deletions can omit lifecycle events. Unavailable values are not zero. "
        "Operation success does not establish model quality. Event timestamps are UTC.</p>"
    )
    if json_link:
        write(
            '<p class="download"><a href="report.json" download="report.json">Download full JSON record</a> · Same selection and snapshot as this report.</p>'
        )
    else:
        write(
            '<p class="small muted">Use <code>--format report</code> to save this HTML together with the complete JSON record.</p>'
        )
    write(
        '</section><section id="agents"><h2>Agents and model usage</h2><p class="muted">Overall tokens use provider calls only; turn totals below are not added again.</p>'
    )
    write(
        _table(
            ("Provider-call metric", "Observed value"),
            (
                (
                    "Input tokens",
                    _known(llm["input_tokens"], llm["known_input_tokens"], llm["calls_missing_input_tokens"]),
                ),
                (
                    "Output tokens",
                    _known(
                        llm["output_tokens"], llm["known_output_tokens"], llm["calls_missing_output_tokens"]
                    ),
                ),
                (
                    "Missing input / output usage",
                    _number(llm["calls_missing_input_tokens"])
                    + " / "
                    + _number(llm["calls_missing_output_tokens"]),
                ),
            ),
        )
    )
    write("<h3>Chat turns</h3>")
    write(
        _table(
            ("Identity", "Outcome", "Duration", "Input / output tokens"),
            (
                (
                    _identity(e, "session_id", "request_id", "agent_id"),
                    _status(e.get("outcome")),
                    _duration(e.get("measurements", {}).get("duration_ms"), milliseconds=True),
                    _number(e.get("measurements", {}).get("input_tokens"))
                    + " / "
                    + _number(e.get("measurements", {}).get("output_tokens")),
                )
                for e in _events(snapshot, "turn.completed")
            ),
        )
    )
    write(_preview_note() + "<details><summary>Model and tool calls</summary><div>")
    write(
        _table(
            ("Event / time", "Model / tool / agent", "Outcome", "Duration", "Input / output tokens"),
            (
                (
                    _code(e.get("event_name"))
                    + '<br><span class="small muted">'
                    + _text(e.get("occurred_at"))
                    + "</span>",
                    _code(
                        e.get("attributes", {}).get("model")
                        or e.get("attributes", {}).get("tool_name")
                        or e.get("agent_id")
                    ),
                    _status(e.get("outcome")),
                    _duration(e.get("measurements", {}).get("duration_ms"), milliseconds=True),
                    _number(e.get("measurements", {}).get("input_tokens"))
                    + " / "
                    + _number(e.get("measurements", {}).get("output_tokens")),
                )
                for e in _events(
                    snapshot,
                    "llm.call",
                    "tool.call",
                )
            ),
        )
    )
    write(_preview_note() + "</div></details><details><summary>Context and compaction</summary><div>")
    write(
        _table(
            ("Event / invocation", "Outcome", "Recorded measurements"),
            (
                (
                    _code(e.get("event_name")) + "<br>" + _identity(e, "invocation_id"),
                    _status(e.get("outcome")),
                    _code(json.dumps(e.get("measurements", {}), ensure_ascii=False, sort_keys=True)),
                )
                for e in _events(
                    snapshot,
                    "context.built",
                    "context.prepared",
                    "context.compaction",
                    "context.summary_committed",
                )
            ),
        )
    )
    write(
        _preview_note()
        + '</div></details></section><section id="execution"><h2>Execution state observed</h2>'
        '<p class="muted">Latest version in this selection per scoped target and execution identity. '
        "Cumulative counters are not added across snapshots or interpreted as time spent within the selected date range.</p>"
    )
    write(
        "<h3>Projects</h3>"
        + _table(
            ("Identity", "State", "GPU Job elapsed", "Stop / error", "Accounting"),
            (
                (
                    _identity(e, "plan_id", "project_id")
                    + "<br>target: "
                    + _code(e.get("attributes", {}).get("target_id")),
                    _status(e.get("attributes", {}).get("state") or e.get("outcome")),
                    _duration(e.get("measurements", {}).get("gpu_execution_seconds")),
                    _text(
                        e.get("attributes", {}).get("stop_reason")
                        or e.get("attributes", {}).get("error_code")
                    ),
                    "Uncertain"
                    if e.get("attributes", {}).get("accounting_uncertain")
                    else "Observed counter",
                )
                for r in snapshot.latest_records("compute.project.snapshot", limit=PREVIEW_LIMIT)
                for e in (r["event"],)
            ),
        )
    )
    write(_preview_note() + "<details><summary>Jobs and worker allocation</summary><div>")
    write(
        _table(
            ("Identity", "State", "Exit code", "Error"),
            (
                (
                    _identity(e, "plan_id", "project_id", "run_id", "job_id")
                    + "<br>target: "
                    + _code(e.get("attributes", {}).get("target_id")),
                    _status(e.get("attributes", {}).get("state") or e.get("outcome")),
                    _number(e.get("measurements", {}).get("exit_code")),
                    _text(e.get("attributes", {}).get("error_code")),
                )
                for r in snapshot.latest_records("compute.job.snapshot", limit=PREVIEW_LIMIT)
                for e in (r["event"],)
            ),
        )
    )
    write(_preview_note() + "<h3>Declared allocation</h3>")
    write(
        _table(
            ("Project", "GPU count", "Budget", "Image digest"),
            (
                (
                    _identity(e, "plan_id", "project_id"),
                    _number(e.get("measurements", {}).get("requested_gpu_count")),
                    _duration(e.get("measurements", {}).get("execution_budget_seconds")),
                    _code(e.get("attributes", {}).get("image_digest")),
                )
                for e in _events(snapshot, "compute.project.profile")
            ),
        )
    )
    write(
        _preview_note() + '</div></details></section><section id="quality"><h2>DEFT measurements</h2>'
        '<p class="muted">Values and targets recorded by execution evidence. Baselines remain separate observations. '
        "No improvement, target-met verdict or statistical significance is inferred without a comparable evaluation.</p>"
    )
    write(
        _table(
            ("Plan / stage", "Metric", "Value", "Target", "Observation"),
            (
                (
                    _identity(e, "plan_id")
                    + "<br>gear: "
                    + _text(e.get("attributes", {}).get("gear"))
                    + " · attempt "
                    + _text(e.get("attributes", {}).get("attempt"))
                    + "<br>step: "
                    + _code(e.get("attributes", {}).get("step_id")),
                    _text(e.get("attributes", {}).get("metric_name")),
                    _number(e.get("measurements", {}).get("value")),
                    _number(e.get("measurements", {}).get("target")),
                    _code(e.get("event_name")),
                )
                for e in _events(snapshot, "deft.metric", "deft.baseline_metric")
            ),
        )
    )
    write(
        _preview_note() + '</section><section id="resources"><h2>Worker resources</h2>'
        '<p class="muted">One summary per worker activity window. Windows may cover overlapping Projects. '
        "Host CPU/RAM, visible GPUs and filesystem usage include other processes. Medians are not averaged across windows.</p>"
    )
    resources = _events(snapshot, "resource.summary")
    if not resources:
        write(
            '<p class="empty">No worker resource summaries in this selection. Active windows emit after their last Project ends.</p>'
        )
    for e in resources:
        _resource(write, e)
    write(
        _preview_note()
        + '</section><section id="diagnostics"><h2>Coverage and diagnostics</h2><div class="columns">'
    )
    for title, groups in (
        ("Categories", summary["category_counts"]),
        ("Outcomes", summary["outcome_counts"]),
    ):
        write(
            "<div><h3>"
            + title
            + "</h3>"
            + _table(("Label", "Events"), ((_text(g["name"]), _number(g["count"])) for g in groups))
            + "</div>"
        )
    write("</div>")
    if summary["groups_truncated"]:
        write(
            '<p class="notice">Group tables are limited to '
            + _number(summary["group_limit"])
            + " labels. JSON records remain complete.</p>"
        )
    write(
        '</section><section id="records"><h2>Event evidence</h2>'
        '<p class="muted">Expandable records retain correlation IDs, diagnostic labels and measurements. '
        "Prompts, document bodies and artifact contents are not part of telemetry.</p>"
    )
    for record in snapshot.records(limit=PREVIEW_LIMIT, newest=True):
        e = record["event"]
        write(
            "<details><summary>"
            + _text(e.get("event_name"))
            + " · "
            + _text(e.get("occurred_at"))
            + "</summary><div><pre>"
            + _text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False))
            + "</pre></div></details>"
        )
    if not summary["event_count"]:
        write('<p class="empty">No events match the selection.</p>')
    write(
        _preview_note() + "<details><summary>Export metadata and aggregation rules</summary><div><p>"
        "The high-water mark excludes later arrivals, but does not lock against explicit deletion. "
        "Token totals cover selected llm.call records only; missing usage remains unavailable. "
        "Project time is the latest recorded cumulative elapsed GPU Job time, independent of GPU count. "
        "Collection completeness is not established by an export.</p><pre>"
        + _text(json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False))
        + "</pre></div></details></section>"
        "<footer>KHAI · Offline telemetry report · No external assets or scripts · Report schema 1</footer></main></body></html>"
    )


def _resource(write: Any, event: dict[str, Any]) -> None:
    attributes, metrics = event.get("attributes", {}), event.get("measurements", {})
    write(
        "<details><summary>"
        + _text(event.get("source_id"))
        + " · "
        + _text(attributes.get("window_started_at"))
        + " → "
        + _text(attributes.get("window_ended_at"))
        + " · "
        + _status(event.get("outcome"))
        + "</summary><div>"
    )
    write(
        '<p class="resource-meta">Window '
        + _code(attributes.get("window_id"))
        + " · "
        + _number(metrics.get("sample_count"))
        + " samples · "
        + _number(metrics.get("project_count"))
        + " Projects</p>"
    )
    rows = (
        (
            "CPU peak / P50",
            _number(metrics.get("cpu_utilization_peak_percent"), "%")
            + " / "
            + _number(metrics.get("cpu_utilization_p50_percent"), "%"),
        ),
        ("Minimum available RAM", _bytes(metrics.get("system_ram_available_min_bytes"))),
        (
            "GPU utilization peak / P50",
            _number(metrics.get("gpu_utilization_peak_percent"), "%")
            + " / "
            + _number(metrics.get("gpu_utilization_p50_percent"), "%"),
        ),
        (
            "GPU VRAM idle / peak / increase",
            " / ".join(
                _bytes(metrics.get(key))
                for key in ("gpu_vram_idle_bytes", "gpu_vram_peak_bytes", "gpu_vram_peak_delta_bytes")
            ),
        ),
        (
            "Filesystem used before / after",
            _bytes(metrics.get("disk_used_before_bytes"))
            + " / "
            + _bytes(metrics.get("disk_used_after_bytes")),
        ),
        ("Filesystem used change", _bytes(metrics.get("disk_used_change_bytes"))),
        (
            "Failed samples / observation gaps",
            _number(metrics.get("failed_sample_count"))
            + " / "
            + _number(metrics.get("monitoring_gap_count")),
        ),
        ("Unavailable reason", _text(attributes.get("unavailable_reason"))),
    )
    write(_table(("Measurement", "Observed value"), rows) + "</div></details>")
