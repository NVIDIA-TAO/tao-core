#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Show or export the model calls NeMo Relay recorded in an ATOF events file.

  relay_calls.py EVENTS                       one line per call
  relay_calls.py EVENTS --sessions            one line per session
  relay_calls.py EVENTS --turns               one line per KHAI chat turn
  relay_calls.py EVENTS --session ID          every call of a KHAI session, request and response
  relay_calls.py EVENTS --turn ID             every call of a KHAI chat turn
  relay_calls.py EVENTS --last                the most recent turn
  relay_calls.py EVENTS --full                every call
  narrow with --tail N (the last N turns), --last-minutes N (calls started in the last N minutes),
  --from TIME and --to TIME (local, "HH:MM" or "YYYY-MM-DD HH:MM"); add --table for one line per
  chosen call, --raw for the JSON as recorded, --all-messages for whole requests, --export [FOLDER]
  to write README.md and one request/response JSON pair per call.

Each request repeats the conversation so far, so a call shows only the messages that differ from
the same agent's previous call in the session; --all-messages shows them all. The file is read
line by line and only the chosen calls are loaded whole, so a long session's file stays cheap.
Any part of an id matches. Turn, agent and KHAI session come from the scopes KHAI records around the
call (KHAI_NEMO_RELAY=true), or, for a Relay gateway you run yourself, from the x-khai-* and
x-nemo-relay-session-id headers KHAI sends with KHAI_LLM_TRACE_HEADERS=true.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

ISOLATED = "gateway-isolated-"
BUSY = 200  # a listing longer than this ends with a hint to narrow it


def epoch(timestamp: str | None) -> float | None:
    return datetime.fromisoformat(timestamp.replace("Z", "+00:00")).timestamp() if timestamp else None


def local_time(timestamp: str | None) -> str:
    if not timestamp:
        return "?"
    when = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    return when.astimezone().strftime("%Y-%m-%d %H:%M:%S")


def one_line(value, width: int = 200) -> str:
    return str(value or "").replace("\n", " ")[:width]


def text(content) -> str:
    """A message's content as plain text; image parts become [image]."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if not isinstance(part, dict):
                parts.append(str(part))
            elif "image" in str(part.get("type", "")):
                parts.append("[image]")
            else:
                parts.append(str(part.get("text") or part.get("content") or json.dumps(part)))
        return "\n".join(parts)
    return json.dumps(content, ensure_ascii=False)


def messages_of(start: dict) -> list:
    return ((start.get("category_profile") or {}).get("annotated_request") or {}).get("messages") or []


def response_of(end: dict) -> dict:
    return (end.get("category_profile") or {}).get("annotated_response") or {}


def enclosing(scopes: dict[str, tuple], uuid: str | None, key: str) -> str:
    """``key`` from the nearest scope around a call whose metadata has it; "-" when none does."""
    while uuid in scopes:
        uuid, metadata = scopes[uuid]
        if metadata.get(key):
            return str(metadata[key])
    return "-"


def index_calls(path: Path) -> list[dict]:
    """One small record per finished LLM call, in start order, with the byte offsets of its events.

    Payloads are dropped as each line is read; ``load`` reads a chosen call's events again.
    """
    pending: dict[str, dict] = {}
    scopes: dict[str, tuple] = {}  # agent and tool scopes: their parent and metadata
    calls = []
    with path.open("rb") as handle:
        offset = 0
        for line in handle:
            here, offset = offset, offset + len(line)
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("category") != "llm":
                if event.get("scope_category") == "start":
                    scopes[event["uuid"]] = (event.get("parent_uuid"), event.get("metadata") or {})
                continue
            if event.get("scope_category") == "start":
                headers = (event.get("data") or {}).get("headers") or {}
                parent = event.get("parent_uuid")
                asked = [m for m in messages_of(event) if m.get("role") == "user"]
                pending[event["uuid"]] = {
                    "uuid": event["uuid"],
                    "start_offset": here,
                    "time": local_time(event.get("timestamp")),
                    "epoch": epoch(event.get("timestamp")),
                    "headers": headers,
                    "turn": headers.get("x-khai-turn-id") or enclosing(scopes, parent, "turn_id"),
                    "agent": headers.get("x-khai-agent") or enclosing(scopes, parent, "agent_kind"),
                    "asked": one_line(text(asked[-1].get("content"))) if asked else "",
                }
            elif event.get("uuid") in pending:
                call = pending.pop(event["uuid"])
                response = response_of(event)
                call.update({
                    "end_offset": here,
                    "session": (event.get("metadata") or {}).get("session_id", "?"),
                    "name": event.get("name"),
                    "model": (event.get("category_profile") or {}).get("model_name"),
                    "status": (event.get("metadata") or {}).get("otel.status_code"),
                    "usage": response.get("usage") or {},
                    "reply": one_line(response.get("message")),
                })
                calls.append(call)
    calls.sort(key=lambda c: c["start_offset"])
    last: dict[tuple, dict] = {}
    for call in calls:
        key = (call["session"], call["agent"])
        call["previous"] = last.get(key)
        last[key] = call
    return calls


def load(handle, call: dict) -> tuple[dict, dict]:
    """The call's start and end events, read again from their offsets."""
    events = []
    for offset in (call["start_offset"], call["end_offset"]):
        handle.seek(offset)
        events.append(json.loads(handle.readline()))
    return events[0], events[1]


def short(session: str) -> str:
    """The first 8 characters of a session id; i: marks Relay's own session for a call without one."""
    return "i:" + session[len(ISOLATED):][:8] if session.startswith(ISOLATED) else session[:8]


def tokens(call: dict) -> str:
    return f"{call['usage'].get('prompt_tokens', '?')} -> {call['usage'].get('completion_tokens', '?')}"


def turn_key(call: dict):
    """A KHAI turn; a call without a turn id is a turn of its own."""
    return (call["session"], call["turn"]) if call["turn"] != "-" else call["uuid"]


def select(calls: list[dict], turn: str | None, session: str | None) -> list[dict]:
    return [
        c for c in calls
        if (not turn or turn in c["turn"]) and (not session or session in c["session"])
    ]


def within(calls: list[dict], since: str | None, until: str | None) -> list[dict]:
    """Calls that started in [since, until]; a bare "HH:MM" compares the time of day only."""
    def stamp(call, bound):
        return call["time"][11:11 + len(bound)] if len(bound) <= 8 else call["time"][:len(bound)]
    return [
        c for c in calls
        if (not since or stamp(c, since) >= since) and (not until or stamp(c, until) <= until)
    ]


def last_minutes(calls: list[dict], minutes: float, now: float | None = None) -> list[dict]:
    """Calls that started in the last ``minutes`` before ``now`` (default: the current time)."""
    cutoff = (datetime.now().timestamp() if now is None else now) - minutes * 60
    return [c for c in calls if c["epoch"] is not None and c["epoch"] >= cutoff]


def last_turns(calls: list[dict], count: int) -> list[dict]:
    keep = set(list(dict.fromkeys(turn_key(c) for c in calls))[-count:])
    return [c for c in calls if turn_key(c) in keep]


class History:
    """Each (session, agent)'s previous request messages, to show only what a call changes."""

    def __init__(self, handle):
        self.handle = handle
        self.last: dict[tuple, tuple[str, list]] = {}

    def previous(self, call: dict) -> list | None:
        before = call["previous"]
        if before is None:
            return None
        cached = self.last.get((call["session"], call["agent"]))
        if cached and cached[0] == before["uuid"]:
            return cached[1]
        return messages_of(load(self.handle, before)[0])

    def remember(self, call: dict, messages: list) -> None:
        self.last[(call["session"], call["agent"])] = (call["uuid"], messages)


def changed(messages: list, previous: list | None) -> tuple[list, str | None]:
    """The messages that differ from the previous call's at the same position, and a note."""
    if previous is None:
        return messages, None
    shown = [m for i, m in enumerate(messages) if i >= len(previous) or m != previous[i]]
    hidden = len(messages) - len(shown)
    if hidden:
        unchanged = f"{hidden} of {len(messages)} messages, unchanged since this agent's previous call"
        return shown, f"({unchanged}, not shown)"
    return shown, "(nothing matches this agent's previous call, e.g. after compaction: every message shown)"


def tools_offered(start: dict) -> list[str]:
    tools = ((start.get("data") or {}).get("content") or {}).get("tools") or []
    return [str(t.get("name") or (t.get("function") or {}).get("name")) for t in tools]


def tool_calls_made(end: dict):
    made = response_of(end).get("tool_calls")
    if made:
        return made
    choices = (end.get("data") or {}).get("choices") or [{}]
    return (choices[0].get("message") or {}).get("tool_calls")


def table(calls: list[dict], path: Path) -> str:
    lines = [f"{'time':19}  {'agent':12}  {'turn':8}  {'session':10}  {'tokens in->out':14}  reply"]
    for c in calls:
        lines.append(
            f"{c['time']:19}  {c['agent']:12}  {c['turn'][:8]:8}  {short(c['session']):10}  "
            f"{tokens(c):14}  {c['reply'][:50]}"
        )
    lines.append(f"\n{len(calls)} calls in {path}  (i: = no KHAI headers, Relay's own session)")
    if len(calls) > BUSY:
        lines.append("Long list: --sessions or --turns shows one line each, --tail N keeps the last N turns.")
    return "\n".join(lines)


def spent(calls: list[dict]) -> str:
    """The calls' input and output tokens, summed."""
    used = (sum(c["usage"].get("prompt_tokens") or 0 for c in calls),
            sum(c["usage"].get("completion_tokens") or 0 for c in calls))
    return f"{used[0]} -> {used[1]}"


def sessions_table(calls: list[dict], path: Path) -> str:
    """One line per session, in the order each started: when, how many turns and calls, which agents."""
    groups: dict = {}
    for call in calls:
        groups.setdefault(call["session"], []).append(call)
    lines = [f"{'started':19}  {'last':8}  {'session':10}  {'turns':>5}  {'calls':>5}  {'agents':16}  "
             f"{'tokens in->out':16}  first message"]
    for session, group in groups.items():
        agents = ",".join(dict.fromkeys(c["agent"] for c in group))
        turns = len(dict.fromkeys(turn_key(c) for c in group))
        lines.append(
            f"{group[0]['time']:19}  {group[-1]['time'][11:]:8}  {short(session):10}  {turns:>5}  "
            f"{len(group):>5}  {agents[:16]:16}  {spent(group):16}  {group[0]['asked'][:40]}"
        )
    count = f"{len(groups)} session" + ("" if len(groups) == 1 else "s")
    lines.append(f"\n{count}, {len(calls)} calls in {path}  (i: = no KHAI headers, Relay's own session)")
    lines.append("Pick one with --session ID (the 8 characters shown are enough).")
    return "\n".join(lines)


def turns_table(calls: list[dict], path: Path) -> str:
    groups: dict = {}
    for call in calls:
        groups.setdefault(turn_key(call), []).append(call)
    lines = [f"{'time':19}  {'turn':8}  {'session':10}  {'calls':>5}  {'agents':16}  "
             f"{'tokens in->out':16}  message"]
    for group in groups.values():
        first = group[0]
        agents = ",".join(dict.fromkeys(c["agent"] for c in group))
        lines.append(
            f"{first['time']:19}  {first['turn'][:8]:8}  {short(first['session']):10}  {len(group):>5}  "
            f"{agents[:16]:16}  {spent(group):16}  {first['asked'][:50]}"
        )
    lines.append(f"\n{len(groups)} turns, {len(calls)} calls in {path}")
    return "\n".join(lines)


def show(call: dict, start: dict, end: dict, raw: bool, previous: list | None) -> str:
    headers = call["headers"]
    lines = [
        "=" * 100,
        f"{call['time']}  {call['name']}  model={call['model']}  status={call['status']}",
        f"session={call['session']}  turn={call['turn']}  agent={call['agent']}  "
        f"purpose={headers.get('x-khai-purpose', '-')}  task={headers.get('x-khai-task', '-')}",
        f"usage={json.dumps(call['usage'])}",
    ]
    if raw:
        lines += [
            "", "--- REQUEST (as recorded) ---",
            json.dumps((start.get("data") or {}).get("content"), indent=2, ensure_ascii=False),
            "", "--- RESPONSE (as recorded) ---",
            json.dumps(end.get("data"), indent=2, ensure_ascii=False),
        ]
        return "\n".join(lines)
    shown, note = changed(messages_of(start), previous)
    lines += ["", "--- REQUEST ---"]
    if note:
        lines.append(note)
    for message in shown:
        lines += [f"[{message.get('role')}]", text(message.get("content"))]
        if message.get("tool_calls"):
            lines.append("tool_calls: " + json.dumps(message["tool_calls"], ensure_ascii=False))
        lines.append("")
    if tools_offered(start):
        lines += [f"(tools offered: {', '.join(tools_offered(start))})", ""]
    lines += ["--- RESPONSE ---", text(response_of(end).get("message"))]
    if tool_calls_made(end):
        lines.append("tool_calls: " + json.dumps(tool_calls_made(end), ensure_ascii=False))
    return "\n".join(lines + [""])


def messages_md(start: dict, end: dict, previous: list | None) -> list[str]:
    shown, note = changed(messages_of(start), previous)
    out = ["**Request**", ""] + ([note, ""] if note else [])
    for message in shown:
        out += [f"*{message.get('role')}*", "", "```text", text(message.get("content")), "```", ""]
        if message.get("tool_calls"):
            out += ["tool calls:", "", "```json",
                    json.dumps(message["tool_calls"], indent=2, ensure_ascii=False), "```", ""]
    if tools_offered(start):
        out += ["Tools offered: " + ", ".join(f"`{n}`" for n in tools_offered(start)), ""]
    out += ["**Response**", "", "```text", text(response_of(end).get("message")), "```", ""]
    if tool_calls_made(end):
        out += ["tool calls:", "", "```json",
                json.dumps(tool_calls_made(end), indent=2, ensure_ascii=False), "```", ""]
    return out


def write_private(target: Path, content: str) -> None:
    target.write_text(content)
    os.chmod(target, 0o600)


def export(calls: list[dict], folder: Path, label: str, source: Path, handle, everything: bool) -> Path:
    """Write README.md and calls/NN-*.request.json / .response.json, readable by the owner only.

    The JSON files hold whole requests; README.md shows each call's changed messages only,
    unless ``everything``.
    """
    (folder / "calls").mkdir(parents=True, exist_ok=True)
    os.chmod(folder, 0o700)
    os.chmod(folder / "calls", 0o700)
    total_in = sum(c["usage"].get("prompt_tokens") or 0 for c in calls)
    total_out = sum(c["usage"].get("completion_tokens") or 0 for c in calls)
    lines = [
        f"# NeMo Relay export: {label}", "",
        f"- Source: `{source}`",
        f"- Exported: {datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')}",
        f"- Calls: {len(calls)}; tokens in {total_in}, out {total_out}",
        "- The files hold prompts and responses: keep them inside the team.", "",
        "| # | time | agent | turn | session | model | status | tokens in -> out | reply | files |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    details: list[str] = []
    history = History(handle)
    for number, call in enumerate(calls, 1):
        start, end = load(handle, call)
        agent = call["agent"] if call["agent"] != "-" else "none"
        who = call["turn"][:8] if call["turn"] != "-" else short(call["session"]).replace(":", "")
        stem = f"{number:02d}-{call['time'][11:16].replace(':', '')}-{agent}-{who}"
        request_file, response_file = f"calls/{stem}.request.json", f"calls/{stem}.response.json"
        request_doc = {
            "time": start.get("timestamp"),
            "route": (start.get("metadata") or {}).get("gateway_path"),
            "session": call["session"], "turn": call["turn"], "headers": call["headers"],
            "body": (start.get("data") or {}).get("content"),
        }
        response_doc = {"time": end.get("timestamp"), "status": call["status"],
                        "usage": call["usage"], "body": end.get("data")}
        for name, doc in ((request_file, request_doc), (response_file, response_doc)):
            write_private(folder / name, json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
        cell = call["reply"][:60].replace("|", "\\|")
        lines.append(
            f"| {number} | {call['time']} | {call['agent']} | {call['turn'][:8]} | {short(call['session'])} "
            f"| {call['model']} | {call['status']} | {tokens(call)} | {cell} "
            f"| [request]({request_file}) · [response]({response_file}) |"
        )
        previous = None if everything else history.previous(call)
        details += [
            f"## {number}. {call['time']} · {call['name']} · {call['agent']}", "",
            f"- Session `{call['session']}`, turn `{call['turn']}`",
            f"- Purpose `{call['headers'].get('x-khai-purpose', '-')}`, "
            f"task `{call['headers'].get('x-khai-task', '-')}`, model `{call['model']}`",
            f"- Usage `{json.dumps(call['usage'])}`",
            f"- Files: [{request_file}]({request_file}), [{response_file}]({response_file})", "",
            *messages_md(start, end, previous),
        ]
        history.remember(call, messages_of(start))
    readme = folder / "README.md"
    write_private(readme, "\n".join(lines + ["", *details]) + "\n")
    return readme


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Show or export the model calls NeMo Relay recorded (ATOF events.jsonl)."
    )
    parser.add_argument("events", type=Path, help="the ATOF events file of Relay's file sink")
    parser.add_argument("--session", help="calls of this KHAI or Relay session (any part of the id)")
    parser.add_argument("--turn", help="calls of this KHAI chat turn (any part of the id)")
    parser.add_argument("--last", action="store_true", help="the most recent turn")
    parser.add_argument("--full", action="store_true", help="every chosen call, request and response")
    parser.add_argument("--tail", type=int, metavar="N", help="only the last N turns")
    parser.add_argument("--last-minutes", type=float, metavar="N",
                        help="only calls that started in the last N minutes")
    parser.add_argument("--from", dest="since", metavar="TIME",
                        help='calls from TIME, local ("HH:MM" or "YYYY-MM-DD HH:MM")')
    parser.add_argument("--to", dest="until", metavar="TIME", help="calls up to TIME, same forms")
    parser.add_argument("--sessions", action="store_true", help="one line per session")
    parser.add_argument("--turns", action="store_true", help="one line per turn")
    parser.add_argument("--table", action="store_true", help="one line per chosen call")
    parser.add_argument("--raw", action="store_true", help="the request and response JSON as recorded")
    parser.add_argument("--all-messages", action="store_true",
                        help="whole requests, not only what changed since the agent's previous call")
    parser.add_argument("--export", nargs="?", const="", metavar="FOLDER",
                        help="write the chosen calls to FOLDER (default ./relay-export-<id>-<time>)")
    args = parser.parse_args(argv)

    calls = index_calls(args.events)
    turn, session = args.turn, args.session
    if args.last and calls:
        last = calls[-1]
        turn = last["turn"] if last["turn"] != "-" else None
        session = session if turn else last["session"]
    chosen = within(select(calls, turn, session), args.since, args.until)
    if args.last_minutes is not None:
        chosen = last_minutes(chosen, args.last_minutes)
    if args.tail:
        chosen = last_turns(chosen, args.tail)

    with args.events.open("rb") as handle:
        if args.export is not None:
            label = f"turn {turn}" if turn else f"session {session}" if session else "all calls"
            if not chosen:
                print(f"No calls match {label}.", file=sys.stderr)
                return 1
            name = turn[:8] if turn else short(session).replace(":", "") if session else "all"
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            folder = Path(args.export).expanduser() if args.export else Path(f"relay-export-{name}-{stamp}")
            readme = export(chosen, folder, label, args.events, handle, args.all_messages)
            print(f"Exported {len(chosen)} call(s) to {folder}\n  {readme}\n  {folder / 'calls'}")
            return 0
        if args.sessions:
            print(sessions_table(chosen, args.events))
            return 0
        if args.turns:
            print(turns_table(chosen, args.events))
            return 0
        if args.table or not (turn or session or args.full):
            print(table(chosen, args.events))
            return 0
        history = History(handle)
        for call in chosen:
            start, end = load(handle, call)
            previous = None if args.all_messages or args.raw else history.previous(call)
            print(show(call, start, end, args.raw, previous))
            history.remember(call, messages_of(start))
    print(f"{len(chosen)} call(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
