#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Show or export the model calls a NeMo Relay gateway recorded in an ATOF events file.

  relay_calls.py EVENTS                       one line per call
  relay_calls.py EVENTS --session ID          every call of a KHAI session, request and response
  relay_calls.py EVENTS --turn ID             every call of a KHAI chat turn
  relay_calls.py EVENTS --last                the most recent turn
  relay_calls.py EVENTS --full                every call
  add --table for one line per chosen call, --raw for the JSON as recorded,
  --export [FOLDER] to write README.md and one request/response JSON pair per call.

Any part of an id matches. Turn, agent and KHAI session come from the x-khai-* and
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


def load_calls(path: Path) -> list[dict]:
    """Pair each LLM start event with its end event, in the order the calls finished."""
    starts: dict[str, dict] = {}
    calls = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        if event.get("category") != "llm":
            continue
        if event.get("scope_category") == "start":
            starts[event["uuid"]] = event
        elif event.get("uuid") in starts:
            start = starts.pop(event["uuid"])
            headers = (start.get("data") or {}).get("headers") or {}
            time = datetime.fromisoformat(start["timestamp"].replace("Z", "+00:00")).astimezone()
            calls.append({
                "start": start,
                "end": event,
                "headers": headers,
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "session": (event.get("metadata") or {}).get("session_id", "?"),
                "turn": headers.get("x-khai-turn-id", "-"),
                "agent": headers.get("x-khai-agent", "-"),
            })
    return calls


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


def short(session: str) -> str:
    """The first 8 characters of a session id; i: marks Relay's own session for a call without one."""
    return "i:" + session[len(ISOLATED):][:8] if session.startswith(ISOLATED) else session[:8]


def request_of(call: dict) -> dict:
    return (call["start"].get("category_profile") or {}).get("annotated_request") or {}


def response_of(call: dict) -> dict:
    return (call["end"].get("category_profile") or {}).get("annotated_response") or {}


def usage_of(call: dict) -> dict:
    return response_of(call).get("usage") or {}


def tokens(call: dict) -> str:
    usage = usage_of(call)
    return f"{usage.get('prompt_tokens', '?')} -> {usage.get('completion_tokens', '?')}"


def reply(call: dict) -> str:
    return str(response_of(call).get("message") or "").replace("\n", " ")


def tools_offered(call: dict) -> list[str]:
    tools = ((call["start"].get("data") or {}).get("content") or {}).get("tools") or []
    return [str(t.get("name") or (t.get("function") or {}).get("name")) for t in tools]


def tool_calls_made(call: dict):
    made = response_of(call).get("tool_calls")
    if made:
        return made
    choices = (call["end"].get("data") or {}).get("choices") or [{}]
    return (choices[0].get("message") or {}).get("tool_calls")


def model(call: dict):
    return (call["end"].get("category_profile") or {}).get("model_name")


def status(call: dict):
    return (call["end"].get("metadata") or {}).get("otel.status_code")


def select(calls: list[dict], turn: str | None, session: str | None) -> list[dict]:
    return [
        c for c in calls
        if (not turn or turn in c["turn"]) and (not session or session in c["session"])
    ]


def table(calls: list[dict], path: Path) -> str:
    lines = [f"{'time':19}  {'agent':12}  {'turn':8}  {'session':10}  {'tokens in->out':14}  reply"]
    for c in calls:
        lines.append(
            f"{c['time']:19}  {c['agent']:12}  {c['turn'][:8]:8}  {short(c['session']):10}  "
            f"{tokens(c):14}  {reply(c)[:50]}"
        )
    lines.append(f"\n{len(calls)} calls in {path}  (i: = no KHAI headers, Relay's own session)")
    return "\n".join(lines)


def show(call: dict, raw: bool) -> str:
    headers = call["headers"]
    lines = [
        "=" * 100,
        f"{call['time']}  {call['end'].get('name')}  model={model(call)}  status={status(call)}",
        f"session={call['session']}  turn={call['turn']}  agent={call['agent']}  "
        f"purpose={headers.get('x-khai-purpose', '-')}  task={headers.get('x-khai-task', '-')}",
        f"usage={json.dumps(usage_of(call))}",
    ]
    if raw:
        lines += [
            "", "--- REQUEST (as recorded) ---",
            json.dumps((call["start"].get("data") or {}).get("content"), indent=2, ensure_ascii=False),
            "", "--- RESPONSE (as recorded) ---",
            json.dumps(call["end"].get("data"), indent=2, ensure_ascii=False),
        ]
        return "\n".join(lines)
    lines += ["", "--- REQUEST ---"]
    for message in request_of(call).get("messages", []):
        lines += [f"[{message.get('role')}]", text(message.get("content"))]
        if message.get("tool_calls"):
            lines.append("tool_calls: " + json.dumps(message["tool_calls"], ensure_ascii=False))
        lines.append("")
    if tools_offered(call):
        lines += [f"(tools offered: {', '.join(tools_offered(call))})", ""]
    lines += ["--- RESPONSE ---", text(response_of(call).get("message"))]
    if tool_calls_made(call):
        lines.append("tool_calls: " + json.dumps(tool_calls_made(call), ensure_ascii=False))
    return "\n".join(lines + [""])


def messages_md(call: dict) -> list[str]:
    out = ["**Request**", ""]
    for message in request_of(call).get("messages", []):
        out += [f"*{message.get('role')}*", "", "```text", text(message.get("content")), "```", ""]
        if message.get("tool_calls"):
            out += ["tool calls:", "", "```json",
                    json.dumps(message["tool_calls"], indent=2, ensure_ascii=False), "```", ""]
    if tools_offered(call):
        out += ["Tools offered: " + ", ".join(f"`{n}`" for n in tools_offered(call)), ""]
    out += ["**Response**", "", "```text", text(response_of(call).get("message")), "```", ""]
    if tool_calls_made(call):
        out += ["tool calls:", "", "```json",
                json.dumps(tool_calls_made(call), indent=2, ensure_ascii=False), "```", ""]
    return out


def write_private(target: Path, content: str) -> None:
    target.write_text(content)
    os.chmod(target, 0o600)


def export(calls: list[dict], folder: Path, label: str, source: Path) -> Path:
    """Write README.md and calls/NN-*.request.json / .response.json, readable by the owner only."""
    (folder / "calls").mkdir(parents=True, exist_ok=True)
    os.chmod(folder, 0o700)
    os.chmod(folder / "calls", 0o700)
    total_in = sum(usage_of(c).get("prompt_tokens") or 0 for c in calls)
    total_out = sum(usage_of(c).get("completion_tokens") or 0 for c in calls)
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
    for number, call in enumerate(calls, 1):
        start, end, headers = call["start"], call["end"], call["headers"]
        agent = call["agent"] if call["agent"] != "-" else "none"
        who = call["turn"][:8] if call["turn"] != "-" else short(call["session"]).replace(":", "")
        stem = f"{number:02d}-{call['time'][11:16].replace(':', '')}-{agent}-{who}"
        request_file, response_file = f"calls/{stem}.request.json", f"calls/{stem}.response.json"
        request_doc = {
            "time": start.get("timestamp"),
            "route": (start.get("metadata") or {}).get("gateway_path"),
            "session": call["session"], "turn": call["turn"], "headers": headers,
            "body": (start.get("data") or {}).get("content"),
        }
        response_doc = {"time": end.get("timestamp"), "status": status(call),
                        "usage": usage_of(call), "body": end.get("data")}
        for name, doc in ((request_file, request_doc), (response_file, response_doc)):
            write_private(folder / name, json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
        cell = reply(call)[:60].replace("|", "\\|")
        lines.append(
            f"| {number} | {call['time']} | {call['agent']} | {call['turn'][:8]} | {short(call['session'])} "
            f"| {model(call)} | {status(call)} | {tokens(call)} | {cell} "
            f"| [request]({request_file}) · [response]({response_file}) |"
        )
        details += [
            f"## {number}. {call['time']} · {end.get('name')} · {call['agent']}", "",
            f"- Session `{call['session']}`, turn `{call['turn']}`",
            f"- Purpose `{headers.get('x-khai-purpose', '-')}`, task `{headers.get('x-khai-task', '-')}`, "
            f"model `{model(call)}`",
            f"- Usage `{json.dumps(usage_of(call))}`",
            f"- Files: [{request_file}]({request_file}), [{response_file}]({response_file})", "",
            *messages_md(call),
        ]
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
    parser.add_argument("--full", action="store_true", help="every call, request and response")
    parser.add_argument("--table", action="store_true", help="one line per chosen call")
    parser.add_argument("--raw", action="store_true", help="the request and response JSON as recorded")
    parser.add_argument("--export", nargs="?", const="", metavar="FOLDER",
                        help="write the chosen calls to FOLDER (default ./relay-export-<id>-<time>)")
    args = parser.parse_args(argv)

    calls = load_calls(args.events)
    turn, session = args.turn, args.session
    if args.last and calls:
        last = calls[-1]
        turn = last["turn"] if last["turn"] != "-" else None
        session = session if turn else last["session"]
    chosen = select(calls, turn, session)

    if args.export is not None:
        label = f"turn {turn}" if turn else f"session {session}" if session else "all calls"
        if not chosen:
            print(f"No calls match {label}.", file=sys.stderr)
            return 1
        name = turn[:8] if turn else short(session).replace(":", "") if session else "all"
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        folder = Path(args.export).expanduser() if args.export else Path(f"relay-export-{name}-{stamp}")
        readme = export(chosen, folder, label, args.events)
        print(f"Exported {len(chosen)} call(s) to {folder}\n  {readme}\n  {folder / 'calls'}")
        return 0
    if args.table or not (turn or session or args.full):
        print(table(chosen, args.events))
        return 0
    for call in chosen:
        print(show(call, args.raw))
    print(f"{len(chosen)} call(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
