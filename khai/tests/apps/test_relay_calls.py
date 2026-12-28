# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""scripts/relay_calls.py reads NeMo Relay's ATOF events and shows or exports KHAI's model calls."""

import importlib.util
import json
import stat
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SYSTEM = {"role": "system", "content": "You are KHAI."}


@pytest.fixture
def relay_calls():
    spec = importlib.util.spec_from_file_location("khai_relay_calls_script", ROOT / "scripts" / "relay_calls.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def call_events(uuid, session, minute, messages, answer, headers=None):
    """One recorded chat-completions call: Relay's start and end events, trimmed to what the script reads."""
    start = {
        "category": "llm", "scope_category": "start", "uuid": uuid, "name": "openai.chat.completions",
        "timestamp": f"2026-12-22T09:{minute:02d}:00Z",
        "metadata": {"session_id": session, "gateway_path": "/v1/chat/completions"},
        "data": {"headers": headers or {}, "content": {
            "messages": messages, "tools": [{"type": "function", "function": {"name": "clock"}}]}},
        "category_profile": {"annotated_request": {"messages": messages}},
    }
    end = {
        "category": "llm", "scope_category": "end", "uuid": uuid, "name": "openai.chat.completions",
        "timestamp": f"2026-12-22T09:{minute:02d}:02Z",
        "metadata": {"session_id": session, "otel.status_code": "OK"},
        "data": {"choices": [{"message": {"role": "assistant", "content": answer}}]},
        "category_profile": {"model_name": "test-model", "annotated_response": {
            "message": answer, "usage": {"prompt_tokens": 12, "completion_tokens": 3}}},
    }
    return [start, end]


def khai(turn):
    return {"x-khai-turn-id": turn, "x-khai-agent": "intake", "x-khai-purpose": "agent"}


def user(prompt, image=False):
    parts = [{"type": "text", "text": prompt}] + ([{"type": "image_url"}] if image else [])
    return {"role": "user", "content": parts}


@pytest.fixture
def events(tmp_path):
    """Three turns of one session (the third after compaction), and one call without KHAI headers."""
    hello = [SYSTEM, user("Hello", image=True)]
    time = [*hello, {"role": "assistant", "content": "Hi there"}, user("What time is it?")]
    compacted = [SYSTEM, {"role": "system", "content": "Summary: greeted, asked the time."}, user("Thanks")]
    lines = [
        *call_events("u1", "sess-1234abcd", 1, hello, "Hi there", khai("turn-aaaa1111")),
        {"category": "tool", "scope_category": "start", "uuid": "t1"},
        *call_events("u2", "sess-1234abcd", 2, time, "Which time zone?", khai("turn-bbbb2222")),
        *call_events("u3", "sess-1234abcd", 3, compacted, "You're welcome", khai("turn-cccc3333")),
        *call_events("u4", "gateway-isolated-99887766-x", 4, [user("Reply with OK.")], "OK"),
        {"category": "llm", "scope_category": "start", "uuid": "unfinished"},
    ]
    path = tmp_path / "events.jsonl"
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n")
    return path


def test_indexes_finished_calls_without_their_payloads(relay_calls, events):
    calls = relay_calls.index_calls(events)

    assert [(c["agent"], c["turn"], c["session"]) for c in calls] == [
        ("intake", "turn-aaaa1111", "sess-1234abcd"),
        ("intake", "turn-bbbb2222", "sess-1234abcd"),
        ("intake", "turn-cccc3333", "sess-1234abcd"),
        ("-", "-", "gateway-isolated-99887766-x"),
    ]
    assert calls[1]["asked"] == "What time is it?" and calls[1]["previous"] is calls[0]
    assert relay_calls.short(calls[3]["session"]) == "i:99887766"
    assert relay_calls.tokens(calls[0]) == "12 -> 3"
    assert all("messages" not in json.dumps(c["headers"]) for c in calls)
    with events.open("rb") as handle:
        start, end = relay_calls.load(handle, calls[2])
    assert start["uuid"] == end["uuid"] == "u3"


def test_list_turns_and_filters(relay_calls, events, capsys):
    assert relay_calls.main([str(events)]) == 0
    listing = capsys.readouterr().out
    assert "intake        turn-aaa  sess-123    12 -> 3" in listing
    assert "i:99887766" in listing and "4 calls in" in listing

    relay_calls.main([str(events), "--turns"])
    turns = capsys.readouterr().out
    assert "turn-bbb  sess-123        1  intake            12 -> 3           What time is it?" in turns
    assert "4 turns, 4 calls" in turns

    relay_calls.main([str(events), "--session", "sess-12", "--tail", "2", "--turns"])
    assert "2 turns, 2 calls" in capsys.readouterr().out

    relay_calls.main([str(events), "--last", "--table"])
    assert "i:99887766" in capsys.readouterr().out


def test_sessions(relay_calls, events, capsys):
    relay_calls.main([str(events), "--sessions"])
    sessions = capsys.readouterr().out.splitlines()

    assert sessions[1].split()[3:] == ["sess-123", "3", "3", "intake", "36", "->", "9", "Hello", "[image]"]
    assert sessions[2].split()[3:] == ["i:99887766", "1", "1", "-", "12", "->", "3", "Reply", "with", "OK."]
    assert sessions[4].startswith("2 sessions, 4 calls in")


def test_time_window(relay_calls, events):
    calls = relay_calls.index_calls(events)
    times = [c["time"] for c in calls]

    window = relay_calls.within(calls, times[1][11:16], times[2][11:16])
    assert [c["turn"] for c in window] == ["turn-bbbb2222", "turn-cccc3333"]
    assert relay_calls.within(calls, times[3][:16], None) == calls[3:]


def test_last_minutes(relay_calls, events, capsys):
    calls = relay_calls.index_calls(events)
    now = calls[3]["epoch"] + 30  # 30 s after the last call; the calls start a minute apart

    assert [c["uuid"] for c in relay_calls.last_minutes(calls, 2, now)] == ["u3", "u4"]
    assert [c["uuid"] for c in relay_calls.last_minutes(calls, 0.25, now)] == []

    relay_calls.main([str(events), "--last-minutes", "1e9", "--session", "sess-12", "--table"])
    assert "3 calls in" in capsys.readouterr().out


def test_a_call_shows_only_what_changed_since_the_agents_previous_call(relay_calls, events, capsys):
    relay_calls.main([str(events), "--turn", "aaaa"])
    first = capsys.readouterr().out
    assert "[system]\nYou are KHAI.\n\n[user]\nHello\n[image]" in first
    assert "(tools offered: clock)" in first and "--- RESPONSE ---\nHi there" in first

    relay_calls.main([str(events), "--turn", "bbbb"])
    second = capsys.readouterr().out
    assert "(2 of 4 messages, unchanged since this agent's previous call, not shown)" in second
    assert "You are KHAI." not in second
    assert "[assistant]\nHi there\n\n[user]\nWhat time is it?" in second

    relay_calls.main([str(events), "--turn", "cccc"])
    compacted = capsys.readouterr().out
    assert "(1 of 3 messages, unchanged" in compacted and "Summary: greeted" in compacted

    relay_calls.main([str(events), "--turn", "bbbb", "--all-messages"])
    assert "You are KHAI." in capsys.readouterr().out


def test_export_writes_owner_only_files(relay_calls, events, tmp_path):
    folder = tmp_path / "out"

    assert relay_calls.main([str(events), "--session", "sess-12", "--export", str(folder)]) == 0

    files = sorted(p.name for p in (folder / "calls").iterdir())
    # NN-HHMM-agent-turn; HHMM is the call's local time, so it depends on the machine's time zone.
    assert [(f[:3], f[7:]) for f in files] == [
        ("01-", "-intake-turn-aaa.request.json"), ("01-", "-intake-turn-aaa.response.json"),
        ("02-", "-intake-turn-bbb.request.json"), ("02-", "-intake-turn-bbb.response.json"),
        ("03-", "-intake-turn-ccc.request.json"), ("03-", "-intake-turn-ccc.response.json"),
    ]
    request = json.loads((folder / "calls" / files[2]).read_text())
    assert request["headers"]["x-khai-agent"] == "intake"
    assert request["route"] == "/v1/chat/completions"
    assert len(request["body"]["messages"]) == 4  # the JSON files keep whole requests
    readme = (folder / "README.md").read_text()
    assert "Calls: 3; tokens in 36, out 9" in readme and "Reply with OK." not in readme
    assert readme.count("You are KHAI.") == 1  # README.md shows each call's changes only
    for path in (folder, folder / "calls", folder / "README.md", folder / "calls" / files[0]):
        assert stat.S_IMODE(path.stat().st_mode) & 0o077 == 0


def test_export_with_no_match_writes_nothing(relay_calls, events, tmp_path):
    assert relay_calls.main([str(events), "--turn", "missing", "--export", str(tmp_path / "out")]) == 1
    assert not (tmp_path / "out").exists()


def scope(uuid, parent, category, **metadata):
    return {"category": category, "scope_category": "start", "uuid": uuid, "parent_uuid": parent, "metadata": metadata}


def test_in_process_calls_take_turn_and_agent_from_the_scopes_around_them(relay_calls, tmp_path, capsys):
    """KHAI_NEMO_RELAY_MODE=sdk: calls carry no x-khai-* headers; the nearest agent scope names the agent
    and the chat turn's scope the turn. A plan-supervisor run has no turn. Headers win when sent."""
    def call(uuid, parent, minute, headers=None):
        events = call_events(uuid, "sess-1234abcd", minute, [user("Hello")], "Hi", headers)
        return [{**event, "parent_uuid": parent} for event in events]

    lines = [
        scope("turn", "stack-root", "agent", session_id="sess-1234abcd", turn_id="turn-aaaa1111"),
        scope("intake", "turn", "agent", agent_kind="intake"),
        *call("u1", "intake", 1),
        scope("tool", "intake", "tool", session_id="sess-1234abcd"),
        scope("cv", "tool", "agent", agent_kind="khai-cv-agent"),
        *call("u2", "cv", 2),
        *call("u3", "intake", 3),
        scope("supervisor", "other-root", "agent", agent_kind="khai-plan-supervisor", plan_id="plan-1"),
        *call("u4", "supervisor", 4),
        *call("u5", "intake", 5, {"x-khai-turn-id": "turn-header", "x-khai-agent": "from-header"}),
    ]
    path = tmp_path / "events.jsonl"
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n")

    calls = relay_calls.index_calls(path)
    assert [(c["agent"], c["turn"]) for c in calls] == [
        ("intake", "turn-aaaa1111"),
        ("khai-cv-agent", "turn-aaaa1111"),
        ("intake", "turn-aaaa1111"),
        ("khai-plan-supervisor", "-"),
        ("from-header", "turn-header"),
    ]
    assert calls[2]["previous"] is calls[0]  # the same agent's previous call, not the CV agent's
    relay_calls.main([str(path), "--turn", "aaaa", "--turns"])
    assert "1 turns, 3 calls" in capsys.readouterr().out
