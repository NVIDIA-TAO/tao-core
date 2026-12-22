# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""scripts/relay_calls.py reads NeMo Relay's ATOF events and shows or exports KHAI's model calls."""

import importlib.util
import json
import stat
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def relay_calls():
    spec = importlib.util.spec_from_file_location("khai_relay_calls_script", ROOT / "scripts" / "relay_calls.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def call_events(uuid, session, minute, prompt, answer, headers=None):
    """One recorded chat-completions call: Relay's start and end events, trimmed to what the script reads."""
    start = {
        "category": "llm", "scope_category": "start", "uuid": uuid, "name": "openai.chat.completions",
        "timestamp": f"2026-12-22T09:{minute:02d}:00Z",
        "metadata": {"session_id": session, "gateway_path": "/v1/chat/completions"},
        "data": {"headers": headers or {}, "content": {"messages": [{"role": "user", "content": prompt}],
                                                       "tools": [{"type": "function", "function": {"name": "clock"}}]}},
        "category_profile": {"annotated_request": {"messages": [
            {"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "image_url"}]}]}},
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


@pytest.fixture
def events(tmp_path):
    khai = {"x-khai-turn-id": "turn-aaaa1111", "x-khai-agent": "intake", "x-khai-purpose": "agent"}
    lines = [
        *call_events("u1", "sess-1234abcd", 1, "Hello", "Hi there", khai),
        {"category": "tool", "scope_category": "start", "uuid": "t1"},
        *call_events("u2", "gateway-isolated-99887766-x", 2, "Reply with OK.", "OK"),
        {"category": "llm", "scope_category": "start", "uuid": "unfinished"},
    ]
    path = tmp_path / "events.jsonl"
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n")
    return path


def test_pairs_start_and_end_events_into_calls(relay_calls, events):
    calls = relay_calls.load_calls(events)

    assert [(c["agent"], c["turn"], c["session"]) for c in calls] == [
        ("intake", "turn-aaaa1111", "sess-1234abcd"),
        ("-", "-", "gateway-isolated-99887766-x"),
    ]
    assert relay_calls.short(calls[1]["session"]) == "i:99887766"
    assert relay_calls.tokens(calls[0]) == "12 -> 3"


def test_list_and_filters(relay_calls, events, capsys):
    assert relay_calls.main([str(events)]) == 0
    listing = capsys.readouterr().out
    assert "intake        turn-aaa  sess-123    12 -> 3" in listing
    assert "i:99887766" in listing and "2 calls in" in listing

    relay_calls.main([str(events), "--turn", "aaaa"])
    detail = capsys.readouterr().out
    assert "[user]\nHello\n[image]" in detail
    assert "(tools offered: clock)" in detail
    assert "--- RESPONSE ---\nHi there" in detail
    assert "Reply with OK." not in detail and detail.endswith("1 call(s)\n")

    relay_calls.main([str(events), "--last", "--table"])
    assert "i:99887766" in capsys.readouterr().out


def test_export_writes_owner_only_files(relay_calls, events, tmp_path):
    folder = tmp_path / "out"

    assert relay_calls.main([str(events), "--session", "sess-12", "--export", str(folder)]) == 0

    files = sorted(p.name for p in (folder / "calls").iterdir())
    # NN-HHMM-agent-turn; HHMM is the call's local time, so it depends on the machine's time zone.
    assert [(f[:3], f[7:]) for f in files] == [
        ("01-", "-intake-turn-aaa.request.json"), ("01-", "-intake-turn-aaa.response.json")]
    request = json.loads((folder / "calls" / files[0]).read_text())
    assert request["headers"]["x-khai-agent"] == "intake"
    assert request["route"] == "/v1/chat/completions"
    readme = (folder / "README.md").read_text()
    assert "Calls: 1; tokens in 12, out 3" in readme and "Reply with OK." not in readme
    for path in (folder, folder / "calls", folder / "README.md", folder / "calls" / files[0]):
        assert stat.S_IMODE(path.stat().st_mode) & 0o077 == 0


def test_export_with_no_match_writes_nothing(relay_calls, events, tmp_path):
    assert relay_calls.main([str(events), "--turn", "missing", "--export", str(tmp_path / "out")]) == 1
    assert not (tmp_path / "out").exists()
