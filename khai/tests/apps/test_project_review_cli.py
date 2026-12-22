# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The interactive project decision belongs to the local terminal, outside chat and HTTP."""

import io
import json
import os
import select
import sys
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from khai.apps.bootstrap import project_review
from khai.apps.cli.main import main

_RECORD = "0" * 20 + "-" + "a" * 32
_HASH = "1234abcdef78" + "f" * 52
_PATCH = "diff --git a/x b/x\n@@ -1 +1 @@\n-privé\r\n+\x1b[2J\\r\t\u202e  \n"
_PROPOSAL = {
    "session_id": "source", "record_id": _RECORD, "patch_sha256": _HASH, "patch": _PATCH,
    "base_sha256": "b" * 64, "workspace_sha256": "c" * 64, "verification_exit_code": 7,
    "expires_at": 2_000_000_000, "paths": ["src/a b.py"],
}
_RECEIPT = {
    "session_id": "source", "record_id": _RECORD, "patch_sha256": _HASH,
    "paths": _PROPOSAL["paths"],
    "applied": [], "pending": ["src/a b.py"], "conflicts": [], "backups": ["src/.backup"],
}


@contextmanager
def _terminal(reply):
    master, slave = os.openpty()
    with os.fdopen(master, "r+b", buffering=0) as screen, os.fdopen(slave, encoding="ascii") as stdin:
        with os.fdopen(os.dup(slave), "w", encoding="ascii") as out:
            screen.write(reply.encode("ascii") + b"\n")

            def capture():
                # A PTY can deliver input echo, prompt and receipt in separate chunks.
                # Drain through an explicit end marker written to the same slave.
                out.write("[end of CLI test]")
                out.flush()
                data = bytearray()
                while not data.endswith(b"[end of CLI test]"):
                    assert len(data) < 32768 and select.select([screen], [], [], 2)[0]
                    chunk = screen.read(4096)
                    assert chunk
                    data.extend(chunk)
                return bytes(data).removesuffix(b"[end of CLI test]")

            yield stdin, out, capture


@pytest.fixture
def invoke(tmp_path, monkeypatch):
    target = tmp_path / "project with spaces"
    work = tmp_path / "work"
    environment = {"KHAI_WORK_DIR": str(work), "KHAI_ENV_FILE": str(tmp_path / "absent")}
    client = SimpleNamespace(
        list_sessions=Mock(return_value={"sessions": [{"session_id": "source"}], "next_cursor": None}),
        project_export=Mock(return_value=_PROPOSAL), close=lambda: None,
    )

    def run(*options, stdin=None, out=None, state=None, project=target):
        def review(workspace, root, session, export_id, fetch, decide, *, status=False, recover=False):
            assert (workspace, root, session, export_id) == (work, target, "source", _RECORD)
            if status or (state and not recover):
                return {**_RECEIPT, "state": state, "patch": _PATCH}
            if recover:
                yes = decide({**_RECEIPT, "recovery": True, "session_id": session, "state": state})
                outcome = "applied" if state == "cleanup_pending" else "rolled_back"
                return {**_RECEIPT, "state": outcome if yes else state}
            proposal = fetch()
            client.project_export.assert_called_once_with("source", _RECORD)
            return {**_RECEIPT, "state": "applied" if decide(proposal) else "denied"}

        service = Mock(side_effect=review)
        monkeypatch.setattr(project_review, "review_project", service)
        monkeypatch.setattr(sys, "stdin", stdin or io.StringIO("apply 1234abcdef78\n"))
        stream, err = out or io.StringIO(), io.StringIO()
        offline = "--status" in options or "--recover" in options
        session = "source" if offline else "sou"
        code = main(
            ["session", "apply", session, _RECORD, "--project", str(project), *options],
            stdout=stream, stderr=err, environment=environment, client_factory=lambda _: client,
        )
        if offline:
            client.list_sessions.assert_not_called()
        if not project.is_absolute():
            service.assert_not_called()
        elif state:
            client.project_export.assert_not_called()
        return code, err.getvalue()
    return run


def test_full_terminal_review_with_exact_confirmation(invoke, tmp_path):
    with _terminal("apply 1234abcdef78") as (stdin, out, capture):
        code, err = invoke(stdin=stdin, out=out)
        assert code == 0 and not err
        text = capture().decode("ascii")
        assert json.dumps(str(tmp_path / "project with spaces")) in text and "src/a b.py" in text
        assert all(value in text for value in (_RECORD, _HASH, "source", "b" * 64, "c" * 64))
        assert "FAILED (exit 7)" in text and "2033-05-18" in text
        assert "\x1b" not in text and all(json.dumps(line) in text for line in _PATCH.splitlines(True))
        assert "Type apply 1234abcdef78" in text and '"state": "applied"' in text


@pytest.mark.parametrize("reply", ["", "y", "apply 1234abcdef78 ", "apply 1234abcdef79", "rollback 1234abcdef78"])
def test_reject_everything_except_exact_decision(invoke, reply):
    with _terminal(reply) as (stdin, out, capture):
        assert invoke(stdin=stdin, out=out)[0] == 1
        assert b'"state": "denied"' in capture()


@pytest.mark.parametrize("redirect", ["stdin", "stdout", "different_terminal"])
def test_no_confirmation_outside_one_terminal(invoke, redirect):
    with _terminal("apply 1234abcdef78") as (stdin, out, capture), _terminal("") as (_, other_out, _):
        if redirect == "stdin":
            stdin = None
        elif redirect == "stdout":
            out = io.StringIO()
        else:
            out = other_out
        code, err = invoke(stdin=stdin, out=out)
        assert code == 1 and "terminal_required" in err
        assert b"diff --git" not in capture()


@pytest.mark.parametrize("state,action", [("interrupted", "rollback"), ("cleanup_pending", "cleanup")])
def test_explicit_recovery(invoke, state, action):
    with _terminal(f"{action} 1234abcdef78") as (stdin, out, capture):
        code, err = invoke("--recover", state=state, stdin=stdin, out=out)
        assert code == 0 and not err
        text = capture().decode("ascii")
        assert f"Type {action} 1234abcdef78" in text and "src/.backup" in text
        assert "diff --git" not in text


def test_recovery_cannot_use_apply_approval(invoke):
    with _terminal("apply 1234abcdef78") as (stdin, out, _):
        code, err = invoke("--recover", state="interrupted", stdin=stdin, out=out)
        assert code == 1 and "--recover" in err


@pytest.mark.parametrize(("flags", "state", "expected"), [
    ([], "applied", 0), ([], "denied", 1), (["--status"], "partial", 0),
])
def test_receipt_does_not_prompt_or_retrieve_patch(invoke, flags, state, expected):
    out = io.StringIO()
    code, err = invoke(*flags, out=out, state=state)
    assert code == expected and json.loads(out.getvalue()) == {**_RECEIPT, "state": state}
    if state == "partial":
        assert "--recover" in err


def test_unrepresentable_expiry_never_reaches_approval(invoke, monkeypatch):
    monkeypatch.setitem(_PROPOSAL, "expires_at", 10**30)
    with _terminal("apply 1234abcdef78") as (stdin, out, capture):
        code, err = invoke(stdin=stdin, out=out)
        assert code == 1 and "invalid_response" in err
        assert b"Type apply" not in capture()


def test_project_must_be_absolute(invoke, tmp_path):
    code, err = invoke(project=tmp_path.relative_to(tmp_path.parent))
    assert code == 1 and "invalid_project" in err


@pytest.mark.parametrize("flags", [["--yes"], ["--status", "--recover"]])
def test_no_confirmation_bypass(invoke, flags):
    with pytest.raises(SystemExit) as exit_info:
        invoke(*flags)
    assert exit_info.value.code == 2


@pytest.mark.skipif(os.environ.get("KHAI_TEST_OPENSHELL") != "1", reason="requires local OpenShell")
def test_host_export_through_terminal_and_offline_receipt(tmp_path, monkeypatch):
    """Real grant, sandbox, gateway, SQLite and CLI. Only the model reply is scripted."""
    import asyncio
    import hashlib
    from unittest.mock import AsyncMock

    from khai.apps.bootstrap import factory
    from khai.apps.gateway.app import create_app
    from khai.apps.gateway.service import SessionService
    from test_cli import serve
    from test_execution import configured, scripted_chat

    work, root = tmp_path / "work", tmp_path / "my checkout"
    work.mkdir(mode=0o700)
    root.mkdir()
    root.chmod(0o755)
    target = root / "note.txt"
    target.write_text("before\n")
    target.chmod(0o644)
    config = configured(work, KHAI_DEPLOY_MODE="host", KHAI_EXECUTION_MAX_TOOL_CALLS="6")
    export = {}

    def edit(result):
        export["base_id"] = result["output"]["provenance_id"]
        return "apply_patch", {"changes": [{
            "op": "edit", "path": "project/note.txt", "old_text": "before", "new_text": "after",
            "sha256": hashlib.sha256(b"before\n").hexdigest(),
        }]}

    def answer(output):
        export.update(output)
        return "Ready for review."

    scripted_chat(monkeypatch, [
        ("skill_load", {"name": "run-code"}), ("copy_project", {"input_index": 0}), edit,
        lambda _: ("workspace_diff", {"base_id": export["base_id"]}),
    ], answer=answer)
    monkeypatch.setattr(factory, "resolve_llm_settings", AsyncMock(return_value=config.llm))
    monkeypatch.setattr("builtins.input", Mock(side_effect=["Change note.txt in the private copy.", "/exit"]))
    monkeypatch.setattr("khai.apps.cli.render._pending_input", lambda: False)
    app = asyncio.run(factory.ApplicationFactory(config).open())
    service = SessionService(app.sessions, inputs=app.host_inputs(work))
    with serve(create_app(service, app.chat, close_resources=app.close_resources)) as port:
        env = {"KHAI_WORK_DIR": str(work), "KHAI_GATEWAY_PORT": str(port),
               "KHAI_ENV_FILE": str(work / "absent.env"), "KHAI_CHAT_WATCH_SECONDS": "0"}
        output = io.StringIO()
        args = ["session", "new", "--read-only", str(root)]
        assert main(args, environment=env, stdout=output) == 0
        session = output.getvalue().splitlines()[0]
        assert main(["session", "detach", session, "--yes"], environment=env) == 0
        assert export["review_expires_at"] and target.read_text() == "before\n"
        assert "khai session apply" in output.getvalue()
        apply = ["session", "apply", session, export["provenance_id"], "--project", str(root)]
        patch = "diff --git a/note.txt b/note.txt\n--- a/note.txt\n+++ b/note.txt\n@@ -1 +1 @@\n-before\n+after\n"
        assert export["preview"] == patch
        prefix = hashlib.sha256(patch.encode()).hexdigest()[:12]
        with _terminal("apply " + prefix) as (stdin, out, capture):
            monkeypatch.setattr(sys, "stdin", stdin)
            assert main(apply, environment=env, stdout=out) == 0
            assert b'"state": "applied"' in capture()
        assert target.read_text() == "after\n"
        target.write_text("later edit")
        assert main(apply, environment=env, stdout=io.StringIO()) == 0
    report = io.StringIO()
    assert main([*apply, "--status"], environment=env, stdout=report) == 0
    assert json.loads(report.getvalue())["applied"] == ["note.txt"]
    assert target.read_text() == "later edit"
