# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A ``run_code`` interactive session in a Job: one entry instance across turns, the Job root
as the mailbox — ``next-<n>.json`` commands in, ``turn-<n>.json`` replies and ``closed.json``
out — every file validated, a fresh Job never rejoining an occupied session."""

import json
import os
import threading
import time
from datetime import datetime, timedelta, timezone

import pytest

from khai.core.cv.container import CANCEL_FILE, IMAGE_DIGEST_ENV
from khai.core.cv.schema.code import (
    SESSION_CLOSED_FILE,
    SESSION_STARTED_FILE,
    bundle_digest,
    check_interactive,
    check_session,
    check_session_command,
    execution_identity,
    execution_key,
)
from khai.core.cv.validation import atomic_json, canonical_json
from khai.core.cv.vocab import ErrorCode
from khai.core.errors import ValidationError
from khai.op.code import load_bundle, run_code
from khai.op.jobs import JobArtifacts
from khai.op.progress import Cancelled, Pace, Progress, active

SID = "0123456789abcdef" * 2  # a session id's shape: 32 lowercase hex

ENTRY = (
    "import json\n\n\n"
    "class Turns:\n"
    "    def __init__(self):\n"
    "        self.turns = []\n"
    "    def run(self, inputs, outputs):\n"
    "        return {'inputs': sorted(inputs)}\n"
    "    def run_variant(self, inputs, variant_dir, settings):\n"
    "        self.turns.append(dict(settings))\n"
    "        (variant_dir / 'done.json').write_text(json.dumps(len(self.turns)))\n"
    "        return {'instance_turns': len(self.turns), 'settings': dict(settings)}\n"
)
MUTATOR = (
    "class Mutator:\n"
    "    def run_variant(self, inputs, variant_dir, settings):\n"
    "        settings['forged'] = True\n"  # mutating the detached copy must not reach the record
    "        return dict(settings)\n"
)
VERBOSE = (
    "class Verbose:\n"
    "    def run_variant(self, inputs, variant_dir, settings):\n"
    "        return {'word': 'x' * 40000}\n"  # beyond a turn reply's 32KiB
)


def document(source, entry="stats.turns:Turns"):
    return {
        "schema": "khai.code-bundle.v1", "files": {"stats/turns.py": source}, "entry": entry,
        "purpose": "analysis", "lineage": {"author": "agent", "reason": "test"},
    }


def staged(root, doc):
    """The bundle as a Job's input: ``<job>/inputs/<sha256>`` of its canonical JSON; its ref."""
    inputs = root / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    sha256 = bundle_digest(doc)
    (inputs / sha256).write_text(canonical_json(doc))
    return inputs, {"uri": (inputs / sha256).as_uri(), "sha256": sha256, "schema": "khai.code-bundle.v1"}


def session(max_turns=4, idle_s=1):
    return {"max_turns": max_turns, "idle_s": idle_s, "session_id": SID}


def command(turn, session_id=SID, **body):
    return {"schema_version": 1, "session_id": session_id, "turn": turn, **body}


def key_of(inputs, reference, settings_list):
    """The per-prefix execution key the session computes (no named inputs, no host image)."""
    return execution_key(
        execution_identity(
            load_bundle(inputs / reference["sha256"], reference["sha256"]),
            {}, None, None, settings_list,
        )
    )


def closed(root):
    path = root / SESSION_CLOSED_FILE
    return json.loads(path.read_text()) if path.is_file() else None


def run_session(tmp_path, source=ENTRY, entry=None, interactive=None, variants=None):
    """``run_code`` on a session request inside ``tmp_path`` (its ``job/`` dir the Job root)."""
    root = tmp_path / "job"
    inputs, reference = staged(root, document(source, entry or "stats.turns:Turns"))
    # the op's layout: ``job/inputs`` in, ``job/outputs/files`` the op's outputs argument —
    # the Job root (``inputs.parent``) is the mailbox, ``outputs`` its artifacts root
    outputs, artifacts = root / "outputs" / "files", JobArtifacts(inputs, root / "outputs")
    request = {
        "request": {
            "bundle": reference,
            "variants": variants if variants is not None else [{"k": 1}],
            "interactive": interactive if interactive is not None else session(),
        }
    }
    return run_code(request, artifacts, inputs, outputs)


def test_a_session_runs_each_turn_on_one_instance_and_closes(tmp_path, monkeypatch):
    """A threaded run — the real mailbox handshake: the worker replies ``turn-1``, waits, takes
    ``next-2``'s settings, replies again and ends on ``next-3``'s ``close`` — the same instance
    throughout (``instance_turns`` counts its calls), ``variant-<turn-1>`` dirs its outputs."""
    monkeypatch.delenv(IMAGE_DIGEST_ENV, raising=False)
    root = tmp_path / "job"
    inputs, reference = staged(root, document(ENTRY))
    outputs, artifacts = root / "outputs" / "files", JobArtifacts(inputs, root / "outputs")
    request = {
        "request": {
            "bundle": reference,
            "variants": [{"k": 1}],
            "interactive": session(max_turns=4, idle_s=60),
        }
    }
    result, error = {}, []

    def work():
        try:
            result.update(run_code(request, artifacts, inputs, outputs))
        except BaseException as exc:  # noqa: BLE001 - surfaced to the assertion
            error.append(exc)

    thread = threading.Thread(target=work)
    thread.start()
    try:
        deadline = time.monotonic() + 15
        while not (root / "turn-1.json").is_file() and not error:
            assert time.monotonic() < deadline, "the worker wrote no turn-1 reply"
            time.sleep(0.02)
        assert not error, error
        atomic_json(root / "next-2.json", command(2, settings={"k": 2}))
        while not (root / "turn-2.json").is_file() and not error:
            assert time.monotonic() < deadline, "the worker wrote no turn-2 reply"
            time.sleep(0.02)
        assert not error, error
        atomic_json(root / "next-3.json", command(3, close=True))
        thread.join(timeout=deadline)
    finally:
        if thread.is_alive():
            (root / CANCEL_FILE).write_text("")  # never leave the session waiting
            thread.join(timeout=15)
    assert not error, error
    assert not thread.is_alive()

    summary = result["summary"]
    assert (summary["session_id"], summary["reason"]) == (SID, "closed")
    assert summary["settings"] == [{"k": 1}, {"k": 2}]
    assert [turn["instance_turns"] for turn in summary["variants"]] == [1, 2]  # one instance
    assert [turn["settings"] for turn in summary["variants"]] == [{"k": 1}, {"k": 2}]
    assert (outputs / "variant-0" / "done.json").is_file()
    assert (outputs / "variant-1" / "done.json").is_file()

    found = {
        turn: json.loads((root / f"turn-{turn}.json").read_text())
        for turn in range(1, 20)
        if (root / f"turn-{turn}.json").is_file()
    }
    assert list(found) == [1, 2]
    assert all(r["schema_version"] == 1 and r["session_id"] == SID for r in found.values())
    assert found[1]["execution_key"] == key_of(inputs, reference, [{"k": 1}])  # ordered prefix
    assert found[2]["execution_key"] == key_of(inputs, reference, [{"k": 1}, {"k": 2}])
    assert result["execution"]["execution_key"] == found[2]["execution_key"]
    assert closed(root) == {"schema_version": 1, "session_id": SID, "turn": 2, "reason": "closed"}


def test_an_idle_wait_closes_the_session_after_its_reply(tmp_path):
    """No command inside ``idle_s``: the session ends ``idle`` — and its turn-1 reply is there,
    written before the wait began."""
    result = run_session(tmp_path, interactive=session(max_turns=4, idle_s=1))
    root = tmp_path / "job"
    assert result["summary"]["reason"] == "idle"
    assert closed(root) == {"schema_version": 1, "session_id": SID, "turn": 1, "reason": "idle"}
    assert json.loads((root / "turn-1.json").read_text())["turn"] == 1


def test_a_session_ends_at_its_turn_limit(tmp_path):
    """``max_turns`` turns end the session ``limit`` without waiting for a further command."""
    root = tmp_path / "job"
    staged(root, document(ENTRY))
    atomic_json(root / "next-2.json", command(2, settings={"k": 2}))
    result = run_session(tmp_path, interactive=session(max_turns=2, idle_s=1))
    assert result["summary"]["reason"] == "limit"
    assert result["summary"]["settings"] == [{"k": 1}, {"k": 2}]
    assert closed(tmp_path / "job")["reason"] == "limit"


def test_an_entry_without_run_variant_takes_no_session(tmp_path):
    source = "class Only:\n    def run(self, inputs, outputs):\n        return {}\n"
    with pytest.raises(ValidationError, match="run_variant"):
        run_session(tmp_path, source=source, entry="stats.turns:Only", variants=[{}])


def test_a_fresh_job_never_rejoins_an_occupied_session(tmp_path):
    """A turn file, a closed marker or a session's claim mean it is spoken for — and so does
    the Job folder of a session that already ran (a replay never rejoins it)."""
    for name, marker in (
        ("taken", "turn-1.json"), ("done", SESSION_CLOSED_FILE),
        ("claimed", SESSION_STARTED_FILE),
    ):
        run_dir = tmp_path / name
        root = run_dir / "job"
        staged(root, document(ENTRY))
        (root / marker).write_text("{}")
        with pytest.raises(ValidationError, match="occupied"):
            run_session(run_dir)

    run_dir = tmp_path / "replay"
    run_session(run_dir, interactive=session(idle_s=1))
    with pytest.raises(ValidationError, match="occupied"):
        run_session(run_dir)


def test_a_claimed_session_never_imports_its_bundle(tmp_path):
    """``session-started.json`` already there: the refusal lands before the bundle's module
    globals could run — a fresh Job never re-executes an occupied session, not even its
    import."""
    marker = tmp_path / "imported"
    source = f"open({str(marker)!r}, 'w').write('x')\n\n\n" + ENTRY
    root = tmp_path / "job"
    staged(root, document(source))
    (root / SESSION_STARTED_FILE).write_text(
        json.dumps({"schema_version": 1, "session_id": "f" * 32})
    )
    with pytest.raises(ValidationError, match="occupied"):
        run_session(tmp_path, source=source)
    assert not marker.exists()


def test_a_malformed_or_foreign_command_fails_the_session(tmp_path):
    """A command the mailbox cannot validate fails the session — it is never skipped."""
    bad_commands = [
        command(1, settings={"k": 2}),  # turn 1 is the request's own, never a command
        command(2),  # neither settings nor close
        command(2, settings={"k": 2}, close=True),  # both
        command(2, session_id="f" * 32, settings={"k": 2}),  # another session's
        command(2, settings={"k": 2}, schema_version=2),
        command(2, settings={"k": 2}, bogus=1),
    ]
    for index, bad in enumerate(bad_commands):
        run_dir = tmp_path / f"case-{index}"
        root = run_dir / "job"
        staged(root, document(ENTRY))
        atomic_json(root / "next-2.json", bad)
        with pytest.raises(ValidationError):
            run_session(run_dir)
        assert closed(root)["reason"] == "failed"

    run_dir = tmp_path / "text"
    root = run_dir / "job"
    staged(root, document(ENTRY))
    (root / "next-2.json").write_text("{")  # not even JSON
    with pytest.raises(ValidationError):
        run_session(run_dir)
    assert closed(root)["reason"] == "failed"

    run_dir = tmp_path / "huge"
    root = run_dir / "job"
    staged(root, document(ENTRY))
    (root / "next-2.json").write_bytes(b'{"settings":' + b" " * (100 * 1024))  # oversized
    with pytest.raises(ValidationError):
        run_session(run_dir)
    assert closed(root)["reason"] == "failed"


def test_a_linked_or_special_command_fails_the_session(tmp_path):
    """A ``next-<n>.json`` that is not a regular file fails the session — never skipped and
    never silently waited on."""
    for name in ("linked", "fifo"):
        run_dir = tmp_path / name
        root = run_dir / "job"
        staged(root, document(ENTRY))
        target = root / "next-2.json"
        if name == "linked":
            elsewhere = run_dir / "elsewhere.json"  # a valid command — the link still refuses
            atomic_json(elsewhere, command(2, close=True))
            target.symlink_to(elsewhere)
        else:
            os.mkfifo(target)
        with pytest.raises(ValidationError):
            run_session(run_dir, interactive=session(idle_s=60))
        assert closed(root)["reason"] == "failed"


def test_a_cancel_ends_the_session_before_a_turn_and_during_its_wait(tmp_path):
    """The Job's cancel file is checked before a turn too — and it still ends the wait."""
    root = tmp_path / "job"
    staged(root, document(ENTRY))
    (root / CANCEL_FILE).write_text("")
    with pytest.raises(Cancelled):
        run_session(tmp_path, interactive=session(idle_s=60))
    assert not (root / "turn-1.json").exists()  # the cancel landed before turn 1
    assert closed(root) == {"schema_version": 1, "session_id": SID, "turn": 0,
                            "reason": "cancelled"}

    run_dir = tmp_path / "waiting"
    root = run_dir / "job"
    inputs, reference = staged(root, document(ENTRY))
    outputs, artifacts = root / "outputs" / "files", JobArtifacts(inputs, root / "outputs")
    request = {
        "request": {
            "bundle": reference, "variants": [{"k": 1}],
            "interactive": session(max_turns=4, idle_s=60),
        }
    }
    error = []

    def work():
        try:
            run_code(request, artifacts, inputs, outputs)
        except BaseException as exc:  # noqa: BLE001 - surfaced to the assertion
            error.append(exc)

    thread = threading.Thread(target=work)
    thread.start()
    deadline = time.monotonic() + 15
    while not (root / "turn-1.json").is_file() and not error:
        assert time.monotonic() < deadline, "the worker wrote no turn-1 reply"
        time.sleep(0.02)
    (root / CANCEL_FILE).write_text("")
    thread.join(timeout=deadline)
    assert not thread.is_alive()
    assert len(error) == 1 and isinstance(error[0], Cancelled)
    assert closed(root) == {"schema_version": 1, "session_id": SID, "turn": 1,
                            "reason": "cancelled"}


def test_the_jobs_own_deadline_ends_the_session_before_a_turn(tmp_path):
    """The active Job's ``Progress`` deadline is checked like its cancel file — before turn 1:
    a deadline ``Cancelled``, no reply ever written."""
    root = tmp_path / "job"
    staged(root, document(ENTRY))
    past = datetime.now(timezone.utc) - timedelta(seconds=1)
    progress = Progress(root, Pace(every_s=1, poll_s=0, deadline=past))
    with active(progress), pytest.raises(Cancelled) as raised:
        run_session(tmp_path, interactive=session(idle_s=60))
    assert raised.value.code == ErrorCode.DEADLINE_PASSED.value
    assert not (root / "turn-1.json").exists()
    assert closed(root) == {"schema_version": 1, "session_id": SID, "turn": 0,
                            "reason": "cancelled"}


def test_a_reply_beyond_its_bound_fails_the_session(tmp_path):
    with pytest.raises(ValidationError, match="32768"):
        run_session(tmp_path, source=VERBOSE, entry="stats.turns:Verbose")
    assert closed(tmp_path / "job")["reason"] == "failed"


def test_the_settings_a_turn_ran_are_the_ones_the_record_keeps(tmp_path):
    """The entry mutates its settings object: the session's record keeps the command's own."""
    root = tmp_path / "job"
    staged(root, document(MUTATOR, entry="stats.turns:Mutator"))
    atomic_json(root / "next-2.json", command(2, close=True))
    result = run_session(
        tmp_path, source=MUTATOR, entry="stats.turns:Mutator", variants=[{"k": 1}]
    )
    assert result["summary"]["settings"] == [{"k": 1}]  # not the mutated dict
    reply = json.loads((root / "turn-1.json").read_text())
    assert reply["summary"] == {"k": 1, "forged": True}  # the detached copy the entry ran


def test_the_worker_accepts_only_a_service_shaped_session(tmp_path):
    for interactive in (
        {"max_turns": 2, "idle_s": 1, "session_id": "not-hex"},
        {"max_turns": 2, "idle_s": 1, "session_id": "A" * 32},
        {"max_turns": 2, "idle_s": 1, "session_id": "a" * 31},
        {"max_turns": 2, "idle_s": 1},
        {"max_turns": 2, "idle_s": 1, "session_id": SID, "extra": 1},
    ):
        with pytest.raises(ValidationError):
            run_session(tmp_path, interactive=interactive)


def test_interactive_and_session_shapes_are_checked():
    assert check_interactive({"max_turns": 1, "idle_s": 1}) == {"max_turns": 1, "idle_s": 1}
    assert check_interactive({"max_turns": 16, "idle_s": 300}) == {"max_turns": 16, "idle_s": 300}
    for bad in (
        {}, {"max_turns": 2}, {"idle_s": 1}, {"max_turns": 0, "idle_s": 1},
        {"max_turns": 17, "idle_s": 1}, {"max_turns": 2, "idle_s": 0},
        {"max_turns": 2, "idle_s": 301}, {"max_turns": True, "idle_s": 1},
        {"max_turns": 2.0, "idle_s": 1}, {"max_turns": 2, "idle_s": 1, "x": 0}, "x", None,
    ):
        with pytest.raises(ValueError):
            check_interactive(bad)

    assert check_session({"max_turns": 2, "idle_s": 1, "session_id": SID})["session_id"] == SID
    for bad in (
        {"max_turns": 2, "idle_s": 1, "session_id": "G" * 32},
        {"max_turns": 2, "idle_s": 1},
        {"max_turns": 2, "idle_s": 1, "session_id": SID, "x": 0},
    ):
        with pytest.raises(ValueError):
            check_session(bad)

    settings = check_session_command(command(2, settings={"a": 1}), SID)
    assert settings["settings"] == {"a": 1}
    assert check_session_command(command(2, close=True), SID)["close"] is True
    for bad in (
        command(1, settings={}),  # turn 1 is the request's own
        command(2),
        command(2, settings={}, close=True),
        command(2, close=False),  # only ``close: true`` is a close on the wire
        command(2, close="true"),
        command(2, session_id="b" * 32, settings={}),
        command(2, settings={}, schema_version=2),
        command(2, settings={}, schema_version=1.0),  # the version is a strict integer
        command(2, settings={}, schema_version=True),
        {**command(2, settings={}), "turn": 2.0},
        {**command(2, settings={}), "turn": True},
        command(2, settings={}, bogus=1),
        "x",
    ):
        with pytest.raises(ValueError):
            check_session_command(bad, SID)
