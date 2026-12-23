# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Interactive code sessions through the service.

An ``interactive`` ``run_code`` request reserves one mounted Job for up to ``max_turns`` turns:
the host writes the session's binding under ``<jobs>/../code-sessions/<session_id>/`` before the
request can start, charges the whole reservation to the plan's ``code.automatic_runs``, and the
Job root is the mailbox — ``code-next`` links an immutable ``next-<n>.json`` command, the worker
answers ``turn-<n>.json`` and ``closed.json``, ``code-session`` reads them back (``gone`` when
the Job folder was swept — never a success).
"""

import json
import re
import shutil
from dataclasses import replace
from types import SimpleNamespace

import pytest
from test_task_plans import _idle_task_plan

from khai.core.cv.validation import atomic_json, digest
from khai.core.errors import KhaiError, NotFoundError, ValidationError
from khai.harness.cv import code_sessions
from khai.harness.cv.runner.operations import OperationFailed, code_result

TURNS = {
    "schema": "khai.code-bundle.v1",
    "files": {
        "stats/turns.py": (
            "class Turns:\n"
            "    def __init__(self):\n"
            "        self.n = 0\n"
            "    def run_variant(self, inputs, variant_dir, settings):\n"
            "        self.n += 1\n"
            "        (variant_dir / 'n.txt').write_text(str(self.n))\n"
            "        return {'turn': self.n, 'settings': dict(settings)}\n"
        )
    },
    "entry": "stats.turns:Turns",
    "purpose": "analysis",
    "lineage": {"author": "agent", "reason": "turns"},
}


def code(error) -> str:
    return error.value.code


def _session_plan(tmp_path):
    """An idle export task plan whose service binds code sessions beside ``gears/jobs``."""
    harness, plan_id, _ = _idle_task_plan(tmp_path)
    jobs = tmp_path / "gears" / "jobs"
    harness.service._state.ports = replace(harness.service._state.ports, job_folders=jobs)
    return harness, plan_id, jobs


def _started(harness, plan_id, sha256, request="r1", max_turns=4, idle_s=1):
    """A started interactive run: the service's response, the session's binding written."""
    return harness.service.run_code(
        request, plan_id, sha256, "exported", None, "iterate",
        variants=[{"k": 1}], interactive={"max_turns": max_turns, "idle_s": idle_s},
    )


def _reply(root, sid, turn, summary=None, key=None):
    atomic_json(
        root / f"turn-{turn}.json",
        {
            "schema_version": 1, "session_id": sid, "turn": turn,
            "summary": summary or {"n": turn}, "execution_key": key or f"{turn:064d}",
        },
    )


def test_an_interactive_run_reserves_the_job_and_routes_the_session(tmp_path):
    """``interactive``: one session id in the request, a host-side binding, the whole
    ``max_turns`` charged — and the staged request reaches the worker session-aware (the stage
    ran the op's session branch: it replied, idled and closed itself)."""
    harness, plan_id, jobs = _session_plan(tmp_path)
    sha256 = harness.service.propose_code("c1", TURNS)["sha256"]
    started = _started(harness, plan_id, sha256, max_turns=2)
    sid = started["session_id"]
    assert re.fullmatch(r"[0-9a-f]{32}", sid)
    assert (started["max_turns"], started["level"]) == (2, "automatic")

    record = json.loads((jobs.parent / "code-sessions" / sid / "binding.json").read_text())
    assert record == {
        "schema_version": 1, "plan_id": plan_id, "owner": harness.service._state.owner,
        "sha256": sha256, "max_turns": 2, "idle_s": 1,
    }
    assert harness.service._state.store.code_runs(plan_id) == 2  # the whole reservation
    assert harness.service.code_session(plan_id, sid)["state"] == "starting"

    # the call's own retry answers the cached response — same session, never re-charged
    assert _started(harness, plan_id, sha256, max_turns=2)["session_id"] == sid
    assert harness.service._state.store.code_runs(plan_id) == 2

    status = harness.run_stage(plan_id)
    assert harness.site.ran[-1] == "run_code" and status["status"] == "idle"
    stage = harness.stage(plan_id)["stages"][-1]
    assert stage["status"] == "succeeded", stage  # the op's session branch closed itself 'idle'
    view = harness.service.code_session(plan_id, sid)
    assert (view["state"], view["stage_status"]) == ("starting", "succeeded")


def test_an_interactive_run_needs_a_site_with_job_folders(tmp_path):
    """No ``job_folders`` port (a site that mounts no Job folder): refused, nothing persisted."""
    harness, plan_id, _ = _idle_task_plan(tmp_path)
    sha256 = harness.service.propose_code("c1", TURNS)["sha256"]
    with pytest.raises(KhaiError) as raised:
        _started(harness, plan_id, sha256)
    assert code(raised) == "code_session_unavailable"
    assert not (tmp_path / "gears" / "code-sessions").exists()
    assert harness.service._state.store.code_runs(plan_id) == 0


def test_the_session_quota_charges_every_reserved_turn(tmp_path, monkeypatch):
    """A session reserves ``max_turns`` of the plan's ``code.automatic_runs`` — refused whole,
    before its binding is written, when the plan cannot pay for the whole reservation."""
    harness, plan_id, jobs = _session_plan(tmp_path)
    monkeypatch.setitem(harness.service._state.context.defaults["code"], "automatic_runs", 3)
    sha256 = harness.service.propose_code("c1", TURNS)["sha256"]
    with pytest.raises(KhaiError) as raised:
        _started(harness, plan_id, sha256, max_turns=5)
    assert code(raised) == "code_runs_exhausted"
    assert not (jobs.parent / "code-sessions").exists()  # refused before the binding
    _started(harness, plan_id, sha256, request="r2", max_turns=3)
    assert harness.service._state.store.code_runs(plan_id) == 3


def test_the_session_view_follows_the_mailbox_files(tmp_path):
    """The host side of the mailbox end to end: replies lift the session ``waiting``, a queued
    command shows ``running``, ``closed.json`` closes it — the same command file accepts its
    own retry and refuses a different one."""
    harness, plan_id, jobs = _session_plan(tmp_path)
    sha256 = harness.service.propose_code("c1", TURNS)["sha256"]
    sid = _started(harness, plan_id, sha256)["session_id"]
    view = harness.service.code_session(plan_id, sid)
    assert (view["state"], view["turn"], view["reason"]) == ("starting", 0, None)

    code_sessions.bind_job(
        jobs, sid, plan_id=plan_id, sha256=sha256, job_id="job-1", max_turns=4, idle_s=1
    )
    root = jobs / "job-1"
    root.mkdir(parents=True)
    assert harness.service.code_session(plan_id, sid)["state"] == "starting"

    _reply(root, sid, 1)
    view = harness.service.code_session(plan_id, sid)
    assert (view["state"], view["turn"], view["execution_key"]) == ("waiting", 1, f"{1:064d}")

    queued = harness.service.code_next("n1", plan_id, sid, 2, settings={"k": 2})
    assert (queued["queued"], queued["turn"], queued["close"]) == (True, 2, False)
    on_disk = json.loads((root / "next-2.json").read_text())
    assert on_disk == {
        "schema_version": 1, "session_id": sid, "turn": 2,
        "request_digest": digest("n1"), "settings": {"k": 2},
    }
    assert harness.service.code_session(plan_id, sid)["state"] == "running"
    assert harness.service.code_next("n1", plan_id, sid, 2, settings={"k": 2}) == queued  # retry
    with pytest.raises(KhaiError) as raised:  # the same turn under another key
        harness.service.code_next("n2", plan_id, sid, 2, settings={"k": 3})
    assert code(raised) == "code_session_conflict"

    _reply(root, sid, 2)
    atomic_json(
        root / "closed.json",
        {"schema_version": 1, "session_id": sid, "turn": 2, "reason": "closed"},
    )
    view = harness.service.code_session(plan_id, sid)
    assert (view["state"], view["turn"], view["reason"]) == ("closed", 2, "closed")
    with pytest.raises(KhaiError) as raised:
        harness.service.code_next("n3", plan_id, sid, 3, settings={"k": 3})
    assert code(raised) == "code_session_closed"


def test_a_swept_job_folder_reports_gone_not_success(tmp_path):
    harness, plan_id, jobs = _session_plan(tmp_path)
    sha256 = harness.service.propose_code("c1", TURNS)["sha256"]
    sid = _started(harness, plan_id, sha256)["session_id"]
    code_sessions.bind_job(
        jobs, sid, plan_id=plan_id, sha256=sha256, job_id="job-1", max_turns=4, idle_s=1
    )
    root = jobs / "job-1"
    root.mkdir(parents=True)
    _reply(root, sid, 1)
    assert harness.service.code_session(plan_id, sid)["state"] == "waiting"
    shutil.rmtree(root)
    assert harness.service.code_session(plan_id, sid)["state"] == "gone"
    with pytest.raises(KhaiError) as raised:
        harness.service.code_next("n1", plan_id, sid, 2, settings={"k": 2})
    assert code(raised) == "code_session_closed"


def test_a_session_is_its_plan_owners_only(tmp_path):
    harness, plan_id, _ = _session_plan(tmp_path)
    sha256 = harness.service.propose_code("c1", TURNS)["sha256"]
    sid = _started(harness, plan_id, sha256)["session_id"]
    with pytest.raises(NotFoundError, match="No plan"):
        harness.service.code_session("someone-elses", sid)
    for bad in ("not-hex", "a" * 31, "b" * 32):  # malformed, and never created
        with pytest.raises(KhaiError) as raised:
            harness.service.code_session(plan_id, bad)
        assert code(raised) == "code_session_unknown"
    with pytest.raises(NotFoundError, match="No plan"):
        harness.service.code_next("n1", "someone-elses", sid, 2, settings={"k": 2})


def test_code_next_accepts_only_the_next_turn(tmp_path):
    harness, plan_id, jobs = _session_plan(tmp_path)
    sha256 = harness.service.propose_code("c1", TURNS)["sha256"]
    sid = _started(harness, plan_id, sha256)["session_id"]
    code_sessions.bind_job(
        jobs, sid, plan_id=plan_id, sha256=sha256, job_id="job-1", max_turns=4, idle_s=1
    )
    root = jobs / "job-1"
    root.mkdir(parents=True)
    _reply(root, sid, 1)

    with pytest.raises(ValidationError, match="settings or close"):
        harness.service.code_next("n1", plan_id, sid, 2, settings={"k": 2}, close=True)
    for close in ("true", 1, 2.0):  # a strict boolean, never coerced
        with pytest.raises(ValidationError, match="boolean"):
            harness.service.code_next("n1b", plan_id, sid, 2, settings={"k": 2}, close=close)
    for turn in (1, 3, True, 2.0, "2"):  # not the strict next integer
        with pytest.raises(KhaiError) as raised:
            harness.service.code_next("n2", plan_id, sid, turn, settings={"k": 2})
        assert code(raised) in ("code_session_conflict", "invalid_arguments")
    with pytest.raises(ValidationError):  # the settings are still a variant's
        harness.service.code_next("n3", plan_id, sid, 2, settings="x")
    assert not (root / "next-2.json").exists()  # nothing queued by the refused calls
    queued = harness.service.code_next("n4", plan_id, sid, 2, close=True)
    assert queued["close"] is True
    assert json.loads((root / "next-2.json").read_text())["close"] is True


def test_bind_job_binds_the_sessions_own_job_once(tmp_path):
    harness, plan_id, jobs = _session_plan(tmp_path)
    sha256 = harness.service.propose_code("c1", TURNS)["sha256"]
    sid = _started(harness, plan_id, sha256)["session_id"]

    def bind(**overrides):
        given = {
            "plan_id": plan_id, "sha256": sha256, "job_id": "job-1",
            "max_turns": 4, "idle_s": 1, **overrides,
        }
        return code_sessions.bind_job(jobs, sid, **given)

    with pytest.raises(KhaiError) as raised:  # a session the site never heard of
        code_sessions.bind_job(
            jobs, "c" * 32, plan_id=plan_id, sha256=sha256, job_id="job-1",
            max_turns=4, idle_s=1,
        )
    assert code(raised) == "code_session_unknown"
    bind()
    bind()  # the same binding again: the submit's own retry
    file = jobs.parent / "code-sessions" / sid / "job.json"
    assert json.loads(file.read_text()) == {"job_id": "job-1"}
    with pytest.raises(KhaiError) as raised:  # never a different Job
        bind(job_id="job-2")
    assert code(raised) == "code_session_rebound"
    assert json.loads(file.read_text()) == {"job_id": "job-1"}  # never replaced
    for given in ({"plan_id": "someone"}, {"sha256": "d" * 64},
                  {"max_turns": 5}, {"idle_s": 60}, {"max_turns": None}):
        with pytest.raises(KhaiError) as raised:  # never other bounds or owners
            bind(**given)
        assert code(raised) == "code_session_mismatch"


def test_the_view_never_accepts_an_out_of_order_reply(tmp_path):
    """Replies land in order: a ``turn-3.json`` without its ``turn-2.json`` is never counted —
    the sequence ends at the first gap, to be continued once the gap fills."""
    harness, plan_id, jobs = _session_plan(tmp_path)
    sha256 = harness.service.propose_code("c1", TURNS)["sha256"]
    sid = _started(harness, plan_id, sha256)["session_id"]
    code_sessions.bind_job(
        jobs, sid, plan_id=plan_id, sha256=sha256, job_id="job-1", max_turns=4, idle_s=1
    )
    root = jobs / "job-1"
    root.mkdir(parents=True)
    _reply(root, sid, 1)
    _reply(root, sid, 3)  # planted ahead: a gap it cannot claim
    view = harness.service.code_session(plan_id, sid)
    assert (view["state"], view["turn"]) == ("waiting", 1)
    _reply(root, sid, 2)
    view = harness.service.code_session(plan_id, sid)
    assert (view["state"], view["turn"]) == ("waiting", 3)


def test_the_view_reads_only_bounded_regular_files(tmp_path):
    """A malformed, oversized or linked ``turn-<n>.json`` is no reply — the mailbox's account
    of the session stays honest about what the worker actually answered."""
    harness, plan_id, jobs = _session_plan(tmp_path)
    sha256 = harness.service.propose_code("c1", TURNS)["sha256"]
    sid = _started(harness, plan_id, sha256)["session_id"]
    code_sessions.bind_job(
        jobs, sid, plan_id=plan_id, sha256=sha256, job_id="job-1", max_turns=4, idle_s=1
    )
    root = jobs / "job-1"
    root.mkdir(parents=True)
    (root / "turn-1.json").write_text("{")  # not even JSON
    assert harness.service.code_session(plan_id, sid)["state"] == "starting"
    (root / "turn-1.json").unlink()
    _reply(root, sid, 1)
    (root / "turn-2.json").write_text(  # beyond the reply bound: unreadable, not a reply
        json.dumps(
            {
                "schema_version": 1, "session_id": sid, "turn": 2,
                "summary": {"word": "x" * 40000}, "execution_key": "k" * 64,
            }
        )
    )
    view = harness.service.code_session(plan_id, sid)
    assert (view["state"], view["turn"]) == ("waiting", 1)
    (root / "turn-2.json").unlink()
    elsewhere = tmp_path / "elsewhere.json"  # a valid reply — a link to it is still refused
    atomic_json(
        elsewhere,
        {
            "schema_version": 1, "session_id": sid, "turn": 2,
            "summary": {}, "execution_key": "k" * 64,
        },
    )
    (root / "turn-2.json").symlink_to(elsewhere)
    assert harness.service.code_session(plan_id, sid)["turn"] == 1
    (root / "turn-2.json").unlink()
    _reply(root, sid, 2)
    assert harness.service.code_session(plan_id, sid)["turn"] == 2


def test_a_session_never_reads_or_commands_a_traversed_or_linked_job(tmp_path):
    """``job.json`` names a bare Job basename only — anything else is unbound — and a linked
    Job root is ``gone`` for reads and refused for writes: the worker's files never redirect
    the host."""
    harness, plan_id, jobs = _session_plan(tmp_path)
    sha256 = harness.service.propose_code("c1", TURNS)["sha256"]
    sid = _started(harness, plan_id, sha256)["session_id"]
    folder = jobs.parent / "code-sessions" / sid
    for bad in ("../elsewhere", "a/b", "..", ".", 1):  # never a path from a Job file
        atomic_json(folder / "job.json", {"job_id": bad})
        assert harness.service.code_session(plan_id, sid)["state"] == "starting"
        with pytest.raises(KhaiError) as raised:  # unbound: no reply, turn 2 never next
            harness.service.code_next("n1", plan_id, sid, 2, settings={})
        assert code(raised) == "code_session_conflict"
        (folder / "job.json").unlink()
    assert not list(jobs.parent.rglob("next-*.json"))  # nothing commanded anywhere

    code_sessions.bind_job(  # the session's real binding, to a Job folder that is a link
        jobs, sid, plan_id=plan_id, sha256=sha256, job_id="job-2", max_turns=4, idle_s=1
    )
    jobs.mkdir(parents=True, exist_ok=True)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    _reply(elsewhere, sid, 1)  # a real reply the link must never reach
    (jobs / "job-2").symlink_to(elsewhere, target_is_directory=True)
    assert harness.service.code_session(plan_id, sid)["state"] == "gone"
    with pytest.raises(KhaiError) as raised:
        harness.service.code_next("n2", plan_id, sid, 2, settings={})
    assert code(raised) == "code_session_closed"  # a gone session takes no more turns


def test_a_terminal_stage_takes_no_more_commands(tmp_path):
    """The session's stage being over — its Job done — takes no more commands, whatever the
    mailbox files say."""
    harness, plan_id, jobs = _session_plan(tmp_path)
    sha256 = harness.service.propose_code("c1", TURNS)["sha256"]
    sid = _started(harness, plan_id, sha256)["session_id"]
    harness.run_stage(plan_id)  # the scripted Job ran its session and closed; stage succeeded
    view = harness.service.code_session(plan_id, sid)
    assert view["stage_status"] == "succeeded"
    with pytest.raises(KhaiError) as raised:
        harness.service.code_next("n1", plan_id, sid, 2, settings={})
    assert code(raised) == "code_session_closed"


def test_a_stage_ended_without_a_close_marker_never_reads_starting_forever(
    tmp_path, monkeypatch
):
    """A Job that failed or was cancelled without writing ``closed.json``: the stage's word
    ends the session's view — ``closed`` with the stage's reason, not an eternal ``starting``."""
    harness, plan_id, jobs = _session_plan(tmp_path)
    sha256 = harness.service.propose_code("c1", TURNS)["sha256"]
    sid = _started(harness, plan_id, sha256)["session_id"]
    monkeypatch.setattr(harness.service._code, "_session_stage", lambda *a: "failed")
    view = harness.service.code_session(plan_id, sid)
    assert (view["state"], view["reason"], view["stage_status"]) == (
        "closed", "failed", "failed",
    )


def test_a_result_without_the_requests_session_is_rejected():
    """``code_result``: an interactive request whose Job answered with no matching
    ``session_id`` (an older worker image, or a substituted result) fails — no silent pass."""
    request = {
        "variants": [{}],
        "interactive": {"max_turns": 2, "idle_s": 1, "session_id": "a" * 32},
    }
    workspace = {"uri": "file:///x", "sha256": "b" * 64, "schema": "khai.code-files.v1"}
    for document in (
        {"summary": {}, "files": {}, "workspace": workspace},  # an older worker's result
        {**{"session_id": "c" * 32}, "summary": {}, "files": {}, "workspace": workspace},
    ):
        with pytest.raises(OperationFailed, match="session"):
            code_result(document, request, SimpleNamespace())


def test_the_session_tools_are_the_roles_own():
    """``code-session`` reads where ``code-compare`` reads; ``code-next`` is an Intake user
    action beside ``code-run`` — the other roles take neither. Its ``close`` renders a
    JSON boolean in the tool schema, so the agent can send ``true``."""
    from khai.harness.agents import khai_cv_tool
    from khai.harness.agents.khai_cv_tool import CODE_USER_ACTIONS
    from khai.harness.cv.loop.actions import ACTIONS

    reads = [
        bound for bound in khai_cv_tool.__dict__.values()
        if isinstance(bound, frozenset) and "code-compare" in bound
    ]
    assert reads and all("code-session" in bound for bound in reads)
    assert "code-next" in CODE_USER_ACTIONS
    for bound in reads:
        assert "code-next" not in bound
    close = next(param for param in ACTIONS["code-next"].params if param.name == "close")
    assert khai_cv_tool._property(close)["type"] == "boolean"
