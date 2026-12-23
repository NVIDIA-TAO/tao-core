# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Session studies — bounded experiment studies whose trials are live code sessions
(``khai.experiment.v1`` with an approved ``session`` scope) — on the scripted Jobs.

A session trial dispatches ``run_code`` with ``variants=[first settings]`` and ``interactive``
(the reserved turns and idle bound): it reserves its turns of ``max_trials`` up front, never
refunded. While the stage runs, the session's mailbox is the host's outbox: a ``waiting`` view
parks a ``gear_decision`` on the CAS ``experiment-<id>-<v>-turn-<n>`` step, its ``next``/``close``
answer persists the intent inside ``_once``, and the reconcile publishes the immutable
``next-<n>.json`` before the stage advances — replay-safe, never re-commanding a ``closed`` or
``gone`` session. ``stop`` drains the live Job through its real end. The scripted worker's own
turn replies land outside the host mailbox, so the tests file them into it — the host paths
(``session_view``, ``write_command``, ``binding``) are the real ones.
"""

import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from test_experiment_study import OBJECTIVE, _study_plan, code

from khai.core.cv.validation import atomic_json
from khai.core.errors import KhaiError
from khai.harness.cv import code_sessions
from khai.harness.cv.loop.actions import ACTIONS, Kind
from khai.harness.cv.loop.service.study_sessions import SESSION_RUN_ANSWER_SCHEMA
from khai.harness.cv.loop.store import LoopStore

SESSION = {"gpu": 0, "max_turns": 3, "idle_s": 1}
JOB = "job-1"

# A session entry whose first turn waits on the flag file the test controls — the stage stays
# alive while the test drives the mailbox, then finishes as soon as the flag lands.
def _blocking_source(flag: Path) -> str:
    return (
        "import time\n"
        "from pathlib import Path\n\n\n"
        "class Work:\n"
        "    def __init__(self):\n"
        "        self.n = 0\n"
        "    def run_variant(self, inputs, variant_dir, settings):\n"
        "        self.n += 1\n"
        f"        while self.n == 1 and not Path({str(flag)!r}).exists():\n"
        "            time.sleep(0.01)\n"
        "        return {'turn': self.n, 'settings': dict(settings)}\n"
    )


def _session_plan(tmp_path) -> tuple[Any, str, Path]:
    """An idle task plan with the pinned ``run_code`` stage, its service binding code sessions
    beside ``gears/jobs`` (the mailbox root ``gears/code-sessions``)."""
    harness, plan_id = _study_plan(tmp_path)
    jobs = tmp_path / "gears" / "jobs"
    harness.service._state.ports = replace(harness.service._state.ports, job_folders=jobs)
    # a session spends a whole reservation per trial: room for the tests' studies
    harness.service._state.context.defaults["code"]["automatic_runs"] = 12
    return harness, plan_id, jobs


def _propose(harness, plan_id: str, key: str = "s1", **fields) -> dict[str, Any]:
    arguments = {
        "objective": OBJECTIVE,
        "from_stage": 2,
        "max_trials": 5,
        "max_failed_trials": 2,
        "wall_s": 300,
        "session": dict(SESSION),
        **fields,
    }
    return harness.service.propose_study(key, plan_id, **arguments)


def _study(harness, plan_id: str, key: str = "a1", **fields) -> dict[str, Any]:
    proposed = _propose(harness, plan_id, key=f"p-{key}", **fields)
    return harness.service.approve_study(key, plan_id, proposed["digest"])


def _decision(harness, plan_id: str) -> dict[str, Any]:
    """The study decision the plan's ``status`` parks it on (a session study's run schema)."""
    status = harness.service.status(plan_id)
    assert status["next"] == "gear_decision", status
    decision = status["decision"]
    assert (decision["point"], decision["recommendation"]) == (
        "experiment", {"action": "stop", "reason": "No agent decision"}
    )
    assert decision["answer_schema"] == SESSION_RUN_ANSWER_SCHEMA
    return decision


def _run(harness, plan_id: str, step: str, source: str, key: str = "d1", settings=None) -> dict:
    """Feed a session ``run`` answer — the launch carries the first turn's ``settings``."""
    return harness.service.answer_decision(
        key,
        plan_id,
        {"step": step, "answered_by": "agent",
         "answer": {"action": "run", "reason": "a session trial", "source": source,
                    "settings": settings or {"k": 1}}},
    )


def _turn(harness, plan_id: str, step: str, action: str, key: str, settings=None) -> dict:
    """Feed a turn answer to a parked ``-turn-<n>`` step."""
    answer = {"action": action, "reason": f"the turn's {action}"}
    if settings is not None:
        answer["settings"] = settings
    return harness.service.answer_decision(
        key, plan_id, {"step": step, "answered_by": "agent", "answer": answer}
    )


def _bind(jobs: Path, plan_id: str, trial: dict, sid_job: str = JOB) -> Path:
    """The worker-side half of the mailbox: bind the session to a Job folder and make it."""
    code_sessions.bind_job(
        jobs, trial["session_id"], plan_id=plan_id, sha256=trial["sha256"],
        job_id=sid_job, max_turns=trial["max_turns"], idle_s=SESSION["idle_s"],
    )
    root = jobs / sid_job
    root.mkdir(parents=True, exist_ok=True)
    return root


def _reply(root: Path, sid: str, turn: int, summary=None) -> None:
    """A worker reply ``turn-<n>.json`` in the Job root — what the host's ``session_view`` reads."""
    atomic_json(
        root / f"turn-{turn}.json",
        {"schema_version": 1, "session_id": sid, "turn": turn,
         "summary": summary or {"n": turn}, "execution_key": f"{turn:064d}"},
    )


def _decision_for(harness, plan_id: str, marker: str, timeout: float = 10.0) -> dict:
    """The parked ``gear_decision`` whose step names ``marker`` — polled past the mailbox's
    eventual replies and the reconcile's observation."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        harness.service.reconcile()
        status = harness.service.status(plan_id)
        decision = status.get("decision") or {}
        if status.get("next") == "gear_decision" and marker in (decision.get("step") or ""):
            return decision
        time.sleep(0.02)
    raise AssertionError(f"no {marker} decision parked: {harness.service.status(plan_id)}")


def _ended(harness, plan_id: str) -> dict:
    """The study's view once its running trial's stage ended."""
    harness.run_stage(plan_id)
    study = harness.service.study_status(plan_id)["study"]
    assert study["active_trial"] is None
    return study


def test_a_session_trial_decides_each_turn_through_the_mailbox(tmp_path):
    """The full live path: the run answer launches a session (``variants=[settings]``,
    ``interactive``), its waiting mailbox parks a ``-turn-2`` decision whose ``next`` the
    reconcile publishes as an immutable ``next-2.json``; a ``close`` sends ``close:true``; the
    stage's own end returns the study to ``deciding`` with the trial's session fields recorded —
    the pinned workspace's producer never re-ran."""
    harness, plan_id, jobs = _session_plan(tmp_path)
    flag = tmp_path / "go.flag"
    _study(harness, plan_id)
    step = _decision(harness, plan_id)["step"]
    _run(harness, plan_id, step, _blocking_source(flag), key="d1")

    study = harness.service.study_status(plan_id)["study"]
    assert study["state"] == "running"
    active = study["active_trial"]
    sid = active["session_id"]
    assert (active["max_turns"], active["settings"], active["turns"][0]["turn"]) == (
        SESSION["max_turns"], {"k": 1}, 1
    )
    assert active["workspace_sha256"] == study["scope"]["workspace_sha256"]

    root = _bind(jobs, plan_id, active)
    _reply(root, sid, 1)
    # a status read before the reconcile persisted this observation offers no decision —
    # the step it would name could never match the stored version an answer needs
    assert harness.service.status(plan_id)["next"] != "gear_decision"
    decision = _decision_for(harness, plan_id, "-turn-2")
    assert decision["step"].endswith("-turn-2") and decision["point"] == "experiment"
    context = decision["context"]
    assert context["previous_settings"] == [{"k": 1}]
    assert context["session_id"] == sid and context["execution_key"] == f"{1:064d}"
    assert context["remaining"] == 5 - SESSION["max_turns"]  # unreserved trials left
    assert context["turns_remaining"] == SESSION["max_turns"] - 1  # reserved left in-session
    assert context["summaries"] == [
        {"turn": 1, "summary": {"n": 1}, "truncated": False}
    ]
    assert decision["recommendation"] == {"action": "stop", "reason": "No agent decision"}

    _turn(harness, plan_id, decision["step"], "next", key="d2", settings={"k": 2})
    harness.service.reconcile()  # the outbox publishes the persisted intent
    message = json.loads((root / "next-2.json").read_text())
    assert message["settings"] == {"k": 2} and message["turn"] == 2
    assert message["session_id"] == sid and len(message["request_digest"]) == 64

    _reply(root, sid, 2)
    decision = _decision_for(harness, plan_id, "-turn-3")
    # the consumed `next` entry carries its matching reply's fields — replied_at, the
    # execution key and the bounded summary the agent compares against
    assert harness.service.study_status(plan_id)["study"]["active_trial"]["turns"][1][
        "summary"
    ] == {"n": 2}
    _turn(harness, plan_id, decision["step"], "close", key="d3")
    harness.service.reconcile()
    assert json.loads((root / "next-3.json").read_text())["close"] is True

    flag.write_text("go")
    study = _ended(harness, plan_id)
    assert study["state"] == "deciding", study
    [trial] = study["trials"]
    assert trial["status"] == "succeeded"
    assert trial["session_id"] == sid and trial["max_turns"] == SESSION["max_turns"]
    assert trial["settings"] == {"k": 1} and trial["observed_at"] is not None
    assert harness.site.ran.count("run_code") == 2  # the pinned stage's and the trial's
    assert harness.service.status(plan_id)["next"] == "gear_decision"


def test_a_gpu_session_is_denied_on_a_cpu_site(tmp_path):
    """``session.gpu`` 1 where the sandbox policy allocates none: ``code_gpu_denied`` at
    propose — nothing persists, no GPU is ever granted by an omitted session."""
    harness, plan_id, _ = _session_plan(tmp_path)
    with pytest.raises(KhaiError) as raised:
        _propose(harness, plan_id, session={"gpu": 1, "max_turns": 2, "idle_s": 1})
    assert code(raised) == "code_gpu_denied"


def test_a_gpu_session_runs_where_the_plan_allocates_one(tmp_path, monkeypatch):
    """Authorized placement, simulated: the sandbox policy and the plan's allocated devices
    allow the one GPU the session asks — propose, approve and dispatch pass."""
    harness, plan_id, _ = _session_plan(tmp_path)
    monkeypatch.setitem(harness.service._state.context.defaults["code"]["sandbox"], "gpus", 1)
    store = harness.service._state.store
    with store.transaction():
        store._connection.execute(
            "UPDATE plan_revisions SET spec = json_set(spec, '$.gears.gpu_devices', json('[0]'))"
            " WHERE plan_id = ? AND revision ="
            " (SELECT revision FROM attempts WHERE plan_id = ? ORDER BY number DESC LIMIT 1)",
            (plan_id, plan_id),
        )
    flag = tmp_path / "go.flag"
    _study(harness, plan_id, session={"gpu": 1, "max_turns": 2, "idle_s": 1})
    flag.write_text("go")  # the trial's one turn never waits on it
    _run(
        harness, plan_id, _decision(harness, plan_id)["step"], _blocking_source(flag), key="d1"
    )
    study = _ended(harness, plan_id)
    assert study["state"] == "deciding"
    [trial] = study["trials"]
    assert (trial["status"], trial["max_turns"]) == ("succeeded", 2)


def test_the_study_tool_schema_takes_an_optional_session(tmp_path):
    """``study-propose``'s agent schema: ``session`` is an optional JSON object — the same
    strict shape the service validates, absent for a plain CPU study."""
    params = {param.name: param for param in ACTIONS["study-propose"].params}
    session = params["session"]
    assert (session.kind, session.required) == (Kind.JSON, False)


def test_session_scope_is_strict_and_needs_a_session_site(tmp_path):
    """Every key and bound is strict: no extras, a bool is no int, ``idle_s`` never above the
    wall time, ``max_turns`` capped by ``max_trials`` — and no Job folders, no session."""
    harness, plan_id, _ = _session_plan(tmp_path)
    for session in (
        {"gpu": 0, "max_turns": 2, "idle_s": 1, "extra": 1},
        {"gpu": True, "max_turns": 2, "idle_s": 1},
        {"gpu": 0, "max_turns": 2, "idle_s": 301},
        {"gpu": 0, "max_turns": 1, "idle_s": 1},
    ):
        with pytest.raises(KhaiError) as raised:
            _propose(harness, plan_id, session=session)
        assert code(raised) == "invalid_arguments", session
    harness.service._state.ports = replace(harness.service._state.ports, job_folders=None)
    with pytest.raises(KhaiError) as raised:
        _propose(harness, plan_id)
    assert code(raised) == "code_session_unavailable"


def test_a_live_session_takes_no_source_change_or_manual_command(tmp_path):
    """While the session runs: the deciding step takes no answer, ``code-next`` is refused on
    the study's session (``study_active``), and a late answer to a superseded turn never
    re-parks."""
    harness, plan_id, jobs = _session_plan(tmp_path)
    flag = tmp_path / "go.flag"
    _study(harness, plan_id)
    deciding = _decision(harness, plan_id)["step"]
    _run(harness, plan_id, deciding, _blocking_source(flag), key="d1")
    trial = harness.service.study_status(plan_id)["study"]["active_trial"]
    sid = trial["session_id"]
    root = _bind(jobs, plan_id, trial)
    _reply(root, sid, 1)
    parked = _decision_for(harness, plan_id, "-turn-2")

    with pytest.raises(KhaiError) as raised:  # a run answer on the deciding step
        _run(harness, plan_id, deciding, "class Work:\n    pass\n", key="d2")
    assert code(raised) == "decision_not_pending"
    with pytest.raises(KhaiError) as raised:  # a generic advance on the study's session
        harness.service.code_next("n1", plan_id, sid, 2, {"k": 2})
    assert code(raised) == "study_active"
    with pytest.raises(KhaiError) as raised:  # a second answer on the parked step
        _turn(harness, plan_id, parked["step"], "next", key="d3", settings={"k": 2})
        _turn(harness, plan_id, parked["step"], "close", key="d4")
    assert code(raised) == "decision_not_pending"

    flag.write_text("go")
    _ended(harness, plan_id)


def test_the_session_quota_is_reserved_upfront_never_refunded(tmp_path):
    """``max_turns`` of the study's trials spent at dispatch: the session ended early on its
    ``close``, ``used`` still counts the whole reservation — past the bound the study is
    ``exhausted``, never deciding again."""
    harness, plan_id, jobs = _session_plan(tmp_path)
    flag = tmp_path / "go.flag"
    _study(harness, plan_id, max_trials=4)  # 3 reserved of 4: under two left, the study ends
    _run(harness, plan_id, _decision(harness, plan_id)["step"], _blocking_source(flag), key="d1")
    trial = harness.service.study_status(plan_id)["study"]["active_trial"]
    root = _bind(jobs, plan_id, trial)
    _reply(root, trial["session_id"], 1)
    parked = _decision_for(harness, plan_id, "-turn-2")
    _turn(harness, plan_id, parked["step"], "close", key="d2")
    flag.write_text("go")
    study = _ended(harness, plan_id)
    assert study["state"] == "exhausted"
    [trial] = study["trials"]
    assert (trial["status"], trial["max_turns"], trial["turns"][0]["turn"]) == (
        "succeeded", 3, 1
    )
    # the close the stage end left pending: recorded unexecuted — its decision and timing
    # kept, never a turn of the trial
    last = trial["turns"][-1]
    assert (last["turn"], last["action"], last["outcome"]) == (2, "close", "unexecuted")


def test_a_published_intent_is_replay_safe_across_services(tmp_path):
    """A second service on the same store sees the published intent and republishes nothing —
    the same ``next-<n>.json`` file is the replay's own compare, a duplicated reconcile a no-op."""
    harness, plan_id, jobs = _session_plan(tmp_path)
    flag = tmp_path / "go.flag"
    _study(harness, plan_id)
    _run(harness, plan_id, _decision(harness, plan_id)["step"], _blocking_source(flag), key="d1")
    trial = harness.service.study_status(plan_id)["study"]["active_trial"]
    root = _bind(jobs, plan_id, trial)
    _reply(root, trial["session_id"], 1)
    parked = _decision_for(harness, plan_id, "-turn-2")
    _turn(harness, plan_id, parked["step"], "next", key="d2", settings={"k": 2})
    harness.service.reconcile()
    first = (root / "next-2.json").read_bytes()

    ports = replace(harness.service._ports, store=LoopStore(tmp_path / "loop.sqlite"))
    from khai.harness.cv.loop.service import CvService

    other = CvService(ports, tmp_path / "work")
    other.reconcile()  # a peer's reconcile: published intent, identical file — no conflict
    other.reconcile()
    assert (root / "next-2.json").read_bytes() == first

    flag.write_text("go")
    _ended(harness, plan_id)


def test_a_stop_before_publish_never_sends_the_intent(tmp_path):
    """``stop`` while a turn intent waits unpublished: the reconcile drains the stage instead
    of publishing — ``next-2.json`` is never written and the trial's real ``cancelled`` end
    confirms the study ``stopped``."""
    harness, plan_id, jobs = _session_plan(tmp_path)
    flag = tmp_path / "go.flag"
    _study(harness, plan_id)
    _run(harness, plan_id, _decision(harness, plan_id)["step"], _blocking_source(flag), key="d1")
    trial = harness.service.study_status(plan_id)["study"]["active_trial"]
    root = _bind(jobs, plan_id, trial)
    _reply(root, trial["session_id"], 1)
    parked = _decision_for(harness, plan_id, "-turn-2")
    _turn(harness, plan_id, parked["step"], "next", key="d2", settings={"k": 2})

    stopping = harness.service.stop_study("k1", plan_id)
    assert stopping["state"] == "stopping"
    flag.write_text("go")
    study = _ended(harness, plan_id)
    assert study["state"] == "stopped"
    assert not (root / "next-2.json").exists()  # drained before its publish
    [trial] = study["trials"]
    assert trial["status"] == "cancelled"


def test_a_session_gone_or_closed_is_never_recommanded(tmp_path):
    """An intent that outlives its session: the worker's ``closed.json`` before the publish —
    the reconcile consumes the intent against the closed mailbox and writes no command; the
    stage's own end stays the trial's word."""
    harness, plan_id, jobs = _session_plan(tmp_path)
    flag = tmp_path / "go.flag"
    _study(harness, plan_id)
    _run(harness, plan_id, _decision(harness, plan_id)["step"], _blocking_source(flag), key="d1")
    trial = harness.service.study_status(plan_id)["study"]["active_trial"]
    sid = trial["session_id"]
    root = _bind(jobs, plan_id, trial)
    _reply(root, sid, 1)
    parked = _decision_for(harness, plan_id, "-turn-2")
    _turn(harness, plan_id, parked["step"], "next", key="d2", settings={"k": 2})
    atomic_json(  # the worker closed on its own before the intent could publish
        root / "closed.json",
        {"schema_version": 1, "session_id": sid, "turn": 1, "reason": "closed"},
    )
    flag.write_text("go")
    study = _ended(harness, plan_id)
    assert study["state"] == "deciding"
    assert not (root / "next-2.json").exists()


def test_an_invalid_turn_answer_fails_closed(tmp_path):
    """A malformed session answer never re-wakes: the rejection is recorded and the study
    moves ``stopping`` — the reconcile drains the live Job through its real end."""
    harness, plan_id, jobs = _session_plan(tmp_path)
    flag = tmp_path / "go.flag"
    _study(harness, plan_id)
    _run(harness, plan_id, _decision(harness, plan_id)["step"], _blocking_source(flag), key="d1")
    trial = harness.service.study_status(plan_id)["study"]["active_trial"]
    root = _bind(jobs, plan_id, trial)
    _reply(root, trial["session_id"], 1)
    parked = _decision_for(harness, plan_id, "-turn-2")
    answered = _turn(harness, plan_id, parked["step"], "bogus", key="d2")
    assert answered["accepted"] is False and answered["state"] == "stopping"

    flag.write_text("go")
    study = _ended(harness, plan_id)
    assert study["state"] == "stopped"
    [rejection] = study["rejections"]
    assert rejection["answered_by"] == "agent"


def test_session_trials_share_the_pinned_workspace_digest(tmp_path):
    """Two session trials of distinct sources read the one pinned workspace — every trial
    records the scope's ``workspace_sha256`` and the producer's stage never re-ran."""
    harness, plan_id, jobs = _session_plan(tmp_path)
    flag = tmp_path / "go.flag"
    flag.write_text("go")  # neither trial waits on it
    _study(harness, plan_id, max_trials=5, session={"gpu": 0, "max_turns": 2, "idle_s": 1})
    digest0 = harness.service.study_status(plan_id)["study"]["scope"]["workspace_sha256"]

    source = _blocking_source(flag)
    _run(harness, plan_id, _decision(harness, plan_id)["step"], source, key="d1")
    study = _ended(harness, plan_id)
    assert study["state"] == "deciding"

    other = source.replace("self.n += 1", "self.n += 2")
    _run(harness, plan_id, _decision(harness, plan_id)["step"], other, key="d2")
    study = _ended(harness, plan_id)
    assert study["state"] == "exhausted"  # 2 + 2 reserved of 5: under two left
    first, second = study["trials"]
    assert first["source_sha256"] != second["source_sha256"]
    assert (first["workspace_sha256"], second["workspace_sha256"]) == (digest0, digest0)
    assert harness.site.ran.count("run_code") == 3  # the pinned stage's and two trials'


def _other_service(harness, tmp_path):
    """A second ``CvService`` on the same store — a peer's commands and reconciles."""
    from khai.harness.cv.loop.service import CvService

    ports = replace(harness.service._ports, store=LoopStore(tmp_path / "loop.sqlite"))
    return CvService(ports, tmp_path / "work")


def _drained(harness, plan_id: str, flag: Path) -> dict:
    """The study's terminal view once its trial drained — the reconcile's drain may already
    have confirmed it; the flag ends a Job still alive so its real end can."""
    flag.write_text("go")
    harness.service.reconcile()
    study = harness.service.study_status(plan_id)["study"]
    if study["state"] == "stopping":
        study = _ended(harness, plan_id)
    return study


def test_an_agents_stop_closes_the_session_then_completes(tmp_path):
    """An agent's ``stop`` never cancels the live Job and its files: the durable
    ``close:true`` goes out like any intent, and the stage's confirmed successful end
    completes the study — the result's step, reason and provenance the stop's own."""
    harness, plan_id, jobs = _session_plan(tmp_path)
    flag = tmp_path / "go.flag"
    _study(harness, plan_id)
    _run(harness, plan_id, _decision(harness, plan_id)["step"], _blocking_source(flag), key="d1")
    trial = harness.service.study_status(plan_id)["study"]["active_trial"]
    sid = trial["session_id"]
    root = _bind(jobs, plan_id, trial)
    _reply(root, sid, 1)
    parked = _decision_for(harness, plan_id, "-turn-2")
    answered = _turn(harness, plan_id, parked["step"], "stop", key="d2")
    assert (answered["accepted"], answered["queued"], answered["action"]) == (
        True, True, "stop"
    )

    harness.service.reconcile()  # the durable close publishes — the Job keeps running
    assert json.loads((root / "next-2.json").read_text())["close"] is True
    atomic_json(  # the worker closed on the host's word — its files intact
        root / "closed.json",
        {"schema_version": 1, "session_id": sid, "turn": 2, "reason": "closed"},
    )
    flag.write_text("go")
    study = _ended(harness, plan_id)
    assert study["state"] == "completed", study
    assert study["result"]["answered_by"] == "agent"
    assert study["result"]["step"] == parked["step"]
    [trial] = study["trials"]
    assert trial["status"] == "succeeded"
    close = trial["turns"][-1]
    assert (close["action"], close["outcome"], close.get("replied_at")) == (
        "stop", "closed", None
    )


def test_a_fallback_stop_still_drains_the_live_job(tmp_path):
    """The recommendation's stop — ``answered_by`` anything but ``agent`` — is never a
    close: the study moves ``stopping`` and the reconcile drains the Job's real end."""
    harness, plan_id, jobs = _session_plan(tmp_path)
    flag = tmp_path / "go.flag"
    _study(harness, plan_id)
    _run(harness, plan_id, _decision(harness, plan_id)["step"], _blocking_source(flag), key="d1")
    trial = harness.service.study_status(plan_id)["study"]["active_trial"]
    root = _bind(jobs, plan_id, trial)
    _reply(root, trial["session_id"], 1)
    parked = _decision_for(harness, plan_id, "-turn-2")
    answered = harness.service.answer_decision(
        "d2",
        plan_id,
        {"step": parked["step"], "answered_by": "default",
         "answer": {"action": "stop", "reason": "no decision"}},
    )
    assert (answered["accepted"], answered["state"]) == (True, "stopping")
    study = _drained(harness, plan_id, flag)
    assert study["state"] == "stopped"
    assert not (root / "next-2.json").exists()  # a fallback stop is never a close


def test_a_stop_from_another_service_beats_a_pending_publish(tmp_path):
    """The intent is durable before the file, but the publish re-reads the study under the
    lock: a peer's stop wins — no ``next-2.json`` is ever written and the stage drains."""
    harness, plan_id, jobs = _session_plan(tmp_path)
    flag = tmp_path / "go.flag"
    _study(harness, plan_id)
    _run(harness, plan_id, _decision(harness, plan_id)["step"], _blocking_source(flag), key="d1")
    trial = harness.service.study_status(plan_id)["study"]["active_trial"]
    root = _bind(jobs, plan_id, trial)
    _reply(root, trial["session_id"], 1)
    parked = _decision_for(harness, plan_id, "-turn-2")
    _turn(harness, plan_id, parked["step"], "next", key="d2", settings={"k": 2})

    other = _other_service(harness, tmp_path)
    assert other.stop_study("k2", plan_id)["state"] == "stopping"
    harness.service.reconcile()  # the publish's fresh read sees stopping: nothing writes
    assert not (root / "next-2.json").exists()
    study = _drained(harness, plan_id, flag)
    assert study["state"] == "stopped"


def test_a_crashed_publish_replays_the_same_file(tmp_path):
    """A publish that wrote ``next-2.json`` but died before marking sent replays exactly:
    the identical immutable file is its own compare — the intent marks sent, nothing
    conflicts, the reply still parks the next turn."""
    from khai.core.cv.schema.code import check_session_command
    from khai.core.cv.validation import digest

    harness, plan_id, jobs = _session_plan(tmp_path)
    flag = tmp_path / "go.flag"
    _study(harness, plan_id)
    _run(harness, plan_id, _decision(harness, plan_id)["step"], _blocking_source(flag), key="d1")
    trial = harness.service.study_status(plan_id)["study"]["active_trial"]
    sid = trial["session_id"]
    root = _bind(jobs, plan_id, trial)
    _reply(root, sid, 1)
    parked = _decision_for(harness, plan_id, "-turn-2")
    _turn(harness, plan_id, parked["step"], "next", key="d2", settings={"k": 2})

    # the crashed publish's file: the same immutable command the intent carries
    atomic_json(
        root / "next-2.json",
        check_session_command(
            {
                "schema_version": 1, "session_id": sid, "turn": 2,
                "request_digest": digest(
                    {"step": parked["step"], "turn": 2, "action": "next"}
                ),
                "settings": {"k": 2},
            },
            sid,
        ),
    )
    before = (root / "next-2.json").read_bytes()
    harness.service.reconcile()
    assert (root / "next-2.json").read_bytes() == before  # identical — never rewritten
    _reply(root, sid, 2)  # the intent was marked sent: its reply parks the next turn
    decision = _decision_for(harness, plan_id, "-turn-3")
    assert decision["step"].endswith("-turn-3")
    _turn(harness, plan_id, decision["step"], "close", key="d3")
    flag.write_text("go")
    _ended(harness, plan_id)


def test_a_conflicting_command_file_fails_closed(tmp_path):
    """A file already at the turn's name that is not this intent's command — a mailbox
    corrupt or commanded by another — fails closed: the study stops, no second write."""
    harness, plan_id, jobs = _session_plan(tmp_path)
    flag = tmp_path / "go.flag"
    _study(harness, plan_id)
    _run(harness, plan_id, _decision(harness, plan_id)["step"], _blocking_source(flag), key="d1")
    trial = harness.service.study_status(plan_id)["study"]["active_trial"]
    sid = trial["session_id"]
    root = _bind(jobs, plan_id, trial)
    _reply(root, sid, 1)
    parked = _decision_for(harness, plan_id, "-turn-2")
    _turn(harness, plan_id, parked["step"], "next", key="d2", settings={"k": 2})
    atomic_json(  # a foreign command at the intent's own file name
        root / "next-2.json",
        {"schema_version": 1, "session_id": sid, "turn": 2, "settings": {"k": 9}},
    )
    study = _drained(harness, plan_id, flag)
    assert study["state"] == "stopped"
    assert json.loads((root / "next-2.json").read_text())["settings"] == {"k": 9}


def test_a_binding_mismatch_fails_closed(tmp_path):
    """A ``binding.json`` that names anything but the approved trial — a bundle digest it
    never bound — fails closed: the study stops and the intent is never written."""
    harness, plan_id, jobs = _session_plan(tmp_path)
    flag = tmp_path / "go.flag"
    _study(harness, plan_id)
    _run(harness, plan_id, _decision(harness, plan_id)["step"], _blocking_source(flag), key="d1")
    trial = harness.service.study_status(plan_id)["study"]["active_trial"]
    sid = trial["session_id"]
    root = _bind(jobs, plan_id, trial)
    _reply(root, sid, 1)

    folder = jobs.parent / "code-sessions" / sid
    binding = json.loads((folder / "binding.json").read_text())
    binding["sha256"] = "f" * 64  # a bundle the approval never bound
    atomic_json(folder / "binding.json", binding)
    study = _drained(harness, plan_id, flag)
    assert study["state"] == "stopped"
    assert not (root / "next-2.json").exists()  # no decision ever parks on it


def test_a_reply_for_a_turn_never_sent_fails_closed(tmp_path):
    """Replies beyond the settings sent — a mailbox naming turns the host never commanded —
    fails closed: the study stops instead of treating the phantom as a turn."""
    harness, plan_id, jobs = _session_plan(tmp_path)
    flag = tmp_path / "go.flag"
    _study(harness, plan_id)
    _run(harness, plan_id, _decision(harness, plan_id)["step"], _blocking_source(flag), key="d1")
    trial = harness.service.study_status(plan_id)["study"]["active_trial"]
    sid = trial["session_id"]
    root = _bind(jobs, plan_id, trial)
    for turn in (1, 2, 3):  # one settings sent, three replies claimed
        _reply(root, sid, turn)
    study = _drained(harness, plan_id, flag)
    assert study["state"] == "stopped"
    assert not (root / "next-2.json").exists()


def test_a_repeated_settings_fails_closed(tmp_path):
    """A ``next`` whose settings were already sent — any earlier turn's, not only the
    last — is invalid like any malformed answer: rejected, the study fails closed."""
    harness, plan_id, jobs = _session_plan(tmp_path)
    flag = tmp_path / "go.flag"
    _study(harness, plan_id)
    _run(harness, plan_id, _decision(harness, plan_id)["step"], _blocking_source(flag), key="d1")
    trial = harness.service.study_status(plan_id)["study"]["active_trial"]
    root = _bind(jobs, plan_id, trial)
    _reply(root, trial["session_id"], 1)
    parked = _decision_for(harness, plan_id, "-turn-2")
    answered = _turn(harness, plan_id, parked["step"], "next", key="d2", settings={"k": 1})
    assert (answered["accepted"], answered["state"]) == (False, "stopping")
    study = _drained(harness, plan_id, flag)
    assert study["state"] == "stopped"
    [rejection] = study["rejections"]
    assert any("repeat" in reason for reason in rejection["reasons"])


def test_a_turn_step_tail_is_two_ascii_digits_at_most(tmp_path):
    """``-turn-<n>`` parses only a strict turn — two ascii digits, no padding, no unicode
    digits, no extras; anything else is no pending turn decision."""
    from khai.harness.cv.loop.service.study_sessions import parse_turn_step

    assert parse_turn_step("experiment-s-1-turn-2", "s", 1) == 2
    assert parse_turn_step("experiment-s-1-turn-16", "s", 1) == 16
    for step in (
        "experiment-s-1-turn-100",
        "experiment-s-1-turn-02",
        "experiment-s-1-turn-",
        "experiment-s-1-turn-٢",  # an arabic-indic digit, not an ascii one
        "experiment-s-1-turn-2x",
        "experiment-s-2-turn-1",  # another version's
        "experiment-t-1-turn-2",  # another study's
        "experiment-s-1",
    ):
        assert parse_turn_step(step, "s", 1) is None, step


def test_safe_file_names_and_inventory_digests(tmp_path, monkeypatch):
    """The inventory's names are canonical safe relatives — no separators that collapse,
    no control characters or ``:``, never over 256 — and an artifact's ``sha256`` is the
    64-hex the manifest holds, anything else filtered out."""
    from khai.harness.cv.loop.service.code import _safe_file_name

    for name in ("a.txt", "dir/b.bin", "a" * 256):
        assert _safe_file_name(name), name
    for name in (
        "", "/a", "a//b", "a/../b", "./a", "a\\b", "a:b", "a\x01b", "a\x7fb",
        "a" * 257, "..", "a/",
    ):
        assert not _safe_file_name(name), name

    harness, plan_id, _ = _session_plan(tmp_path)
    manifest = {
        "files": {
            "ok.txt": {"sha256": "a" * 64},
            "bad:name": {"sha256": "b" * 64},
            "nothex.txt": {"sha256": "not-a-digest"},
            "deep/../x": {"sha256": "c" * 64},
        }
    }
    monkeypatch.setattr(
        harness.service._code, "_workspace_manifest", lambda ref: manifest
    )
    view = harness.service._code.workspace_inventory(plan_id, 2)
    assert view["artifact_count"] == 4
    assert view["artifacts"] == [{"name": "ok.txt", "sha256": "a" * 64}]
