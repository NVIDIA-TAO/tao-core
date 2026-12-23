# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Durable decision fallback disclosure through session, status, progress and final delivery."""

import json
from types import SimpleNamespace

import pytest
from harness_support import SCENARIO, TASK_PROFILES, Harness, judgment

from khai.core.errors import ValidationError
from khai.harness.agents.decision_provenance import disclosure, summarize
from khai.harness.cv.execution.fake import ScriptedExecution
from khai.harness.cv.sessions.records import SessionRecords, SessionState
from khai.harness.cv.sessions.sessions import GearSessions


def _sessions_at(folder):
    """A GearSessions with only its record store and drive/run seams set (the driver is scripted)."""
    sessions = GearSessions.__new__(GearSessions)
    sessions._sessions = folder
    sessions._records = SessionRecords(folder, "gear")
    sessions._site = None
    return sessions

PROVENANCE = {
    "schema_version": 1,
    "source": "default",
    "fallback_policy": "use_default",
    "requested_model": {"provider": "configured", "name": "gear-model"},
    "reason": {"code": "provider_http_error", "status_code": 400, "provider_type": "invalid_request_error"},
}


def test_session_saves_fallback_reason_and_recovers_it_with_legacy_answers(tmp_path):
    sessions = _sessions_at(tmp_path)
    accepted, resumed = [], []
    sessions._runner = lambda *args: (
        SimpleNamespace(
            runner=SimpleNamespace(answer_decision=lambda *args, **kwargs: accepted.append(args))
        ),
        None,
    )
    sessions._drive = resumed.append
    sessions._save(
        "job",
        {
            "state": SessionState.AWAITING_DECISION,
            "job": {},
            "run_id": "run",
            "decision": {"step": "routing", "point": "routing"},
            "decisions": [{"step": "legacy", "point": "routing", "answered_by": "default"}],
        },
    )
    sessions.answer_decision("job", "routing", {"route": "mine"}, "default", PROVENANCE)
    reopened = _sessions_at(tmp_path)
    reopened._run_of = lambda record: None
    history = reopened.decision_history("job")
    assert history[-1]["provenance"] == PROVENANCE
    assert reopened.progress("job")["decisions"] == history
    assert len(history) == 2 and accepted == [("run", "routing", {"route": "mine"})] and resumed == ["job"]
    notice = disclosure(summarize(history))
    assert "2 gear decision(s) used deterministic defaults" in notice
    assert "reason not recorded" in notice and "HTTP 400" in notice and "configured/gear-model" in notice


class DecidingExecution(ScriptedExecution):
    def __init__(self):
        super().__init__({**SCENARIO, "polls_to_finish": 2}, TASK_PROFILES)
        self.answers = {}

    def pending_decision(self, job_id):
        count = len(self.answers.get(job_id, []))
        return {"step": f"routing{count + 1}"} if count < 4 else None

    def answer_decision(self, job_id, step, answer, answered_by, provenance=None):
        self.answers.setdefault(job_id, []).append(
            {"step": step, "point": "routing", "answered_by": answered_by, "provenance": provenance}
        )

    def decision_history(self, job_id):
        return self.answers.get(job_id, [])


def test_service_keeps_every_default_in_status_progress_and_final_delivery(tmp_path):
    harness = Harness(tmp_path)
    execution = DecidingExecution()
    harness.reopen(execution)
    plan_id = harness.create()
    harness.service.reconcile()
    decision = {
        "step": "routing1",
        "answer": {"route": "mine"},
        "answered_by": "default",
        "provenance": PROVENANCE,
    }
    response = harness.service.answer_decision("answer-1", plan_id, decision)
    assert harness.service.answer_decision("answer-1", plan_id, decision) == response
    for number in range(2, 5):
        harness.service.answer_decision(f"answer-{number}", plan_id, {**decision, "step": f"routing{number}"})
    summary = harness.service.status(plan_id)["decision_provenance"]
    assert summary["default_decisions"] == 4 and summary["llm_decisions"] == 0
    assert summary["decisions"][0]["provenance"] == PROVENANCE
    directory = tmp_path / "work" / plan_id / "delivery"
    # Reopening the service still reads all previously accepted answers.
    harness.reopen(execution)
    assert harness.service.status(plan_id)["decision_provenance"] == summary
    for _ in range(30):
        harness.service.reconcile()
        status = harness.service.status(plan_id)
        if status["next"] == "decide":
            break
    progress = next(item for item in harness.service.queue()["to_report"] if item["event"] == "progress")
    assert "deterministic defaults" in progress["text"] and "HTTP 400" in progress["text"]
    harness.service.finish(
        "finish", plan_id, {"kind": "exhausted", "judgment": judgment(status), "reason": "done"}
    )
    final = json.loads((directory / "report.json").read_text())
    assert final["provenance"]["decision_provenance"] == summary
    assert "deterministic defaults" in (directory / "report.md").read_text()
    ended = next(item for item in harness.service.queue()["to_report"] if item["event"] == "ended")
    assert "configured/gear-model" in ended["text"] and "policy use_default" in ended["text"]
    for number in range(1, 5):
        assert f"routing{number}" in ended["text"] and f"routing{number}" in progress["text"]


@pytest.mark.parametrize(
    "provenance",
    [
        {**PROVENANCE, "reason": {"code": "PRIVATE_KEY"}},
        {**PROVENANCE, "reason": {"code": "provider_http_error", "message": "PRIVATE_BODY"}},
        {**PROVENANCE, "source": "llm"},
        {**PROVENANCE, "schema_version": 2},
    ],
)
def test_service_rejects_unsafe_or_inconsistent_provenance_before_answering(tmp_path, provenance):
    harness = Harness(tmp_path)
    execution = DecidingExecution()
    harness.reopen(execution)
    plan_id = harness.create()
    harness.service.reconcile()
    with pytest.raises(ValidationError):
        harness.service.answer_decision(
            "answer",
            plan_id,
            {
                "step": "routing",
                "answer": {},
                "answered_by": "default",
                "provenance": provenance,
            },
        )
    assert execution.answers == {}


def test_report_io_failure_cannot_invalidate_an_accepted_decision_receipt(tmp_path, monkeypatch):
    harness = Harness(tmp_path)
    execution = DecidingExecution()
    harness.reopen(execution)
    plan_id = harness.create()
    harness.service.reconcile()

    def unavailable_report(*args):
        raise OSError("report disk unavailable")

    monkeypatch.setattr(harness.service._run_records, "write", unavailable_report)
    decision = {"step": "routing1", "answer": {}, "answered_by": "default", "provenance": PROVENANCE}
    accepted = harness.service.answer_decision("same-request", plan_id, decision)
    assert harness.service.answer_decision("same-request", plan_id, decision) == accepted
    assert sum(len(items) for items in execution.answers.values()) == 1


def test_engine_acceptance_recovers_provenance_after_session_receipt_write_failure(tmp_path, monkeypatch):
    sessions = _sessions_at(tmp_path)
    sessions._save(
        "job",
        {
            "state": SessionState.AWAITING_DECISION,
            "job": {},
            "run_id": "run",
            "decision": {"step": "routing", "point": "routing"},
        },
    )
    run = {"steps": {"routing": {"status": "awaiting_review"}}}
    effects, resumed = [], []
    reference = {"uri": "artifact://answer"}

    def accept(run_id, step, answer, *, metadata):
        effects.append(dict(answer))
        run["steps"][step] = {
            "status": "pending",
            "decision": reference,
            "decision_metadata": [{"decision": reference, "metadata": metadata}],
        }

    sessions._runner = lambda *args: (SimpleNamespace(runner=SimpleNamespace(answer_decision=accept)), None)
    sessions._drive = resumed.append

    def disk_failure(*args):
        raise OSError("session receipt unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(sessions, "_save", disk_failure)
        with pytest.raises(OSError):
            sessions.answer_decision("job", "routing", {"route": "mine"}, "default", PROVENANCE)
    assert effects == [{"route": "mine"}] and resumed == []
    # A reopened session reads the authoritative engine receipt before advancing work.
    reopened = _sessions_at(tmp_path)
    reopened._run_of = lambda record: run
    reopened._drive = resumed.append
    assert reopened.decision_history("job")[0]["provenance"] == PROVENANCE
    assert reopened.pending_decision("job") is None
    assert reopened._load("job")["decisions"][0]["provenance"] == PROVENANCE
    reopened.status("job")
    assert len(effects) == 1 and resumed == ["job"]
