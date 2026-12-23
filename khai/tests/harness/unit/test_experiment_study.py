# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The bounded experiment studies of an idle task plan (``khai.experiment.v1``) end to end on the
scripted Jobs.

``study-propose`` previews a study over the one succeeded ``run_code`` stage its ``from_stage``
pins and ``study-approve`` starts it ``deciding`` — the plan's ``status`` then parks it on a
``gear_decision`` (an ``experiment-<study>-<version>`` step) that ``decision-answer`` feeds back;
each ``run`` starts a real sandboxed ``run_code`` trial on CPU over the pinned workspace:

* a trial's own error (``code_candidate_failed``, e.g. its ``TypeError``) is evidence for the
  next decision — the study decides again, never fails the plan — while an end outside its
  code (a plan-failing code, a generic ``op_failed``, the wall time, a stop) ends the study
  ``failed``/``exhausted``/``stopped``;
* a default answer is only the recommendation — a stop; a malformed or identical-source ``run``
  is a rejection counting toward the failure bound, never an infinite re-wake;
* while a study is pending the plan's follow-ups, code runs, replan and close are refused
  (``study_active``), its ``idle_days`` timeout waits and the queue keeps it executing — with
  no executor lease (approval released it, so the scheduler picks it up again);
* a trial's workspace stays evidence: ``from_stage``/``of`` of another run never resolves it
  (``study_evidence_only``), and a study never pins one (``study_evidence_only`` at propose).
"""

import threading
import time
from dataclasses import replace
from typing import Any

import pytest
from harness_session_support import (
    METRIC,
    SessionHarness,
    data,
    stage_request,
)
from test_code_bundles import ANALYSIS
from test_task_plans import _idle_task_plan

from khai.core.errors import KhaiError
from khai.harness.cv.loop.service import CvService
from khai.harness.cv.loop.service.experiments import STUDY_ANSWER_SCHEMA
from khai.harness.cv.loop.store import LoopStore

INSPECT = (
    "import json\n\n\n"
    "class Work:\n"
    "    def run(self, inputs, outputs):\n"
    "        names = sorted(inputs)\n"
    "        (outputs / 'seen.json').write_text(json.dumps(names))\n"
    "        return {'inputs': names}\n"
)
BROKEN = "class Work:\n    def run(self, inputs, outputs):\n        return {'sum': 1 + 'x'}\n"
FIXED = (
    "import json\n\n\n"
    "class Work:\n"
    "    def run(self, inputs, outputs):\n"
    "        (outputs / 'rows.json').write_text(json.dumps({'rows': 2}))\n"
    "        return {'rows': 2}\n"
)
INFRA = (
    "from khai.core.errors import ValidationError\n\n\n"
    "class Work:\n"
    "    def run(self, inputs, outputs):\n"
    "        raise ValidationError('site_input_invalid', 'the input could not be read')\n"
)
OBJECTIVE = "Measure the workspace's files"


def code(error) -> str:
    return error.value.code


def _study_plan(tmp_path) -> tuple[Any, str]:
    """An idle task plan with a succeeded analysis ``run_code`` stage at position 2 — the
    workspace a study pins."""
    harness, plan_id, _ = _idle_task_plan(tmp_path)
    sha256 = harness.service.propose_code("c1", ANALYSIS)["sha256"]
    harness.service.run_code("r1", plan_id, sha256, None, None, "count the export")
    harness.run_stage(plan_id)
    return harness, plan_id


def _propose(harness, plan_id: str, key: str = "s1", **fields) -> dict[str, Any]:
    arguments = {
        "objective": OBJECTIVE,
        "from_stage": 2,
        "max_trials": 3,
        "max_failed_trials": 2,
        "wall_s": 300,
        **fields,
    }
    return harness.service.propose_study(key, plan_id, **arguments)


def _study(harness, plan_id: str, key: str = "a1", **fields) -> dict[str, Any]:
    """A proposed and approved study (``deciding``) on ``plan_id``."""
    proposed = _propose(harness, plan_id, key=f"p-{key}", **fields)
    return harness.service.approve_study(key, plan_id, proposed["digest"])


def _decision(harness, plan_id: str) -> dict[str, Any]:
    """The study decision the plan's ``status`` parks it on."""
    status = harness.service.status(plan_id)
    assert status["next"] == "gear_decision", status
    decision = status["decision"]
    assert (decision["point"], decision["recommendation"]) == (
        "experiment", {"action": "stop", "reason": "No agent decision"}
    )
    assert decision["answer_schema"] == STUDY_ANSWER_SCHEMA
    return decision


def _second_service(harness, tmp_path) -> CvService:
    """A second service on the same store file: its own connection, shared on-disk state."""
    ports = replace(harness.service._ports, store=LoopStore(tmp_path / "loop.sqlite"))
    return CvService(ports, tmp_path / "work")


def _run(harness, plan_id: str, step: str, source: str, key: str = "d1", reason="a trial") -> dict:
    """Feed a ``run`` answer to the study's parked ``step``."""
    return harness.service.answer_decision(
        key,
        plan_id,
        {"step": step, "answered_by": "agent",
         "answer": {"action": "run", "reason": reason, "source": source}},
    )


def _stop(harness, plan_id: str, step: str, key: str = "d2", answered_by="agent") -> dict:
    """Feed a ``stop`` answer to the study's parked ``step``."""
    return harness.service.answer_decision(
        key,
        plan_id,
        {"step": step, "answered_by": answered_by,
         "answer": {"action": "stop", "reason": "the objective is met"}},
    )


def test_a_study_is_previewed_approved_and_parked_on_a_decision(tmp_path):
    """``propose_study`` keeps a ``proposed`` study with its scope and digest; ``approve_study``
    revalidates it, starts ``deciding`` and releases the idle plan's executor lease — the queue
    lists the plan ``executing`` unleased and ``status`` parks it on the study's
    ``gear_decision`` (step, question, context, answer schema, stop recommendation)."""
    harness, plan_id = _study_plan(tmp_path)
    proposed = _propose(harness, plan_id)
    assert (proposed["state"], proposed["plan_id"]) == ("proposed", plan_id)
    scope = proposed["scope"]
    assert scope["schema"] == "khai.experiment.v1"
    assert (
        scope["objective"], scope["from_stage"], scope["max_trials"],
        scope["max_failed_trials"], scope["wall_s"], scope["gpu"],
    ) == (OBJECTIVE, 2, 3, 2, 300, 0)
    assert scope["owner"] and scope["attempt"] and scope["revision"]
    assert scope["workspace_sha256"]
    # a repeat previews a new digest; the pending preview is superseded, never approved twice
    again = harness.service.propose_study("s2", plan_id, objective=OBJECTIVE, from_stage=2,
                                        max_trials=3, max_failed_trials=2, wall_s=300)
    assert again["digest"] != proposed["digest"]
    # the superseded preview stays as history, its active slot freed — never deleted
    assert [
        (study.study_id, study.state)
        for study in harness.service._state.store.studies(plan_id)
    ] == [(proposed["study_id"], "superseded"), (again["study_id"], "proposed")]

    approved = harness.service.approve_study("a1", plan_id, again["digest"])
    assert (approved["state"], approved["study_id"]) == ("deciding", again["study_id"])
    assert harness.service.approve_study("a1", plan_id, again["digest"]) == approved  # idempotent

    status = harness.service.status(plan_id)
    decision = _decision(harness, plan_id)
    study_id = again["study_id"]
    assert decision["step"] == f"experiment-{study_id}-{status['decision']['step'].rsplit('-', 1)[-1]}"
    assert decision["step"].startswith(f"experiment-{study_id}-")
    assert decision["question"].startswith("Prototype an analysis in Python")
    context = decision["context"]
    assert (context["objective"], context["from_stage"]) == (OBJECTIVE, 2)
    assert (context["trials"], context["remaining_trials"]) == ([], 3)
    assert context["previous_source"] is None and context["workspace_sha256"]
    assert status["active"]["attempt"] == 1 and status["active"]["study"] == study_id

    # the plan holds no executor slot while it waits on the study, and the queue knows it runs
    [entry] = [own for own in harness.service.queue()["executing"] if own["plan_id"] == plan_id]
    assert (entry["status"], entry["executor_id"], entry["leased"]) == ("idle", None, False)
    assert plan_id not in [own["plan_id"] for own in harness.service.queue()["commands"]]


def test_a_run_answer_starts_a_trial_and_a_stop_completes_the_study(tmp_path):
    """A ``run`` answer claims the decision, proposes the trial's immutable bundle revision and
    runs it as a real ``run_code`` stage (``gpu: 0``) over the pinned workspace; its end moves
    the study back to ``deciding`` with the trial recorded, a ``stop`` answer ends it
    ``completed``."""
    harness, plan_id = _study_plan(tmp_path)
    _study(harness, plan_id)
    step = _decision(harness, plan_id)["step"]

    started = _run(harness, plan_id, step, INSPECT)
    assert (started["accepted"], started["state"]) == (True, "running")
    assert started["trial"]["stage"] == 3

    harness.run_stage(plan_id)
    stage = harness.stage(plan_id)["stages"][-1]
    assert (stage["workflow"], stage["status"]) == ("run_code", "succeeded")
    study = harness.service.study_status(plan_id)["study"]
    assert study["state"] == "deciding"
    [trial] = study["trials"]
    assert (trial["stage"], trial["status"]) == (3, "succeeded")
    assert trial["sha256"] and "inputs" in str(trial["summary"])

    # the CAS step moved: an answer to the claimed step is nothing pending, the same key is the
    # first response
    with pytest.raises(KhaiError) as raised:
        _run(harness, plan_id, step, INSPECT, key="d2")
    assert code(raised) == "decision_not_pending"
    assert _run(harness, plan_id, step, INSPECT, key="d1") == started

    step = _decision(harness, plan_id)["step"]
    stopped = _stop(harness, plan_id, step)
    assert stopped["state"] == "completed"
    study = harness.service.study_status(plan_id)["study"]
    assert study["state"] == "completed" and "objective" in str(study["result"])
    # the study ended: the plan idles again, no decision is parked and the queue lets it go
    assert harness.service.status(plan_id)["next"] != "gear_decision"
    assert plan_id not in [own["plan_id"] for own in harness.service.queue()["executing"]]


def test_a_failed_trial_is_evidence_and_the_next_source_continues_the_study(tmp_path):
    """The trial's own ``TypeError`` (``code_candidate_failed`` — a candidate error) is recorded
    on the study, not the plan: it decides again, the corrected source runs as a new revision
    naming the failed bundle its parent, and the study completes on ``stop``."""
    harness, plan_id = _study_plan(tmp_path)
    _study(harness, plan_id)

    _run(harness, plan_id, _decision(harness, plan_id)["step"], BROKEN, key="d1")
    harness.run_stage(plan_id)
    study = harness.service.study_status(plan_id)["study"]
    assert study["state"] == "deciding"  # the trial's error is evidence, not the plan's end
    assert harness.service.status(plan_id)["status"] == "idle"
    [trial] = study["trials"]
    assert (trial["status"], trial["error_code"]) == ("failed", "code_candidate_failed")
    assert "TypeError" in trial["error"]

    context = _decision(harness, plan_id)["context"]
    assert context["trials"][0]["error_code"] == "code_candidate_failed"
    assert context["previous_source"] == BROKEN

    _run(harness, plan_id, _decision(harness, plan_id)["step"], FIXED, key="d2")
    harness.run_stage(plan_id)
    study = harness.service.study_status(plan_id)["study"]
    first, second = study["trials"]
    assert second["status"] == "succeeded" and second["sha256"] != first["sha256"]
    lineage = harness.service.read_code(second["sha256"])["lineage"]
    assert (lineage["parent"], lineage["author"]) == (first["sha256"], "agent")

    stopped = _stop(harness, plan_id, _decision(harness, plan_id)["step"], key="d3")
    assert stopped["state"] == "completed"


def test_a_default_answer_is_only_the_recommendation(tmp_path):
    """A fallback answer (``answered_by: default``) may only be the recommendation — a stop,
    which ends the study ``stopped``, never ``completed``: a fallback never claims the work is
    done; a ``run`` under it is a rejection, never a granted trial."""
    harness, plan_id = _study_plan(tmp_path)
    _study(harness, plan_id)
    step = _decision(harness, plan_id)["step"]

    refused = _run(harness, plan_id, step, INSPECT, key="d1")
    assert refused["accepted"] is True  # an agent's run is granted; the default's never is

    harness.run_stage(plan_id)
    step = _decision(harness, plan_id)["step"]
    rejected = _stop(harness, plan_id, step, key="d2", answered_by="default")
    assert rejected["state"] == "stopped"  # the fallback's stop ends the study, not as done
    study = harness.service.study_status(plan_id)["study"]
    assert study["state"] == "stopped"
    assert (study["result"]["answered_by"], study["result"]["step"]) == ("default", step)


def test_a_default_run_is_a_rejection_not_a_grant(tmp_path):
    harness, plan_id = _study_plan(tmp_path)
    _study(harness, plan_id)
    step = _decision(harness, plan_id)["step"]

    rejected = harness.service.answer_decision(
        "d1", plan_id,
        {"step": step, "answered_by": "default",
         "answer": {"action": "run", "reason": "try", "source": INSPECT}},
    )
    assert rejected["accepted"] is False and rejected["state"] == "deciding"
    study = harness.service.study_status(plan_id)["study"]
    assert study["state"] == "deciding" and study["rejections"]
    assert harness.service.status(plan_id)["next"] == "gear_decision"  # it decides again, not re-run


def test_a_malformed_or_repeated_answer_is_a_rejection_at_the_failure_bound(tmp_path):
    """A malformed answer and an identical-source ``run`` are recorded rejections — each toward
    ``max_failed_trials`` — ending the study ``failed`` at the bound, never an infinite re-wake."""
    harness, plan_id = _study_plan(tmp_path)
    _study(harness, plan_id, max_failed_trials=2)

    # malformed: no valid action
    rejected = harness.service.answer_decision(
        "d1", plan_id,
        {"step": _decision(harness, plan_id)["step"], "answered_by": "agent",
         "answer": {"action": "run", "reason": "no source"}},
    )
    assert (rejected["accepted"], rejected["state"]) == (False, "deciding")
    assert harness.service.study_status(plan_id)["study"]["rejections"]

    # identical source: the previous trial's source repeated is refused deterministically
    _run(harness, plan_id, _decision(harness, plan_id)["step"], INSPECT, key="d2")
    harness.run_stage(plan_id)
    rejected = _run(harness, plan_id, _decision(harness, plan_id)["step"], INSPECT, key="d3")
    assert (rejected["accepted"], rejected["state"]) == (False, "failed")
    study = harness.service.study_status(plan_id)["study"]
    assert study["state"] == "failed" and len(study["rejections"]) == 2
    assert [trial["status"] for trial in study["trials"]] == ["succeeded"]


def test_an_infra_end_is_never_a_candidates(tmp_path):
    """A trial stage failing outside its code (a plan-failing code) ends the study ``failed``
    and the plan takes its normal outcome — infra failures are never recoverable evidence."""
    harness, plan_id = _study_plan(tmp_path)
    _study(harness, plan_id)

    _run(harness, plan_id, _decision(harness, plan_id)["step"], INFRA, key="d1")
    harness.run_stage(plan_id)
    assert harness.service.study_status(plan_id)["study"]["state"] == "failed"
    assert harness.service.status(plan_id)["status"] == "failed"


def test_the_wall_time_ends_a_deciding_study_exhausted(tmp_path, monkeypatch):
    """Past ``wall_s`` a pending decision answers nothing: the next reconcile ends the study
    ``exhausted`` and no decision stays parked."""
    harness, plan_id = _study_plan(tmp_path)
    _study(harness, plan_id, wall_s=1)
    _decision(harness, plan_id)

    later = time.time() + 5
    monkeypatch.setattr(harness.service._state, "clock", lambda: later)
    harness.service.reconcile()
    assert harness.service.study_status(plan_id)["study"]["state"] == "exhausted"
    status = harness.service.status(plan_id)
    assert status["next"] != "gear_decision" and status["status"] == "idle"

    # and an answer late to the decision is refused the same way
    _study(harness, plan_id, key="a2", wall_s=1)
    step = _decision(harness, plan_id)["step"]
    monkeypatch.setattr(harness.service._state, "clock", lambda: later + 10)
    with pytest.raises(KhaiError) as raised:
        _run(harness, plan_id, step, INSPECT, key="d9")
    assert code(raised) == "decision_not_pending"
    harness.service.reconcile()  # the reconcile ends the timed-out study
    assert harness.service.study_status(plan_id)["study"]["state"] == "exhausted"


def test_the_trial_bound_ends_the_study_exhausted(tmp_path):
    """``max_trials`` spent ends the study ``exhausted`` after the last trial's stage."""
    harness, plan_id = _study_plan(tmp_path)
    _study(harness, plan_id, max_trials=1, max_failed_trials=1)

    _run(harness, plan_id, _decision(harness, plan_id)["step"], INSPECT, key="d1")
    harness.run_stage(plan_id)
    study = harness.service.study_status(plan_id)["study"]
    assert study["state"] == "exhausted" and len(study["trials"]) == 1


def test_a_pending_study_refuses_the_plans_other_commands(tmp_path):
    """While a study is pending the plan's manual follow-ups, code runs, replan and close are
    refused ``study_active`` — the study owns the plan's next moves."""
    harness, plan_id = _study_plan(tmp_path)
    _study(harness, plan_id)
    sha256 = harness.service.propose_code("c2", ANALYSIS)["sha256"]

    for act in (
        lambda: harness.service.run_code("r2", plan_id, sha256, None, None, "outside the study"),
        lambda: harness.service.propose_follow_up(
            "f1", plan_id, {"workflow": {"step": "export"}}, "outside the study"
        ),
        lambda: harness.service.close("k1", plan_id, "done"),
        lambda: harness.service.replan("p1", plan_id, {"budget": {"gpu_hours": 4}}, "changed"),
        lambda: harness.service.propose_study(
            "s9", plan_id, OBJECTIVE, 2, 2, 1, 60
        ),
    ):
        with pytest.raises(KhaiError) as raised:
            act()
        assert code(raised) == "study_active"


def test_study_proposals_and_approvals_are_checked(tmp_path):
    """The scope's bounds are strict (``invalid_arguments``), ``from_stage`` is a succeeded
    ``run_code`` stage (``from_stage_slot_missing``/``from_stage_unknown``), the plan is idle
    with its latest stage succeeded, and the approval names the exact preview's digest."""
    harness, plan_id, _ = _idle_task_plan(tmp_path)
    with pytest.raises(KhaiError) as raised:  # no run_code stage to pin
        _propose(harness, plan_id)
    assert code(raised) == "from_stage_unknown"

    harness.service.propose_code("c1", ANALYSIS)
    sha256 = harness.service.read_code()["bundles"][0]["sha256"]
    harness.service.run_code("r1", plan_id, sha256, None, None, "count")
    harness.run_stage(plan_id)

    for arguments in (
        {"objective": ""},
        {"objective": "  "},
        {"max_trials": 0},
        {"max_trials": 17},
        {"max_trials": True},
        {"max_failed_trials": 0},
        {"max_failed_trials": 4},  # above max_trials (3)
        {"wall_s": 0},
        {"wall_s": 1801},
        {"from_stage": 0},
        {"from_stage": 1},  # the export stage is no run_code stage
        {"from_stage": "2"},
    ):
        with pytest.raises(KhaiError) as raised:
            _propose(harness, plan_id, **arguments)
        assert code(raised) in ("invalid_arguments", "from_stage_slot_missing"), arguments

    with pytest.raises(KhaiError) as raised:
        harness.service.approve_study("a0", plan_id, "0" * 64)
    assert code(raised) == "no_pending_study"
    proposed = _propose(harness, plan_id)
    for wrong in ("0" * 64, proposed["digest"].upper()):
        with pytest.raises(KhaiError) as raised:
            harness.service.approve_study("a1", plan_id, wrong)
        assert code(raised) == "study_digest_mismatch"


def test_an_approval_revalidates_the_scope_it_named(tmp_path):
    """A change between propose and approve makes the digest stale: a follow-up written after
    the preview moved the plan's revision, so the approval is refused ``study_scope_stale``."""
    harness, plan_id = _study_plan(tmp_path)
    proposed = _propose(harness, plan_id)
    harness.service.propose_follow_up("f1", plan_id, {"workflow": {"step": "export"}}, "again")
    harness.service.approve_follow_up("f2", plan_id)
    harness.run_stage(plan_id)

    with pytest.raises(KhaiError) as raised:
        harness.service.approve_study("a1", plan_id, proposed["digest"])
    assert code(raised) == "study_scope_stale"


def test_a_study_runs_at_most_its_plans_remaining_code_runs(tmp_path, monkeypatch):
    """``max_trials`` above the plan's remaining ``code.automatic_runs`` is refused at propose
    and re-checked at approve — a study never spends a run it was not given."""
    harness, plan_id = _study_plan(tmp_path)
    monkeypatch.setitem(harness.service._state.context.defaults["code"], "automatic_runs", 3)
    with pytest.raises(KhaiError) as raised:
        _propose(harness, plan_id, max_trials=3)  # one run already spent on the workspace stage
    assert code(raised) == "code_runs_exhausted"
    proposed = _propose(harness, plan_id, max_trials=2)
    monkeypatch.setitem(harness.service._state.context.defaults["code"], "automatic_runs", 1)
    with pytest.raises(KhaiError) as raised:
        harness.service.approve_study("a1", plan_id, proposed["digest"])
    assert code(raised) == "code_runs_exhausted"


def test_a_stop_revokes_and_drains_a_running_trial(tmp_path):
    """``study-stop`` while deciding ends it ``stopped`` at once; while a trial runs it stays
    ``stopping`` and drains through the stage's end — never reported ended early."""
    harness, plan_id = _study_plan(tmp_path)
    _study(harness, plan_id)
    stopped = harness.service.stop_study("k1", plan_id)
    assert stopped["state"] == "stopped"
    assert harness.service.study_status(plan_id)["study"]["state"] == "stopped"
    with pytest.raises(KhaiError) as raised:
        harness.service.stop_study("k2", plan_id)
    assert code(raised) == "no_active_study"

    _study(harness, plan_id, key="a2")
    _run(harness, plan_id, _decision(harness, plan_id)["step"], INSPECT, key="d1")
    stopping = harness.service.stop_study("k3", plan_id)
    assert stopping["state"] == "stopping"
    harness.run_stage(plan_id)
    assert harness.service.study_status(plan_id)["study"]["state"] == "stopped"
    assert harness.service.status(plan_id)["status"] == "idle"


def test_a_stopped_plan_ends_its_deciding_study(tmp_path):
    """The plan's own stop ends a study still parked on a decision — nothing left deciding on a
    stopped plan."""
    harness, plan_id = _study_plan(tmp_path)
    _study(harness, plan_id)
    _decision(harness, plan_id)

    harness.service.stop("k1", plan_id, "user asked")
    harness.service.reconcile()
    assert harness.service.study_status(plan_id)["study"]["state"] == "stopped"
    assert harness.service.status(plan_id)["status"] == "stopped"


def test_a_reopened_service_sees_the_pending_decision(tmp_path):
    """A service rebuilt on the same store finds the study and its parked decision — nothing of
    the study lives outside the store."""
    harness, plan_id = _study_plan(tmp_path)
    _study(harness, plan_id)
    step = _decision(harness, plan_id)["step"]

    reopened = CvService(harness.service._ports, tmp_path / "work")
    status = reopened.status(plan_id)
    assert status["next"] == "gear_decision" and status["decision"]["step"] == step
    assert reopened.study_status(plan_id)["study"]["state"] == "deciding"
    started = reopened.answer_decision(
        "d1", plan_id,
        {"step": step, "answered_by": "agent",
         "answer": {"action": "run", "reason": "after a restart", "source": INSPECT}},
    )
    assert started["accepted"] is True
    harness.run_stage(plan_id)
    assert reopened.study_status(plan_id)["study"]["state"] == "deciding"


def test_a_pending_study_holds_the_plan_past_idle_days(tmp_path, monkeypatch):
    """An idle plan with a pending study is never closed by ``idle_days``."""
    harness, plan_id = _study_plan(tmp_path)
    _study(harness, plan_id)
    days = harness.service._state.context.defaults["planner"]["plan"]["idle_days"]
    monkeypatch.setattr(
        harness.service._state, "clock", lambda: time.time() + (days + 1) * 86400
    )
    harness.service.reconcile()
    assert harness.service.status(plan_id)["status"] == "idle"  # the study holds it, not the clock


def test_a_study_stage_never_feeds_another_run(tmp_path):
    """A trial stage's workspace is evidence: naming it ``from_stage`` or pinning a second
    study on it refuses ``study_evidence_only``; a slot read (``of``) skips it for the last
    non-study stage that gave the slot."""
    harness, plan_id = _study_plan(tmp_path)
    _study(harness, plan_id, max_trials=1, max_failed_trials=1)
    _run(harness, plan_id, _decision(harness, plan_id)["step"], INSPECT, key="d1")
    harness.run_stage(plan_id)  # the trial is stage 3, exhausted by max_trials=1
    assert harness.service.study_status(plan_id)["study"]["state"] == "exhausted"

    sha256 = harness.service.propose_code("c2", ANALYSIS)["sha256"]
    for act in (
        lambda: harness.service.run_code("r2", plan_id, sha256, None, None, "read it", from_stage=3),
        lambda: harness.service.propose_study("s9", plan_id, OBJECTIVE, 3, 1, 1, 60),
    ):
        with pytest.raises(KhaiError) as raised:
            act()
        assert code(raised) == "study_evidence_only"

    # ``of`` names the slot, not the stage: it resolves past the trial to stage 2's workspace
    harness.service.run_code("r3", plan_id, sha256, "code_workspace", None, "read it")
    harness.run_stage(plan_id)
    assert harness.stage(plan_id)["stages"][-1]["status"] == "succeeded"


def test_legacy_task_plans_are_unchanged(tmp_path):
    """A task plan without a study follows up and closes exactly as before — the guards pass
    when no study is pending."""
    harness, plan_id, _ = _idle_task_plan(tmp_path)
    assert harness.service.study_status(plan_id) == {"plan_id": plan_id, "study": None}
    preview = harness.service.propose_follow_up(
        "f1", plan_id, {"workflow": {"step": "export"}}, "again"
    )
    assert preview["follow_up"]["gear"]
    harness.service.approve_follow_up("f2", plan_id)
    harness.run_stage(plan_id)
    closed = harness.service.close("k1", plan_id, "done")
    assert closed["status"] == "completed"


def test_a_stop_drains_a_running_trial_before_it_dispatches(tmp_path):
    """``study-stop`` while a trial's stage is running keeps the study ``stopping`` until the
    stage ends — the reconcile drains it, submitting nothing pending (no new ``run_code`` Job),
    records the trial's real ``cancelled`` end and only then ends the study ``stopped``; the
    plan idles, its own lifecycle untouched."""
    harness, plan_id = _study_plan(tmp_path)
    _study(harness, plan_id)
    _run(harness, plan_id, _decision(harness, plan_id)["step"], INSPECT, key="d1")
    assert harness.service.status(plan_id)["status"] == "running"

    stopping = harness.service.stop_study("k1", plan_id)
    assert stopping["state"] == "stopping"  # an acknowledgement, never terminal confirmation

    harness.run_stage(plan_id)
    assert harness.site.ran.count("run_code") == 1  # only the pinned workspace stage ran
    study = harness.service.study_status(plan_id)["study"]
    assert study["state"] == "stopped"
    [trial] = study["trials"]
    assert (trial["status"], study["active_trial"]) == ("cancelled", None)
    assert harness.service.status(plan_id)["status"] == "idle"


def test_the_wall_time_drains_a_trial_in_flight(tmp_path, monkeypatch):
    """Past ``wall_s`` while a trial runs, the reconcile drains its stage (``exhausted``)
    instead of advancing it — the trial's ``cancelled`` end is recorded and the plan idles."""
    harness, plan_id = _study_plan(tmp_path)
    _study(harness, plan_id, wall_s=300)
    _run(harness, plan_id, _decision(harness, plan_id)["step"], INSPECT, key="d1")

    monkeypatch.setattr(harness.service._state, "clock", lambda: time.time() + 400)
    harness.run_stage(plan_id)
    assert harness.site.ran.count("run_code") == 1
    study = harness.service.study_status(plan_id)["study"]
    assert study["state"] == "exhausted"
    [trial] = study["trials"]
    assert (trial["status"], study["active_trial"]) == ("cancelled", None)
    assert harness.service.status(plan_id)["status"] == "idle"


def test_an_infra_trial_is_recorded_and_never_recovered(tmp_path):
    """A trial ending outside its code records its real ``failed`` status and error code, clears
    the active trial, ends the study ``failed`` and the plan takes its normal outcome — infra
    ends are never recoverable evidence and never auto-resumed inside the study."""
    harness, plan_id = _study_plan(tmp_path)
    _study(harness, plan_id)

    _run(harness, plan_id, _decision(harness, plan_id)["step"], INFRA, key="d1")
    harness.run_stage(plan_id)
    study = harness.service.study_status(plan_id)["study"]
    assert study["state"] == "failed"
    [trial] = study["trials"]
    assert (trial["status"], trial["error_code"]) == ("failed", "site_input_invalid")
    assert study["active_trial"] is None
    assert harness.service.status(plan_id)["status"] == "failed"


def test_a_generic_op_failed_is_never_a_candidate(tmp_path):
    """A generic ``op_failed`` — the code manifest and storage ends also carry — ends the study
    ``failed`` like any infra end: only the typed ``code_candidate_failed`` is evidence."""
    source = (
        "from khai.core.errors import KhaiError\n\n\n"
        "class Work:\n"
        "    def run(self, inputs, outputs):\n"
        "        raise KhaiError('op_failed', 'the store could not publish')\n"
    )
    harness, plan_id = _study_plan(tmp_path)
    _study(harness, plan_id)

    _run(harness, plan_id, _decision(harness, plan_id)["step"], source, key="d1")
    harness.run_stage(plan_id)
    study = harness.service.study_status(plan_id)["study"]
    assert study["state"] == "failed"
    [trial] = study["trials"]
    assert (trial["status"], trial["error_code"]) == ("failed", "op_failed")
    assert harness.service.status(plan_id)["status"] == "failed"


def test_the_same_answer_from_two_services_spends_one_trial(tmp_path):
    """Two services on the same store answering the parked decision under one idempotency key
    commit one trial and one charge: ``_once``'s ``BEGIN IMMEDIATE`` makes the stored response
    read atomic with the claim — the loser waits, then returns the winner's response."""
    harness, plan_id = _study_plan(tmp_path)
    _study(harness, plan_id)
    step = _decision(harness, plan_id)["step"]
    other = _second_service(harness, tmp_path)
    decision = {
        "step": step, "answered_by": "agent",
        "answer": {"action": "run", "reason": "a trial", "source": INSPECT},
    }
    answers, errors = [], []

    def act(service):
        try:
            answers.append(service.answer_decision("d1", plan_id, dict(decision)))
        except KhaiError as error:
            errors.append(error)

    threads = [
        threading.Thread(target=act, args=(service,))
        for service in (harness.service, other)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert not errors, errors
    assert len(answers) == 2 and answers[0] == answers[1]
    assert answers[0]["accepted"] is True
    # one trial's stage, one charge — the loser never ran the act again
    assert len(harness.service._state.store.stages(plan_id)) == 3
    assert harness.service._state.store.code_runs(plan_id) == 2


def test_a_drifted_scope_refuses_approval_and_dispatch(tmp_path, monkeypatch):
    """The pinned workspace's verified digest is re-derived at approve and at each dispatch:
    drift since the preview is ``study_scope_stale`` — the stored payload is never trusted."""
    harness, plan_id = _study_plan(tmp_path)
    proposed = _propose(harness, plan_id)
    monkeypatch.setattr(
        harness.service._code, "workspace_pin", lambda *_args: {"sha256": "0" * 64}
    )
    with pytest.raises(KhaiError) as raised:
        harness.service.approve_study("a1", plan_id, proposed["digest"])
    assert code(raised) == "study_scope_stale"

    monkeypatch.undo()
    _study(harness, plan_id)
    step = _decision(harness, plan_id)["step"]
    monkeypatch.setattr(
        harness.service._code, "workspace_pin", lambda *_args: {"sha256": "0" * 64}
    )
    with pytest.raises(KhaiError) as raised:
        _run(harness, plan_id, step, INSPECT, key="d1")
    assert code(raised) == "study_scope_stale"


def test_only_an_idle_task_plan_holds_a_study(tmp_path):
    """An optimize plan — even waiting for its supervisor's decision — and a task plan not idle
    take no study (``plan_not_idle_task``): a follow-up allowance is not one."""
    harness, plan_id = _study_plan(tmp_path)
    harness.service.propose_follow_up(
        "f1", plan_id, {"workflow": {"step": "export"}}, "again"
    )
    harness.service.approve_follow_up("f2", plan_id)  # the task plan is running now
    with pytest.raises(KhaiError) as raised:
        _propose(harness, plan_id)
    assert code(raised) == "plan_not_idle_task"
    harness.run_stage(plan_id)

    # an optimize plan (a KPI target to work toward) parks on awaiting_decision — never idle;
    # a second harness because one SessionHarness mints ``plan-1`` only
    other = SessionHarness(tmp_path / "other")
    optimize = other.start(
        stage_request(
            "evaluate",
            data=data("proxy"),
            kpi={"objectives": [{"metric": METRIC, "target": 0.7}]},
        )
    )
    other.run_stage(optimize)
    assert other.service.status(optimize)["status"] == "awaiting_decision"
    with pytest.raises(KhaiError) as raised:
        _propose(other, optimize)
    assert code(raised) == "plan_not_idle_task"


def test_a_source_repeating_any_earlier_trial_is_a_rejection(tmp_path):
    """The identical-source check compares every trial's ``source_sha256``, not only the last:
    a source that ran two trials ago is a recorded rejection the same way."""
    harness, plan_id = _study_plan(tmp_path)
    _study(harness, plan_id, max_failed_trials=1)

    _run(harness, plan_id, _decision(harness, plan_id)["step"], INSPECT, key="d1")
    harness.run_stage(plan_id)
    _run(harness, plan_id, _decision(harness, plan_id)["step"], FIXED, key="d2")
    harness.run_stage(plan_id)

    rejected = _run(harness, plan_id, _decision(harness, plan_id)["step"], INSPECT, key="d3")
    assert (rejected["accepted"], rejected["state"]) == (False, "failed")
    study = harness.service.study_status(plan_id)["study"]
    assert study["state"] == "failed"
    assert "repeats an earlier trial" in str(study["rejections"][-1])
    assert [trial["status"] for trial in study["trials"]] == ["succeeded", "succeeded"]
    assert len({trial["source_sha256"] for trial in study["trials"]}) == 2


def test_a_worker_stopped_trial_never_auto_resumes(tmp_path):
    """A trial ending ``worker_accounting_unavailable`` fails the plan like any end outside its
    code — but with no ``auto_resume_at``: the plan's automatic resume never re-runs a study
    trial outside its approved scope, and ``resume_plan``/``retry`` refuse it
    ``study_evidence_only``."""
    source = (
        "from khai.core.errors import ValidationError\n\n\n"
        "class Work:\n"
        "    def run(self, inputs, outputs):\n"
        "        raise ValidationError("
        "'worker_accounting_unavailable', 'the accounting database stalled')\n"
    )
    harness, plan_id = _study_plan(tmp_path)
    _study(harness, plan_id)

    _run(harness, plan_id, _decision(harness, plan_id)["step"], source, key="d1")
    harness.run_stage(plan_id)
    study = harness.service.study_status(plan_id)["study"]
    assert study["state"] == "failed"
    plan = harness.service._state.store.plan(plan_id)
    assert (plan.status.value, plan.auto_resume_at) == ("failed", None)

    for call in (
        lambda: harness.service.resume_plan("resume-1", plan_id),
        lambda: harness.service.retry("retry-1", plan_id),
    ):
        with pytest.raises(KhaiError) as raised:
            call()
        assert code(raised) == "study_evidence_only"


PROVENANCE = {
    "schema_version": 1, "source": "llm", "fallback_policy": "use_default",
    "requested_model": {"provider": "p", "name": "m"},
    "effective_model": {"provider": "p", "name": "m"},
}


def test_the_decisions_provenance_is_kept_on_trial_rejection_and_result(tmp_path):
    """The answer's ``provenance`` is recorded wherever the decision lands: on a rejection, on
    the in-flight ``active_trial`` (with its ``revision``) and the recorded trial, and on the
    study's final ``result``."""
    harness, plan_id = _study_plan(tmp_path)
    _study(harness, plan_id)
    step = _decision(harness, plan_id)["step"]

    rejected = harness.service.answer_decision(
        "d0", plan_id,
        {
            "step": step, "answered_by": "agent", "provenance": dict(PROVENANCE),
            "answer": {"action": "run", "reason": "r", "source": 42},
        },
    )
    assert (rejected["accepted"], rejected["state"]) == (False, "deciding")
    study = harness.service.study_status(plan_id)["study"]
    assert study["rejections"][-1]["provenance"] == PROVENANCE

    step = _decision(harness, plan_id)["step"]
    accepted = harness.service.answer_decision(
        "d1", plan_id,
        {
            "step": step, "answered_by": "agent", "provenance": dict(PROVENANCE),
            "answer": {"action": "run", "reason": "a trial", "source": INSPECT},
        },
    )
    study = harness.service.study_status(plan_id)["study"]
    assert study["active_trial"]["provenance"] == PROVENANCE
    assert study["active_trial"]["revision"] == accepted["trial"]["revision"]

    harness.run_stage(plan_id)
    [trial] = harness.service.study_status(plan_id)["study"]["trials"]
    assert (trial["provenance"], trial["revision"]) == (
        PROVENANCE, accepted["trial"]["revision"],
    )

    step = _decision(harness, plan_id)["step"]
    harness.service.answer_decision(
        "d2", plan_id,
        {
            "step": step, "answered_by": "agent", "provenance": dict(PROVENANCE),
            "answer": {"action": "stop", "reason": "done"},
        },
    )
    assert (
        harness.service.study_status(plan_id)["study"]["result"]["provenance"] == PROVENANCE
    )


def test_workspace_drift_ends_the_study_at_reconcile(tmp_path, monkeypatch):
    """Once the approved scope no longer holds — the pinned workspace drifted — the reconcile's
    ``idle_tick`` ends the study ``failed`` before it offers another decision: the agent never
    re-wakes to answer ``study_scope_stale`` forever."""
    harness, plan_id = _study_plan(tmp_path)
    _study(harness, plan_id)
    monkeypatch.setattr(
        harness.service._code, "workspace_pin", lambda *_args: {"sha256": "0" * 64}
    )
    harness.service.reconcile()
    study = harness.service.study_status(plan_id)["study"]
    assert study["state"] == "failed"
    assert "scope moved" in study["result"]["reason"]
    status = harness.service.status(plan_id)
    assert (status["status"], status["next"] != "gear_decision") == ("idle", True)


def test_under_a_second_of_wall_time_dispatches_nothing(tmp_path, monkeypatch):
    """A ``run`` answer reaching dispatch with under a second of wall time left ends the study
    ``exhausted`` on the claimed decision — no ``run_code`` Job submits."""
    harness, plan_id = _study_plan(tmp_path)
    _study(harness, plan_id, wall_s=300)
    step = _decision(harness, plan_id)["step"]

    # half a second of wall time left: the dispatch refuses to start a Job and ends ``exhausted``
    # (fully past the deadline, ``answer`` already refuses ``decision_not_pending``)
    deadline = harness.service._state.store.studies(plan_id)[-1].payload["deadline"]
    monkeypatch.setattr(harness.service._state, "clock", lambda: deadline - 0.5)
    result = _run(harness, plan_id, step, INSPECT, key="d1")
    assert (result["accepted"], result["state"]) == (False, "exhausted")
    assert harness.site.ran.count("run_code") == 1  # only the pinned workspace stage ran
    study = harness.service.study_status(plan_id)["study"]
    assert (study["state"], study["trials"]) == ("exhausted", [])
    assert study["result"]["step"] == step


def test_a_stored_scope_away_from_its_digest_is_rejected_before_dispatch(tmp_path):
    """A stored payload whose ``scope`` no longer matches the digest Intake approved is
    refused ``study_scope_stale`` at dispatch — the digest is recomputed, never trusted;
    no trial stage and no Job start."""
    harness, plan_id = _study_plan(tmp_path)
    _study(harness, plan_id)

    store = harness.service._state.store
    study = store.active_study(plan_id)
    moved = store.update_study(
        replace(
            study,
            payload={
                **study.payload,
                "scope": {**study.payload["scope"], "objective": "tampered"},
            },
            version=study.version + 1,
        ),
        study.version,
    )
    assert moved

    with pytest.raises(KhaiError) as raised:
        _run(harness, plan_id, _decision(harness, plan_id)["step"], INSPECT, key="d1")
    assert code(raised) == "study_scope_stale"
    assert harness.site.ran.count("run_code") == 1  # only the pinned workspace stage ran
    study = store.active_study(plan_id)
    assert (study.state, study.payload["trials"]) == ("deciding", [])
