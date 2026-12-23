# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The task-plan loop policy (``Request.loop: task``) end to end on the scripted Jobs.

A task plan runs the one stage of its request's workflow, then goes ``idle`` — no supervisor
decision — and waits for a follow-up or a close:

* an export stage (no data, no KPI) ends and the plan idles, its ``allowed`` naming the task
  commands and refusing the optimize ones;
* ``propose_follow_up`` previews the next stage — ``{from_stage, slot}`` inputs resolve to the
  artifact that stage gave — and ``approve_follow_up`` writes the revision and runs it;
* ``close`` ends the plan (``completed``), as does the ``idle_days`` timeout;
* an optimize plan takes no follow-up (``not_a_task_plan``) and a queued one none yet
  (``plan_not_idle``); ``optimize_needs_target`` refuses an explicit optimize loop without a
  KPI target or guard.
"""

import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from harness_session_support import (
    ANSWERS,
    METRIC,
    PROFILE,
    START_METRICS,
    TEACHER,
    SessionHarness,
    data,
    stage_request,
)
from test_gear_session_generic import COMPILE_FLOW, DEPLOYMENT

from khai.core.errors import ErrorCategory, ErrorInfo, KhaiError
from khai.harness.cv.runner.operations import OperationFailed

EXPORT_TASK = {
    "schema_version": 1,
    "workflow": {"step": "export"},
    "task": PROFILE,
    "model": {"id": TEACHER},
    "budget": {"gpu_hours": 2},
    "loop": "task",
}


def _idle_task_plan(tmp_path) -> tuple[SessionHarness, str, dict[str, Any]]:
    """The harness and plan id of an export task plan once its stage ended."""
    harness = SessionHarness(tmp_path)
    plan_id = harness.start(EXPORT_TASK)
    return harness, plan_id, harness.run_stage(plan_id)


def test_a_task_plan_runs_its_stage_and_idles(tmp_path):
    """The export stage runs and succeeds; the plan goes ``idle`` (not ``awaiting_decision``):
    ``allowed`` allows ``follow_up`` and ``close`` and refuses every optimize command."""
    harness, plan_id, status = _idle_task_plan(tmp_path)

    [stage] = status["attempts"][0]["stages"]
    assert (stage["workflow"], stage["status"]) == ("step_export", "succeeded")
    assert (status["status"], status["next"]) == ("idle", "follow_up")
    assert harness.site.ran == ["export"]
    allowed = status["allowed"]
    assert allowed["follow_up"]["allowed"] and allowed["close"]["allowed"]
    for command in ("next_stage", "propose", "finish"):
        assert allowed[command]["allowed"] is False
        assert allowed[command]["code"] == "not_an_optimize_plan"


def test_a_task_plans_follow_up_is_previewed_approved_and_run(tmp_path):
    """``propose_follow_up`` keeps the change as the pending follow-up and returns the preview:
    the resolved workflow and steps, the ``{from_stage, slot}`` input resolved to the export
    stage's ``exported`` artifact as an InputArtifact, the settings. ``approve_follow_up``
    writes the ``follow_up`` revision and runs the stage in the same attempt."""
    harness, plan_id, status = _idle_task_plan(tmp_path)
    change = {
        "workflow": COMPILE_FLOW,
        "settings": {"deployment": DEPLOYMENT},
        "inputs": {"exported": {"from_stage": 1, "slot": "exported"}},
    }
    preview = harness.service.propose_follow_up("follow-up-1", plan_id, change, "compile it")

    follow_up = preview["follow_up"]
    assert (preview["plan_id"], preview["status"]) == (plan_id, "idle")
    assert (follow_up["workflow"], follow_up["steps"]) == ("compile_flow", ["compile", "check_deployment"])
    resolved = follow_up["inputs"]["exported"]
    assert resolved["kind"] == "khai/model-export@1"
    assert resolved["uri"].startswith("file://") and len(resolved["sha256"]) == 64
    assert follow_up["settings"] == {"deployment": DEPLOYMENT}

    started = harness.service.approve_follow_up("follow-up-2", plan_id)
    assert (started["status"], started["attempt"]) == ("running", 1)

    status = harness.run_stage(plan_id)
    first, second = status["attempts"][0]["stages"]
    assert (second["workflow"], second["status"]) == ("compile_flow", "succeeded")
    assert status["status"] == "idle"
    record = harness.session(plan_id, 2)
    assert record["job"]["inputs"]["exported"]["kind"] == "khai/model-export@1"
    assert record["job"]["settings"]["deployment"] == DEPLOYMENT
    assert (harness.site.ran[-2], harness.site.ran[-1]) == ("compile", "measure")


def test_a_follow_up_may_run_the_first_stages_gear_again(tmp_path):
    """The "a gear runs once in an attempt" rule is the optimize policy's, not the store's: a task
    plan's follow-ups may run a session of a gear the attempt ran already — here two compile
    follow-ups, each a ``model_gear`` session of the deploy image (the export stage itself is a
    gearless single-step workflow, named ``step_export``). The repeat runs as its own stage, with
    its own job ids and folder (``model_gear-3``), not the earlier stage's."""
    harness, plan_id, status = _idle_task_plan(tmp_path)
    change = {
        "workflow": COMPILE_FLOW,
        "settings": {"deployment": DEPLOYMENT},
        "inputs": {"exported": {"from_stage": 1, "slot": "exported"}},
    }
    harness.service.propose_follow_up("follow-up-1", plan_id, change, "compile it")
    harness.service.approve_follow_up("follow-up-2", plan_id)
    harness.run_stage(plan_id)

    harness.service.propose_follow_up("follow-up-3", plan_id, change, "compile it again")
    harness.service.approve_follow_up("follow-up-4", plan_id)
    status = harness.run_stage(plan_id)

    stages = status["attempts"][0]["stages"]
    assert [stage["stage"] for stage in stages] == ["step_export", "model_gear", "model_gear"]
    assert (stages[-1]["status"], status["status"]) == ("succeeded", "idle")
    assert harness.site.ran == ["export", "compile", "measure", "compile", "measure"]
    assert harness.session(plan_id, 3)["job"]["gear"] == "model_gear"


def test_a_task_plan_closes(tmp_path):
    """``close`` ends the idle task plan (``completed``) and writes its delivery — the best
    stage's model card and the plan's final run record; a pending follow-up is gone with it."""
    harness, plan_id, status = _idle_task_plan(tmp_path)
    harness.service.propose_follow_up(
        "follow-up-1", plan_id,
        {"workflow": COMPILE_FLOW,
         "inputs": {"exported": {"from_stage": 1, "slot": "exported"}}},
        "left pending",
    )

    closed = harness.service.close("close-1", plan_id, "the export is enough")

    assert (closed["plan_id"], closed["status"]) == (plan_id, "completed")
    record = json.loads(Path(closed["delivery"]["record"]).read_text())
    assert (record["header"]["record_state"], record["header"]["stop"]["case"]) == (
        "final",
        "completed",
    )
    status = harness.service.status(plan_id)
    assert (status["status"], status["reason"], status["next"]) == (
        "completed", "the export is enough", "done",
    )
    for call in (
        lambda: harness.service.propose_follow_up(
            "follow-up-2", plan_id, {"workflow": COMPILE_FLOW}, "too late"),
        lambda: harness.service.approve_follow_up("follow-up-3", plan_id),
        lambda: harness.service.close("close-2", plan_id, "again"),
    ):
        with pytest.raises(KhaiError) as refused:
            call()
        assert refused.value.code == "plan_not_idle"


def test_an_idle_task_plan_closes_itself_after_idle_days(tmp_path):
    """An idle task plan that waits longer than ``planner.plan.idle_days`` closes itself
    (``completed``, ``idle_timeout``) on the next reconcile."""
    harness, plan_id, status = _idle_task_plan(tmp_path)

    harness.service._state.clock = lambda: time.time() + 15 * 86400
    harness.service.reconcile()

    status = harness.service.status(plan_id)
    assert (status["status"], status["reason"]) == ("completed", "idle_timeout")


def test_an_idle_plan_holds_no_executor_slot(tmp_path):
    """``queue`` lists no execution for an idle plan — at boot or after its stage ended, it takes
    no slot: a new plan queues as if it were alone, and the idle plan's next stage re-enters
    ``executing`` (unleased, for the scheduler to submit like any started plan nobody drives)."""
    harness, plan_id, status = _idle_task_plan(tmp_path)

    queue = harness.service.queue()
    assert [entry["plan_id"] for entry in queue["executing"]] == []

    second_task = {**EXPORT_TASK, "budget": {"gpu_hours": 3}}
    draft = harness.service.draft_task(second_task)
    harness.service._state.ports = replace(
        harness.service._state.ports, new_plan_id=lambda: "plan-2"
    )
    second = harness.service.create_plan("create-2", second_task, draft["digest"])["plan_id"]
    queue = harness.service.queue()
    assert [entry["plan_id"] for entry in queue["executing"]] == []
    assert [entry["plan_id"] for entry in queue["queued"]] == [second]

    change = {
        "workflow": COMPILE_FLOW,
        "settings": {"deployment": DEPLOYMENT},
        "inputs": {"exported": {"from_stage": 1, "slot": "exported"}},
    }
    harness.service.propose_follow_up("follow-up-1", plan_id, change, "compile it")
    harness.service.approve_follow_up("follow-up-2", plan_id)

    queue = harness.service.queue()
    [entry] = [entry for entry in queue["executing"] if entry["plan_id"] == plan_id]
    # the scheduler re-acquires it when the released execution's lease lapses
    assert entry["status"] == "running"

    harness.run_stage(plan_id)  # the follow-up stage ends: the plan is idle again
    assert harness.service.status(plan_id)["status"] == "idle"
    assert [entry["plan_id"] for entry in harness.service.queue()["executing"]] == []


def test_an_idle_plans_pending_command_goes_to_commands(tmp_path):
    """A plan command on an idle plan is ``commands`` work: no execution handles it."""
    harness, plan_id, status = _idle_task_plan(tmp_path)

    harness.service.post_command("stop-1", plan_id, {"kind": "stop", "text": "hold it"})

    queue = harness.service.queue()
    assert [(entry["plan_id"], entry["status"]) for entry in queue["commands"]] == [
        (plan_id, "idle")
    ]
    assert [entry["plan_id"] for entry in queue["executing"]] == []


def test_an_optimize_plan_takes_only_code_follow_ups_and_never_closes(tmp_path):
    """On an optimize plan (a KPI target to work toward) ``close`` is refused ``not_a_task_plan``
    and a follow-up runs only an engine code stage (``invalid_change`` otherwise): the extra Job
    between its stages never changes the loop's shape."""
    harness = SessionHarness(tmp_path)
    plan_id = harness.start(stage_request("evaluate", data=data("proxy"), kpi={
        "objectives": [{"metric": METRIC, "target": 0.7}],
    }))

    for call in (
        lambda: harness.service.propose_follow_up(
            "follow-up-1", plan_id, {"workflow": COMPILE_FLOW}, "no"),
        lambda: harness.service.close("close-1", plan_id, "no"),
    ):
        with pytest.raises(KhaiError) as refused:
            call()
        assert refused.value.code in ("loop_not_awaiting_decision", "not_a_task_plan")

    status = harness.run_stage(plan_id)
    assert status["status"] == "awaiting_decision"
    allowed = status["allowed"]
    # the evaluate missed its target, so a next stage is allowed with per-gear entries
    assert allowed["next_stage"]["allowed"] is True
    assert isinstance(allowed["next_stage"].get("gears"), dict)
    assert allowed["follow_up"]["allowed"] is True
    assert allowed["close"]["code"] == "not_a_task_plan"
    with pytest.raises(KhaiError) as refused:
        harness.service.propose_follow_up(
            "follow-up-2", plan_id, {"workflow": COMPILE_FLOW}, "still no")
    assert refused.value.code == "invalid_change"


def test_a_queued_task_plan_takes_no_follow_up_yet(tmp_path):
    """A task plan that has not run (``queued``) is not idle: ``plan_not_idle``."""
    harness = SessionHarness(tmp_path)
    draft = harness.service.draft_task(EXPORT_TASK)
    plan_id = harness.service.create_plan("create-1", EXPORT_TASK, draft["digest"])["plan_id"]

    with pytest.raises(KhaiError) as refused:
        harness.service.propose_follow_up(
            "follow-up-1", plan_id, {"workflow": COMPILE_FLOW}, "too early")

    assert refused.value.code == "plan_not_idle"


def test_the_loop_defaults_and_optimize_needs_a_target(tmp_path):
    """Absent ``loop``: ``optimize`` when the KPI names a target or a guard, else ``task``.
    An explicit ``optimize`` without either is refused ``optimize_needs_target``."""
    harness = SessionHarness(tmp_path)
    draft = harness.service.draft_task({k: v for k, v in EXPORT_TASK.items() if k != "loop"})
    assert draft["task"]["loop"] == "task"

    targeted = stage_request("evaluate", data=data("proxy"), kpi={
        "objectives": [{"metric": METRIC, "target": 0.7}],
    })
    draft = harness.service.draft_task(targeted)
    assert draft["task"]["loop"] == "optimize"

    with pytest.raises(KhaiError) as refused:
        harness.service.draft_task({**EXPORT_TASK, "loop": "optimize"})
    assert refused.value.code == "optimize_needs_target"


def test_a_follow_up_names_a_stage_the_plan_never_gave(tmp_path):
    """``from_stage_unknown`` for a stage position the plan has no stage at,
    ``from_stage_slot_missing`` for a slot that stage gave nothing for."""
    harness, plan_id, status = _idle_task_plan(tmp_path)

    with pytest.raises(KhaiError) as unknown:
        harness.service.propose_follow_up(
            "follow-up-1", plan_id,
            {"workflow": COMPILE_FLOW, "inputs": {"x": {"from_stage": 9, "slot": "exported"}}},
            "no such stage",
        )
    assert unknown.value.code == "from_stage_unknown"

    with pytest.raises(KhaiError) as missing:
        harness.service.propose_follow_up(
            "follow-up-2", plan_id,
            {"workflow": COMPILE_FLOW, "inputs": {"x": {"from_stage": 1, "slot": "prediction"}}},
            "no such slot",
        )
    assert missing.value.code == "from_stage_slot_missing"


def _evaluate_only(**changes):
    """An evaluate-only request — a ``{step: ...}`` task plan that judges nothing: no KPI
    target, no deployment."""
    changes.setdefault("kpi", {"objectives": [{"metric": METRIC}]})
    return stage_request({"step": "evaluate"}, data=data("proxy"), **changes)


def test_a_task_plan_that_judges_nothing_closes_completed_with_its_record(tmp_path):
    """A task plan with no KPI target ``close``s ``completed`` and delivers a run record that
    reports what it measured — the KPI of its primary metric, met by no target — and a model
    card that judges the stage's extracted values by them."""
    harness = SessionHarness(tmp_path)
    plan_id = harness.start(_evaluate_only())
    status = harness.run_stage(plan_id)
    assert (status["status"], status["next"]) == ("idle", "follow_up")

    closed = harness.service.close("close-1", plan_id, "done")

    assert closed["status"] == "completed"
    record = json.loads(Path(closed["delivery"]["record"]).read_text())
    header, headline = record["header"], record["header"]["headline"]
    assert (header["stop"]["case"], header["target_met"]) == ("completed", None)
    assert (headline["metric"], headline["target"], headline["gap"]) == (METRIC, None, None)
    assert headline["end"] == START_METRICS[METRIC]  # the evaluate Job's score of the start checkpoint
    card = json.loads(Path(closed["delivery"]["model_card"]).read_text())
    assert (card["targets"]["kpi"]["target"], card["targets"]["kpi"]["met"]) == (None, None)
    assert card["targets"]["kpi"]["value"] == headline["end"]
    report = Path(closed["delivery"]["report"]).read_text()
    assert "no target given" in report and "target none" in report and "short by" not in report


def test_a_task_plan_given_a_kpi_target_reports_against_it_and_still_completes(tmp_path):
    """``close`` completes the plan even though its KPI missed: a task plan has nothing to stop
    at — its record reports the end against the target that was given."""
    harness = SessionHarness(tmp_path)
    plan_id = harness.start(
        _evaluate_only(
            loop="task", kpi={"objectives": [{"metric": METRIC, "target": 0.7}]}
        )
    )
    harness.run_stage(plan_id)

    closed = harness.service.close("close-1", plan_id, "done")

    assert closed["status"] == "completed"  # not stopped at the KPI: nothing to stop at
    record = json.loads(Path(closed["delivery"]["record"]).read_text())
    header = record["header"]
    assert header["headline"]["target"] == 0.7
    assert header["target_met"] is False and header["headline"]["gap"] > 0
    assert "short by" in Path(closed["delivery"]["report"]).read_text()


FAILED = ErrorInfo(
    code="op_failed",
    message="the dataset's PAS vocabulary is not at /data/vocab",
    category=ErrorCategory.INTERNAL,
)


def _evaluate_fails(client, options):
    raise OperationFailed(FAILED)


def test_a_failed_step_fails_a_plan_that_judges_nothing_instead_of_completing_it(
    tmp_path, monkeypatch
):
    """An evaluation whose Job cannot read its dataset could end ``completed`` with nothing
    measured (seen on the GPU worker); it has no other teacher to try, so the failed step fails
    the plan, which a ``resume`` may not restart."""
    monkeypatch.setitem(ANSWERS, "evaluate", _evaluate_fails)
    harness = SessionHarness(tmp_path)
    plan_id = harness.start(_evaluate_only())
    harness.service.reported(plan_id, "submitted")

    status = harness.run_stage(plan_id)

    assert (status["status"], status["next"]) == ("failed", "done")
    assert status["reason"].endswith(FAILED.message)  # named by its step
    (ended,) = harness.service.queue()["to_report"]
    assert (ended["status"], ended["raw_error"]) == ("failed", status["reason"])
    assert "a step of its workflow failed" in ended["text"] and "preflight" not in ended["text"]
    with pytest.raises(KhaiError) as refused:
        harness.service.resume_plan("resume-1", plan_id)
    assert refused.value.code == "plan_not_resumable"
    assert refused.value.info.details["reason"] == status["reason"]
    record = json.loads((tmp_path / "work" / plan_id / "delivery" / "report.json").read_text())
    assert (record["header"]["record_state"], record["header"]["stop"]["case"]) == (
        "final",
        "step_failed",
    )
    assert record["resume"]["possible"] is False
    assert [action["what"] for action in record["next_actions"]] == [
        "fix what the step's error names, then ask KHAI for a new plan"
    ]


TRACEBACK = "Traceback (most recent call last):\n" + '  File "eval.py", line 1, in <module>\n' * 200


def _evaluate_tracebacks(client, options):
    raise OperationFailed(
        ErrorInfo(code="op_failed", message=TRACEBACK, category=ErrorCategory.INTERNAL)
    )


def test_a_failed_steps_reason_is_capped_like_its_report(tmp_path, monkeypatch):
    """The plan's reason (also the ``ended`` report's ``raw_error``) keeps each step's error only
    up to ``limits.report_error_chars``, as the stage's outcome does, not a whole traceback."""
    monkeypatch.setitem(ANSWERS, "evaluate", _evaluate_tracebacks)
    harness = SessionHarness(tmp_path)
    plan_id = harness.start(_evaluate_only())
    harness.service.reported(plan_id, "submitted")

    status = harness.run_stage(plan_id)

    limit = harness.site.context.defaults["limits"]["report_error_chars"]
    assert status["reason"].endswith(TRACEBACK[:limit])
    assert len(status["reason"]) < len(TRACEBACK)
