# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from harness_support import (
    EXECUTOR,
    MODEL_A,
    SCENARIO,
    STUDENT,
    TASK_PROFILES,
    TEACHER_A,
    TEACHER_B,
    Harness,
    judgment,
    scenario,
    task,
    teacher,
)

from khai.core.contracts.scope import AccessScope
from khai.core.cv.container import JobState, JobStatus
from khai.core.errors import (
    BudgetExceeded,
    ConflictError,
    NotFoundError,
    ProviderError,
    ValidationError,
)
from khai.core.telemetry import TelemetryRecorder
from khai.harness.cv.execution.fake import ScriptedExecution
from khai.harness.cv.execution.model_gear import UNAVAILABLE_REASON, UnavailableModelGear
from khai.harness.cv.loop.records import Stage, StageStatus
from khai.harness.cv.loop.service import (
    DECISION_OVERDUE_SECONDS,
    LEASE_SECONDS,
    CvService,
    _overdue_summary,
)
from khai.harness.cv.targets import Gear
from khai.harness.runs.supervisor import PLAN_GPU_REASON, WALL_TIME_REASON


def _propose(harness, plan_id, status, idempotency_key="propose-1", **changes):
    proposal = {
        "judgment": judgment(status),
        "gears": teacher(TEACHER_B),
        "reason": "accuracy not met, find new teacher",
        **changes,
    }
    return harness.service.propose(idempotency_key, plan_id, proposal)


def _model_gear(harness, plan_id, status, idempotency_key="model-gear-1"):
    decision = {"judgment": judgment(status), "reason": "accuracy met, find student to meet latency"}
    return harness.service.start_model_gear(idempotency_key, plan_id, decision)


def _finish(harness, plan_id, status, kind="candidate_found"):
    latest = judgment(status)
    decision = {"kind": kind, "judgment": latest, "reason": "done"}
    if kind == "candidate_found":
        decision["candidate"] = {"attempt": latest["attempt"], "stage": latest["stage"]}
    return harness.service.finish("finish-1", plan_id, decision)


def _stage(status, attempt, stage):
    return status["attempts"][attempt - 1]["stages"][["data", "model"].index(stage)]


def test_the_diagram_new_teacher_then_model_gear_then_candidate(harness):
    plan_id = harness.create()

    status = harness.reconcile_until_decision(plan_id)
    assert _stage(status, 1, "data")["values"] == {"kpi": 0.85, "latency": 20.0}

    _propose(harness, plan_id, status)
    status = harness.reconcile_until_decision(plan_id)
    assert _stage(status, 2, "data")["values"] == {"kpi": 0.93, "latency": 83.0}

    _model_gear(harness, plan_id, status)
    status = harness.reconcile_until_decision(plan_id)
    model = _stage(status, 2, "model")
    assert (model["values"], model["student"]) == ({"kpi": 0.91, "latency": 24.0}, STUDENT)

    result = _finish(harness, plan_id, status)
    assert result["candidate"]["deploy_model"] == STUDENT
    card = json.loads(Path(result["delivery"]["model_card"]).read_text())
    assert (card["model"], card["from"], card["teacher"]) == (
        STUDENT,
        {"attempt": 2, "stage": "model"},
        TEACHER_B,
    )
    assert card["targets"]["kpi"] | {"value": 0.91, "met": True} == card["targets"]["kpi"]
    assert result["delivery"]["model"] is None  # the scripted student is not a local file
    final = harness.service.status(plan_id)
    assert (final["status"], final["next"]) == ("candidate_found", "done")
    assert _stage(final, 1, "data")["judgment"]["targets"]["kpi"]["met"] is False


def test_a_local_deployable_is_copied_into_the_delivery_folder(tmp_path):
    script = scenario()
    script["models"][MODEL_A]["evaluate"] = {"metrics": {"miou": 0.95}}
    harness = Harness(tmp_path, script)
    plan_id = harness.create()
    status = harness.reconcile_until_decision(plan_id)
    trained = Path(tmp_path / "work" / plan_id / "attempt-1" / "data" / "train" / "model.ckpt")
    trained.parent.mkdir(parents=True, exist_ok=True)
    trained.write_bytes(b"weights")

    result = _finish(harness, plan_id, status)

    delivered = Path(result["delivery"]["model"])
    assert (delivered.name, delivered.read_bytes()) == (f"{TEACHER_A}.ckpt", b"weights")
    card = json.loads(Path(result["delivery"]["model_card"]).read_text())
    assert card["sha256"] == hashlib.sha256(b"weights").hexdigest()


def test_a_plan_without_a_candidate_still_delivers_its_best_weights_and_a_report(tmp_path):
    harness = Harness(tmp_path, scenario())
    plan_id = harness.create()
    status = harness.reconcile_until_decision(plan_id)
    running = json.loads((tmp_path / "work" / plan_id / "delivery" / "report.json").read_text())
    assert (running["header"]["record_state"], running["final"]) == ("running", None)  # saved at stage end
    trained = Path(tmp_path / "work" / plan_id / "attempt-1" / "data" / "train" / "model.ckpt")
    trained.parent.mkdir(parents=True, exist_ok=True)
    trained.write_bytes(b"weights")

    result = _finish(harness, plan_id, status, kind="exhausted")

    assert result["status"] == "exhausted" and "candidate" not in result
    assert Path(result["delivery"]["model"]).read_bytes() == b"weights"
    card = json.loads(Path(result["delivery"]["model_card"]).read_text())
    assert (card["from"], card["targets"]["kpi"]["met"]) == ({"attempt": 1, "stage": "data"}, False)
    record = json.loads(Path(result["delivery"]["record"]).read_text())
    assert (record["header"]["record_state"], record["header"]["status"]) == ("final", "exhausted")
    assert record["final"]["model"]["sha256"] == card["sha256"]
    report = Path(result["delivery"]["report"]).read_text()
    assert report.startswith(f"# KHAI run {plan_id}: short of the target")


def test_a_teacher_that_meets_every_target_is_deployed_without_the_model_gear(tmp_path):
    script = scenario()
    script["models"][MODEL_A]["evaluate"] = {"metrics": {"miou": 0.95}}
    harness = Harness(tmp_path, script)
    plan_id = harness.create()

    result = _finish(harness, plan_id, harness.reconcile_until_decision(plan_id))

    assert result["candidate"] == {
        "attempt": 1,
        "stage": "data",
        "deploy_model": TEACHER_A,
        "checkpoint": str(tmp_path / "work/plan-1/attempt-1/data/train/model.ckpt"),
    }
    assert harness.model_gear.submitted == []


def test_the_model_gear_runs_only_when_accuracy_is_met_and_performance_is_not(harness):
    plan_id = harness.create()
    status = harness.reconcile_until_decision(plan_id)

    with pytest.raises(ValidationError) as error:
        _model_gear(harness, plan_id, status)

    assert error.value.code == "model_gear_not_needed"
    assert harness.service.status(plan_id)["status"] == "awaiting_decision"


def test_the_model_gear_placeholder_returns_the_decision_to_the_agent(tmp_path):
    harness = Harness(tmp_path)
    harness.reopen(harness.execution, UnavailableModelGear())
    plan_id = harness.create(task(model={"id": TEACHER_B}))
    _model_gear(harness, plan_id, harness.reconcile_until_decision(plan_id))

    status = harness.reconcile_until_decision(plan_id)

    stage = harness.service.attempt_result(plan_id, 1)["stages"][1]
    assert (stage["stage"], stage["status"]) == ("model", "failed")
    assert stage["steps"][0]["error"] == UNAVAILABLE_REASON
    assert _finish(harness, plan_id, status, kind="exhausted")["status"] == "exhausted"


def test_repeating_a_write_returns_the_first_response_and_reusing_its_id_conflicts(harness):
    plan_id = harness.create()
    compiler_draft = harness.service.draft_task(task())

    assert (
        harness.service.create_plan("create-1", task(), compiler_draft["digest"])["plan_id"] == plan_id
    )
    assert len(harness.service.status()["plans"]) == 1
    other = task(model={"candidates": ["segformer", "oneformer"], "max_candidates": 2})
    with pytest.raises(ConflictError) as error:
        harness.service.create_plan("create-1", other, harness.service.draft_task(other)["digest"])
    assert error.value.code == "idempotency_key_reused"


def test_decisions_are_refused_while_a_stage_runs(harness):
    plan_id = harness.create()

    with pytest.raises(ConflictError) as error:
        harness.service.finish(
            "finish-1",
            plan_id,
            {
                "kind": "exhausted",
                "reason": "none left",
                "judgment": {"attempt": 1, "stage": "data", "targets": {}},
            },
        )

    assert error.value.code == "loop_not_awaiting_decision"


def test_a_judgment_must_use_the_extracted_values_of_the_latest_stage(harness):
    plan_id = harness.create()
    status = harness.reconcile_until_decision(plan_id)
    wrong_value = judgment(status)
    wrong_value["targets"]["latency"]["value"] = 31.0
    wrong_stage = {**judgment(status), "stage": "model"}

    with pytest.raises(ValidationError) as value_error:
        _propose(harness, plan_id, status, judgment=wrong_value)
    with pytest.raises(ValidationError) as stage_error:
        _propose(harness, plan_id, status, judgment=wrong_stage)

    assert value_error.value.detail["extracted"] == {"kpi": 0.85, "latency": 20.0}
    assert "judge the latest stage: attempt 1, stage data" in stage_error.value.detail["issues"][0]


def test_a_candidate_must_be_judged_to_meet_every_target(harness):
    plan_id = harness.create()

    with pytest.raises(ValidationError) as error:
        _finish(harness, plan_id, harness.reconcile_until_decision(plan_id))

    assert error.value.code == "invalid_candidate"
    assert harness.service.status(plan_id)["status"] == "awaiting_decision"


def test_a_rejected_proposal_changes_nothing(harness):
    plan_id = harness.create()
    status = harness.reconcile_until_decision(plan_id)

    with pytest.raises(ValidationError) as error:
        _propose(harness, plan_id, status, gears=teacher("ghost"))

    assert error.value.code == "invalid_revision"
    after = harness.service.status(plan_id)
    assert (after["status"], len(after["attempts"]), _stage(after, 1, "data")["judgment"]) == (
        "awaiting_decision",
        1,
        None,
    )


def test_the_teacher_cap_forces_the_loop_to_finish(tmp_path):
    harness = Harness(tmp_path)
    plan_id = harness.create(task(model={"candidates": ["segformer", "oneformer"], "max_candidates": 1}))
    status = harness.reconcile_until_decision(plan_id)

    with pytest.raises(BudgetExceeded) as error:
        _propose(harness, plan_id, status)

    assert error.value.code == "max_teachers_reached"
    assert _finish(harness, plan_id, status, kind="exhausted")["status"] == "exhausted"


def test_the_gpu_budget_cancels_the_running_stage_and_blocks_new_teachers(tmp_path):
    harness = Harness(tmp_path, scenario(polls_to_finish=2))
    plan_id = harness.create(task(budget={"gpu_hours": 0.25}))

    status = harness.reconcile_until_decision(plan_id)

    assert status["reason"] == PLAN_GPU_REASON
    assert _stage(status, 1, "data")["status"] == "cancelled"
    assert status["budget"]["gpu_hours_used"] >= 0.25
    with pytest.raises(ValidationError) as error:
        _propose(harness, plan_id, status)
    assert "no GPU hours left" in error.value.detail["issues"][0]


def test_a_failed_step_ends_the_stage_with_no_values(tmp_path):
    script = scenario()
    script["models"][MODEL_A]["train"] = {"error": "CUDA out of memory"}
    harness = Harness(tmp_path, script)
    plan_id = harness.create()

    status = harness.reconcile_until_decision(plan_id)

    assert _stage(status, 1, "data")["values"] == {"kpi": None, "latency": None}
    steps = {
        step["step"]: step for step in harness.service.attempt_result(plan_id, 1)["stages"][0]["steps"]
    }
    assert steps["train"]["error"] == "CUDA out of memory"
    assert steps["evaluate"]["status"] == "pending"


def test_stop_cancels_the_running_job_and_submits_nothing_more(tmp_path):
    harness = Harness(tmp_path, scenario(polls_to_finish=5))
    plan_id = harness.create()
    harness.service.reconcile()

    assert harness.service.stop("stop-1", plan_id, "user asked to stop")["status"] == "stopping"
    harness.service.reconcile()
    assert harness.execution.cancelled == ["plan-1.1.data.baseline"]
    assert harness.service.status(plan_id)["status"] == "stopping"

    harness.service.reconcile()
    final = harness.service.status(plan_id)
    assert (final["status"], _stage(final, 1, "data")["status"]) == ("stopped", "cancelled")
    assert harness.execution.submitted == ["plan-1.1.data.baseline"]


def test_the_wall_time_budget_stops_the_loop(harness):
    plan_id = harness.create(task(budget={"gpu_hours": 10, "wall_clock_s": 3600}))
    harness.clock.now += 3600

    harness.service.reconcile()
    harness.service.reconcile()

    final = harness.service.status(plan_id)
    assert (final["status"], final["reason"]) == ("stopped", WALL_TIME_REASON)


def test_a_restarted_service_resubmits_jobs_the_backend_lost(tmp_path):
    harness = Harness(tmp_path, scenario(polls_to_finish=3))
    plan_id = harness.create()
    harness.service.reconcile()

    fresh = ScriptedExecution(SCENARIO, TASK_PROFILES)
    harness.reopen(fresh)
    status = harness.reconcile_until_decision(plan_id)

    assert _stage(status, 1, "data")["status"] == "succeeded"
    assert fresh.submitted[0] == "plan-1.1.data.baseline"


class _SubmitThenFail(ScriptedExecution):
    """The job reaches the backend but the submit call reports a failure."""

    def submit(self, job_id, job):
        first = job_id not in self.submitted
        super().submit(job_id, job)
        if first:
            raise ProviderError("timeout", "submit timed out")


def test_an_uncertain_submission_is_reconciled_instead_of_repeated(tmp_path):
    execution = _SubmitThenFail(SCENARIO, TASK_PROFILES)
    harness = Harness(tmp_path)
    harness.reopen(execution)
    plan_id = harness.create()

    status = harness.reconcile_until_decision(plan_id)

    assert _stage(status, 1, "data")["status"] == "succeeded"
    assert execution.submitted.count("plan-1.1.data.baseline") == 1


def test_a_new_plan_waits_queued_until_the_executor_starts_it(harness):
    plan_id = harness.create_queued()
    harness.service.reconcile()

    status = harness.service.status(plan_id)
    assert (status["status"], status["next"], status["attempts"]) == ("queued", "queued", [])
    assert harness.execution.submitted == []
    queue = harness.service.queue()
    assert [plan["plan_id"] for plan in queue["queued"]] == [plan_id]
    assert (queue["executing"], queue["to_report"]) == ([], [])

    assert harness.service.start("start-1", plan_id, EXECUTOR)["attempt"] == 1
    harness.service.reconcile()
    assert harness.service.status(plan_id)["status"] in ("running", "awaiting_decision")
    assert harness.execution.submitted != []
    with pytest.raises(ConflictError) as error:
        harness.service.start("start-2", plan_id, EXECUTOR)
    assert error.value.code == "plan_not_queued"


def test_a_queued_plan_is_stopped_at_once_and_never_reported(harness):
    plan_id = harness.create_queued()

    assert harness.service.stop("stop-1", plan_id, "wrong data")["status"] == "stopped"
    assert harness.service.queue() == {"queued": [], "executing": [], "commands": [], "to_report": []}


def test_only_the_executor_holding_the_lease_drives_a_plan(harness):
    plan_id = harness.create()

    harness.service.status(plan_id, lease=EXECUTOR)
    with pytest.raises(ConflictError) as error:
        harness.service.status(plan_id, lease="executor-2")
    assert error.value.code == "plan_leased"
    assert harness.service.queue()["executing"][0]["leased"] is True

    harness.clock.now += LEASE_SECONDS + 1
    assert harness.service.queue()["executing"][0]["leased"] is False
    harness.service.status(plan_id, lease="executor-2")
    assert harness.service.queue()["executing"][0]["executor_id"] == "executor-2"


def test_the_start_and_the_end_are_reported_once_with_the_last_agent_report(harness):
    plan_id = harness.create()
    assert [item["event"] for item in harness.service.queue()["to_report"]] == ["submitted"]
    harness.service.reported(plan_id, "submitted")
    assert harness.service.queue()["to_report"] == []

    status = harness.reconcile_until_decision(plan_id)
    harness.service.record_run(plan_id, {"agent": "gear", "report": "teacher A misses the KPI"})
    _finish(harness, plan_id, status, kind="exhausted")
    harness.service.record_run(plan_id, {"agent": "gear", "report": "nothing left to try"})

    (ended,) = harness.service.queue()["to_report"]
    assert (ended["event"], ended["status"], ended["text"]) == (
        "ended",
        "exhausted",
        f"Plan {plan_id} has ended (exhausted). The plan supervisor's final report:\n\n"
        "nothing left to try",
    )
    harness.service.reported(plan_id, "ended")
    assert harness.service.queue()["to_report"] == []
    runs = harness.service.runs(plan_id, last=5)["runs"]
    assert [(run["revision"], run["report"]) for run in runs] == [
        (1, "teacher A misses the KPI"),
        (2, "nothing left to try"),
    ]


def _told(harness, event):
    return [item for item in harness.service.queue()["to_report"] if item["event"] == event]


def test_each_ended_stage_of_a_running_plan_is_reported_once_with_its_values(harness):
    plan_id = harness.create()
    harness.service.reported(plan_id, "submitted")
    assert _told(harness, "progress") == []  # nothing ended yet

    harness.reconcile_until_decision(plan_id)

    [progress] = _told(harness, "progress")
    assert (progress["ref"], progress["status"]) == ("1/data", "awaiting_decision")
    assert progress["text"] == (
        f"Progress on plan {plan_id}: attempt 1 data gear ({TEACHER_A}) succeeded;"
        " miou 0.85 (target 0.9), latency_ms 20 (target 33.3)."
    )
    harness.service.reported(plan_id, "progress", "1/data")
    assert _told(harness, "progress") == []


def test_a_stage_with_a_failed_step_reports_what_failed(tmp_path):
    script = scenario()
    script["models"][MODEL_A]["train"] = {"error": "CUDA out of memory"}
    harness = Harness(tmp_path, script)
    plan_id = harness.create()
    harness.reconcile_until_decision(plan_id)

    [progress] = _told(harness, "progress")

    assert progress["text"] == (
        f"Progress on plan {plan_id}: attempt 1 data gear ({TEACHER_A}) failed; miou not measured"
        " (target 0.9), latency_ms not measured (target 33.3); train failed: CUDA out of memory."
    )


REPORT = (
    "Worker gpu-1 failed the preflight check, so plan plan-1 did not start its gear (1 check failed):\n"
    "- disk: 12.0 GB free on the disk of the worker's root folder; a plan needs at least 200 GB free there"
)


class _PreflightFails(ScriptedExecution):
    """A gear backend whose worker fails its preflight check until it is ``fixed``: a Job submitted
    meanwhile fails with that code. As a gear session does, a Job its check failed resumes when it is
    submitted again (its plan was resumed): checked again, it fails again or runs as scripted."""

    def __init__(self, code="worker_preflight_failed"):
        super().__init__(SCENARIO, TASK_PROFILES)
        self.code, self.fixed = code, False
        self.failed, self.resumed = set(), []

    def submit(self, job_id, job):
        if job_id in self.failed:
            self.resumed.append(job_id)
            if self.fixed:
                self.failed.discard(job_id)
            return
        super().submit(job_id, job)
        if not self.fixed:
            self.failed.add(job_id)

    def status(self, job_id):
        if job_id in self.failed:
            return JobStatus(JobState.FAILED, REPORT, 0.0, self.code)
        return super().status(job_id)


def _failed_plan(tmp_path, code="worker_preflight_failed"):
    harness = Harness(tmp_path)
    harness.reopen(_PreflightFails(code))
    plan_id = harness.create()
    harness.service.reported(plan_id, "submitted")
    return harness, plan_id, harness.reconcile_until_decision(plan_id)


def test_a_worker_failing_its_preflight_check_fails_the_plan_without_a_decision(tmp_path):
    harness, plan_id, status = _failed_plan(tmp_path)
    assert (status["status"], status["next"], status["reason"]) == ("failed", "done", REPORT)
    assert _stage(status, 1, "data")["status"] == "failed"
    (step, *_) = harness.service.attempt_result(plan_id, 1)["stages"][0]["steps"]
    assert (step["status"], step["error"]) == ("failed", REPORT)
    assert step["error_code"] == "worker_preflight_failed"
    assert harness.service.queue()["executing"] == []  # nothing more runs
    harness.service.reconcile()
    assert harness.execution.submitted == ["plan-1.1.data.baseline"]
    with pytest.raises(ConflictError) as stopped:
        harness.service.stop("stop-1", plan_id, "too late")
    assert stopped.value.code == "loop_finished"


def test_a_failed_plan_tells_the_user_once_with_the_raw_error(tmp_path):
    harness, plan_id, _ = _failed_plan(tmp_path)
    (ended,) = harness.service.queue()["to_report"]
    assert (ended["event"], ended["status"], ended["raw_error"]) == ("ended", "failed", REPORT)
    assert ended["text"] == (
        f"Plan {plan_id} has failed: its worker did not pass the preflight check, so the plan stopped"
        " and nothing more runs. The raw error says what to fix on the worker; once it is fixed, the"
        " user can resume the plan, which continues where it stopped."
    )
    harness.service.reported(plan_id, "ended")
    assert harness.service.queue()["to_report"] == []


def test_a_failed_plan_resumes_where_it_stopped_once_its_worker_is_fixed(tmp_path):
    harness, plan_id, _ = _failed_plan(tmp_path)
    harness.service.reported(plan_id, "ended")
    harness.execution.fixed = True
    harness.clock.now += 3600  # the user fixed the worker an hour later

    resumed = harness.service.resume_plan("resume-1", plan_id)

    expected = {"plan_id": plan_id, "status": "running", "attempt": 1, "stage": "data", "revision": 1}
    assert resumed == expected
    assert harness.service.resume_plan("resume-1", plan_id) == expected  # a retry gets the first answer
    plan = harness.service.status(plan_id)
    assert (plan["status"], plan["next"], len(plan["attempts"])) == ("running", "wait", 1)
    (executing,) = harness.service.queue()["executing"]
    assert (executing["plan_id"], executing["leased"]) == (plan_id, False)  # for the plan executor
    status = harness.reconcile_until_decision(plan_id)
    assert (status["status"], _stage(status, 1, "data")["status"]) == ("awaiting_decision", "succeeded")
    assert harness.execution.resumed == ["plan-1.1.data.baseline"]  # the same Job, not a new one
    assert harness.execution.submitted.count("plan-1.1.data.baseline") == 1
    assert [item["event"] for item in harness.service.queue()["to_report"]] == ["progress"]


def test_the_time_a_plan_spent_failed_does_not_count_against_its_wall_clock(tmp_path):
    harness = Harness(tmp_path)
    harness.reopen(_PreflightFails())
    plan_id = harness.create(task(budget={"gpu_hours": 10, "wall_clock_s": 3600}))
    harness.reconcile_until_decision(plan_id)
    harness.clock.now += 3000
    harness.execution.fixed = True
    harness.service.resume_plan("resume-1", plan_id)
    harness.clock.now += 3000  # 6000 s since the start, 3000 s of them running
    harness.service.reconcile()
    assert harness.service.status(plan_id)["status"] in ("running", "awaiting_decision")
    assert harness.service.status(plan_id)["budget"]["seconds_left"] == 600


def test_a_worker_still_failing_its_check_fails_the_resumed_plan_again(tmp_path):
    harness, plan_id, _ = _failed_plan(tmp_path)
    harness.service.reported(plan_id, "ended")
    harness.service.resume_plan("resume-1", plan_id)
    status = harness.reconcile_until_decision(plan_id)
    assert (status["status"], status["reason"]) == ("failed", REPORT)
    assert harness.execution.resumed == ["plan-1.1.data.baseline"]
    (ended,) = harness.service.queue()["to_report"]  # the user is told again
    assert (ended["event"], ended["raw_error"]) == ("ended", REPORT)
    assert harness.service.resume_plan("resume-2", plan_id)["status"] == "running"  # and may resume again


def test_only_a_failed_plan_resumes(tmp_path):
    harness, plan_id, _ = _failed_plan(tmp_path)
    harness.service.replan("replan-1", plan_id, {"budget": {"gpu_hours": 5}}, "more GPU")
    with pytest.raises(ConflictError) as replaced:
        harness.service.resume_plan("resume-1", plan_id)
    assert replaced.value.code == "plan_replaced"
    (tmp_path / "other").mkdir()
    other = Harness(tmp_path / "other")
    running = other.create()
    with pytest.raises(ConflictError) as refused:
        other.service.resume_plan("resume-1", running)
    assert (refused.value.code, refused.value.info.details["status"]) == ("plan_not_failed", "running")


def test_a_job_failing_with_another_code_waits_for_the_plan_supervisor(tmp_path):
    _, _, status = _failed_plan(tmp_path, code="op_failed")
    assert (status["status"], status["next"]) == ("awaiting_decision", "decide")


def test_an_ended_plan_reports_its_end_not_its_stages(harness):
    plan_id = harness.create()
    status = harness.reconcile_until_decision(plan_id)
    _finish(harness, plan_id, status, kind="exhausted")

    assert [item["event"] for item in harness.service.queue()["to_report"]] == [
        "submitted",
        "ended",
    ]


def test_a_decision_waiting_too_long_is_reported_once_per_stage(harness):
    plan_id = harness.create()
    harness.reconcile_until_decision(plan_id)
    assert _told(harness, "decision_overdue") == []

    harness.clock.now += DECISION_OVERDUE_SECONDS - 1
    assert _told(harness, "decision_overdue") == []
    harness.clock.now += 1

    [overdue] = _told(harness, "decision_overdue")
    assert (overdue["ref"], overdue["status"]) == ("1/data", "awaiting_decision")
    assert overdue["text"] == (
        f"Plan {plan_id} is waiting longer than expected: the plan has waited 10 min for the plan"
        " supervisor's decision after attempt 1's data gear ended. It keeps waiting; the user can"
        " stop or change it."
    )
    harness.service.reported(plan_id, "decision_overdue", "1/data")
    harness.clock.now += DECISION_OVERDUE_SECONDS
    assert _told(harness, "decision_overdue") == []
    # The decision being late leaves the stage's own progress report pending.
    assert [item["ref"] for item in _told(harness, "progress")] == ["1/data"]


def test_a_decided_stage_is_not_overdue(harness):
    plan_id = harness.create()
    status = harness.reconcile_until_decision(plan_id)
    _propose(harness, plan_id, status)  # the next teacher starts: the plan runs again
    harness.clock.now += DECISION_OVERDUE_SECONDS * 2

    assert harness.service.status(plan_id)["status"] == "running"
    assert _told(harness, "decision_overdue") == []


def test_a_stage_report_names_an_existing_stage(harness):
    plan_id = harness.create()
    harness.reconcile_until_decision(plan_id)

    for ref, error in ((None, ValidationError), ("data", ValidationError), ("2/data", NotFoundError)):
        with pytest.raises(error):
            harness.service.reported(plan_id, "progress", ref)


def test_the_wall_time_counts_from_the_start_not_from_the_queue(harness):
    plan_id = harness.create_queued(task(budget={"gpu_hours": 10, "wall_clock_s": 3600}))
    harness.clock.now += 7200
    harness.service.start("start-1", plan_id, EXECUTOR)
    harness.service.reconcile()

    status = harness.service.status(plan_id)
    assert status["status"] in ("running", "awaiting_decision")
    assert status["reason"] != WALL_TIME_REASON


def _command(harness, plan_id, kind="change", idempotency_key="command-1"):
    return harness.service.post_command(
        idempotency_key, plan_id, {"kind": kind, "text": "lower the latency target to 30 ms"}
    )


def test_a_plan_command_waits_for_the_plan_supervisor_and_is_reported_once_handled(harness):
    plan_id = harness.create()
    command = _command(harness, plan_id)

    status = harness.service.status(plan_id)
    assert status["next"] == "command"
    assert [item["command_id"] for item in status["commands"]] == [command["command_id"]]
    assert _command(harness, plan_id) == command  # a retried post returns the first response

    report = {
        "agent": "khai-plan-supervisor",
        "report": "replanned",
        "command_id": command["command_id"],
    }
    harness.service.record_run(plan_id, report)

    assert harness.service.status(plan_id)["commands"] == []
    [told] = [item for item in harness.service.queue()["to_report"] if item["event"] == "handled"]
    assert (told["ref"], told["text"]) == (
        command["command_id"],
        f"The plan supervisor handled the user's command to change plan {plan_id}. Its report:"
        "\n\nreplanned",
    )
    harness.service.reported(plan_id, "handled", command["command_id"])
    assert all(item["event"] != "handled" for item in harness.service.queue()["to_report"])


def test_a_replan_queues_a_linked_plan_and_stops_the_old_one_once(harness):
    plan_id = harness.create()
    harness.reconcile_until_decision(plan_id)

    replaced = harness.service.replan("replan-1", plan_id, {"budget": {"gpu_hours": 5}}, "more GPU")

    assert (replaced["plan_id"], replaced["parent_plan_id"]) == ("plan-2", plan_id)
    assert replaced["parent_status"] == "stopped"
    new = harness.service.status("plan-2")
    assert (new["status"], new["parent_plan_id"]) == ("queued", plan_id)
    assert harness.service.status(plan_id)["replaced_by"] == "plan-2"
    with pytest.raises(ConflictError) as error:
        harness.service.replan("replan-2", plan_id, {"budget": {"gpu_hours": 6}}, "again")
    assert error.value.code == "plan_replaced"


def test_the_commands_left_on_a_replaced_plan_move_to_the_new_plan(harness):
    plan_id = harness.create()
    first = _command(harness, plan_id)
    second = harness.service.post_command(
        "command-2", plan_id, {"kind": "change", "text": "accuracy above 0.8"}
    )
    replaced = harness.service.replan("replan-1", plan_id, {"budget": {"gpu_hours": 5}}, "lower")

    harness.service.record_run(
        plan_id,
        {"agent": "khai-plan-supervisor", "report": "replanned", "command_id": first["command_id"]},
    )

    assert harness.service.status(plan_id)["commands"] == []
    new = harness.service.status(replaced["plan_id"])
    assert [command["command_id"] for command in new["commands"]] == [second["command_id"]]
    assert new["next"] == "command"
    [told] = [item for item in harness.service.queue()["to_report"] if item["event"] == "handled"]
    assert told["ref"] == first["command_id"]


def test_a_queued_plan_with_a_plan_command_is_handled_before_it_is_started(harness):
    plan_id = harness.create_queued()
    _command(harness, plan_id, kind="stop")

    queue = harness.service.queue()

    assert queue["queued"] == []
    assert [(plan["plan_id"], plan["status"]) for plan in queue["commands"]] == [(plan_id, "queued")]


def test_plan_commands_that_cannot_apply_are_refused(harness):
    plan_id = harness.create_queued()
    harness.service.stop("stop-1", plan_id, "wrong data")

    with pytest.raises(ConflictError) as stopped:
        _command(harness, plan_id, kind="stop")
    with pytest.raises(ValidationError) as invalid:
        harness.service.post_command("command-2", plan_id, {"kind": "pause", "text": "wait"})
    with pytest.raises(NotFoundError) as unknown:
        harness.service.record_run(
            plan_id, {"agent": "khai-plan-supervisor", "report": "x", "command_id": "command-none"}
        )

    assert stopped.value.code == "loop_finished"
    assert invalid.value.code == "invalid_command"
    assert unknown.value.code == "unknown_command"


def test_a_late_decision_names_a_short_wait_in_seconds_and_a_budget_stop():
    stage = Stage(plan_id="p", attempt=2, gear=Gear.MODEL, status=StageStatus.SUCCEEDED)
    after = "for the plan supervisor's decision after attempt 2's model gear ended"

    ended = SimpleNamespace(reason="attempt 2 model gear succeeded")
    assert _overdue_summary(ended, stage, 45) == f"the plan has waited 45 s {after}"
    budget = SimpleNamespace(reason="plan GPU budget exhausted")
    assert _overdue_summary(budget, stage, 3 * 3600) == (
        f"the plan has waited 3.0 h {after} (plan GPU budget exhausted)"
    )


def test_deft_telemetry_reports_measured_kpis_and_step_states(harness):
    events = []
    recorder = TelemetryRecorder(
        SimpleNamespace(emit=events.append), AccessScope(user_id="u", workspace_id="w")
    )
    ports = replace(harness.service._ports, telemetry=recorder)
    harness.service = CvService(ports, harness.root / "work")
    plan_id = harness.create()
    status = harness.reconcile_until_decision(plan_id)
    assert status["status"] == "awaiting_decision"
    assert recorder.failed_events == 0
    metric = next(
        event
        for event in events
        if event.event_name == "deft.metric" and event.attributes["metric_name"] == "miou"
    )
    assert metric.plan_id == plan_id and metric.measurements["value"] == 0.85
    assert metric.outcome == "measured"
    states = [event for event in events if event.event_name == "deft.step_state"]
    assert states and all(event.plan_id == plan_id and event.job_id for event in states)
    assert any(event.outcome == "submitting" for event in states)
    assert any(event.outcome == "succeeded" for event in states)
    assert all("checkpoint" not in event.measurements for event in events)
