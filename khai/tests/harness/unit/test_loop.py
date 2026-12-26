# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import logging
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from harness_support import (
    EXECUTOR,
    GPU_SECONDS_PER_JOB,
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
from khai.harness.cv.data_gear import DATA_GEAR_STEPS
from khai.harness.cv.execution.fake import ScriptedBenchmark, ScriptedExecution
from khai.harness.cv.execution.model_gear import UNAVAILABLE_REASON, UnavailableModelGear
from khai.harness.cv.loop.records import DEFAULT_OWNER, LoopStatus, Stage, StageStatus
from khai.harness.cv.loop.service import (
    DECISION_OVERDUE_SECONDS,
    LEASE_SECONDS,
    MAX_AUTO_RESUMES,
    RATE_LIMIT_RESUME_SECONDS,
    TEST_SET_TEXT,
    WORKER_STOPPED_RESUME_SECONDS,
    CvService,
    _overdue_summary,
)
from khai.harness.cv.recipes import STAGES
from khai.harness.cv.report.record import TEST_NOT_GIVEN, TEST_SCORING
from khai.harness.cv.runner.report import iteration_records
from khai.harness.cv.targets import Gear
from khai.harness.logs import CorrelationFilter, JsonFormatter, TextFormatter, log_event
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


def test_the_delivered_model_files_size_is_in_the_card_the_report_and_the_end_of_plan_message(tmp_path):
    """QAA-200: the deployment implications include the delivered model's size: the model card
    (``size_bytes``, ``size``), the run record and ``report.md``, the ``finish`` result the plan
    supervisor reports from (``delivery.model_size``) and the ``ended`` message the user is told."""
    script = scenario()
    script["models"][MODEL_A]["evaluate"] = {"metrics": {"miou": 0.95}}
    harness = Harness(tmp_path, script)
    plan_id = harness.create()
    status = harness.reconcile_until_decision(plan_id)
    trained = Path(tmp_path / "work" / plan_id / "attempt-1" / "data" / "train" / "model.ckpt")
    trained.parent.mkdir(parents=True, exist_ok=True)
    trained.write_bytes(b"w" * 1_234_567)

    result = _finish(harness, plan_id, status)

    card = json.loads(Path(result["delivery"]["model_card"]).read_text())
    assert (card["size_bytes"], card["size"]) == (1_234_567, "1.2 MB")
    assert result["delivery"]["model_size"] == {"bytes": 1_234_567, "text": "1.2 MB"}
    record = json.loads(Path(result["delivery"]["record"]).read_text())
    assert record["final"]["model"]["size_bytes"] == 1_234_567
    report = Path(result["delivery"]["report"]).read_text()
    assert f"- **Model to use:** {TEACHER_A}.ckpt (round " in report
    assert "size 1.2 MB (1,234,567 bytes)" in report
    harness.service.record_run(plan_id, {"agent": "gear", "report": "the model meets every target"})
    (ended,) = _told(harness, "ended")
    assert ended["text"].endswith(f"Delivered model file: {TEACHER_A}.ckpt, 1.2 MB (1,234,567 bytes).")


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


def test_a_teacher_that_meets_accuracy_but_not_latency_must_go_through_the_model_gear(harness):
    plan_id = harness.create()
    first = harness.reconcile_until_decision(plan_id)
    assert "model_gear_due" not in first  # teacher A misses the accuracy KPI
    _propose(harness, plan_id, first)
    status = harness.reconcile_until_decision(plan_id)
    assert status["model_gear_due"] == {"attempt": 2, "missed": ["latency"]}

    with pytest.raises(ConflictError) as no_teacher:
        _propose(harness, plan_id, status, idempotency_key="propose-2", gears=teacher(TEACHER_A))
    with pytest.raises(ConflictError) as no_end:
        _finish(harness, plan_id, status, kind="exhausted")

    assert (no_teacher.value.code, no_end.value.code) == ("model_gear_due", "model_gear_due")
    assert "model gear" in no_end.value.message.lower()
    _model_gear(harness, plan_id, status)
    assert "model_gear_due" not in harness.reconcile_until_decision(plan_id)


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

    assert harness.service.create_plan("create-1", task(), compiler_draft["digest"])["plan_id"] == plan_id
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


class _DataGearSessions:
    """A Data Gear backend scripted as its gear session: each status read charges ``seconds`` more GPU
    time, the session never ends by itself (unless ``allowance`` seconds stop it, as its worker does), and
    once cancelled it keeps ``stopped`` as the result of the steps its run completed
    (``bridge.StoppedResultPort``)."""

    def __init__(self, stopped, seconds=600.0, allowance=None):
        self.stopped, self.seconds, self.allowance = stopped, seconds, allowance
        self.jobs = {}

    def submit(self, job_id, job):
        self.jobs.setdefault(job_id, {"state": JobState.RUNNING, "seconds": 0.0})

    def status(self, job_id):
        job = self.jobs.get(job_id)
        if job is None:
            return None
        if not job["state"].terminal:
            job["seconds"] += self.seconds
            if self.allowance is not None and job["seconds"] >= self.allowance:
                job["state"] = JobState.CANCELLED
        return JobStatus(job["state"], None, job["seconds"])

    def result(self, job_id):
        raise NotFoundError("no_result", f"Session {job_id} has no result")

    def cancel(self, job_id):
        if not self.jobs[job_id]["state"].terminal:
            self.jobs[job_id]["state"] = JobState.CANCELLED

    def stopped_result(self, job_id):
        return self.stopped if self.jobs[job_id]["state"] is JobState.CANCELLED else None


def _session_harness(tmp_path, checkpoint, miou, rounds, **backend):
    """A harness whose Data Gear is a session (``DATA_GEAR_STEPS``) that, cancelled, keeps ``checkpoint``
    (a local file) measured at ``miou`` with ``rounds``."""
    stopped = {
        "status": "cancelled",
        "metrics": {"miou": miou},
        "checkpoint": checkpoint.as_uri(),
        "rounds": rounds,
        "report": "budget: cancel_requested",
    }
    harness = Harness(tmp_path)
    stages = {Gear.DATA: DATA_GEAR_STEPS, Gear.MODEL: STAGES[Gear.MODEL]}
    harness.reopen(_DataGearSessions(stopped, **backend), stages=stages)
    return harness


def _rounds(baseline, *kept_after):
    """The rounds a Data Gear session records (``iteration_records``) for a run that measured ``baseline``,
    then per round the metric its candidate scored and whether it was kept (``(miou, kept)``), or None for
    a round the budget cancelled before its candidate was evaluated."""
    results = {"baseline": {"metrics": {"miou": baseline}}}
    for number, scored in enumerate(kept_after, start=1):
        results[f"i{number}_gap"] = {"failures": [], "sample_count": 10}
        if scored is not None:
            miou, kept = scored
            results[f"i{number}_evaluate"] = {"metrics": {"miou": miou}}
            best = {"metrics": {"miou": miou if kept else baseline}}
            results[f"i{number}_best"] = {"accepted": kept, "evaluation": best}
    return iteration_records(results, lambda ref: {})


def _delivered(result):
    """The delivered model's bytes and its model card."""
    card = json.loads(Path(result["delivery"]["model_card"]).read_text())
    return Path(result["delivery"]["model"]).read_bytes(), card


def test_a_gpu_budget_stop_before_any_trained_checkpoint_delivers_the_starting_one_and_its_baseline(
    tmp_path,
):
    """QAA-165: the budget cancelled the Data Gear before a round kept a trained checkpoint. Its session
    keeps the starting checkpoint and its baseline metric as the result of what it completed, so the
    stage has its value and the delivery holds that checkpoint, not an empty model card."""
    start = tmp_path / "start.pt"
    start.write_bytes(b"starting weights")
    harness = _session_harness(tmp_path, start, 0.80, _rounds(0.80, None))
    plan_id = harness.create(task(budget={"gpu_hours": 0.25}))

    status = harness.reconcile_until_decision(plan_id)

    assert status["reason"] == PLAN_GPU_REASON
    stage = _stage(status, 1, "data")
    assert (stage["status"], stage["values"]["kpi"]) == ("cancelled", 0.80)
    [progress] = _told(harness, "progress")
    assert "cancelled; miou 0.8 (target 0.9)" in progress["text"]
    model, card = _delivered(_finish(harness, plan_id, status, kind="exhausted"))
    assert model == b"starting weights"
    assert card["sha256"] == hashlib.sha256(model).hexdigest()
    assert (card["from"], card["targets"]["kpi"]["value"], card["targets"]["kpi"]["met"]) == (
        {"attempt": 1, "stage": "data"},
        0.80,
        False,
    )


def test_a_gpu_budget_stop_after_a_kept_round_delivers_that_rounds_checkpoint_with_its_rounds(tmp_path):
    """The budget cancelled the Data Gear in its second round: the delivery holds the first round's kept
    checkpoint with its metric, and the cancelled step keeps the rounds the iteration record shows."""
    kept = tmp_path / "round-1.pt"
    kept.write_bytes(b"round 1 weights")
    rounds = _rounds(0.80, (0.86, True), None)
    harness = _session_harness(tmp_path, kept, 0.86, rounds)
    plan_id = harness.create(task(budget={"gpu_hours": 0.25}))

    status = harness.reconcile_until_decision(plan_id)
    model, card = _delivered(_finish(harness, plan_id, status, kind="exhausted"))

    assert (model, card["targets"]["kpi"]["value"]) == (b"round 1 weights", 0.86)
    assert card["sha256"] == hashlib.sha256(model).hexdigest()
    (step,) = harness.service.attempt_result(plan_id, 1)["stages"][0]["steps"]
    assert step["status"] == "cancelled"
    record = json.loads((tmp_path / "work" / plan_id / "delivery" / "report.json").read_text())
    assert (record["header"]["record_state"], record["header"]["stop"]["case"]) == ("final", "budget")


def test_a_session_its_worker_stopped_on_its_allowance_ends_the_stage_cancelled_with_its_result(tmp_path):
    """The worker cancels the session's Jobs once they used its GPU-hour allowance: the stage ends
    cancelled with what the run completed, not failed, and the plan waits on the GPU budget."""
    start = tmp_path / "start.pt"
    start.write_bytes(b"starting weights")
    harness = _session_harness(tmp_path, start, 0.80, [], seconds=300.0, allowance=900.0)
    plan_id = harness.create(task(budget={"gpu_hours": 0.25}))

    status = harness.reconcile_until_decision(plan_id)

    stage = _stage(status, 1, "data")
    assert (status["reason"], stage["status"], stage["values"]["kpi"]) == (PLAN_GPU_REASON, "cancelled", 0.80)


def test_a_wall_time_stop_delivers_the_best_checkpoint_so_far_and_reports_the_end(tmp_path):
    """QAA-165: the plan's maximum runtime ran out while its Data Gear ran. The stage is cancelled with
    what its run completed, the plan supervisor may only finish, and the plan delivers that checkpoint,
    writes its final record with the wall-time stop case and reports its end."""
    kept = tmp_path / "round-1.pt"
    kept.write_bytes(b"round 1 weights")
    harness = _session_harness(tmp_path, kept, 0.86, _rounds(0.80, (0.86, True)))
    plan_id = harness.create(task(budget={"gpu_hours": 10, "wall_clock_s": 3600}))
    harness.service.reconcile()
    harness.clock.now += 3600

    status = harness.reconcile_until_decision(plan_id)

    assert (status["reason"], _stage(status, 1, "data")["values"]["kpi"]) == (WALL_TIME_REASON, 0.86)
    with pytest.raises(BudgetExceeded) as error:
        _propose(harness, plan_id, status)
    assert error.value.code == "wall_time_exhausted"
    result = _finish(harness, plan_id, status, kind="exhausted")
    model, card = _delivered(result)
    assert (model, card["targets"]["kpi"]["value"]) == (b"round 1 weights", 0.86)
    record = json.loads(Path(result["delivery"]["record"]).read_text())
    assert (record["header"]["record_state"], record["header"]["stop"]["case"]) == ("final", "wall_time")
    harness.service.record_run(plan_id, {"agent": "gear", "report": "the maximum runtime ran out"})
    (ended,) = _told(harness, "ended")
    report, _, test_set = ended["text"].partition("\n\nTest set")
    assert ended["status"] == "exhausted" and report.endswith("the maximum runtime ran out")
    assert test_set  # the user is told the plan's test set too (here: no scorer)
    harness.service.reported(plan_id, "ended")
    assert _told(harness, "ended") == []


def test_a_user_stop_still_ends_the_plan_stopped_without_a_delivery(tmp_path):
    """A user's stop is not a budget: the plan ends ``stopped`` once its stage drained, with no decision
    and no delivery, whatever its cancelled session kept."""
    start = tmp_path / "start.pt"
    start.write_bytes(b"starting weights")
    harness = _session_harness(tmp_path, start, 0.80, [])
    plan_id = harness.create()
    harness.service.reconcile()

    harness.service.stop("stop-1", plan_id, "user asked to stop")
    harness.service.reconcile()
    harness.service.reconcile()

    final = harness.service.status(plan_id)
    assert (final["status"], _stage(final, 1, "data")["status"]) == ("stopped", "cancelled")
    assert not (tmp_path / "work" / plan_id / "delivery" / "model_card.json").exists()


def test_a_failed_step_ends_the_stage_with_no_values(tmp_path):
    script = scenario()
    script["models"][MODEL_A]["train"] = {"error": "CUDA out of memory"}
    harness = Harness(tmp_path, script)
    plan_id = harness.create()

    status = harness.reconcile_until_decision(plan_id)

    assert _stage(status, 1, "data")["values"] == {"kpi": None, "latency": None}
    steps = {step["step"]: step for step in harness.service.attempt_result(plan_id, 1)["stages"][0]["steps"]}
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


def test_the_wall_time_budget_cancels_the_running_stage_and_leaves_only_finish(harness):
    """Like the GPU budget, the wall time drains the running stage and returns the decision to the plan
    supervisor, who may only finish: the plan then ends ``exhausted`` with its record final and its end
    reported, instead of ``stopped`` with neither."""
    plan_id = harness.create(task(budget={"gpu_hours": 10, "wall_clock_s": 3600}))
    harness.clock.now += 3600

    status = harness.reconcile_until_decision(plan_id)

    assert (status["status"], status["reason"]) == ("awaiting_decision", WALL_TIME_REASON)
    assert _stage(status, 1, "data")["status"] == "cancelled"
    with pytest.raises(BudgetExceeded) as error:
        _propose(harness, plan_id, status)
    assert error.value.code == "wall_time_exhausted"
    result = _finish(harness, plan_id, status, kind="exhausted")
    record = json.loads(Path(result["delivery"]["record"]).read_text())
    assert (record["header"]["record_state"], record["header"]["stop"]["case"]) == ("final", "wall_time")
    assert [item["event"] for item in _told(harness, "ended")] == ["ended"]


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
    assert harness.service.queue() == {
        "queued": [],
        "executing": [],
        "commands": [],
        "resuming": [],
        "to_report": [],
    }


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
    unscored = "not scored (this KHAI service has no benchmark scorer configured)"
    assert (ended["event"], ended["status"], ended["text"]) == (
        "ended",
        "exhausted",
        f"Plan {plan_id} has ended (exhausted). The plan supervisor's final report:\n\nnothing left to try"
        "\n\n" + TEST_SET_TEXT.format(test_set=unscored),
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

    def __init__(self, code="worker_preflight_failed", error=REPORT):
        super().__init__(SCENARIO, TASK_PROFILES)
        self.code, self.error, self.fixed = code, error, False
        self.failed, self.resumed, self.runtime_changes = set(), [], []

    def submit(self, job_id, job):
        if job_id in self.failed:
            self.resumed.append(job_id)
            if self.fixed:
                self.failed.discard(job_id)
            return
        super().submit(job_id, job)
        if not self.fixed:
            self.failed.add(job_id)

    def change_runtime_config(self, job_id, config):
        self.runtime_changes.append((job_id, config))

    def status(self, job_id):
        if job_id in self.failed:
            return JobStatus(JobState.FAILED, self.error, 0.0, self.code)
        return super().status(job_id)


def _failed_plan(tmp_path, code="worker_preflight_failed", error=REPORT):
    harness = Harness(tmp_path)
    harness.reopen(_PreflightFails(code, error))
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


def test_a_job_its_host_killed_fails_the_plan_without_a_decision_and_resumes_where_it_stopped(tmp_path):
    """Exit code 137 (most often out of host memory) is not the teacher's failure: the plan fails with
    what to do instead of waiting for the plan supervisor (who would count the teacher as tried), does
    not resume by itself, and once resumed runs the same step again where it stopped."""
    harness, plan_id, status = _failed_plan(tmp_path, code="job_killed")
    assert (status["status"], status["next"]) == ("failed", "done")
    assert status["reason"] == f"{REPORT}; free memory on the worker's host, then ask KHAI to resume the plan"
    queue = harness.service.queue()
    assert (queue["executing"], queue["resuming"]) == ([], [])
    (ended,) = queue["to_report"]
    killed = f"Plan {plan_id} has failed: the host of its worker killed one of its Jobs"
    assert ended["text"].startswith(killed)
    harness.service.reported(plan_id, "ended")
    harness.execution.fixed = True

    assert harness.service.resume_plan("resume-1", plan_id)["status"] == "running"

    status = harness.reconcile_until_decision(plan_id)
    assert (status["status"], _stage(status, 1, "data")["status"]) == ("awaiting_decision", "succeeded")
    assert harness.execution.resumed == ["plan-1.1.data.baseline"]  # the same Job, not a new one


KILLED_BEFORE_JOB_KILLED = (
    "Job j failed: operation_failed: Container operation returned a nonzero exit code (exit code 137)"
)


def test_a_plan_a_killed_job_ended_exhausted_before_job_killed_existed_resumes(tmp_path):
    """A killed Job recorded as ``op_failed`` with exit code 137 went to the plan supervisor, which
    ended the plan ``exhausted`` (its teacher counted as tried): that plan resumes like a failed one,
    the killed step runs again, and its record says it can resume."""
    harness, plan_id, status = _failed_plan(tmp_path, code="op_failed", error=KILLED_BEFORE_JOB_KILLED)
    assert status["status"] == "failed"  # a killed Job now fails the plan at once
    harness.service.reported(plan_id, "ended")
    with harness.service._store.transaction():  # as the plan supervisor decided before job_killed
        plan = harness.service._store.plan(plan_id)
        harness.service._store.update_plan(replace(plan, status=LoopStatus.EXHAUSTED, reason="teacher tried"))
    harness.service._write_record(harness.service._store.plan(plan_id))
    record = json.loads((harness.root / "work" / plan_id / "delivery" / "report.json").read_text())
    assert record["resume"]["possible"] is True
    harness.execution.fixed = True

    assert harness.service.resume_plan("resume-1", plan_id)["status"] == "running"

    status = harness.reconcile_until_decision(plan_id)
    assert (status["status"], _stage(status, 1, "data")["status"]) == ("awaiting_decision", "succeeded")
    assert harness.execution.resumed == ["plan-1.1.data.baseline"]


def test_a_failed_deft_plan_whose_step_has_no_error_code_still_resumes(tmp_path):
    """A step stored before the store kept ``error_code`` (schema 10) says nothing of why it failed. A
    plan whose workflow judges candidates never fails on a step, so such a DEFT plan is not taken for
    one a failed workflow step ended: it resumes, as every failed plan did before."""
    harness, plan_id, _ = _failed_plan(tmp_path)
    store = harness.service._store
    (stage,) = store.stages(plan_id)
    with store.transaction():
        for step in store.steps(stage):
            store.update_step(replace(step, error_code=None))
    harness.service._write_record(store.plan(plan_id))
    record = json.loads((harness.root / "work" / plan_id / "delivery" / "report.json").read_text())
    assert (record["resume"]["possible"], record["header"]["stop"]["case"]) == (True, "worker_failed")
    harness.execution.fixed = True

    assert harness.service.resume_plan("resume-1", plan_id)["status"] == "running"


def test_an_exhausted_plan_no_killed_job_ended_does_not_resume(tmp_path):
    harness, plan_id, _ = _failed_plan(tmp_path, code="op_failed")
    with harness.service._store.transaction():
        plan = harness.service._store.plan(plan_id)
        harness.service._store.update_plan(replace(plan, status=LoopStatus.EXHAUSTED, reason="teacher tried"))
    with pytest.raises(ConflictError) as refused:
        harness.service.resume_plan("resume-1", plan_id)
    assert (refused.value.code, refused.value.info.details["status"]) == ("plan_not_failed", "exhausted")


WORKERS = {"dataset": {"train": {"num_workers": 4}}}


def _teacher_manifest(harness, plan_id):
    model = harness.service._attempt(plan_id, 1).model_id
    return harness.service._context.host(model).binding.spec.manifest


def test_a_killed_plan_resumes_with_fewer_loader_workers_its_teacher_names_runtime_config(
    tmp_path, monkeypatch
):
    """A runtime setting changes on resume: its gear session gets it for the steps still to run, and
    the plan's reason says so."""
    harness, plan_id, _ = _failed_plan(tmp_path, code="job_killed")
    monkeypatch.setitem(_teacher_manifest(harness, plan_id), "runtime_config", ["dataset.train.num_workers"])
    harness.execution.fixed = True

    harness.service.resume_plan("resume-1", plan_id, runtime_config=WORKERS)

    assert harness.execution.runtime_changes == [("plan-1.1.data.baseline", WORKERS)]
    assert harness.service.status(plan_id)["reason"].endswith(", with dataset.train.num_workers 4")


def test_a_setting_that_can_change_results_does_not_change_on_resume(tmp_path, monkeypatch):
    """Anything but the teacher's runtime_config is refused, naming it, and the plan stays failed."""
    harness, plan_id, _ = _failed_plan(tmp_path, code="job_killed")
    monkeypatch.setitem(_teacher_manifest(harness, plan_id), "runtime_config", ["dataset.train.num_workers"])
    with pytest.raises(ValidationError) as refused:
        harness.service.resume_plan("resume-1", plan_id, runtime_config={"train": {"lr": 0.1}, **WORKERS})
    refusal = (refused.value.code, list(refused.value.info.details["settings"]))
    assert refusal == ("not_runtime_config", ["train.lr"])
    assert (harness.execution.runtime_changes, harness.service.status(plan_id)["status"]) == ([], "failed")


def _rate_limited_plan(tmp_path):
    return _failed_plan(tmp_path, code="vlm_rate_limited")


def _iso(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def test_a_rate_limited_gap_analysis_fails_the_plan_until_it_resumes_by_itself(tmp_path):
    harness, plan_id, status = _rate_limited_plan(tmp_path)
    resume_at = _iso(harness.clock.now + RATE_LIMIT_RESUME_SECONDS)
    assert (status["status"], status["next"], status["reason"]) == ("failed", "done", REPORT)
    assert status["resume_at"] == resume_at
    queue = harness.service.queue()
    assert queue["executing"] == []  # nothing runs meanwhile
    assert queue["resuming"] == [
        {
            "plan_id": plan_id,
            "owner": "local",
            "revision": 1,
            "execution_constraints": status["execution_constraints"],
            "execution_disclosure": status["execution_disclosure"],
            "resume_at": resume_at,
            "due": False,
            "auto_resumes": 0,
        }
    ]
    (ended,) = queue["to_report"]
    assert (ended["event"], ended["raw_error"]) == ("ended", REPORT)
    assert ended["text"] == (
        f"Plan {plan_id} has failed for now: the VLM endpoint of its gap analysis still rate-limited it"
        f" (HTTP 429) after every retry, so nothing runs until it resumes by itself at {resume_at}"
        " (automatic resume 1 of 3) and continues where it stopped. Until then the user can resume it"
        " at once, or stop it."
    )
    harness.clock.now += RATE_LIMIT_RESUME_SECONDS
    assert harness.service.queue()["resuming"][0]["due"] is True


def test_the_automatic_resume_runs_the_rate_limited_step_again_where_it_stopped(tmp_path):
    harness, plan_id, _ = _rate_limited_plan(tmp_path)
    harness.service.reported(plan_id, "ended")
    harness.clock.now += RATE_LIMIT_RESUME_SECONDS
    harness.execution.fixed = True  # the endpoint accepts requests again

    resumed = harness.service.resume_plan("auto-resume-1", plan_id, automatic=True)

    assert resumed["status"] == "running"
    plan = harness.service.status(plan_id)
    assert plan["reason"] == (
        "resumed by itself (1 of 3): attempt 1 data gear runs its rate-limited gap analysis again"
    )
    assert "resume_at" not in plan
    assert harness.service.queue()["resuming"] == []
    status = harness.reconcile_until_decision(plan_id)
    assert (status["status"], _stage(status, 1, "data")["status"]) == ("awaiting_decision", "succeeded")
    assert harness.execution.resumed == ["plan-1.1.data.baseline"]  # the same gear session resumed
    with pytest.raises(ConflictError) as again:  # a plan that no longer waits is not resumed twice
        harness.service.resume_plan("auto-resume-2", plan_id, automatic=True)
    assert again.value.code == "plan_not_failed"


def test_after_its_automatic_resumes_a_rate_limited_plan_waits_for_the_user(tmp_path):
    harness, plan_id, _ = _rate_limited_plan(tmp_path)
    for number in range(1, MAX_AUTO_RESUMES + 1):
        harness.service.reported(plan_id, "ended")
        harness.service.resume_plan(f"auto-resume-{number}", plan_id, automatic=True)
        status = harness.reconcile_until_decision(plan_id)  # still rate-limited: fails again
        assert status["status"] == "failed"
    assert "resume_at" not in status
    queue = harness.service.queue()
    assert queue["resuming"] == []
    (ended,) = queue["to_report"]
    assert ended["text"] == (
        f"Plan {plan_id} has failed: the VLM endpoint of its gap analysis still rate-limited it"
        " (HTTP 429) after every retry and 3 automatic resumes, so the plan stopped and nothing"
        " more runs. Once the endpoint accepts requests again, the user can resume the plan, which"
        " continues where it stopped."
    )
    with pytest.raises(ConflictError) as refused:
        harness.service.resume_plan("auto-resume-4", plan_id, automatic=True)
    assert refused.value.code == "no_automatic_resume"

    harness.service.resume_plan("resume-1", plan_id)  # the user's resume starts the count again
    status = harness.reconcile_until_decision(plan_id)
    assert (status["status"], status["resume_at"]) == ("failed", _iso(harness.clock.now + 600))


def test_a_job_its_worker_stopped_on_accounting_failure_fails_the_plan_until_it_resumes(tmp_path):
    """The worker stopped every Project when its accounting database failed (a disk stall) and restarts:
    the plan fails without a decision, resumes by itself ``WORKER_STOPPED_RESUME_SECONDS`` later (counted
    against the same automatic resumes) and runs the stopped step again where it stopped."""
    harness, plan_id, status = _failed_plan(tmp_path, code="worker_accounting_unavailable")
    resume_at = _iso(harness.clock.now + WORKER_STOPPED_RESUME_SECONDS)
    assert (status["status"], status["next"], status["reason"]) == ("failed", "done", REPORT)
    assert status["resume_at"] == resume_at
    queue = harness.service.queue()
    assert [(item["plan_id"], item["resume_at"]) for item in queue["resuming"]] == [(plan_id, resume_at)]
    (ended,) = queue["to_report"]
    assert (ended["event"], ended["raw_error"]) == ("ended", REPORT)
    assert ended["text"] == (
        f"Plan {plan_id} has failed for now: its worker stopped its Jobs because the worker's accounting"
        " database was unavailable (most often the disk stalled), and the worker restarts. Nothing runs"
        f" until the plan resumes by itself at {resume_at} (automatic resume 1 of 3), checks its worker"
        " again and continues where it stopped. Until then the user can resume it at once, or stop it."
    )
    harness.service.reported(plan_id, "ended")
    harness.clock.now += WORKER_STOPPED_RESUME_SECONDS
    assert harness.service.queue()["resuming"][0]["due"] is True
    harness.execution.fixed = True  # the worker is back

    assert harness.service.resume_plan("auto-resume-1", plan_id, automatic=True)["status"] == "running"

    assert harness.service.status(plan_id)["reason"] == (
        "resumed by itself (1 of 3): attempt 1 data gear checks its worker again and runs the step it"
        " stopped again"
    )
    status = harness.reconcile_until_decision(plan_id)
    assert (status["status"], _stage(status, 1, "data")["status"]) == ("awaiting_decision", "succeeded")
    assert harness.execution.resumed == ["plan-1.1.data.baseline"]


def test_after_its_automatic_resumes_a_plan_its_worker_kept_stopping_waits_for_the_user(tmp_path):
    harness, plan_id, _ = _failed_plan(tmp_path, code="worker_accounting_unavailable")
    for number in range(1, MAX_AUTO_RESUMES + 1):
        harness.service.reported(plan_id, "ended")
        harness.service.resume_plan(f"auto-resume-{number}", plan_id, automatic=True)
        status = harness.reconcile_until_decision(plan_id)  # the worker stops it again
        assert status["status"] == "failed"
    assert "resume_at" not in status
    (ended,) = harness.service.queue()["to_report"]
    assert ended["text"] == (
        f"Plan {plan_id} has failed: its worker stopped its Jobs again because the worker's accounting"
        " database was unavailable, after 3 automatic resumes, so the plan stopped and nothing more"
        " runs. Once the worker's disk keeps up (see the worker's log: System health), the user can"
        " resume the plan, which continues where it stopped."
    )


def test_stopping_a_plan_waiting_for_its_automatic_resume_cancels_the_resume(tmp_path):
    harness, plan_id, _ = _rate_limited_plan(tmp_path)
    command = harness.service.post_command("command-1", plan_id, {"kind": "stop", "text": "not needed"})
    assert command["status"] == "pending"  # the user may ask for a stop while the plan waits

    assert harness.service.stop("stop-1", plan_id, "not needed") == {"plan_id": plan_id, "status": "stopped"}

    assert harness.service.queue()["resuming"] == []
    assert harness.service.status(plan_id)["status"] == "stopped"


def test_a_replaced_plan_no_longer_waits_for_its_automatic_resume(tmp_path):
    harness, plan_id, _ = _rate_limited_plan(tmp_path)
    replaced = harness.service.replan("replan-1", plan_id, {"budget": {"gpu_hours": 5}}, "more GPU")
    assert replaced["parent_status"] == "stopped"
    assert [item["plan_id"] for item in harness.service.queue()["resuming"]] == []


class _FailsWithEvidence(_PreflightFails):
    """A gear backend whose Job fails with its error's details and that keeps what a diagnosis reads
    about it, as a gear session does (``progress`` and ``evidence``)."""

    DETAILS = {
        "uri": "ngc://nvidia/tao/teacher:trainable_v1",
        "files": ["best.pth", "experiment.yaml", "last.pth"],
        "file_count": 3,
        "remediation": "Name the checkpoint among the release's files (sources.checkpoint.file)",
    }

    def __init__(self):
        super().__init__("model_source_missing")

    def status(self, job_id):
        status = super().status(job_id)
        return replace(status, error_details=self.DETAILS) if status.state is JobState.FAILED else status

    def progress(self, job_id):
        return None

    def evidence(self, job_id):
        models = [{"uri": self.DETAILS["uri"], "held": True}]
        return {"state": "failed", "error_code": self.code, "models": models}


def _gateway_log(folder, *lines):
    folder.mkdir(exist_ok=True)
    (folder / "20261119T080000Z.log").write_text("".join(f"{line}\n" for line in lines))
    return folder


def test_a_failed_steps_error_details_reach_attempt_and_the_diagnosis_with_its_log(tmp_path):
    job = "plan-1.1.data.baseline"
    logs = _gateway_log(
        tmp_path / "logs",
        f"2026-11-19 08:19:19,477 INFO httpx [khai-gear-{job}] HTTP Request: GET"
        ' https://xfiles.example/blob?Signature=s3cret&ssec-key=k3y "HTTP/1.1 302 Found"',
        f"2026-11-19 08:21:05,246 INFO khai.harness.cv.gear_session [khai-gear-{job}] gear.session"
        " state=failed error_code=model_source_missing",
        "2026-11-19 08:21:06,000 INFO khai.harness.cv.gear_session [khai-gear-plan-9.1.data.baseline]"
        " gear.session state=failed",
    )
    harness = Harness(tmp_path)
    harness.reopen(_FailsWithEvidence(), log_dir=logs)
    plan_id = harness.create()
    harness.reconcile_until_decision(plan_id)

    (step, *_) = harness.service.attempt_result(plan_id, 1)["stages"][0]["steps"]
    assert (step["error_code"], step["error_details"]) == ("model_source_missing", _FailsWithEvidence.DETAILS)
    found = harness.service.diagnose(plan_id)
    assert (found["plan_id"], found["attempt"], found["status"]) == (plan_id, 1, "awaiting_decision")
    (stage,) = found["stages"]
    assert stage["steps"][0]["error_details"]["files"] == ["best.pth", "experiment.yaml", "last.pth"]
    (session,) = stage["sessions"]
    facts = (session["step"], session["job_id"], session["error_code"])
    assert facts == ("baseline", job, "model_source_missing")
    assert session["models"] == [{"uri": "ngc://nvidia/tao/teacher:trainable_v1", "held": True}]
    assert len(session["log"]) == 2  # this gear's lines only, oldest first
    first = session["log"][0]
    assert "302 Found" in first and "s3cret" not in first and "k3y" not in first
    assert harness.service.diagnose(plan_id, 1) == found
    with pytest.raises(NotFoundError):
        harness.service.diagnose(plan_id, 2)


def test_a_plan_without_attempts_has_nothing_to_diagnose(harness):
    plan_id = harness.create_queued()
    assert harness.service.diagnose(plan_id) == {
        "plan_id": plan_id,
        "status": "queued",
        "reason": harness.service.status(plan_id)["reason"],
        "events": [],
        "refusals": [],
        "attempt": None,
        "stages": [],
    }


def _logged(folder, events, *, json_lines=False):
    """A gateway log of ``events`` (each an event, its level and fields), written the way the gateway
    writes its log (``TextFormatter``, or ``JsonFormatter`` with ``json_lines``)."""
    folder.mkdir(exist_ok=True)
    handler = logging.FileHandler(folder / "20261124T080000Z.log")
    handler.setFormatter(JsonFormatter() if json_lines else TextFormatter())
    handler.addFilter(CorrelationFilter())
    logger = logging.getLogger("khai.tests.gateway_log")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    logger.addHandler(handler)
    try:
        for event, level, fields in events:
            log_event(logger, event, level=level, **fields)
    finally:
        logger.removeHandler(handler)
        handler.close()
    return folder


# The model-id refusal of 2026-11-24 (fixed since), as the gateway logged it: the CV agent proposed the
# task its draft completed, whose model is model.id's canonical form, and the service refused that form.
SETTINGS = {"train": {"batch_size": 32}}
GIVEN = task(model={"id": MODEL_A, "config": SETTINGS})
COMPLETED = {**GIVEN, "model": {"config": SETTINGS, "candidates": [MODEL_A], "max_candidates": 1}}
ISSUE = (
    "<root>: Invalid request: model: Value error, model.config changes one model's configuration: give"
    " model.id"
)


def _model_id_refusal(owner):
    refused = {"error_code": "invalid_task", "reason": "The task cannot be planned", "issues": [ISSUE]}
    return [
        (
            "task.drafted",
            logging.INFO,
            {"session_id": owner, "digest": "d1", "task": GIVEN, "completed": COMPLETED},
        ),
        (
            "plan.propose_failed",
            logging.WARNING,
            {"session_id": owner, **refused, "digest": "d1", "task": COMPLETED},
        ),
    ]


@pytest.mark.parametrize("json_lines", [False, True])
def test_a_conversations_diagnosis_shows_a_refusal_with_what_its_draft_changed(tmp_path, json_lines):
    """Without a plan, the diagnosis reads this conversation's refused calls back from the gateway log
    (either format): the model-id refusal, the model block its issue names, and the draft the refused
    task came from with what that draft changed in it: KHAI refused a task it completed itself."""
    others = [
        (event, level, {**fields, "session_id": "someone-else"})
        for event, level, fields in _model_id_refusal("x")
    ]
    logs = _logged(tmp_path / "logs", [*others, *_model_id_refusal(DEFAULT_OWNER)], json_lines=json_lines)
    harness = Harness(tmp_path)
    harness.reopen(ScriptedExecution(SCENARIO, TASK_PROFILES), log_dir=logs)

    found = harness.service.diagnose()

    (refusal,) = found["refusals"]  # this conversation's only
    assert (refusal["event"], refusal["error_code"], refusal["issues"]) == (
        "plan.propose_failed",
        "invalid_task",
        [ISSUE],
    )
    assert refusal["time"] and refusal["task"] == {"model": COMPLETED["model"]}  # the block the issue names
    draft = refusal["from_draft"]
    assert (draft["digest"], draft["refused"]) == ("d1", "completed")
    assert draft["changed"] == [
        {"path": "model.id", "given": MODEL_A, "completed": "(absent)"},
        {"path": "model.candidates", "given": "(absent)", "completed": [MODEL_A]},
        {"path": "model.max_candidates", "given": "(absent)", "completed": 1},
    ]
    assert (found["proposal"], found["plans"], found["log_dir"]) == (None, [], str(logs))
    with pytest.raises(ValidationError) as refused:
        harness.service.diagnose(attempt=1)  # an attempt is a plan's
    assert refused.value.code == "invalid_arguments"


def test_a_plans_diagnosis_shows_its_execution_facts_and_refused_calls_from_the_gateway_log(tmp_path):
    events = [
        ("plan.stage_ended", logging.INFO, {"plan_id": "plan-1", "attempt": 1, "stage_status": "failed"}),
        (
            "step.failed",
            logging.WARNING,
            {"plan_id": "plan-1", "step": "i1_select", "error": "token=abc12345"},
        ),
        ("job.finished", logging.INFO, {"plan_id": "plan-1", "state": "succeeded"}),  # no warning: not shown
        ("step.failed", logging.WARNING, {"plan_id": "plan-9", "step": "i1_select"}),  # another plan's
        (
            "revision.propose_failed",
            logging.WARNING,
            {
                "plan_id": "plan-1",
                "error_code": "invalid_revision",
                "issues": ["gears/model: unknown binding"],
            },
        ),
    ]
    harness = Harness(tmp_path)
    harness.reopen(ScriptedExecution(SCENARIO, TASK_PROFILES), log_dir=_logged(tmp_path / "logs", events))
    plan_id = harness.create_queued()

    found = harness.service.diagnose(plan_id)

    assert plan_id == "plan-1"
    assert [(event["event"], event.get("step")) for event in found["events"]] == [
        ("plan.stage_ended", None),
        ("step.failed", "i1_select"),
    ]
    assert "abc12345" not in json.dumps(found["events"])  # secrets masked
    (refusal,) = found["refusals"]
    assert (refusal["event"], refusal["issues"]) == (
        "revision.propose_failed",
        ["gears/model: unknown binding"],
    )


def test_read_file_reads_only_this_owners_job_folders(tmp_path):
    jobs = tmp_path / "gears" / "compute" / "jobs"
    harness = _two_owners(tmp_path, job_folders=jobs)  # owns plan-2; plan-1 is someone else's
    mine = jobs / "plan-2.r1.0123abcd" / "outputs" / "operation.log"
    theirs = jobs / "plan-1.r1.0123abcd" / "outputs" / "operation.log"
    for path in (mine, theirs):
        path.parent.mkdir(parents=True)
        path.write_text("Traceback (most recent call last): token=abc12345\n")
    (jobs / ".khai-mount-check").write_text("check\n")

    assert harness.service.read_file(str(mine))["lines"] == [
        "Traceback (most recent call last): token=[redacted]"
    ]
    for path in (theirs, jobs / ".khai-mount-check"):
        with pytest.raises(NotFoundError):
            harness.service.read_file(str(path))


def _two_owners(tmp_path, **ports):
    """A harness whose default owner has plan-1 and another owner plan-2, reopened as the default owner."""
    harness = Harness(tmp_path)
    harness.reopen(ScriptedExecution(SCENARIO, TASK_PROFILES), owner="someone-else", **ports)
    assert harness.create() == "plan-1"
    harness.reopen(ScriptedExecution(SCENARIO, TASK_PROFILES), **ports)
    assert harness.create() == "plan-2"
    return harness


def test_read_file_reads_only_this_owners_plan_files_and_session_records_masked_and_paged(tmp_path):
    records = tmp_path / "gears" / "sessions"
    harness = _two_owners(tmp_path, session_records=records)
    service = harness.service  # owns plan-2; plan-1 is someone else's
    mine = tmp_path / "work" / "plan-2" / "delivery" / "report.md"
    mine.parent.mkdir(parents=True, exist_ok=True)  # the plan's request trace is there
    mine.write_text(
        "".join(f"line {number}\n" for number in range(1, 451)) + "api_key=abc123 https://h/x?sig=1\n"
    )
    theirs = tmp_path / "work" / "plan-1" / "report.md"
    theirs.parent.mkdir(parents=True, exist_ok=True)  # plan-1's record is already there
    theirs.write_text("not yours\n")
    (records / "data_gear").mkdir(parents=True)
    record = records / "data_gear" / "plan-2.1.data.data_gear.json"
    record.write_text('{"state": "failed", "error_code": "model_source_missing"}\n')
    (records / "data_gear" / "plan-1.1.data.data_gear.json").write_text("{}\n")
    (records / "data_gear" / "plan-2.1.data.data_gear.lock").write_text("")
    outside = tmp_path / "secret.txt"
    outside.write_text("secret\n")
    (mine.parent / "escape.txt").symlink_to(outside)
    (mine.parent / "weights.pth").write_bytes(b"PK\x03\x04\x00\x00binary")

    first = service.read_file(str(mine))
    assert (len(first["lines"]), first["lines"][0], first["next_start"]) == (400, "line 1", 401)
    rest = service.read_file(str(mine), first["next_start"])
    assert (rest["lines"][0], rest["lines"][-1], rest["next_start"]) == (
        "line 401",
        "api_key=[redacted] https://h/x?[redacted]",
        None,
    )
    (saved,) = service.read_file(str(record))["lines"]
    assert saved == '{"state": "failed", "error_code": "model_source_missing"}'
    own = service.read_file(str(tmp_path / "work" / "plan-2" / "plan.json"))  # its own record, in pieces
    assert json.loads("".join(own["lines"]))["plan_id"] == "plan-2"
    refused = [
        theirs,
        tmp_path / "work" / "plan-1" / "plan.json",
        records / "data_gear" / "plan-1.1.data.data_gear.json",
        records / "data_gear" / "plan-2.1.data.data_gear.lock",
        outside,
        mine.parent / "escape.txt",
        tmp_path / "work" / "plan-2" / "missing.txt",
    ]
    for path in refused:
        with pytest.raises(NotFoundError) as unknown:
            service.read_file(str(path))
        assert unknown.value.code == "unknown_file", path
    with pytest.raises(NotFoundError):
        service.read_file("work/plan-2/delivery/report.md")  # only absolute paths
    with pytest.raises(ValidationError) as binary:
        service.read_file(str(mine.parent / "weights.pth"))
    assert binary.value.code == "binary_file"


def test_search_logs_finds_only_this_owners_plan_lines_masked_with_their_tracebacks(tmp_path):
    logs = _gateway_log(
        tmp_path / "logs",
        "2026-11-19 08:00:00,000 INFO gear [khai-gear-plan-2.1.data.data_gear] gear.session_started",
        "2026-11-19 08:05:00,000 ERROR gear [khai-gear-plan-2.1.data.data_gear] failed token=abc",
        "Traceback (most recent call last):",
        '  File "x.py", line 1, in <module>',
        "2026-11-19 08:06:00,000 INFO gear [khai-gear-plan-1.1.data.data_gear] someone else's plan",
        "2026-11-19 08:07:00,000 INFO gear [khai-gear-plan-21.1.data.data_gear] a longer id than ours",
        "2026-11-19 09:00:00,000 INFO actions action.run plan_id=plan-2 https://h/x?sig=1",
    )
    service = _two_owners(tmp_path, log_dir=logs).service

    found = service.search_logs()
    assert found["log_dir"] == str(logs)
    assert found["lines"] == [
        "2026-11-19 08:00:00,000 INFO gear [khai-gear-plan-2.1.data.data_gear] gear.session_started",
        "2026-11-19 08:05:00,000 ERROR gear [khai-gear-plan-2.1.data.data_gear] failed token=[redacted]",
        "Traceback (most recent call last):",
        '  File "x.py", line 1, in <module>',
        "2026-11-19 09:00:00,000 INFO actions action.run plan_id=plan-2 https://h/x?[redacted]",
    ]
    assert service.search_logs(text="error")["lines"][0].startswith("2026-11-19 08:05:00,000 ERROR")
    assert len(service.search_logs(text="error")["lines"]) == 3  # with its traceback
    assert service.search_logs(since="2026-11-19 08:30")["lines"] == [found["lines"][-1]]
    assert service.search_logs(until="2026-11-19 08:01")["lines"] == [found["lines"][0]]
    assert service.search_logs(last=1)["lines"] == [found["lines"][-1]]
    assert service.search_logs(plan_id="plan-2")["lines"] == found["lines"]
    with pytest.raises(NotFoundError):
        service.search_logs(plan_id="plan-1")  # another owner's plan
    with pytest.raises(ValidationError):
        service.search_logs(since="yesterday")
    assert harness_without_logs(tmp_path).search_logs() == {"log_dir": None, "lines": []}


def harness_without_logs(tmp_path):
    (tmp_path / "other").mkdir()
    return Harness(tmp_path / "other").service


def test_plan_history_lists_every_attempt_and_plan_command(tmp_path):
    harness = Harness(tmp_path)
    plan_id = harness.create()
    harness.reconcile_until_decision(plan_id)
    harness.service.post_command("k1", plan_id, {"kind": "stop", "text": "wrong data"})

    history = harness.service.plan_history(plan_id)

    assert [attempt["attempt"] for attempt in history["attempts"]] == [1]
    assert history["attempts"][0]["stages"][0]["stage"] == "data"
    (command,) = history["commands"]
    assert (command["kind"], command["text"], command["handled_at"]) == ("stop", "wrong data", None)


def test_status_shows_the_cv_methods_each_attempts_data_gear_runs_with(harness):
    plan_id = harness.create()
    assert harness.service.status(plan_id)["attempts"][0]["methods"] == {}  # no Data Gear Job yet
    service = harness.service
    (stage,) = service._store.stages(plan_id)
    step = service._store.steps(stage)[0]
    methods = {"gap_analysis": {"name": "astra_attribute", "params": {}}, "mining": {"name": "knn_embedding"}}
    service._store.update_step(replace(step, job={"request": {"data_gear": {"methods": methods}}}))

    # Astra asks a VLM: the CV defaults' own here (no gateway endpoint), the request's when it names one;
    # the user sees the endpoint it is asked at too.
    shipped = service._ports.context.defaults["methods"]["gap_analysis"]["astra_attribute"]
    vlm = {"model": shipped["model"], "base_url": shipped["base_url"]}
    assert service.status(plan_id)["attempts"][0]["methods"] == {
        "gap_analysis": {**methods["gap_analysis"], "vlm": {**vlm, "source": "default"}},
        "mining": methods["mining"],
    }
    methods["gap_analysis"]["params"] = {"model": "user-vlm"}
    service._store.update_step(replace(step, job={"request": {"data_gear": {"methods": methods}}}))
    shown = service.status(plan_id)["attempts"][0]["methods"]["gap_analysis"]
    assert shown["vlm"] == {"model": "user-vlm", "base_url": shipped["base_url"], "source": "request"}


def plan_record(harness, plan_id):
    """The plan's record, ``<workspace>/<plan>/plan.json``."""
    return json.loads((harness.root / "work" / plan_id / "plan.json").read_text())


def test_a_created_and_a_replanned_plan_are_kept_with_how_they_came_to_be(harness):
    plan_id = harness.create()
    replaced = harness.service.replan("replan-1", plan_id, {"budget": {"gpu_hours": 5}}, "more GPU")

    created, replan = plan_record(harness, plan_id), plan_record(harness, replaced["plan_id"])
    assert (created["origin"], created["approved"]) == ("created", None)
    assert created["plan"] == harness.service._store.plan(plan_id).spec
    assert replan["origin"] == "replan"
    assert (replan["plan"]["parent_plan_id"], replan["plan"]["budget"]["gpu_hours"]) == (plan_id, 5)


def test_a_plan_keeps_the_user_prompts_since_the_conversations_plan_before_it(harness):
    service = harness.service
    first = [
        {"message_id": "m1", "text": "Improve my detector to mAP 0.6"},
        {"message_id": "m2", "text": "yes"},
    ]
    service.propose_plan("propose-1", task())
    approved = service.approve_plan("approve-1", first)
    harness.clock.now += 1
    later = [*first, {"message_id": "m3", "text": "Now train only"}, {"message_id": "m4", "text": "ok"}]
    service.propose_plan("propose-2", task())
    second = service.approve_plan("approve-2", later)
    replaced = service.replan("replan-1", second["plan_id"], {"budget": {"gpu_hours": 5}}, "more GPU")
    harness.clock.now += 1
    again = {"message_id": "m5", "text": "again"}
    third = service.create_plan("create-1", task(), user_prompts=[*later, again])

    assert plan_record(harness, approved["plan_id"])["user_prompts"] == first
    assert plan_record(harness, second["plan_id"])["user_prompts"] == later[2:]
    assert plan_record(harness, replaced["plan_id"])["user_prompts"] == []  # no user turn made it
    # The replan keeps none, so the prompts start after the plan before it that keeps some.
    assert plan_record(harness, third["plan_id"])["user_prompts"] == [again]


def request_trace(harness, plan_id):
    """The plan's request trace, ``<workspace>/<plan>/delivery/request_trace.json``."""
    return json.loads((harness.root / "work" / plan_id / "delivery" / "request_trace.json").read_text())


def test_an_approved_plan_is_traced_to_the_requests_and_the_intent_it_came_from(harness):
    service = harness.service
    asked = {"message_id": "request:aaa", "text": "Improve my segmenter to mIoU 0.9"}
    shown = {"message_id": "request:bbb", "text": "use the int8 deployment"}
    approved = {"message_id": "request:ccc", "text": "yes"}
    intent = "Goal: improve the segmenter\nKPI: miou 0.9"
    partial = task()
    service.propose_plan("propose-1", partial, None, {"request": shown, "intent": intent})

    created = service.approve_plan("approve-1", [asked, shown, approved])

    plan_id = created["plan_id"]
    ids = {
        "requests": ["request:aaa", "request:bbb", "request:ccc"],
        "proposed_in": "request:bbb",
        "approved_in": "request:ccc",
        "file": "delivery/request_trace.json",
    }
    folder = harness.root / "work" / plan_id
    assert created["request_trace"] == {**ids, "file": str(folder / "delivery" / "request_trace.json")}
    spec = service._store.plan(plan_id).spec
    assert spec["trace"] == ids and service.status(plan_id)["request_trace"] == ids
    trace = request_trace(harness, plan_id)
    assert (trace["origin"], trace["trace"], trace["task"]) == ("approved", ids, spec["source_task"])
    assert trace["task_digest"] == spec["task_digest"]
    assert [request["message_id"] for request in trace["requests"]] == ids["requests"]
    assert trace["requests"][0] == {"message_id": "request:aaa", "request_id": "aaa", "text": asked["text"]}
    proposing = {"message_id": "request:bbb", "request_id": "bbb", "text": shown["text"]}
    assert trace["proposal"]["request"] == proposing
    assert (trace["proposal"]["intent"], trace["proposal"]["task_as_written"]) == (intent, partial)
    assert trace["approval"] == {
        "approved_at": trace["created_at"],
        "request": {"message_id": "request:ccc", "request_id": "ccc", "text": "yes"},
    }
    assert trace["replan"] is None
    assert plan_record(harness, plan_id)["request_trace"] == trace
    # later revisions keep the trace
    harness.service.start("start-1", plan_id, EXECUTOR)
    _propose(harness, plan_id, harness.reconcile_until_decision(plan_id), idempotency_key="revise-1")
    assert service._store.plan(plan_id).revision == 2 and service._store.plan(plan_id).spec["trace"] == ids


def test_a_plan_proposed_and_approved_outside_a_chat_turn_is_traced_without_requests(harness):
    service = harness.service
    service.propose_plan("propose-1", task())

    created = service.approve_plan("approve-1")

    trace = request_trace(harness, created["plan_id"])
    assert trace["trace"] == {"requests": [], "file": "delivery/request_trace.json"}
    assert (trace["proposal"]["request"], trace["proposal"]["intent"]) == (None, None)
    assert trace["approval"]["request"] is None


def test_a_proposal_or_plan_command_with_a_malformed_origin_is_refused(harness):
    plan_id = harness.create()
    malformed = {"request": {"text": "no message id"}}

    with pytest.raises(ValidationError) as proposed:
        harness.service.propose_plan("propose-1", task(), None, malformed)
    with pytest.raises(ValidationError) as posted:
        harness.service.post_command("command-1", plan_id, {"kind": "stop", "text": "t"}, malformed)

    assert proposed.value.code == posted.value.code == "invalid_arguments"
    assert harness.service.proposal() == {"proposal": None}


def test_a_replanned_plan_is_traced_to_the_change_commands_and_their_requests(harness):
    service = harness.service
    plan_id = harness.create()
    asked = {"message_id": "request:ddd", "text": "give it 5 GPU hours"}
    change = service.post_command(
        "command-1", plan_id, {"kind": "change", "text": "5 GPU hours"}, {"request": asked}
    )
    service.post_command("command-2", plan_id, {"kind": "stop", "text": "not a change"})

    replaced = service.replan("replan-1", plan_id, {"budget": {"gpu_hours": 5}}, "more GPU")

    ids = {
        "requests": ["request:ddd"],
        "commands": [change["command_id"]],
        "file": "delivery/request_trace.json",
    }
    trace = request_trace(harness, replaced["plan_id"])
    assert (trace["origin"], trace["trace"]) == ("replan", ids)
    assert (trace["proposal"], trace["approval"]) == (None, None)
    assert trace["replan"] == {
        "parent_plan_id": plan_id,
        "reason": "more GPU",
        "commands": [
            {
                "command_id": change["command_id"],
                "kind": "change",
                "text": "5 GPU hours",
                "posted_at": trace["replan"]["commands"][0]["posted_at"],
                "request": {"message_id": "request:ddd", "request_id": "ddd", "text": asked["text"]},
            }
        ],
    }


def test_a_default_maximum_runtime_bounds_a_plan_but_not_its_expected_run_time(harness):
    service = harness.service
    default = service.create_plan("create-1", task())["plan_id"]  # 100 hours: planner.budget's
    given = service.create_plan("create-2", task(budget={"gpu_hours": 10, "wall_clock_s": 7200}))["plan_id"]

    expected = {entry["plan_id"]: entry["expected_seconds"] for entry in service.queue()["queued"]}

    assert expected == {default: None, given: 7200}  # no plan ran to its end yet: no typical time
    assert service._store.plan(default).spec["budget"]["wall_clock_s"] == 360000
    assert service._store.plan(default).deadline is None  # counted from the start


@pytest.mark.parametrize("change, source", [({"budget": {"gpu_hours": 5}}, "default"),
                                            ({"budget": {"wall_clock_s": 7200}}, "request")])
def test_a_replan_keeps_a_default_maximum_runtime_a_default(harness, change, source):
    plan_id = harness.create()

    replaced = harness.service.replan("replan-1", plan_id, change, "the user changed it")

    spec = harness.service._store.plan(replaced["plan_id"]).spec
    assert spec["execution_constraints"]["runtime"]["source"] == source
    assert spec["budget"]["wall_clock_s"] == (360000 if source == "default" else 7200)


@pytest.mark.parametrize(
    "data, source",
    [
        ({role: f"s3://data/{role}" for role in ("proxy", "mining_pool", "benchmark")}, "user_provided"),
        ({role: f"s3://data/{role}" for role in ("proxy", "mining_pool")}, "none"),
    ],
)
def test_a_plan_records_where_its_benchmark_comes_from(harness, data, source):
    """QAA-192 (US-068 AC11): a benchmark the request gave is used as given and labelled user-provided in
    the plan; KHAI never splits a dataset into one; a request without a benchmark has none."""
    plan_id = harness.service.create_plan("create-1", task(data=data))["plan_id"]

    spec = harness.service._store.plan(plan_id).spec
    assert spec["execution_constraints"]["benchmark"] == {"source": source, "split": "none"}


def test_a_plan_whose_record_cannot_be_written_is_not_created(harness):
    service = harness.service
    service.propose_plan("propose-1", task())
    blocked = harness.root / "work" / "plan-1"  # the next plan's folder cannot be made
    blocked.parent.mkdir(parents=True, exist_ok=True)
    blocked.write_text("not a folder")

    with pytest.raises(OSError):
        service.approve_plan("approve-1")

    assert service.status()["plans"] == []
    assert service.proposal()["proposal"] is not None  # still waiting: the approval can be retried
    blocked.unlink()
    approved = service.approve_plan("approve-1")
    assert plan_record(harness, approved["plan_id"])["origin"] == "approved"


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
        f"The plan supervisor handled the user's command to change plan {plan_id}. Its report:\n\nreplanned",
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
    baseline = next(event for event in events if event.event_name == "deft.baseline_metric")
    assert baseline.plan_id == plan_id and baseline.measurements["value"] == 0.80
    states = [event for event in events if event.event_name == "deft.step_state"]
    assert states and all(event.plan_id == plan_id and event.job_id for event in states)
    assert any(event.outcome == "submitting" for event in states)
    assert any(event.outcome == "succeeded" for event in states)
    assert all("checkpoint" not in event.measurements for event in events)


def test_active_session_usage_is_monotonic_and_stops_the_plan_before_another_job(tmp_path):
    class ActiveUsage(ScriptedExecution):
        used = 0.0
        cancelled = []

        def status(self, job_id):
            status = super().status(job_id)
            if status is None:
                return None
            return JobStatus(status.state, status.error, self.used)

        def cancel(self, job_id):
            self.cancelled.append(job_id)
            super().cancel(job_id)

    harness = Harness(tmp_path, scenario(polls_to_finish=100))
    backend = ActiveUsage(harness.script, TASK_PROFILES)
    harness.reopen(backend)
    plan_id = harness.create(task(budget={"gpu_hours": 1.0}))
    harness.service.reconcile()
    backend.used = 1800.0
    harness.service.reconcile()
    assert harness.service.status(plan_id)["budget"]["gpu_hours_used"] == 0.5
    backend.used = 0.0  # a stale observation cannot buy the allowance back
    harness.service.reconcile()
    assert harness.service.status(plan_id)["budget"]["gpu_hours_used"] == 0.5
    backend.used = 3601.0
    harness.service.reconcile()
    assert backend.cancelled
    status = harness.reconcile_until_decision(plan_id)
    assert status["reason"] == PLAN_GPU_REASON
    assert status["budget"]["gpu_hours_used"] == 3601.0 / 3600


def test_new_session_receives_plan_and_teacher_remainder_without_changing_approval(harness):
    plan_id = harness.create()
    store = harness.service._store
    plan = store.plan(plan_id)
    stage = store.stages(plan_id)[-1]
    attempt = store.attempts(plan_id)[-1]
    step = store.steps(stage)[0]
    with store.transaction():
        store.update_step(replace(step, gpu_seconds=3600.0))
    inputs = harness.service._inputs(plan, stage)
    assert inputs.gears["budget"]["gpu_hours"] == min(plan.gpu_seconds, attempt.gpu_seconds) / 3600 - 1
    assert store.attempts(plan_id)[-1].gears["budget"] == attempt.gears["budget"]


def test_the_queue_gives_each_plan_its_expected_run_time(harness):
    """For the queue's wait estimates: a queued plan is expected to run the median time of the plans that
    ran to their end, capped by its wall-clock budget; an executing plan, what is left of that time."""

    def queued(value, key):
        return harness.service.create_plan(key, value, harness.service.draft_task(value)["digest"])["plan_id"]

    def expected():
        return {plan["plan_id"]: plan["expected_seconds"] for plan in harness.service.queue()["queued"]}

    limited = queued(task(budget={"gpu_hours": 10, "wall_clock_s": 3600}), "create-limited")
    open_ended = queued(task(budget={"gpu_hours": 9}), "create-open")
    # Before any plan ran to its end, only a wall-clock budget says how long a plan runs.
    assert expected() == {limited: 3600, open_ended: None}

    finished = queued(task(budget={"gpu_hours": 8}), "create-finished")
    harness.service.start("start-finished", finished, EXECUTOR)
    harness.clock.now += 7200
    _finish(harness, finished, harness.reconcile_until_decision(finished), kind="exhausted")
    assert harness.service.status(finished)["status"] == "exhausted"
    # It ran 7200 s: the typical run time, capped by a wall-clock budget.
    assert expected() == {limited: 3600, open_ended: 7200}

    harness.service.start("start-open", open_ended, EXECUTOR)
    harness.clock.now += 1200
    (executing,) = [plan for plan in harness.service.queue()["executing"] if plan["plan_id"] == open_ended]
    assert executing["remaining_seconds"] == 6000
    harness.clock.now += 7200  # past the typical run time, with no wall-clock budget: not known
    (executing,) = [plan for plan in harness.service.queue()["executing"] if plan["plan_id"] == open_ended]
    assert executing["remaining_seconds"] is None


class _SteppingExecution(ScriptedExecution):
    """A scripted backend whose running Job reports the run's progress the test sets (``shown``)."""

    shown: dict = {}

    def progress(self, job_id):
        return dict(self.shown) if self.shown else None

    def evidence(self, job_id):
        return None


def _progress(attempt):
    steps = [
        {"step": "prepare", "status": "completed", "attempt": 1},
        {"step": "i1_train", "status": "running", "attempt": attempt},
        {"step": "i1_mine", "status": "pending", "attempt": 1},
    ]
    return {"state": "running", "run": "running", "steps_done": 1, "steps_total": 3, "steps": steps,
            "round": 1, "running": ["i1_train"], "next": "i1_mine"}  # fmt: skip


def test_the_plan_view_and_running_record_show_each_step_with_its_status_and_attempt(tmp_path):
    """Step 1 completed while step 2 runs is seen in the plan view and the running record; a step run
    again (its Job was lost with a restarted worker) rewrites the record though no step finished."""
    harness = Harness(tmp_path, scenario(polls_to_finish=50))
    execution = _SteppingExecution(harness.script, TASK_PROFILES)
    harness.reopen(execution)
    plan_id = harness.create()
    record_file = tmp_path / "work" / plan_id / "delivery" / "report.json"
    execution.shown = _progress(1)
    harness.service.reconcile()

    active = harness.service.status(plan_id)["active"]
    assert active["steps"][0] == {"step": "baseline", "status": "submitted"}  # the plan steps, unchanged
    assert active["progress"]["steps"] == _progress(1)["steps"]
    assert json.loads(record_file.read_text())["progress"]["steps"] == _progress(1)["steps"]

    execution.shown = _progress(2)  # the same step again, as a new attempt: no step finished
    harness.service.reconcile()

    record = json.loads(record_file.read_text())
    assert record["progress"]["steps"][1] == {"step": "i1_train", "status": "running", "attempt": 2}
    report = (record_file.parent / "report.md").read_text()
    assert "- **Steps:** prepare completed, i1_train running (attempt 2), 1 pending" in report


# --- the final benchmark: scored once, after the final checkpoint is chosen

GPU_HOURS_PER_JOB = GPU_SECONDS_PER_JOB / 3600
BENCHMARK = {"winner": 0.91, "baseline": 0.80, "of": 120}


def _scoring_harness(tmp_path, benchmark=None, **changes):
    """A harness whose teacher meets every target, with a scripted benchmark (its jobs kept in a state
    file, as across a restart)."""
    script = scenario(benchmark=benchmark or BENCHMARK, **changes)
    script["models"][MODEL_A]["evaluate"] = {"metrics": {"miou": 0.95}}
    harness = Harness(tmp_path, script)
    scorer = ScriptedBenchmark(script, tmp_path / "benchmark.json")
    harness.reopen(harness.execution, benchmark=scorer)
    return harness, scorer


def _delivery(tmp_path, plan_id):
    folder = tmp_path / "work" / plan_id / "delivery"
    record = json.loads((folder / "report.json").read_text())
    card = json.loads((folder / "model_card.json").read_text())
    return record, card, (folder / "report.md").read_text()


def test_the_benchmark_scores_the_chosen_checkpoint_once_after_the_finish(tmp_path):
    harness, scorer = _scoring_harness(tmp_path)
    plan_id = harness.create()
    status = harness.reconcile_until_decision(plan_id)
    assert scorer.submitted == []  # nothing is scored while the plan supervisor still decides

    finished = _finish(harness, plan_id, status)

    assert (finished["status"], finished["scoring"]) == ("running", True)
    assert finished["candidate"]["stage"] == "data"
    scoring = harness.service.status(plan_id)
    # the plan runs while its benchmark stage runs, as with any running stage (US-086, QAA-214)
    assert (scoring["status"], scoring["next"]) == ("running", "wait")
    assert scoring["active"]["stage"] == "benchmark"
    stages = harness.service._store.stages(plan_id)
    assert [(stage.gear.value, stage.status.value) for stage in stages][-1] == ("benchmark", "running")
    record, _, _ = _delivery(tmp_path, plan_id)
    assert (record["header"]["record_state"], record["header"]["test_set"]) == ("running", TEST_SCORING)
    final = harness.reconcile_until_decision(plan_id)
    assert (final["status"], final["next"], final["reason"]) == ("candidate_found", "done", "done")
    assert scorer.submitted == [f"{plan_id}.1.benchmark.final_benchmark"]
    (job,) = [record["job"] for record in json.loads((tmp_path / "benchmark.json").read_text()).values()]
    assert job["data_gear"] == f"{plan_id}.1.data.baseline"  # the attempt's Data Gear stage, not a dataset
    assert "datasets" not in job["request"] and "s3://data/benchmark" not in json.dumps(job)
    request = job["request"]
    assert (request["metric"], request["candidate"]) == ("miou", {"attempt": 1, "stage": "data"})
    record, card, report = _delivery(tmp_path, plan_id)
    assert record["header"]["record_state"] == "final"
    assert record["final"]["test"] == {
        "status": "scored",
        "data_role": "test",
        "dataset": "benchmark",
        "metric": "miou",
        "winner": 0.91,
        "baseline": 0.80,
        "original": None,  # the checkpoint is no small copy of another one
        "change": pytest.approx(0.11),
        "of": 120,
        "checkpoint": {"attempt": 1, "stage": "data"},
        "gpu_hours": GPU_HOURS_PER_JOB,
        "times_used": None,  # only plans that run as workflows can build on each other
        "taken_from": [],
    }
    assert record["header"]["headline"]["end"] == 0.95  # the tuning-set KPI is not the test set's
    test_line = next(line for line in report.splitlines() if line.startswith("- **Test set:**"))
    assert "miou 0.910 on the held-out benchmark, 120 queries, independent of tuning" in test_line
    assert "baseline 0.800, change +0.110" in test_line
    assert card["test"] == {"test_set": record["header"]["test_set"], "score": record["final"]["test"]}


def test_the_plan_supervisor_never_sees_what_the_benchmark_measured(tmp_path):
    harness, _ = _scoring_harness(tmp_path, polls_to_finish=2)
    plan_id = harness.create()
    finished = _finish(harness, plan_id, harness.reconcile_until_decision(plan_id))
    assert "0.91" not in json.dumps(finished)
    harness.service.reconcile()  # the benchmark Job runs

    running = harness.service.status(plan_id)
    assert running["active"] == {
        "attempt": 1,
        "stage": "benchmark",
        "steps": [{"step": "final_benchmark", "status": "submitted"}],
    }
    harness.reconcile_until_decision(plan_id)
    for view in (
        harness.service.status(plan_id),
        harness.service.attempt_result(plan_id, 1),
        harness.service.diagnose(plan_id),
        harness.service.plan_history(plan_id),
    ):
        text = json.dumps(view)
        assert "benchmark" not in [stage.get("stage") for stage in view.get("stages", [])]
        assert "0.91" not in text and "final_benchmark" not in text
    assert [len(attempt["stages"]) for attempt in harness.service.status(plan_id)["attempts"]] == [1]
    (ended,) = [item for item in harness.service.queue()["to_report"] if item["event"] == "ended"]
    assert "Test set (the sealed benchmark, held out" in ended["text"] and "miou 0.910" in ended["text"]


def test_a_plan_given_no_benchmark_ends_at_its_finish_and_scores_nothing(tmp_path):
    harness, scorer = _scoring_harness(tmp_path)
    data = {role: f"s3://data/{role}" for role in ("proxy", "mining_pool")}
    plan_id = harness.create(task(data=data))

    finished = _finish(harness, plan_id, harness.reconcile_until_decision(plan_id))

    assert finished["status"] == "candidate_found" and scorer.submitted == []
    record, card, _ = _delivery(tmp_path, plan_id)
    assert (record["header"]["test_set"], record["final"]["test"]) == (TEST_NOT_GIVEN, None)
    assert card["test"] == {"test_set": TEST_NOT_GIVEN, "score": None}


def test_a_failed_benchmark_still_delivers_the_plan_as_decided(tmp_path):
    harness, scorer = _scoring_harness(tmp_path, benchmark={"error": "CUDA out of memory"})
    plan_id = harness.create()
    _finish(harness, plan_id, harness.reconcile_until_decision(plan_id))

    final = harness.reconcile_until_decision(plan_id)

    assert final["status"] == "candidate_found" and len(scorer.submitted) == 1
    record, card, report = _delivery(tmp_path, plan_id)
    assert record["header"]["test_set"] == "failed: CUDA out of memory"
    failed = {"status": "failed", "data_role": "test", "reason": "CUDA out of memory"}
    assert record["final"]["test"] == failed
    assert record["final"]["model"]["name"] == TEACHER_A and card["model"] == TEACHER_A
    assert "- **Test set:** failed: CUDA out of memory" in report


class _RefusedBenchmark(ScriptedBenchmark):
    """A benchmark backend that refuses the request itself (its Data Gear session record is gone)."""

    def submit(self, job_id, job):
        self.submits = getattr(self, "submits", 0) + 1
        raise NotFoundError("unknown_id", "No Data Gear session to score")


def test_a_benchmark_refused_for_its_request_ends_the_scoring_instead_of_sending_it_again(tmp_path):
    script = scenario(benchmark=BENCHMARK)
    script["models"][MODEL_A]["evaluate"] = {"metrics": {"miou": 0.95}}
    harness = Harness(tmp_path, script)
    scorer = _RefusedBenchmark(script, tmp_path / "benchmark.json")
    harness.reopen(harness.execution, benchmark=scorer)
    plan_id = harness.create()
    _finish(harness, plan_id, harness.reconcile_until_decision(plan_id))

    final = harness.reconcile_until_decision(plan_id)
    harness.service.reconcile()

    assert final["status"] == "candidate_found" and scorer.submits == 1
    record, card, _ = _delivery(tmp_path, plan_id)
    assert record["final"]["test"] == {
        "status": "failed", "data_role": "test", "reason": "No Data Gear session to score"
    }
    assert card["model"] == TEACHER_A


def test_a_restart_while_the_benchmark_scores_does_not_score_it_again(tmp_path):
    harness, scorer = _scoring_harness(tmp_path, polls_to_finish=3)
    plan_id = harness.create()
    _finish(harness, plan_id, harness.reconcile_until_decision(plan_id))
    harness.service.reconcile()
    assert scorer.submitted == [f"{plan_id}.1.benchmark.final_benchmark"]

    restarted = ScriptedBenchmark(harness.script, tmp_path / "benchmark.json")  # a new process
    harness.reopen(harness.execution, benchmark=restarted)
    final = harness.reconcile_until_decision(plan_id)

    assert final["status"] == "candidate_found"
    assert restarted.submitted == [] and len(json.loads((tmp_path / "benchmark.json").read_text())) == 1
    assert _delivery(tmp_path, plan_id)[0]["final"]["test"]["winner"] == 0.91


def test_a_plan_its_gpu_budget_stopped_starts_no_benchmark_and_says_why(tmp_path):
    harness, scorer = _scoring_harness(tmp_path)
    harness.script["models"][MODEL_A]["evaluate"] = {"metrics": {"miou": 0.85}}  # short of the target
    plan_id = harness.create(task(budget={"gpu_hours": 5 * GPU_HOURS_PER_JOB}))  # its 5 Jobs use it all
    status = harness.reconcile_until_decision(plan_id)
    assert status["reason"] == PLAN_GPU_REASON

    finished = _finish(harness, plan_id, status, kind="exhausted")
    harness.service.reconcile()

    assert finished["status"] == "exhausted" and scorer.submitted == []  # nothing starts past the budget
    assert "benchmark" not in [stage.gear.value for stage in harness.service._store.stages(plan_id)]
    record, card, _ = _delivery(tmp_path, plan_id)
    unscored = "not scored (the plan's GPU-hour budget ran out, and nothing runs after it)"
    assert record["header"]["test_set"] == unscored and record["final"]["test"] is None
    assert record["header"]["stop"]["case"] == "budget"
    assert card["test"]["score"] is None


def test_a_plan_its_wall_time_stopped_starts_no_benchmark(tmp_path):
    harness, scorer = _scoring_harness(tmp_path)
    harness.script["models"][MODEL_A]["evaluate"] = {"metrics": {"miou": 0.85}}  # short of the target
    plan_id = harness.create(task(budget={"gpu_hours": 10, "wall_clock_s": 3600}))
    status = harness.reconcile_until_decision(plan_id)
    harness.clock.now += 7200  # the wall time ran out before the plan supervisor finished the plan

    finished = _finish(harness, plan_id, status, kind="exhausted")

    assert finished["status"] == "exhausted" and scorer.submitted == []
    record, _, _ = _delivery(tmp_path, plan_id)
    wall = "not scored (the plan's wall-time budget ran out, and nothing runs after it)"
    assert record["header"]["test_set"] == wall


def test_a_stop_while_the_benchmark_scores_cancels_only_the_scoring(tmp_path):
    harness, scorer = _scoring_harness(tmp_path, polls_to_finish=3)
    plan_id = harness.create()
    _finish(harness, plan_id, harness.reconcile_until_decision(plan_id))
    harness.service.reconcile()

    assert harness.service.stop("stop-1", plan_id, "the user asked")["status"] == "stopping"
    final = harness.reconcile_until_decision(plan_id)

    assert final["status"] == "candidate_found" and scorer.cancelled == scorer.submitted
    record, _, _ = _delivery(tmp_path, plan_id)
    assert record["header"]["test_set"] == "failed: stopped before it was scored (the user asked)"


def test_the_benchmark_scores_once_whatever_the_wall_time_left(tmp_path):
    harness, scorer = _scoring_harness(tmp_path, polls_to_finish=2)
    plan_id = harness.create(task(budget={"gpu_hours": 10, "wall_clock_s": 3600}))
    _finish(harness, plan_id, harness.reconcile_until_decision(plan_id))
    harness.clock.now += 7200  # the plan's wall time is used up while it scores

    final = harness.reconcile_until_decision(plan_id)

    assert final["status"] == "candidate_found" and scorer.cancelled == []
    assert _delivery(tmp_path, plan_id)[0]["final"]["test"]["status"] == "scored"


def test_a_service_without_a_benchmark_scorer_says_so_and_ends_at_the_finish(tmp_path):
    harness = Harness(tmp_path)
    plan_id = harness.create()

    finished = _finish(harness, plan_id, harness.reconcile_until_decision(plan_id), kind="exhausted")

    assert finished["status"] == "exhausted"
    record, _, _ = _delivery(tmp_path, plan_id)
    assert record["header"]["test_set"] == "not scored (this KHAI service has no benchmark scorer configured)"


def test_a_judgment_cannot_name_the_benchmark_stage(tmp_path):
    harness, _ = _scoring_harness(tmp_path)
    plan_id = harness.create()
    status = harness.reconcile_until_decision(plan_id)
    decision = {"kind": "exhausted", "judgment": {**judgment(status), "stage": "benchmark"}, "reason": "x"}

    with pytest.raises(ValidationError):
        harness.service.finish("finish-1", plan_id, decision)
