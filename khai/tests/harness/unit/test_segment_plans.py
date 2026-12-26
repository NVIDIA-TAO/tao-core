# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plans that run the workflow segments their supervisor writes (``ServicePorts.segments``): the service
over a scripted segment port, which ends each segment as the test says."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from harness_support import GPU_SECONDS_PER_JOB, STUDENT, TEACHER_A, TEACHER_B, Harness, scenario, task

from khai.core.cv.container import JobState, JobStatus
from khai.core.errors import BudgetExceeded, ConflictError, NotFoundError, ValidationError
from khai.harness.cv.execution.fake import ScriptedExecution
from khai.harness.cv.loop.actions import ACTIONS
from khai.harness.cv.loop.records import LoopStatus
from khai.harness.cv.loop.service import (
    FIRST_SEGMENT,
    JOB_KILLED,
    PREFLIGHT_FAILED,
    RATE_LIMIT_RESUME_SECONDS,
    RATE_LIMITED,
    WORKER_STOPPED,
)
from khai.harness.cv.runner.report import iteration_records
from khai.harness.cv.targets import ACCURACY

BASELINE = {
    "segment": "baseline",
    "steps": [{"id": "eval", "op": "evaluate", "in": {"dataset": "role:proxy"}}],
}
ROUND_1 = {
    "segment": "round-1",
    "round": 1,
    "steps": [{"id": "eval", "op": "evaluate", "in": {"checkpoint": "@best", "dataset": "role:proxy"}}],
}


def cached(cache: Path, name: str) -> Path:
    """Where the runner's cache keeps the checkpoint the fake segment ``name`` kept: named by its sha256."""
    return cache / hashlib.sha256(name.encode()).hexdigest()


class ScriptedSegments:
    """The segment sessions as the service uses them: a segment runs for ``running_polls`` polls, then
    ends as ``ends[name]`` says (state, error code, GPU seconds); ``refuse`` are the problems every
    segment has."""

    def __init__(self, checkpoints: Path) -> None:
        self.checkpoints = checkpoints  # the runner's cache: each kept checkpoint, named by its sha256
        self.scores: dict[str, float] = {}  # the kept miou after each segment (default 0.85)
        self.jobs: dict[str, dict[str, Any]] = {}
        self.polls: dict[str, int] = {}
        self.ends: dict[str, tuple[JobState, str | None, float]] = {}
        self.refuse: list[str] = []
        self.running_polls = 1
        self.checked: list[dict[str, Any]] = []
        self.submitted: list[str] = []
        self.cancelled: list[str] = []
        self.closed: list[str] = []
        self.cleaned: list[tuple[list[str], list[str]]] = []
        self.nothing_kept: set[str] = set()  # the segments that failed before they kept a checkpoint
        self.kept_trained: list[bool] = []  # what each kept call was asked: the trained checkpoint or not
        self.runtime_changes: list[tuple[str, dict[str, Any]]] = []
        self.ledger: dict[str, Any] | None = None  # the root-cause ledger each round's gap analysis wrote

    def known(self, job_id: str) -> bool:
        return job_id in self.jobs

    def change_runtime_config(self, job_id: str, config: dict[str, Any]) -> None:
        self.runtime_changes.append((job_id, config))

    def problems(self, request: dict[str, Any]) -> list[str]:
        self.checked.append(request)
        return list(self.refuse)

    def submit(self, job_id: str, job: dict[str, Any]) -> None:
        self.submitted.append(job_id)
        self.jobs.setdefault(job_id, job)
        self.polls[job_id] = 0  # a resumed session runs again

    def status(self, job_id: str) -> JobStatus | None:
        if job_id not in self.jobs:
            return None
        self.polls[job_id] += 1
        state, code, gpu = self.ends.get(self.name(job_id), (JobState.SUCCEEDED, None, GPU_SECONDS_PER_JOB))
        if job_id in self.cancelled:
            return JobStatus(JobState.CANCELLED, gpu_seconds=gpu)
        if self.polls[job_id] <= self.running_polls:
            return JobStatus(JobState.RUNNING, gpu_seconds=gpu / 2)
        error = f"{code}: it failed" if code else None
        return JobStatus(state, error=error, gpu_seconds=gpu, error_code=code)

    def cancel(self, job_id: str) -> None:
        self.cancelled.append(job_id)

    def close(self, job_ids: list[str]) -> None:
        self.closed.extend(job_ids)

    def clean(self, job_ids: list[str], keep: list[str], limit: int | None = None) -> dict[str, int]:
        self.cleaned.append((list(job_ids), list(keep)))
        return {"objects": 1, "job_files": 2, "workspaces": 1, "bytes": 10}

    def digest(self, job_id: str) -> str:
        return f"{self.name(job_id)} ended · eval: miou 0.85 [{self.name(job_id)}.eval]"

    def kept(self, job_id: str, trained: bool = False) -> dict[str, Any] | None:
        self.kept_trained.append(trained)
        name = self.name(job_id)
        if name in self.nothing_kept:
            return None
        path = cached(self.checkpoints, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
        evaluation = {"metrics": {"miou": self.scores.get(name, 0.85)}}
        return {"checkpoint": {"uri": str(path)}, "evaluation": evaluation, "step": f"{name}.eval"}

    def made(self, job_id: str, kept: dict[str, Any]) -> dict[str, str]:
        """A gap report and, when the segment named a round, its training's resume file and the
        root-cause ledger (``ledger``, when a test gives one)."""
        name = self.name(job_id)
        folder = self.checkpoints / f"{name}-made"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "gap_report.json").write_text(json.dumps({"failures": [], "segment": name}))
        made = {"gap_report": (folder / "gap_report.json").as_uri()}
        if "round" in self.jobs[job_id]["segment"]:
            (folder / "resume.ckpt").write_bytes(b"resume " + name.encode())
            made["training/resume.ckpt"] = (folder / "resume.ckpt").as_uri()
            if self.ledger is not None:
                (folder / "ledger").write_text(json.dumps(self.ledger))
                made["root_cause_ledger"] = (folder / "ledger").as_uri()
        return made

    def rounds(self, job_id: str) -> list[dict[str, Any]]:
        """A round record for each segment up to ``job_id`` that names its ``round``, as
        ``runner.report.iteration_records`` makes it: from the kept miou to its own, three samples mined
        from two failed queries, three epochs and 0.1 GPU-hours."""
        names = [self.name(job) for job in self.jobs]
        names = names[: names.index(self.name(job_id)) + 1]
        rounds = [name for name, job in zip(names, self.jobs.values()) if "round" in job["segment"]]
        kept = self.scores.get("baseline", 0.85)
        results: dict[str, Any] = {"baseline": {"metrics": {"miou": kept}}}
        for number, name in enumerate(rounds, start=1):
            after = self.scores.get(name, 0.85)
            results.update(
                {
                    f"i{number}_gap": {"sample_count": 10, "failures": []},
                    f"i{number}_select": {"count": 3, "provenance": {"query_sample_ids": ["q1", "q2"]}},
                    f"i{number}_train_accumulate": {"count": 3 * number},
                    f"i{number}_train": {"provenance": {"epochs": 3}},
                    f"i{number}_evaluate": {"metrics": {"miou": after}},
                    f"i{number}_best": {"accepted": after > kept, "evaluation": {"metrics": {"miou": after}}},
                }
            )
            kept = max(kept, after)
        hours = {f"i{number}_train": 360.0 for number in range(1, len(rounds) + 1)}
        return iteration_records(results, lambda reference: None, (), hours, hours)

    def progress(self, job_id: str) -> dict[str, Any]:
        return {"steps_done": self.polls.get(job_id, 0), "steps": 1}

    def step_result(self, job_id: str, step: str) -> dict[str, Any]:
        return {"job_id": job_id, "step": step, "metrics": {"miou": 0.85}}

    def step_logs(self, job_id: str, step: str) -> list[dict[str, Any]]:
        return [{"job_id": job_id, "step": step, "log": "done"}]

    def name(self, job_id: str) -> str:
        return self.jobs[job_id]["segment"]["segment"]


def _segment_plan(tmp_path, value):
    harness = Harness(tmp_path)
    segments = ScriptedSegments(tmp_path / "checkpoints")
    harness.reopen(ScriptedExecution(harness.script, {}), segments=segments)
    return harness, segments, harness.create(value)


@pytest.fixture
def run(tmp_path):
    return _segment_plan(tmp_path, task(budget={"gpu_hours": 1}))


def _until_waiting(harness, plan_id):
    for _ in range(5):
        harness.service.reconcile()
        status = harness.service.status(plan_id)
        if status["status"] != LoopStatus.RUNNING.value:
            return status
    raise AssertionError("the segment never ended")


def test_an_attempt_waits_for_its_supervisor_then_runs_its_segments_one_after_another(run):
    harness, segments, plan_id = run
    status = harness.service.status(plan_id)
    assert status["status"] == "awaiting_decision" and status["next"] == "decide"
    assert status["reason"] == FIRST_SEGMENT.format(attempt=1)
    assert status["segments"] == []

    started = harness.service.run_segment("seg-1", plan_id, BASELINE)
    assert started == {"plan_id": plan_id, "status": "running", "attempt": 1, "segment": "baseline"}
    assert harness.service.run_segment("seg-1", plan_id, BASELINE) == started  # a repeat is answered again
    request = segments.checked[-1]
    assert request["after"] == [] and request["segment"] == BASELINE
    assert request["workflow"] == harness.service._store.plan(plan_id).spec["source_task"]["workflow"]
    assert request["budget"] == {"gpu_hours": 1.0} and "evaluate" in request["ops"]

    harness.service.reconcile()
    running = harness.service.segment_status(plan_id)
    assert running["active"]["segment"] == "baseline" and running["active"]["progress"]["steps_done"] == 1
    with pytest.raises(ConflictError) as busy:
        harness.service.run_segment("seg-2", plan_id, ROUND_1)
    assert busy.value.code == "plan_not_waiting"

    waiting = _until_waiting(harness, plan_id)
    assert waiting["status"] == "awaiting_decision"
    assert waiting["reason"].startswith("baseline ended · eval: miou 0.85 [baseline.eval]")
    assert "GPU: 0.17 of 1.00 h used by attempt 1" in waiting["reason"]
    assert waiting["segments"] == [
        {
            "segment": "baseline",
            "attempt": 1,
            "status": "succeeded",
            "attempt_gpu_hours": 0.167,
            "digest": "baseline ended · eval: miou 0.85 [baseline.eval]",
        }
    ]
    assert segments.closed == []  # its containers stay open for the next segment

    harness.service.run_segment("seg-2", plan_id, ROUND_1)
    assert segments.checked[-1]["after"] == ["baseline"]
    _until_waiting(harness, plan_id)
    assert harness.service.step_result(plan_id, "round-1.eval")["result"]["metrics"] == {"miou": 0.85}
    assert harness.service.step_logs(plan_id, "baseline.eval")["jobs"][0]["log"] == "done"
    with pytest.raises(NotFoundError):
        harness.service.step_result(plan_id, "round-2.eval")
    assert segments.submitted == [f"{plan_id}.1.baseline", f"{plan_id}.1.round-1"]


def test_a_segment_with_problems_is_refused_with_every_one_and_nothing_runs(run):
    harness, segments, plan_id = run
    segments.refuse = ["step eval: no op 'fly'", "round 9 is past the plan's 1 rounds"]
    assert harness.service.validate_segment(plan_id, BASELINE)["problems"] == segments.refuse
    with pytest.raises(ValidationError) as refused:
        harness.service.run_segment("seg-1", plan_id, BASELINE)
    assert refused.value.code == "segment_refused"
    assert list(refused.value.detail["problems"]) == segments.refuse
    assert harness.service.validate_segment(plan_id, ["not", "an", "object"])["problems"] == [
        "a segment is a JSON object: {segment, round?, steps}"
    ]
    assert harness.service.status(plan_id)["status"] == "awaiting_decision" and segments.submitted == []


def test_a_segment_past_the_attempts_gpu_allowance_is_cancelled_and_the_next_is_refused(run):
    harness, segments, plan_id = run
    segments.ends["baseline"] = (JobState.SUCCEEDED, None, 2 * 3600.0)  # half of it once running: 1 h
    harness.service.run_segment("seg-1", plan_id, BASELINE)
    harness.service.reconcile()
    assert segments.cancelled == [f"{plan_id}.1.baseline"]
    waiting = _until_waiting(harness, plan_id)
    assert waiting["segments"][0]["status"] == "cancelled"
    with pytest.raises(BudgetExceeded) as spent:
        harness.service.run_segment("seg-2", plan_id, ROUND_1)
    assert spent.value.code == "budget_exhausted"


def test_a_rate_limited_segment_fails_the_plan_and_resuming_runs_it_again(run):
    harness, segments, plan_id = run
    segments.ends["baseline"] = (JobState.FAILED, RATE_LIMITED, 60.0)
    harness.service.run_segment("seg-1", plan_id, BASELINE)
    failed = _until_waiting(harness, plan_id)
    assert failed["status"] == "failed" and failed["reason"].startswith("baseline ended")
    plan = harness.service._store.plan(plan_id)
    assert plan.auto_resume_at == harness.clock.now + RATE_LIMIT_RESUME_SECONDS

    segments.ends.pop("baseline")
    with pytest.raises(ValidationError):
        harness.service.resume_plan("resume-0", plan_id, runtime_config={"batch_size": 2})
    resumed = harness.service.resume_plan("resume-1", plan_id)
    assert resumed["status"] == "running" and resumed["segment"] == "baseline"
    assert _until_waiting(harness, plan_id)["status"] == "awaiting_decision"
    assert segments.submitted == [f"{plan_id}.1.baseline"] * 2


def test_a_killed_segment_resumes_with_fewer_workers_and_the_attempts_later_segments_keep_them(
    run, monkeypatch
):
    """On Dec 13 a segment plan's mine step was killed for memory and its resume could not lower
    ``inference.num_workers``: a segment plan resumes with its teacher's ``runtime_config``, which its
    session gets for the steps still to run, and the attempt's later segments keep."""
    harness, segments, plan_id = run
    model = harness.service._attempt(plan_id, 1).model_id
    manifest = harness.service._context.host(model).binding.spec.manifest
    monkeypatch.setitem(manifest, "runtime_config", ["inference.num_workers"])
    segments.ends["baseline"] = (JobState.FAILED, JOB_KILLED, 60.0)
    harness.service.run_segment("seg-1", plan_id, BASELINE)
    assert _until_waiting(harness, plan_id)["status"] == "failed"
    segments.ends.pop("baseline")

    with pytest.raises(ValidationError) as refused:  # a setting that can change results does not change
        harness.service.resume_plan("resume-0", plan_id, runtime_config={"train": {"lr": 0.1}})
    assert (refused.value.code, segments.runtime_changes) == ("not_runtime_config", [])

    workers = {"inference": {"num_workers": 2}}
    assert harness.service.resume_plan("resume-1", plan_id, runtime_config=workers)["status"] == "running"
    assert segments.runtime_changes == [(f"{plan_id}.1.baseline", workers)]
    assert harness.service.status(plan_id)["reason"].endswith(", with inference.num_workers 2")
    assert _until_waiting(harness, plan_id)["status"] == "awaiting_decision"

    harness.service.run_segment("seg-2", plan_id, ROUND_1)
    assert segments.checked[-1]["config"]["inference"] == {"num_workers": 2}


@pytest.mark.parametrize(
    ("code", "starts"),
    [
        (RATE_LIMITED, "has failed for now: the VLM endpoint of its gap analysis"),
        (WORKER_STOPPED, "has failed for now: its worker stopped its Jobs"),
        (JOB_KILLED, "has failed: the host of its worker killed one of its Jobs"),
        (PREFLIGHT_FAILED, "has failed: its worker did not pass the preflight check"),
    ],
)
def test_a_failed_segment_is_reported_by_its_error_code(run, code, starts):
    harness, segments, plan_id = run
    segments.ends["baseline"] = (JobState.FAILED, code, 60.0)
    harness.service.run_segment("seg-1", plan_id, BASELINE)
    assert _until_waiting(harness, plan_id)["status"] == "failed"
    (ended,) = [item for item in harness.service.queue()["to_report"] if item["event"] == "ended"]
    assert ended["text"].startswith(f"Plan {plan_id} {starts}")
    assert ended["raw_error"].startswith("baseline ended")
    if code in (RATE_LIMITED, WORKER_STOPPED):  # it resumes by itself, and says when
        assert "automatic resume 1 of 3" in ended["text"]


def test_a_failed_plan_keeps_what_it_made_when_it_is_stopped(run):
    """A stopped plan keeps the partial artifacts of its completed Jobs (US-064, QAA-169): its containers
    close; only a finished plan or a failed one a replan replaced is cleaned."""
    harness, segments, plan_id = run
    segments.ends["baseline"] = (JobState.FAILED, RATE_LIMITED, 60.0)
    harness.service.run_segment("seg-1", plan_id, BASELINE)
    assert _until_waiting(harness, plan_id)["status"] == "failed"
    assert segments.cleaned == []  # its resume reuses what its segments made
    harness.service.stop("stop-1", plan_id, "the user stopped it")
    harness.service.reconcile()
    assert harness.service.status(plan_id)["status"] == "stopped"
    assert segments.closed == [f"{plan_id}.1.baseline"] and segments.cleaned == []


def test_a_replaced_failed_plan_is_cleaned(run):
    harness, segments, plan_id = run
    segments.ends["baseline"] = (JobState.FAILED, RATE_LIMITED, 60.0)
    harness.service.run_segment("seg-1", plan_id, BASELINE)
    assert _until_waiting(harness, plan_id)["status"] == "failed"
    store = harness.service._store
    with store.transaction():  # its automatic resumes ran out: it no longer waits for one
        store.update_plan(replace(store.plan(plan_id), auto_resume_at=None))
    replaced = harness.service.replan("replan-1", plan_id, {"budget": {"gpu_hours": 2}}, "more GPU")
    assert replaced["parent_status"] == "failed"
    assert [job_ids for job_ids, _ in segments.cleaned] == [[f"{plan_id}.1.baseline"]]


def test_cancelling_a_segment_and_stopping_the_plan_close_its_containers(run):
    harness, segments, plan_id = run
    with pytest.raises(ConflictError):
        harness.service.cancel_segment("cancel-0", plan_id)
    harness.service.run_segment("seg-1", plan_id, BASELINE)
    harness.service.reconcile()
    assert harness.service.cancel_segment("cancel-1", plan_id)["status"] == "cancelling"
    assert _until_waiting(harness, plan_id)["segments"][0]["status"] == "cancelled"

    harness.service.stop("stop-1", plan_id, "the user stopped it")
    assert harness.service.status(plan_id)["status"] == "stopping"
    harness.service.reconcile()
    assert harness.service.status(plan_id)["status"] == "stopped"
    assert segments.closed == [f"{plan_id}.1.baseline"]


def test_stopping_a_running_segment_cancels_it_then_stops_the_plan_and_keeps_what_it_made(run):
    harness, segments, plan_id = run
    segments.running_polls = 3
    harness.service.run_segment("seg-1", plan_id, BASELINE)
    harness.service.reconcile()
    harness.service.stop("stop-1", plan_id, "the user stopped it")
    harness.service.reconcile()
    assert segments.cancelled == [f"{plan_id}.1.baseline"]
    assert _until_waiting(harness, plan_id)["status"] == "stopping"  # the segment ended cancelled
    assert segments.closed == []
    harness.service.reconcile()  # then its containers close; what it made stays (US-064)
    assert harness.service.status(plan_id)["status"] == "stopped"
    assert segments.closed == [f"{plan_id}.1.baseline"]
    assert segments.cleaned == []


def test_a_segments_request_carries_the_plans_gpu_count_and_that_its_budget_counts_gpus(tmp_path):
    """The plan's GPU-hours are GPUs x hours, as approved: its segments' Jobs get its GPUs, and are charged
    for each of them, as its gear stages are."""
    harness, segments, plan_id = _segment_plan(tmp_path, task(gpu_count=2, budget={"gpu_hours": 1}))
    harness.service.run_segment("seg-1", plan_id, BASELINE)

    request = segments.checked[-1]
    assert (request["gpu_count"], request["budget_counts_gpus"]) == (2, True)
    assert request["budget"] == {"gpu_hours": 1.0}
    assert harness.service._store.segments(plan_id)[0].job == request  # what its session is given


def test_a_plan_approved_before_its_budget_counted_gpus_runs_its_segments_on_wall_time(tmp_path):
    harness, segments, plan_id = _segment_plan(tmp_path, task(budget={"gpu_hours": 1}))
    store = harness.service._store
    plan = store.plan(plan_id)
    old = {**plan.spec, "execution_constraints": {"budget": {"multiplied_by_gpu_count": False}}}
    with store.transaction():
        store.update_plan(replace(plan, spec=old))
    attempt = store.attempts(plan_id)[-1]

    request = harness.service._segment_request(replace(plan, spec=old), attempt, BASELINE)

    assert "budget_counts_gpus" not in request and "gpu_count" not in request


def test_an_attempts_later_segments_count_gpus_as_its_first_one_did(tmp_path):
    """Its open containers have the first segment's GPUs and allowance: a plan whose first segment ran
    before segments counted GPUs goes on as it started."""
    harness, segments, plan_id = _segment_plan(tmp_path, task(gpu_count=2, budget={"gpu_hours": 1}))
    harness.service.run_segment("seg-1", plan_id, BASELINE)
    _until_waiting(harness, plan_id)
    store = harness.service._store
    first = store.segments(plan_id)[0]
    counted = ("gpu_count", "budget_counts_gpus")
    before = {key: value for key, value in first.job.items() if key not in counted}
    with store.transaction():
        store.update_segment(replace(first, job=before))

    harness.service.run_segment("seg-2", plan_id, ROUND_1)

    assert "budget_counts_gpus" not in segments.checked[-1] and "gpu_count" not in segments.checked[-1]


def test_a_site_whose_plans_run_gear_stages_has_no_segments(tmp_path):
    harness = Harness(tmp_path)
    plan_id = harness.create()
    with pytest.raises(ValidationError) as refused:
        harness.service.validate_segment(plan_id, BASELINE)
    assert refused.value.code == "segments_not_enabled"


def test_the_workflow_actions_call_the_service(run):
    harness, _, plan_id = run
    values = {"plan_id": plan_id, "segment": BASELINE, "idempotency_key": "seg-1"}
    assert ACTIONS["workflow-validate"].handler(harness.service, values)["problems"] == []
    assert ACTIONS["workflow-run"].handler(harness.service, values)["segment"] == "baseline"
    assert ACTIONS["workflow-status"].handler(harness.service, values)["status"] == "running"


def _judgment(attempt, kpi, latency=None):
    targets = {ACCURACY: {"value": kpi, "met": kpi >= 0.9}}
    if latency is not None:
        targets["latency"] = latency
    return {"attempt": attempt, "stage": "data", "targets": targets}


def test_each_segment_records_the_attempts_kept_checkpoint_and_finish_delivers_it(tmp_path):
    harness, segments, plan_id = _segment_plan(
        tmp_path, task(kpi={"objectives": [{"metric": "miou", "target": 0.8}]}, budget={"gpu_hours": 1})
    )
    harness.service.run_segment("seg-1", plan_id, BASELINE)
    waiting = _until_waiting(harness, plan_id)
    assert waiting["attempts"][0]["stages"][0]["values"] == {ACCURACY: 0.85}
    segments.scores["round-1"] = 0.88
    harness.service.run_segment("seg-2", plan_id, ROUND_1)
    assert _until_waiting(harness, plan_id)["attempts"][0]["stages"][0]["values"] == {ACCURACY: 0.88}

    wrong = {"attempt": 1, "stage": "data", "targets": {ACCURACY: {"value": 0.85, "met": True}}}
    with pytest.raises(ValidationError) as mismatch:
        harness.service.finish("finish-0", plan_id, {"kind": "exhausted", "judgment": wrong, "reason": "r"})
    assert mismatch.value.code == "judgment_mismatch"

    judgment = {"attempt": 1, "stage": "data", "targets": {ACCURACY: {"value": 0.88, "met": True}}}
    decision = {
        "kind": "candidate_found",
        "candidate": {"attempt": 1, "stage": "data"},
        "judgment": judgment,
        "reason": "accuracy met",
    }
    finished = harness.service.finish("finish-1", plan_id, decision)
    assert finished["status"] == "candidate_found"
    assert finished["candidate"]["checkpoint"] == str(cached(tmp_path / "checkpoints", "round-1"))
    assert Path(finished["delivery"]["model"]).read_bytes() == b"round-1"
    # the report starts from the baseline and shows the round that made the delivered model
    assert finished["delivery"]["kpi_change"]["baseline"] == 0.85
    assert finished["delivery"]["kpi_change"]["absolute_change"] == pytest.approx(0.03)
    record = json.loads(Path(finished["delivery"]["record"]).read_text())
    assert (record["header"]["headline"]["start"], record["header"]["headline"]["end"]) == (0.85, 0.88)
    assert record["header"]["headline"]["end_is"] == "r1"
    assert record["iterations"]["r1"]["tuning"] == [0.85, 0.88]
    assert (record["iterations"]["r1"]["added"], record["iterations"]["r1"]["kept"]) == (3, True)
    assert record["cost"]["gpu_hours_by_round"] == {"r1": 0.1}
    report = Path(finished["delivery"]["report"]).read_text()
    assert "0.850 → 0.880" in report and "\n| r1 |" in report
    # as the Data Gear delivered: the kept training's files and the last gap report
    delivery = Path(finished["delivery"]["directory"])
    assert (delivery / "training" / "resume.ckpt").read_bytes() == b"resume round-1"
    assert json.loads((delivery / "gap_report.json").read_text())["segment"] == "round-1"
    card = json.loads(Path(finished["delivery"]["model_card"]).read_text())
    assert card["files"] == {"gap_report": "gap_report.json", "training/resume.ckpt": "training/resume.ckpt"}
    assert segments.kept_trained == [False, False]  # a judged plan keeps its best, not its last training
    with pytest.raises(ConflictError) as ended:  # its step results were removed with the rest
        harness.service.step_result(plan_id, "round-1.train")
    assert ended.value.code == "loop_finished"
    # the ended plan's containers close and what its segments made is cleaned, the delivered checkpoint
    # too: the delivery folder holds its copy, with the sha256 the cache names it by
    assert segments.closed == [f"{plan_id}.1.baseline", f"{plan_id}.1.round-1"]  # wherever each ran
    assert card["sha256"] == cached(tmp_path / "checkpoints", "round-1").name
    assert segments.cleaned == [([f"{plan_id}.1.baseline", f"{plan_id}.1.round-1"], [])]



def test_a_segment_plan_given_a_benchmark_ends_at_its_finish_and_says_why_it_was_not_scored(tmp_path):
    """The final benchmark scores what a Data Gear session staged, which a plan run in segments has
    none of: its finish ends it, and its record says the test set was not scored and why."""
    from khai.harness.cv.execution.fake import ScriptedBenchmark

    harness = Harness(tmp_path)
    segments = ScriptedSegments(tmp_path / "checkpoints")
    scorer = ScriptedBenchmark(harness.script, tmp_path / "benchmark.json")
    harness.reopen(ScriptedExecution(harness.script, {}), segments=segments, benchmark=scorer)
    plan_id = harness.create(task(kpi={"objectives": [{"metric": "miou", "target": 0.8}]}))
    harness.service.run_segment("seg-1", plan_id, BASELINE)
    _until_waiting(harness, plan_id)
    judgment = {"attempt": 1, "stage": "data", "targets": {ACCURACY: {"value": 0.85, "met": True}}}
    candidate = {"attempt": 1, "stage": "data"}
    decision = {"kind": "candidate_found", "candidate": candidate, "judgment": judgment, "reason": "met"}

    finished = harness.service.finish("finish-1", plan_id, decision)

    assert (finished["status"], finished["scoring"]) == ("candidate_found", False)
    assert scorer.submitted == []
    record = json.loads(Path(finished["delivery"]["record"]).read_text())
    assert record["header"]["record_state"] == "final"
    assert record["final"]["test"] is None
    test_set = record["header"]["test_set"]
    assert test_set.startswith("not scored (") and "workflow segments" in test_set


LEDGER = {
    "schema_version": "khai.root-cause-ledger.v1",
    "latest_round": 1,
    "summary": {"found": 1},
    "rounds": [{"round": 1, "pool_used": 0.1}],
    "causes": {
        "RC-01": {
            "name": "shoe color=black",
            "status": "open",
            "attempts": [{"round": 1, "model_error_rate": 0.25}],
            "suggestion": {"action": "generate", "reason": "rare in the pool"},
        }
    },
}


@pytest.mark.parametrize("ledger", ["v1", "v2", "v1 without its latest round"])
def test_finish_delivers_the_last_root_cause_ledger_and_the_report_printed_from_it(tmp_path, ledger):
    harness, segments, plan_id = _segment_plan(
        tmp_path, task(kpi={"objectives": [{"metric": "miou", "target": 0.8}]}, budget={"gpu_hours": 1})
    )
    segments.ledger = {**LEDGER, "schema_version": f"khai.root-cause-ledger.{ledger[:2]}"}
    if ledger == "v1 without its latest round":
        del segments.ledger["latest_round"]
    harness.service.run_segment("seg-1", plan_id, BASELINE)
    _until_waiting(harness, plan_id)
    segments.scores["round-1"] = 0.88
    harness.service.run_segment("seg-2", plan_id, ROUND_1)
    _until_waiting(harness, plan_id)
    decision = {
        "kind": "candidate_found",
        "candidate": {"attempt": 1, "stage": "data"},
        "judgment": {"attempt": 1, "stage": "data", "targets": {ACCURACY: {"value": 0.88, "met": True}}},
        "reason": "accuracy met",
    }

    finished = harness.service.finish("finish-1", plan_id, decision)

    delivery = Path(finished["delivery"]["directory"])
    assert json.loads((delivery / "root_cause_ledger.json").read_text()) == segments.ledger
    files = json.loads(Path(finished["delivery"]["model_card"]).read_text())["files"]
    assert files["root_cause_ledger"] == "root_cause_ledger.json"
    if ledger == "v1":
        assert files["root_cause_report"] == "root_cause_report_round_01.md"
        report = (delivery / "root_cause_report_round_01.md").read_text()
        assert report.startswith("# Root-cause report, round 1")
        assert "| RC-01 | shoe color=black | 25.0% | – | sdg | rare in the pool |" in report
    else:  # a ledger of another schema, or one that does not read as its own, is delivered without a report
        assert finished["status"] == "candidate_found"
        assert "root_cause_report" not in files
        assert not list(delivery.glob("root_cause_report_*"))


def test_a_plan_whose_first_segment_failed_before_any_stage_can_still_finish(run):
    """The Dec 13 plan: its baseline failed on its dataset, no stage was recorded, and ``finish`` crashed
    on the empty stage list for every wake-up, so the plan never ended and the user was never told."""
    harness, segments, plan_id = run
    segments.ends["baseline"] = (JobState.FAILED, "dataset", 60.0)
    segments.nothing_kept.add("baseline")
    harness.service.run_segment("seg-1", plan_id, BASELINE)
    waiting = _until_waiting(harness, plan_id)
    assert waiting["status"] == "awaiting_decision" and waiting["next"] == "decide"
    assert waiting["attempts"][0]["stages"] == []

    claimed = {"attempt": 1, "stage": "data", "targets": {ACCURACY: {"value": 0.9, "met": True}}}
    with pytest.raises(ValidationError) as mismatch:  # nothing measured 0.9
        harness.service.finish("finish-0", plan_id, {"kind": "exhausted", "judgment": claimed, "reason": "r"})
    assert mismatch.value.code == "judgment_mismatch"

    judgment = {"attempt": 1, "stage": "data", "targets": {ACCURACY: {"value": None, "met": False}}}
    reason = "the baseline failed on its dataset"
    decision = {"kind": "exhausted", "judgment": judgment, "reason": reason}
    finished = harness.service.finish("finish-1", plan_id, decision)
    assert finished["status"] == "exhausted"
    assert harness.service.status(plan_id)["next"] == "done"


def test_a_gap_analysis_plan_finishes_completed_with_what_it_measured_and_its_gap_report(tmp_path):
    analysis = task(workflow={"intent": {"analyze": True}}, kpi={"objectives": [{"metric": "miou"}]})
    analysis["data"] = {"proxy": "s3://data/proxy"}
    del analysis["deployment"]
    harness, segments, plan_id = _segment_plan(tmp_path, analysis)
    status = harness.service.status(plan_id)
    assert status["workflow"]["baseline"] == ["evaluate"] and status["workflow"]["final"] == ["analyze"]
    assert status["workflow"]["ends_as"] == ["completed"]
    harness.service.run_segment("seg-1", plan_id, BASELINE)
    _until_waiting(harness, plan_id)
    assert segments.kept_trained == [True]  # a plan that judges nothing keeps what it trained, if anything

    judgment = {"attempt": 1, "stage": "data", "targets": {ACCURACY: {"value": 0.85, "met": False}}}
    decision = {"kind": "completed", "judgment": judgment, "reason": "evaluated and analysed"}
    finished = harness.service.finish("finish-1", plan_id, decision)
    assert finished["status"] == "completed" and finished["delivery"]["model"] is None
    record = json.loads(Path(finished["delivery"]["record"]).read_text())
    # what the baseline measured and the gap report it delivered, which the record summarizes
    assert record["outcome"]["evaluation"]["metrics"] == {"miou": 0.85}
    assert record["outcome"]["gap_analysis"]["file"] == "gap_report.json"
    delivered = Path(finished["delivery"]["directory"]) / "gap_report.json"
    assert json.loads(delivered.read_text())["segment"] == "baseline"
    # it delivered no model, so the cache keeps its kept checkpoint
    assert segments.cleaned[-1][1] == [str(cached(tmp_path / "checkpoints", "baseline"))]


def test_an_exhausted_finish_of_a_workflow_that_judges_nothing_ends_it_completed(tmp_path):
    """QAA-226: a gap analysis whose analyze step failed was finished `exhausted` by its supervisor, which
    its workflow refuses (it ends only `completed`); refused 93 times, the plan waited for an hour. Such a
    finish now ends it `completed`, and the response says what was asked."""
    analysis = task(workflow={"intent": {"analyze": True}}, kpi={"objectives": [{"metric": "miou"}]})
    analysis["data"] = {"proxy": "s3://data/proxy"}
    del analysis["deployment"]
    harness, segments, plan_id = _segment_plan(tmp_path, analysis)
    harness.service.run_segment("seg-1", plan_id, BASELINE)
    _until_waiting(harness, plan_id)

    judgment = {"attempt": 1, "stage": "data", "targets": {ACCURACY: {"value": 0.85, "met": False}}}
    decision = {"kind": "exhausted", "judgment": judgment, "reason": "the analysis failed on the data"}
    finished = harness.service.finish("finish-1", plan_id, decision)

    assert finished["status"] == "completed" and finished["kind_asked"] == "exhausted"
    assert harness.service.status(plan_id)["status"] == "completed"


def test_a_segment_plan_shows_only_the_methods_its_segments_ran(run):
    harness, _, plan_id = run
    harness.service.run_segment("seg-1", plan_id, BASELINE)
    # an evaluation runs no method, so nothing is reported as sent to a VLM
    assert _until_waiting(harness, plan_id)["attempts"][0]["methods"] == {}
    steps = [
        *ROUND_1["steps"],
        {"id": "gap", "op": "analyze", "in": {"evaluation": "@eval"}},
        {"id": "mine", "op": "mine", "in": {"report": "@gap", "pool": "role:mining_pool"}},
    ]
    harness.service.run_segment("seg-2", plan_id, {**ROUND_1, "steps": steps})
    methods = _until_waiting(harness, plan_id)["attempts"][0]["methods"]
    assert methods["mining"]["name"] == "knn_embedding"  # the plan's method of the module it ran


def test_the_next_teacher_starts_an_attempt_that_waits_for_its_own_baseline(run):
    harness, segments, plan_id = run
    harness.service.run_segment("seg-1", plan_id, BASELINE)
    _until_waiting(harness, plan_id)
    judgment = _judgment(1, 0.85, {"value": None, "met": False})
    with pytest.raises(ValidationError) as no_model_gear:
        harness.service.start_model_gear("gear-1", plan_id, {"judgment": judgment, "reason": "r"})
    assert no_model_gear.value.code == "model_gear_not_needed"  # the teacher misses the accuracy KPI

    proposal = {"judgment": judgment, "gears": {"model": {"model_id": "teacher-b"}}, "reason": "next teacher"}
    proposed = harness.service.propose("propose-1", plan_id, proposal)
    assert proposed["status"] == "awaiting_decision" and proposed["attempt"] == 2
    assert harness.service.status(plan_id)["reason"] == FIRST_SEGMENT.format(attempt=2)
    harness.service.run_segment("seg-2", plan_id, BASELINE)  # the same name, in the new attempt
    assert segments.checked[-1]["after"] == [] and segments.checked[-1]["binding"] == "teacher-b"


def test_a_plan_that_ran_gear_stages_does_not_resume_as_segments(tmp_path):
    harness = Harness(tmp_path)
    plan_id = harness.create()
    store = harness.service._store
    with store.transaction():
        store.update_plan(replace(store.plan(plan_id), status=LoopStatus.FAILED, reason="preflight failed"))
    harness.reopen(harness.execution, segments=ScriptedSegments(tmp_path / "checkpoints"))
    with pytest.raises(ConflictError) as refused:
        harness.service.resume_plan("resume-1", plan_id)
    assert refused.value.code == "plan_not_resumable"


def _model_gear_plan(tmp_path, gear):
    """A segment plan whose teacher A meets the 0.9 miou KPI at its baseline (0.95) under the 33.3 ms latency
    guard, which a segment does not measure; ``gear`` is what the scripted Model Gear reports for it."""
    harness = Harness(tmp_path, scenario(model_gear={TEACHER_A: gear}))
    segments = ScriptedSegments(tmp_path / "checkpoints")
    harness.reopen(ScriptedExecution(harness.script, {}), segments=segments)
    plan_id = harness.create(task(budget={"gpu_hours": 2}))
    segments.scores["baseline"] = 0.95
    harness.service.run_segment("seg-1", plan_id, BASELINE)
    return harness, segments, plan_id


STUDENT_GEAR = {"student": STUDENT, "metrics": {"miou": 0.92, "latency_ms": 24.0}}
TEACHER_JUDGED = {
    "attempt": 1,
    "stage": "data",
    "targets": {ACCURACY: {"value": 0.95, "met": True}, "latency": {"value": None, "met": False}},
}


def test_a_segment_plan_whose_kept_checkpoint_meets_the_kpi_but_not_latency_runs_its_model_gear(tmp_path):
    harness, segments, plan_id = _model_gear_plan(tmp_path, STUDENT_GEAR)
    waiting = _until_waiting(harness, plan_id)
    assert waiting["model_gear_due"] == {"attempt": 1, "missed": ["latency"]}
    assert harness.service.segment_status(plan_id)["model_gear_due"] == {"attempt": 1, "missed": ["latency"]}
    # meanwhile nothing else may run: not another round, not the next teacher, not an exhausted finish
    with pytest.raises(ConflictError) as no_round:
        harness.service.run_segment("seg-2", plan_id, ROUND_1)
    proposal = {"judgment": TEACHER_JUDGED, "gears": {"model": {"model_id": TEACHER_B}}, "reason": "r"}
    with pytest.raises(ConflictError) as no_teacher:
        harness.service.propose("propose-1", plan_id, proposal)
    exhausted = {"kind": "exhausted", "judgment": TEACHER_JUDGED, "reason": "r"}
    with pytest.raises(ConflictError) as no_end:
        harness.service.finish("finish-0", plan_id, exhausted)
    assert {no_round.value.code, no_teacher.value.code, no_end.value.code} == {"model_gear_due"}

    started = harness.service.start_model_gear(
        "gear-1", plan_id, {"judgment": TEACHER_JUDGED, "reason": "accuracy met, latency not measured"}
    )

    assert (started["status"], started["stage"]) == ("running", "model")
    status = harness.reconcile_until_decision(plan_id)
    # the Model Gear started from the attempt's kept checkpoint
    (job,) = (record["job"] for record in harness.model_gear._jobs.values())
    assert job["teacher"]["checkpoint"] == str(cached(tmp_path / "checkpoints", "baseline"))
    assert status["reason"] == "attempt 1 model gear succeeded" and "model_gear_due" not in status
    model = status["attempts"][0]["stages"][1]
    # the Model Gear measured the deployed model's latency
    assert (model["stage"], model["status"]) == ("model", "succeeded")
    assert model["values"] == {ACCURACY: 0.92, "latency": 24.0}
    assert harness.service.plan_revisions(plan_id)["spec"]["decision"]["action"] == "model-gear"
    with pytest.raises(ConflictError) as over:  # the attempt's rounds are over once its Model Gear ran
        harness.service.run_segment("seg-3", plan_id, ROUND_1)
    assert over.value.code == "model_gear_started"

    judged = {
        "attempt": 1,
        "stage": "model",
        "targets": {ACCURACY: {"value": 0.92, "met": True}, "latency": {"value": 24.0, "met": True}},
    }
    candidate = {"attempt": 1, "stage": "model"}
    decision = {"kind": "candidate_found", "candidate": candidate, "judgment": judged, "reason": "met"}
    finished = harness.service.finish("finish-1", plan_id, decision)
    assert finished["status"] == "candidate_found" and finished["candidate"]["deploy_model"] == STUDENT
    assert segments.closed  # the plan's segment containers close once it ended


def test_a_failed_model_gear_returns_the_segment_plan_to_its_supervisor(tmp_path):
    harness, _, plan_id = _model_gear_plan(tmp_path, {"error": "the fit ladder needs a fitter component"})
    _until_waiting(harness, plan_id)
    harness.service.start_model_gear("gear-1", plan_id, {"judgment": TEACHER_JUDGED, "reason": "latency"})

    status = harness.reconcile_until_decision(plan_id)

    assert status["reason"] == "attempt 1 model gear failed" and "model_gear_due" not in status
    # the next teacher may start: its attempt waits for its own baseline
    unmeasured = {"value": None, "met": False}
    judged = {"attempt": 1, "stage": "model", "targets": {ACCURACY: unmeasured, "latency": unmeasured}}
    proposal = {"judgment": judged, "gears": {"model": {"model_id": TEACHER_B}}, "reason": "no student"}
    proposed = harness.service.propose("propose-1", plan_id, proposal)
    assert proposed["attempt"] == 2
    assert harness.service.status(plan_id)["reason"] == FIRST_SEGMENT.format(attempt=2)
    harness.service.run_segment("seg-2", plan_id, BASELINE)


def test_stopping_a_segment_plan_in_its_model_gear_cancels_it_and_keeps_what_it_made(tmp_path):
    harness, segments, plan_id = _model_gear_plan(tmp_path, STUDENT_GEAR)
    _until_waiting(harness, plan_id)
    harness.service.start_model_gear("gear-1", plan_id, {"judgment": TEACHER_JUDGED, "reason": "latency"})

    assert harness.service.stop("stop-1", plan_id, "user stop")["status"] == "stopping"
    for _ in range(5):
        harness.service.reconcile()

    assert harness.service.status(plan_id)["status"] == "stopped"
    assert segments.closed and segments.cleaned == []


def test_the_model_gear_is_not_due_without_a_performance_target(tmp_path):
    kpi = {"objectives": [{"metric": "miou", "target": 0.8}]}
    harness, _, plan_id = _segment_plan(tmp_path, task(kpi=kpi))
    harness.service.run_segment("seg-1", plan_id, BASELINE)

    assert "model_gear_due" not in _until_waiting(harness, plan_id)
    harness.service.run_segment("seg-2", plan_id, ROUND_1)  # its rounds run on
