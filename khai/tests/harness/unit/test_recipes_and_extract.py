# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace

from harness_support import MODEL_B, TEACHER_B, site, task, teacher

from khai.core.cv.defaults import load as load_defaults
from khai.harness.cv.extract import StepReport, extract
from khai.harness.cv.gears import GearsContext, Teachers
from khai.harness.cv.recipes import (
    JOB_SCHEMA,
    MODEL_GEAR_REQUEST_SCHEMA,
    STAGES,
    StageInputs,
    StepOutput,
)
from khai.harness.cv.schema import schema_issues
from khai.harness.cv.targets import Gear, targets
from khai.harness.cv.task import PlanCompiler

LIMITS = load_defaults()["limits"]

RESULTS = {
    "baseline": {"metrics": {"miou": 0.8}},
    "mine": {"rows": "selected.jsonl", "report": "gap_report.json", "count": 7},
    "train": {"checkpoint": "model.ckpt"},
    "evaluate": {"metrics": {"miou": 0.93}},
    "latency": {"metrics": {"latency_ms": 83.0}},
    "model_gear": {
        "status": "succeeded",
        "metrics": {"miou": 0.91, "latency_ms": 24.0},
        "student": {"model_id": "student-s"},
        "checkpoint": "s3://out/student.ckpt",
    },
}


def _gears(**task_changes):
    context = site()  # resolve the catalog after the harness fixture installs its models
    completed = PlanCompiler(context).draft(task(**task_changes))["task"]
    return Teachers(context).compile(teacher(TEACHER_B), GearsContext(task=completed, gpu_hours_left=10))


def _jobs(gear, trained_teacher=None) -> dict[str, dict]:
    inputs = StageInputs(
        gears=_gears(),
        binding=site().host(TEACHER_B),
        output_root=Path("/work/a1"),
        plan_id="plan-1",
        revision=1,
        trained_teacher=trained_teacher,
    )
    done, jobs = {}, {}
    for step in STAGES[gear]:
        jobs[step.name] = step.job(inputs, done)
        done[step.name] = StepOutput(Path(jobs[step.name]["output"]), RESULTS[step.name])
    return jobs


def test_data_gear_trains_on_mined_rows_and_measures_on_the_proxy_set_and_target():
    jobs = _jobs(Gear.DATA)

    assert list(jobs) == ["baseline", "mine", "train", "evaluate", "latency"]
    assert all(schema_issues(JOB_SCHEMA, job) == [] for job in jobs.values())
    assert jobs["baseline"]["model"] == MODEL_B
    assert jobs["baseline"]["pack"] == MODEL_B  # the image's built-in pack
    assert jobs["baseline"]["checkpoint"] == "s3://ckpt/b.pt"
    assert jobs["baseline"]["config"] == site().host(TEACHER_B).binding.config
    assert jobs["baseline"]["dataset"] == {
        "manifest": "s3://data/proxy/annotations.jsonl",
        "images": "s3://data/proxy/images",
    }
    assert jobs["mine"]["options"] == {
        "policy": {"top_k": 5, "max_samples": 200, "similarity_threshold": 0.5}
    }
    assert jobs["train"]["training"] == {
        "manifest": "/work/a1/mine/selected.jsonl",
        "images": "s3://data/mining_pool/images",
    }
    assert jobs["evaluate"]["checkpoint"] == "/work/a1/train/model.ckpt"
    assert jobs["evaluate"]["dataset"]["manifest"].startswith("s3://data/proxy/")
    assert jobs["latency"]["options"]["profile"] == {
        "warmup": 10,
        "samples": 100,
        "device": "jetson-agx-orin",
        "runtime": "trt",
        "precision": "int8",
    }


def test_model_gear_gets_the_trained_teacher_and_never_the_sealed_benchmark():
    [job] = _jobs(Gear.MODEL, trained_teacher="/work/a1/train/model.ckpt").values()

    assert job["teacher"] == {
        "model_id": TEACHER_B,
        "pack": MODEL_B,
        "checkpoint": "/work/a1/train/model.ckpt",
    }
    assert schema_issues(MODEL_GEAR_REQUEST_SCHEMA, job) == []
    assert "benchmark" not in job["datasets"]
    assert job["model_gear"]["deployment"]["device"] == "jetson-agx-orin"
    assert job["model_gear"]["student_kpi"] == _gears()["kpi"]


def test_targets_follow_the_kpi_objectives_and_guards():
    kpi = {
        "objectives": [
            {"metric": "miou", "target": 0.9},
            {"metric": "pixel_accuracy", "target": 0.95},
            {"metric": "miou_unranked"},
        ],
        "guards": [
            {"task": "system", "metric": "latency_ms", "max": 20},
            {"task": "system", "metric": "memory_mb", "max": 512},
            {"metric": "fps", "min": 30, "max": 60},
            {"metric": "recall", "min": 0.8},
        ],
    }

    assert targets({"kpi": kpi}) == {
        "kpi": {"metric": "miou", "target": 0.9, "direction": "maximize"},
        "pixel_accuracy": {"metric": "pixel_accuracy", "target": 0.95, "direction": "maximize"},
        "latency": {"metric": "latency_ms", "target": 20, "direction": "minimize"},
        "memory": {"metric": "memory_mb", "target": 512, "direction": "minimize"},
        # a limit with two sides is two targets
        "fps": {"metric": "fps", "target": 60, "direction": "minimize"},
        "fps_min": {"metric": "fps", "target": 30, "direction": "maximize"},
        "recall": {"metric": "recall", "target": 0.8, "direction": "maximize"},
    }


def _reports(failed=None, error="boom"):
    reports = []
    for step in STAGES[Gear.DATA]:
        if step.name == failed:
            reports.append(StepReport(step=step, status="failed", error=error))
        else:
            reports.append(
                StepReport(
                    step=step,
                    status="succeeded",
                    output=StepOutput(Path(f"/out/{step.name}"), RESULTS[step.name]),
                )
            )
    return reports


def test_outcome_copies_values_from_the_measuring_steps():
    outcome = extract(_reports(), targets(_gears()), LIMITS)

    assert outcome["targets"]["kpi"] == {
        "metric": "miou",
        "target": 0.9,
        "direction": "maximize",
        "value": 0.93,
        "step": "evaluate",
    }
    assert outcome["targets"]["latency"]["value"] == 83.0
    assert outcome["signals"] == {"baseline_metrics": {"miou": 0.8}, "mined_samples": 7}
    assert outcome["artifacts"] == {
        "gap_report": "/out/mine/gap_report.json",
        "checkpoint": "/out/train/model.ckpt",
    }


def test_a_data_gear_sessions_baseline_metrics_are_its_stage_signals():
    step = SimpleNamespace(
        name="data_gear", operation="data_gear", reports_targets=True, artifacts=lambda output: {}
    )
    result = {"metrics": {"miou": 0.93}, "baseline_metrics": {"miou": 0.8}, "rounds": []}
    report = StepReport(step=step, status="succeeded", output=StepOutput(Path("/out/dg"), result))

    outcome = extract([report], targets(_gears()), LIMITS)

    assert outcome["signals"] == {"baseline_metrics": {"miou": 0.8}, "rounds": []}
    without = StepReport(
        step=step, status="succeeded", output=StepOutput(Path("/out/dg"), {**result, "baseline_metrics": {}})
    )
    assert "baseline_metrics" not in extract([without], targets(_gears()), LIMITS)["signals"]


def test_the_baseline_never_stands_in_for_a_failed_evaluation():
    outcome = extract(_reports(failed="evaluate", error="x" * 5000), targets(_gears()), LIMITS)

    assert (outcome["targets"]["kpi"]["value"], outcome["targets"]["kpi"]["step"]) == (None, None)
    failed = next(step for step in outcome["steps"] if step["step"] == "evaluate")
    assert len(failed["error"]) == LIMITS["report_error_chars"]


def test_the_report_caps_come_from_the_limits():
    outcome = extract(
        _reports(failed="evaluate", error="x" * 50),
        targets(_gears()),
        {"report_error_chars": 10, "report_metrics": 1},
    )

    failed = next(step for step in outcome["steps"] if step["step"] == "evaluate")
    assert len(failed["error"]) == 10
    assert all(len(step.get("metrics", {})) <= 1 for step in outcome["steps"])


def test_model_gear_outcome_names_the_student():
    [step] = STAGES[Gear.MODEL]
    report = StepReport(
        step=step, status="succeeded", output=StepOutput(Path("/out/mg"), RESULTS["model_gear"])
    )

    outcome = extract([report], targets(_gears()), LIMITS)

    assert outcome["artifacts"] == {"student": "student-s", "checkpoint": "s3://out/student.ckpt"}
    assert outcome["targets"]["latency"]["value"] == 24.0
