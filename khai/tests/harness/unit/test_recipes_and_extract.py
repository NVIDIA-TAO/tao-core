# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from harness_support import MODEL_B, TEACHER_B, site, task, teacher

from khai.core.cv.defaults import load as load_defaults
from khai.core.cv.schema.facets import envelope_of
from khai.harness.cv.extract import StepReport, extract
from khai.harness.cv.gears import GearsContext, Teachers
from khai.harness.cv.recipes import (
    GEAR_REQUEST_SCHEMA,
    JOB_SCHEMA,
    SCRIPTED_STAGE,
    SESSION_STAGE,
    StageInputs,
    StepOutput,
)
from khai.harness.cv.schema import schema_issues
from khai.harness.cv.targets import targets
from khai.harness.cv.task import PlanCompiler

LIMITS = load_defaults()["limits"]

RESULTS = {
    "baseline": {"metrics": {"miou": 0.8}},
    "mine": {"rows": "selected.jsonl", "report": "gap_report.json", "count": 7},
    "train": {"checkpoint": "model.ckpt"},
    "evaluate": {"metrics": {"miou": 0.93}},
    "latency": {"metrics": {"latency_ms": 83.0}},
    "session": {
        "schema_version": 1,
        "status": "succeeded",
        "gear": "model_gear",
        "workflow": "compress",
        "metrics": {"miou": 0.91, "latency_ms": 24.0},
        "model_id": "student-s",
        "checkpoint": "s3://out/student.ckpt",
    },
}


def _gears(**task_changes):
    context = site()  # resolve the catalog after the harness fixture installs its models
    completed = PlanCompiler(context).draft(task(**task_changes))["task"]
    return Teachers(context).compile(teacher(TEACHER_B), GearsContext(task=completed, gpu_hours_left=10))


def _jobs(recipe, **stage) -> dict[str, dict]:
    """The jobs of ``recipe`` for the first stage of the gears, or for the stage ``stage`` names."""
    gears = _gears()
    settings = gears["gears"][gears["gear"]]
    first = {"gear": gears["gear"], "workflow": gears["workflow"], "settings": settings}
    inputs = StageInputs(
        gears=gears,
        binding=site().host(TEACHER_B),
        output_root=Path("/work/a1"),
        plan_id="plan-1",
        revision=1,
        **{**first, **stage},
    )
    done, jobs = {}, {}
    for step in recipe:
        jobs[step.name] = step.job(inputs, done)
        done[step.name] = StepOutput(Path(jobs[step.name]["output"]), RESULTS[step.name])
    return jobs


def test_the_envelope_maps_a_stored_result_as_the_old_reads_found_it():
    """``envelope_of``: metrics under ``result["metrics"]``, slot outputs as artifacts keyed by the
    slot name, the rest the payload — a ``StepOutput`` and a plain result map the same."""
    envelope = envelope_of(StepOutput(Path("/out/evaluate"), RESULTS["evaluate"]))
    assert envelope.metrics["miou"].value == 0.93
    assert envelope_of(StepOutput(Path("/out/train"), RESULTS["train"])).artifacts == {
        "checkpoint": "model.ckpt"
    }
    envelope = envelope_of(RESULTS["session"])
    assert envelope.artifacts["checkpoint"] == "s3://out/student.ckpt"
    assert envelope.metrics["miou"].value == 0.91
    assert envelope.payload["workflow"] == "compress"
    assert envelope.payload["model_id"] == "student-s"


def test_the_envelope_keeps_a_nested_metric_mapping_as_the_value():
    """A metric entry that is a Mapping without ``value`` (per-class / per-task dicts the operation
    reports) is the metric's value — only a mapping that carries ``value`` is parsed as a Metric."""
    nested = {"per_class": {"cat": 0.9, "dog": 0.8}}
    envelope = envelope_of({"metrics": {"iou_per_class": nested, "miou": {"value": 0.9}}})
    assert envelope.metrics["iou_per_class"].value == nested
    assert envelope.metrics["miou"].value == 0.9
    scalar = envelope_of({"metrics": {"latency": 12.5}})
    assert scalar.metrics["latency"].value == 12.5


def test_data_gear_trains_on_mined_rows_and_measures_on_the_proxy_set_and_target():
    jobs = _jobs(SCRIPTED_STAGE)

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
    assert set(jobs["mine"]["options"]) == {"methods"}
    assert jobs["mine"]["options"]["methods"]["mining"] == {
        "name": "knn_embedding",
        "params": {"top_k": 5, "max_samples": 200, "similarity_threshold": 0.5, "chunk_size": 512},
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


def test_a_later_stage_gets_the_checkpoint_of_the_stage_before_and_never_the_sealed_benchmark():
    """A stage after the first is the one session step every stage has: its job is the session
    request of the stage's gear, workflow and settings, starting from the checkpoint of the stage
    before it."""
    stage = {"gear": "model_gear", "workflow": "compress", "settings": {"search_rounds": 2}}
    [job] = _jobs(SESSION_STAGE, checkpoint="/work/a1/train/model.ckpt", **stage).values()
    gears = _gears()

    assert schema_issues(GEAR_REQUEST_SCHEMA, job) == []
    assert (job["gear"], job["workflow"]) == ("model_gear", "compress")
    assert (job["binding"], job["checkpoint"]) == (TEACHER_B, "/work/a1/train/model.ckpt")
    assert "benchmark" not in job["datasets"]
    assert list(job["heldout"]) == ["benchmark"]
    assert job["deployment"]["device"] == "jetson-agx-orin"
    assert job["kpi"] == gears["kpi"]
    assert job["settings"] == stage["settings"]
    assert job["output"] == "plan-1/revision-1/model_gear"
    assert "teacher" not in job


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
            {"metric": "fps", "min": 30},
        ],
    }

    assert targets({"kpi": kpi}) == {
        "kpi": {"metric": "miou", "target": 0.9, "direction": "maximize"},
        "pixel_accuracy": {"metric": "pixel_accuracy", "target": 0.95, "direction": "maximize"},
        "latency": {"metric": "latency_ms", "target": 20, "direction": "minimize"},
        "memory": {"metric": "memory_mb", "target": 512, "direction": "minimize"},
        "fps": {"metric": "fps", "target": 30, "direction": "maximize"},
    }


def _reports(failed=None, error="boom"):
    reports = []
    for step in SCRIPTED_STAGE:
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
    [step] = SESSION_STAGE
    report = StepReport(
        step=step, status="succeeded", output=StepOutput(Path("/out/mg"), RESULTS["session"])
    )

    outcome = extract([report], targets(_gears()), LIMITS)

    assert outcome["artifacts"] == {"student": "student-s", "checkpoint": "s3://out/student.ckpt"}
    assert outcome["targets"]["latency"]["value"] == 24.0
