# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Report extraction: the small stage outcome the CV agent judges from.

Values are copied from the job results, never computed or compared with the targets. Target
values come only from steps that measure the trained model (``reports_targets``), so a baseline
can never stand in for a failed or skipped training run. How much of a step's error and metrics the
outcome keeps is the CV defaults' ``limits.report_error_chars`` and ``limits.report_metrics``.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from khai.harness.cv.recipes import Step, StepOutput


@dataclass(frozen=True)
class StepReport:
    """One step as the extractor sees it; ``output`` is set only when the step succeeded."""

    step: Step
    status: str
    output: StepOutput | None = None
    error: str | None = None


def extract(
    reports: Sequence[StepReport],
    targets: Mapping[str, Mapping[str, Any]],
    limits: Mapping[str, Any],
) -> dict[str, Any]:
    """The stage outcome: target values, per-step status (capped by ``limits``, the CV defaults'
    ``limits``), Data Gear signals and artifacts."""
    finished = [report for report in reports if report.output is not None]
    artifacts: dict[str, Any] = {}
    for report in finished:
        artifacts.update(report.step.artifacts(report.output))
    return {
        "targets": {
            name: {**target, **_value(reports, target["metric"])} for name, target in targets.items()
        },
        "steps": [_step_summary(report, limits) for report in reports],
        "signals": _signals({report.step.name: report.output for report in finished}),
        "artifacts": artifacts,
    }


def _value(reports: Sequence[StepReport], metric: str) -> dict[str, Any]:
    for report in reversed(reports):
        if report.step.reports_targets and report.output is not None:
            metrics = report.output.result.get("metrics", {})
            if metric in metrics:
                return {"value": metrics[metric], "step": report.step.name}
    return {"value": None, "step": None}


def _step_summary(report: StepReport, limits: Mapping[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "step": report.step.name,
        "operation": report.step.operation,
        "status": report.status,
    }
    if report.error:
        summary["error"] = report.error[: limits["report_error_chars"]]
    if report.output is not None and report.output.result.get("metrics"):
        metrics = sorted(report.output.result["metrics"].items())
        summary["metrics"] = dict(metrics[: limits["report_metrics"]])
    return summary


def _signals(finished: Mapping[str, StepOutput]) -> dict[str, Any]:
    signals: dict[str, Any] = {}
    if "baseline" in finished:
        signals["baseline_metrics"] = dict(finished["baseline"].result.get("metrics", {}))
    if "mine" in finished and "count" in finished["mine"].result:
        signals["mined_samples"] = finished["mine"].result["count"]
    if "data_gear" in finished and finished["data_gear"].result.get("baseline_metrics"):
        signals["baseline_metrics"] = dict(finished["data_gear"].result["baseline_metrics"])
    if "data_gear" in finished and "rounds" in finished["data_gear"].result:
        signals["rounds"] = finished["data_gear"].result["rounds"]
    if "data_gear" in finished and finished["data_gear"].result.get("skipped_datasets"):
        signals["skipped_datasets"] = dict(finished["data_gear"].result["skipped_datasets"])
    return signals
