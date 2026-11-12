# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reports the runner produces (written to ``runs/<id>/reports/<name>.json``; the host runner names them).

* GapReport          per evaluation round: ranked, evidence-backed failures on the proxy set (packs gap
  analyzer)
* RootCauseReport    only when the run ends with the KPI unmet: likely causes + advice (recommend only)
* RunManifest        the run's lineage: rounds, fixes, params, metrics, artifacts, logs, usage
* RunResult          the CV payload of khai.core RunResult (best checkpoint, baseline vs best, kpi_status,
  the run's outcome)
* SearchReport       the model-architecture gear: every student scored, the Pareto front, the chosen student
"""

from typing import Literal, Optional, Union

from pydantic import Field, model_validator

from khai.core.cv.schema.common import Fraction, Metrics, Object, OpenDocument, Ref, Text
from khai.core.cv.vocab import Branch, KpiStatus, RootCause, RunResultStatus, StopReason

Reason = Union[StopReason, Literal[""]]


GAP_REPORT_KIND = "khai.gap-report"
RANKING_POLICY_ID = "affected-hardness.v1"
RANKING_POLICY = "affected-hardness: sum of affected severity / sample count; ties by id"
ANALYSIS_LIMITATIONS = (
    "Observed errors do not establish a cause or guarantee that a data enhancement will improve the model.",
    "Failure groups can overlap; priority scores must not be summed or compared across tasks.",
)


class GapSample(OpenDocument):
    """One analyzed sample of a gap report: its hardness and whether it is bad (its hardness exceeds the
    method's ``hardness_threshold``).
    """

    sample_id: str
    hardness: float
    bad: bool


class GapFailure(OpenDocument):
    """One failure group of a gap report: its kind, rank, slice and samples."""

    id: Text
    kind: Text
    rank: int
    sample_ids: list
    slice: Optional[str] = None
    support: Optional[int] = None
    affected_fraction: Optional[float] = None
    priority_score: Optional[float] = None


class GapReport(OpenDocument):
    """A gap report (``khai.gap-report``) of one evaluation round: per-sample hardness and the ranked failure
    groups on the proxy set.
    """

    schema_version: Literal[1]
    kind: Literal[GAP_REPORT_KIND]
    model: Text
    task_profile: Text
    protocol: Text
    samples: list[GapSample]
    failures: list[GapFailure]
    analyzer: Optional[Text] = None
    analyzer_version: Optional[Text] = None
    options: Optional[Object] = None
    sample_count: Optional[int] = None
    bad_sample_count: Optional[int] = None
    summary: Optional[Object] = None
    ranking_policy: Optional[Text] = None
    limitations: Optional[list] = None


class Cause(OpenDocument):
    """One likely cause of an unmet KPI (``vocab.RootCause``), with its confidence and a recommendation."""

    cause: RootCause
    confidence: Fraction
    recommendation: Text
    evidence_refs: Optional[list] = None


class RootCauseReport(OpenDocument):
    """Written only when a run ends with the KPI unmet: the best metrics, the rounds used and the likely
    causes (recommend only).
    """

    schema_version: Literal[1]
    run_id: Text
    kpi: Object
    best: Metrics
    rounds_used: int = Field(ge=0)
    causes: list[Cause]
    stop_reason: Optional[Text] = None


class ManifestRound(OpenDocument):
    """One round of a run manifest: its fix, params, metrics, artifacts, logs and GPU seconds."""

    round: int = Field(ge=0)
    fix: Optional[Object] = None
    params: Optional[Object] = None
    metrics: Optional[Metrics] = None
    artifacts: Optional[list[Ref]] = None
    logs: Optional[list] = None
    gpu_s: Optional[float] = None


class RunManifest(OpenDocument):
    """A run's lineage: its rounds, and the pins, datasets, seeds and environment it ran with."""

    schema_version: Literal[1]
    run_id: Text
    revision: int = Field(ge=1)
    workflow: Text
    rounds: list[ManifestRound]
    pins: Optional[Object] = None
    datasets: Optional[Object] = None
    seeds: Optional[Object] = None
    environment: Optional[Object] = None
    final: Optional[Object] = None


class Measured(OpenDocument):
    """A student's measurements on the deployment target."""

    latency_ms: Optional[float] = None
    memory_mb: Optional[float] = None


class Student(OpenDocument):
    """One student the NAS controller tried: its spec, its proxy scores and its measurements on the target."""

    id: Text
    spec: Object
    metrics: Metrics
    measured: Measured
    checkpoint: Optional[Ref] = None
    guards_hold: Optional[bool] = None
    round: Optional[int] = Field(None, ge=1)


class SearchReport(OpenDocument):
    """The model-architecture gear's report: every student scored, the Pareto front (``front``: student
    ids) and the chosen student's id.
    """

    schema_version: Literal[1]
    run_id: Text
    teacher: Ref
    deployment: Object
    strategy: Text
    space: Object
    students: list[Student]
    front: list[Text]
    data_blend: Optional[Object] = None
    chosen: Optional[str] = None
    stop_reason: Optional[Text] = None


class RunResult(OpenDocument):
    """A finished run (the CV payload of the run's ``result.json``, written by the host runner). ``outcome``
    is the KPI & Config checker's last branch, which becomes the run's outcome (``vocab.Branch``); a
    succeeded run, and only one, has it. ``stop_reason`` is the contract reason (``vocab.StopReason``,
    ``""`` for none), ``stop_cause`` the engine's detailed one (``vocab.StopCause``).
    """

    schema_version: Literal[1]
    run_id: Text
    status: RunResultStatus
    kpi_status: KpiStatus
    revision: Optional[int] = Field(None, ge=1)
    stop_reason: Optional[Reason] = None
    stop_cause: Optional[str] = None
    best_checkpoint: Optional[Ref] = None
    metrics: Optional[Metrics] = None
    baseline_metrics: Optional[Metrics] = None
    manifest: Optional[Ref] = None
    root_cause: Optional[Ref] = None
    outcome: Optional[Branch] = None
    hyperparameters: Optional[Object] = None  # an HPO run's winning tuned values (flat dot path -> value)
    usage: Optional[Object] = None
    error: Optional[Object] = None

    @model_validator(mode="after")
    def _outcome_when_succeeded(self) -> "RunResult":
        """A succeeded run has an ``outcome`` and no other run does; ``ValueError`` otherwise."""
        if (self.status == RunResultStatus.SUCCEEDED) != (self.outcome is not None):
            raise ValueError("A succeeded run, and only one, has an outcome")
        return self
