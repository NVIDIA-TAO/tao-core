# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The final benchmark: a plan's one sealed scoring of its final checkpoint, as its own session on the
workflow runner (``cv/runner``, ``run_spec.benchmark_graph``).

Once the plan supervisor finished a plan whose request gave a benchmark, the CV service runs one
``benchmark`` stage (``loop/service.py``): its single step (``recipes.FinalBenchmark``) names the
delivered Data Gear checkpoint (the winner), the KPI metric and the Data Gear session of its attempt.
Nothing it measures reaches the plan supervisor or any decision: the plan was decided before it ran.

- ``BenchmarkSessions`` is the stage's backend (``gear_session.GearSessions``). ``submit`` reads the
  Data Gear session it names: the benchmark snapshot that session staged and held out of mining (its
  run spec's ``benchmark`` dataset, the very snapshot checked disjoint from the tuning set and the pool),
  the checkpoint that session started from (the baseline) and its prepared binding configuration. The
  job therefore names no dataset; a session that staged no benchmark fails the stage (``dataset``).
- Its Jobs run in the plan's ``r<revision>-final_benchmark`` Project (``Stage.FINAL_BENCHMARK``: the
  only stage whose Jobs carry ``sealed_grant`` and mount the sealed root), on that Project's own
  allowance (``request.budget.gpu_hours``, the CV defaults' ``planner.plan.final_benchmark_gpu_hours``),
  not the plan's exhausted one.
- Its run is ``benchmark_graph``: one evaluate step on the benchmark role for the winner
  (``final_benchmark``) and one for the baseline (``final_benchmark_baseline``; none when the winner is
  the starting checkpoint), created once per plan (``run_spec.benchmark_key``), so a restart re-attaches
  the same run and never scores twice.
- Its result (``recipes.FINAL_BENCHMARK_RESULT_SCHEMA``) is the KPI metric of both and how many
  queries the winner's score averages.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from khai.core.cv.container import JobState, Stage
from khai.core.cv.vocab import (
    FINAL_BENCHMARK_STEP,
    ArtifactSchema,
    ErrorCode,
    FinalCheckpoint,
    Role,
    RunState,
)
from khai.harness.cv.errors import fail
from khai.harness.cv.gear_session import GearSessions, GearSite, SessionCancel, SessionState
from khai.harness.cv.recipes import FINAL_BENCHMARK_JOB_SCHEMA, FinalBenchmark, Step
from khai.harness.cv.runner.cache import is_reference
from khai.harness.cv.runner.gears import BoundRunner
from khai.harness.cv.runner.gears.common.steps import Evaluation
from khai.harness.cv.runner.run_spec import benchmark_graph, benchmark_key
from khai.harness.cv.runner.workspace import WorkspaceProviders

PART = "Final benchmark"
BASELINE_STEP = f"{FINAL_BENCHMARK_STEP}_{FinalCheckpoint.BASELINE.value}"


class BenchmarkSessions(GearSessions):
    """The final benchmark backend (see the module docstring). ``data_gear``: the Data Gear sessions whose
    staged run spec it scores from."""

    part = PART
    request_schema = FINAL_BENCHMARK_JOB_SCHEMA
    stage = Stage.FINAL_BENCHMARK

    def __init__(self, site: GearSite, data_gear: GearSessions) -> None:
        super().__init__(site)
        self._data_gear = data_gear

    def job(self, envelope: Mapping[str, Any]) -> dict[str, Any]:
        """The run's job: the envelope's request with what the Data Gear session it names staged (the
        benchmark snapshot, the starting checkpoint) and ran with (its binding, its prepared
        configuration). ``unknown_id`` when that session has no staged run spec, ``dataset`` when it
        staged no benchmark (an ``if_present`` one that was not there)."""
        request = envelope["request"]
        source = self._data_gear.record(envelope["data_gear"]) or {}
        spec = source.get("spec")
        if spec is None:
            fail(
                ErrorCode.UNKNOWN_ID,
                f"The Data Gear session {envelope['data_gear']} staged no data, so there is no benchmark"
                " snapshot to score",
            )
        benchmark = (spec.get("datasets") or {}).get(Role.BENCHMARK.value)
        if benchmark is None:
            fail(
                ErrorCode.DATASET,
                f"The Data Gear session {envelope['data_gear']} staged no benchmark, so there is none to"
                " score",
            )
        staged = source["job"]
        return {
            "plan_id": envelope["plan_id"],
            "revision": envelope["revision"],
            "binding": staged["binding"],
            "config": dict(staged.get("config") or {}),
            "metric": request["metric"],
            "winner": request["checkpoint"],
            "baseline": spec["checkpoint"],
            "benchmark": benchmark,
            "candidate": dict(request["candidate"]),
            "budget": dict(request["budget"]),
            "gpu_type": request.get("gpu_type"),
            "gpu_devices": request.get("gpu_devices"),
        }

    def spec(
        self,
        job: Mapping[str, Any],
        bound: BoundRunner,
        providers: WorkspaceProviders,
        control: SessionCancel,
    ) -> dict[str, Any]:
        """What the run scores: the winner as an artifact of the runner's cache (``invalid_checkpoint``
        when its file is not readable), the baseline and the benchmark snapshot, with the metric."""
        winner = job["winner"]
        if not is_reference(winner):
            path = Path(urlparse(winner).path)
            if not path.is_file():
                fail(ErrorCode.INVALID_CHECKPOINT, f"The delivered checkpoint {winner} is not readable")
            winner = bound.runner.artifacts.put_file(path, ArtifactSchema.CHECKPOINT)
        return {
            "plan_id": job["plan_id"],
            "revision": job["revision"],
            "binding": job["binding"],
            "metric": job["metric"],
            "candidate": dict(job["candidate"]),
            "checkpoints": {
                FinalCheckpoint.WINNER.value: winner,
                FinalCheckpoint.BASELINE.value: job["baseline"],
            },
            "benchmark": job["benchmark"],
        }

    def run_id(self, job: Mapping[str, Any], bound: BoundRunner, spec: Mapping[str, Any]) -> str:
        """The id of the plan's one benchmark run (``benchmark_key``), created when it does not exist."""
        return bound.runner.create(
            benchmark_graph(bound, evaluations(spec)), idempotency_key=benchmark_key(spec["plan_id"])
        )

    def finished(
        self, record: dict[str, Any], bound: BoundRunner, run: Mapping[str, Any]
    ) -> dict[str, Any]:
        """The scores once the run ended (``scores``), or failed with why."""
        if run["status"] != RunState.SUCCEEDED:
            return {**record, "state": SessionState.FAILED, "error": run.get("reason") or "failed"}
        results = bound.runner.result(run["id"])
        result, error = scores(record["spec"], results, bound.runner.artifacts.read_json)
        if result is None:
            return {**record, "state": SessionState.FAILED, "error": error}
        return {**record, "state": SessionState.SUCCEEDED, "result": result}


def evaluations(spec: Mapping[str, Any]) -> dict[str, Evaluation]:
    """The benchmark evaluations of a spec, by ``FinalCheckpoint``: the winner's, and the baseline's
    unless the winner is the starting checkpoint (the same sha256)."""
    checkpoints = spec["checkpoints"]
    winner, baseline = checkpoints[FinalCheckpoint.WINNER.value], checkpoints[FinalCheckpoint.BASELINE.value]
    found = {FinalCheckpoint.WINNER.value: Evaluation(winner, spec["benchmark"])}
    if winner.get("sha256") != baseline.get("sha256"):
        found[FinalCheckpoint.BASELINE.value] = Evaluation(baseline, spec["benchmark"])
    return found


def scores(
    spec: Mapping[str, Any], results: Mapping[str, Any], read_json: Any
) -> tuple[dict[str, Any] | None, str | None]:
    """The final benchmark result from the run's step ``results`` (``FINAL_BENCHMARK_RESULT_SCHEMA``), or
    None with why: the spec's metric for the winner and the baseline (the winner's when it was not
    evaluated apart) and the winner's evaluable queries (``of``: ``query_count``)."""
    metric = spec["metric"]
    winner = results.get(FINAL_BENCHMARK_STEP)
    baseline = results.get(BASELINE_STEP, winner)
    values = [(evaluation or {}).get("metrics", {}).get(metric) for evaluation in (winner, baseline)]
    if any(type(value) not in (int, float) for value in values):
        return None, f"the benchmark evaluation reported no {metric}"
    return {
        "schema_version": 1,
        "status": JobState.SUCCEEDED.value,
        "metric": metric,
        "winner": float(values[0]),
        "baseline": float(values[1]),
        "of": query_count(winner, read_json),
    }, None


def query_count(evaluation: Mapping[str, Any], read_json: Any) -> int | None:
    """How many queries an evaluation's score averages: its evaluable predictions (each row of a
    prediction list that does not say it is not evaluable); None when it lists none or they cannot be
    read."""
    reference = evaluation.get("predictions")
    if not reference:
        return None
    try:
        predictions = read_json(reference)
    except (OSError, ValueError):
        return None
    if not isinstance(predictions, list):
        return None
    return sum(1 for row in predictions if not isinstance(row, Mapping) or row.get("evaluable", True))


BENCHMARK_STEPS: tuple[Step, ...] = (FinalBenchmark(),)
