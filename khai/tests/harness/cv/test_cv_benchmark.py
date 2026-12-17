# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The final benchmark (``cv/benchmark.py``): what its session scores, its one run per plan and its
result. Its Jobs need a GPU worker; here the runner's graph is built and created, never run."""

import json

import pytest
from harness_cv_support import fake_mgd_datasets, mgd_fixture

from khai.core.cv.vocab import FINAL_BENCHMARK_STEP
from khai.harness.cv.benchmark import BASELINE_STEP, evaluations, query_count, scores
from khai.harness.cv.loop.session import PRODUCTION_STAGES
from khai.harness.cv.recipes import STAGES, FinalBenchmark
from khai.harness.cv.runner.gears import BoundRunner
from khai.harness.cv.runner.run_spec import benchmark_graph, benchmark_key
from khai.harness.cv.targets import Gear


@pytest.fixture
def bound(tmp_path):
    runner, binding, inputs = mgd_fixture(tmp_path, fake_mgd_datasets)
    (tmp_path / "trained.pth").write_text(json.dumps({"generation": 1, "learns": True}))
    winner = runner.artifacts.put_file(tmp_path / "trained.pth", "model-checkpoint")
    (tmp_path / "benchmark.json").write_text(json.dumps({"rows": []}))  # a staged snapshot, as cached
    benchmark = runner.artifacts.put_file(tmp_path / "benchmark.json", "khai.dataset.v1")
    spec = {
        "plan_id": "plan-b",
        "metric": "miou",
        "checkpoints": {"winner": winner, "baseline": inputs["checkpoint"]},
        "benchmark": benchmark,
    }
    return BoundRunner(runner, binding), spec


def test_the_benchmark_run_scores_the_winner_and_the_baseline_on_the_benchmark_role(bound):
    runner, spec = bound

    graph = benchmark_graph(runner, evaluations(spec))

    steps = {step["id"]: step["input"] for step in graph["steps"]}
    assert list(steps) == [FINAL_BENCHMARK_STEP, BASELINE_STEP]
    assert {request["dataset_role"] for request in steps.values()} == {"benchmark"}
    assert {request["dataset"]["sha256"] for request in steps.values()} == {spec["benchmark"]["sha256"]}
    assert steps[FINAL_BENCHMARK_STEP]["checkpoint"] == spec["checkpoints"]["winner"]
    assert steps[BASELINE_STEP]["checkpoint"] == spec["checkpoints"]["baseline"]


def test_a_winner_that_is_the_starting_checkpoint_is_scored_once(bound):
    runner, spec = bound
    start = {**spec, "checkpoints": {**spec["checkpoints"], "winner": spec["checkpoints"]["baseline"]}}

    steps = benchmark_graph(runner, evaluations(start))["steps"]
    assert [step["id"] for step in steps] == [FINAL_BENCHMARK_STEP]


def test_a_plan_has_one_benchmark_run_whoever_creates_it(bound):
    runner, spec = bound
    key = benchmark_key(spec["plan_id"])

    first = runner.runner.create(benchmark_graph(runner, evaluations(spec)), idempotency_key=key)
    again = runner.runner.create(benchmark_graph(runner, evaluations(spec)), idempotency_key=key)

    assert first == again and key == "plan-b.final_benchmark"


def _evaluation(value, predictions=None):
    return {"metrics": {"miou": value}, **({"predictions": predictions} if predictions else {})}


def test_the_result_is_the_metric_of_both_and_the_winners_evaluable_queries():
    rows = [
        {"sample_id": "q1", "evaluable": True},
        {"sample_id": "q2", "evaluable": False},
        {"sample_id": "q3"},
    ]
    results = {FINAL_BENCHMARK_STEP: _evaluation(0.9, "ref"), BASELINE_STEP: _evaluation(0.8)}

    result, error = scores({"metric": "miou"}, results, lambda reference: rows)

    assert error is None
    assert result == {
        "schema_version": 1,
        "status": "succeeded",
        "metric": "miou",
        "winner": 0.9,
        "baseline": 0.8,
        "of": 2,
    }


def test_a_winner_scored_alone_is_its_own_baseline_and_a_missing_metric_fails():
    alone, _ = scores({"metric": "miou"}, {FINAL_BENCHMARK_STEP: _evaluation(0.7)}, None)
    assert (alone["winner"], alone["baseline"], alone["of"]) == (0.7, 0.7, None)

    result, error = scores({"metric": "retrieval_map"}, {FINAL_BENCHMARK_STEP: _evaluation(0.7)}, None)
    assert (result, error) == (None, "the benchmark evaluation reported no retrieval_map")


def test_predictions_that_cannot_be_read_count_no_queries():
    def unreadable(reference):
        raise OSError("gone")

    assert query_count({"predictions": "ref"}, unreadable) is None
    assert query_count({"predictions": "ref"}, lambda reference: {"rows": 3}) is None
    assert query_count({}, None) is None


def test_the_scripted_and_the_session_backends_take_the_same_step_job():
    assert type(STAGES[Gear.BENCHMARK][0]) is type(PRODUCTION_STAGES[Gear.BENCHMARK][0]) is FinalBenchmark
