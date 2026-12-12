# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Workflow segments: a segment the plan supervisor writes is checked against the plan, compiled to the
runner's graph and run straight through; references to earlier segments are fixed from their saved
results; the sealed benchmark, the plan's bounds and its op allowlist are refused in code."""

import json

import pytest
from harness_cv_support import deft_runner

from khai.core.cv.defaults import load as load_defaults
from khai.core.cv.schema import ComponentDescriptor, ComponentSchemas, kind_schemas
from khai.core.cv.vocab import (
    COMPONENT_VERSION,
    ArtifactSchema,
    ComponentKind,
    RunState,
    StepState,
)
from khai.harness.cv.runner.compose import MINE_REQUEST_SCHEMA
from khai.harness.cv.runner.engine.components import ComponentRegistry
from khai.harness.cv.runner.gears.common.decisions.checkpoints import register_checkpoint_selector
from khai.harness.cv.runner.gears.data_gear.selections import AccumulatedSelection
from khai.harness.cv.runner.mining import mining_configuration
from khai.harness.cv.segments import (
    Done,
    Envelope,
    SegmentError,
    best,
    check,
    compile_segment,
    summary,
    trained,
)

MODEL = "fake"
ANALYZER = "analyze.fake.retrieval"
KPI = {
    "objectives": [{"task": "retrieval", "metric": "retrieval_map", "direction": "maximize", "target": 0.95}]
}
POOL = [f"p{number}" for number in range(1, 21)]
FAILURES = [
    {
        "id": "f1",
        "kind": "miss_at_1",
        "slice": None,
        "support": 2,
        "affected_count": 2,
        "affected_fraction": 0.2,
        "priority_score": 1.0,
        "sample_ids": ["q1", "q2"],
        "rank": 1,
    }
]

BASELINE = {
    "segment": "baseline",
    "steps": [{"id": "eval", "op": "evaluate", "in": {"checkpoint": "@start", "dataset": "role:proxy"}}],
}


def round_segment(number, *, previous=None):
    """One DEFT round: gap analysis of the kept evaluation, mining, training from the start weights on
    everything mined so far, evaluation and keep best.
    """
    selection = ["@trained", "@mine"] if previous else ["@mine"]
    return {
        "segment": f"round-{number}",
        "round": number,
        "steps": [
            {"id": "gap", "op": "analyze", "in": {"evaluation": "@best.eval"}},
            {"id": "mine", "op": "mine", "in": {"report": "@gap", "pool": "role:mining_pool"}},
            {
                "id": "train",
                "op": "train",
                "in": {"checkpoint": "@start", "selection": selection},
                "params": {"epochs": 3},
            },
            {"id": "eval", "op": "evaluate", "in": {"checkpoint": "@train", "dataset": "role:proxy"}},
            {"id": "best", "builtin": "keep_best", "in": {"candidate": "@eval"}},
        ],
    }


class FakeOp:
    """One model operation as a host component that keeps the real request and result contracts:
    evaluate scores 0.5 plus 0.01 per sample the checkpoint trained on, mine takes the next three
    unused pool rows, train records the samples it trained on.
    """

    def __init__(self, component, kind, operation, calls):
        self.descriptor = ComponentDescriptor(
            id=component, version=COMPONENT_VERSION, kind=kind, task_profiles=("retrieval",)
        )
        self.operation, self.calls = operation, calls

    def invoke_with_context(self, request, context):
        self.calls.append((self.operation, request))
        return getattr(self, self.operation)(request, context.artifacts)

    def evaluate(self, request, artifacts):
        samples = artifacts.read_json(request["checkpoint"])["samples"]
        predictions = artifacts.put_json({"rows": samples}, ArtifactSchema.PREDICTIONS)
        return {
            "schema_version": 1,
            "metrics": {"retrieval_map": 0.5 + 0.01 * samples},
            "protocol": "retrieval.v1",
            "predictions": predictions,
            "assets": [],
            "provenance": {
                "dataset": request["dataset"],
                "dataset_role": request["dataset_role"],
                "binding_digest": "binding",
                "checkpoint": request["checkpoint"],
            },
            "analysis_request": {
                "schema_version": 1,
                "task_profile": "retrieval",
                "context": {
                    "dataset_role": "proxy",
                    "checkpoint": request["checkpoint"],
                    "dataset": request["dataset"],
                    "predictions": predictions,
                    "protocol": "retrieval.v1",
                },
            },
            "embeddings": None,
        }

    def analyze(self, request, artifacts):
        return {
            "schema_version": 1,
            "task_profile": "retrieval",
            "sample_count": 10,
            "failures": FAILURES,
            "hypotheses": [],
            "ranking_policy": {},
            "limitations": [],
            "provenance": {"report": artifacts.put_json({"failures": FAILURES})},
        }

    def mine(self, request, artifacts):
        used = {sample for ids in request["exclude"] for sample in ids}
        ids = [sample for sample in POOL if sample not in used][:3]
        manifest = artifacts.root / "mined.jsonl"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text("".join(json.dumps({"id": sample}) + "\n" for sample in ids))
        return {
            "schema_version": 1,
            "count": len(ids),
            "sample_ids": ids,
            "pool": request["pool"],
            "training_manifest": artifacts.put_file(manifest, ArtifactSchema.TRAINING_SAMPLES),
            "provenance": {},
        }

    def train(self, request, artifacts):
        ids = request["selection"]["sample_ids"]
        return {
            "schema_version": 1,
            "checkpoint": artifacts.put_json({"samples": len(ids)}, ArtifactSchema.CHECKPOINT),
            "trained_sample_ids": ids,
            "provenance": {"epochs": request.get("epochs")},
        }


@pytest.fixture
def plan(tmp_path):
    """A runner with the fake model's operations and the real keep-best and accumulate steps, and the
    plan's envelope: staged roles in its cache and a start checkpoint that trained on nothing.
    """
    calls = []
    registry = ComponentRegistry()
    for operation, kind in (
        ("evaluate", ComponentKind.EVALUATOR),
        ("mine", ComponentKind.ENHANCER),
        ("train", ComponentKind.TRAINER),
    ):
        inputs, outputs = kind_schemas(kind)
        if operation == "mine":
            inputs = MINE_REQUEST_SCHEMA
        registry.register(
            FakeOp(f"{operation}.{MODEL}", kind, operation, calls), ComponentSchemas(inputs, outputs)
        )
    registry.register(FakeOp(ANALYZER, ComponentKind.ANALYZER, "analyze", calls))
    register_checkpoint_selector(registry)
    registry.register(AccumulatedSelection(), AccumulatedSelection.schemas)
    runner = deft_runner(registry, tmp_path)
    put = runner.artifacts.put_json
    envelope = Envelope(
        model=MODEL,
        analyzer=ANALYZER,
        roles={
            "proxy": put({"role": "proxy"}, ArtifactSchema.DATASET),
            "mining_pool": put({"role": "mining_pool"}, ArtifactSchema.DATASET),
            "benchmark": put({"role": "benchmark"}, ArtifactSchema.DATASET),
        },
        start=put({"samples": 0}, ArtifactSchema.CHECKPOINT),
        kpi=KPI,
        mining=mining_configuration(load_defaults()),
        rounds=5,
        disjoint=True,
    )
    yield runner, envelope, calls
    runner.close()


def run(runner, segment, envelope, history):
    """Compile and run ``segment``; the ended segment with its results, the run and the digest."""
    compiled = compile_segment(segment, envelope, history)
    run_id = runner.create(compiled.graph, idempotency_key=f"plan.{segment['segment']}")
    state = runner.resume(run_id)
    results = runner.result(run_id)
    return Done(segment, results), state, summary(segment, state, results)


def test_a_baseline_and_two_rounds_run_through_the_runner(plan):
    runner, envelope, calls = plan
    history = []
    done, state, digest = run(runner, BASELINE, envelope, history)
    history.append(done)
    assert state["status"] == RunState.SUCCEEDED
    assert best(envelope, history)["evaluation"]["metrics"] == {"retrieval_map": 0.5}
    assert digest.splitlines()[0].startswith("segment_ended baseline · 1 of 1 steps succeeded")
    assert "retrieval_map 0.5000" in digest and "baseline.eval" in digest

    done, state, digest = run(runner, round_segment(1), envelope, history)
    history.append(done)
    assert state["status"] == RunState.SUCCEEDED, state.get("reason")
    assert trained(history)["sample_ids"] == ["p1", "p2", "p3"]
    assert best(envelope, history)["evaluation"]["metrics"]["retrieval_map"] == pytest.approx(0.53)
    assert "3 rows mined" in digest and "kept the candidate" in digest

    done, state, digest = run(runner, round_segment(2, previous=True), envelope, history)
    history.append(done)
    assert state["status"] == RunState.SUCCEEDED, state.get("reason")
    # round 2 mines past what round 1 trained on and trains from the start weights on both rounds' rows
    mines = [request for operation, request in calls if operation == "mine"]
    assert mines[-1]["exclude"] == [["p1", "p2", "p3"]]
    trains = [request for operation, request in calls if operation == "train"]
    assert trains[-1]["checkpoint"] == envelope.start
    assert trains[-1]["selection"]["sample_ids"] == ["p1", "p2", "p3", "p4", "p5", "p6"]
    assert trains[-1]["epochs"] == 3
    assert best(envelope, history)["evaluation"]["metrics"]["retrieval_map"] == pytest.approx(0.56)
    # mining reads the round's gap report and holds the benchmark out; nothing evaluates on it
    assert mines[-1]["heldout"] == [envelope.roles["benchmark"]]
    assert mines[-1]["report"] == history[-1].results["gap"]["provenance"]["report"]
    evaluations = [request for operation, request in calls if operation == "evaluate"]
    assert all(request["dataset"] == envelope.roles["proxy"] for request in evaluations)


def test_earlier_segments_are_fixed_as_saved_results(plan):
    runner, envelope, _ = plan
    history = [run(runner, BASELINE, envelope, [])[0]]
    graph = compile_segment(round_segment(1), envelope, history).graph
    steps = {step["id"]: step for step in graph["steps"]}
    # @best.eval is the baseline's saved analysis request, not a link into another run
    assert steps["gap"]["input"] == history[0].results["eval"]["analysis_request"]
    assert steps["mine"]["input"]["report"] == {"$from": "gap", "path": ["provenance", "report"]}
    assert steps["train"]["input"]["selection"] == {"$from": "train-selection", "path": []}
    assert [step["id"] for step in graph["steps"]] == [
        "gap",
        "mine",
        "train-selection",
        "train",
        "eval",
        "best",
    ]


def test_the_sealed_benchmark_is_refused(plan):
    _, envelope, _ = plan
    segment = {
        "segment": "peek",
        "steps": [
            {"id": "eval", "op": "evaluate", "in": {"checkpoint": "@start", "dataset": "role:benchmark"}}
        ],
    }
    assert check(segment, envelope) == [
        "eval.dataset: the sealed benchmark is scored only by benchmark_score, after freeze"
    ]


def test_every_problem_is_listed_at_once(plan):
    _, envelope, _ = plan
    segment = {
        "segment": "round-9",
        "round": 9,
        "steps": [
            {"id": "gap", "op": "analyze", "in": {"evaluation": "@best.eval"}},
            {"id": "push", "op": "deploy", "in": {}},
            {"id": "best", "builtin": "freeze", "in": {}},
            {"id": "train", "op": "train", "in": {"checkpoint": "@gap", "selection": ["@mine"]}},
        ],
    }
    problems = check(segment, envelope)
    assert "round 9 is past the plan's limit of 5 rounds" in problems
    assert "gap.evaluation: @best.eval needs a baseline: evaluate @start on role:proxy first" in problems
    assert "push: unknown op deploy (known: evaluate, analyze, mine, train)" in problems
    assert "best: builtin freeze is not built yet" in problems
    assert (
        "train.checkpoint: @gap is a analyze step; checkpoint takes a train step or a keep_best step"
        " or @start or @best" in problems
    )
    assert "train.selection: @mine names no earlier step of this segment" in problems
    with pytest.raises(SegmentError) as error:
        compile_segment(segment, envelope)
    assert error.value.problems == problems


def test_the_plan_allowlist_and_disjointness_hold(plan):
    _, envelope, _ = plan
    history = [Done(BASELINE, {"eval": {"metrics": {}, "analysis_request": {}}})]
    narrow = Envelope(**{**envelope.__dict__, "ops": frozenset({"evaluate", "analyze"}), "disjoint": False})
    problems = check(round_segment(1), narrow, history)
    assert "mine: the approved plan does not allow mine" in problems
    assert "train: the approved plan does not allow train" in problems
    unchecked = Envelope(**{**envelope.__dict__, "disjoint": False})
    assert "mine: the plan's data roles have not passed check_disjoint" in check(
        round_segment(1), unchecked, history
    )


def test_names_are_unique_and_references_need_results(plan):
    _, envelope, _ = plan
    history = [Done(BASELINE, {})]
    assert check(BASELINE, envelope, history)[0].startswith("segment baseline already ran")
    late = {
        "segment": "late",
        "steps": [{"id": "gap", "op": "analyze", "in": {"evaluation": "@baseline.eval"}}],
    }
    assert check(late, envelope, history) == ["gap.evaluation: @baseline.eval has no completed result"]
    assert check({"segment": "best", "steps": BASELINE["steps"]}, envelope)[0].startswith("segment best:")


def test_a_method_choice_goes_to_the_run(plan):
    _, envelope, _ = plan
    history = [Done(BASELINE, {"eval": {"metrics": {}, "analysis_request": {"task_profile": "retrieval"}}})]
    segment = {
        "segment": "gap-only",
        "steps": [
            {"id": "gap", "op": "analyze", "method": "astra_attribute", "in": {"evaluation": "@best.eval"}}
        ],
    }
    compiled = compile_segment(segment, envelope, history)
    assert compiled.methods == {"gap_analysis": {"name": "astra_attribute", "params": {}}}


def test_a_failed_step_is_reported_with_its_error(plan):
    runner, envelope, _ = plan
    segment = {
        "segment": "broken",
        "steps": [{"id": "eval", "op": "evaluate", "in": {"checkpoint": "@start", "dataset": "role:proxy"}}],
    }
    broken = Envelope(**{**envelope.__dict__, "start": runner.artifacts.put_json({"no": "samples"})})
    compiled = compile_segment(segment, broken)
    run_id = runner.create(compiled.graph, idempotency_key="plan.broken")
    with pytest.raises(KeyError):
        runner.resume(run_id)
    state = runner.status(run_id)
    assert state["steps"]["eval"]["status"] == StepState.FAILED
    digest = summary(segment, state, runner.result(run_id))
    assert digest.splitlines()[0].startswith("segment_failed broken · 0 of 1 steps succeeded")
    assert "eval     evaluate   failed: KeyError: 'samples'" in digest
