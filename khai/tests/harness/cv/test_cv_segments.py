# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Workflow segments: a segment the plan supervisor writes is checked against the plan, compiled to the
runner's graph and run straight through; references to earlier segments are fixed from their saved
results; the sealed benchmark, the plan's bounds and its op allowlist are refused in code. Each segment of
a plan runs as one session on the worker (``segment_session.py``)."""

import json
import os
import re
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse

import pytest
from harness_cv_support import deft_runner
from harness_support import dataset_folder

from khai.core.cv.container import JobState
from khai.core.cv.defaults import load as load_defaults
from khai.core.cv.runs import RUN_FILE, RUNS_DIR
from khai.core.cv.schema import ComponentDescriptor, ComponentSchemas, kind_schemas
from khai.core.cv.vocab import (
    COMPONENT_VERSION,
    ArtifactSchema,
    ComponentId,
    ComponentKind,
    ErrorCode,
    RunState,
    StepState,
)
from khai.harness.cv.context import CvContext
from khai.harness.cv.errors import fail
from khai.harness.cv.gear_session import SESSIONS_DIR, SessionState
from khai.harness.cv.registries.workflows import default_workflows
from khai.harness.cv.runner import default_models
from khai.harness.cv.runner.compose import MINE_REQUEST_SCHEMA
from khai.harness.cv.runner.engine.components import ComponentRegistry
from khai.harness.cv.runner.engine.graph import output_of
from khai.harness.cv.runner.gears import BoundRunner
from khai.harness.cv.runner.gears.common.decisions.checkpoints import register_checkpoint_selector
from khai.harness.cv.runner.gears.data_gear.decisions.routing import FailureRouter
from khai.harness.cv.runner.gears.data_gear.selections import AccumulatedSelection
from khai.harness.cv.runner.mining import mining_configuration
from khai.harness.cv.runner.operations import unrouted
from khai.harness.cv.segment_session import SegmentSessions, segment_job_id
from khai.harness.cv.segments import (
    Done,
    Envelope,
    SegmentError,
    best,
    check,
    compile_segment,
    last_trained,
    round_results,
    summary,
    trained,
)

MODEL = "fake"
ANALYZER = "analyze.fake.retrieval"
KPI = {
    "objectives": [{"task": "retrieval", "metric": "retrieval_map", "direction": "maximize", "target": 0.95}]
}
POOL = [f"p{number}" for number in range(1, 21)]
TRAINING = ["t1", "t2", "t3", "t4"]  # the samples of a training set the user gave
FAILURES = [
    {
        "id": "f1",
        "kind": "miss_at_1",
        "slice": None,
        "support": 10,
        "affected_count": 2,
        "affected_fraction": 0.2,
        "priority_score": 1.0,
        "sample_ids": ["q1", "q2"],
        "rank": 1,
    }
]
LEDGER = None  # the root-cause ledger the gap analysis writes, when a test gives one

WORKER_OBJECTS = "file:///khai/jobs/plan-a.r1.train/outputs/objects"  # a Job's outputs on its worker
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
    unused pool rows and records the routed failure groups' queries as its seeds, train records the
    samples it trained on (a training set's ``TRAINING``) and names its checkpoint and its resume file where
    a worker's Job writes them (the host holds the bytes by digest, as it does for a real Job's outputs).
    """

    def __init__(self, component, kind, operation, calls):
        self.descriptor = ComponentDescriptor(
            id=component, version=COMPONENT_VERSION, kind=kind, task_profiles=("retrieval",)
        )
        self.operation, self.calls = operation, calls

    def invoke_with_context(self, request, context):
        routing = request.get("routing")
        if routing is not None and not any(
            (decision["component"] or {}).get("component_id") == self.descriptor.id
            for decision in routing["decisions"]
        ):
            return unrouted(self.operation, request, context.artifacts)  # as a Job's component does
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
            "embeddings": artifacts.put_json({"rows": samples}, ArtifactSchema.EMBEDDINGS),
        }

    def analyze(self, request, artifacts):
        return {
            "schema_version": 1,
            "task_profile": "retrieval",
            "sample_count": 10,
            "context": request["context"],
            "failures": FAILURES,
            "hypotheses": [],
            "ranking_policy": {},
            "limitations": [],
            "provenance": {
                "report": artifacts.put_json({"failures": FAILURES}),
                **({"ledger": artifacts.put_json(LEDGER)} if LEDGER is not None else {}),
            },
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
            "provenance": {
                "query_sample_ids": [
                    sample
                    for decision in request["routing"]["decisions"]
                    for sample in decision["query_sample_ids"]
                ]
            },
        }

    def generate(self, request, artifacts):
        """Two synthetic rows per cause the round generates for, named in the segment's namespace."""
        causes = request["routing"]["choice"]["causes"]
        ids = [f"{request['namespace']}-{cause['cause']}-{number}" for cause in causes for number in (1, 2)]
        return {
            "schema_version": 1,
            "count": len(ids),
            "sample_ids": ids,
            "dataset": artifacts.put_json({"role": "training", "rows": ids}, ArtifactSchema.DATASET),
            "provenance": {"causes": [cause["cause"] for cause in causes]},
        }

    def train(self, request, artifacts):
        ids = request["selection"]["sample_ids"] if "selection" in request else TRAINING
        checkpoint = artifacts.put_json({"samples": len(ids)}, ArtifactSchema.CHECKPOINT)
        resume = artifacts.put_json({"resume": len(ids)})
        return {
            "schema_version": 1,
            "checkpoint": {**checkpoint, "uri": f"{WORKER_OBJECTS}/{checkpoint['sha256']}"},
            "artifacts": {"resume.ckpt": {**resume, "uri": f"{WORKER_OBJECTS}/{resume['sha256']}"}},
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
    registry.register(
        FakeOp(ComponentId.GENERATOR, ComponentKind.GENERATOR, "generate", calls),
        ComponentSchemas(*kind_schemas(ComponentKind.GENERATOR)),
    )
    register_checkpoint_selector(registry)
    registry.register(AccumulatedSelection(), AccumulatedSelection.schemas)
    registry.register(FailureRouter(registry), FailureRouter.schemas)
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
        failure_kinds=("miss_at_1",),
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
    assert "3 rows mined from 2 failed queries" in digest and "kept the candidate" in digest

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
    # as the old route step: the router sends every failure group to mining, which searches from their
    # queries, with the embeddings of the evaluation the gap analysis read (the kept one)
    routing = history[-1].results["mine-route"]
    assert routing["status"] == "proposed" and mines[-1]["routing"] == routing
    assert [decision["query_sample_ids"] for decision in routing["decisions"]] == [["q1", "q2"]]
    assert {decision["component"]["component_id"] for decision in routing["decisions"]} == {"mine.fake"}
    assert mines[-1]["embeddings"] == history[1].results["best"]["evaluation"]["embeddings"]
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
    assert steps["mine"]["input"]["routing"] == {"$from": "mine-route", "path": []}
    assert steps["mine-route"]["input"]["report"] == {"$from": "gap", "path": []}
    assert steps["mine"]["input"]["embeddings"] == history[0].results["eval"]["embeddings"]
    assert steps["train"]["input"]["selection"] == {"$from": "train-selection", "path": []}
    assert [step["id"] for step in graph["steps"]] == [
        "gap",
        "mine-route",
        "mine",
        "train-selection",
        "train",
        "eval",
        "best",
    ]


def test_a_report_with_no_failure_stops_the_round_before_mining(plan, monkeypatch):
    runner, envelope, calls = plan
    history = [run(runner, BASELINE, envelope, [])[0]]
    monkeypatch.setitem(globals(), "FAILURES", [])

    done, state, digest = run(runner, round_segment(1), envelope, history)

    assert state["status"] == RunState.STOPPED and state["reason"] == "no_proxy_failures"
    assert "mine" not in done.results and not [call for call in calls if call[0] in ("mine", "train")]
    assert digest.splitlines()[-1] == "stopped early: no_proxy_failures"
    assert "mine     mine       not run" in digest


def test_mining_embeds_the_proxy_itself_when_it_mines_from_another_checkpoint(plan):
    runner, envelope, _ = plan
    history = [run(runner, BASELINE, envelope, [])[0]]
    segment = round_segment(1)
    segment["steps"][1]["in"]["checkpoint"] = "@start"

    steps = {step["id"]: step for step in compile_segment(segment, envelope, history).graph["steps"]}

    assert "embeddings" not in steps["mine"]["input"] and "routing" in steps["mine"]["input"]


def test_a_train_step_trains_on_a_training_set_the_user_gave(plan):
    runner, envelope, calls = plan
    training = runner.artifacts.put_json({"role": "training"}, ArtifactSchema.DATASET)
    envelope = replace(envelope, roles={**envelope.roles, "training": training})
    history = [run(runner, BASELINE, envelope, [])[0]]
    train = {
        "id": "train",
        "op": "train",
        "in": {"checkpoint": "@start", "training": "role:training"},
        "params": {"epochs": 3},
    }
    segment = {
        "segment": "train-1",
        "round": 1,
        "steps": [
            train,
            {"id": "eval", "op": "evaluate", "in": {"checkpoint": "@train", "dataset": "role:proxy"}},
        ],
    }
    done, state, _ = run(runner, segment, envelope, history)
    history.append(done)
    assert state["status"] == RunState.SUCCEEDED, state.get("reason")
    request = [request for operation, request in calls if operation == "train"][-1]
    assert request["training"] == training and "pool" not in request and "selection" not in request
    # a plan that judges nothing keeps what it trained, with its evaluation; no keep_best ran
    kept = last_trained(history)
    assert kept["step"] == "train-1.eval"
    assert kept["evaluation"]["metrics"]["retrieval_map"] == pytest.approx(0.54)
    assert best(envelope, history)["step"] == "baseline.eval"
    # a train step takes exactly one training source
    both = {**train, "in": {**train["in"], "selection": "@train-1.train"}}
    neither = {**train, "in": {"checkpoint": "@start"}}
    for step in (both, neither):
        problems = check({"segment": "again", "round": 1, "steps": [step]}, envelope, history)
        assert "train: train needs exactly one of selection or training" in problems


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
    assert "push: unknown op deploy (known: evaluate, analyze, mine, generate, train)" in problems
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


SHOES = "shoe color=black"
GENERATE_SHOES = {
    "schema_version": "khai.root-cause-ledger.v1",
    "causes": {
        "RC-01": {
            "name": SHOES,
            "status": "open",
            "suggestion": {"action": "generate", "reason": "rare in the pool", "source": "llm"},
        }
    },
}


def generating_round(number, *, previous=True):
    """A round as the deft-loop template writes it: mine and generate both read the gap report (its
    router splits the failures between them), and training is on everything mined and generated so far."""
    segment = round_segment(number, previous=previous)
    segment["steps"].insert(2, {"id": "generate", "op": "generate", "in": {"report": "@gap"}})
    segment["steps"][3]["in"]["generated"] = ["@generated", "@generate"]
    return segment


def trains(calls):
    return [request for operation, request in calls if operation == "train"]


def test_a_round_that_generates_for_every_failure_trains_on_its_synthetic_rows_and_mines_nothing(
    plan, monkeypatch
):
    runner, envelope, calls = plan
    envelope = replace(envelope, generator=True, sdg_groups=(SHOES,))
    monkeypatch.setitem(globals(), "FAILURES", [{**FAILURES[0], "slice": SHOES}])
    history = [run(runner, BASELINE, envelope, [])[0]]
    done, _, digest = run(runner, generating_round(1, previous=False), envelope, history)
    history.append(done)
    # no ledger yet: the round mines and the generator makes nothing, without its Job
    assert done.results["mine-route"]["choice"]["actions"] == ["mine"]
    assert (done.results["mine"]["count"], done.results["generate"]["count"]) == (3, 0)
    assert "generate" not in [operation for operation, _ in calls]
    assert trains(calls)[-1]["generated"] == [done.results["generate"]]
    assert "nothing generated: the gap analysis wrote no root-cause ledger" in digest
    monkeypatch.setitem(globals(), "LEDGER", GENERATE_SHOES)

    done, state, digest = run(runner, generating_round(2), envelope, history)
    history.append(done)

    assert state["status"] == RunState.SUCCEEDED, state.get("reason")
    choice = done.results["mine-route"]["choice"]
    assert (choice["actions"], choice["share"]) == (["generate"], 1.0)
    assert choice["ledger"] == done.results["gap"]["provenance"]["ledger"]
    # mining got no failure: an empty selection, without its Job
    assert done.results["mine"]["count"] == 0
    assert [operation for operation, _ in calls].count("mine") == 1
    assert done.results["generate"]["sample_ids"] == ["round-2-RC-01-1", "round-2-RC-01-2"]
    assert trains(calls)[-1]["selection"]["sample_ids"] == ["p1", "p2", "p3"]
    assert trains(calls)[-1]["generated"] == [done.results["generate"]]
    assert "mine-route: the round generates" in digest
    assert "2 synthetic rows for RC-01" in digest and "nothing mined: " in digest
    # the report reads each round's choice and what it generated
    rounds, names = round_results(envelope, history)
    assert names == ["round-1", "round-2"]
    choices = [rounds[f"i{number}_route"]["choice"]["actions"] for number in (1, 2)]
    assert choices == [["mine"], ["generate"]]
    assert rounds["i2_generate"] == done.results["generate"]

    # the next round trains on every synthetic set made so far, not only its own
    done, state, _ = run(runner, generating_round(3), envelope, history)
    assert state["status"] == RunState.SUCCEEDED, state.get("reason")
    assert [result["sample_ids"][0] for result in trains(calls)[-1]["generated"]] == [
        "round-2-RC-01-1",
        "round-3-RC-01-1",
    ]


def test_a_round_mines_the_groups_it_does_not_generate_for_and_trains_on_both(plan, monkeypatch):
    runner, envelope, calls = plan
    envelope = replace(envelope, generator=True, sdg_groups=(SHOES,))
    hats = {**FAILURES[0], "id": "f2", "slice": "hat=yes", "sample_ids": ["q3", "q4"], "rank": 2}
    monkeypatch.setitem(globals(), "FAILURES", [{**FAILURES[0], "slice": SHOES}, hats])
    monkeypatch.setitem(globals(), "LEDGER", GENERATE_SHOES)
    history = [run(runner, BASELINE, envelope, [])[0]]

    done, state, digest = run(runner, generating_round(1, previous=False), envelope, history)

    assert state["status"] == RunState.SUCCEEDED, state.get("reason")
    choice = done.results["mine-route"]["choice"]
    assert (choice["actions"], choice["share"]) == (["mine", "generate"], 0.5)
    # the shoes failure goes to the generator, the hat failure keeps its route to mining: both Jobs run
    decisions = done.results["mine-route"]["decisions"]
    generator = ComponentId.GENERATOR
    generated = {d["failure_id"] for d in decisions if d["component"]["component_id"] == generator}
    assert (generated, {d["failure_id"] for d in decisions}) == ({"f1"}, {"f1", "f2"})
    operations = [operation for operation, _ in calls]
    assert (operations.count("mine"), operations.count("generate")) == (1, 1)
    assert done.results["mine"]["count"] == 3
    assert done.results["generate"]["sample_ids"] == ["round-1-RC-01-1", "round-1-RC-01-2"]
    assert trains(calls)[-1]["selection"]["sample_ids"] == ["p1", "p2", "p3"]
    assert trains(calls)[-1]["generated"] == [done.results["generate"]]
    assert "mine-route: the round mines and generates" in digest


def test_each_round_that_mines_and_generates_trains_on_every_row_mined_and_generated_so_far(
    plan, monkeypatch
):
    runner, envelope, calls = plan
    envelope = replace(envelope, generator=True, sdg_groups=(SHOES,))
    hats = {**FAILURES[0], "id": "f2", "slice": "hat=yes", "sample_ids": ["q3", "q4"], "rank": 2}
    monkeypatch.setitem(globals(), "FAILURES", [{**FAILURES[0], "slice": SHOES}, hats])
    monkeypatch.setitem(globals(), "LEDGER", GENERATE_SHOES)
    history = [run(runner, BASELINE, envelope, [])[0]]
    mined, made = [], []

    for number in (1, 2, 3):
        done, state, _ = run(runner, generating_round(number, previous=number > 1), envelope, history)
        history.append(done)

        assert state["status"] == RunState.SUCCEEDED, state.get("reason")
        assert done.results["mine-route"]["choice"]["actions"] == ["mine", "generate"]
        mined += done.results["mine"]["sample_ids"]
        made.append(done.results["generate"]["sample_ids"])
        # from the start weights, on this round's rows and every earlier round's: mined and synthetic
        train = trains(calls)[-1]
        assert train["checkpoint"] == envelope.start
        assert train["selection"]["sample_ids"] == mined
        assert [result["sample_ids"] for result in train["generated"]] == made

    assert mined == [f"p{number}" for number in range(1, 10)]
    assert [ids[0] for ids in made] == ["round-1-RC-01-1", "round-2-RC-01-1", "round-3-RC-01-1"]


def test_a_round_without_a_generator_mines_and_says_why(plan, monkeypatch):
    runner, envelope, calls = plan
    envelope = replace(envelope, sdg_groups=(SHOES,))
    monkeypatch.setitem(globals(), "FAILURES", [{**FAILURES[0], "slice": SHOES}])
    monkeypatch.setitem(globals(), "LEDGER", GENERATE_SHOES)
    history = [run(runner, BASELINE, envelope, [])[0]]

    done, state, digest = run(runner, generating_round(1, previous=False), envelope, history)

    assert state["status"] == RunState.SUCCEEDED, state.get("reason")
    assert done.results["mine"]["count"] == 3 and done.results["generate"]["count"] == 0
    assert "no generator is configured (/model sdg)" in digest


def test_a_generate_step_shares_its_reports_router_with_the_mine_step(plan):
    _, envelope, _ = plan
    history = [Done(BASELINE, {"eval": {"metrics": {}, "analysis_request": {"task_profile": "retrieval"}}})]

    steps = {
        step["id"]: step
        for step in compile_segment(generating_round(1, previous=False), envelope, history).graph["steps"]
    }

    assert [key for key in steps if key.endswith("-route")] == ["mine-route"]
    assert steps["mine"]["input"]["routing"] == output_of("mine-route")
    assert steps["generate"]["input"]["routing"] == output_of("mine-route")
    route = steps["mine-route"]["input"]
    assert route["advice"] == {"groups": []} and set(route["paths"]) == {"mine"}
    assert steps["generate"]["input"]["namespace"] == "round-1"

    envelope = replace(envelope, generator=True, sdg_groups=(SHOES,))
    steps = {
        step["id"]: step
        for step in compile_segment(generating_round(1, previous=False), envelope, history).graph["steps"]
    }
    route = steps["mine-route"]["input"]
    assert route["advice"] == {"groups": [SHOES]}
    assert route["paths"]["generate"] == {
        "component_id": ComponentId.GENERATOR,
        "version": COMPONENT_VERSION,
        "configuration": {},
    }


def test_a_generate_steps_method_goes_to_the_run_and_its_params_need_it(plan):
    _, envelope, _ = plan
    history = [Done(BASELINE, {"eval": {"metrics": {}, "analysis_request": {"task_profile": "retrieval"}}})]
    segment = generating_round(1, previous=False)
    segment["steps"][2].update(method="zimage_t2i_v2", params={"count": 40})

    compiled = compile_segment(segment, envelope, history)

    assert compiled.methods == {"synthetic": {"name": "zimage_t2i_v2", "params": {"count": 40}}}
    del segment["steps"][2]["method"]
    assert check(segment, envelope, history) == ["generate: params need the method they belong to"]


def test_the_astra_gap_analysis_gets_the_router_history_of_the_rounds_before(plan):
    _, envelope, _ = plan
    ledger = {"uri": "file:///run/ledger.json", "sha256": "b" * 64, "schema": "json.v1"}
    first = round_segment(1)
    history = [
        Done(BASELINE, {"eval": {"metrics": {}, "analysis_request": {"task_profile": "retrieval"}}}),
        Done(first, {"gap": {"provenance": {"ledger": ledger}}, "train": {}, "train-selection": {
            "sample_ids": ["p1", "p2", "p3", "p4"]
        }}),
    ]
    gap = {"segment": "round-2", "round": 2, "steps": [round_segment(2)["steps"][0]]}

    astra = replace(envelope, methods={"gap_analysis": "astra_attribute"}, pool_rows=20)
    request = compile_segment(gap, astra, history).graph["steps"][0]["input"]
    assert request["options"] == {"round": 2, "pool_used": 0.2, "previous_ledger": ledger}
    # another gap analysis method gets no options; neither does one without the pool's size
    assert "options" not in compile_segment(gap, envelope, history).graph["steps"][0]["input"]
    request = compile_segment(gap, replace(astra, pool_rows=None), history).graph["steps"][0]["input"]
    assert request["options"] == {"round": 2, "previous_ledger": ledger}


def test_only_a_round_gets_the_router_history_and_only_a_rounds_ledger_is_continued(plan):
    _, envelope, _ = plan
    ledger = {"uri": "file:///run/ledger.json", "sha256": "b" * 64, "schema": "json.v1"}
    other = {"uri": "file:///run/check-ledger.json", "sha256": "c" * 64, "schema": "json.v1"}
    analysis = round_segment(2)["steps"][0]
    check = {"segment": "check", "steps": [analysis]}
    history = [
        Done(BASELINE, {"eval": {"metrics": {}, "analysis_request": {"task_profile": "retrieval"}}}),
        Done(round_segment(1), {"gap": {"provenance": {"ledger": ledger}}}),
        Done(check, {analysis["id"]: {"provenance": {"ledger": other}}}),
    ]
    astra = replace(envelope, methods={"gap_analysis": "astra_attribute"}, pool_rows=20)

    # a segment without a round: its analysis starts its own ledger
    request = compile_segment({**check, "segment": "check-2"}, astra, history).graph["steps"][0]["input"]
    assert "options" not in request
    # the next round continues round 1's ledger, not the check's
    gap = {"segment": "round-2", "round": 2, "steps": [analysis]}
    request = compile_segment(gap, astra, history).graph["steps"][0]["input"]
    assert request["options"]["previous_ledger"] == ledger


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


# --- segment sessions: each segment of a plan run on the worker as one session


SIGLIP = default_models().get("siglip2-pas")
PROFILE = SIGLIP.task_profile
# The fake model's operations with the catalog model's metrics, so the plan's KPI resolves as in production.
BINDING = SimpleNamespace(
    model=MODEL,
    profile=PROFILE,
    spec=SimpleNamespace(
        analyzer=ANALYZER,
        supports_epochs=True,
        metrics=SIGLIP.metrics,
        metric=SIGLIP.metric,
        failure_kinds=("miss_at_1",),
    ),
)
PLAN, REVISION = "plan-a", 1
WAIT_SECONDS = 10.0


class Site:
    """The plan's worker: its preflight check passes and its containers open; it records what it was asked."""

    def __init__(self, root, runner):
        self.root, self.context, self.model_store, self.compute = root, CvContext(None), None, None
        self.providers = SimpleNamespace(runs=runner.runs, artifacts=runner.artifacts, work=runner.workspace)
        self.execution = SimpleNamespace(root=root / "compute")
        self.jobs = root / "compute" / "jobs"  # its Job folders (the fake model's operations write none)
        self.checked, self.released = [], []

    def preflight(self, plan_id, project_id):
        self.checked.append(plan_id)
        return {"worker_id": "gpu-0", "sharing": "mounts"}

    def open(self, plan_id, project_id):
        return self

    def release(self, plan_id, session_state):
        self.released.append(session_state)


class Segments(SegmentSessions):
    """Segment sessions on the test's runner and fake model; the fixture's roles are what staging returns."""

    def __init__(self, site, runner, roles):
        super().__init__(site)
        self.runner, self.roles, self.staging = runner, roles, 0
        self.checked, self.refuse = 0, None  # the plan checks made; the error code they fail with

    def _runner(self, job, spec=None):
        return BoundRunner(self.runner, BINDING), self._site.providers

    def staged(self, job, bound, providers, control):
        self.staging += 1
        return None, self.roles, {}, {}

    def _check(self, job, staging, datasets, snapshots):
        """The plan's check on its staged data (``staging.check_plan``, tested with a real teacher in
        ``test_cv_runner_staging``): it passes unless the test sets ``refuse``."""
        self.checked += 1
        if self.refuse is not None:
            fail(self.refuse, "Task and metric/protocol must match the model binding")


@pytest.fixture
def sessions(plan, tmp_path):
    runner, envelope, calls = plan
    site = Site(tmp_path / "gears", runner)
    return Segments(site, runner, envelope.roles), site, envelope, calls


DATA_ROLES = ("proxy", "mining_pool", "benchmark")
DATA = {role: {"uri": f"/data/{role}"} for role in DATA_ROLES}


@pytest.fixture(autouse=True)
def dataset_folders(tmp_path, monkeypatch):
    """The plan's dataset folders in the prepared layout: a segment's session checks them on the
    gateway before it runs anything (``GearSessions._check_data``)."""
    folders = {role: {"uri": dataset_folder(tmp_path / "datasets", role)} for role in DATA_ROLES}
    monkeypatch.setitem(globals(), "DATA", folders)


def request(envelope, segment, after=(), **changes):
    """The CV service's request for one segment of the plan."""
    data = {role: dict(entry) for role, entry in DATA.items()}
    return {
        "plan_id": PLAN,
        "revision": REVISION,
        "segment": segment,
        "after": list(after),
        "binding": MODEL,
        "checkpoint": envelope.start,
        "config": {},
        "data": data,
        "kpi": {"objectives": [{"task": PROFILE, "metric": "retrieval_map", "target": 0.95}]},
        "methods": {},
        "budget": {},
        "ops": ["evaluate", "analyze", "mine", "train", "keep_best"],
        "rounds": 5,
        **changes,
    }


def ended(segments, segment, request_):
    """Submit one segment and wait for its session to end; its status."""
    job_id = segment_job_id(PLAN, REVISION, segment)
    segments.submit(job_id, request_)
    deadline = time.monotonic() + WAIT_SECONDS
    while not (status := segments.status(job_id)).state.terminal:
        assert time.monotonic() < deadline, "the segment's session did not end"
        time.sleep(0.01)
    return status


def test_a_segments_run_spec_pins_the_plans_workflow_id_and_version(sessions):
    """QAA-226 (US-090 AC4): a segment's run spec pins the plan's workflow as the Data Gear's did: its id
    and exact version, and for a composed one its ``workflow_ref``; a request naming none pins nothing."""
    segments, _, envelope, _ = sessions
    ended(segments, "baseline", request(envelope, BASELINE, workflow="deft_mining"))
    spec = segments._load(segment_job_id(PLAN, REVISION, "baseline"))["spec"]
    workflow = default_workflows().get("deft_mining")

    assert (spec["workflow"], spec["workflow_version"]) == ("deft_mining", workflow.version)
    assert "workflow_ref" not in spec


def test_segments_run_one_after_another_on_the_plans_open_containers(sessions):
    segments, site, envelope, calls = sessions
    status = ended(segments, "baseline", request(envelope, BASELINE))
    assert status.state is JobState.SUCCEEDED
    digest = segments.result(segment_job_id(PLAN, REVISION, "baseline"))["summary"]
    assert digest.splitlines()[0].startswith("segment_ended baseline · 1 of 1 steps succeeded")

    status = ended(segments, "round-1", request(envelope, round_segment(1), after=["baseline"]))
    assert status.state is JobState.SUCCEEDED
    job_id = segment_job_id(PLAN, REVISION, "round-1")
    assert segments.digest(job_id) == segments.result(job_id)["summary"]
    assert "3 rows mined" in segments.digest(job_id) and "kept the candidate" in segments.digest(job_id)
    # round 1 analysed the baseline's kept evaluation, and trained from the start weights
    assert [operation for operation, _ in calls] == ["evaluate", "analyze", "mine", "train", "evaluate"]
    trains = [request for operation, request in calls if operation == "train"]
    assert trains[0]["checkpoint"] == envelope.start
    # the plan's kept checkpoint: the baseline's after it, round 1's once it kept the candidate
    baseline = segments.kept(segment_job_id(PLAN, REVISION, "baseline"))
    assert (baseline["checkpoint"], baseline["step"]) == (dict(envelope.start), "baseline.eval")
    kept = segments.kept(job_id)
    trained = segments.step_result(job_id, "train")["checkpoint"]
    assert trained["uri"].startswith(WORKER_OBJECTS)  # where the worker wrote it, not on this host
    # this host's copy, which finish delivers
    objects = segments.runner.artifacts.root
    assert kept["checkpoint"] == {**trained, "uri": (objects / trained["sha256"]).as_uri()}
    assert kept["step"] == "round-1.best"
    # the data was staged once for the plan; the worker was checked before each segment and its
    # containers stay open until the plan closes them
    assert (segments.staging, segments.checked) == (1, 1)
    assert (site.checked, site.released) == ([PLAN, PLAN], [])
    segments.close([job_id])
    assert site.released == [SessionState.SUCCEEDED]


def test_before_any_round_the_kept_checkpoint_is_the_start_as_this_host_prepared_it(sessions):
    segments, _, envelope, _ = sessions
    ended(segments, "baseline", request(envelope, BASELINE))
    job_id = segment_job_id(PLAN, REVISION, "baseline")
    # a real request names the start checkpoint by its source; the plan's session prepared a copy of it
    record = segments._load(job_id)
    source = {"source": "hf://google/model@main", "file": "model.safetensors"}
    job = {**record["job"], "checkpoint": source}
    segments._save(job_id, {**record, "job": job, "prepared": {"checkpoint": envelope.start}})
    assert segments.kept(job_id)["checkpoint"] == envelope.start


def test_the_plans_rounds_are_recorded_as_the_run_record_reads_them(sessions):
    segments, _, envelope, _ = sessions
    names = ("baseline", "round-1", "round-2")
    job_ids = {name: segment_job_id(PLAN, REVISION, name) for name in names}
    ended(segments, "baseline", request(envelope, BASELINE))
    ended(segments, "round-1", request(envelope, round_segment(1), after=["baseline"]))
    # a segment's session keeps its steps' GPU and execution seconds (the fake operations ran no Job)
    record = segments._load(job_ids["round-1"])
    usage = {"gpu_by_step": {"gap": 60.0, "train": 120.0}, "execution_by_step": {"gap": 30.0, "train": 90.0}}
    segments._save(job_ids["round-1"], {**record, **usage})
    # round 2 has a generate step too (without a generator, its round mines and it makes nothing)
    ops = [*request(envelope, BASELINE)["ops"], "generate"]
    second = request(envelope, generating_round(2), after=["baseline", "round-1"], ops=ops)
    assert ended(segments, "round-2", second).state is JobState.SUCCEEDED

    assert segments.rounds(job_ids["baseline"]) == []  # no segment trained yet
    first, second = segments.rounds(job_ids["round-2"])
    # how long a round's generate step took: the wall seconds its run's step state keeps
    run = segments._run_of(segments._load(job_ids["round-2"]))
    assert second["action"]["generation_seconds"] == run["steps"]["generate"]["duration_seconds"] is not None
    assert first["action"]["generation_seconds"] is None  # round 1 has no generate step
    assert [first["iteration"], second["iteration"]] == [1, 2]
    # each round starts from the evaluation kept before it: the baseline's, then round 1's
    before = [r["effect"]["metric_before"]["retrieval_map"] for r in (first, second)]
    after = [r["effect"]["metric_after"]["retrieval_map"] for r in (first, second)]
    assert before == pytest.approx([0.5, 0.53]) and after == pytest.approx([0.53, 0.56])
    assert [r["effect"]["kept"] for r in (first, second)] == [True, True]
    # what each round mined, from how many failed queries, and trained on, with its epochs
    assert [r["action"]["selected"] for r in (first, second)] == [3, 3]
    assert [r["action"]["seeds"] for r in (first, second)] == [2, 2]
    assert [r["action"]["training_rows"] for r in (first, second)] == [3, 6]
    assert [r["action"]["epochs"] for r in (first, second)] == [3, 3]
    assert first["root_causes"]["analyzed_queries"] == 10
    assert first["root_causes"]["failures"][0]["failing"] == 2
    assert first["cost"] == {"gpu_seconds": 180.0, "execution_seconds": 120.0}


def test_a_round_records_the_gpus_its_budget_counted_on_its_worker(sessions):
    """The run record's GPU-hours by round are its execution hours times them (``run_record._hours``)."""
    segments, _, envelope, _ = sessions
    ended(segments, "baseline", request(envelope, BASELINE))
    ended(segments, "round-1", request(envelope, round_segment(1), after=["baseline"]))
    assert "gpus" not in segments.rounds(segment_job_id(PLAN, REVISION, "round-1"))[0]["cost"]  # wall time
    job_id = segment_job_id(PLAN, REVISION, "round-1")
    record = segments._load(job_id)
    segments._save(job_id, {**record, "job": {**record["job"], "budget_gpus": 4}})

    ended(segments, "round-2", request(envelope, round_segment(2), after=["baseline", "round-1"]))

    first, second = segments.rounds(segment_job_id(PLAN, REVISION, "round-2"))
    assert first["cost"]["gpus"] == 4 and "gpus" not in second["cost"]


def test_the_plan_delivers_the_kept_trainings_files_and_its_last_gap_report(sessions):
    segments, _, envelope, _ = sessions
    ended(segments, "baseline", request(envelope, BASELINE))
    ended(segments, "round-1", request(envelope, round_segment(1), after=["baseline"]))
    second = request(envelope, round_segment(2, previous=True), after=["baseline", "round-1"])
    ended(segments, "round-2", second)
    job_id = segment_job_id(PLAN, REVISION, "round-2")
    made = segments.made(job_id, segments.kept(job_id))
    # the kept training's resume file, this host's copy of it
    resume = segments.step_result(job_id, "train")["artifacts"]["resume.ckpt"]
    assert resume["uri"].startswith(WORKER_OBJECTS)
    assert made["training/resume.ckpt"] == (segments.runner.artifacts.root / resume["sha256"]).as_uri()
    # the last gap analysis, written into round 2's run workspace, which cleaning the ended plan removes
    report = Path(urlparse(made["gap_report"]).path)
    assert json.loads(report.read_text()) == segments.step_result(job_id, "gap")
    assert report.parent.name == segments._run_of(segments._load(job_id))["id"]
    assert "root_cause_ledger" not in made  # its gap analysis wrote no ledger
    # the baseline trained and analysed nothing
    baseline = segment_job_id(PLAN, REVISION, "baseline")
    assert segments.made(baseline, segments.kept(baseline)) == {}


def test_the_plan_delivers_the_root_cause_ledger_its_last_gap_analysis_wrote(sessions, monkeypatch):
    segments, _, envelope, _ = sessions
    monkeypatch.setitem(globals(), "LEDGER", GENERATE_SHOES)
    ended(segments, "baseline", request(envelope, BASELINE))
    ended(segments, "round-1", request(envelope, round_segment(1), after=["baseline"]))
    job_id = segment_job_id(PLAN, REVISION, "round-1")

    made = segments.made(job_id, segments.kept(job_id))

    # this host's cached copy of it, which finish copies into the delivery folder
    ledger = segments.step_result(job_id, "gap")["provenance"]["ledger"]
    assert made["root_cause_ledger"] == (segments.runner.artifacts.root / ledger["sha256"]).as_uri()
    assert json.loads(Path(urlparse(made["root_cause_ledger"]).path).read_text()) == GENERATE_SHOES


def test_a_refused_segment_fails_with_every_reason_and_runs_nothing(sessions):
    segments, site, envelope, calls = sessions
    segment = {
        "segment": "peek",
        "steps": [
            {"id": "eval", "op": "evaluate", "in": {"checkpoint": "@start", "dataset": "role:benchmark"}},
            {"id": "best", "builtin": "keep_best", "in": {"candidate": "@nowhere"}},
        ],
    }
    status = ended(segments, "peek", request(envelope, segment))
    assert (status.state, status.error_code) == (JobState.FAILED, "segment_refused")
    assert "benchmark" in status.error and "@nowhere" in status.error
    assert calls == [] and site.released == [SessionState.FAILED]
    digest = segments.digest(segment_job_id(PLAN, REVISION, "peek"))
    assert digest.startswith("segment_failed peek · no step ran · segment_refused: Segment refused:")


def test_a_plan_that_fails_its_check_runs_no_step_and_is_checked_again_next_time(sessions):
    segments, site, envelope, calls = sessions
    segments.refuse = ErrorCode.INCOMPATIBLE_OBJECTIVE
    status = ended(segments, "baseline", request(envelope, BASELINE))
    assert (status.state, status.error_code) == (JobState.FAILED, "incompatible_objective")
    assert calls == [] and site.released == [SessionState.FAILED]
    digest = segments.digest(segment_job_id(PLAN, REVISION, "baseline"))
    assert digest.startswith("segment_failed baseline · no step ran · incompatible_objective:")
    # nothing of the plan's staging was saved: its next first segment stages and checks it again
    segments.refuse = None
    status = ended(segments, "baseline-2", request(envelope, {**BASELINE, "segment": "baseline-2"}))
    assert status.state is JobState.SUCCEEDED
    assert (segments.staging, segments.checked) == (2, 2)


def test_a_failed_step_ends_the_segment_with_its_error_and_stops_the_containers(sessions):
    segments, site, envelope, _ = sessions
    broken = segments.runner.artifacts.put_json({"no": "samples"})
    status = ended(segments, "baseline", request(envelope, BASELINE, checkpoint=broken))
    assert status.state is JobState.FAILED
    digest = segments.digest(segment_job_id(PLAN, REVISION, "baseline"))
    assert digest.splitlines()[0].startswith("segment_failed baseline · 0 of 1 steps succeeded")
    assert "eval     evaluate   failed: KeyError: 'samples'" in digest
    assert site.released == [SessionState.FAILED]


def test_a_steps_method_is_over_the_plans_and_an_unknown_earlier_segment_is_refused(sessions):
    segments, _, envelope, _ = sessions
    plan_methods = {"gap_analysis": {"name": "astra_attribute", "params": {"verify": False, "max_calls": 50}}}
    ended(segments, "baseline", request(envelope, BASELINE, methods=plan_methods))
    segment = {
        "segment": "gap-only",
        "steps": [
            {
                "id": "gap",
                "op": "analyze",
                "method": "astra_attribute",
                "params": {"max_calls": 20},
                "in": {"evaluation": "@best.eval"},
            }
        ],
    }
    status = ended(segments, "gap-only", request(envelope, segment, after=["baseline"], methods=plan_methods))
    assert status.state is JobState.SUCCEEDED
    record = segments._load(segment_job_id(PLAN, REVISION, "gap-only"))
    params = record["spec"]["methods"]["gap_analysis"]["params"]
    assert (params["verify"], params["max_calls"]) == (False, 20)  # the plan's, the step's over them
    assert params["base_url"]  # Astra's endpoint pinned for the worker

    status = ended(segments, "orphan", request(envelope, {**segment, "segment": "orphan"}, after=["round-9"]))
    assert (status.state, status.error_code) == (JobState.FAILED, "invalid_arguments")
    assert "no earlier segment round-9" in status.error


def test_cleaning_with_a_size_limit_keeps_the_small_evidence_of_what_ran(sessions, tmp_path):
    """With ``limit``, only what is larger goes: every Job output, cached object and step file up to it stays
    as the evidence of what ran (QAB-049/062/115: manifests and the files they list; QAB-035/058: step
    receipts and the objects they name; QAA-156/242: gap reports), a Job's manifest only when every file it
    lists stayed, a step receipt only when every object it names stayed."""
    segments, site, envelope, _ = sessions
    ended(segments, "baseline", request(envelope, BASELINE))
    ended(segments, "round-1", request(envelope, round_segment(1), after=["baseline"]))
    job_ids = [segment_job_id(PLAN, REVISION, name) for name in ("baseline", "round-1")]
    runner, objects = segments.runner, segments.runner.artifacts.root
    kept = segments.kept(job_ids[-1])["checkpoint"]
    before = {path.name: path.stat().st_size for path in objects.iterdir()}
    limit = sorted(before.values())[len(before) // 2]
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "image.jpg").write_text("pixels")
    small, large = site.jobs / f"{PLAN}.r{REVISION}.small", site.jobs / f"{PLAN}.r{REVISION}.large"
    for folder, listed in ((small, ["metrics.json"]), (large, ["metrics.json", "model.pt"])):
        job_folder(folder, dataset)
        (folder / "job.json").write_text(json.dumps({"operation": "evaluate"}))
        (folder / "outputs" / "metrics.json").write_text("{}")
        (folder / "outputs" / "model.pt").write_bytes(b"w" * (limit + 1))
        entries = [{"path": name, "sha256": "0" * 64} for name in listed]
        (folder / "outputs" / "manifest.json").write_text(json.dumps({"files": entries}))

    segments.clean(job_ids, [kept["uri"]], limit)

    held = {path.name for path in objects.iterdir()}
    # the kept checkpoint and every cached object up to the limit stay; some larger one went
    assert kept["sha256"] in held
    assert all(name in held for name, size in before.items() if size <= limit)
    assert any(name not in held for name, size in before.items() if size > limit)
    # each Job keeps its request, result, log, progress and small outputs; its large output and links go,
    # and a manifest that lists a removed file goes with it
    assert files(small) == [
        "job.json",
        "outputs/manifest.json",
        "outputs/metrics.json",
        "outputs/operation.log",
        "outputs/result.json",
        "progress.jsonl",
    ]
    assert "outputs/manifest.json" not in files(large) and "outputs/metrics.json" in files(large)
    assert (dataset / "image.jpg").read_text() == "pixels"
    # every step receipt left names only objects the cache still holds, and some are left
    receipts = list(runner.workspace.rglob("receipt.json"))
    assert receipts
    for receipt in receipts:
        named = re.findall(r'"sha256": "([0-9a-f]{64})"', receipt.read_text())
        assert all((objects / sha).is_file() for sha in named), receipt


def job_folder(folder, dataset):
    """A Job folder as the worker leaves it: its result, log and progress, a model file, scratch files
    and links into the user's dataset."""
    for name in (
        "outputs/result.json",
        "outputs/operation.log",
        "progress.jsonl",
        "outputs/model.pt",
        "scratch/deep/x.bin",
    ):
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(name)
    (folder / "inputs").mkdir()
    (folder / "inputs" / "pool").symlink_to(dataset, target_is_directory=True)
    (folder / "inputs" / "image.jpg").symlink_to(dataset / "image.jpg")


def files(folder):
    return sorted(
        (Path(top) / name).relative_to(folder).as_posix()
        for top, folders, names in os.walk(folder)
        for name in [*names, *(name for name in folders if (Path(top) / name).is_symlink())]
    )


def test_cleaning_an_ended_plan_removes_only_what_it_alone_made(sessions, tmp_path):
    segments, site, envelope, _ = sessions
    ended(segments, "baseline", request(envelope, BASELINE))
    ended(segments, "round-1", request(envelope, round_segment(1), after=["baseline"]))
    job_ids = [segment_job_id(PLAN, REVISION, name) for name in ("baseline", "round-1")]
    runner, objects = segments.runner, segments.runner.artifacts.root
    kept = segments.kept(job_ids[-1])["checkpoint"]
    mined = segments.step_result(job_ids[-1], "mine")["training_manifest"]
    predictions = segments.step_result(job_ids[-1], "eval")["predictions"]
    run_ids = [path.parent.name for path in (runner.runs.root / RUNS_DIR).glob(f"*/{RUN_FILE}")]
    assert len(run_ids) == 2 and any((runner.workspace / run_id).is_dir() for run_id in run_ids)
    # another plan's session names round 1's predictions and its staged data names the proxy set
    other = site.root / SESSIONS_DIR / "data_gear" / "plan-b.r1.json"
    other.parent.mkdir(parents=True)
    other.write_text(json.dumps({"job": {"plan_id": "plan-b"}, "evaluation": {"predictions": predictions}}))
    staged = site.root / SESSIONS_DIR / "segments" / "staged" / "plan-b.1.json"
    staged.write_text(json.dumps({"datasets": {"proxy": envelope.roles["proxy"]}}))
    # the plan's Job folder links the user's dataset; another plan's Job folder is not the plan's
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "image.jpg").write_text("pixels")
    job_folder(site.jobs / f"{PLAN}.r{REVISION}.abc", dataset)
    (site.jobs / "plan-b.r1.def" / "outputs").mkdir(parents=True)
    (site.jobs / "plan-b.r1.def" / "outputs" / "model.pt").write_text("plan b's model")

    removed = segments.clean(job_ids, [kept["uri"]])

    held = {path.name for path in objects.iterdir()}
    # the kept checkpoint, the start checkpoint and what another plan names stay; the rest goes
    assert {kept["sha256"], envelope.start["sha256"], predictions["sha256"]} <= held
    assert envelope.roles["proxy"]["sha256"] in held
    assert mined["sha256"] not in held
    assert envelope.roles["mining_pool"]["sha256"] not in held
    assert removed["objects"] > 0 and removed["bytes"] > 0
    # the Job folder keeps its result, log and progress; links go, never what they point to
    assert files(site.jobs / f"{PLAN}.r{REVISION}.abc") == [
        "outputs/operation.log",
        "outputs/result.json",
        "progress.jsonl",
    ]
    assert (dataset / "image.jpg").read_text() == "pixels"
    assert (site.jobs / "plan-b.r1.def" / "outputs" / "model.pt").is_file()
    assert removed["job_files"] == 4
    # the runs' step workspaces go; their records and the sessions' stay (the CV service saved each
    # segment's digest when it ended)
    assert not any((runner.workspace / run_id).exists() for run_id in run_ids)
    assert removed["workspaces"] == len(run_ids)
    assert all((runner.runs.root / RUNS_DIR / run_id / RUN_FILE).is_file() for run_id in run_ids)
    assert all(segments.status(job_id).state is JobState.SUCCEEDED for job_id in job_ids)
    # a second clean finds nothing left
    nothing = {"objects": 0, "job_files": 0, "workspaces": 0, "bytes": 0}
    assert segments.clean(job_ids, [kept["uri"]]) == nothing
