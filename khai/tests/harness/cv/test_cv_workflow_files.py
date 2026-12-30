# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The workflow files that KHAI ships for the Data Gear and the Model Gear, from start to end.

Every part is KHAI's own: the files, the step cards, the compile step, the engine, the worker service and the
program in the container (``khai-op``). Only the model is made up (``worker_image``): its score is 0.5, and
0.01 more for each row that it was trained on.
"""

import pytest
from container_support import all_ways
from cv_bench_support import HATS, machine
from cv_plan_support import at_most, copy_plan, workflow_file
from workflow_support import A100, RTX, until

from khai.core.cv.container import Exit
from khai.core.workflow.names import RunState
from khai.harness.cv.formats import COPY, TRIED, json_formats

SMALL = ("proxy", "mining_pool")  # the data of a plan without a test set
MINING_LOOP = ("data-gear", "benchmark", "generate", "review")  # its workflow file


def failures(site):
    """What went wrong, for the message of an assertion."""
    return {str(one.key): dict(one.error) for one in site.store.tries("run-1") if one.error}


def score(evaluation):
    """The metric that the target of the plan is about."""
    return evaluation["metrics"]["retrieval_map"]


def test_the_whole_loop_mines_generates_and_trains_on_the_rows_of_all_rounds(cv_site):
    site = cv_site()
    plan = site.plan(chosen=site.methods("astra_attribute", generates=True))
    # test_cv_plans_review has loops with a review
    run = site.drive(plan, workflow_file("data-gear", "review"))
    assert (run.state, run.reason) == (RunState.ENDED, "max_rounds"), failures(site)

    # the first round has no history, so it only mines; the second one does both
    ran = ("gap", "route", "mine", "generate", "collect", "train", "evaluate", "keep")
    states = site.states()
    assert {name: state for name, state in states.items() if state != "succeeded"} == {
        "rounds.generate#1": "skipped"
    }
    before = {"proxy", "pool", "benchmark", "disjoint", "baseline", "target"}
    assert {name for name in states if "#" not in name} == before
    assert {name for name in states if "#" in name} == {f"rounds.{one}#{n}" for one in ran for n in (1, 2)}

    # p1 shows someone who is in the test set, so no round picks it; and no round picks a row again
    first, second = site.request("rounds.mine#1"), site.request("rounds.mine#2")
    test_set = site.outputs("benchmark")["dataset"]["sha256"]
    assert [one["sha256"] for one in first["heldout"]] == [test_set]
    assert (first["exclude"], second["exclude"]) == ([], [["p2", "p3", "p4"]])
    made = [f"round-2-RC-02-{number}" for number in (0, 1)]
    assert run.delivered["rows"]["selection"]["sample_ids"] == ["p2", "p3", "p4", "p5", "p6", "p7"]
    assert [one["sample_ids"] for one in run.delivered["rows"]["generated"]] == [made]

    # every round trains the start model, and the best model is the one with the most rows
    for name in ("rounds.train#1", "rounds.train#2"):
        assert site.request(name)["checkpoint"]["sha256"] == site.start_model["sha256"]
    assert score(run.delivered["baseline"]) == 0.5
    assert score(run.delivered["best"]) == 0.58
    assert run.delivered["best"]["checkpoint"] == site.outputs("rounds.train#2")["checkpoint"]

    # the gap analysis remembers the rounds, and what part of the pool they had used
    ledger = site.objects.read_json(run.delivered["ledger"])
    assert [(one["round"], one["pool_used"]) for one in ledger["rounds"]] == [(1, 0.0), (2, 0.25)]

    # the test set: both models, and only after the loop
    assert site.engine.score("run-1").state is RunState.ENDED, failures(site)
    assert score(site.outputs("best-on-benchmark")["evaluation"]) == 0.58
    assert score(site.outputs("start-on-benchmark")["evaluation"]) == 0.5
    assert site.job("best-on-benchmark")["stage"] == "final_benchmark"
    assert site.job("rounds.evaluate#2")["stage"] == "run"


@pytest.mark.parametrize(
    ("model", "reason", "rounds", "best"),
    [
        ({"base": 0.9}, "target_met", 0, 0.9),
        ({"gain": 0.12}, "target_met", 1, 0.86),
        ({"gain": -0.01}, "no_gain", 1, 0.5),
        ({"groups": []}, "no_failures", 1, 0.5),
        ({"groups": [{**HATS, "kind": "nobody.knows"}]}, "needs_review", 1, 0.5),
        ({"mines": 100}, "no_data_left", 2, 0.62),
        ({}, "max_rounds", 2, 0.56),
    ],
    ids=[
        "start model is good enough",
        "target met",
        "no gain",
        "no failures",
        "review",
        "no rows left",
        "rounds",
    ],
)
def test_when_the_loop_stops_and_which_model_it_hands_on(cv_site, model, reason, rounds, best):
    site = cv_site(model=model)
    run = site.drive(site.plan(roles=SMALL, chosen=site.methods()), workflow_file(*MINING_LOOP))
    assert (run.state, run.reason) == (RunState.ENDED, reason), failures(site)
    assert len(site.store.rounds("run-1")) == rounds
    assert score(run.delivered["best"]) == best
    assert score(run.delivered["baseline"]) == model.get("base", 0.5)


def test_score_only(cv_site):
    site = cv_site()
    run = site.drive(site.plan(roles=("proxy",)), workflow_file("score-only"))
    assert run.state is RunState.ENDED, failures(site)
    assert set(run.delivered) == {"baseline"}
    assert score(run.delivered["baseline"]) == 0.5


@all_ways
def test_a_running_job_says_how_far_it_is_and_ends_when_it_is_asked_to(cv_site, storage):
    site = cv_site(machine(shared=not storage), storage=storage, site={"news_seconds": 0.05})
    site.docker().failures["baseline.r0"] = [{"goes_on": True}]
    site.start(site.plan(roles=("proxy",)), workflow_file("score-only"))

    def progress():
        steps = {one["step"]: one for one in site.engine.status("run-1")["steps"]}
        return steps["baseline"].get("progress")

    with site.background() as ended:
        until(progress, "the Job says how far it is")
        seen = progress()
        site.engine.stop("run-1")
    assert (seen["phase"], seen["of"], seen["metrics"]) == ("work", 1_000_000, {"loss": 0.5})
    assert ended[0].state is RunState.CANCELLED and site.states()["baseline"] == "cancelled"
    programs = list(site.docker().programs.values())
    assert programs[-1]["process"].wait(20) == Exit.CANCELLED
    assert (site.step_folder("baseline") / "log.txt").read_text().endswith("exit 10\n")


def test_gap_only(cv_site):
    site = cv_site()
    plan = site.plan(roles=("proxy",), chosen=site.methods("astra_attribute"))
    run = site.drive(plan, workflow_file("gap-only"))
    assert run.state is RunState.ENDED, failures(site)
    assert set(run.delivered) == {"baseline", "gaps"}
    found = [failure["slice"] for failure in run.delivered["gaps"]["failures"]]
    assert found == ["accessory=black hat", "accessory=black bag"]
    # an analysis outside a loop is no round, so nothing about rounds is in its request
    assert set(site.request("gap").get("options", {})) == {"vocab_dir"}


def test_mining_only_on_a_worker_elsewhere(cv_site):
    """The worker has none of the site's folders: everything goes through the object storage."""
    site = cv_site(machine("far", shared=False, here=False), storage=True)
    run = site.drive(site.plan(chosen=site.methods()), workflow_file("mining-only"))
    assert run.state is RunState.ENDED, failures(site)
    assert set(run.delivered) == {"baseline", "gaps", "rows"}
    rows = run.delivered["rows"]
    assert rows["sample_ids"] == ["p2", "p3", "p4"]
    picked = site.objects.path(site.objects.held(rows["training_manifest"]["sha256"], "x")).read_text()
    assert [line.split('"sample_id":')[1].split('"')[1] for line in picked.splitlines()] == rows["sample_ids"]


def test_train_only_on_two_gpus(cv_site):
    site = cv_site(machine("w1", RTX, RTX))
    plan = site.plan(roles=("proxy", "training", "benchmark"), gpus=2, values={"epochs": 3})
    run = site.drive(plan, workflow_file("train-only"))
    assert run.state is RunState.ENDED, failures(site)
    asked, config = site.request("train"), site.job("train")["payload"]["config"]
    assert (asked["epochs"], config["train"]["num_gpus"], config["train"]["gpu_ids"]) == (3, 2, [0, 1])
    assert set(run.delivered) == {"baseline", "best"}
    assert score(run.delivered["best"]) == 0.55
    assert site.engine.score("run-1").state is RunState.ENDED, failures(site)
    assert score(site.outputs("best-on-benchmark")["evaluation"]) == 0.55


def test_a_job_that_fails_says_why_in_its_own_words_and_can_be_repeated(cv_site):
    site = cv_site()
    site.docker().failures = {
        "gap.r0": [{"code": "vlm_rate_limited", "message": "The vision model is busy"}],
        "baseline.r0": [{"code": "op_failed", "message": "CUDA out of memory"}, {"killed": True}],
    }
    plan = site.plan(roles=("proxy",))
    run = site.drive(plan, workflow_file("gap-only"))
    assert run.state is RunState.ATTENTION
    error = site.error("baseline")
    assert (error["cause"], error["message"]) == ("program_error", "CUDA out of memory (op_failed)")
    kept = site.step_folder("baseline") / "job" / "operation.log"
    assert "exit 20" in kept.read_text()

    site.engine.retry("run-1")
    assert site.engine.advance("run-1").state is RunState.ATTENTION
    assert site.error("baseline")["cause"] == "killed"

    # the card repeats a step by itself when a server had too much to do
    site.engine.retry("run-1")
    run = site.engine.advance("run-1")
    assert run.state is RunState.ENDED, failures(site)
    assert [one.key.attempt for one in site.store.tries("run-1") if one.key.step == "gap"] == [1, 2]


# ---- small copies of a model -------------------------------------------------------------------------------
def copies(site, *precisions, target=0.5, latency_ms=None, reads=True, **changes):
    """The ready file of the Model Gear, run after a Data Gear whose best model scores 0.56. The FP16 copy
    takes 8 ms and scores 0.559, the INT8 copy 4 ms and 0.54."""
    limits = (at_most("latency_ms", latency_ms),) if latency_ms else ()
    objective = {"task": "embedding.retrieval.v1", "metric": "retrieval_map", "direction": "maximize"}
    values = {"target": {"objectives": [{**objective, "target": target}]}}
    plan = site.plan(*precisions, make=copy_plan, limits=limits, values=values, **changes)
    document = workflow_file("model-gear", *([] if reads else ["pool"]))
    return site.drive(plan, document, handed=site.trained())


def tried(run):
    """The precisions that were tried, each with what the copy missed."""
    return {one["precision"]: one["misses"] for one in run.delivered["tried"]["copies"]}


def test_the_first_small_copy_that_meets_everything_is_taken(cv_site):
    """The engine is built and measured on the worker with the GPU that the model will run on."""
    site = cv_site(machine("w1", RTX), machine("w2", A100))
    run = copies(site, latency_ms=5, deployment={"device": "a100", "gpu_type": "A100"})
    assert (run.state, run.reason) == (RunState.ENDED, "target_met"), failures(site)
    assert tried(run) == {"fp16": ["latency_ms"], "int8": []}
    best = run.delivered["best"]
    assert (best["precision"], score(best["evaluation"])) == ("int8", 0.54)
    assert best["checkpoint"] == best["evaluation"]["checkpoint"]
    assert best["measurement"]["measured"]["latency_ms"] == 4
    for name, form in (("best", COPY), ("tried", TRIED)):
        json_formats()[form](run.delivered[name])  # they have the form that the card promises

    where = {one.key.step: one.worker_id for one in site.store.tries("run-1") if one.key.round == 1}
    assert (where["ladder.compile"], where["ladder.measure"]) == ("w2", "w2")
    first, second = site.request("ladder.quantize#1"), site.request("ladder.quantize#2")
    assert first["checkpoint"] == second["checkpoint"]  # never a copy of a copy
    assert not first.keys() & {"calibration", "calibration_role"}
    assert second["calibration_role"] == "mining_pool"

    # the test set: the copy that is taken, the model that it was made from and the start model
    assert site.engine.score("run-1").state is RunState.ENDED, failures(site)
    scores = {
        id: score(site.outputs(f"{id}-on-benchmark")["evaluation"]) for id in ("small", "trained", "start")
    }
    assert scores == {"small": 0.54, "trained": 0.56, "start": 0.5}


@pytest.mark.parametrize(
    ("precisions", "wants", "reason", "found"),
    [
        (("fp16", "int8"), {"latency_ms": 10}, "target_met", {"fp16": []}),
        (("fp16", "int8"), {}, "target_met", {"fp16": []}),
        (("fp16",), {"latency_ms": 5, "reads": False}, "no_fit", {"fp16": ["latency_ms"]}),
        (
            ("fp16", "int8"),
            {"latency_ms": 5, "target": 0.56},
            "no_fit",
            {"fp16": ["retrieval_map", "latency_ms"]},
        ),
        (
            ("fp16", "int8"),
            {"latency_ms": 5, "target": 0.55},
            "no_fit",
            {"fp16": ["latency_ms"], "int8": ["retrieval_map"]},
        ),
    ],
    ids=["fast enough", "no limit", "too slow, no other", "lost too much", "the smaller one lost too much"],
)  # fmt: skip
def test_when_the_ladder_stops(cv_site, precisions, wants, reason, found):
    site = cv_site()
    run = copies(site, *precisions, **wants)
    assert (run.state, run.reason) == (RunState.ENDED, reason), failures(site)
    assert tried(run) == found
    assert ("best" in run.delivered) == (reason == "target_met")
    if reason == "no_fit":  # there is no copy to score, so the test set is read for the other models only
        site.engine.score("run-1")
        assert site.states()["small-on-benchmark"] == "skipped"
        assert score(site.outputs("trained-on-benchmark")["evaluation"]) == 0.56
