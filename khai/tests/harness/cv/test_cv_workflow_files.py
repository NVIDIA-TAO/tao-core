# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The workflow files that KHAI ships with the ``deft`` skill, from start to end.

Every part is KHAI's own: the files, the step cards, the compile step, the engine, the worker service and the
program in the container (``khai-op``). Only the model is made up (``worker_image``): its score is 0.5, and
0.01 more for each row that it was trained on.
"""

import pytest
from container_support import benches
from cv_bench_support import HATS, KEYS, CvBench, machine
from cv_plan_support import workflow_file
from workflow_support import RTX

from khai.core.workflow.names import RunState

SMALL = ("proxy", "mining_pool")  # the data of a plan without a test set
MINING_LOOP = ("deft", "benchmark", "generate")  # its workflow file


@pytest.fixture
def cv_site(tmp_path, monkeypatch):
    """Makes sites that run CV workflow files (``CvBench``)."""
    for name in KEYS:
        monkeypatch.setenv(name, f"the value of {name}")
    with benches(tmp_path, CvBench, machine) as make:
        yield make


def failures(site):
    """What went wrong, for the message of an assertion."""
    return {str(one.key): dict(one.error) for one in site.store.tries("run-1") if one.error}


def score(evaluation):
    """The metric that the target of the plan is about."""
    return evaluation["metrics"]["retrieval_map"]


def test_the_whole_loop_mines_generates_and_trains_on_the_rows_of_all_rounds(cv_site):
    site = cv_site()
    plan = site.plan(chosen=site.methods("astra_attribute", generates=True))
    run = site.drive(plan, workflow_file())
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
    assert ledger["rounds"] == [{"round": 1, "pool_used": 0.0}, {"round": 2, "pool_used": 0.25}]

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
