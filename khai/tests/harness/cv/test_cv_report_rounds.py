# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The rounds of a workflow run for the plan's report (``khai.harness.cv.report.rounds.RunRounds``).

The runs are real ones of the engine, with KHAI's own steps and a made-up model (``worker_image``): its score
is 0.5, and 0.01 more for each row that it was trained on. The model fails on three queries: two of the group
``accessory=black hat``, which the analysis always advises to mine for, and one of ``accessory=black bag``,
for which it advises to generate from the second round on.
"""

from dataclasses import replace

import pytest
import yaml
from cv_bench_support import BAGS, HATS, machine
from cv_plan_support import at_most, copy_plan, inner, workflow_file
from workflow_support import RTX

from khai.core.workflow.names import RunState
from khai.harness.cv.report.rounds import RunRounds

SMALL = ("proxy", "mining_pool")  # the data of a plan without a test set
MINING_LOOP = ("data-gear", "benchmark", "generate", "review")  # its workflow file


def rounds_of(site, run):
    return RunRounds(site.store, site.objects).of(run)


def test_each_round_of_the_loop_with_what_it_found_did_and_brought(cv_site):
    site = cv_site()
    plan = site.plan(chosen=site.methods("astra_attribute", generates=True), values={"epochs": 3})
    run = site.drive(plan, workflow_file("data-gear", "review"))
    first, second = rounds_of(site, run)
    assert (first["iteration"], second["iteration"]) == (1, 2)

    # round 1 mines for all failures; round 2 generates for the bags and mines for the hats
    shown = ("choice", "choice_causes", "seeds", "selected", "generated", "epochs")
    assert [[one["action"][name] for name in shown] for one in (first, second)] == [
        [["mine"], [], 3, 3, 0, 3],
        [["mine", "generate"], ["accessory=black bag"], 2, 3, 2, 3],
    ]
    # every round trains on the rows of all rounds so far
    shown = ("training_rows", "trained_rows", "trained_synthetic")
    assert [[one["action"][name] for name in shown] for one in (first, second)] == [[3, 3, 0], [6, 8, 2]]
    assert first["action"]["generation_seconds"] is None and second["action"]["generation_seconds"] > 0
    assert (first["action"]["method"], first["action"]["top_k"]) == ("knn_embedding", 25)

    # each round starts from the best model so far
    metric = "retrieval_map"
    scores = [
        [one["effect"][name][metric] for name in ("metric_before", "metric_after")] for one in (first, second)
    ]
    assert scores == [[0.5, 0.53], [0.53, 0.58]]
    assert first["effect"]["map_change"] == {"change": pytest.approx(0.03), "ci95": 0.0, "of": 6}
    assert [one["effect"]["kept"] for one in (first, second)] == [True, True]
    assert first["effect"]["miss_at_1_before"] == {"missed": 3, "of": 6}

    # the failure groups, as they were before and after the round
    hats, bags = first["root_causes"]["failures"]
    assert (hats["group"], hats["failing"], hats["of"], hats["examples"]) == (
        "accessory=black hat",
        2,
        6,
        ["q1", "q2"],
    )
    assert bags["group_map"] == {"before": 0.5, "after": 0.53, "of": 1}
    assert first["root_causes"]["analyzed_queries"] == 6

    # the rounds used no more GPU time than the run, which also scored the start model
    used = sum(one["cost"]["gpu_hours"] for one in (first, second)) * 3600
    assert 0 < used < site.store.gpu_seconds("plan-7f3a91")


def test_a_round_that_generates_for_a_failure_type_says_so(cv_site):
    """astra_discover names its groups after what goes wrong. The images are made through the attribute group
    that the failures violate, and the report speaks of the type."""
    site = cv_site()
    plan = site.plan(chosen=site.methods("astra_discover", generates=True))
    first, second = rounds_of(site, site.drive(plan, workflow_file("data-gear", "review")))
    found = [one["group"] for one in first["root_causes"]["failures"]]
    assert found == ["Wrong black hat", "Wrong black bag"]
    shown = ("choice", "choice_causes", "seeds", "selected", "generated")
    assert [[one["action"][name] for name in shown] for one in (first, second)] == [
        [["mine"], [], 3, 3, 0],
        [["mine", "generate"], ["Wrong black bag"], 2, 3, 2],
    ]


def test_why_the_loop_ended_with_a_round(cv_site):
    site = cv_site(model={"gain": -0.01})
    run = site.drive(site.plan(roles=SMALL, chosen=site.methods()), workflow_file(*MINING_LOOP))
    (only,) = rounds_of(site, run)
    assert (only["effect"]["kept"], only["effect"]["check"]["cause"]) == (False, "no_gain")
    assert only["action"]["generated"] is None  # the file has no step that generates


def test_a_kind_of_failure_that_no_rule_covers_is_named(cv_site):
    site = cv_site(model={"groups": [HATS, {**BAGS, "kind": "nobody.knows"}]})
    run = site.drive(site.plan(roles=SMALL, chosen=site.methods()), workflow_file(*MINING_LOOP))
    assert run.reason == "needs_review"
    (only,) = rounds_of(site, run)
    assert only["effect"]["check"] == {
        "cause": "needs_review",
        "reasons": ["no rule for the failures of the kind nobody.knows"],
    }
    # a person has to look at the failures, and the round has not sent them anywhere
    failures = [(one["kind"], one["group"]) for one in only["root_causes"]["failures"]]
    assert failures == [("attribute.violation", HATS["name"]), ("nobody.knows", BAGS["name"])]
    assert (only["action"]["choice"], only["action"]["selected"]) == (None, None)


def test_a_round_that_found_no_failure_says_that_it_has_looked(cv_site):
    site = cv_site(model={"groups": []})
    run = site.drive(site.plan(roles=SMALL, chosen=site.methods()), workflow_file(*MINING_LOOP))
    (only,) = rounds_of(site, run)
    causes = only["root_causes"]
    assert (causes["failures"], causes["analyzed_queries"], only["action"]["choice"]) == ([], 6, None)


def test_an_analysis_after_a_training_explains_nothing_of_it(cv_site):
    site = cv_site()
    document = workflow_file("train-only")
    looks = {"id": "gap", "uses": "data-gear/analyze", "inputs": {"evaluation": "${steps.keep.outputs.best}"}}
    document["steps"].append(looks)
    run = site.drive(site.plan(roles=("proxy", "training", "benchmark")), document)
    assert run.state is RunState.ENDED
    (only,) = rounds_of(site, run)
    assert (only["root_causes"]["failures"], only["root_causes"]["analyzed_queries"]) == ([], None)


def test_a_round_that_was_cut_short_shows_what_was_done_in_it(cv_site):
    site = cv_site()
    site.docker().failures = {"rounds.train.r2": [{"code": "op_failed", "message": "out of memory"}]}
    run = site.drive(site.plan(roles=SMALL, chosen=site.methods()), workflow_file(*MINING_LOOP))
    assert run.state is RunState.ATTENTION
    first, second = rounds_of(site, run)
    assert (first["effect"]["kept"], second["effect"]["kept"]) == (True, None)
    assert (second["action"]["selected"], second["action"]["trained_rows"]) == (3, None)
    assert (second["effect"]["metric_before"]["retrieval_map"], second["effect"]["metric_after"]) == (
        0.53,
        {},
    )
    # while the run goes on, only the rounds that are over are shown
    assert rounds_of(site, replace(run, state=RunState.RUNNING)) == [first]


def test_a_round_that_ran_with_an_earlier_workflow_file(cv_site):
    """The supervisor gave the mining step another name in the middle of the run."""
    site = cv_site()
    site.docker().failures = {"rounds.train.r2": [{"code": "op_failed", "message": "out of memory"}]}
    plan, document = site.plan(roles=SMALL, chosen=site.methods()), workflow_file(*MINING_LOOP)
    run = site.drive(plan, document)
    before = rounds_of(site, run)
    inner(document, "mine")["id"] = "pick"
    inner(document, "collect")["inputs"]["mined"] = "${steps.pick.outputs.selection}"
    site.engine.change(run.run_id, yaml.safe_dump(document), plan.compile(document).document, "another name")
    run = site.engine.advance(run.run_id)
    assert (run.state, run.version) == (RunState.ENDED, 2)
    first, second = rounds_of(site, run)
    assert first == before[0]
    assert [one["action"]["selected"] for one in (first, second)] == [3, 3]
    assert second["effect"]["metric_after"]["retrieval_map"] == 0.56


def test_a_file_that_trains_without_a_loop_has_one_round(cv_site):
    site = cv_site(machine("w1", RTX, RTX))
    plan = site.plan(roles=("proxy", "training", "benchmark"), gpus=2)
    run = site.drive(plan, workflow_file("train-only"))
    (only,) = rounds_of(site, run)
    action, effect = only["action"], only["effect"]
    assert (action["trained_rows"], action["trained_synthetic"], action["selected"]) == (5, 0, None)
    assert (effect["metric_before"]["retrieval_map"], effect["metric_after"]["retrieval_map"]) == (0.5, 0.55)
    assert effect["kept"] is True
    # the score of the start model is no part of the round
    used = {one.key.step: one.gpu_seconds for one in site.store.tries(run.run_id)}
    assert only["cost"]["gpu_hours"] * 3600 == pytest.approx(used["train"] + used["evaluate"])


def test_a_file_that_only_mines_has_one_round_without_a_new_model(cv_site):
    site = cv_site()
    run = site.drive(site.plan(chosen=site.methods()), workflow_file("mining-only"))
    (only,) = rounds_of(site, run)
    assert (only["action"]["selected"], only["action"]["trained_rows"]) == (3, None)
    assert (only["effect"]["metric_before"]["retrieval_map"], only["effect"]["metric_after"]) == (0.5, {})
    assert [one["group"] for one in only["root_causes"]["failures"]] == [
        "accessory=black hat",
        "accessory=black bag",
    ]


def copies(site):
    """The run of a Model Gear whose engines may take 5 ms, and the model that it makes small copies of. That
    one scores 0.56."""
    handed = site.trained()
    best = handed["data"]["best"]
    best["metrics"] = {"retrieval_map": 0.56}
    objective = {"task": "embedding.retrieval.v1", "metric": "retrieval_map", "direction": "maximize"}
    target = {"objectives": [{**objective, "target": 0.5}]}
    plan = site.plan(make=copy_plan, limits=(at_most("latency_ms", 5),), values={"target": target})
    return site.drive(plan, workflow_file("model-gear"), handed=handed), best["checkpoint"]


def test_each_small_copy_has_a_round_with_the_numbers_of_its_engine(cv_site):
    site = cv_site()
    run, trained = copies(site)
    first, second = rounds_of(site, run)
    fp16, int8 = first["copy"], second["copy"]
    assert (fp16["precision"], fp16["misses"], fp16["measured"]["latency_ms"]) == ("fp16", ["latency_ms"], 8)
    assert (int8["precision"], int8["misses"], int8["measured"]["latency_ms"]) == ("int8", [], 4)
    assert {(one["made_from"], one["measured_on"]) for one in (fp16, int8)} == {(trained["sha256"], RTX)}
    # each one is compared with the model that it was made from, and not with the copy before
    effects = [first["effect"], second["effect"]]
    scores = [[one[name]["retrieval_map"] for name in ("metric_before", "metric_after")] for one in effects]
    assert scores == [[0.56, 0.559], [0.56, 0.54]]
    assert [one["kept"] for one in effects] == [False, True]
    assert effects[1]["checkpoint"] == run.delivered["best"]["checkpoint"]["sha256"]
    assert (first["action"]["trained_rows"], first["action"]["settings"]) == (None, None)
    assert first["cost"]["gpu_hours"] > 0


def test_a_copy_whose_engine_failed_was_judged_by_nobody(cv_site):
    site = cv_site()
    site.docker().failures = {"ladder.compile.r1": [{"code": "op_failed", "message": "no such layer"}]}
    run, trained = copies(site)
    assert run.state is RunState.ATTENTION
    (only,) = rounds_of(site, run)
    assert only["copy"] == {
        "precision": "fp16",
        "made_from": trained["sha256"],
        "measured": {},
        "measured_on": None,
        "misses": None,
    }
    assert (only["effect"]["kept"], only["effect"]["metric_after"]["retrieval_map"]) == (None, 0.559)


@pytest.mark.parametrize("name", ["score-only", "gap-only"])
def test_a_file_that_only_looks_at_a_model_has_no_round(cv_site, name):
    site = cv_site()
    assert rounds_of(site, site.drive(site.plan(roles=("proxy",)), workflow_file(name))) == []


def test_the_methods_that_a_run_has_used(cv_site):
    """A plan may have a method for synthetic data that no round needed. Then nothing went to its servers."""
    site = cv_site()
    plan = site.plan(chosen=site.methods("astra_attribute", generates=True), values={"rounds": 1})
    run = site.drive(plan, workflow_file("data-gear", "review"))
    used = RunRounds(site.store, site.objects).methods(run)
    assert {module: one["name"] for module, one in used.items()} == {
        "gap_analysis": "astra_attribute",
        "mining": "knn_embedding",
    }
    assert used["gap_analysis"]["params"]["model"] == "a-vision-model"
    assert used["mining"]["params"]["top_k"] == 25


def test_each_round_counts_the_planning_model_calls_of_its_own_hours(cv_site):
    site = cv_site()
    plan = site.plan(chosen=site.methods("astra_attribute", generates=True), values={"epochs": 3})
    run = site.drive(plan, workflow_file("data-gear", "review"))
    asked = []

    def usage(plan_id, *, since=None, until=None):
        asked.append((plan_id, since, until))
        return {"calls": len(asked), "input_tokens": 100 * len(asked), "output_tokens": 10}

    first, second = RunRounds(site.store, site.objects, usage).of(run)
    saved = site.store.rounds(run.run_id)
    assert asked == [(run.plan_id, one.started_at, one.ended_at) for one in saved[:2]]
    assert first["cost"]["planning_model"] == {"calls": 1, "input_tokens": 100, "output_tokens": 10}
    assert second["cost"]["planning_model"] == {"calls": 2, "input_tokens": 200, "output_tokens": 10}
    for one, its in zip((first, second), saved, strict=False):
        assert one["cost"]["wall_hours"] == pytest.approx((its.ended_at - its.started_at) / 3600)


def test_a_round_adds_up_what_its_steps_say_they_used_of_the_models_they_call(cv_site):
    hat = {"calls": 2, "input_tokens": 600, "output_tokens": 20}
    used = {"calls": 3, "input_tokens": 900, "output_tokens": 30, "by_group": {"accessory=black hat": hat}}
    site = cv_site(model={"vlm_usage": used})
    plan = site.plan(chosen=site.methods("astra_attribute", generates=True), values={"epochs": 3})
    run = site.drive(plan, workflow_file("data-gear", "review"))
    tries = site.store.tries(run.run_id)
    analyses = {one.key.round: one.outputs["model_usage"] for one in tries if one.key.step.endswith("gap")}
    first, _ = rounds_of(site, run)
    assert analyses[1] == used  # the step card's output, from the result of the analysis
    assert first["cost"]["step_model"] == used


def test_a_step_that_an_earlier_plan_did_adds_nothing_to_the_step_model_usage(cv_site, monkeypatch):
    used = {"calls": 3, "input_tokens": 900, "output_tokens": 30}
    site = cv_site(model={"vlm_usage": used})
    plan = site.plan(chosen=site.methods("astra_attribute", generates=True), values={"epochs": 3})
    run = site.drive(plan, workflow_file("data-gear", "review"))
    saved = site.store.tries
    taken = {"plan_id": "plan-earlier", "step": "rounds.gap"}

    def tries(run_id):
        return [
            replace(one, reused_from=taken) if one.key.step.endswith("gap") else one for one in saved(run_id)
        ]

    monkeypatch.setattr(site.store, "tries", tries)
    first, _ = rounds_of(site, run)
    assert first["cost"]["step_model"] is None  # the earlier plan's report counted it


def test_a_round_whose_steps_say_nothing_of_their_models_has_no_step_model_usage(cv_site):
    site = cv_site()
    plan = site.plan(chosen=site.methods("astra_attribute", generates=True), values={"epochs": 3})
    first, _ = rounds_of(site, site.drive(plan, workflow_file("data-gear", "review")))
    assert first["cost"]["step_model"] is None


def test_a_round_has_no_planning_model_calls_when_nobody_counts_them(cv_site):
    site = cv_site()
    plan = site.plan(chosen=site.methods("astra_attribute", generates=True), values={"epochs": 3})
    first, _ = rounds_of(site, site.drive(plan, workflow_file("data-gear", "review")))
    assert first["cost"]["planning_model"] is None and first["cost"]["wall_hours"] >= 0
