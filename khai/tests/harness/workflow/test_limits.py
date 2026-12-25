# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The GPU budget and the deadline of a plan, and the ``final`` steps that score the test set."""

import pytest
from workflow_support import RTX, Clock, Site, ends, fails, lock, loop, runs, step, until, worker

from khai.core.errors import ConflictError
from khai.core.workflow.names import Cause, Reason, RunState
from khai.harness.workflow.store import RunLimits

HOUR = 3600.0
KEEP = "${steps.keep.outputs.best}"


def rounds(**more):
    """One training on a GPU each round, scored, and a fixed rule that keeps the better model."""
    return loop(
        "rounds",
        [
            step("train", gpu=1, settings={"round": "${loop.round}"}, outputs=["model"]),
            step(
                "score",
                gpu=1,
                needs=["train"],
                inputs={"model": "${steps.train.outputs.model}"},
                outputs=["score"],
            ),
            step(
                "keep",
                type="code",
                needs=["score"],
                task={"function": "keep_best"},
                outputs=["best"],
                inputs={
                    "model": "${steps.train.outputs.model}",
                    "score": "${steps.score.outputs.score}",
                    "best": "${vars.best}",
                },
                reuse="never",
            ),
        ],
        vars={"best": {"start": None, "next": KEEP}},
        **more,
    )


def keep_best(call):
    """The rule: the model with the higher score."""
    new, old = {"model": call.inputs["model"], "score": call.inputs["score"]}, call.inputs["best"]
    return {"best": new if old is None or new["score"] > old["score"] else old}


def trained(site, seconds):
    """Every training takes ``seconds`` of GPU time; every score is the round, and takes none."""
    site.programs.plays["rounds.train"] = lambda one: one.succeed(seconds, model=f"m{one.key.round}")
    site.programs.plays["rounds.score"] = lambda one: one.succeed(0.0, score=one.key.round)
    return site


DELIVER = {"best_model": "${vars.best.model}"}


# ---- the GPUs at one time


def test_steps_wait_for_each_other_when_the_plan_may_not_have_more_gpus(tmp_path):
    site = Site(tmp_path, worker("w1", RTX, RTX, RTX), a=runs, b=runs)
    site.create(lock(step("a", gpu=1), step("b", gpu=1), step("c")), limits=RunLimits(gpus=1))
    with site.background() as ended:
        until(lambda: site.states().get("c") == "succeeded", "a step without a GPU does not wait")
        until(lambda: site.states().get("b") == "waiting", "the second step with one waits")
        assert site.programs.running() == ["a"]
        assert site.store.last_try("run-1", "b", 0).waiting_for == (
            "another step of the plan to end (it may use 1 GPU at the same time)"
        )
        site.programs.program("a").succeed()
        site.programs.program("b").succeed()
    assert (ended[0].state, ended[0].reason) == (RunState.ENDED, "completed")


# ---- the GPU budget


def test_no_round_starts_that_does_not_fit_the_budget(tmp_path):
    site = trained(Site(tmp_path, rules={"keep_best": keep_best}), seconds=0.4 * HOUR)
    run = site.run(lock(rounds(max_rounds=9), deliver=DELIVER), limits=RunLimits(gpu_seconds=HOUR))
    # two rounds took 0.8 GPU-hours, and a third one would need 0.4
    assert [record.round for record in site.store.rounds("run-1")] == [1, 2]
    assert (run.state, run.reason, run.delivered) == (RunState.ENDED, "budget", {"best_model": "m2"})


def test_the_budget_counts_every_gpu_of_a_step(tmp_path):
    site = Site(tmp_path, worker("w1", RTX, RTX), train=ends(HOUR))
    site.run(lock(step("train", gpu=2)), limits=RunLimits(gpu_seconds=8 * HOUR))
    assert site.store.gpu_seconds("plan-1") == 2 * HOUR
    assert site.engine.status("run-1")["gpu_hours"] == 2.0


def test_a_step_without_a_gpu_costs_nothing(tmp_path):
    site = Site(tmp_path, snapshot=ends(HOUR))
    site.run(lock(step("snapshot")), limits=RunLimits(gpu_seconds=1.0))
    assert site.store.gpu_seconds("plan-1") == 0.0


def test_a_program_gets_only_the_time_that_the_budget_leaves(tmp_path):
    site = Site(tmp_path, worker("w1", RTX, RTX), first=ends(0.5 * HOUR))
    site.run(
        lock(step("first", gpu=2), step("second", gpu=2, needs=["first"]), step("third", needs=["second"])),
        limits=RunLimits(gpu_seconds=3 * HOUR),
    )
    # 3 GPU-hours, 1 is used, and the second step holds two GPUs
    assert [one.limit_seconds for one in site.programs.started] == [HOUR, HOUR, HOUR]
    site = Site(tmp_path / "less", worker("w1", RTX, RTX), first=ends(0.5 * HOUR))
    site.run(
        lock(step("first", gpu=2), step("second", gpu=2, needs=["first"])),
        limits=RunLimits(gpu_seconds=1.5 * HOUR),
    )
    assert [one.limit_seconds for one in site.programs.started] == [0.75 * HOUR, 0.25 * HOUR]


def test_when_the_budget_is_used_up_the_program_stops_and_the_best_model_so_far_is_delivered(tmp_path):
    site = trained(Site(tmp_path, rules={"keep_best": keep_best}), seconds=10.0)
    site.programs.plays["rounds.train#2"] = runs
    site.create(lock(rounds(max_rounds=9), deliver=DELIVER), limits=RunLimits(gpu_seconds=HOUR))
    with site.background() as ended:
        site.programs.program("rounds.train#2").seconds = 2 * HOUR  # longer than what was left
    assert (ended[0].state, ended[0].reason) == (RunState.ENDED, "budget")
    assert ended[0].delivered == {"best_model": "m1"}
    assert site.states()["rounds.train#2"] == "cancelled"
    assert site.programs.running() == []


def test_a_model_that_was_just_scored_is_kept_although_the_budget_is_used_up(tmp_path):
    site = trained(Site(tmp_path, rules={"keep_best": keep_best}), seconds=0.4 * HOUR)
    site.programs.plays["rounds.score#2"] = lambda one: one.succeed(HOUR, score=2)  # its last GPU-second
    run = site.run(lock(rounds(max_rounds=9), deliver=DELIVER), limits=RunLimits(gpu_seconds=HOUR))
    assert (run.reason, run.delivered) == ("budget", {"best_model": "m2"})
    assert site.states()["rounds.keep#2"] == "succeeded"
    assert [record.state for record in site.store.rounds("run-1")] == ["done", "done"]


def test_a_rule_of_a_later_round_is_no_reason_when_the_budget_has_cut_off_a_round_before_it(tmp_path):
    """Round 2 finds nothing left to try. But the loop does not end because of that: round 1 is not over."""
    propose = step(
        "propose",
        type="code",
        task={"function": "propose"},
        settings={"round": "${loop.round}"},
        outputs=["found"],
        stop_if=[{"value": "${outputs.found}", "equals": False, "reason": "nothing_left"}],
        reuse="never",
    )
    trials = loop("trials", [propose, step("train", gpu=1, needs=["propose"])], max_rounds=9, at_once=2)
    site = Site(tmp_path, rules={"propose": lambda call: {"found": call.round == 1}}, trials__train=runs)
    site.create(lock(step("data"), trials), limits=RunLimits(gpu_seconds=HOUR))
    with site.background() as ended:
        until(lambda: site.states().get("trials.propose#2") == "succeeded", "round 2 has nothing to try")
        site.programs.program("trials.train#1").seconds = 2 * HOUR  # longer than what was left
    assert (ended[0].state, ended[0].reason) == (RunState.ENDED, "budget")
    assert [record.stop["reason"] for record in site.store.rounds("run-1")] == ["budget", "budget"]


def test_the_gears_of_a_plan_share_one_budget(tmp_path):
    site = Site(tmp_path, train=ends(0.75 * HOUR), tune=ends(HOUR))
    limits = RunLimits(gpu_seconds=HOUR)
    site.run(lock(step("train", gpu=1)), limits=limits)
    site.run(
        lock(step("tune", gpu=1, settings={"trial": 1}), gear="hpo"), run_id="run-2", number=2, limits=limits
    )
    assert site.programs.program("tune").limit_seconds == 0.25 * HOUR
    assert [run.gear for run in site.store.runs("plan-1")] == ["data_gear", "hpo"]


def test_a_step_is_not_started_for_a_few_last_seconds(tmp_path):
    site = Site(tmp_path, train=ends(HOUR - 5))
    run = site.run(
        lock(step("train", gpu=1), step("score", gpu=1, needs=["train"])), limits=RunLimits(gpu_seconds=HOUR)
    )
    assert (run.reason, site.programs.names()) == ("budget", ["train"])


def test_a_program_that_ends_with_the_budget_did_not_fail(tmp_path):
    site = Site(tmp_path, train=fails(Cause.TIMEOUT, "stopped at its limit"))
    run = site.run(lock(step("train", gpu=1, timeout=int(9 * HOUR))), limits=RunLimits(gpu_seconds=HOUR))
    assert (run.state, run.reason) == (RunState.ENDED, "budget")
    assert site.states() == {"train": "cancelled"}


# ---- the deadline


def test_at_the_deadline_everything_stops_and_what_there_is_gets_delivered(tmp_path):
    clock = Clock()
    site = trained(Site(tmp_path, rules={"keep_best": keep_best}, clock=clock), seconds=10.0)
    site.programs.plays["rounds.train#2"] = runs
    site.create(lock(rounds(max_rounds=9), deliver=DELIVER), limits=RunLimits(deadline=clock.now + HOUR))
    with site.background() as ended:
        site.programs.program("rounds.train#2")
        clock.now += 2 * HOUR
    assert (ended[0].state, ended[0].reason) == (RunState.ENDED, "wall_clock")
    assert ended[0].delivered == {"best_model": "m1"}


def test_a_step_that_waits_for_a_gpu_waits_until_the_deadline_at_most(tmp_path):
    clock = Clock()
    site = Site(tmp_path, worker("w1"), clock=clock)
    site.create(lock(step("train", gpu=1)), limits=RunLimits(deadline=clock.now + HOUR))
    with site.background() as ended:
        until(lambda: site.states().get("train") == "waiting", "the step waits")
        clock.now += HOUR
    assert (ended[0].state, ended[0].reason) == (RunState.ENDED, "wall_clock")


# ---- the test set


def scored(site, **options):
    """A run that delivers a model, with two scores on the test set."""
    final = [
        step(
            "best_score",
            gpu=1,
            needs=["train"],
            inputs={"model": "${steps.train.outputs.model}"},
            outputs=["score"],
        ),
        step(
            "start_score",
            gpu=1,
            needs=["first"],
            inputs={"model": "${steps.first.outputs.model}"},
            outputs=["score"],
            uses="test-best-score",
        ),
    ]
    document = lock(
        step("first", outputs=["model"]),
        step("train", gpu=1, needs=["first"], outputs=["model"]),
        final=final,
        deliver={"model": "${steps.train.outputs.model}"},
    )
    return site.create(document, **options)


def models(site, start="m0", best="m1"):
    site.programs.plays.update(first=ends(model=start), train=ends(HOUR, model=best))
    return site


def test_the_test_set_is_scored_only_on_request_and_from_its_own_gpu_time(tmp_path):
    site = models(Site(tmp_path, worker("w1", RTX, RTX)))
    site.programs.plays.update(best_score=ends(60.0, score=0.74), start_score=ends(60.0, score=0.64))
    run = scored(site, limits=RunLimits(gpu_seconds=HOUR, final_gpu_seconds=0.5 * HOUR))
    ended = site.engine.advance(run)
    assert ended.reason == "budget" and "best_score" not in site.programs.names()
    after = site.engine.score(run)
    assert (after.state, after.reason, after.delivered) == (RunState.ENDED, "budget", {"model": "m1"})
    assert site.outputs("best_score") == {"score": 0.74}
    assert site.programs.program("best_score").limit_seconds == 0.5 * HOUR
    assert (site.store.gpu_seconds("plan-1"), site.store.gpu_seconds("plan-1", "final")) == (HOUR, 120.0)


def test_a_run_whose_file_scores_nothing_stays_as_it_is(tmp_path):
    """It does not note that the GPU time was used up, for a score that nobody has asked for."""
    site = Site(tmp_path, train=ends(model="m1"))
    document = lock(
        step("train", gpu=1, outputs=["model"]), deliver={"model": "${steps.train.outputs.model}"}
    )
    ended = site.run(document, limits=RunLimits(gpu_seconds=HOUR))
    before = site.store.events("run-1")
    assert site.engine.score("run-1") == ended
    assert (ended.state, ended.reason, ended.detail) == (RunState.ENDED, "completed", {})
    assert site.store.events("run-1") == before


def test_the_same_model_is_scored_once(tmp_path):
    site = models(Site(tmp_path, worker("w1", RTX, RTX)), start="m0", best="m0")
    site.programs.plays.update(best_score=runs)
    run = scored(site)
    site.engine.advance(run)
    with site.background(work=site.engine.score):
        until(lambda: site.states().get("start_score") == "waiting", "the second score waits for the first")
        site.programs.program("best_score").succeed(score=0.64)
    assert "start_score" not in site.programs.names()
    assert site.outputs("start_score") == site.outputs("best_score") == {"score": 0.64}


def test_a_score_that_fails_takes_nothing_away(tmp_path):
    site = models(Site(tmp_path))
    site.programs.plays.update(best_score=fails(message="out of memory"), start_score=ends(score=0.64))
    run = scored(site)
    site.engine.advance(run)
    after = site.engine.score(run)
    assert (after.state, after.reason, after.delivered) == (RunState.ENDED, "completed", {"model": "m1"})
    assert after.detail["final"]["failures"][0]["message"] == "out of memory"
    assert site.outputs("start_score") == {"score": 0.64}
    site.programs.plays.update(best_score=ends(score=0.74))
    assert site.engine.score(run).detail == {}  # scoring again does what is missing
    assert site.outputs("best_score") == {"score": 0.74}
    assert site.programs.names().count("start_score") == 1


def test_a_run_the_supervisor_finished_is_scored_and_one_the_user_stopped_is_not(tmp_path):
    site = Site(tmp_path, first=ends(model="m0"), train=fails())
    run = scored(site)
    site.engine.advance(run)
    site.engine.finish(run)
    assert site.engine.score(run).state is RunState.ENDED
    assert site.states()["start_score"] == "succeeded"
    other = Site(tmp_path / "other", first=ends(model="m0"), train=fails())
    run = scored(other)
    other.engine.advance(run)
    other.engine.stop(run, Reason.USER)
    with pytest.raises(ConflictError) as refused:
        other.engine.score(run)
    assert refused.value.code == "run_not_ended"


def test_after_the_deadline_the_test_set_is_not_scored_and_the_run_says_so(tmp_path):
    clock = Clock()
    site = models(Site(tmp_path, clock=clock))
    run = scored(site, limits=RunLimits(deadline=clock.now + HOUR))
    site.engine.advance(run)
    clock.now += 2 * HOUR
    after = site.engine.score(run)
    assert after.detail == {"final": {"halted": "wall_clock"}}
    assert "best_score" not in site.programs.names()
