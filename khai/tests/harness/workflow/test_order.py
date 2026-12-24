# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The order of a workflow: which step starts when, skipped steps, rounds, values the loop carries, stop rules
and rounds side by side."""

import pytest
from workflow_support import RTX, Site, ends, fails, lock, loop, runs, step, until, worker

from khai.core.workflow.names import Cause, RunState

ROUNDS = "${steps.%s.outputs.%s}"


def out(step_id: str, name: str = "out") -> str:
    """A reference to an output."""
    return ROUNDS % (step_id, name)


# ---- steps in order


def test_a_step_starts_after_the_steps_it_needs_and_gets_their_outputs(tmp_path):
    site = Site(tmp_path)
    run = site.run(
        lock(
            step("snapshot"),
            step("evaluate", needs=["snapshot"], inputs={"data": out("snapshot")}),
            step("gaps", needs=["evaluate"], inputs={"scores": out("evaluate")}),
            deliver={"gaps": out("gaps")},
        )
    )
    assert site.programs.names() == ["snapshot", "evaluate", "gaps"]
    assert site.programs.program("gaps").inputs == {"scores": "evaluate"}
    assert (run.state, run.reason, run.delivered) == (RunState.ENDED, "completed", {"gaps": "gaps"})


def test_steps_that_do_not_need_each_other_run_side_by_side(tmp_path):
    site = Site(tmp_path, embed_train=runs, embed_source=runs)
    site.create(
        lock(step("embed_train"), step("embed_source"), step("mine", needs=["embed_train", "embed_source"]))
    )
    with site.background():
        until(lambda: sorted(site.programs.running()) == ["embed_source", "embed_train"], "both run at once")
        site.programs.program("embed_train").succeed(out=1)
        until(lambda: site.states()["embed_train"] == "succeeded", "the first one ends")
        assert "mine" not in site.programs.names()  # it needs both
        site.programs.program("embed_source").succeed(out=2)
    assert site.programs.names()[-1] == "mine"


def test_a_step_without_a_value_it_must_have_is_skipped_and_so_are_the_steps_after_it(tmp_path):
    site = Site(tmp_path, mine=ends(rows=None))
    run = site.run(
        lock(
            step("mine", outputs=["rows"]),
            step("generate", needs=["mine"], inputs={"rows": out("mine", "rows")}, skip_if_empty=["rows"]),
            step("judge", needs=["generate"], inputs={"images": out("generate")}, skip_if_empty=["images"]),
            step("report", needs=["judge"], inputs={"images": out("judge")}),
            deliver={"report": out("report")},
        )
    )
    assert site.states() == {
        "mine": "succeeded",
        "generate": "skipped",
        "judge": "skipped",
        "report": "succeeded",
    }
    assert site.programs.program("report").inputs == {}  # an empty input that may be empty is left out
    assert run.reason == "completed"


# ---- the loop


def carried(**more):
    """A loop that trains on the rows so far and keeps the newest model. The round is a setting, so no round
    does the same work as another."""
    own = {"settings": {"round": "${loop.round}"}}
    return loop(
        "rounds",
        [
            step("train", inputs={"start": "${vars.model}"}, outputs=["model"], **own),
            step(
                "score",
                needs=["train"],
                inputs={"model": out("train", "model")},
                outputs=["met", "gain"],
                **own,
                **more.pop("score", {}),
            ),
        ],
        needs=["first"],
        vars={"model": {"start": out("first"), "next": out("train", "model")}},
        **more,
    )


def models(site):
    """The model each round's training started from."""
    return [one.inputs.get("start") for one in site.programs.started if one.key.step == "rounds.train"]


def test_each_round_starts_from_what_the_round_before_handed_on(tmp_path):
    site = Site(
        tmp_path,
        first=ends(out="m0"),
        rounds__train=lambda program: program.succeed(model=f"m{program.key.round}"),
    )
    run = site.run(
        lock(
            step("first"),
            carried(max_rounds=3),
            step("report", needs=["rounds"], inputs={"best": "${vars.model}"}),
            deliver={"best_model": "${vars.model}"},
        )
    )
    assert models(site) == ["m0", "m1", "m2"]
    assert site.programs.program("report").inputs == {"best": "m3"}
    assert (run.reason, run.delivered) == ("max_rounds", {"best_model": "m3"})


def test_a_round_that_makes_no_new_value_hands_on_the_one_before(tmp_path):
    site = Site(
        tmp_path,
        first=ends(out="m0"),
        rounds__train=lambda program: program.succeed(
            model=None if program.key.round == 2 else f"m{program.key.round}"
        ),
    )
    site.run(lock(step("first"), carried(max_rounds=3)))
    assert models(site) == ["m0", "m1", "m1"]


def test_a_stop_rule_ends_the_loop_and_the_steps_after_it_still_run(tmp_path):
    rule = {"stop_if": [{"value": "${outputs.met}", "equals": True, "reason": "target_met"}]}
    site = Site(tmp_path, rounds__score=lambda program: program.succeed(met=program.key.round == 2))
    run = site.run(lock(step("first"), carried(max_rounds=5, score=rule), step("report", needs=["rounds"])))
    assert site.programs.names() == [
        "first",
        "rounds.train#1",
        "rounds.score#1",
        "rounds.train#2",
        "rounds.score#2",
        "report",
    ]
    assert (run.state, run.reason) == (RunState.ENDED, "target_met")
    assert [record.state for record in site.store.rounds("run-1")] == ["done", "stopped"]


def test_a_stop_rule_before_the_loop_skips_the_loop(tmp_path):
    rule = [{"value": "${outputs.met}", "equals": True, "reason": "target_met"}]
    site = Site(tmp_path, first=ends(out="m0", met=True))
    run = site.run(
        lock(
            step("first", outputs=["out", "met"], stop_if=rule),
            carried(),
            step("report", needs=["rounds"]),
            deliver={"best_model": "${vars.model}"},
        )
    )
    assert site.programs.names() == ["first", "report"]
    assert (run.reason, run.delivered) == ("target_met", {"best_model": "m0"})


def test_only_the_value_itself_fires_a_stop_rule(tmp_path):
    rule = {"stop_if": [{"value": "${outputs.met}", "equals": True, "reason": "target_met"}]}
    site = Site(tmp_path, rounds__score=ends(met=1))  # 1 is not true
    assert site.run(lock(step("first"), carried(max_rounds=2, score=rule))).reason == "max_rounds"


@pytest.mark.parametrize(
    ("gains", "patience", "rounds", "reason"),
    [
        ([False], 1, 1, "no_gain"),
        ([True, False, False], 2, 3, "no_gain"),
        ([False, True, False, True], 2, 4, "max_rounds"),  # a gain in between starts the count again
        ([False, False, False, False], None, 4, "max_rounds"),  # the plan leaves the number empty: rule off
    ],
)
def test_a_rule_can_ask_for_several_rounds_in_a_row(tmp_path, gains, patience, rounds, reason):
    rule = {
        "stop_if": [{"value": "${outputs.gain}", "equals": False, "reason": "no_gain", "in_a_row": patience}]
    }
    site = Site(tmp_path, rounds__score=lambda program: program.succeed(gain=gains[program.key.round - 1]))
    run = site.run(lock(step("first"), carried(max_rounds=4, score=rule)))
    assert (len(site.store.rounds("run-1")), run.reason) == (rounds, reason)


def test_a_rule_that_counts_rounds_does_nothing_outside_the_loop(tmp_path):
    rule = [{"value": "${outputs.gain}", "equals": False, "reason": "no_gain", "in_a_row": 1}]
    site = Site(tmp_path, first=ends(out="m0", gain=False))
    run = site.run(lock(step("first", outputs=["out", "gain"], stop_if=rule), carried(max_rounds=1)))
    assert run.reason == "max_rounds"


def test_a_file_without_a_loop_ends_with_the_reason_of_its_rule(tmp_path):
    rule = [{"value": "${outputs.met}", "equals": True, "reason": "target_met"}]
    site = Site(tmp_path, score=ends(met=True))
    run = site.run(lock(step("score", outputs=["met"], stop_if=rule), step("report", needs=["score"])))
    assert (site.programs.names(), run.reason) == (["score", "report"], "target_met")


def test_no_rounds_at_all_is_a_loop_that_does_nothing(tmp_path):
    site = Site(tmp_path, first=ends(out="m0"))
    run = site.run(lock(step("first"), carried(max_rounds=0), deliver={"best_model": "${vars.model}"}))
    assert (site.programs.names(), run.reason, run.delivered) == (
        ["first"],
        "max_rounds",
        {"best_model": "m0"},
    )


# ---- rounds side by side


def trials(**more):
    """Rounds that may overlap: ``train`` reads nothing of the loop, ``pick`` keeps the best so far."""
    return loop(
        "trials",
        [
            step("train", inputs={"number": "${loop.round}"}, outputs=["score"]),
            step(
                "pick",
                needs=["train"],
                inputs={"score": out("train", "score"), "best": "${vars.best}"},
                outputs=["best", "good"],
                stop_if=[{"value": "${outputs.good}", "equals": True, "reason": "good_enough"}],
            ),
        ],
        vars={"best": {"start": None, "next": out("pick", "best")}},
        **more,
    )


def pick(program):
    """Keep the better score; 9 or more is good enough."""
    best = max(program.inputs["score"], program.inputs.get("best", 0))
    program.succeed(best=best, good=best >= 9)


def test_rounds_run_side_by_side_and_are_judged_in_their_order(tmp_path):
    site = Site(tmp_path, trials__train=runs, trials__pick=pick)
    site.create(lock(trials(max_rounds=4, at_once=2), deliver={"best": "${vars.best}"}))
    with site.background() as ended:
        until(
            lambda: site.programs.running() == ["trials.train#1", "trials.train#2"], "two rounds run at once"
        )
        site.programs.program("trials.train#2").succeed(score=5)  # the second one is done first
        until(lambda: site.states()["trials.train#2"] == "succeeded", "round 2 has its score")
        assert "trials.pick#2" not in site.programs.names()  # it reads the best of round 1
        site.programs.program("trials.train#1").succeed(score=3)
        site.programs.program("trials.train#3").succeed(score=4)
        site.programs.program("trials.train#4").succeed(score=2)
    picks = [one for one in site.programs.started if one.key.step == "trials.pick"]
    assert [(one.key.round, one.inputs.get("best")) for one in picks] == [(1, None), (2, 3), (3, 5), (4, 5)]
    assert (ended[0].reason, ended[0].delivered) == ("max_rounds", {"best": 5})


def test_a_stop_rule_cancels_the_rounds_after_it(tmp_path):
    site = Site(tmp_path, trials__train=runs, trials__pick=pick)
    site.create(lock(trials(max_rounds=9, at_once=3), deliver={"best": "${vars.best}"}))
    with site.background() as ended:
        until(lambda: len(site.programs.running()) == 3, "three rounds run at once")
        site.programs.program("trials.train#1").succeed(score=9)
    assert (ended[0].reason, ended[0].delivered) == ("good_enough", {"best": 9})
    states = site.states()
    assert (states["trials.train#2"], states["trials.train#3"]) == ("cancelled", "cancelled")
    assert [record.state for record in site.store.rounds("run-1")] == ["stopped"] * 3
    assert site.programs.running() == []


def test_a_loop_may_lose_as_many_rounds_as_its_file_allows(tmp_path):
    site = Site(
        tmp_path, trials__train=lambda program: program.succeed(score=program.key.round), trials__pick=pick
    )
    site.programs.plays["trials.train#2"] = fails()
    run = site.run(lock(trials(max_rounds=4, allow_failed=1), deliver={"best": "${vars.best}"}))
    assert [record.state for record in site.store.rounds("run-1")] == ["done", "failed", "done", "done"]
    assert (run.state, run.delivered) == (RunState.ENDED, {"best": 4})
    assert "trials.pick#2" not in site.states()


def test_one_failed_round_more_than_allowed_stands_still(tmp_path):
    site = Site(tmp_path, trials__train=fails(), trials__pick=pick)
    run = site.run(lock(trials(max_rounds=4, allow_failed=1)))
    assert run.state is RunState.ATTENTION
    assert [failure["round"] for failure in run.detail["failures"]] == [2]


def test_a_problem_outside_the_step_is_not_a_lost_round(tmp_path):
    site = Site(tmp_path, trials__train=fails(Cause.WORKER_LOST), trials__pick=pick)
    run = site.run(lock(trials(max_rounds=4, allow_failed=4)))
    assert run.state is RunState.ATTENTION
    assert [record.state for record in site.store.rounds("run-1")] == ["open"]


# ---- several workers


def test_steps_of_one_run_use_several_workers(tmp_path):
    site = Site(tmp_path, worker("w1", RTX), worker("w2", RTX), left=runs, right=runs)
    site.create(lock(step("left", gpu=1), step("right", gpu=1)))
    with site.background():
        until(lambda: len(site.programs.running()) == 2, "both run")
        places = {
            one.key.step: (one.placement.worker_id, one.placement.gpus) for one in site.programs.started
        }
        assert places == {"left": ("w1", (0,)), "right": ("w2", (0,))}
        for name in ("left", "right"):
            site.programs.program(name).succeed(out=1)
    assert site.store.booked() == {}
