# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A new plan that goes on from one that has ended: what it takes over, and what it does itself."""

import json
from dataclasses import asdict, replace

import pytest
from compile_support import OFFER, inner, workflow
from plan_support import ANNA, BEN, PlanBench, score, scores, trains
from workflow_support import fails, runs

from khai.core.errors import ConflictError, NotFoundError, ValidationError
from khai.core.workflow.names import CommandKind
from khai.harness.readers import LogReader
from khai.harness.workflow.plans.earlier import taken_from
from khai.harness.workflow.plans.evidence import PlanEvidence

TWO_ROUNDS = {**scores(0.5, 0.6, 0.7, 0.8), "best_on_test": score(0.65)}


@pytest.fixture
def gateway(tmp_path):
    """Makes a gateway whose programs do what the test says."""
    made = []

    def make(**plays):
        made.append(PlanBench(tmp_path, **{**TWO_ROUNDS, **plays}))
        return made[-1]

    yield make
    for bench in made:
        bench.engine.close()


def ended(bench, owner=ANNA, **task):
    """A plan that has run to its end."""
    plan_id = bench.start(owner, **task)
    finish(bench, plan_id)
    return plan_id


def finish(bench, plan_id, document=None):
    """Run the plan's only gear, to the end of the plan; the programs that it needed."""
    before = len(bench.programs.names())
    bench.run(plan_id, document=document)
    bench.work.carry_on(plan_id)
    return bench.programs.names()[before:]


def draft(bench, continues, owner=ANNA, **task):
    """What the user would be shown."""
    return bench.service.draft(owner, task, continues)["summary"]


def refused(code, call, *arguments, **options):
    """The error that a call is refused with."""
    with pytest.raises((ConflictError, NotFoundError, ValidationError)) as error:
        call(*arguments, **options)
    assert error.value.code == code
    return error.value


# ---- one more round ----------------------------------------------------------------------------------------
def test_one_more_round_on_top_of_a_plan_runs_only_that_round(gateway):
    bench = gateway()
    first = ended(bench)
    assert bench.reason(first).startswith("the gear data has ended (max_rounds)")
    second = bench.start(continues=first, rounds=3)
    assert finish(bench, second) == [
        "train_set",  # the folders are read again: what is in them may have changed
        "test_set",
        "rounds.advice#3",
        "rounds.find#3",
        "rounds.train#3",
        "rounds.evaluate#3",
        "best_on_test",  # there is a better model
    ]
    assert bench.delivery(second)["best"] == 0.8


def test_a_plan_that_goes_on_is_a_plan_of_its_own(gateway):
    """It has the whole request, with the change in it, and a budget for the new work only."""
    bench = gateway(**scores(0.5, 0.6, 0.7, 0.8, seconds=360))
    first = ended(bench, target=0.95, gpu_hours=1.0)
    used = bench.view(first)["budget"]["gpu_hours_used"]
    assert used > 0.5
    second = bench.start(continues=first, rounds=3)
    plan = bench.store.plan(second)
    assert (plan.continues, plan.parent_plan_id) == (first, None)
    assert plan.spec["source_task"] == {**bench.store.plan(first).spec["source_task"], "rounds": 3}
    assert (plan.limits.gpu_seconds, plan.limits.gpu_seconds_before) == (3600, 0)
    finish(bench, second)
    assert bench.view(second)["budget"]["gpu_hours_used"] < used
    assert bench.view(first)["status"] == "exhausted"  # it stays as it was
    assert "replaced_by" not in bench.view(first)


def test_several_plans_can_go_on_from_the_same_one(gateway):
    bench = gateway()
    first = ended(bench)
    others = [bench.approve(continues=first, rounds=rounds) for rounds in (3, 4)]
    assert [bench.store.plan(one).continues for one in others] == [first, first]


def test_a_third_plan_takes_over_what_the_first_two_have_done(gateway):
    bench = gateway(**{"rounds.evaluate#4": score(0.85)})
    first = ended(bench)
    second = bench.start(continues=first, rounds=3)
    finish(bench, second)
    third = bench.start(continues=second, rounds=4)
    assert [name for name in finish(bench, third) if "#" in name] == [
        "rounds.advice#4",
        "rounds.find#4",
        "rounds.train#4",
        "rounds.evaluate#4",
    ]
    [gear] = bench.view(third)["gears"]
    assert (gear["rounds"], gear["rounds_taken_over"]) == (4, 3)
    assert "rounds_taken_over" not in bench.view(first)["gears"][0]
    taken = {one["plan_id"]: one["steps"] for one in bench.view(third)["taken_over"]}
    # of the first plan what comes before the loop, and two rounds; of the second one the third round
    assert taken == {first: 2 + 2 * 4, second: 4}


@pytest.mark.parametrize("stop", [True, False])
def test_a_plan_can_go_on_with_nothing_changed_from_one_that_did_not_finish(gateway, stop):
    """The user has stopped the first plan in its second round, or its supervisor has given up there."""
    bench = gateway(**{"rounds.train#2": runs if stop else fails(times=1, then=trains)})
    first = bench.start()
    bench.run(first)
    if stop:
        with bench.background(first):
            bench.programs.program("rounds.train#2")
            bench.service.post_command(ANNA, bench.key(), first, CommandKind.STOP, "not now")
        bench.programs.plays["rounds.train#2"] = trains
    else:
        bench.work.carry_on(first)
        bench.service.finish(ANNA, bench.key(), first, "I cannot repair it")
        bench.work.carry_on(first)
    assert bench.status(first) == ("stopped" if stop else "exhausted")
    second = bench.start(continues=first)
    assert [name for name in finish(bench, second) if "#" in name] == [
        "rounds.train#2",
        "rounds.evaluate#2",
    ]
    assert bench.status(second) == "exhausted"


# ---- what the user is shown before they approve it ---------------------------------------------------------
def test_the_proposal_says_what_the_plan_goes_on_from(gateway):
    bench = gateway(**scores(0.5, 0.6, 0.7, 0.8, seconds=360))
    first = ended(bench, target=0.95)
    about = draft(bench, first, rounds=3)["continues"]
    assert about == {
        "plan_id": first,
        "status": "exhausted",
        "reason": bench.reason(first),
        "ended_at": bench.view(first)["ended_at"],
        "finished_steps": 11,  # two before the loop, four in each round, and the score of the test set
        "gpu_hours": 0.6,  # three scores on two GPUs
        "best": 0.7,
        "different": ["rounds goes from 2 to 3"],
    }
    kept = bench.service.propose(ANNA, bench.key(), {"rounds": 3}, continues=first)
    assert kept["summary"]["continues"] == about
    assert kept["task"]["target"] == 0.95
    assert bench.service.proposal(ANNA)["proposal"]["summary"]["continues"] == about


def test_the_domain_warns_of_a_plan_that_would_get_no_further(gateway):
    bench = gateway()
    first = ended(bench)
    assert [one["code"] for one in draft(bench, first)["warnings"]] == ["nothing_new"]
    assert draft(bench, first, rounds=3)["warnings"] == []


def test_a_step_in_an_image_that_the_site_has_replaced_is_not_counted(gateway):
    bench = gateway()
    first = ended(bench)
    offer, images = bench.parts.offer, {**OFFER.images, "gpu_tools": "site/gpu-tools@sha256:9"}
    parts = replace(bench.parts, offer=lambda plan_id: replace(offer(plan_id), images=images))
    bench.service.parts = parts
    about = draft(bench, first, rounds=3)["continues"]
    # three steps need none of the GPU's tools: the comparison of the data, and the advice of each round
    assert (about["finished_steps"], about["steps_in_old_images"]) == (3, 8)


def test_only_an_ended_plan_can_be_gone_on_from(gateway):
    bench = gateway()
    first = bench.start()
    error = refused("plan_not_ended", bench.service.draft, ANNA, {"rounds": 3}, first)
    assert error.detail == {"status": "awaiting_decision"}
    refused("unknown_plan", bench.service.propose, ANNA, bench.key(), {"rounds": 3}, continues="plan-9")
    smaller = bench.change(first, {"rounds": 1}, "one round is enough")["plan_id"]
    bench.work.carry_on(first)
    error = refused("plan_replaced", bench.service.draft, ANNA, {"rounds": 3}, first)
    assert error.detail == {"replaced_by": smaller}


def test_another_conversation_can_go_on_from_a_plan_of_this_site(gateway):
    bench = gateway()
    first = ended(bench, target=0.95)
    second = bench.start(BEN, continues=first, rounds=3)
    assert bench.store.plan(second).spec["source_task"]["target"] == 0.95
    assert "rounds.train#1" not in finish(bench, second)
    refused("unknown_plan", bench.service.owned, BEN, first)  # the plan itself stays the other one's


def test_a_request_id_stands_for_one_plan_to_go_on_from(gateway):
    bench = gateway()
    first, other = ended(bench), ended(bench, target=0.95)
    shown = bench.service.propose(ANNA, "call-again", {"rounds": 3}, continues=first)
    assert bench.service.propose(ANNA, "call-again", {"rounds": 3}, continues=first) == shown
    again = ("idempotency_key_reused", bench.service.propose, ANNA, "call-again", {"rounds": 3})
    refused(*again, continues=other)
    refused(*again)


def test_a_draft_also_stands_for_the_plan_that_it_goes_on_from(gateway):
    """An agent that forgets to name that plan again would have all of its work done once more, and nobody
    would notice."""
    bench = gateway()
    first, other = ended(bench), ended(bench, target=0.95)
    change = {"rounds": 3}
    shown = bench.service.draft(ANNA, change, first)["digest"]
    whole = {**bench.store.plan(first).spec["source_task"], **change}
    assert bench.service.draft(ANNA, whole)["task"] == bench.service.draft(ANNA, change, first)["task"]
    for task, plan_id in ((whole, None), (change, other), ({"rounds": 4}, first)):
        refused("unconfirmed_task", bench.service.propose, ANNA, bench.key(), task, shown, continues=plan_id)
    kept = bench.service.propose(ANNA, bench.key(), change, shown, continues=first)
    assert kept["digest"] == shown == bench.service.proposal(ANNA)["proposal"]["digest"]
    second = bench.service.approve(ANNA, bench.key())["plan_id"]
    assert bench.store.plan(second).continues == first


# ---- settings that the user has agreed to ------------------------------------------------------------------
def agreed(bench, **task):
    """A plan that has ended, with a setting that the user has agreed to."""
    plan_id = bench.start(**task)
    bench.service.ask(ANNA, bench.key(), plan_id, "May I look 3 deep?", {"toy-find": {"depth": 3}})
    bench.service.answer(ANNA, bench.key(), plan_id, "yes", True)
    return plan_id


def with_depth():
    """The workflow file with the setting."""
    document = workflow()
    inner(document, "find")["with"]["depth"] = 3
    return document


def test_what_the_user_has_agreed_to_goes_along(gateway):
    bench = gateway()
    first = agreed(bench)
    finish(bench, first, with_depth())
    shown = draft(bench, first, rounds=3)
    assert shown["agreed_settings"] == {"toy-find": {"depth": 3}}
    second = bench.start(continues=first, rounds=3)
    assert bench.store.plan(second).settings == {"toy-find": {"depth": 3}}
    assert "rounds.find#1" not in finish(bench, second, with_depth())


def test_a_setting_that_does_not_fit_the_new_request_stays_behind(gateway):
    bench = gateway()
    first = agreed(bench)
    finish(bench, first, with_depth())
    assert "agreed_settings" not in draft(bench, first, target=0.95)
    assert bench.store.plan(bench.start(continues=first, target=0.95)).settings == {}


@pytest.mark.parametrize("rounds", [1, 5])
def test_a_changed_plan_keeps_what_the_user_has_agreed_to(gateway, rounds):
    """Whether the change is made at once, or the user has to approve it."""
    bench = gateway()
    first = agreed(bench)
    changed = bench.change(first, {"rounds": rounds})
    if rounds == 5:
        assert changed["summary"]["agreed_settings"] == {"toy-find": {"depth": 3}}
        bench.say(first)
        changed = bench.service.approve(ANNA, bench.key())
    assert bench.store.plan(changed["plan_id"]).settings == {"toy-find": {"depth": 3}}


# ---- what the supervisor starts from -----------------------------------------------------------------------
def test_the_supervisor_starts_from_the_file_that_the_earlier_plan_ran_last(gateway):
    """It has the repairs of that plan: here the loaders that the training needed."""
    bench = gateway(**{"rounds.train": fails(times=1, then=trains)})
    first = bench.start()
    bench.run(first)
    bench.work.carry_on(first)
    repaired = workflow()
    inner(repaired, "train")["with"]["runtime"] = {"loaders": 2}
    finish(bench, first, repaired)

    second = bench.start(continues=first, rounds=3)
    view = bench.view(second)
    assert view["earlier_plan"] == {
        "plan_id": first,
        "status": "exhausted",
        "reason": bench.reason(first),
    }
    [choice] = view["next_gears"]
    assert choice["earlier_file"] == {"plan_id": first, "version": 2}
    file = bench.backend.view.workflow_file(bench.store.plan(second), "data")
    assert (file["state"], file["from_plan"], file["from_version"]) == ("of an earlier plan", first, 2)
    assert "loaders: 2" in file["workflow"] and first not in file["workflow"]
    answer = bench.service.compile(ANNA, bench.key(), second, "data", file["workflow"])
    assert answer["version"] == 1
    bench.service.run(ANNA, bench.key(), second, 1)
    assert bench.backend.view.workflow_file(bench.store.plan(second), "data")["state"] == "started"


def test_an_earlier_file_that_was_made_in_another_way_is_not_the_start(gateway):
    bench = gateway()
    first = ended(bench)
    second = bench.start(continues=first, rounds=3)
    before = bench.domain.choices
    bench.domain.choices = lambda facts: [
        replace(one, leave_out=("compare",)) if facts.plan.plan_id == second else one for one in before(facts)
    ]
    assert "earlier_file" not in bench.view(second)["next_gears"][0]
    refused("unknown_file", bench.backend.view.workflow_file, bench.store.plan(second), "data")


def test_a_plan_that_goes_on_from_nothing_has_no_earlier_file(gateway):
    bench = gateway()
    ended(bench)
    second = bench.start()
    assert "earlier_plan" not in bench.view(second)
    assert "earlier_file" not in bench.view(second)["next_gears"][0]


# ---- what people hear and see ------------------------------------------------------------------------------
def test_the_user_hears_only_of_the_rounds_that_bring_something_new(gateway):
    bench = gateway(**scores(0.5, 0.6, 0.7, 0.8, seconds=360))
    first = ended(bench)
    second = bench.approve(continues=first, rounds=3)
    bench.service.start(ANNA, second, "executor-1")
    [(event, text)] = bench.told(second)
    assert event == "submitted" and f"It goes on from the plan {first}" in text
    bench.carry_on(second)
    heard, scoring = [], bench.engine.score

    def score_run(run_id):  # the last moment before the plan has ended
        heard.extend(bench.told(second))
        return scoring(run_id)

    bench.engine.score = score_run
    finish(bench, second)
    assert heard == [("progress", f"Progress on plan {second}: round 3 of the gear data has ended.")]
    [(event, text)] = bench.told(second)
    assert event == "ended"
    assert f"Finished steps that were not done again: 10 of {first} (0.6 GPU-hours)." in text


def test_a_round_with_the_same_work_as_one_before_in_the_same_plan_is_told(gateway):
    """The engine does not run it twice, but the user has not heard of it."""
    bench = gateway(**{"rounds.find": fails(times=1)})
    first = bench.start()
    bench.run(first)
    bench.work.carry_on(first)
    store = bench.engine_store
    [run] = store.runs(first)
    done = [one for one in store.tries(run.run_id) if one.key.round == 1]
    assert taken_from(store, first, done) == []  # its own work
    again = [replace(one, reused_from=asdict(one.key)) for one in done]
    assert taken_from(store, first, again) == []  # its own work of an earlier round
    assert taken_from(store, "plan-2", again) == [first]
    assert taken_from(store, "plan-2", [*again[1:], *done[:1]]) == []  # it has done one step itself
    assert taken_from(store, "plan-2", []) == []


def test_a_step_that_was_taken_over_shows_its_own_log(gateway):
    bench = gateway()
    first = ended(bench)
    second = bench.start(continues=first, rounds=3)
    finish(bench, second)
    [run] = bench.engine_store.runs(first)
    made = bench.engine_store.last_try(run.run_id, "rounds.train", 2)
    log = made.key.folder(run.folder) / "log.txt"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("epoch 1\nepoch 2")
    plan, view = bench.store.plan(second), bench.backend.view
    assert view.step_logs(plan, "rounds.train", 2)["text"] == "epoch 1\nepoch 2"
    assert view.step_result(plan, "rounds.train", 2)["taken_from"]["run_id"] == run.run_id


def test_the_records_name_the_plan_that_was_gone_on_from(gateway):
    bench = gateway()
    first = ended(bench)
    second = bench.approve(continues=first, rounds=3)
    folder = bench.parts.folder(second)
    assert json.loads((folder / "plan.json").read_text())["continues"] == first
    assert json.loads((folder / "delivery" / "request_trace.json").read_text())["continues"] == first
    bench.service.propose(ANNA, bench.key(), {"rounds": 4}, continues=first)
    evidence = PlanEvidence(bench.parts, LogReader(bench.folder / "logs"))
    assert evidence.of_conversation(ANNA)["proposal"]["continues"] == first
    created = evidence.history(bench.store.plan(second))["events"][0]
    assert (created["what"], created["continues"]) == ("created", first)
    assert bench.view(second)["continues"] == first


# ---- an ended plan stays as it is --------------------------------------------------------------------------
def test_an_ended_plan_is_not_changed_and_the_refusal_says_what_to_do(gateway):
    bench = gateway()
    first = ended(bench)
    for call, code in (
        ((bench.service.post_command, CommandKind.CHANGE, "one more round"), "plan_ended"),
        ((bench.service.resume,), "plan_not_failed"),
    ):
        error = refused(code, call[0], ANNA, bench.key(), first, *call[1:])
        assert "A new plan can go on from it" in error.message
    assert bench.store.commands(first) == []


def test_a_change_of_a_plan_that_goes_on_still_knows_the_first_one(gateway):
    bench = gateway()
    first = ended(bench)
    second = bench.start(continues=first, rounds=4)
    third = bench.change(second, {"rounds": 3}, "three are enough")["plan_id"]
    plan = bench.store.plan(third)
    assert (plan.parent_plan_id, plan.continues) == (second, first)
    assert bench.store.earlier(third) == [second, first]
