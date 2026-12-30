# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the user and the agents can do with a plan, and what they cannot."""

import json
import logging

import pytest
from compile_support import inner, workflow
from plan_support import ANNA, BEN, PlanBench, score, scores
from workflow_support import fails

from khai.core.errors import ConflictError, NotFoundError, ValidationError
from khai.core.workflow.names import Cause, CommandKind
from khai.harness.workflow.plans.record import RECORD_FILE

ASKED = {"message_id": "request:1", "text": "reach 0.9 with my data"}
APPROVED = {"message_id": "request:2", "text": "yes, go"}


@pytest.fixture
def bench(tmp_path):
    bench = PlanBench(tmp_path)
    yield bench
    bench.engine.close()


def refused(code, call, *arguments, **options):
    """The error that a call is refused with."""
    kinds = (ConflictError, NotFoundError, ValidationError)
    with pytest.raises(kinds) as error:
        call(*arguments, **options)
    assert error.value.code == code
    return error.value


def wrong_file():
    """A workflow file with a step that no card has."""
    document = workflow()
    inner(document, "train")["uses"] = "toy-train/tarin"
    return document


# ---- a plan before it exists -------------------------------------------------------------------------------
def test_a_plan_is_created_exactly_as_it_was_shown(bench):
    shown = bench.service.propose(ANNA, "call-1", {"target": 0.8}, origin={"request": ASKED, "intent": "0.8"})
    assert shown["task"] == {"target": 0.8, "rounds": 2, "gpu_hours": 10.0, "hours": None, "gears": ["data"]}
    assert shown["defaults_applied"] == ["gears", "gpu_hours", "hours", "rounds"]

    created = bench.service.approve(ANNA, "call-2", [ASKED, APPROVED])
    assert created["status"] == "queued"
    assert created["task"] == shown["task"]
    assert created["terms"] == "on the test's own workers"
    assert bench.service.proposal(ANNA) == {"proposal": None}
    refused("no_proposal", bench.service.approve, ANNA, "call-3")

    folder = bench.parts.folder(created["plan_id"])
    record = json.loads((folder / RECORD_FILE).read_text())
    assert record["approved"]["digest"] == shown["digest"]
    assert record["approved"]["summary"] == shown["summary"]
    assert record["user_prompts"] == [ASKED, APPROVED]
    assert record["resolved"] == {"server": "one"}
    trace = json.loads((folder / "delivery" / "request_trace.json").read_text())
    assert trace["proposal"]["request"]["message_id"] == "request:1"
    assert trace["proposal"]["intent"] == "0.8"
    assert trace["approval"]["request"]["message_id"] == "request:2"


def test_a_plan_keeps_the_servers_that_the_site_had_when_it_was_approved(bench):
    first = bench.approve()
    bench.site["server"] = "two"
    second = bench.approve()
    kept = [bench.store.plan(plan_id).servers for plan_id in (first, second)]
    assert kept == [{"server": "one"}, {"server": "two"}]


def test_each_conversation_has_one_proposal_the_newest(bench):
    bench.service.propose(ANNA, "call-1", {"target": 0.8})
    bench.service.propose(ANNA, "call-2", {"target": 0.7})
    bench.service.propose(BEN, "call-1", {"target": 0.6})
    assert bench.service.proposal(ANNA)["proposal"]["task"]["target"] == 0.7
    assert bench.service.proposal(BEN)["proposal"]["task"]["target"] == 0.6


def test_only_the_exact_draft_that_was_checked_is_proposed(bench):
    draft = bench.domain.draft({"target": 0.8})
    error = refused(
        "unconfirmed_task", bench.service.propose, ANNA, "call-1", {"target": 0.7}, draft["digest"]
    )
    assert error.detail["expected_digest"] != draft["digest"]
    assert bench.service.propose(ANNA, "call-2", {"target": 0.8}, draft["digest"])["proposed"]


def test_a_draft_is_checked_and_nothing_of_it_is_kept(bench, caplog):
    caplog.set_level(logging.WARNING)
    draft = bench.service.draft(ANNA, {"target": 0.8})
    assert (draft["task"]["rounds"], "rounds" in draft["defaults_applied"]) == (2, True)
    assert bench.service.proposal(ANNA) == {"proposal": None}
    refused("invalid_task", bench.service.draft, ANNA, {"taregt": 0.8})
    [(event, said)] = [(one.getMessage(), one.khai_event_fields) for one in caplog.records]
    assert (event, said["session_id"], said["error_code"]) == ("plan.draft_refused", ANNA, "invalid_task")
    assert said["task"] == {"taregt": 0.8}


def test_a_proposal_that_the_site_has_outdated_cannot_be_approved(bench):
    bench.service.propose(ANNA, "call-1", {})
    bench.site["server_changed"] = True
    assert bench.service.proposal(ANNA)["proposal"]["summary"]["warnings"][0]["code"] == "server_changed"
    refused("server_changed", bench.service.approve, ANNA, "call-2")
    assert bench.store.plans() == []

    bench.site["server_changed"] = False  # a refusal is not saved, so the same call can be made again
    assert bench.service.approve(ANNA, "call-2")["status"] == "queued"


def test_the_requests_of_an_earlier_plan_are_not_counted_for_the_next(bench):
    bench.service.propose(ANNA, "call-1", {})
    bench.service.approve(ANNA, "call-2", [ASKED, APPROVED])
    more = [{"message_id": "request:3", "text": "and now 0.8"}, {"message_id": "request:4", "text": "yes"}]
    bench.service.propose(ANNA, "call-3", {"target": 0.8})
    created = bench.service.approve(ANNA, "call-4", [ASKED, APPROVED, *more])
    assert created["request_trace"]["requests"] == ["request:3", "request:4"]


# ---- request ids and conversations -------------------------------------------------------------------------
def test_a_repeated_call_gets_the_first_answer_and_does_nothing_again(bench):
    first = bench.service.propose(ANNA, "call-1", {"target": 0.8})
    assert bench.service.propose(ANNA, "call-1", {"target": 0.8}) == first
    created = bench.service.approve(ANNA, "call-2")
    assert bench.service.approve(ANNA, "call-2") == created
    assert len(bench.store.plans()) == 1

    plan_id = created["plan_id"]
    bench.service.start(ANNA, plan_id, "executor-1")
    bench.carry_on(plan_id)
    version = bench.service.compile(ANNA, "call-3", plan_id, "data", bench.file(plan_id))
    assert bench.service.compile(ANNA, "call-3", plan_id, "data", bench.file(plan_id)) == version
    assert len(bench.store.files(plan_id)) == 1
    started = bench.service.run(ANNA, "call-4", plan_id, 1)
    assert bench.service.run(ANNA, "call-4", plan_id, 1) == started
    assert len(bench.engine_store.runs(plan_id)) == 1


def test_a_request_id_cannot_be_used_for_another_call(bench):
    bench.service.propose(ANNA, "call-1", {"target": 0.8})
    refused("idempotency_key_reused", bench.service.propose, ANNA, "call-1", {"target": 0.7})
    refused("idempotency_key_reused", bench.service.approve, ANNA, "call-1")
    assert bench.service.propose(BEN, "call-1", {"target": 0.7})["proposed"]  # another conversation may


def test_a_plan_of_another_conversation_is_unknown(bench):
    plan_id = bench.start()
    service, file = bench.service, bench.file(plan_id)
    for call, arguments in (
        (service.compile, ("data", file)),
        (service.run, (1,)),
        (service.cancel, ("enough",)),
        (service.ask, ("may I?",)),
        (service.finish, ()),
        (service.answer, ("yes", True)),
        (service.resume, ()),
        (service.replan, ({"rounds": 1}, "less")),
        (service.post_command, (CommandKind.STOP, "stop it")),
    ):
        refused("unknown_plan", call, BEN, bench.key(), plan_id, *arguments)
    refused("unknown_plan", bench.backend.status, BEN, plan_id)
    refused("unknown_plan", bench.backend.runs, BEN, plan_id, 5)
    refused("unknown_plan", service.start, BEN, plan_id, "executor-2")
    refused("unknown_plan", service.record_run, BEN, plan_id, {"agent": "a", "report": "r"})
    refused("unknown_plan", bench.backend.reported, BEN, plan_id, "submitted")
    assert bench.status(plan_id) == "awaiting_decision"


# ---- one executor at a time --------------------------------------------------------------------------------
def test_a_plan_starts_once_and_belongs_to_one_executor(bench):
    plan_id = bench.start()
    refused("plan_not_queued", bench.service.start, ANNA, plan_id, "executor-2")
    assert bench.backend.status(ANNA, plan_id, lease="executor-1")["next"] == "decide"
    refused("plan_leased", bench.backend.status, ANNA, plan_id, lease="executor-2")
    bench.clock.now += bench.options.lease_seconds
    assert bench.backend.status(ANNA, plan_id, lease="executor-2")["next"] == "decide"
    refused("plan_leased", bench.backend.status, ANNA, plan_id, lease="executor-1")


# ---- the supervisor's workflow files -----------------------------------------------------------------------
def test_a_wrong_file_tells_every_problem_and_starts_nothing(bench):
    plan_id = bench.start()
    answer = bench.compile(plan_id, document=wrong_file())
    assert answer["version"] is None
    assert any("toy-train/tarin" in problem for problem in answer["problems"])
    assert answer["tries_left"] == 2
    refused("not_compiled", bench.service.run, ANNA, bench.key(), plan_id, 1)
    assert bench.engine_store.runs(plan_id) == []


def test_text_that_is_no_yaml_is_a_wrong_file_too(bench):
    answer = bench.service.compile(ANNA, bench.key(), bench.start(), "data", "steps: [")
    assert answer["version"] is None and len(answer["problems"]) == 1


def test_three_wrong_files_in_a_row_end_the_plan_with_the_last_problems(bench):
    plan_id = bench.start()
    for left in (2, 1, 0):
        assert bench.compile(plan_id, document=wrong_file())["tries_left"] == left
    refused("no_decision_due", bench.compile, plan_id)
    bench.work.carry_on(plan_id)
    assert bench.status(plan_id) == "failed"
    assert "wrong too often" in bench.reason(plan_id) and "toy-train/tarin" in bench.reason(plan_id)


def test_a_right_file_and_a_resume_give_new_tries(bench):
    plan_id = bench.start()
    for file in (wrong_file(), wrong_file(), None, wrong_file(), wrong_file()):
        bench.compile(plan_id, document=file)
    assert bench.status(plan_id) == "awaiting_decision"
    bench.compile(plan_id, document=wrong_file())
    bench.work.carry_on(plan_id)
    assert bench.status(plan_id) == "failed"

    bench.clock.now += 1
    assert bench.service.resume(ANNA, bench.key(), plan_id)["status"] == "running"
    bench.carry_on(plan_id)
    assert bench.status(plan_id) == "awaiting_decision"
    assert bench.compile(plan_id, document=wrong_file())["tries_left"] == 2


def test_a_repair_that_was_wrong_too_often_can_be_tried_again_after_a_resume(bench):
    bench.programs.plays["baseline"] = fails()
    plan_id = bench.start()
    bench.run(plan_id)
    bench.carry_on(plan_id)
    for _ in range(3):
        bench.compile(plan_id, document=wrong_file())
    bench.carry_on(plan_id)
    assert bench.status(plan_id) == "failed"

    bench.clock.now += 1
    assert bench.service.resume(ANNA, bench.key(), plan_id)["status"] == "awaiting_decision"
    assert bench.compile(plan_id)["version"] == 2  # the failed step still waits for its repair


def test_only_a_file_that_was_checked_last_can_run(bench):
    plan_id = bench.start()
    bench.compile(plan_id)
    refused("not_compiled", bench.service.run, ANNA, bench.key(), plan_id, 2)
    bench.compile(plan_id, document=wrong_file())
    assert bench.service.run(ANNA, bench.key(), plan_id, 1)["version"] == 1  # the last right one


def test_a_file_that_was_checked_before_the_plan_changed_has_to_be_checked_again(bench):
    plan_id = bench.start()
    bench.compile(plan_id)
    bench.clock.now += 1
    bench.service.ask(ANNA, bench.key(), plan_id, "Is this fine?")
    bench.clock.now += 1
    bench.service.answer(ANNA, bench.key(), plan_id, "yes", True)
    refused("not_compiled", bench.service.run, ANNA, bench.key(), plan_id, 1)


def test_a_gear_that_the_plan_does_not_have_is_refused(bench):
    plan_id = bench.start(gears=["data", "model"])
    error = refused("gear_not_allowed", bench.compile, plan_id, "speed")
    assert list(error.detail["gears"]) == ["data", "model"]


def test_nothing_is_decided_for_a_plan_that_waits_for_no_decision(bench):
    plan_id = bench.approve()
    for call, arguments in (
        (bench.service.compile, ("data", "")),
        (bench.service.run, (1,)),
        (bench.service.ask, ("may I?",)),
        (bench.service.finish, ()),
    ):
        refused("no_decision_due", call, ANNA, bench.key(), plan_id, *arguments)
    refused("no_workflow_runs", bench.service.cancel, ANNA, bench.key(), plan_id, "enough")
    refused("no_question", bench.service.answer, ANNA, bench.key(), plan_id, "yes", True)


def test_a_plan_that_has_run_nothing_cannot_be_finished(bench):
    plan_id = bench.start()
    refused("nothing_has_run", bench.service.finish, ANNA, bench.key(), plan_id, "I would rather not")
    assert bench.status(plan_id) == "awaiting_decision"


def test_a_supervisor_that_never_decides_ends_the_plan(bench):
    plan_id = bench.start()
    for number in range(1, 5):
        bench.service.record_run(ANNA, plan_id, {"agent": "supervisor", "report": f"thinking {number}"})
    assert bench.status(plan_id) == "awaiting_decision"
    bench.service.record_run(ANNA, plan_id, {"agent": "supervisor", "report": "I cannot do it"})
    bench.work.carry_on(plan_id)
    assert bench.status(plan_id) == "failed"
    assert bench.reason(plan_id) == (
        "the plan waits for the plan supervisor, which decides nothing: it needs the workflow file of its"
        " first gear\nIt said: I cannot do it"
    )


def test_reports_from_before_the_last_decision_do_not_count_as_idle(bench):
    plan_id = bench.start(gears=["data", "model"])
    for number in range(4):
        bench.service.record_run(ANNA, plan_id, {"agent": "supervisor", "report": f"thinking {number}"})
    bench.clock.now += 1
    bench.run(plan_id)
    bench.work.carry_on(plan_id)
    bench.clock.now += 1
    bench.service.record_run(ANNA, plan_id, {"agent": "supervisor", "report": "one more thought"})
    assert bench.status(plan_id) == "awaiting_decision"


# ---- a question to the user --------------------------------------------------------------------------------
def test_a_setting_that_the_user_agrees_to_is_part_of_the_plan(bench):
    plan_id = bench.start()
    file = workflow()
    inner(file, "find")["with"]["depth"] = 3
    refused_file = bench.compile(plan_id, document=file)
    assert any("depth" in problem for problem in refused_file["problems"])

    settings = {"toy-find": {"depth": 3}}
    asked = bench.service.ask(ANNA, bench.key(), plan_id, "May I look 3 deep?", settings)
    assert (bench.status(plan_id), bench.view(plan_id)["next"]) == ("awaiting_answer", "wait")
    assert bench.view(plan_id)["question"]["text"] == "May I look 3 deep?"
    bench.clock.now += 5
    answered = bench.service.answer(ANNA, bench.key(), plan_id, "yes, do it", True)
    assert answered["question_id"] == asked["question_id"]
    assert bench.view(plan_id)["settings"] == settings
    assert bench.view(plan_id)["question"]["answer"] == "yes, do it"
    assert bench.compile(plan_id, document=file)["version"] == 1


def test_a_setting_that_the_user_refuses_stays_out_of_the_plan(bench):
    plan_id = bench.start()
    bench.service.ask(ANNA, bench.key(), plan_id, "May I look 3 deep?", {"toy-find": {"depth": 3}})
    bench.service.answer(ANNA, bench.key(), plan_id, "no", False)
    assert "settings" not in bench.view(plan_id)
    assert bench.view(plan_id)["question"]["agreed"] is False
    assert bench.status(plan_id) == "awaiting_decision"


def test_settings_that_the_plan_could_not_take_are_refused_before_the_user_is_asked(bench):
    plan_id = bench.start()
    for settings in (
        {"toy-fnid": {"depth": 3}},
        {"toy-find": {"depht": 3}},
        {"toy-find": {"depth": "deep"}},
        {"toy-find": {"depth": 3, "width": 5}},  # an odd width takes no depth
    ):
        refused("invalid_settings", bench.service.ask, ANNA, bench.key(), plan_id, "May I?", settings)
    assert bench.store.questions(plan_id) == []


def test_a_setting_is_fine_when_one_of_the_next_gears_can_use_it(bench):
    settings = {"toy-find": {"depth": 3}}
    no_search = {"skills": frozenset({"toy-score", "toy-train"})}
    bench.site["approved"] = {"data": no_search}
    plan_id = bench.start(gears=["data", "more"])
    assert bench.service.ask(ANNA, bench.key(), plan_id, "May I look 3 deep?", settings)["question_id"]
    bench.service.answer(ANNA, bench.key(), plan_id, "no", False)
    bench.site["approved"]["more"] = no_search
    refused("invalid_settings", bench.service.ask, ANNA, bench.key(), plan_id, "May I?", settings)


def test_agreed_settings_add_up_and_have_to_fit_together(bench):
    plan_id = bench.start()
    for settings in ({"toy-find": {"depth": 3}}, {"toy-find": {"width": 4}}):
        bench.service.ask(ANNA, bench.key(), plan_id, "May I?", settings)
        bench.service.answer(ANNA, bench.key(), plan_id, "yes", True)
    assert bench.store.plan(plan_id).settings == {"toy-find": {"depth": 3, "width": 4}}
    odd = {"toy-find": {"width": 5}}  # right by itself, but not with the depth that the user agreed to
    refused("invalid_settings", bench.service.ask, ANNA, bench.key(), plan_id, "May I?", odd)


# ---- the user's wishes for a plan --------------------------------------------------------------------------
def test_a_change_waits_for_the_supervisor_and_a_stop_for_nobody(bench):
    plan_id = bench.start()
    change = bench.service.post_command(ANNA, bench.key(), plan_id, CommandKind.CHANGE, "only one round")
    assert (change["status"], bench.view(plan_id)["next"]) == ("pending", "command")
    assert bench.view(plan_id)["commands"][0]["text"] == "only one round"
    report = {"agent": "supervisor", "report": "It has one round now", "command_id": change["command_id"]}
    bench.service.record_run(ANNA, plan_id, report)
    assert bench.view(plan_id)["next"] == "decide"

    stop = bench.service.post_command(ANNA, bench.key(), plan_id, CommandKind.STOP, "stop it")
    assert (stop["status"], bench.status(plan_id)) == ("handled", "stopping")
    bench.work.carry_on(plan_id)
    assert (bench.status(plan_id), bench.reason(plan_id)) == ("stopped", "the user stopped it")
    refused("plan_ended", bench.service.post_command, ANNA, bench.key(), plan_id, CommandKind.STOP, "again")


def test_a_queued_plan_can_be_stopped(bench):
    plan_id = bench.approve()
    bench.service.post_command(ANNA, bench.key(), plan_id, CommandKind.STOP, "I changed my mind")
    bench.work.carry_on(plan_id)
    assert bench.status(plan_id) == "stopped"
    refused("plan_not_queued", bench.service.start, ANNA, plan_id, "executor-1")


# ---- a changed plan ----------------------------------------------------------------------------------------
def test_a_change_that_only_makes_a_plan_smaller_goes_on_at_once(bench):
    plan_id = bench.start(gpu_hours=2.0, hours=5.0)
    bench.clock.now += 3600
    command = bench.service.post_command(ANNA, bench.key(), plan_id, CommandKind.CHANGE, "only one round")
    waiting = bench.service.post_command(ANNA, bench.key(), plan_id, CommandKind.CHANGE, "and hurry")
    changed = bench.service.replan(ANNA, bench.key(), plan_id, {"rounds": 1}, "one round is enough")

    new = bench.store.plan(changed["plan_id"])
    assert (new.status, new.parent_plan_id) == ("queued", plan_id)
    assert new.spec["source_task"]["rounds"] == 1
    assert (new.limits.wall_seconds, new.limits.wall_seconds_before) == (5 * 3600, 3600)  # an hour is used
    assert changed["request_trace"]["commands"] == [command["command_id"]]
    # the command in hand stays with the old plan until it is handled, the other one moves
    assert [one.command_id for one in bench.store.commands(plan_id, pending=True)] == [command["command_id"]]
    assert [one.command_id for one in bench.store.commands(new.plan_id)] == [waiting["command_id"]]

    bench.work.carry_on(plan_id)
    assert bench.status(plan_id) == "stopped"
    assert bench.reason(plan_id) == f"replaced by {new.plan_id}: one round is enough"
    assert bench.view(plan_id)["replaced_by"] == new.plan_id
    for call in (bench.service.resume, lambda *who: bench.service.replan(*who, {"rounds": 1}, "again")):
        assert refused("plan_replaced", call, ANNA, bench.key(), plan_id).detail["replaced_by"] == new.plan_id

    bench.clock.now += 600  # it waits for its turn, which does not count
    bench.service.start(ANNA, new.plan_id, "executor-1")
    assert bench.store.plan(new.plan_id).deadline == bench.clock.now + 4 * 3600


def test_nobody_changes_a_plan_unless_the_user_wants_it(bench):
    plan_id = bench.start()
    refused("no_command", bench.service.replan, ANNA, bench.key(), plan_id, {"rounds": 1}, "it is slow")
    bench.service.post_command(ANNA, bench.key(), plan_id, CommandKind.CHANGE, "more rounds")
    bench.say(plan_id, "I would rather not")
    refused("no_command", bench.service.replan, ANNA, bench.key(), plan_id, {"rounds": 1}, "it is slow")
    assert (len(bench.store.plans()), bench.store.proposal(ANNA)) == (1, None)


def test_a_change_that_can_cost_more_needs_the_users_approval_and_the_old_plan_goes_on(bench):
    plan_id = bench.start()
    shown = bench.change(plan_id, {"rounds": 5}, "more rounds")
    assert shown["approval_needed"] == ["rounds goes from 2 to 5"]
    assert shown["summary"]["replaces"]["plan_id"] == plan_id
    assert bench.status(plan_id) == "awaiting_decision"
    assert len(bench.store.plans()) == 1

    bench.say(plan_id)
    created = bench.service.approve(ANNA, bench.key(), [APPROVED])
    assert created["parent_plan_id"] == plan_id
    assert bench.store.plan(created["plan_id"]).limits.gpu_seconds_before == 0  # a budget of its own
    bench.work.carry_on(plan_id)
    assert bench.status(plan_id) == "stopped"


def test_a_changed_plan_can_be_approved_only_once_the_user_has_heard_of_it(bench):
    """The supervisor makes the change while nobody talks to the user. A "yes" that the user says at that
    moment is about something else."""
    plan_id = bench.start()
    bench.change(plan_id, {"rounds": 5}, "more rounds")
    refused("approval_pending", bench.service.approve, ANNA, "call-yes", [ASKED, APPROVED])
    [command] = bench.store.commands(plan_id, pending=True)
    said = {"agent": "supervisor", "report": "Five rounds", "command_id": command.command_id}
    bench.service.record_run(ANNA, plan_id, said)  # saved, but not told yet
    refused("approval_pending", bench.service.approve, ANNA, "call-yes", [ASKED, APPROVED])
    assert len(bench.store.plans()) == 1

    assert [event for event, _ in bench.told(plan_id)] == ["submitted", "handled"]
    assert bench.service.approve(ANNA, "call-yes", [ASKED, APPROVED])["parent_plan_id"] == plan_id


def test_a_second_change_is_made_to_the_proposal_that_waits(bench):
    plan_id = bench.start()
    bench.change(plan_id, {"rounds": 5}, "more rounds")
    shown = bench.change(plan_id, {"target": 0.8}, "and a lower target")
    assert (shown["task"]["rounds"], shown["task"]["target"]) == (5, 0.8)
    other = bench.start(target=0.7)
    assert bench.change(other, {"rounds": 3}, "more")["task"]["target"] == 0.7


def test_a_value_that_khai_had_added_is_still_not_the_users_after_a_change(bench):
    plan_id = bench.start(target=0.8)
    smaller = bench.change(plan_id, {"rounds": 1}, "one round is enough")
    assert bench.store.plan(smaller["plan_id"]).spec["defaults_applied"] == ["gears", "gpu_hours", "hours"]

    other = bench.start(target=0.7)
    shown = bench.change(other, {"rounds": 5}, "more rounds")
    assert shown["defaults_applied"] == ["gears", "gpu_hours", "hours"]
    shown = bench.change(other, {"gpu_hours": 12.0}, "and more hours")
    assert shown["defaults_applied"] == ["gears", "hours"]


def test_a_change_of_a_plan_that_has_ended_meanwhile_is_a_new_plan_to_approve(bench):
    plan_id = bench.start()
    bench.run(plan_id)
    bench.service.post_command(ANNA, bench.key(), plan_id, CommandKind.CHANGE, "once more")
    bench.work.carry_on(plan_id)
    assert bench.status(plan_id) == "exhausted"
    shown = bench.service.replan(ANNA, bench.key(), plan_id, {"rounds": 1}, "once more")
    assert "has ended" in shown["approval_needed"][0]
    bench.say(plan_id)
    created = bench.service.approve(ANNA, bench.key())
    assert (created["parent_plan_id"], created["parent_status"]) == (plan_id, "exhausted")
    assert bench.status(plan_id) == "exhausted"  # what it reached stays


def test_a_change_that_says_nothing_is_refused(bench):
    plan_id = bench.start()
    refused("invalid_change", bench.change, plan_id, {})
    assert bench.status(plan_id) == "awaiting_decision"


def test_a_change_that_leaves_nothing_of_the_limits_is_refused(bench):
    plan_id = bench.start(hours=5.0)
    bench.clock.now += 2 * 3600
    error = refused("nothing_left", bench.change, plan_id, {"hours": 1.0})
    assert error.detail["hours_used"] == 2
    assert bench.status(plan_id) == "awaiting_decision"


# ---- a failed plan -----------------------------------------------------------------------------------------
def test_only_a_failed_or_a_waiting_plan_can_be_resumed(bench):
    plan_id = bench.approve()
    refused("plan_not_failed", bench.service.resume, ANNA, bench.key(), plan_id)
    bench.service.start(ANNA, plan_id, "executor-1")
    refused("plan_not_failed", bench.service.resume, ANNA, bench.key(), plan_id)


def failed_plan(bench, note="the program is broken", **task):
    """A plan whose first program fails, and whose supervisor has given up."""
    plan_id = bench.start(**task)
    bench.run(plan_id)
    bench.work.carry_on(plan_id)
    bench.service.finish(ANNA, bench.key(), plan_id, note)
    bench.work.carry_on(plan_id)
    assert bench.status(plan_id) == "failed"
    return plan_id


def test_what_the_user_says_with_a_resume_is_for_the_supervisor(tmp_path):
    """The step is not run again as it is: the supervisor decides, with the user's words before it."""
    bench = PlanBench(tmp_path, baseline=fails(times=1, then=score(0.5)))
    plan_id = failed_plan(bench)
    bench.clock.now += 60
    assert bench.service.resume(ANNA, bench.key(), plan_id, "look at the other half")["status"] == (
        "awaiting_decision"
    )
    assert bench.reason(plan_id) == "the user resumed it and says: look at the other half"
    assert bench.view(plan_id)["next"] == "decide"
    assert (bench.store.plan(plan_id).lost_seconds, bench.programs.names().count("baseline~2")) == (60, 0)
    bench.run(plan_id)
    bench.work.carry_on(plan_id)
    assert bench.status(plan_id) == "exhausted"
    bench.engine.close()


def test_the_time_in_which_a_failed_plan_stood_still_does_not_count(tmp_path):
    broken = fails(times=1, then=score(0.5))
    bench = PlanBench(tmp_path, **{**scores(0.5, 0.95), "baseline": broken})
    plan_id = failed_plan(bench, hours=1.0)
    bench.clock.now += 2 * 3600
    assert bench.service.resume(ANNA, bench.key(), plan_id)["status"] == "running"
    bench.work.carry_on(plan_id)
    assert bench.status(plan_id) == "candidate_found"
    bench.engine.close()


def test_the_users_words_need_a_step_that_has_failed(bench):
    problem = ValidationError("no_such_file", "the file of the model is not there")
    bench.site["prepare"] = lambda facts, report: (_ for _ in ()).throw(problem)
    plan_id = bench.approve()
    bench.service.start(ANNA, plan_id, "executor-1")
    bench.carry_on(plan_id)
    assert bench.status(plan_id) == "failed"
    refused("no_failed_step", bench.service.resume, ANNA, bench.key(), plan_id, "use another file")
    del bench.site["prepare"]
    assert bench.service.resume(ANNA, bench.key(), plan_id)["status"] == "running"


def test_a_plan_that_waits_for_a_worker_listens_to_the_user(tmp_path):
    lost = fails(Cause.WORKER_LOST, "the worker is gone")
    bench = PlanBench(tmp_path, baseline=lost)
    plan_id = bench.start()
    bench.run(plan_id)
    bench.work.carry_on(plan_id)
    assert bench.status(plan_id) == "running" and bench.store.plan(plan_id).retry_at is not None
    assert bench.service.resume(ANNA, bench.key(), plan_id, "end it here")["status"] == "awaiting_decision"
    assert bench.store.plan(plan_id).retry_at is None
    bench.engine.close()


def test_the_user_gives_the_supervisor_new_tries_to_repair_a_step(tmp_path):
    """Two repairs of a step are enough for an agent alone. After that it has to ask the user, and what the
    user says would be of no use without another try."""
    bench = PlanBench(tmp_path, baseline=fails())
    plan_id = bench.start()
    bench.run(plan_id)
    bench.work.carry_on(plan_id)

    def repair():
        bench.service.run(ANNA, bench.key(), plan_id)
        bench.work.carry_on(plan_id)

    def no_more():
        refused("repair_limit", bench.service.run, ANNA, bench.key(), plan_id)

    for _ in range(2):
        repair()
    no_more()
    bench.service.ask(ANNA, bench.key(), plan_id, "May I look 3 deep?", {"toy-find": {"depth": 3}})
    bench.service.answer(ANNA, bench.key(), plan_id, "yes", True)
    for _ in range(2):
        repair()
    no_more()
    bench.service.finish(ANNA, bench.key(), plan_id)
    bench.work.carry_on(plan_id)
    bench.service.resume(ANNA, bench.key(), plan_id, "once more, please")
    repair()
    assert bench.status(plan_id) == "awaiting_decision"
    bench.engine.close()


def test_a_resumed_plan_runs_the_step_again_that_the_supervisor_gave_up_on(tmp_path):
    plays = {**scores(0.5, 0.95), "rounds.train": fails(times=1)}
    bench = PlanBench(tmp_path, **{"baseline": fails(times=1, then=plays["baseline"])})
    plan_id = bench.start()
    bench.run(plan_id)
    bench.work.carry_on(plan_id)
    assert bench.status(plan_id) == "awaiting_decision"
    bench.service.finish(ANNA, bench.key(), plan_id, "the program is broken")
    bench.work.carry_on(plan_id)
    assert bench.status(plan_id) == "failed"
    assert bench.told(plan_id)[-1][0] == "ended"

    bench.clock.now += 7200  # the user repairs the program
    assert bench.service.resume(ANNA, bench.key(), plan_id)["status"] == "running"
    plan = bench.store.plan(plan_id)
    assert (plan.lost_seconds, plan.ended_at, plan.delivery, plan.decision) == (7200, None, None, None)
    bench.work.carry_on(plan_id)
    assert bench.status(plan_id) == "exhausted"
    names = bench.programs.names()
    assert names.count("train_set") == 1 and "baseline~2" in names  # what was done is not done again
    assert bench.told(plan_id)[-1][0] == "ended"  # the user hears of the new end too
    bench.engine.close()
