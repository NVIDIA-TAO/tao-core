# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The plan scheduler (thread 2) and the plan executor (thread 3), one round at a time."""

import asyncio
import threading

import pytest

from khai.core.errors import ConflictError
from khai.harness.agents.agent_tasks import AgentTaskResult, AnsweredBy, DefaultAnswers
from khai.harness.agents.plan_supervisor import PLAN_SUPERVISOR, PlanSupervisor
from khai.harness.cv.loop.backend import CvPlanBackend
from khai.harness.planning.manager import (
    RAW_ERROR_MAX_CHARS,
    PlanScheduler,
    automatic_message,
    queue_places,
    without_raw_error,
)
from khai.harness.projects.supervisor import PlanExecutor

OWNER = "session-1"


def _backend(tmp_path, actions):
    return CvPlanBackend(tmp_path / "khai-cv.json", run=actions)


class FakeRun:
    def __init__(self, report="decided", error=None):
        self.report, self.error, self.plan_id = report, error, "plan-1"


class FakeSupervisor:
    name = PLAN_SUPERVISOR.name
    supervise = PlanSupervisor.supervise  # builds the task as the real one does, then calls run

    def __init__(self):
        self.tasks, self.inputs = [], []

    async def run(self, task, owner, earlier_reports):
        self.tasks.append((task.plan_id, owner, list(earlier_reports)))
        self.inputs.append(task.to_input())
        return FakeRun()


class Actions:
    """Canned khai.cv outputs per action; records every call."""

    def __init__(self, outputs):
        self.outputs, self.calls = outputs, []

    def __call__(self, config_path, owner, action, values):
        self.calls.append((owner, action, dict(values)))
        output = self.outputs[action]
        if isinstance(output, Exception):
            raise output
        return output


def _executor(tmp_path, actions, supervisor=None, max_plans=1):
    return PlanExecutor(_backend(tmp_path, actions), supervisor or FakeSupervisor(), 0.0, max_plans)


def test_the_executor_asks_the_plan_supervisor_when_the_plan_waits_for_a_decision(tmp_path):
    actions = Actions(
        {
            "status": {"next": "decide", "commands": []},
            "runs": {"runs": [{"report": "teacher A misses the KPI"}]},
            "record-run": {},
        }
    )
    supervisor = FakeSupervisor()
    executor = _executor(tmp_path, actions, supervisor)

    ended = asyncio.run(executor.step({"plan_id": "plan-1", "owner": OWNER}))

    assert ended is False
    assert supervisor.tasks == [("plan-1", OWNER, ["teacher A misses the KPI"])]
    status_call, _, record_call = actions.calls
    assert status_call[1:] == ("status", {"plan_id": "plan-1", "lease": executor.executor_id})
    assert record_call[1:] == (
        "record-run",
        {"plan_id": "plan-1", "run": {"agent": "khai-plan-supervisor", "report": "decided"}},
    )


@pytest.mark.parametrize("next_action", ["wait", "queued"])
def test_the_executor_only_advances_a_plan_that_has_nothing_to_decide(tmp_path, next_action):
    actions = Actions({"status": {"next": next_action, "commands": []}})
    supervisor = FakeSupervisor()

    assert (
        asyncio.run(_executor(tmp_path, actions, supervisor).step({"plan_id": "p", "owner": OWNER})) is False
    )
    assert supervisor.tasks == []


def test_an_idle_plan_ends_its_execution(tmp_path):
    """A task plan waiting idle for a follow-up drives nothing and holds no slot: its step
    ends the execution (the plan re-enters through the queue when a follow-up starts it)."""
    actions = Actions({"status": {"next": "follow_up", "commands": []}})
    supervisor = FakeSupervisor()

    assert (
        asyncio.run(
            _executor(tmp_path, actions, supervisor).step({"plan_id": "p", "owner": OWNER})
        )
        is True
    )
    assert supervisor.tasks == []


def test_an_idle_plans_pending_command_is_supervised_before_its_execution_ends(tmp_path):
    """A plan command on an idle plan still wakes the plan supervisor: the execution ends on
    the next round, when the handled command left nothing pending."""
    actions = StatusSequence(
        [{"commands": [COMMAND], "next": "follow_up"}, {"commands": [], "next": "follow_up"}],
        {"runs": {"runs": []}, "record-run": {}},
    )
    supervisor = FakeSupervisor()
    executor = _executor(tmp_path, actions, supervisor)
    plan = {"plan_id": "plan-1", "owner": OWNER}

    assert asyncio.run(executor.step(plan)) is False
    assert supervisor.inputs[0]["command"] == {
        key: value for key, value in COMMAND.items() if key != "created_at"
    }
    assert asyncio.run(executor.step(plan)) is True


ROUTING = {
    "point": "routing",
    "step": "i1_route",
    "question": "Route occlusion?",
    "answer_schema": {"type": "object", "required": ["routes"]},
    "recommendation": {"routes": {"occlusion": "mine"}},
    "context": {"gaps": []},
}
GEAR_DECISION = {"next": "gear_decision", "commands": [], "decision": ROUTING, "active": {"attempt": 2}}


class FakeTasks:
    def __init__(self, result):
        self.result, self.tasks = result, []

    def run(self, task):
        self.tasks.append(task)
        return AgentTaskResult(self.result, AnsweredBy.AGENT)


def test_a_parked_gear_decision_is_answered_by_an_agent_task(tmp_path):
    endpoint = {"model": "plan-vlm", "base_url": "https://vlm.example/v1"}
    status = {**GEAR_DECISION, "decision": {**ROUTING, "model_endpoint": endpoint}}
    actions = Actions({"status": status, "decision-answer": {}})
    tasks = FakeTasks({"routes": {"occlusion": "augment"}})
    executor = PlanExecutor(_backend(tmp_path, actions), FakeSupervisor(), 0.0, 1, tasks)

    assert asyncio.run(executor.step({"plan_id": "plan-1", "owner": OWNER})) is False

    [task] = tasks.tasks
    assert (task.name, task.result_schema, task.default) == (
        "decide.routing",
        ROUTING["answer_schema"],
        ROUTING["recommendation"],
    )
    assert "model_endpoint" not in task.request  # historic records cannot reroute inference
    assert task.request == {key: ROUTING[key] for key in ("question", "context", "recommendation")}
    _, answer_call = actions.calls
    assert answer_call[1:] == (
        "decision-answer",
        {
            "plan_id": "plan-1",
            "decision": {
                "step": "i1_route",
                "answer": {"routes": {"occlusion": "augment"}},
                "answered_by": "agent",
            },
            "idempotency_key": "decide-plan-1-2-i1_route",
        },
    )


def test_without_an_agent_a_gear_decision_takes_its_recommendation(tmp_path):
    actions = Actions({"status": GEAR_DECISION, "decision-answer": {}})

    asyncio.run(_executor(tmp_path, actions).step({"plan_id": "plan-1", "owner": OWNER}))

    decision = actions.calls[1][2]["decision"]
    assert (decision["answer"], decision["answered_by"]) == (ROUTING["recommendation"], "default")


def test_the_last_status_an_executing_plan_read_is_its_live_progress_until_it_ends(tmp_path):
    running = {"plan_id": "p", "status": "running", "next": "wait", "commands": []}
    actions = Actions({"status": running})
    executor = _executor(tmp_path, actions)
    executor._executing["p"] = None  # as submit() records it

    asyncio.run(executor.step({"plan_id": "p", "owner": OWNER}))

    (live,) = executor.live(OWNER)
    assert live["status"] == running and live["read_at"] > 0
    assert executor.live("another-session") == []
    actions.outputs["status"] = {**running, "status": "candidate_found", "next": "done"}
    asyncio.run(executor.step({"plan_id": "p", "owner": OWNER}))
    assert executor.live(OWNER) == []  # an ended plan has no live progress


def test_the_scheduler_remembers_each_owners_queued_and_resuming_plans(tmp_path, chat_loop):
    queued = [{"plan_id": "p1", "owner": OWNER}, {"plan_id": "p2", "owner": "other"}]
    resuming = [{"plan_id": "p3", "owner": OWNER, "resume_at": "2026-11-20T18:10:00Z", "due": False}]
    actions = Actions({"queue": {**_queue(queued), "resuming": resuming}})
    scheduler = _scheduler(tmp_path, actions, FakeExecutor(slots=0), FakeHost(), chat_loop)

    scheduler.step()

    def placed(waiting):  # each queued plan's place, without the time it was estimated at
        queued = [{key: plan[key] for key in plan if key != "estimated_at"} for plan in waiting["queued"]]
        return {**waiting, "queued": queued}

    # No executor slot at all: each plan's place, but no wait can be estimated.
    unplaced = {"queue_length": 2, "estimated_wait_seconds": None}
    assert placed(scheduler.waiting(OWNER)) == {
        "queued": [{**queued[0], "position": 1, **unplaced}],
        "resuming": resuming,
    }
    assert placed(scheduler.waiting("other")) == {
        "queued": [{**queued[1], "position": 2, **unplaced}],
        "resuming": [],
    }


def test_the_execution_is_over_when_the_plan_ended_or_another_executor_drives_it(tmp_path):
    executor = _executor(tmp_path, Actions({"status": {"next": "done", "commands": []}}))
    assert asyncio.run(executor.step({"plan_id": "p", "owner": OWNER})) is True

    leased = ConflictError("plan_leased", "leased")
    executor = _executor(tmp_path, Actions({"status": leased}))
    assert asyncio.run(executor.step({"plan_id": "p", "owner": OWNER})) is True


class FakeHost:
    def __init__(self, busy=False):
        self.busy, self.turns, self.notices = busy, [], []

    async def start_turn(self, session_id, text):
        if self.busy:
            raise ConflictError("turn_in_progress", "busy")
        self.turns.append((session_id, text))
        return None

    async def post_notice(self, session_id, text, plan_id, request_id):
        if self.busy:
            raise ConflictError("turn_in_progress", "busy")
        self.notices.append((session_id, text, plan_id, request_id))


class FakeExecutor:
    def __init__(self, slots=1):
        self.slots, self.submitted, self.handling = slots, [], []

    @property
    def free_slots(self):
        return self.slots - len(self.submitted)

    def executing(self, plan_id):
        return plan_id in [plan["plan_id"] for plan in self.submitted]

    def busy(self, plan_id):
        return self.executing(plan_id) or plan_id in [plan["plan_id"] for plan in self.handling]

    def submit(self, plan):
        self.submitted.append(plan)
        return True

    def handle_commands(self, plan):
        self.handling.append(plan)
        return True


@pytest.fixture
def chat_loop():
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    yield loop
    loop.call_soon_threadsafe(loop.stop)
    thread.join(5)


def _scheduler(tmp_path, actions, executor, host, chat_loop):
    scheduler = PlanScheduler(_backend(tmp_path, actions), executor, 0.0)
    scheduler._host, scheduler._chat_loop = host, chat_loop  # what start() sets, without its thread
    return scheduler


def _queue(queued=(), executing=(), to_report=(), commands=()):
    return {
        "queued": list(queued),
        "executing": list(executing),
        "commands": list(commands),
        "to_report": list(to_report),
    }


def test_the_scheduler_submits_one_plan_at_a_time_oldest_first(tmp_path, chat_loop):
    queued = [{"plan_id": "p1", "owner": OWNER}, {"plan_id": "p2", "owner": OWNER}]
    executor = FakeExecutor(slots=1)
    scheduler = _scheduler(tmp_path, Actions({"queue": _queue(queued)}), executor, FakeHost(), chat_loop)

    scheduler.step()

    assert [plan["plan_id"] for plan in executor.submitted] == ["p1"]


def test_a_due_automatic_resume_is_made_once_per_failure_and_one_not_due_waits(tmp_path, chat_loop):
    resuming = [
        {"plan_id": "due", "owner": OWNER, "resume_at": "2026-11-20T18:10:00Z", "due": True},
        {"plan_id": "later", "owner": OWNER, "resume_at": "2026-11-20T18:20:00Z", "due": False},
    ]
    actions = Actions({"queue": {**_queue(), "resuming": resuming}, "plan-resume": {"status": "running"}})
    scheduler = _scheduler(tmp_path, actions, FakeExecutor(), FakeHost(), chat_loop)

    scheduler.step()

    resumes = [call for call in actions.calls if call[1] == "plan-resume"]
    assert resumes == [
        (
            OWNER,
            "plan-resume",
            {"plan_id": "due", "idempotency_key": "auto-resume-due-2026-11-20T18:10:00Z", "automatic": True},
        )
    ]
    assert not scheduler._wake.empty()  # the resumed plan is submitted in the next round, at once


def test_an_automatic_resume_the_plan_no_longer_waits_for_is_skipped(tmp_path, chat_loop):
    resuming = [{"plan_id": "p1", "owner": OWNER, "resume_at": "2026-11-20T18:10:00Z", "due": True}]
    refused = ConflictError("plan_not_failed", "Plan p1 is stopped: only a failed plan resumes")
    queue = {**_queue([{"plan_id": "p2", "owner": OWNER}]), "resuming": resuming}
    actions = Actions({"queue": queue, "plan-resume": refused})
    executor = FakeExecutor()
    scheduler = _scheduler(tmp_path, actions, executor, FakeHost(), chat_loop)

    scheduler.step()  # the refusal does not end the round

    assert [plan["plan_id"] for plan in executor.submitted] == ["p2"]
    assert scheduler._wake.empty()


def test_after_a_restart_unleased_executing_plans_come_first(tmp_path, chat_loop):
    executing = [
        {"plan_id": "running-elsewhere", "owner": OWNER, "status": "running", "leased": True},
        {"plan_id": "orphan", "owner": OWNER, "status": "running", "leased": False},
    ]
    executor = FakeExecutor(slots=2)
    queue = _queue([{"plan_id": "new", "owner": OWNER}], executing)
    scheduler = _scheduler(tmp_path, Actions({"queue": queue}), executor, FakeHost(), chat_loop)

    scheduler.step()

    assert [plan["plan_id"] for plan in executor.submitted] == ["orphan", "new"]


def test_the_user_is_told_once_and_a_busy_session_is_tried_again(tmp_path, chat_loop):
    report = {
        "plan_id": "p1",
        "owner": OWNER,
        "event": "ended",
        "status": "candidate_found",
        "text": "Plan p1 has ended (candidate_found). Its report: deploy student-s",
    }
    actions = Actions({"queue": _queue(to_report=[report]), "reported": {}})
    busy = FakeHost(busy=True)
    _scheduler(tmp_path, actions, FakeExecutor(), busy, chat_loop).step()
    assert [call[1] for call in actions.calls] == ["queue"]

    free = FakeHost()
    _scheduler(tmp_path, actions, FakeExecutor(), free, chat_loop).step()
    ((session_id, text),) = free.turns
    assert session_id == OWNER
    assert text == "[automatic] Plan p1 has ended (candidate_found). Its report: deploy student-s"
    assert actions.calls[-1][1:] == ("reported", {"plan_id": "p1", "event": "ended"})


def test_start_stage_end_and_overdue_items_are_direct_notices_not_turns(tmp_path, chat_loop):
    items = [
        {"plan_id": "p1", "owner": OWNER, "event": "submitted",
         "status": "running", "text": "Plan p1 was submitted for execution."},
        {"plan_id": "p1", "owner": OWNER, "event": "progress", "ref": "1/data_gear",
         "status": "running", "text": "Plan p1: attempt 1 data_gear stage (model-a) succeeded."},
        {"plan_id": "p1", "owner": OWNER, "event": "decision_overdue", "ref": "1/data_gear",
         "status": "awaiting_decision", "text": "Plan p1 is still running: waited 45 s."},
    ]
    actions = Actions({"queue": _queue(to_report=items), "reported": {}})
    host = FakeHost()

    _scheduler(tmp_path, actions, FakeExecutor(), host, chat_loop).step()

    assert host.turns == []  # no Intake turn ran for any of them
    assert host.notices == [
        (OWNER, "[automatic] Plan p1 was submitted for execution.",
         "p1", "plan-notice-p1-submitted-plan"),
        (OWNER, "[automatic] Plan p1: attempt 1 data_gear stage (model-a) succeeded.",
         "p1", "plan-notice-p1-progress-1/data_gear"),
        (OWNER, "[automatic] Plan p1 is still running: waited 45 s.",
         "p1", "plan-notice-p1-decision_overdue-1/data_gear"),
    ]
    assert [call[1:] for call in actions.calls if call[1] == "reported"] == [
        ("reported", {"plan_id": "p1", "event": "submitted"}),
        ("reported", {"plan_id": "p1", "event": "progress", "ref": "1/data_gear"}),
        ("reported", {"plan_id": "p1", "event": "decision_overdue", "ref": "1/data_gear"}),
    ]


RAW = "Worker gpu-1 failed the preflight check (1 check failed):\n- GPU: nvidia_toolkit_missing: Install it"


def test_a_failed_plans_raw_error_follows_its_text_for_the_user(tmp_path, chat_loop):
    failed = {
        "plan_id": "p1",
        "owner": OWNER,
        "event": "ended",
        "status": "failed",
        "text": "Plan p1 has failed: its worker did not pass the preflight check.",
        "raw_error": RAW,
    }
    host = FakeHost()
    actions = Actions({"queue": _queue(to_report=[failed]), "reported": {}})
    _scheduler(tmp_path, actions, FakeExecutor(), host, chat_loop).step()
    ((_, text),) = host.turns
    assert text == (
        f"[automatic] Plan p1 has failed: its worker did not pass the preflight check.\n\nRaw error:\n{RAW}"
    )
    assert actions.calls[-1][1:] == ("reported", {"plan_id": "p1", "event": "ended"})


def test_later_turns_read_an_automatic_message_without_its_raw_error():
    message = automatic_message({"text": "Plan p1 has failed.", "raw_error": RAW})
    assert without_raw_error(message) == (
        "[automatic] Plan p1 has failed.\n\n(The raw error was shown to the user and is left out here.)"
    )
    plain = automatic_message({"text": "Plan p1 has ended."})
    assert plain == "[automatic] Plan p1 has ended."
    for unchanged in (plain, f"my own words\n\nRaw error:\n{RAW}"):  # the user's messages are theirs
        assert without_raw_error(unchanged) == unchanged


def test_a_raw_error_too_long_for_a_chat_turn_is_cut():
    raw = "x" * (RAW_ERROR_MAX_CHARS + 10)
    message = automatic_message({"text": "Plan p1 has failed.", "raw_error": raw})
    assert message.endswith("x\n[... cut: 10 more characters]")
    assert len(message) < RAW_ERROR_MAX_CHARS + 100


def test_a_plan_end_is_told_only_after_the_executor_is_done_with_the_plan(tmp_path, chat_loop):
    ended = {"plan_id": "p1", "owner": OWNER, "event": "ended", "text": "Plan p1 has ended."}
    actions = Actions({"queue": _queue(to_report=[ended]), "reported": {}})
    executing = FakeExecutor(slots=2)
    executing.submitted.append({"plan_id": "p1", "owner": OWNER})
    host = FakeHost()

    _scheduler(tmp_path, actions, executing, host, chat_loop).step()
    assert host.turns == [] and [call[1] for call in actions.calls] == ["queue"]

    _scheduler(tmp_path, actions, FakeExecutor(), host, chat_loop).step()
    assert len(host.turns) == 1 and actions.calls[-1][1] == "reported"


COMMAND = {"command_id": "command-1", "kind": "stop", "text": "stop it", "created_at": "t"}


def test_a_pending_plan_command_wakes_the_plan_supervisor_before_any_decision(tmp_path):
    actions = Actions(
        {"status": {"next": "command", "commands": [COMMAND]}, "runs": {"runs": []}, "record-run": {}}
    )
    supervisor = FakeSupervisor()

    ended = asyncio.run(_executor(tmp_path, actions, supervisor).step({"plan_id": "plan-1", "owner": OWNER}))

    assert ended is False
    assert supervisor.inputs == [
        {
            "instruction": "command",
            "plan_id": "plan-1",
            "command": {"command_id": "command-1", "kind": "stop", "text": "stop it"},
        }
    ]
    assert actions.calls[-1][2]["run"] == {
        "agent": "khai-plan-supervisor",
        "report": "decided",
        "command_id": "command-1",
    }


class StatusSequence(Actions):
    """Actions whose ``status`` output is the next of a list (the last one repeats)."""

    def __init__(self, statuses, outputs):
        super().__init__(outputs)
        self.statuses = list(statuses)

    def __call__(self, config_path, owner, action, values):
        if action == "status":
            self.calls.append((owner, action, dict(values)))
            return self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        return super().__call__(config_path, owner, action, values)


def test_the_commands_are_read_again_after_each_one_is_handled(tmp_path):
    second = {**COMMAND, "command_id": "command-2", "kind": "change", "text": "accuracy above 0.8"}
    actions = StatusSequence(
        [{"commands": [COMMAND, second]}, {"commands": []}],  # handling the first moved the second
        {"runs": {"runs": []}, "record-run": {}},
    )
    supervisor = FakeSupervisor()

    asyncio.run(
        _executor(tmp_path, actions, supervisor)._handle_commands({"plan_id": "plan-1", "owner": OWNER})
    )

    assert [task["command"]["command_id"] for task in supervisor.inputs] == ["command-1"]


def test_the_scheduler_has_plan_commands_of_plans_without_an_execution_handled(tmp_path, chat_loop):
    waiting = {"plan_id": "p1", "owner": OWNER, "status": "queued"}
    executor = FakeExecutor()
    scheduler = _scheduler(
        tmp_path, Actions({"queue": _queue(commands=[waiting])}), executor, FakeHost(), chat_loop
    )

    scheduler.step()

    assert executor.handling == [waiting]
    assert executor.submitted == []


def test_the_user_is_told_what_the_plan_supervisor_did_about_a_plan_command(tmp_path, chat_loop):
    handled = {
        "plan_id": "p1",
        "owner": OWNER,
        "event": "handled",
        "ref": "command-1",
        "text": "The plan supervisor handled the user's command to change plan p1.",
    }
    actions = Actions({"queue": _queue(to_report=[handled]), "reported": {}})
    host = FakeHost()

    _scheduler(tmp_path, actions, FakeExecutor(), host, chat_loop).step()

    ((_, text),) = host.turns
    assert text == "[automatic] The plan supervisor handled the user's command to change plan p1."
    assert actions.calls[-1][1:] == (
        "reported",
        {"plan_id": "p1", "event": "handled", "ref": "command-1"},
    )


def test_executor_forwards_safe_fallback_provenance_to_the_plan_backend(tmp_path):
    actions = Actions({"status": GEAR_DECISION, "decision-answer": {}})
    executor = PlanExecutor(_backend(tmp_path, actions), FakeSupervisor(), 0.0, 1, DefaultAnswers())
    asyncio.run(executor.step({"plan_id": "plan-1", "owner": OWNER}))
    decision = actions.calls[1][2]["decision"]
    assert decision["answered_by"] == "default"
    assert decision["provenance"] == {
        "schema_version": 1,
        "source": "default",
        "fallback_policy": "use_default",
        "reason": {"code": "agent_not_configured"},
    }


def test_each_queued_plan_gets_its_place_and_wait_in_the_order_plans_are_submitted():
    """Slots go first to the started plans nobody drives, then to queued plans oldest first; each plan
    holds its slot for its expected run time, and a plan with none holds it for good."""
    plans = {
        "executing": [
            {"plan_id": "running", "owner": OWNER, "remaining_seconds": 600},
            {"plan_id": "orphan", "owner": OWNER, "remaining_seconds": 300},  # started, nobody drives it
        ],
        "queued": [
            {"plan_id": "q1", "owner": OWNER, "expected_seconds": 1200},
            {"plan_id": "q2", "owner": "other", "expected_seconds": None},
            {"plan_id": "q3", "owner": OWNER, "expected_seconds": 100},
        ],
    }

    def waits(free_slots, here=("running",)):
        places = queue_places(plans, free_slots, lambda plan_id: plan_id in here)
        return [(p["plan_id"], p["position"], p["queue_length"], p["estimated_wait_seconds"]) for p in places]

    # One slot, held by "running" for 600 s: the orphan follows, then q1 at 900 s and q2 at 2100 s;
    # q3 waits behind q2, whose run time is not known.
    assert waits(0) == [("q1", 1, 3, 900), ("q2", 2, 3, 2100), ("q3", 3, 3, None)]
    # A second, free slot: the orphan starts now, q1 at 300 s, q2 at 600 s and q3 when q1 ends.
    assert waits(1) == [("q1", 1, 3, 300), ("q2", 2, 3, 600), ("q3", 3, 3, 1500)]
    # No slot at all: nothing can be estimated, the places stay.
    assert waits(0, here=()) == [("q1", 1, 3, None), ("q2", 2, 3, None), ("q3", 3, 3, None)]
