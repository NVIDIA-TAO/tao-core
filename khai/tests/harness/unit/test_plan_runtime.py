# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The plan scheduler (thread 2) and the plan executor (thread 3), one round at a time."""

import asyncio
import threading
import time

import pytest

from khai.core.errors import ConflictError, NotFoundError
from khai.harness.agents.plan_supervisor import PLAN_SUPERVISOR, PlanSupervisor
from khai.harness.planning.coordinator import PlanRuntime
from khai.harness.planning.manager import (
    RAW_ERROR_MAX_CHARS,
    PlanScheduler,
    automatic_message,
    queue_places,
    without_raw_error,
)
from khai.harness.projects import supervisor as plan_executor
from khai.harness.projects.supervisor import PlanExecutor

OWNER = "session-1"


class Backend:
    """The plans of the two threads: what each call answers is in ``actions``, which also records it."""

    def __init__(self, actions):
        self.actions = actions

    def queue(self):
        return self.actions(None, "queue", {})

    def status(self, owner, plan_id, lease=None):
        return self.actions(owner, "status", {"plan_id": plan_id, **({"lease": lease} if lease else {})})

    def runs(self, owner, plan_id, last):
        found = self.actions(owner, "runs", {"plan_id": plan_id, "last": last})
        return [one["report"] for one in found["runs"]]

    def record_run(self, owner, plan_id, run):
        return self.actions(owner, "record-run", {"plan_id": plan_id, "run": run})

    def reported(self, owner, plan_id, event, ref=None):
        return self.actions(
            owner, "reported", {"plan_id": plan_id, "event": event, **({"ref": ref} if ref else {})}
        )

    def resume(self, owner, plan_id, idempotency_key):
        return self.actions(owner, "resume", {"plan_id": plan_id, "idempotency_key": idempotency_key})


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
    """What each call of the backend answers; records every call."""

    def __init__(self, outputs):
        self.outputs, self.calls = outputs, []

    def __call__(self, owner, action, values):
        self.calls.append((owner, action, dict(values)))
        output = self.outputs[action]
        if isinstance(output, Exception):
            raise output
        return output


def _executor(actions, supervisor=None, max_plans=1):
    return PlanExecutor(Backend(actions), supervisor or FakeSupervisor(), 0.0, max_plans)


def test_the_executor_asks_the_plan_supervisor_when_the_plan_waits_for_a_decision():
    actions = Actions(
        {
            "status": {"next": "decide", "commands": []},
            "runs": {"runs": [{"report": "teacher A misses the KPI"}]},
            "record-run": {},
        }
    )
    supervisor = FakeSupervisor()
    executor = _executor(actions, supervisor)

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
def test_the_executor_only_advances_a_plan_that_has_nothing_to_decide(next_action):
    actions = Actions({"status": {"next": next_action, "commands": []}})
    supervisor = FakeSupervisor()

    assert asyncio.run(_executor(actions, supervisor).step({"plan_id": "p", "owner": OWNER})) is False
    assert supervisor.tasks == []


def test_the_last_status_an_executing_plan_read_is_its_live_progress_until_it_ends():
    running = {"plan_id": "p", "status": "running", "next": "wait", "commands": []}
    actions = Actions({"status": running})
    executor = _executor(actions)
    executor._executing["p"] = None  # as submit() records it

    asyncio.run(executor.step({"plan_id": "p", "owner": OWNER}))

    (live,) = executor.live(OWNER)
    assert live["status"] == running and live["read_at"] > 0
    assert executor.live("another-session") == []
    actions.outputs["status"] = {**running, "status": "candidate_found", "next": "done"}
    asyncio.run(executor.step({"plan_id": "p", "owner": OWNER}))
    assert executor.live(OWNER) == []  # an ended plan has no live progress


def test_the_scheduler_remembers_each_owners_queued_and_resuming_plans(chat_loop):
    queued = [{"plan_id": "p1", "owner": OWNER}, {"plan_id": "p2", "owner": "other"}]
    resuming = [{"plan_id": "p3", "owner": OWNER, "resume_at": "2026-11-20T18:10:00Z", "due": False}]
    actions = Actions({"queue": {**_queue(queued), "resuming": resuming}})
    scheduler = _scheduler(actions, FakeExecutor(slots=0), FakeHost(), chat_loop)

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


def test_the_execution_is_over_when_the_plan_ended_or_another_executor_drives_it():
    executor = _executor(Actions({"status": {"next": "done", "commands": []}}))
    assert asyncio.run(executor.step({"plan_id": "p", "owner": OWNER})) is True

    leased = ConflictError("plan_leased", "leased")
    executor = _executor(Actions({"status": leased}))
    assert asyncio.run(executor.step({"plan_id": "p", "owner": OWNER})) is True


class FakeHost:
    def __init__(self, busy=False):
        self.busy, self.turns = busy, []

    async def start_turn(self, session_id, text):
        if self.busy:
            raise ConflictError("turn_in_progress", "busy")
        self.turns.append((session_id, text))
        return None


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


def _scheduler(actions, executor, host, chat_loop):
    scheduler = PlanScheduler(Backend(actions), executor, 0.0)
    scheduler._host, scheduler._chat_loop = host, chat_loop  # what start() sets, without its thread
    return scheduler


def _queue(queued=(), executing=(), to_report=(), commands=()):
    return {
        "queued": list(queued),
        "executing": list(executing),
        "commands": list(commands),
        "to_report": list(to_report),
    }


def test_the_scheduler_submits_one_plan_at_a_time_oldest_first(chat_loop):
    queued = [{"plan_id": "p1", "owner": OWNER}, {"plan_id": "p2", "owner": OWNER}]
    executor = FakeExecutor(slots=1)
    scheduler = _scheduler(Actions({"queue": _queue(queued)}), executor, FakeHost(), chat_loop)

    scheduler.step()

    assert [plan["plan_id"] for plan in executor.submitted] == ["p1"]


def test_a_due_automatic_resume_is_made_once_per_failure_and_one_not_due_waits(chat_loop):
    resuming = [
        {"plan_id": "due", "owner": OWNER, "resume_at": "2026-11-20T18:10:00Z", "due": True},
        {"plan_id": "later", "owner": OWNER, "resume_at": "2026-11-20T18:20:00Z", "due": False},
    ]
    actions = Actions({"queue": {**_queue(), "resuming": resuming}, "resume": {"status": "running"}})
    scheduler = _scheduler(actions, FakeExecutor(), FakeHost(), chat_loop)

    scheduler.step()

    resumes = [call for call in actions.calls if call[1] == "resume"]
    assert resumes == [
        (
            OWNER,
            "resume",
            {"plan_id": "due", "idempotency_key": "auto-resume-due-2026-11-20T18:10:00Z"},
        )
    ]
    assert not scheduler._wake.empty()  # the resumed plan is submitted in the next round, at once


def test_an_automatic_resume_the_plan_no_longer_waits_for_is_skipped(chat_loop):
    resuming = [{"plan_id": "p1", "owner": OWNER, "resume_at": "2026-11-20T18:10:00Z", "due": True}]
    refused = ConflictError("plan_not_failed", "Plan p1 is stopped: only a failed plan resumes")
    queue = {**_queue([{"plan_id": "p2", "owner": OWNER}]), "resuming": resuming}
    actions = Actions({"queue": queue, "resume": refused})
    executor = FakeExecutor()
    scheduler = _scheduler(actions, executor, FakeHost(), chat_loop)

    scheduler.step()  # the refusal does not end the round

    assert [plan["plan_id"] for plan in executor.submitted] == ["p2"]
    assert scheduler._wake.empty()


def test_after_a_restart_unleased_executing_plans_come_first(chat_loop):
    executing = [
        {"plan_id": "running-elsewhere", "owner": OWNER, "status": "running", "leased": True},
        {"plan_id": "orphan", "owner": OWNER, "status": "running", "leased": False},
    ]
    executor = FakeExecutor(slots=2)
    queue = _queue([{"plan_id": "new", "owner": OWNER}], executing)
    scheduler = _scheduler(Actions({"queue": queue}), executor, FakeHost(), chat_loop)

    scheduler.step()

    assert [plan["plan_id"] for plan in executor.submitted] == ["orphan", "new"]


def test_the_user_is_told_once_and_a_busy_session_is_tried_again(chat_loop):
    report = {
        "plan_id": "p1",
        "owner": OWNER,
        "event": "ended",
        "status": "candidate_found",
        "text": "Plan p1 has ended (candidate_found). Its report: deploy student-s",
    }
    actions = Actions({"queue": _queue(to_report=[report]), "reported": {}})
    busy = FakeHost(busy=True)
    _scheduler(actions, FakeExecutor(), busy, chat_loop).step()
    assert [call[1] for call in actions.calls] == ["queue"]

    free = FakeHost()
    _scheduler(actions, FakeExecutor(), free, chat_loop).step()
    ((session_id, text),) = free.turns
    assert session_id == OWNER
    assert text == "[automatic] Plan p1 has ended (candidate_found). Its report: deploy student-s"
    assert actions.calls[-1][1:] == ("reported", {"plan_id": "p1", "event": "ended"})


RAW = "Worker gpu-1 failed the preflight check (1 check failed):\n- GPU: nvidia_toolkit_missing: Install it"


def test_a_failed_plans_raw_error_follows_its_text_for_the_user(chat_loop):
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
    _scheduler(actions, FakeExecutor(), host, chat_loop).step()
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


def test_a_plan_end_is_told_only_after_the_executor_is_done_with_the_plan(chat_loop):
    ended = {"plan_id": "p1", "owner": OWNER, "event": "ended", "text": "Plan p1 has ended."}
    actions = Actions({"queue": _queue(to_report=[ended]), "reported": {}})
    executing = FakeExecutor(slots=2)
    executing.submitted.append({"plan_id": "p1", "owner": OWNER})
    host = FakeHost()

    _scheduler(actions, executing, host, chat_loop).step()
    assert host.turns == [] and [call[1] for call in actions.calls] == ["queue"]

    _scheduler(actions, FakeExecutor(), host, chat_loop).step()
    assert len(host.turns) == 1 and actions.calls[-1][1] == "reported"


COMMAND = {"command_id": "command-1", "kind": "stop", "text": "stop it", "created_at": "t"}


def test_a_pending_plan_command_wakes_the_plan_supervisor_before_any_decision():
    actions = Actions(
        {"status": {"next": "command", "commands": [COMMAND]}, "runs": {"runs": []}, "record-run": {}}
    )
    supervisor = FakeSupervisor()

    ended = asyncio.run(_executor(actions, supervisor).step({"plan_id": "plan-1", "owner": OWNER}))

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

    def __call__(self, owner, action, values):
        if action == "status":
            self.calls.append((owner, action, dict(values)))
            return self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        return super().__call__(owner, action, values)


def test_the_commands_are_read_again_after_each_one_is_handled():
    second = {**COMMAND, "command_id": "command-2", "kind": "change", "text": "accuracy above 0.8"}
    actions = StatusSequence(
        [{"commands": [COMMAND, second]}, {"commands": []}],  # handling the first moved the second
        {"runs": {"runs": []}, "record-run": {}},
    )
    supervisor = FakeSupervisor()

    asyncio.run(_executor(actions, supervisor)._handle_commands({"plan_id": "plan-1", "owner": OWNER}))

    assert [task["command"]["command_id"] for task in supervisor.inputs] == ["command-1"]


def test_the_driver_of_the_plans_starts_before_the_two_threads_and_stops_after_them(chat_loop):
    """The plans of a site have one. The threads may ask such plans for something at any time."""
    order = []

    class Part:
        def __init__(self, name):
            self.name = name

        def start(self, *_):
            order.append(f"{self.name} starts")

        def stop(self, timeout):
            assert timeout > 0
            order.append(f"{self.name} stops")

    backend = Backend(Actions({}))
    runtime = PlanRuntime(backend, FakeSupervisor(), 0.0, 1, driver=Part("the driver"))
    runtime.executor, runtime.scheduler = Part("a thread"), Part("a thread")
    runtime.start(FakeHost(), chat_loop)
    runtime.stop()

    threads = [*["a thread starts"] * 2, *["a thread stops"] * 2]
    assert order == ["the driver starts", *threads, "the driver stops"]


class StuckHost:
    """A chat host whose plan-agent runs are refused at once, as a run left waiting for
    reconciliation makes every later one."""

    def __init__(self):
        self.calls = 0

    async def supervise_agent(self, owner, agent, plan_id, command, earlier_reports):
        self.calls += 1
        raise ConflictError("agent_reconciliation_required", "needs reconciliation")


def _handled_once(executor, plan):
    """Hand ``plan``'s commands to the started ``executor`` and wait until it is done with them."""
    assert executor.handle_commands(plan)
    deadline = time.monotonic() + 5
    while executor.busy(plan["plan_id"]):
        assert time.monotonic() < deadline
        time.sleep(0.01)


def test_plan_commands_whose_handling_failed_are_not_handed_again_at_once(chat_loop, monkeypatch):
    """The plan agent's run for a command was refused at once (07:52 on Dec 13 it was, twice a
    second for 20 minutes): the command is handed again only after ``COMMAND_RETRY_SECONDS``."""
    plan = {"plan_id": "plan-1", "owner": OWNER}
    actions = Actions({"status": {"commands": [COMMAND]}, "runs": {"runs": []}})

    host = StuckHost()
    executor = _executor(actions)
    executor.start(host, chat_loop)
    try:
        _handled_once(executor, plan)
        assert executor.handle_commands(plan) is False  # still within COMMAND_RETRY_SECONDS
        assert host.calls == 1
    finally:
        executor.stop(5)

    monkeypatch.setattr(plan_executor, "COMMAND_RETRY_SECONDS", 0.0)
    host = StuckHost()
    executor = _executor(actions)
    executor.start(host, chat_loop)
    try:
        _handled_once(executor, plan)
        _handled_once(executor, plan)  # the wait is over: handed again
        assert host.calls == 2
    finally:
        executor.stop(5)


def test_the_scheduler_has_plan_commands_of_plans_without_an_execution_handled(chat_loop):
    waiting = {"plan_id": "p1", "owner": OWNER, "status": "queued"}
    executor = FakeExecutor()
    scheduler = _scheduler(Actions({"queue": _queue(commands=[waiting])}), executor, FakeHost(), chat_loop)

    scheduler.step()

    assert executor.handling == [waiting]
    assert executor.submitted == []


def test_the_user_is_told_what_the_plan_supervisor_did_about_a_plan_command(chat_loop):
    handled = {
        "plan_id": "p1",
        "owner": OWNER,
        "event": "handled",
        "ref": "command-1",
        "text": "The plan supervisor handled the user's command to change plan p1.",
    }
    actions = Actions({"queue": _queue(to_report=[handled]), "reported": {}})
    host = FakeHost()

    _scheduler(actions, FakeExecutor(), host, chat_loop).step()

    ((_, text),) = host.turns
    assert text == "[automatic] The plan supervisor handled the user's command to change plan p1."
    assert actions.calls[-1][1:] == (
        "reported",
        {"plan_id": "p1", "event": "handled", "ref": "command-1"},
    )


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


def test_a_plan_whose_conversation_is_missing_is_logged_as_a_warning_without_a_traceback(chat_loop, caplog):
    """A gateway with a new session store has no conversation for an older plan's owner."""

    class MissingSessionHost:
        async def supervise_agent(self, owner, agent, plan_id, command, earlier_reports):
            raise NotFoundError("session_not_found", "Conversation was not found")

    plan = {"plan_id": "plan-1", "owner": OWNER}
    actions = Actions({"status": {"commands": [COMMAND]}, "runs": {"runs": []}})
    executor = _executor(actions)
    executor.start(MissingSessionHost(), chat_loop)
    try:
        with caplog.at_level("WARNING", logger=plan_executor._LOGGER.name):
            _handled_once(executor, plan)
            assert not executor.handle_commands(plan)  # still waits COMMAND_RETRY_SECONDS
    finally:
        executor.stop(5)

    [record] = [r for r in caplog.records if "plan commands failed" in r.getMessage()]
    assert record.levelname == "WARNING" and record.exc_info is None
    assert "session_not_found" in record.getMessage()
