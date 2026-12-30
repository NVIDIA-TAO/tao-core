# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The thread that keeps the plans going: nobody has to call anything for a plan to go on."""

from contextlib import contextmanager

import pytest
from plan_support import ANNA, BEN, PlanBench, scores, trains
from workflow_support import runs, until

from khai.core.workflow.names import CommandKind, PlanStatus
from khai.harness.workflow.plans.driver import PlanDriver
from khai.harness.workflow.plans.parts import PREPARING
from khai.harness.workflow.plans.service import PlanService


@contextmanager
def driven(bench):
    """The gateway with its driver."""
    driver = PlanDriver(bench.work, tick_seconds=0.01)
    bench.service, bench.driven = PlanService(bench.parts, changed=driver.wake), True
    driver.start()
    try:
        yield driver
    finally:
        driver.stop(timeout=10)
        bench.driven = False


@pytest.fixture
def made(tmp_path):
    """Makes a gateway whose programs do what the test says."""
    return lambda **plays: PlanBench(tmp_path, **plays)


def ends_as(bench, plan_id, status):
    """Wait until the plan has a status."""
    until(lambda: bench.status(plan_id) == status, f"the plan is {status}, not {bench.status(plan_id)}")


def test_plans_go_on_by_themselves_and_do_not_wait_for_each_other(made):
    bench = made(**{**scores(0.5, 0.95), "rounds.train#1": runs})
    with driven(bench):
        slow, other = bench.start(ANNA), bench.start(BEN)
        bench.run(slow)
        program = bench.programs.program("rounds.train#1")
        bench.programs.plays["rounds.train#1"] = trains
        bench.run(other)
        ends_as(bench, other, "candidate_found")
        assert bench.status(slow) == "running"
        trains(program)
        ends_as(bench, slow, "candidate_found")


def test_the_report_follows_the_rounds(made):
    bench = made(**{**scores(0.5, 0.7), "rounds.train#2": runs})
    with driven(bench):
        plan_id = bench.start()
        bench.run(plan_id)
        report = bench.parts.folder(plan_id) / "delivery" / "report.json"
        until(report.exists, "the report is written after the first round")
        trains(bench.programs.program("rounds.train#2"))
        ends_as(bench, plan_id, "exhausted")


def test_a_gateway_that_stops_leaves_the_programs_running_and_the_next_one_goes_on(made):
    bench = made(**{**scores(0.5, 0.95), "rounds.train#1": runs})
    with driven(bench):
        plan_id = bench.start()
        bench.run(plan_id)
        program = bench.programs.program("rounds.train#1")
    assert bench.programs.running() == ["rounds.train#1"]
    assert bench.status(plan_id) == "running"
    bench.restart()
    with driven(bench):
        trains(program)
        ends_as(bench, plan_id, "candidate_found")
    assert bench.programs.names().count("rounds.train#1") == 1


def test_an_error_in_khai_holds_up_only_its_own_plan_and_the_user_hears_of_it(made, caplog):
    bench = made(**scores(0.5, 0.95))
    whole = bench.domain.deliver

    def deliver(facts, verdict):
        if bench.site.get("broken") == facts.plan.plan_id:
            raise RuntimeError("no such column")
        return whole(facts, verdict)

    bench.domain.deliver = deliver
    with driven(bench) as driver:
        plan_id, other = bench.start(ANNA), bench.start(BEN)
        bench.told(plan_id)
        bench.site["broken"] = plan_id
        bench.run(plan_id)
        until(lambda: bench.store.plan(plan_id).retry_at, "the plan waits")
        assert bench.store.plan(plan_id).retry_at - bench.clock.now == 60
        assert "The work on plan" in caplog.text
        [(event, text)] = [one for one in bench.told(plan_id) if one[0] != "progress"]
        assert event == "waiting" and "an error in KHAI itself holds it up: RuntimeError" in text
        bench.run(other)
        ends_as(bench, other, "candidate_found")

        bench.clock.now += 60  # tried again, and once more in vain
        until(lambda: bench.store.plan(plan_id).retry_at == bench.clock.now + 300, "it waits longer now")
        bench.site["broken"] = None
        bench.service.resume(ANNA, bench.key(), plan_id)
        ends_as(bench, plan_id, "candidate_found")
        until(lambda: driver._errors == {}, "the driver counts from the start again")


def test_work_that_the_end_of_the_gateway_cuts_off_does_not_hold_up_the_plan(made, caplog):
    """Otherwise the user would hear of an error in KHAI, and the next gateway would wait a minute."""
    bench = made()
    with driven(bench) as driver:

        def prepare(facts, report):
            until(driver._stopping.is_set, "the gateway stops")
            raise RuntimeError("the connection was closed")

        bench.site["prepare"] = prepare
        plan_id = bench.approve()
        bench.service.start(ANNA, plan_id, "executor-1")
        until(lambda: driver._busy, "the work on the plan has started")
    plan = bench.store.plan(plan_id)
    assert (plan.status, plan.reason, plan.retry_at) == (PlanStatus.RUNNING, PREPARING, None)
    assert "failed" not in caplog.text
    bench.site.clear()
    bench.restart()
    with driven(bench):
        ends_as(bench, plan_id, "awaiting_decision")


def test_a_stop_by_the_user_does_not_wait_for_the_next_look(made):
    bench = made(**{**scores(0.5, 0.95), "rounds.train#1": runs})
    with driven(bench) as driver:
        plan_id = bench.start()
        bench.run(plan_id)
        bench.programs.program("rounds.train#1")
        driver._tick = 1000
        bench.service.post_command(ANNA, bench.key(), plan_id, CommandKind.STOP, "stop")
        ends_as(bench, plan_id, "stopped")


def test_other_work_of_the_gateway_goes_on_for_as_long_as_the_plans_do(made):
    bench, told = made(), []

    class Other:
        def start(self):
            told.append("starts")

        def stop(self, timeout):
            told.append(("stops", bench.engine.closed, 0 < timeout <= 10))

    driver = PlanDriver(bench.work, beside=(Other(),))
    assert told == []
    driver.start()
    assert told == ["starts"]
    driver.stop(timeout=10)
    assert told == ["starts", ("stops", True, True)]  # what the engine drives for it has stopped already
