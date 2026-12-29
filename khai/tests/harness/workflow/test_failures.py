# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the engine does when a step fails, and what the plan supervisor can do then: try again, change the
workflow, or finish with what there is."""

from dataclasses import replace

import pytest
from workflow_support import FAST, RTX, Site, defers, ends, fails, lock, runs, step, until, worker

from khai.core.errors import ConflictError
from khai.core.workflow.names import Cause, Reason, RunState
from khai.harness.workflow.steps import StepFailed

# ---- tries


def test_a_step_is_tried_again_on_another_worker_after_a_problem_outside_it(tmp_path):
    site = Site(tmp_path, worker("w1", RTX), worker("w2", RTX), train=fails(Cause.WORKER_LOST, times=1))
    run = site.run(lock(step("train", gpu=1, attempts=2, retry_on=["worker_lost"])))
    assert run.state is RunState.ENDED
    assert site.programs.names() == ["train", "train~2"]
    assert [one.placement.worker_id for one in site.programs.started] == ["w1", "w2"]
    assert [record.state.value for record in site.store.tries("run-1")] == ["failed", "succeeded"]


def test_a_failure_that_the_card_does_not_name_is_not_tried_again(tmp_path):
    site = Site(tmp_path, train=fails(Cause.PROGRAM_ERROR, "CUDA out of memory"))
    run = site.run(lock(step("train", attempts=3, retry_on=["worker_lost"]), step("score", needs=["train"])))
    assert run.state is RunState.ATTENTION
    failure = run.detail["failures"][0]
    assert (failure["step"], failure["cause"], failure["message"]) == (
        "train",
        "program_error",
        "CUDA out of memory",
    )
    assert site.programs.names() == ["train"]


def test_tries_end_after_the_number_on_the_card(tmp_path):
    site = Site(tmp_path, train=fails(Cause.WORKER_LOST))
    run = site.run(lock(step("train", attempts=3, retry_on=["worker_lost"])))
    assert (run.state, site.programs.names()) == (RunState.ATTENTION, ["train", "train~2", "train~3"])


def test_a_fallback_on_the_card_takes_the_place_of_a_failed_step(tmp_path):
    site = Site(tmp_path, advise=fails(Cause.AGENT_FAILED, "no answer"))
    fallback = {"use": {"rows": 300}}
    run = site.run(
        lock(
            step("advise", outputs=["rows", "why"], on_error=fallback),
            step("mine", needs=["advise"], inputs={"rows": "${steps.advise.outputs.rows}"}),
        )
    )
    assert run.state is RunState.ENDED
    assert site.programs.program("mine").inputs == {"rows": 300}
    saved = site.store.last_try("run-1", "advise", 0)
    assert (saved.outputs, saved.cause) == ({"rows": 300, "why": None}, Cause.AGENT_FAILED)


def test_a_fallback_is_no_result_that_another_step_could_take(tmp_path):
    """The next step that has the same work to do tries it itself."""
    site = Site(tmp_path, advise=fails(Cause.AGENT_FAILED, "no answer", times=1))
    advise = step("advise", on_error={"use": {"out": 300}}, reuse="always")
    site.run(lock(advise))
    assert site.outputs("advise") == {"out": 300} and site.store.finished(["plan-1"]) == []
    site.run(lock(advise), run_id="run-2", number=2)
    assert site.outputs("advise", "run-2") == {"out": "advise"}
    site.run(lock(advise), run_id="run-3", number=3)  # this one takes the result of the second
    assert site.programs.names() == ["advise", "advise"]


def test_a_step_that_cannot_start_now_waits_and_uses_up_no_try(tmp_path):
    site = Site(tmp_path, train=defers(2))
    run = site.run(lock(step("train", gpu=1)))
    assert run.state is RunState.ENDED
    assert site.programs.names() == ["train"]
    waited = [event["waiting_for"] for event in site.events("step_waiting")]
    assert waited == ["a GPU that no other program uses"] * 2


def test_after_a_rate_limit_the_next_try_comes_later(tmp_path):
    site = Site(tmp_path, ask=fails(Cause.RATE_LIMITED, times=1))
    run = site.run(lock(step("ask", attempts=2, retry_on=["rate_limited"])))
    first, second = site.store.tries("run-1")
    assert run.state is RunState.ENDED
    assert second.started_at - first.ended_at >= 0.04  # the pause is 0.05 s here


# ---- a failure stops the start of new steps, and nothing else


def test_after_a_failure_running_steps_finish_and_no_new_one_starts(tmp_path):
    site = Site(tmp_path, left=runs, right=runs)
    site.create(lock(step("left"), step("right"), step("after_right", needs=["right"])))
    with site.background() as ended:
        until(lambda: len(site.programs.running()) == 2, "both run")
        site.programs.program("left").fail()
        until(lambda: site.states()["left"] == "failed", "the first one fails")
        assert site.programs.running() == ["right"]
        site.programs.program("right").succeed(out=1)
    assert ended[0].state is RunState.ATTENTION
    assert site.states() == {"left": "failed", "right": "succeeded"}


def test_a_wrong_output_is_a_failure_that_names_the_output(tmp_path):
    rules = {"met": {"type": "boolean"}, "score": {"type": "number"}, "loss": {"type": "number"}}
    site = Site(tmp_path, score=ends(met="yes", loss=float("nan")))
    run = site.run(lock(step("score", outputs=rules)))
    failure = run.detail["failures"][0]
    assert failure["cause"] == "bad_output"
    assert failure["details"]["problems"] == [
        "met must be true or false, not yes",
        "score is missing",
        "loss holds a number that is not finite (NaN or infinity)",
    ]


def test_a_setting_that_an_earlier_step_gave_is_checked_before_anything_starts(tmp_path):
    site = Site(tmp_path, advise=ends(rows=9000))
    rules = {"rows": {"type": "integer", "min": 1, "max": 1000}}
    run = site.run(
        lock(
            step("advise", outputs=["rows"]),
            step(
                "mine", needs=["advise"], settings={"rows": "${steps.advise.outputs.rows}"}, check_with=rules
            ),
        )
    )
    assert run.detail["failures"][0]["cause"] == "bad_request"
    assert "rows must be at most 1000, not 9000" in run.detail["failures"][0]["message"]
    assert site.programs.names() == ["advise"]


def test_a_fault_inside_khai_ends_the_step_and_lets_go_of_its_container(tmp_path):
    def broken(program):
        raise RuntimeError("a bug")

    site = Site(tmp_path, train=broken)
    run = site.run(lock(step("train", gpu=1)))
    assert run.state is RunState.ATTENTION
    assert "a bug" in run.detail["failures"][0]["message"]
    assert [key.step for key in site.programs.released] == ["train"]
    assert site.store.booked() == {}


def test_a_step_of_a_type_the_site_has_not_set_up_fails_at_once(tmp_path):
    run = Site(tmp_path).run(lock(step("think", type="agent")))
    assert (run.state, run.detail["failures"][0]["cause"]) == (RunState.ATTENTION, "bad_request")


def test_a_program_that_the_worker_forgets_to_stop_is_stopped_at_its_limit(tmp_path):
    site = Site(tmp_path, options=replace(FAST, grace_seconds=0.0), train=runs)
    run = site.run(lock(step("train", timeout=1)))
    assert (run.state, run.detail["failures"][0]["cause"]) == (RunState.ATTENTION, "timeout")
    assert site.programs.running() == []


# ---- what the supervisor can do


def broken_run(site, **options):
    """A run that stands still because ``train`` failed."""
    document = lock(
        step("first"),
        step("train", needs=["first"], settings={"batch": 64}),
        step("score", needs=["train"]),
        **options,
    )
    run = site.run(document)
    assert run.state is RunState.ATTENTION
    return document


def test_a_retry_runs_the_failed_step_again_and_goes_on(tmp_path):
    site = Site(tmp_path, train=fails(times=1))
    broken_run(site)
    assert site.engine.retry("run-1").state is RunState.READY
    run = site.engine.advance("run-1")
    assert (run.state, run.detail) == (RunState.ENDED, {})
    assert site.programs.names() == ["first", "train", "train~2", "score"]


def test_a_changed_workflow_is_used_for_what_has_not_run_yet(tmp_path):
    site = Site(
        tmp_path,
        train=lambda program: (
            program.succeed(out=1)
            if program.settings["batch"] == 32
            else program.fail(message="out of memory")
        ),
    )
    document = broken_run(site)
    document["steps"][1]["with"]["batch"] = 32
    changed = site.engine.change("run-1", "the new file", document, note="a smaller batch")
    assert changed.version == 2
    run = site.engine.advance("run-1")
    assert run.state is RunState.ENDED
    assert site.programs.names() == ["first", "train", "train~2", "score"]  # ``first`` keeps its result
    assert [version["note"] for version in site.store.versions("run-1")] == ["", "a smaller batch"]
    folder = site.folder / "runs" / "run-1"
    assert (folder / "workflow.yaml").read_text() == "the new file"
    assert (folder / "versions" / "1" / "workflow.yaml").read_text() == "the supervisor's file"
    assert "batch: 32" in (folder / "workflow.lock.yaml").read_text()


def test_a_step_can_be_repaired_twice_and_not_more(tmp_path):
    site = Site(tmp_path, train=fails())
    document = broken_run(site)
    site.engine.retry("run-1")
    site.engine.advance("run-1")
    site.engine.change("run-1", "again", document)
    assert site.engine.advance("run-1").state is RunState.ATTENTION
    for repair in (lambda: site.engine.retry("run-1"), lambda: site.engine.change("run-1", "x", document)):
        with pytest.raises(ConflictError) as refused:
            repair()
        assert refused.value.code == "repair_limit"
    assert site.store.run("run-1").version == 2  # a refused change saves nothing
    # KHAI's own retry after a problem outside the step does not count
    assert site.engine.retry("run-1", repair=False).state is RunState.READY


def test_only_a_run_that_stands_still_can_be_repaired(tmp_path):
    site = Site(tmp_path)
    document = lock(step("first"))
    site.run(document)
    with pytest.raises(ConflictError) as refused:
        site.engine.retry("run-1")
    assert refused.value.code == "run_not_waiting"


def test_the_supervisor_can_finish_with_what_there_is(tmp_path):
    site = Site(tmp_path, first=ends(out="m0"), train=fails())
    broken_run(site, deliver={"best_model": "${steps.first.outputs.out}"})
    run = site.engine.finish("run-1")
    assert (run.state, run.reason, run.delivered) == (RunState.ENDED, "supervisor", {"best_model": "m0"})


# ---- stopping


def test_a_stop_ends_the_running_program_first(tmp_path):
    site = Site(tmp_path, train=runs)
    site.create(lock(step("train", gpu=1), step("score", needs=["train"])))
    with site.background() as ended:
        site.programs.program("train")
        site.engine.stop("run-1")
    assert (ended[0].state, ended[0].reason) == (RunState.CANCELLED, "user")
    assert site.states() == {"train": "cancelled"}
    assert site.programs.running() == [] and site.store.booked() == {}


def test_a_stop_while_a_step_waits_for_a_gpu(tmp_path):
    site = Site(tmp_path, worker("w1"))
    site.create(lock(step("train", gpu=1)))
    with site.background() as ended:
        until(lambda: site.states().get("train") == "waiting", "the step waits")
        view = site.engine.status("run-1")["steps"][0]
        assert view["waiting_for"] == "a worker with a GPU (none of the connected workers has that)"
        site.engine.stop("run-1")
    assert ended[0].state is RunState.CANCELLED


def test_a_run_that_stands_still_can_be_stopped(tmp_path):
    site = Site(tmp_path, train=fails())
    broken_run(site)
    assert site.engine.stop("run-1").state is RunState.CANCELLED
    assert site.engine.stop("run-1").state is RunState.CANCELLED  # again changes nothing


def test_a_worker_that_does_not_confirm_a_stop_is_no_confirmed_stop(tmp_path):
    site = Site(tmp_path, train=runs)
    site.programs.refuse_stop = True
    site.create(lock(step("train", gpu=1)))
    with site.background() as ended:
        site.programs.program("train")
        site.engine.stop("run-1", Reason.USER)
    assert ended[0].state is RunState.CANCELLED
    assert ended[0].detail["failures"][0]["cause"] == "worker_lost"  # said, not hidden


def test_a_failure_keeps_its_details():
    error = StepFailed(Cause.TIMEOUT, "too long", {"log": "steps/train/log.txt"})
    assert error.to_dict() == {
        "cause": "timeout",
        "message": "too long",
        "details": {"log": "steps/train/log.txt"},
    }
