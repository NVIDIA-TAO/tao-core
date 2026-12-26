# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A gateway that stops at any moment, saved results that are used again, and runs that share workers."""

import pytest
from workflow_support import RTX, Programs, Site, ends, fails, lock, loop, runs, step, until, worker

from khai.core.errors import ConflictError
from khai.core.workflow.names import RunState, StepState
from khai.harness.workflow.store import RunBusy, StepKey, TryRecord


def interrupted(site, document, name, **options):
    """Drive ``document`` until the program ``name`` runs, then stop the gateway and start it again."""
    site.create(document, **options)
    with site.background():
        site.programs.program(name)
        until(lambda: site.states().get(name) == "running", f"{name} is saved as running")
        site.engine.close()
    site.restart()


TRAIN = {"needs": ["first"], "inputs": {"model": "${steps.first.outputs.out}"}}


def test_a_step_that_ran_when_the_gateway_stopped_is_found_again(tmp_path):
    site = Site(tmp_path, train=runs)
    interrupted(
        site, lock(step("first"), step("train", gpu=1, **TRAIN), step("score", needs=["train"])), "train"
    )
    assert [run.run_id for run in site.store.unfinished_runs()] == ["run-1"]
    assert site.programs.running() == ["train"]  # it went on without the gateway
    assert list(site.store.booked()["w1"]) == [0]  # and its GPU is still taken
    site.programs.program("train").succeed(out="m1")
    run = site.engine.advance("run-1")
    assert run.state is RunState.ENDED
    assert site.programs.names() == ["first", "train", "score"]  # nothing ran twice
    assert site.outputs("train") == {"out": "m1"}


def test_a_step_that_was_saved_but_never_started_starts_after_the_restart(tmp_path):
    site = Site(tmp_path)
    site.create(lock(step("train", gpu=1)))
    key = StepKey("run-1", "train", 0, 1)
    request = {"inputs": {}, "with": {}, "runtime": {}, "limit_seconds": 60.0, "limit_reason": None}
    assert site.store.book(key, "w1", [0])
    site.store.save_try(TryRecord(key, "main", StepState.RUNNING, "w1", (0,), "f", request=request))
    site.restart()
    assert site.engine.advance("run-1").state is RunState.ENDED
    assert site.programs.names() == ["train"]


def test_gpus_of_a_step_that_never_ran_are_free_after_a_restart(tmp_path):
    site = Site(tmp_path)
    site.create(lock(step("train", gpu=1)))
    assert site.store.book(StepKey("run-1", "train", 0, 1), "w1", [0])  # the gateway stopped right here
    site.restart()
    assert site.store.booked() == {}
    assert site.engine.advance("run-1").state is RunState.ENDED


def test_the_loop_goes_on_in_the_round_where_it_stopped(tmp_path):
    counted = [{"value": "${outputs.gain}", "equals": False, "reason": "no_gain", "in_a_row": 2}]
    document = lock(
        loop(
            "rounds",
            [
                step(
                    "train",
                    inputs={"start": "${vars.model}"},
                    settings={"round": "${loop.round}"},
                    outputs=["model", "gain"],
                    stop_if=counted,
                )
            ],
            max_rounds=9,
            vars={"model": {"start": None, "next": "${steps.train.outputs.model}"}},
        ),
        deliver={"model": "${vars.model}"},
    )
    site = Site(tmp_path, rounds__train=lambda one: one.succeed(model=f"m{one.key.round}", gain=False))
    site.programs.plays["rounds.train#1"] = ends(model="m1", gain=True)
    site.programs.plays["rounds.train#2"] = ends(model="m2", gain=False)
    site.programs.plays["rounds.train#3"] = runs
    interrupted(site, document, "rounds.train#3")
    third = site.programs.program("rounds.train#3")
    assert third.inputs == {"start": "m2"}
    third.succeed(model="m3", gain=False)
    run = site.engine.advance("run-1")
    # the round without a gain before the restart still counts, so the third one is the second in a row
    assert (run.reason, run.delivered) == ("no_gain", {"model": "m3"})
    assert len(site.programs.names()) == 3


def test_a_stop_that_was_asked_for_before_the_restart_is_carried_out_after_it(tmp_path):
    site = Site(tmp_path, train=runs)
    interrupted(site, lock(step("train", gpu=1)), "train")
    site.store.request_stop("run-1", "user")
    run = site.engine.advance("run-1")
    assert run.state is RunState.CANCELLED and site.programs.running() == []


def test_a_run_is_driven_once(tmp_path):
    site = Site(tmp_path, train=runs)
    site.create(lock(step("train")))
    with site.background():
        site.programs.program("train")
        with pytest.raises(RunBusy):
            site.engine.advance("run-1")
        site.programs.program("train").succeed(out=1)


def test_creating_the_same_run_again_changes_nothing_and_another_one_under_its_id_is_refused(tmp_path):
    site = Site(tmp_path)
    document = lock(step("train"))
    site.run(document)
    site.create(document)
    assert site.store.run("run-1").state is RunState.ENDED
    with pytest.raises(ConflictError) as refused:
        site.create(lock(step("other")))
    assert refused.value.code == "run_conflict"


# ---- saved results


def artifact(name, content="a"):
    """A file by its checksum; ``name`` is only where it lies."""
    return {"uri": f"file:///{name}", "sha256": content * 64, "schema": "khai.model.v1"}


def test_the_same_work_is_not_done_twice_wherever_its_files_lie(tmp_path):
    site = Site(tmp_path, left=ends(out=artifact("run-1/left")), right=ends(out=artifact("run-1/right")))
    document = lock(
        step("left"),
        step("right", settings={"another": True}),
        step("score_left", needs=["left"], inputs={"model": "${steps.left.outputs.out}"}, uses="score"),
        step(
            "score_right",
            needs=["right", "score_left"],
            inputs={"model": "${steps.right.outputs.out}"},
            uses="score",
        ),
    )
    site.run(document)
    assert sorted(site.programs.names()) == ["left", "right", "score_left"]
    taken = site.store.last_try("run-1", "score_right", 0)
    assert (taken.state, taken.reused_from["step"]) == (StepState.SUCCEEDED, "score_left")
    assert taken.gpu_seconds == 0.0


@pytest.mark.parametrize(
    ("change", "again"),
    [
        ({}, False),
        ({"settings": {"epochs": 4}}, True),
        ({"gpu": 1}, True),
        ({"task": {"image": "sha256:new"}}, True),
        ({"timeout": 60}, False),  # a time limit does not change a result
        ({"runtime": {"workers": 8}}, False),  # nor does a setting that the card calls runtime
        ({"skill": {"version": "2.0", "fingerprint": "g"}}, False),  # the image did not change
        ({"skill": {"version": "2.0", "fingerprint": "g"}, "task": {"command": ["python", "x.py"]}}, True),
    ],
)
def test_a_result_is_used_again_only_when_nothing_that_made_it_has_changed(tmp_path, change, again):
    site = Site(tmp_path)
    settings = {"settings": {"epochs": 2}, "task": {"image": "sha256:old"}}
    site.run(lock(step("train", **settings)))
    site.run(lock(step("train", **{**settings, **change})), run_id="run-2", number=2)
    assert len(site.programs.names()) == (2 if again else 1)


def test_a_script_of_the_skill_counts_when_it_is_what_runs(tmp_path):
    site = Site(tmp_path)
    command = {"task": {"command": ["python", "x.py"]}}
    site.run(lock(step("mine", **command)))
    changed = step("mine", **command, skill={"version": "1.0", "fingerprint": "the script changed"})
    site.run(lock(changed), run_id="run-2", number=2)
    assert len(site.programs.names()) == 2


@pytest.mark.parametrize(
    ("reuse", "earlier", "programs"),
    [("always", True, 1), ("always", False, 2), ("same_plan", True, 2), ("never", True, 2)],
)
def test_which_results_another_plan_may_use(tmp_path, reuse, earlier, programs):
    site = Site(tmp_path)
    document = lock(step("train", reuse=reuse))
    site.run(document)
    if earlier:
        site.earlier["plan-2"] = ["plan-1"]
    site.run(document, run_id="run-2", plan_id="plan-2")
    assert len(site.programs.names()) == programs


def test_a_failed_result_is_never_used_again(tmp_path):
    site = Site(tmp_path, train=fails(times=1))
    document = lock(step("train"))
    site.run(document)
    site.run(document, run_id="run-2", number=2)
    assert len(site.programs.names()) == 2


# ---- runs that share workers


def test_two_plans_never_get_the_same_gpu(tmp_path):
    site = Site(tmp_path, train=runs)
    one, two = lock(step("train", gpu=1), step("score")), lock(step("train", gpu=1, settings={"other": True}))
    site.create(one, run_id="run-1", plan_id="plan-1")
    site.create(two, run_id="run-2", plan_id="plan-2")
    with site.background("run-1"):
        first = site.programs.program("train")
        with site.background("run-2"):
            until(lambda: site.states("run-2").get("train") == "waiting", "the second plan waits")
            waiting = site.engine.status("run-2")["steps"][0]
            assert waiting["waiting_for"] == "a free GPU"
            assert len(site.programs.running()) == 1
            first.succeed(out=1)
            until(lambda: len(site.programs.started) == 3, "the second plan has its turn")
            second = site.programs.started[-1]
            assert second.key.run_id == "run-2" and second.placement == first.placement
            second.succeed(out=2)
    assert site.store.booked() == {}


def test_many_steps_on_a_few_gpus_never_share_one(tmp_path):
    programs = Programs()

    def in_use():
        return [
            (one.placement.worker_id, gpu)
            for one in programs.started
            if one.state is StepState.RUNNING
            for gpu in one.placement.gpus
        ]

    def check(program):
        mine = [(program.placement.worker_id, gpu) for gpu in program.placement.gpus]
        assert not set(in_use()) & set(mine), f"{program.key} got a GPU that is in use: {mine}"

    names = [f"job{number}" for number in range(12)]
    programs.plays = {name: check for name in names}
    site = Site(tmp_path, worker("w1", RTX, RTX), worker("w2", RTX), programs=programs)
    site.create(
        lock(*(step(name, gpu=1 + number % 2, settings={"n": number}) for number, name in enumerate(names)))
    )
    with site.background() as ended:
        until(lambda: len(in_use()) == 3, "every GPU is in use")
        for _ in names:
            running = until(
                lambda: [one for one in programs.started if one.state is StepState.RUNNING], "one runs"
            )
            running[0].succeed(out=1)
    assert ended[0].state is RunState.ENDED
    assert len(programs.names()) == len(names)
