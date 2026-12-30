# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What people, agents and the plan threads see of a plan."""

import pytest
from compile_support import inner, workflow
from plan_support import ANNA, BEN, PlanBench, score, scores, trains
from workflow_support import fails, runs

from khai.core.cv.validation import atomic_json
from khai.core.errors import ConflictError, NotFoundError, ValidationError
from khai.core.workflow.names import CommandKind
from khai.harness.workflow.steps import PROGRESS_FILE


@pytest.fixture
def gateway(tmp_path):
    """Makes a gateway whose programs do what the test says."""
    made = []

    def make(**plays):
        made.append(PlanBench(tmp_path, **plays))
        return made[-1]

    yield make
    for bench in made:
        bench.engine.close()


def step_result(bench, plan_id, step, **options):
    """What the view tells of a step."""
    return bench.backend.view.step_result(bench.store.plan(plan_id), step, **options)


def says(bench, plan_id, step, progress):
    """What the program of a running step told last, as its runner saves it."""
    folder = bench.parts.folder(plan_id) / "1-data" / "steps" / step
    folder.mkdir(parents=True, exist_ok=True)
    atomic_json(folder / PROGRESS_FILE, progress)


# ---- the status ------------------------------------------------------------------------------------------
def test_the_status_says_who_has_to_act_next(gateway):
    bench = gateway(**scores(0.5, 0.95))
    plan_id = bench.approve()
    seen = [bench.view(plan_id)["next"]]
    bench.service.start(ANNA, plan_id, "executor-1")
    seen.append(bench.view(plan_id)["next"])
    bench.carry_on(plan_id)
    seen.append(bench.view(plan_id)["next"])
    change = bench.service.post_command(ANNA, bench.key(), plan_id, CommandKind.CHANGE, "hurry")
    seen.append(bench.view(plan_id)["next"])
    report = {"agent": "supervisor", "report": "I do", "command_id": change["command_id"]}
    bench.service.record_run(ANNA, plan_id, report)
    bench.run(plan_id)
    seen.append(bench.view(plan_id)["next"])
    bench.carry_on(plan_id)
    seen.append(bench.view(plan_id)["next"])
    assert seen == ["queued", "wait", "decide", "command", "wait", "done"]


def test_a_decision_comes_with_the_facts_it_needs(gateway):
    bench = gateway(**scores(0.5, 0.7))
    bench.site["change"] = ["Give the step train the file's epochs."]
    plan_id = bench.start(gears=["data", "more", "last"], gpu_hours=2.0, hours=3.0)
    bench.run(plan_id)
    assert "standing" not in bench.view(plan_id)  # nothing to decide while a gear runs
    bench.carry_on(plan_id)
    view = bench.view(plan_id)
    assert view["standing"] == {
        "would_end_as": "exhausted",
        "because": "the best score is 0.7, the target is 0.9",
        "result": {"score": 0.7},
    }
    assert view["next_gears"][0] == {
        "gear": "more",
        "skill": "toy",
        "start_from": "workflow.yaml",
        "leave_out": (),
        "change": ("Give the step train the file's epochs.",),
        "why": "the target is not met",
    }
    assert [one["gear"] for one in view["next_gears"]] == ["more", "last"]
    assert {gear: values["rounds"] for gear, values in view["plan_values"].items()} == {"more": 2, "last": 2}
    assert view["gears"][0]["hands_on"] == ["best", "rows"]
    assert view["budget"] == {
        "gpu_hours": 2.0,
        "gpu_hours_used": 0.0,
        "wall_clock_s": 10800.0,
        "seconds_left": 10800,
    }


def test_a_plan_can_be_read_while_the_site_cannot_run_its_next_gear(gateway):
    bench = gateway()
    plan_id = bench.start()
    bench.site["cannot_run"] = ValidationError("unknown_model", "the site has no such model any more")
    view = bench.view(plan_id)
    assert (view["status"], view["plan_values"]["data"]["rounds"]) == ("awaiting_decision", 2)
    with pytest.raises(ValidationError, match="the site has no such model any more"):
        bench.compile(plan_id)
    assert bench.store.files(plan_id) == []  # it is not the file that is wrong


def test_the_live_view_shows_the_round_and_the_step_that_run_now(gateway):
    bench = gateway(**{**scores(0.5, 0.7, 0.8), "rounds.train#2": runs})
    plan_id = bench.start()
    bench.run(plan_id)
    with bench.background(plan_id):
        program = bench.programs.program("rounds.train#2")
        active = bench.view(plan_id)["active"]
        assert active["stage"] == "data"
        progress = active["progress"]
        assert (progress["round"], progress["running"]) == (2, ["rounds.train"])
        assert (progress["steps_done"], progress["steps_total"]) == (8, 11)
        assert progress["next"] == "rounds.evaluate"
        assert [step["step"] for step in progress["steps"] if step["status"] == "waiting"] == [
            "rounds.evaluate",
            "rounds.keep",
        ]
        assert not any("progress" in step for step in progress["steps"])  # the program says nothing
        far = {"phase": "train", "epoch": 2, "step": 120, "of": 800, "metrics": {"loss": 0.31}}
        says(bench, plan_id, "rounds.train/r2", far)
        steps = bench.view(plan_id)["active"]["progress"]["steps"]
        assert {step["step"]: step["progress"] for step in steps if "progress" in step} == {
            "rounds.train": far
        }
        trains(program)
    assert bench.view(plan_id)["active"] is None


def test_a_conversation_sees_its_own_plans(gateway):
    bench = gateway()
    first, second, other = bench.approve(), bench.start(), bench.approve(BEN)
    view = bench.backend.view
    assert [(one["plan_id"], one["status"], one["next"]) for one in view.listed(ANNA)["plans"]] == [
        (first, "queued", "queued"),
        (second, "awaiting_decision", "decide"),
    ]
    assert view.listed(ANNA)["plans"][1]["reason"] == "it needs the workflow file of its first gear"
    assert [one["plan_id"] for one in view.listed(BEN)["plans"]] == [other]
    assert view.listed("session-carl") == {"plans": []}


# ---- the plan as it was approved, and its files ----------------------------------------------------------
def test_an_approved_plan_shows_what_was_written_for_it_and_what_became_of_that(gateway):
    bench = gateway(baseline=fails())
    plan_id = bench.start(target=0.8)
    wrong = workflow()
    inner(wrong, "train")["uses"] = "toy-train/tarin"
    bench.compile(plan_id, document=wrong)
    bench.run(plan_id)
    bench.carry_on(plan_id)
    bench.service.ask(ANNA, bench.key(), plan_id, "May I?", {"toy-find": {"depth": 3}})
    bench.service.answer(ANNA, bench.key(), plan_id, "yes", True)
    bench.compile(plan_id)

    found = bench.backend.view.approved(bench.store.plan(plan_id))
    assert found["spec"]["source_task"]["target"] == 0.8
    assert found["settings"] == {"toy-find": {"depth": 3}}
    assert [(one["gear"], one["version"], one["state"]) for one in found["files"]] == [
        ("data", 1, "wrong"),
        ("data", 1, "started"),
        ("data", 2, "checked"),
    ]


def test_the_newest_file_is_the_one_to_go_on_with(gateway):
    """Each time the supervisor is woken it starts afresh, so it has to get its last file back, right or
    wrong."""
    bench = gateway(baseline=fails())
    plan_id = bench.start()

    def file(**which):
        return bench.backend.view.workflow_file(bench.store.plan(plan_id), **which)

    with pytest.raises(NotFoundError) as refused:
        file()
    assert refused.value.code == "unknown_file"
    bench.run(plan_id)
    bench.carry_on(plan_id)
    assert (file()["state"], file()["version"], file()["workflow"]) == ("started", 1, bench.file(plan_id))
    assert "problems" not in file()

    wrong = workflow()
    inner(wrong, "train")["uses"] = "toy-train/tarin"
    bench.compile(plan_id, document=wrong)
    newest = file()
    assert (newest["state"], newest["version"]) == ("wrong", 2)
    assert "toy-train/tarin" in newest["workflow"] and "toy-train/tarin" in newest["problems"][0]
    assert file(version=1)["state"] == "started"

    bench.compile(plan_id)
    bench.compile(plan_id, document=wrong)
    assert file()["state"] == "wrong"
    assert file(version=2, gear="data")["state"] == "checked"  # the right one of that version
    with pytest.raises(NotFoundError) as refused:
        file(gear="more")
    assert [one["version"] for one in refused.value.detail["files"]] == [1, 2, 2, 2]


# ---- the test set stays closed ---------------------------------------------------------------------------
def test_nobody_sees_the_score_of_the_test_set_before_the_plan_has_ended(gateway):
    bench = gateway(**{**scores(0.5, 0.95), "best_on_test": runs})
    plan_id = bench.start()
    bench.run(plan_id)
    with bench.background(plan_id):
        program = bench.programs.program("best_on_test")
        active = bench.view(plan_id)["active"]
        assert (active["stage"], active["progress"]["running"]) == ("benchmark", ["best_on_test"])
        plan = bench.store.plan(plan_id)
        far = {"phase": "evaluate", "step": 3, "of": 9}
        says(bench, plan_id, "best_on_test", {**far, "metrics": {"map": 0.8}, "message": "the map is 0.8"})
        for steps in (
            bench.view(plan_id)["active"]["progress"]["steps"],
            bench.backend.view.workflow(plan)["steps"],
        ):
            assert [step["progress"] for step in steps if "progress" in step] == [far]
        for look in (bench.backend.view.step_result, bench.backend.view.step_logs):
            with pytest.raises(ConflictError) as refused:
                look(plan, "best_on_test")
            assert refused.value.code == "test_set_closed"
        score(0.8)(program)
    assert step_result(bench, plan_id, "best_on_test")["outputs"]["value"] == 0.8


# ---- a gear and its steps --------------------------------------------------------------------------------
def test_a_step_shows_what_it_was_given_and_what_came_out(gateway):
    bench = gateway(**scores(0.5, 0.7, 0.8))
    plan_id = bench.start()
    bench.run(plan_id)
    bench.carry_on(plan_id)
    found = step_result(bench, plan_id, "rounds.find")
    assert (found["round"], found["attempt"], found["state"]) == (2, 1, "succeeded")  # the last round
    assert found["request"]["with"]["max_rows"] == 5
    assert found["outputs"] == {"rows": {"found": 5}}
    assert found["worker"] in ("w1", "w2")
    assert found["folder"].endswith("1-data/steps/rounds.find/r2")
    assert step_result(bench, plan_id, "rounds.evaluate", round=1)["outputs"]["value"] == 0.7

    whole = bench.backend.view.workflow(bench.store.plan(plan_id))
    assert (whole["gear"], whole["state"], whole["version"]) == ("data", "ended", 1)
    assert {"train_set", "rounds.train", "best_on_test"} <= {step["step"] for step in whole["steps"]}


def test_a_failed_step_shows_its_error_and_the_end_of_its_log_without_secrets(gateway):
    def train(program):
        program.fail(message="out of memory")

    bench = gateway(**{**scores(0.5, 0.7), "rounds.train": train})
    plan_id = bench.start()
    bench.run(plan_id)
    bench.carry_on(plan_id)
    plan = bench.store.plan(plan_id)
    empty = bench.backend.view.step_logs(plan, "rounds.train")
    assert (empty["log"], empty["text"]) == (None, "")
    assert empty["error"]["message"] == "out of memory"

    folder = bench.parts.folder(plan_id) / "1-data" / "steps" / "rounds.train" / "r1"
    lines = [f"epoch {number}" for number in range(500)] + ["api_key=nvapi-abcdefghijklmnopqrstuvwxyz123456"]
    (folder / "log.txt").write_text("\n".join(lines))
    shown = bench.backend.view.step_logs(plan, "rounds.train", lines=3)
    assert shown["text"].splitlines()[:2] == ["epoch 498", "epoch 499"]
    assert "nvapi-abc" not in shown["text"]
    assert len(bench.backend.view.step_logs(plan, "rounds.train", lines=9999)["text"].splitlines()) == 400

    (folder / "job").mkdir(exist_ok=True)
    (folder / "job" / "operation.log").write_text("the job's own words")
    assert bench.backend.view.step_logs(plan, "rounds.train")["text"] == "the job's own words"


def test_unknown_gears_and_steps_say_which_ones_there_are(gateway):
    bench = gateway(**{**scores(0.5, 0.7), "rounds.train": fails()})
    plan_id = bench.start()
    with pytest.raises(NotFoundError) as none_yet:
        bench.backend.view.workflow(bench.store.plan(plan_id))
    assert none_yet.value.code == "unknown_gear"
    bench.run(plan_id)
    bench.carry_on(plan_id)
    with pytest.raises(NotFoundError) as refused:
        step_result(bench, plan_id, "rounds.evaluate")
    assert refused.value.code == "unknown_step"
    assert "rounds.train" in refused.value.detail["steps"]


# ---- the queue of the plan threads -----------------------------------------------------------------------
def test_the_queue_names_every_plan_that_needs_something(gateway):
    bench = gateway(**scores(0.5, 0.95))
    done = bench.start()
    bench.run(done)
    bench.clock.now += 100
    bench.carry_on(done)
    waiting = bench.approve(BEN)
    active = bench.start()
    queue = bench.backend.queue()
    assert [(one["plan_id"], one["owner"]) for one in queue["queued"]] == [(waiting, BEN)]
    assert queue["queued"][0]["expected_seconds"] == 100
    assert queue["queued"][0]["terms"] == "on the test's own workers"
    assert [one["plan_id"] for one in queue["executing"]] == [active]
    assert queue["executing"][0]["leased"] is True
    assert queue["executing"][0]["remaining_seconds"] == 100
    assert queue["resuming"] == []
    bench.clock.now += bench.options.lease_seconds
    assert bench.backend.queue()["executing"][0]["leased"] is False
    assert bench.backend.queue()["executing"][0]["remaining_seconds"] is None  # it takes longer than others


def test_a_command_for_a_plan_that_no_executor_looks_after_is_listed(gateway):
    bench = gateway()
    queued, active = bench.approve(), bench.start()
    for plan_id in (queued, active):
        bench.service.post_command(ANNA, bench.key(), plan_id, CommandKind.CHANGE, "hurry")
    assert [one["plan_id"] for one in bench.backend.queue()["commands"]] == [queued]


def test_the_last_reports_of_the_agents_are_kept(gateway):
    bench = gateway()
    plan_id = bench.start()
    for number in (1, 2, 3):
        bench.backend.record_run(ANNA, plan_id, {"agent": "supervisor", "report": f"report {number}"})
    assert bench.backend.runs(ANNA, plan_id, 2) == ["report 2", "report 3"]
    found = bench.backend.view.reports(bench.store.plan(plan_id), 2)["reports"]
    assert [(one["agent"], one["report"]) for one in found] == [
        ("supervisor", "report 2"),
        ("supervisor", "report 3"),
    ]
