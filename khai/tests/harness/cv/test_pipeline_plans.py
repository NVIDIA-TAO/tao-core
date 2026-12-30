# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whole plans for a pipeline that the site has added, from the approved request to the delivery folder.

The pipeline is the one of ``pipeline_support``, and its programs run as they are. Its reader reads as many of
the six signs right as it has seen: two rows, as often as ``epochs`` says.
"""

from dataclasses import replace
from pathlib import Path

import pytest
from container_support import IMAGE
from cv_bench_support import machine
from cv_gateway_support import Folder
from pipeline_support import LOOP, LOOP_MASTER, PIPELINE, TRAIN, WORKFLOW
from plan_support import ANNA
from workflow_support import RTX, RunningClock, until

from khai.core.errors import ConflictError
from khai.core.workflow.names import CommandKind
from khai.harness.workflow.store import OPEN

ALWAYS = {"report.json", "report.md", "request_trace.json"}
ROUNDS = {"master": LOOP_MASTER, "workflow": LOOP}


def broken(gateway):
    """A sign that nobody can read: the training fails as long as it is there."""
    path = Path(gateway.signs["signs"]) / "broken"
    path.write_text("?")
    return path


def without_truth(gateway):
    """A request whose list of the truth lacks a sign, so the last step fails."""
    path = gateway.site.data / "short.jsonl"
    path.write_text("\n".join(Path(gateway.signs["truth"]).read_text().splitlines()[:-1]))
    return {"values": {"data": {**gateway.signs, "truth": str(path)}}}


def without_epochs(document):
    """The file without its line for the setting ``epochs``."""
    del document["steps"][0]["with"]
    return document


def ends(gateway, plan_id, note=""):
    """The supervisor ends a plan that it cannot repair; its status."""
    gateway.service.finish(ANNA, gateway.key(), plan_id, note)
    gateway.carry_on(plan_id)
    return gateway.view(plan_id)


def ran_itself(gateway, plan_id):
    """The steps whose programs have run in the plan itself."""
    [run] = gateway.engine_store.runs(plan_id)
    return [one.key.step for one in gateway.engine_store.tries(run.run_id) if not one.reused_from]


# ---- from the request to the delivery ----------------------------------------------------------------------
def test_a_pipeline_runs_and_its_results_are_delivered(sign_gateway):
    gateway = sign_gateway()
    plan_id = gateway.start()
    view = gateway.view(plan_id)
    assert view["pipeline"] == {
        "name": PIPELINE,
        "description": "Learn to read signs, and score it.",
    }
    assert view["answers"] == {"data": gateway.signs, "epochs": 2}
    [choice] = view["next_gears"]
    assert (choice["gear"], choice["skill"], choice["start_from"]) == (PIPELINE, PIPELINE, "workflow.yaml")
    assert view["standing"]["would_end_as"] == "exhausted"

    view = gateway.finish(plan_id)
    assert view["status"] == "completed"
    assert view["reason"].endswith(": every step has run")
    found, folder = view["delivery"], Folder(gateway, plan_id)
    assert (found["stop"], found["missing"], found["next"]) == ("completed", [], [])
    assert found["files"] == ["results/model.signs", "results/scores.json"]
    assert folder.files == {*ALWAYS, *found["files"]}
    assert folder.read("results/model.signs") == {"seen": 4}
    assert folder.read("results/scores.json") == {"accuracy": 4 / 6, "signs": 6, "set": "check"}
    assert found["results"]["scores"]["value"] == folder.read("results/scores.json")
    assert ran_itself(gateway, plan_id) == ["train", "read", "score"]


def test_the_user_hears_what_a_pipeline_does_and_what_it_has_made(sign_gateway):
    gateway = sign_gateway()
    plan_id = gateway.start()
    [(event, text)] = gateway.told(plan_id)
    assert event == "submitted"
    assert text.endswith(f"Its steps are train, read and score. The workers pull {IMAGE}.")
    assert "The plan may use at most 2 GPU-hours" in text
    gateway.finish(plan_id)
    facts = gateway.parts.facts(gateway.store.plan(plan_id))
    assert gateway.plans.domain(plan_id).progress_text(facts, facts.last, None) == ""
    [(event, text)] = gateway.told(plan_id)
    assert event == "ended"
    assert text == (
        f"Plan {plan_id} has ended: every step has run.\n\n"
        "What it has made:\n\n"
        "- model: results/model.signs (11 bytes)\n"
        "- scores: accuracy 0.667, signs 6 (all of it: results/scores.json)\n\n"
        "It used 0.00 of 2 GPU-hours. The report and the results are in the folder"
        f" {Folder(gateway, plan_id).path}. A new plan can go on from this one. It does not repeat the"
        " finished steps, except train and read, which read a folder."
    )


def test_the_report_of_a_pipeline(sign_gateway):
    gateway = sign_gateway()
    gateway.site.used = {"requests": 3, "tokens": 4_000}
    plan_id = gateway.start(values={"epochs": 1})
    gateway.finish(plan_id)
    folder = Folder(gateway, plan_id)
    lines = [
        f"# Plan {plan_id}: sign-reader",
        "- **What it does:** Learn to read signs, and score it.",
        "- **Status:** completed",
        "- **Why it stopped:** every step has run",
        "| model | train | results/model.signs (11 bytes) |",
        "| scores | score | accuracy 0.333, signs 6 (all of it: results/scores.json) |",
        f"| data.signs | {gateway.signs['signs']} |",
        "| epochs | 1 |",
        "| train |  | sign-train | succeeded | 0.00 | log: epochs 1, loss 0.5, rows 2 |",
        "| read |  | sign-read | succeeded | 0.00 |  |",
        "- 0.00 of 2 GPU-hours",
    ]
    assert [line for line in lines if line not in folder.report] == []
    assert not any(line.startswith("- **Next:**") for line in folder.report)
    record = folder.read("report.json")
    assert record["header"]["schema_version"] == "khai.pipeline-record.v1"
    assert record["asked"]["values"] == {"data": gateway.signs, "epochs": 1}
    assert set(record["asked"]["files"]) == {"data.train_list", "data.check_list", "data.truth"}
    assert record["cost"]["planning_model"] == gateway.site.used
    assert [one["state"] for one in record["steps"]] == ["succeeded"] * 3


def test_a_step_can_end_a_pipeline(sign_gateway):
    gateway = sign_gateway()
    plan_id = gateway.start(values={"epochs": 3})
    view = gateway.finish(plan_id)
    assert (view["status"], view["delivery"]["stop"]) == ("completed", "all_right")
    stopped = "- **Why it stopped:** a step of the workflow said so (all right)"
    assert stopped in Folder(gateway, plan_id).report


# ---- a loop ------------------------------------------------------------------------------------------------
def test_a_loop_ends_when_a_step_says_so(sign_gateway):
    gateway = sign_gateway(files=ROUNDS)
    plan_id = gateway.start(values={"epochs": 2, "rounds": 5})
    assert gateway.told(plan_id)[0][1].count("Its steps are rounds.train, rounds.read and rounds.score.") == 1
    view = gateway.finish(plan_id)
    assert view["status"] == "completed"
    assert view["reason"].endswith("a step of the workflow said so (all right)")
    assert view["delivery"]["stop"] == "all_right"
    assert view["delivery"]["results"]["accuracy"] == {"value": 1.0, "text": "1"}
    folder = Folder(gateway, plan_id)
    assert folder.read("results/model.signs") == {"seen": 8}
    assert "| accuracy | rounds.score | 1 |" in folder.report
    assert folder.read("report.json")["header"]["stop"]["rule"] == "stop when a step of the workflow says so"
    assert [line.split(" | ")[1] for line in folder.report if line.startswith("| rounds.train |")] == [
        "1",
        "2",
    ]


def test_a_loop_that_stands_still_in_a_round_goes_on_there(sign_gateway):
    gateway = sign_gateway(files=ROUNDS)
    plan_id = gateway.start(values={"rounds": 9})
    gateway.told(plan_id)
    gateway.run(plan_id, PIPELINE)
    [run] = gateway.engine_store.runs(plan_id)
    with gateway.background(plan_id):
        over = lambda: any(one.state != OPEN for one in gateway.engine_store.rounds(run.run_id))  # noqa: E731
        until(over, "the first round is over")
        sign = broken(gateway)
    assert gateway.status(plan_id) == "awaiting_decision"
    told = [text for event, text in gateway.told(plan_id) if event == "progress"]
    assert told[0] == f"Progress on plan {plan_id}: round 1 of 9 has ended (accuracy 0.333)."
    sign.unlink()
    gateway.service.run(ANNA, gateway.key(), plan_id)
    gateway.carry_on(plan_id)
    view = gateway.view(plan_id)
    assert (view["status"], view["delivery"]["stop"]) == ("completed", "all_right")
    assert view["gears"][0]["rounds"] == 3


def test_the_report_of_a_running_pipeline_shows_the_rounds_that_are_over(sign_gateway):
    gateway = sign_gateway(files=ROUNDS)
    plan_id = gateway.start(values={"rounds": 3})
    gateway.run(plan_id, PIPELINE)
    [run] = gateway.engine_store.runs(plan_id)
    folder = Folder(gateway, plan_id)
    with gateway.background(plan_id):
        over = lambda: any(one.state != OPEN for one in gateway.engine_store.rounds(run.run_id))  # noqa: E731
        until(over, "the first round is over")
        gateway.work.refresh_reports()
        report, files, header = folder.report, folder.files, folder.read("report.json")["header"]
    assert files == ALWAYS
    assert (header["stop"]["case"], header["stop"]["observed"]) == ("running", None)
    assert report[2].startswith("_Report running, ")
    assert "- **Status:** running" in report
    assert "## Results" not in report
    assert any(line.startswith("| rounds.score | 1 | sign-score | succeeded |") for line in report)
    assert folder.report[2].startswith("_Report final, ")
    assert (gateway.view(plan_id)["status"], gateway.view(plan_id)["delivery"]["stop"]) == (
        "completed",
        "all_right",
    )


# ---- a step that fails -------------------------------------------------------------------------------------
def test_a_failed_step_is_repeated_when_its_reason_is_gone(sign_gateway):
    gateway = sign_gateway()
    sign = broken(gateway)
    plan_id = gateway.start()
    view = gateway.finish(plan_id)
    assert view["status"] == "awaiting_decision"
    assert "a sign is broken" in view["reason"]
    assert view["standing"]["would_end_as"] == "failed"
    sign.unlink()
    gateway.service.run(ANNA, gateway.key(), plan_id)
    gateway.carry_on(plan_id)
    assert gateway.view(plan_id)["status"] == "completed"
    [first, *_] = Folder(gateway, plan_id).read("report.json")["steps"]
    assert (first["step"], first["state"], first["tries"]) == ("train", "succeeded", 2)
    assert "error" not in first


def test_a_pipeline_that_has_made_nothing_has_failed(sign_gateway):
    gateway = sign_gateway()
    broken(gateway)
    plan_id = gateway.start()
    gateway.finish(plan_id)
    view = ends(gateway, plan_id, "One of the signs is broken.")
    assert view["status"] == "failed"
    assert "the pipeline sign-reader has failed before it made anything: " in view["reason"]
    assert "a sign is broken" in view["reason"]
    found, folder = view["delivery"], Folder(gateway, plan_id)
    assert (found["stop"], found["results"], found["missing"]) == ("not_repaired", {}, ["model", "scores"])
    assert folder.files == ALWAYS
    assert "The plan has made nothing." in folder.report
    assert "- **Plan supervisor's note:** One of the signs is broken." in folder.report
    assert any(line.startswith("- **What went wrong:** ") for line in folder.report)
    [row] = [line for line in folder.report if line.startswith("| train |")]
    assert "| failed |" in row and "a sign is broken" in row
    assert "It has made nothing that it was to deliver." in dict(gateway.told(plan_id))["ended"]


def test_a_plan_whose_last_step_fails_delivers_the_rest(sign_gateway):
    gateway = sign_gateway()
    plan_id = gateway.start(**without_truth(gateway))
    assert gateway.finish(plan_id)["standing"]["would_end_as"] == "exhausted"
    view = ends(gateway, plan_id)
    found, folder = view["delivery"], Folder(gateway, plan_id)
    assert view["status"] == "exhausted"
    assert view["reason"].startswith("the work is not complete: score: ")
    assert (list(found["results"]), found["missing"]) == (["model"], ["scores"])
    assert folder.files == {*ALWAYS, "results/model.signs"}
    ended = dict(gateway.told(plan_id))["ended"]
    assert ended.startswith(f"Plan {plan_id} has ended before its work was done: score: ")
    assert "- not made: scores" in ended


def test_a_failed_plan_goes_on_after_a_restart(sign_gateway):
    gateway = sign_gateway()
    sign = broken(gateway)
    plan_id = gateway.start()
    gateway.finish(plan_id)
    assert ends(gateway, plan_id)["status"] == "failed"
    sign.unlink()
    gateway.restart()
    assert gateway.service.resume(ANNA, gateway.key(), plan_id)["status"] == "running"
    gateway.carry_on(plan_id)
    view = gateway.view(plan_id)
    assert (view["status"], list(view["delivery"]["results"])) == ("completed", ["model", "scores"])
    assert Folder(gateway, plan_id).files == {*ALWAYS, "results/model.signs", "results/scores.json"}


# ---- plans that end early ----------------------------------------------------------------------------------
def test_the_user_stops_a_pipeline(sign_gateway):
    gateway = sign_gateway()
    plan_id = gateway.start(**without_truth(gateway))
    gateway.finish(plan_id)
    gateway.service.post_command(ANNA, gateway.key(), plan_id, CommandKind.STOP, "that is enough")
    gateway.carry_on(plan_id)
    view = gateway.view(plan_id)
    assert (view["status"], view["delivery"]["stop"]) == ("stopped", "user_stop")
    assert view["delivery"]["results"]["model"]["file"] == "results/model.signs"
    ended = dict(gateway.told(plan_id))["ended"]
    assert ended.startswith(f"Plan {plan_id} was stopped.\n\nWhat it has made:\n\n- model: ")


def test_the_user_stops_a_pipeline_before_its_first_step(sign_gateway):
    gateway = sign_gateway()
    plan_id = gateway.start()
    gateway.service.post_command(ANNA, gateway.key(), plan_id, CommandKind.STOP, "I will ask again")
    gateway.carry_on(plan_id)
    found, folder = gateway.view(plan_id)["delivery"], Folder(gateway, plan_id)
    assert (found["stop"], found["why"], found["results"]) == ("user_stop", "no step has run", {})
    assert folder.files == ALWAYS
    assert {"No step has run.", "The plan has made nothing."} <= set(folder.report)


def test_a_pipeline_stops_when_its_gpu_hours_are_used_up(sign_gateway):
    gateway = sign_gateway()
    sign = broken(gateway)
    plan_id = gateway.start()
    gateway.finish(plan_id)
    sign.unlink()
    plan = gateway.store.plan(plan_id)
    used = replace(plan.limits, gpu_seconds=gateway.parts.gpu_seconds(plan))
    gateway.store.update(plan_id, limits=used)
    gateway.service.run(ANNA, gateway.key(), plan_id)
    gateway.carry_on(plan_id)
    view = gateway.view(plan_id)
    assert (view["status"], view["delivery"]["stop"]) == ("exhausted", "budget")
    more = "ask for a new plan that goes on from this one, with a larger GPU budget"
    assert view["delivery"]["next"] == [more]
    folder = Folder(gateway, plan_id)
    assert f"- **Next:** {more}" in folder.report
    assert folder.read("report.json")["header"]["stop"]["rule"] == "stop when the GPU-hours are used"
    ended = dict(gateway.told(plan_id))["ended"]
    assert ended.startswith(f"Plan {plan_id} has ended before its work was done: ")
    assert f"What you can do next: {more}." in ended


def test_a_pipeline_stops_when_its_time_is_up(sign_gateway):
    clock = RunningClock()
    gateway = sign_gateway(clock=clock)
    plan_id = gateway.start(budget={"gpu_hours": 2, "wall_clock_s": 3600}, **without_truth(gateway))
    gateway.finish(plan_id)
    clock.ahead = 3600
    gateway.carry_on(plan_id)
    view = gateway.view(plan_id)
    assert (view["status"], view["delivery"]["stop"]) == ("exhausted", "wall_time")
    assert view["reason"].startswith(
        "the time is up while it waited for a decision: the work is not complete"
    )
    assert view["delivery"]["next"] == ["ask for a new plan that goes on from this one, with more time"]
    assert list(view["delivery"]["results"]) == ["model"]


# ---- the approved file -------------------------------------------------------------------------------------
def test_the_supervisor_cannot_change_the_steps(sign_gateway):
    gateway = sign_gateway()
    plan_id = gateway.start()
    document = gateway.write(plan_id)
    document["steps"][0]["with"]["epochs"] = 9
    answer = gateway.compile(plan_id, PIPELINE, document)
    assert answer["version"] is None
    [problem] = answer["problems"]
    assert "epochs" in problem
    del document["steps"][2]
    del document["deliver"]["scores"]
    [problem] = gateway.compile(plan_id, PIPELINE, document)["problems"]
    assert problem == "the steps are train, read, but the user has approved train, read, score"
    # Whatever happens to that copy, the approved file is still the same
    assert gateway.finish(plan_id)["status"] == "completed"


def test_a_setting_that_the_user_agrees_to_is_used(sign_gateway):
    gateway = sign_gateway()
    sign = broken(gateway)
    plan_id = gateway.start()
    gateway.finish(plan_id)
    sign.unlink()
    settings = {TRAIN: {"epochs": 3}}
    gateway.service.ask(ANNA, gateway.key(), plan_id, "May I show each sign three times?", settings)
    gateway.service.answer(ANNA, gateway.key(), plan_id, "yes", agreed=True)
    [problem] = gateway.compile(plan_id, PIPELINE, gateway.written(plan_id))["problems"]
    assert problem.endswith("Leave the line out")
    gateway.run(plan_id, PIPELINE, without_epochs(gateway.written(plan_id)))
    gateway.carry_on(plan_id)
    view, folder = gateway.view(plan_id), Folder(gateway, plan_id)
    assert (view["status"], view["settings"]) == ("completed", settings)
    assert folder.read("results/model.signs") == {"seen": 6}
    assert "| sign-train | epochs 3 |" in folder.report
    assert "| epochs | 2 |" in folder.report  # what was asked stays what it was

    # A new plan keeps the setting, and its file has to leave the line out from the start
    second = gateway.start(continues=plan_id)
    [choice] = gateway.view(second)["next_gears"]
    [_, line] = choice["change"]
    assert line == "Leave out the line epochs of the step train: the user has agreed to 3 since"
    assert choice["earlier_file"] == {"plan_id": plan_id, "version": 2}
    gateway.run(second, PIPELINE, without_epochs(gateway.write(second)))
    gateway.carry_on(second)
    assert Folder(gateway, second).read("results/model.signs") == {"seen": 6}


def test_a_file_that_is_another_one_than_the_approved_is_not_used(sign_gateway):
    gateway = sign_gateway()
    truth = Path(gateway.signs["truth"])
    before = truth.read_text()
    plan_id = gateway.approve()
    truth.write_text(before.replace("stop", "halt"))
    gateway.service.start(ANNA, plan_id, "executor-1")
    gateway.carry_on(plan_id)
    view = gateway.view(plan_id)
    assert view["status"] == "failed"
    assert f"{truth} is not the file any more that the user has approved" in view["reason"]
    assert view["delivery"]["results"] == {}
    assert "Bring the old one back" in view["reason"]
    assert "It has made nothing that it was to deliver." in dict(gateway.told(plan_id))["ended"]

    truth.write_text(before)
    gateway.service.resume(ANNA, gateway.key(), plan_id)
    gateway.carry_on(plan_id)
    assert gateway.finish(plan_id)["status"] == "completed"


def test_the_files_are_read_once(sign_gateway):
    """KHAI has a copy of each file once the plan has begun, so the user can change their own."""
    gateway = sign_gateway()
    plan_id = gateway.start()
    for name in ("train_list", "check_list", "truth"):
        Path(gateway.signs[name]).write_text("")
    assert gateway.finish(plan_id)["delivery"]["results"]["scores"]["value"]["accuracy"] == 4 / 6


def test_a_file_that_khai_has_already_can_go_away(sign_gateway):
    """An earlier plan has read the same files. So only the folder is still needed."""
    gateway = sign_gateway()
    gateway.finish(gateway.start())
    plan_id = gateway.approve(values={"epochs": 1})
    for name in ("train_list", "check_list", "truth"):
        Path(gateway.signs[name]).unlink()
    gateway.service.start(ANNA, plan_id, "executor-1")
    gateway.carry_on(plan_id)
    assert gateway.finish(plan_id)["status"] == "completed"


def test_a_folder_that_is_gone_stops_the_plan_before_it_runs(sign_gateway):
    gateway = sign_gateway()
    plan_id = gateway.approve()
    folder = Path(gateway.signs["signs"])
    folder.rename(folder.with_name("elsewhere"))
    gateway.service.start(ANNA, plan_id, "executor-1")
    gateway.carry_on(plan_id)
    assert gateway.view(plan_id)["status"] == "failed"
    assert str(folder) in gateway.reason(plan_id)


def test_a_plan_does_not_run_another_pipeline_than_the_approved_one(sign_gateway, tmp_path):
    gateway = sign_gateway()
    waits, begins = gateway.start(), gateway.approve()
    ready = tmp_path / "own-skills" / PIPELINE / "workflow.yaml"
    ready.write_text(WORKFLOW.replace('"${plan.epochs}"', "7"))
    skill = ready.with_name("SKILL.md")
    skill.write_text(skill.read_text().replace("  epochs:", "  # epochs:"))
    gateway.restart()
    with pytest.raises(ConflictError, match="has changed on this site") as refused:
        gateway.compile(waits, PIPELINE, {"metadata": {}})
    assert refused.value.code == "pipeline_changed"
    gateway.service.start(ANNA, begins, "executor-1")
    gateway.carry_on(begins)
    assert gateway.status(begins) == "failed"
    assert "A new plan can go on from this one" in gateway.reason(begins)
    # Both can still be read, and the user can stop the one that waits
    assert gateway.view(waits)["answers"]["epochs"] == 2
    gateway.service.post_command(ANNA, gateway.key(), waits, CommandKind.STOP, "I will ask again")
    gateway.carry_on(waits)
    assert gateway.view(waits)["status"] == "stopped"


# ---- the plan after it -------------------------------------------------------------------------------------
def test_a_new_plan_goes_on_from_an_ended_one(sign_gateway):
    gateway = sign_gateway()
    first = gateway.start()
    gateway.finish(first)
    second = gateway.start(continues=first, values={"epochs": 3})
    [choice] = gateway.view(second)["next_gears"]
    assert choice["earlier_file"] == {"plan_id": first, "version": 1}
    view = gateway.finish(second)
    assert (view["status"], view["continues"]) == ("completed", first)
    assert view["delivery"]["results"]["scores"]["value"]["accuracy"] == 1
    report = Folder(gateway, second).report
    assert f"- **It goes on from the plan:** {first}" in report
    assert "| epochs | 3 |" in report


def test_a_new_plan_does_not_repeat_a_finished_step_that_reads_no_folder(sign_gateway):
    gateway = sign_gateway()
    first = gateway.start()
    gateway.finish(first)
    second = gateway.start(continues=first, budget={"gpu_hours": 3})
    view = gateway.finish(second)
    assert ran_itself(gateway, second) == ["train", "read"]
    [taken] = view["taken_over"]
    assert (taken["plan_id"], taken["steps"]) == (first, 1)
    [row] = [line for line in Folder(gateway, second).report if line.startswith("| score |")]
    assert f"taken over from {first}. scores: accuracy 0.667" in row


def test_a_smaller_plan_takes_the_place_of_one_that_runs(sign_gateway):
    gateway = sign_gateway()
    broken(gateway)
    old = gateway.start()
    gateway.finish(old)
    new = gateway.change(old, {"budget": {"gpu_hours": 1}}, "one hour is enough")
    assert "proposed" not in new
    gateway.carry_on(old)
    assert (gateway.status(old), gateway.view(old)["replaced_by"]) == ("stopped", new["plan_id"])
    assert f"- **It was replaced by the plan:** {new['plan_id']}" in Folder(gateway, old).report

    more = gateway.change(new["plan_id"], {"values": {"epochs": 3}}, "show them more often")
    assert more["proposed"] is True
    assert more["approval_needed"] == ["epochs changes from 2 to 3"]
    assert gateway.status(new["plan_id"]) == "queued"


# ---- beside other plans ------------------------------------------------------------------------------------
def test_plans_for_pipelines_and_for_khais_own_gears_live_side_by_side(sign_gateway):
    gateway = sign_gateway()
    signs = gateway.start()
    model = gateway.service.propose(ANNA, gateway.key(), super(type(gateway), gateway).task())
    assert model["summary"]["loop"]
    other = gateway.service.approve(ANNA, gateway.key())["plan_id"]
    assert gateway.plans.closed_folders() == [str(gateway.site.data / "benchmark")]
    assert "targets" in gateway.view(other) and "targets" not in gateway.view(signs)
    assert gateway.finish(signs)["status"] == "completed"


def test_a_plan_runs_on_the_gpus_that_the_user_has_named(sign_gateway):
    gateway = sign_gateway(machine("w1", RTX, RTX), machine("w2", RTX, RTX))
    plan_id = gateway.start(gpu_devices=[1])
    assert gateway.finish(plan_id)["status"] == "completed"
    [run] = gateway.engine_store.runs(plan_id)
    tries = {one.key.step: one for one in gateway.engine_store.tries(run.run_id)}
    assert {name: tuple(one.gpus) for name, one in tries.items()} == {
        "train": (1,),
        "read": (1,),
        "score": (),
    }
    assert tries["train"].worker_id == tries["read"].worker_id
