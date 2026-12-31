# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whole CV plans that go on with a search for better training settings, after their Data Gear.

Everything is KHAI's own but the model (``worker_image``). It learns too slowly to meet its target with more
data: one round takes it from 0.5 to 0.5003. But it likes other training settings (``LIKES``): it scores 0.1
more when its learning rate falls in a straight line, and 0.2 more when the rate stays the same. The searches
here try out nothing but that one setting (``SEARCH``). So they have three trials: one with the settings of
the plan, and one with each other value.
"""

import json
from dataclasses import replace

import pytest
from cv_bench_support import machine
from cv_gateway_support import (
    ALWAYS,
    FAILURES,
    MODEL_FILES,
    Folder,
    fails_once,
    outputs,
    train,
)
from plan_support import ANNA
from workflow_support import RTX

from khai.core.cv.validation import file_sha256
from khai.core.workflow.names import CommandKind
from khai.harness.workflow.store import FINAL

SCHEDULER = "train.optim.scheduler"
SLOW = {"gain": 0.0001}
LIKES = {**SLOW, "likes": {SCHEDULER: {"linear": 0.1, "constant": 0.2}}}
OTHERS = (
    "train.optim.vision_lr",
    "train.optim.text_lr",
    "train.optim.weight_decay",
    "train.optim.warmup_steps",
)
SEARCH = {"trials": 4, "space": {"params": dict.fromkeys(OTHERS)}}
ONE_ROUND = {"deft_mining": {"iterations": 1}}
MORE_SETTINGS = "let the search try other training settings too"
TRAIN_MORE = "train longer or on more data, or run the DEFT loop"


def search(**changes):
    """A request for one round of the DEFT loop, and a search after it."""
    return {**ONE_ROUND, "gears": {"hpo": {**SEARCH, **changes}}}


def scores(found):
    """The trials of a delivery: the score of each one by the value that it tried; None for a failed one."""
    return {
        one["settings"].get(SCHEDULER, "the plan's"): one["scores"].get("retrieval_map")
        for one in found["trials"]
    }


def strict(gateway, plan_id):
    """The file of the search, for a supervisor who wants to hear of the first trial that fails."""
    document = gateway.write(plan_id, "hpo")
    next(step for step in document["steps"] if "loop" in step)["loop"]["allow_failed"] = 0
    return document


def job(gateway, plan_id, step):
    """What the newest try of a step of the plan's newest gear has told its worker (``trials.train/r2``)."""
    folder = gateway.engine_store.runs(plan_id)[-1].folder / "steps" / step
    newest = max(folder.glob("try-*"), key=lambda path: int(path.name[4:]), default=folder)
    return json.loads((newest / "job" / "job.json").read_text())["payload"]


def tries(gateway, plan_id, step):
    """The tries of a step of the plan's newest gear, by their round."""
    run = gateway.engine_store.runs(plan_id)[-1]
    return {one.key.round: one for one in gateway.engine_store.tries(run.run_id) if one.key.step == step}


# ---- a search ----------------------------------------------------------------------------------------------
def test_a_search_meets_the_target_that_more_data_has_missed(cv_gateway):
    gateway = cv_gateway(model=LIKES)
    target = {"objectives": [{"target": 0.7}]}
    plan_id = gateway.start(kpi=target, gears={"hpo": SEARCH})  # after two rounds
    first = gateway.finish(plan_id)
    assert (first["status"], first["reason"]) == (
        "awaiting_decision",
        "the gear data has ended (max_rounds). What runs next?",
    )
    [choice] = first["next_gears"]
    assert (choice["gear"], choice["skill"], choice["start_from"]) == ("hpo", "hpo-gear", "workflow.yaml")
    assert choice["why"].startswith("the target is missed, and with other training settings")
    assert first["plan_values"]["hpo"]["trials"] == 4
    assert list(first["plan_values"]["hpo"]["search"]["space"]["params"]) == [SCHEDULER]

    view, folder = gateway.finish(plan_id, "hpo"), Folder(gateway, plan_id)
    found, card = view["delivery"], folder.read("model_card.json")
    assert view["reason"] == (
        "the gear hpo has ended (target_met), and no other gear is left: retrieval_map is 0.711, and the"
        " target is 0.7 or more"
    )
    assert (view["status"], found["stop"], found["next"]) == ("candidate_found", "target_met", [])
    assert scores(found) == {"the plan's": 0.5106, "linear": 0.6106, "constant": 0.7106}
    best = next(one for one in found["trials"] if one["settings"] == {SCHEDULER: "constant"})
    assert (found["round"], card["training_settings"]) == (best["trial"], best["settings"])
    assert (found["test"]["score"]["winner"], found["test"]["score"]["baseline"]) == (0.7106, 0.5)

    # the delivery has the model and the training log of that trial, and the gap analysis of the loop before
    assert folder.files == {*ALWAYS, *MODEL_FILES, *FAILURES, "root_cause_report_round_02.md"}
    made = outputs(gateway, plan_id, "trials.train", int(found["round"].rpartition(".r")[2]))
    assert card["sha256"] == made["checkpoint"]["sha256"] == file_sha256(folder.path / card["file"])

    # the first trial has the settings of the plan, so it is the last training of the loop once more
    [same, *others] = tries(gateway, plan_id, "trials.train").values()
    assert same.reused_from["step"] == "rounds.train" and same.gpu_seconds == 0
    assert all(one.reused_from is None for one in others)

    report = folder.report
    assert f"- **Its training settings:** {SCHEDULER} constant; the others are the plan's" in report
    assert [line.split(" | ")[:4] for line in report if line.startswith(("| data |", "| hpo |"))] == [
        ["| data", "siglip2-pas", "2 rounds", "max rounds"],
        ["| hpo", "siglip2-pas", "3 trials", "target met"],
    ]
    [(event, text)] = gateway.told(plan_id)
    assert (event, text.startswith(f"Plan {plan_id} has ended after 2 rounds and 3 trials. **The")) == (
        "ended",
        True,
    )
    assert f"A trial of the search has made it, with {SCHEDULER} constant." in text

    # and it is found among the past plans by its trials
    past = gateway.plans.past_plans
    query = "SELECT rounds, trials, stop_case FROM plans WHERE trials > 0"
    assert past.search(ANNA, query)["rows"] == [{"rounds": 2, "trials": 3, "stop_case": "target_met"}]
    results = past.facts([plan_id])["plans"][0]["facts"]["results"]
    assert results["training_settings"] == {SCHEDULER: "constant"}
    assert [one["settings"] for one in results["rounds"] if one["round"].startswith("hpo.")] == [
        one["settings"] for one in found["trials"]
    ]


def test_a_search_without_a_better_trial_leaves_the_model_of_the_loop(cv_gateway):
    gateway = cv_gateway(model=SLOW)
    plan_id = gateway.start(**search(trials=2))
    gateway.finish(plan_id)
    view, folder = gateway.finish(plan_id, "hpo"), Folder(gateway, plan_id)
    found = view["delivery"]
    assert (view["status"], found["stop"], found["round"]) == ("exhausted", "max_trials", "data.r1")
    assert found["next"][:2] == [
        "allow more trials in the search for better training settings",
        "allow more rounds",
    ]
    assert [one["kept"] for one in found["trials"]] == [False, False]
    assert "training_settings" not in folder.read("model_card.json")
    assert not any(line.startswith("- **Its training settings") for line in folder.report)
    # the test set has scored the model of the loop, with the file of the loop
    loop, searched = gateway.engine_store.runs(plan_id)
    assert (loop.part, searched.part == FINAL) == (FINAL, False)
    assert found["test"]["score"]["winner"] == 0.5003


def test_two_trials_run_side_by_side_when_each_gets_one_of_two_gpus(cv_gateway):
    gateway = cv_gateway(machine("w1", RTX, RTX), model=LIKES)
    plan_id = gateway.start(**search(gpus_per_trial=1))
    gateway.finish(plan_id)
    view = gateway.finish(plan_id, "hpo")
    assert scores(view["delivery"]) == {"the plan's": 0.5003, "linear": 0.6003, "constant": 0.7003}
    trained = tries(gateway, plan_id, "trials.train")
    assert {trained[1].gpus, trained[2].gpus} == {(0,), (1,)}
    assert max(trained[1].started_at, trained[2].started_at) < min(trained[1].ended_at, trained[2].ended_at)
    # the loop has trained on both GPUs, which can give another model: the first trial trains again
    assert trained[1].reused_from is None


def test_a_search_goes_on_with_the_better_one_of_two_models(cv_gateway):
    """The second model is the first one with another setting of its own, which is better."""
    config = {"train": {"optim": {"scheduler": "linear"}}}
    second = {"id": "siglip2-pas-b", "model": "siglip2-pas", "config": config}
    gateway = cv_gateway(model=LIKES, bindings=[second])
    plan_id = gateway.start(
        task="embedding.retrieval.v1",
        model={"candidates": ["siglip2-pas", "siglip2-pas-b"], "max_candidates": 2},
        kpi={"objectives": [{"metric": "retrieval_map", "target": 0.85}]},
        **search(),
    )
    assert [one["gear"] for one in gateway.finish(plan_id)["next_gears"]] == ["data-2", "hpo"]
    [choice] = gateway.finish(plan_id, "data-2")["next_gears"]
    assert choice["change"] == ("Read the gear data-2: write ${gears.data-2.…} for every ${gears.data.…}",)
    view = gateway.finish(plan_id, "hpo")
    found = view["delivery"]
    assert (view["status"], found["stop"]) == ("exhausted", "no_settings_left")
    assert found["model"].endswith("/siglip2-pas-b.model")
    names = [one["round"] for one in found["rounds"]] + [one["trial"] for one in found["trials"]]
    assert names == ["data.start", "data.r1", "data-2.start", "data-2.r1", "hpo.r1", "hpo.r2", "hpo.r3"]
    assert scores(found) == {"the plan's": 0.6003, "cosine": 0.5003, "constant": 0.7003}
    assert [one["model"] for one in view["models"]] == ["siglip2-pas", "siglip2-pas-b", "siglip2-pas-b"]


@pytest.mark.parametrize(
    ("kpi", "status", "stop"),
    [
        ({}, "exhausted", "no_settings_left"),
        ({"objectives": [{"target": 0.6}]}, "candidate_found", "target_met"),
    ],
    ids=["the target is missed", "the target is met"],
)
def test_a_plan_that_trains_once_is_judged_by_its_target_when_it_searches(cv_gateway, kpi, status, stop):
    """Without a search nothing in such a plan compares two models, so its work is just done."""
    gateway = cv_gateway(model=LIKES)
    plan_id = gateway.start(**train(evaluate_after_train=True), gears={"hpo": SEARCH}, kpi=kpi)
    [choice] = gateway.finish(plan_id)["next_gears"]
    assert choice["start_from"] == "workflows/training-set.yaml"
    view, folder = gateway.finish(plan_id, "hpo"), Folder(gateway, plan_id)
    found = view["delivery"]
    assert (view["status"], found["stop"]) == (status, stop)
    assert found["next"] == ([MORE_SETTINGS, TRAIN_MORE] if status == "exhausted" else [])
    judged = [one for one in found["trials"] if one["scores"]]  # one may still run when the target is met
    best = max(judged, key=lambda one: one["scores"]["retrieval_map"])
    assert (found["round"], best["training_set"]) == (best["trial"], 5)
    assert found["targets"]["kpi"]["value"] == found["test"]["score"]["winner"]
    assert folder.files == ALWAYS | MODEL_FILES


# ---- trials that fail --------------------------------------------------------------------------------------
def test_a_trial_that_fails_is_left_out(cv_gateway):
    gateway = cv_gateway(model=LIKES)
    fails_once(gateway, "trials.train.r2")
    plan_id = gateway.start(**search())
    gateway.finish(plan_id)
    view, folder = gateway.finish(plan_id, "hpo"), Folder(gateway, plan_id)
    found = view["delivery"]
    assert (view["status"], found["stop"]) == ("exhausted", "no_settings_left")
    first, lost, best = found["trials"]
    assert (lost["scores"], lost["kept"]) == ({}, None)
    assert lost["failed"] == "the loss is not a number (op_failed)"
    assert "failed" not in first and (best["kept"], best["trial"]) == (True, found["round"])
    report = folder.report
    assert "- hpo.r2 failed: the loss is not a number (op_failed)" in report
    rounds = report[: report.index("### KPI and cost by round")]  # that table has a row of each round again
    [row] = [line for line in rounds if line.startswith("| hpo.r2 |")]
    assert row.endswith(" | failed |")


def test_a_search_goes_on_with_a_smaller_batch_when_the_user_agrees(cv_gateway):
    gateway = cv_gateway(model=LIKES)
    fails_once(gateway, "trials.train.r2")
    plan_id = gateway.start(**search())
    gateway.finish(plan_id)
    gateway.run(plan_id, "hpo", strict(gateway, plan_id))
    gateway.carry_on(plan_id)
    view = gateway.view(plan_id)
    assert view["status"] == "awaiting_decision"
    assert "trials.train in round 2: the loss is not a number" in view["reason"]

    smaller = {"data-gear/train/train": {"hyperparameters": {"dataset.train.batch_size": 16}}}
    gateway.service.ask(ANNA, gateway.key(), plan_id, "May I take 16 images at a time?", smaller)
    gateway.service.answer(ANNA, gateway.key(), plan_id, "yes", agreed=True)
    gateway.run(plan_id, "hpo", document=gateway.written(plan_id))
    gateway.carry_on(plan_id)
    view, folder = gateway.view(plan_id), Folder(gateway, plan_id)
    found = view["delivery"]
    assert (view["status"], len(found["trials"])) == ("exhausted", 3)
    assert None not in scores(found).values()
    for number in (2, 3):  # each trial keeps the settings that it tries, and also has what the user agreed to
        payload = job(gateway, plan_id, f"trials.train/r{number}")
        assert payload["config"]["dataset"]["train"]["batch_size"] == 16
        tried = payload["options"]["request"]["hyperparameters"]
        assert tried == found["trials"][number - 1]["settings"] and list(tried) == [SCHEDULER]
    agreed = "- **Changed on the way, as you agreed:** dataset.train.batch_size 16 (data-gear/train/train)"
    assert agreed in folder.report


def test_a_plan_that_is_stopped_in_its_search_delivers_the_best_trial_so_far(cv_gateway):
    gateway = cv_gateway(model=LIKES)
    fails_once(gateway, "trials.train.r3")
    plan_id = gateway.start(**search())
    gateway.finish(plan_id)
    gateway.run(plan_id, "hpo", strict(gateway, plan_id))
    gateway.carry_on(plan_id)
    told = [text for event, text in gateway.told(plan_id) if event == "progress"]
    said, used = told[-1].rsplit("; it used ", 1)  # what the round has brought, then what it has used
    assert said.endswith("0.600 on the proxy set; the best one before it had 0.500")
    assert used.endswith(" hours.") and " GPU-hours" in used
    assert "trial 2 of 4 (train.optim.scheduler " in told[-1]

    gateway.service.post_command(ANNA, gateway.key(), plan_id, CommandKind.STOP, "that is enough")
    gateway.carry_on(plan_id)
    view, folder = gateway.view(plan_id), Folder(gateway, plan_id)
    found = view["delivery"]
    assert (view["status"], found["stop"], found["round"]) == ("stopped", "user_stop", "hpo.r2")
    assert found["targets"]["kpi"]["value"] == 0.6003
    ended = dict(gateway.told(plan_id))["ended"]
    assert ended.startswith(f"Plan {plan_id} was stopped after 1 round and 2 trials.")
    [row] = [line for line in folder.report if line.startswith("| hpo |")]
    assert row.split(" | ")[2:4] == ["2 trials", "user stop"]


def test_a_search_whose_gpu_hours_are_used_up_ends_with_the_best_trial(cv_gateway):
    gateway = cv_gateway(model=LIKES)
    fails_once(gateway, "trials.train.r3")
    plan_id = gateway.start(**search())
    gateway.finish(plan_id)
    gateway.run(plan_id, "hpo", strict(gateway, plan_id))
    gateway.carry_on(plan_id)
    plan = gateway.store.plan(plan_id)
    used = replace(plan.limits, gpu_seconds=gateway.parts.gpu_seconds(plan))
    gateway.store.update(plan_id, limits=used)
    gateway.service.run(ANNA, gateway.key(), plan_id)
    gateway.carry_on(plan_id)
    found = gateway.view(plan_id)["delivery"]
    assert (found["stop"], found["round"], found["test"]["score"]["winner"]) == ("budget", "hpo.r2", 0.6003)
    assert "approve more GPU-hours" in found["next"]
