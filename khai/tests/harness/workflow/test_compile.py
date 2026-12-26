# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The compile step: what a right workflow file becomes, and that the engine runs the result."""

from dataclasses import replace

import pytest
from compile_support import (
    CARDS,
    MODEL,
    OFFER,
    PLAN,
    ToyKit,
    compiled,
    inner,
    plan_values,
    workflow,
)
from workflow_support import RTX, Site, ends, worker

from khai.core.workflow.files import LockedLoop
from khai.core.workflow.names import RunState


def steps_of(result):
    """The compiled steps by their full names, and the loop by its own."""
    found = {step.name: step for step in (*result.workflow.before_loop, *result.workflow.final)}
    loop = result.workflow.loop
    return {**found, **({loop.id: loop, **{step.name: step for step in loop.steps}} if loop else {})}


def without_loop(document):
    """The file with only its steps before the loop."""
    document["steps"] = [step for step in document["steps"] if "loop" not in step]
    del document["final"]
    document["deliver"] = {"score": "${steps.baseline.outputs.score}"}
    return document


# ---- what is filled in


def test_images_settings_limits_and_plan_values_are_filled_in():
    steps = steps_of(compiled(workflow()))
    find, baseline = steps["rounds.find"], steps["baseline"]
    assert find.task["image"] == "site/gpu-tools@sha256:2"
    assert find.settings == {"method": "near", "width": 25, "max_rows": "${steps.advice.outputs.max_rows}"}
    assert find.skill == {"version": "1.2.0", "fingerprint": "files-of-toy-find"}
    assert steps["rounds.train"].settings == {"epochs": 1}
    assert baseline.task["command"][-1] == "toy-net"
    assert baseline.inputs == {"model": MODEL, "data": "${steps.train_set.outputs.data}"}
    assert (baseline.timeout, baseline.max_attempts, baseline.retry_on) == (4 * 3600, 2, ("worker_lost",))
    assert (baseline.gpus, baseline.requirements["shm"]) == (2, "8g")
    assert steps["target"].task["request"] == {"target": {"value": 0.9}}


def test_the_loop_gets_the_approved_rounds_and_the_next_gear_learns_what_it_is_handed():
    result = compiled(workflow())
    loop = result.workflow.loop
    assert (loop.max_rounds, loop.at_once, loop.allow_failed) == (2, 1, 0)
    assert result.workflow.delivers == {"best": "toy.score", "rows": "toy.rows"}
    assert result.workflow.metadata == {"name": "toy", "plan": "plan-1", "gear": "data", "skill": "toy"}
    assert result.notes == ()


def test_a_step_waits_for_what_it_reads_for_its_card_and_for_every_stop_rule_before_it():
    steps = steps_of(compiled(workflow()))
    assert steps["compare"].needs == ("train_set", "test_set")
    assert steps["baseline"].needs == ("train_set",)
    # what the steps of the loop need from outside is what the loop itself waits for: ``compare`` because of
    # the card of ``find``, ``target`` because its stop rule skips the loop
    assert steps["rounds"].needs == ("train_set", "test_set", "compare", "baseline", "target")
    assert steps["rounds.find"].needs == ("advice",)
    assert steps["rounds.evaluate"].needs == ("collect", "train")  # ``collect`` can stop the loop
    assert steps["best_on_test"].needs == ("test_set", "rounds")


def test_a_step_is_skipped_without_the_inputs_that_its_card_must_have():
    steps = steps_of(compiled(workflow()))
    assert steps["rounds.find"].skip_if_empty == ("score", "held_out")
    assert steps["rounds.collect"].skip_if_empty == ()
    assert steps["compare"].skip_if_empty == ("one",)


def test_only_the_same_plan_may_use_what_was_read_from_a_folder_of_the_user():
    steps = steps_of(compiled(workflow()))
    assert (steps["train_set"].folders, steps["train_set"].reuse) == (("folder",), "same_plan")
    assert steps["rounds.train"].reuse == "always"
    assert steps["rounds.keep"].reuse == "never"  # a fixed rule takes no time


def test_a_value_that_a_step_gives_is_checked_when_it_is_there():
    find = steps_of(compiled(workflow()))["rounds.find"]
    assert find.check_with == {
        "max_rows": {"type": "integer", "min": 1, "max": 1000, "required": False, "default": None}
    }


def test_a_fixed_rule_and_an_agent_get_every_input_of_their_card():
    """They find an input empty that the file leaves out. A program is not told about it."""
    document = workflow()
    del inner(document, "collect")["inputs"]["found"]
    del inner(document, "advice")["inputs"]["rows"]
    del inner(document, "compare")["inputs"]["other"]
    steps = steps_of(compiled(document))
    assert steps["rounds.collect"].inputs == {"before": "${vars.rows}", "found": None}
    assert steps["rounds.advice"].inputs == {"score": "${vars.best}", "rows": None}
    assert steps["compare"].inputs == {"one": "${steps.train_set.outputs.data}"}


def test_the_same_question_to_an_agent_is_not_asked_twice():
    """Its answer can be used again, like the result of a program."""
    steps = steps_of(compiled(workflow()))
    assert (steps["rounds.advice"].reuse, steps["rounds.collect"].reuse) == ("always", "never")


def test_a_kit_sees_what_the_file_says_for_each_line_of_a_card():
    seen = {}

    class Looks(ToyKit):
        def finish(self, draft, approved):
            find, collect = draft.step("find"), draft.step("collect")
            seen.update(
                names=(find.name, find.part.value, find.operation),
                whole=find.connected("${inputs.score}"),
                field=find.connected("${inputs.score.model}"),
                setting=(find.connected("${with.method}"), find.connected("${with.max_rows}")),
                nothing=(find.connected("${with.depth}"), collect.connected("${inputs.found.count}")),
                words=(find.connected("a word"), find.connected("${plan.model}")),
                origins=[str(one) for one in draft.origins("${vars.best.model}")],
                nobody=draft.step("nobody"),
            )
            return super().finish(draft, approved)

    document = workflow()
    del inner(document, "collect")["inputs"]["found"]
    compiled(document, kit=Looks())
    assert seen == {
        "names": ("rounds.find", "loop", None),
        "whole": "${vars.best}",
        "field": "${vars.best.model}",
        "setting": ("near", "${steps.advice.outputs.max_rows}"),
        "nothing": (None, None),
        "words": ("a word", "${plan.model}"),
        # a value of the loop comes from its start and from the step that makes the next one
        "origins": ["${steps.baseline.outputs.score.model}", "${steps.keep.outputs.best.model}"],
        "nobody": None,
    }


def test_the_kit_connects_what_the_file_cannot():
    steps = steps_of(compiled(workflow()))
    assert steps["rounds.find"].inputs["held_out"] == "${steps.test_set.outputs.data}"
    assert steps["rounds.keep"].settings == {"strict": True}


def test_the_compiled_file_has_no_empty_fields():
    document = compiled(workflow()).document
    empty = [
        (step["id"], name)
        for step in document["steps"]
        for name, value in step.items()
        if value in ({}, [], None) and name != "needs"
    ]
    assert empty == []


# ---- the approved plan


def test_a_file_may_repeat_an_approved_value_and_leave_a_setting_out():
    document = workflow()
    inner(document, "train")["with"] = {"epochs": 1}
    inner(document, "find")["with"] = {"method": "${plan.methods.find}", "width": 25, "max_rows": None}
    steps = steps_of(compiled(document))
    assert steps["rounds.train"].settings == {"epochs": 1}
    assert steps["rounds.find"].settings == {"method": "near", "width": 25}
    del inner(document, "train")["with"]
    assert steps_of(compiled(document))["rounds.train"].settings == {"epochs": 1}


def test_a_value_that_the_plan_leaves_empty_is_left_out():
    values = plan_values(epochs=None, patience=None)
    steps = steps_of(compiled(workflow(), values=values))
    assert steps["rounds.train"].settings == {}
    assert steps["rounds.keep"].stop_if[0]["in_a_row"] is None  # the rule is off


def test_the_settings_that_the_user_approved_for_one_step_are_used():
    document = workflow()
    del inner(document, "train")["with"]
    steps = steps_of(compiled(document, settings={"toy-train/train": {"epochs": 7}}))
    assert steps["rounds.train"].settings == {"epochs": 7}


def test_a_value_of_the_plan_replaces_the_default_of_the_method():
    steps = steps_of(compiled(workflow(), kit=ToyKit(depth=3)))
    assert steps["rounds.find"].settings["depth"] == 3


def test_a_runtime_setting_may_be_anything():
    document = workflow()
    inner(document, "train")["with"]["runtime"] = {"loaders": 4}
    train = steps_of(compiled(document))["rounds.train"]
    assert (train.runtime, train.settings) == ({"loaders": 4}, {"epochs": 1})


def test_a_gear_reads_what_an_earlier_one_handed_on():
    document = workflow()
    loop = next(step["loop"] for step in document["steps"] if "loop" in step)
    loop["vars"]["best"]["start"] = "${gears.first.best}"
    inner(document, "train")["inputs"]["model"] = "${gears.first.best.model}"
    steps = steps_of(compiled(document, gears={"first": {"best": "toy.score"}}))
    assert steps["rounds.train"].inputs["model"] == "${gears.first.best.model}"
    # the first step and the test set are still read, so the loop waits for the same steps as before
    assert steps["rounds"].needs == ("train_set", "test_set", "compare", "target")


# ---- where the steps run


def test_steps_with_gpus_go_where_the_plan_wants_them():
    steps = steps_of(compiled(workflow(), gpus=1, gpu_type="RTX PRO 6000", worker="w1", gpu_devices=(1,)))
    assert steps["baseline"].requirements == {
        "gpu": 1,
        "network": "none",
        "secrets": [],
        "shm": "8g",
        "gpu_type": "RTX PRO 6000",
        "worker": "w1",
        "gpu_devices": [1],
    }
    assert steps["train_set"].requirements["worker"] == "w1"  # its files are near the next steps
    assert "gpu_devices" not in steps["train_set"].requirements
    assert "worker" not in steps["target"].requirements  # a fixed rule runs in the gateway


@pytest.mark.parametrize(
    ("device", "pinned"), [("L4", None), ("RTX PRO 6000", "w1")], ids=["another type", "the same type"]
)
def test_a_step_for_another_gpu_type_may_leave_the_worker_of_the_plan(device, pinned):
    document = without_loop(workflow())
    document["steps"].append({"id": "ship", "uses": "toy-ship", "inputs": {"model": "${plan.start_model}"}})
    result = compiled(document, worker="w1", gpu_type=RTX, values=plan_values(device=device))
    ship = steps_of(result)["ship"]
    assert (ship.requirements["gpu_type"], ship.requirements.get("worker")) == (device, pinned)


def test_the_user_is_told_which_steps_would_wait_for_a_gpu():
    document = without_loop(workflow())
    document["steps"].append({"id": "ship", "uses": "toy-ship", "inputs": {"model": "${plan.start_model}"}})
    offer = replace(OFFER, workers=(worker("w1", RTX),))
    assert compiled(document, offer=offer).notes == (
        "No worker with 2 GPUs is connected now, so baseline would wait for it",
        "No worker with 1 L4 GPU is connected now, so ship would wait for it",
    )
    assert compiled(document, offer=offer, worker="w2").notes[0] == (
        "The worker w2 with 2 GPUs is not connected now, so baseline would wait for it"
    )
    assert compiled(document, offer=replace(OFFER, workers=())).notes == (
        "No worker is connected now, so the steps that run on one would wait for it",
    )


def trying(*workers, **changes):
    """A file whose agent tries the model with programs on a GPU, compiled for a site with these workers."""
    document = without_loop(workflow())
    document["steps"].append({"id": "try", "uses": "toy-try", "inputs": {"model": "${plan.start_model}"}})
    offer = replace(OFFER, sandboxes=frozenset({"gateway", "gpu"}), workers=workers)
    return compiled(document, offer=offer, **changes)


def test_the_scripts_of_an_agent_run_on_the_worker_and_the_gpus_of_the_plan():
    result = trying(worker("w1", RTX, RTX), worker="w1", gpu_type=RTX, gpu_devices=(1,))
    step = steps_of(result)["try"]
    assert step.task["image"] == "site/gpu-tools@sha256:2"  # as its container is started
    assert step.requirements == {
        "gpu": 1,
        "sandbox": "gpu",
        "network": "none",
        "secrets": [],
        "gpu_type": RTX,
        "worker": "w1",
        "gpu_devices": [1],
    }


def test_the_user_is_told_which_agents_would_wait_for_a_worker_with_sandboxes():
    """A worker without them counts for the other steps."""
    without = worker("w1", RTX, RTX)
    able = replace(worker("w2", RTX), sandbox_error=None)
    old = replace(worker("w3", RTX), sandbox_error="its Linux is too old for OpenShell")
    says = (
        "No connected worker with 1 GPU can run the scripts of agents (w1: it was set up without sandboxes"
        " for the scripts of agents{more}), so try would wait for one. Leave the step out if the file works"
        " without it"
    )
    assert trying(without).notes == (says.format(more=""),)
    assert trying(without, old).notes == (says.format(more="; w3: its Linux is too old for OpenShell"),)
    assert trying(without, old, able).notes == ()
    assert trying(without, able, worker="w1").notes == (says.format(more=""),)  # the plan names this one
    assert trying(able).notes == (
        "No worker with 2 GPUs is connected now, so baseline would wait for it",  # only the other step
    )
    assert trying(worker("w4")).notes == (
        "No worker with 2 GPUs is connected now, so baseline would wait for it",
        "No worker with 1 GPU is connected now, so try would wait for it",
    )


# ---- the engine runs it


def test_the_engine_runs_a_compiled_file(tmp_path):
    document = workflow()
    loop = next(step["loop"] for step in document["steps"] if "loop" in step)
    loop["steps"] = [step for step in loop["steps"] if step["id"] != "advice"]
    del inner(document, "find")["with"]
    score = {"model": MODEL, "values": 1}
    site = Site(
        tmp_path,
        worker("w1", RTX, RTX),
        rules={
            "toy.collect": lambda call: {"rows": {"round": call.round}, "added": 5},
            "toy.check": lambda call: {"met": False},
            "toy.keep": lambda call: {
                "best": {**call.inputs["candidate"], "round": call.round},
                "better": True,
            },
        },
        train_set=ends(data="train"),
        test_set=ends(data="test"),
        compare=ends(report="no image in both"),
        baseline=ends(score=score, value=0.5),
        rounds__find=ends(rows="found"),
        rounds__train=ends(model=MODEL),
        rounds__evaluate=ends(score=score, value=0.6),
        best_on_test=ends(score=score, value=0.55),
    )
    run = site.run(compiled(document).document)
    assert (run.state, run.reason) == (RunState.ENDED, "max_rounds")
    assert run.delivered["best"] == {**score, "round": 2}
    assert site.programs.program("rounds.find#2").inputs["used"] == {"round": 1}
    assert site.programs.program("rounds.find#2").inputs["held_out"] == "test"
    assert site.engine.score(run.run_id).state is RunState.ENDED
    assert site.programs.program("best_on_test").inputs == {"model": MODEL, "data": "test"}


def test_every_card_of_the_made_up_field_is_used_here():
    steps = [step for step in steps_of(compiled(workflow())).values() if not isinstance(step, LockedLoop)]
    others = {"toy-draw", "toy-ship", "toy-try"}
    assert {step.uses.split("/")[0] for step in steps} | others == set(CARDS)
    assert PLAN.skills == frozenset(CARDS)
