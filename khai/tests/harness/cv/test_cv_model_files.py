# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What KHAI adds to a workflow file that makes small copies of a model, and what it refuses in one."""

from dataclasses import replace

import pytest
from cv_plan_support import CARDS, IMAGES, MODEL, at_most, copy_methods, copy_plan, inner, workflow_file

from khai.harness.cv.jobs import method_of

BEST = "${gears.data.best.checkpoint}"
PICKED = "${steps.pick.outputs.calibration}"
POOL = "${steps.pool.outputs.dataset}"
# The settings of the methods, as the worker programs know them
FP16 = ["keep_fp32"]
INT8 = [
    "calibration_samples", "algorithm", "percentile", "alpha", "exclude", "per_channel_weights", "seed"
]  # fmt: skip


def ladder(*without):
    """The ready file of the Model Gear, without some steps."""
    return workflow_file("model-gear", *without)


def fp16_only():
    """The file of a plan that wants no copy at INT8: nothing in it reads data for a calibration."""
    return ladder("pool")


def changed(document, id, part="inputs", **lines):
    """``document`` with some lines of one step changed; None takes a line out."""
    step = inner(document, id)
    step[part] = {name: value for name, value in {**step.get(part, {}), **lines}.items() if value is not None}
    return document


def compiled(plan, document):
    """The steps of the compiled file, by the ids of the file."""
    locked = plan.compile(document).document
    steps = [*locked["steps"], *locked["steps"][-1]["loop"]["steps"], *locked.get("final", [])]
    return {step["id"].split(".")[-1]: step for step in steps}


def card(uses, job=None, **body):
    """The site's cards with one changed: other lines of its Job, or other fields."""
    own = CARDS[uses]
    if job is not None:
        body["task"] = {**own.body["task"], "job": {**own.body["task"]["job"], **job}}
    return {"cards": {**CARDS, uses: replace(own, body={**own.body, **body})}}


# ---- the step that makes a copy ----------------------------------------------------------------------------
def test_the_program_that_makes_a_copy_is_told_how_to_open_the_model():
    """It is no program of the model, so its request says which model it is and which settings it has."""
    plan = copy_plan(gpus=2)
    job = compiled(plan, ladder())["quantize"]["task"]["job"]
    request = job["request"]
    assert (request["model"], request["pack"]) == (MODEL, plan.binding.pack)
    # the plan has two GPUs, and this step uses one of them
    assert plan.binding.config["train"]["num_gpus"] == 2
    assert (request["config"]["train"]["num_gpus"], request["config"]["train"]["gpu_ids"]) == (1, [0])
    same = {**plan.binding.config["train"], "num_gpus": 1, "gpu_ids": [0]}
    assert request["config"]["train"] == same
    assert not job.keys() & {"model", "pack", "config", "binding"}


def test_every_program_that_opens_the_model_runs_in_the_models_own_image():
    """The engines are built and measured without it, so their steps keep the image of their card."""
    own = "registry.example/ours@sha256:" + "a" * 64
    plan = copy_plan(offer={"images": {**IMAGES, "ours": own}})
    ours = replace(plan.binding, spec=replace(plan.binding.spec, image="ours"))
    steps = compiled(replace(plan, binding=ours), ladder())
    images = {id: step["task"].get("image") for id, step in steps.items() if "task" in step}
    assert {id for id, image in images.items() if image == own} == {
        "original",
        "quantize",
        "export",
        "evaluate",
        "small-on-benchmark",
        "trained-on-benchmark",
        "start-on-benchmark",
    }
    assert images["compile"] == images["measure"] == IMAGES["deploy"]


def test_a_step_can_run_each_method_that_the_plan_has():
    """Which one it runs is known only in its round: the step before says the precision."""
    step = compiled(copy_plan(), ladder())["quantize"]
    settings = step["task"]["job"]["settings"]["quantize"]
    assert {name: sorted(names) for name, names in settings.items()} == {
        "ptq_fp16": sorted(FP16),
        "ptq_int8": sorted(INT8),
    }
    assert step["check_with"]["precision"]["enum"] == ["fp16", "int8"]
    assert step["with"]["calibration_samples"] == 512  # KHAI's default, for the one that has this setting
    job = step["task"]["job"]
    assert method_of(job, "quantize", {"precision": "fp16"}) == ("ptq_fp16", FP16)
    name, own = method_of(job, "quantize", {"precision": "int8"})
    assert name == "ptq_int8" and sorted(own) == sorted(INT8)


def test_a_step_cannot_run_a_method_that_the_plan_does_not_have():
    """The plan has only INT8, so the value of another precision is refused in the round."""
    step = compiled(copy_plan("int8"), ladder())["quantize"]
    assert step["check_with"]["precision"]["enum"] == ["int8"]
    job = step["task"]["job"]
    assert list(job["settings"]["quantize"]) == ["ptq_int8"]
    with pytest.raises(ValueError, match="has the quantize method ptq_int8, not ptq_fp16"):
        method_of(job, "quantize", {"precision": "fp16"})


def test_a_value_that_the_user_gave_for_one_method_is_kept():
    chosen = copy_methods("fp16", "int8")
    chosen["quantize"][1]["params"] = {"calibration_samples": 64}
    plan = copy_plan(chosen=chosen)
    assert compiled(plan, ladder())["quantize"]["with"]["calibration_samples"] == 64
    found = plan.problems(changed(ladder(), "quantize", "with", calibration_samples=512))
    assert found == [
        "ladder.quantize: calibration_samples is 512, but the approved plan says 64. Leave the line out"
    ]


def test_a_file_can_say_the_precision_itself():
    document = changed(ladder(), "quantize", "with", precision="int8")
    document = changed(document, "quantize", calibration=POOL)
    job = compiled(copy_plan(), document)["quantize"]["task"]["job"]
    assert sorted(job["settings"]["quantize"]) == sorted(INT8)
    assert copy_plan("fp16").problems(document) == [
        "ladder.quantize: runs the quantize method ptq_int8, but the approved plan has ptq_fp16"
    ]


def test_a_card_must_say_which_values_choose_the_method():
    offer = card("model-gear/quantize", params={"precision": {"type": "string"}})
    assert copy_plan(offer=offer).problems(ladder()) == [
        "ladder.quantize: the card model-gear/quantize must list the values of precision (enum:): they say"
        " which method runs"
    ]


def test_a_step_without_a_precision_is_told_once_what_is_missing():
    document = ladder()
    del inner(document, "quantize")["with"]
    [problem] = copy_plan().problems(document)
    assert problem.startswith("ladder.quantize:") and "precision" in problem


@pytest.mark.parametrize("other", ["${plan.start_checkpoint}", "${vars.best.checkpoint}"])
def test_the_copy_is_made_of_the_best_model_of_the_plan(other):
    """The start model is not what the plan was run for, and a copy of a copy would lose twice."""
    found = copy_plan().problems(changed(ladder(), "quantize", checkpoint=other))
    assert found == [f"ladder.quantize: makes a copy of {other}, but the best model of the plan is {BEST}"]


# ---- the data of an INT8 copy ------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (
            lambda file: changed(file, "pick", calibration=None),
            f"ladder.pick: an INT8 copy needs calibration data. Add this line:  calibration: {POOL}",
        ),
        (
            lambda file: changed(file, "quantize", calibration=None),
            f"ladder.quantize: an INT8 copy needs calibration data. Add this line:  calibration: {PICKED}",
        ),
        (
            lambda file: changed(file, "quantize", calibration=POOL),
            "ladder.quantize: only an INT8 copy takes calibration data, and the step that picks the precision"
            f" knows when. Use this line:  calibration: {PICKED}",
        ),
        (
            lambda file: changed(file, "quantize", "with", precision="fp16"),
            "ladder.quantize: a copy at fp16 takes no calibration data. Leave the line calibration out",
        ),
        (
            lambda file: changed(
                changed(file, "quantize", "with", precision="int8"), "quantize", calibration=None
            ),
            f"ladder.quantize: an INT8 copy needs calibration data. Add this line:  calibration: {POOL}",
        ),
    ],
    ids=["not picked", "not handed on", "past the picker", "for fp16", "said by the file"],
)  # fmt: skip
def test_an_int8_copy_gets_data_and_an_fp16_copy_gets_none(change, problem):
    assert copy_plan().problems(change(ladder())) == [problem]


def test_a_plan_without_int8_needs_no_data():
    steps = compiled(copy_plan("fp16"), fp16_only())
    assert steps["pick"]["inputs"]["calibration"] is None
    # the line stays in the step that makes the copy: in no round is there anything to read
    assert steps["quantize"]["inputs"]["calibration"] == "${steps.pick.outputs.calibration}"
    assert copy_plan().problems(fp16_only()) == ["ladder.pick: an INT8 copy needs calibration data."]


@pytest.mark.parametrize(
    ("role", "named", "problem"),
    [
        ("proxy", "the proxy set", "ladder.pick.calibration: takes the calibration set or the mining pool"),
        ("benchmark", "the test set", "ladder.pick: the test set may not enter this step"),
    ],
)
def test_no_copy_is_calibrated_with_the_data_that_scores_it(role, named, problem):
    """Not even when another step hands it on."""
    data = f"${{steps.{role}.outputs.dataset}}"
    first, second = copy_plan().problems(changed(ladder(), "pick", calibration=data))
    assert first.startswith(problem)
    assert second.startswith("ladder.quantize.calibration: takes the calibration set")
    assert second.endswith(f"but {PICKED} is {named}")


def test_a_set_of_its_own_for_the_calibration():
    """It takes the place of the mining pool, also in the comparison of the data sets."""
    document = ladder()
    pool = inner(document, "pool")
    pool.update(inputs={"folder": "${plan.data.calibration}"}, **{"with": {"role": "calibration"}})
    plan = copy_plan(roles=("proxy", "calibration", "benchmark"))
    assert plan.problems(document) == [
        "disjoint.mining_pool: takes the mining pool, but ${steps.pool.outputs.dataset} is the calibration"
        " set",
        f"disjoint: must compare every data set of the file. Add this line:  calibration: {POOL}",
    ]
    changed(document, "disjoint", mining_pool=None, calibration=POOL)
    step = compiled(plan, document)["disjoint"]
    assert step["task"]["job"]["request"]["datasets"]["calibration"] == "${inputs.calibration}"


def test_a_copy_is_made_only_after_the_data_sets_were_compared():
    document = ladder("disjoint")
    [problem] = copy_plan().problems(document)
    assert "data-gear/data/check_disjoint" in problem


# ---- where the engine is built and measured ----------------------------------------------------------------
def test_the_engine_is_built_and_measured_on_the_gpu_that_the_model_will_run_on():
    plan = copy_plan(deployment={"device": "a100", "gpu_type": "A100", "batch": 4})
    steps = compiled(plan, ladder())
    for id in ("compile", "measure"):
        assert steps[id]["requirements"]["gpu_type"] == "A100"
        deployment = steps[id]["task"]["job"]["request"]["deployment"]
        assert deployment == {"device": "a100", "runtime": "trt", "batch": 4}
    assert steps["quantize"]["requirements"].get("gpu_type") is None


def test_a_deployment_on_this_machine_takes_any_gpu():
    plan = copy_plan(deployment={"device": "local", "gpu_type": None})
    step = compiled(plan, ladder())["compile"]
    assert step["requirements"].get("gpu_type") is None
    deployment = {"device": "local", "runtime": "trt", "batch": None}  # an empty line is left out of the Job
    assert step["task"]["job"]["request"]["deployment"] == deployment


def test_the_measurement_knows_the_limits_of_the_plan():
    plan = copy_plan(limits=(at_most("latency_ms", 5),))
    steps = compiled(plan, ladder())
    limits = [at_most("latency_ms", 5)]
    assert steps["measure"]["task"]["job"]["request"]["guards"] == limits
    assert steps["judge"]["task"]["request"]["limits"] == limits


def test_an_export_may_run_without_a_gpu():
    """The supervisor may repair a failed export with this: the graphs are the same."""
    document = changed(ladder(), "export", "with", runtime={"export.on_cpu": True})
    assert compiled(copy_plan(), document)["export"]["runtime"] == {"export.on_cpu": True}


# ---- what the file hands on --------------------------------------------------------------------------------
def test_the_copy_that_is_taken_is_handed_on():
    document = ladder()
    del document["deliver"]["best"]
    missing = (
        "deliver: a file that makes small copies of a model hands on the one that it takes."
        " Add this line:  best: ${vars.best}"
    )
    assert copy_plan().problems(document) == [missing]
    document["deliver"]["best"] = "${vars.best.evaluation}"
    assert copy_plan().problems(document) == [
        "deliver.best: takes khai.deployable, but ${vars.best.evaluation} is khai.evaluation"
    ]


def test_the_test_set_scores_the_copy_that_is_taken():
    """The score of the model that it was made from is not its own."""
    document = ladder("small-on-benchmark")
    assert copy_plan().problems(document) == [
        "final: must score the model that is handed on as best. Its checkpoint is ${vars.best.checkpoint}"
    ]
    copy_plan(roles=("proxy", "mining_pool")).compile(ladder("benchmark"))


def test_the_start_model_can_be_copied_when_nothing_was_trained():
    """The plan only scored it, and the user wants it smaller."""
    start = "${gears.data.baseline.checkpoint}"
    document = changed(ladder("trained-on-benchmark"), "quantize", checkpoint=start)
    gears = {"data": {"baseline": "khai.evaluation"}}
    plan = copy_plan(gears=gears, narrows={"copied": start})
    plan.compile(document)


def test_the_scores_of_the_other_models_can_be_left_out():
    copy_plan().compile(ladder("trained-on-benchmark", "start-on-benchmark"))
