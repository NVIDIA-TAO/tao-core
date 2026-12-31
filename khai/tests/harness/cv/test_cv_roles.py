# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which data a step may read. No workflow file and no step card can get around these rules."""

from dataclasses import replace

import pytest
from cv_plan_support import CARDS, DEFT_SKILLS, cv_plan, drop, inner, methods, workflow_file

from khai.core.workflow.cards import parse_cards

CLOSED = 'the test set may not enter this step. Only the "final:" block can score it'
# A step of a skill that KHAI does not ship: it makes a data set of another one
CLEAN = parse_cards(
    {
        "apiVersion": "khai.skill/v1",
        "name": "clean-rows",
        "version": "1.0.0",
        "description": "Take out the rows that cannot be read.",
        "task": {"type": "docker", "image": "pytorch", "command": ["clean", "${inputs.data}"]},
        "inputs": {"data": {"format": "khai.dataset.v1"}},
        "outputs": {"data": {"format": "khai.dataset.v1", "path": "data.json"}},
    },
    "clean-rows",
)[0]


def data(id):
    """The data set that a step has frozen."""
    return f"${{steps.{id}.outputs.dataset}}"


def loop():
    """The whole loop for a plan that cannot generate."""
    return workflow_file("data-gear", "generate")


def changed(id, part="inputs", **lines):
    """The loop with some lines of one step changed; None takes a line out."""
    document = loop()
    step = inner(document, id)
    step[part] = {name: value for name, value in {**step.get(part, {}), **lines}.items() if value is not None}
    return document


def without(*ids):
    """The loop without some steps."""
    document = loop()
    drop(document, *ids)
    return document


def with_line(block, name, value):
    """The loop with one more line in a block of the file."""
    document = loop()
    document[block][name] = value
    return document


def with_step(block, **step):
    """The loop with one more step at the end of a block."""
    document = loop()
    document[block].append(step)
    return document


def card(uses, request=None, **body):
    """The site's cards with one changed: other lines of its Job's request, or other fields."""
    own = CARDS[uses]
    if request is not None:
        job = {**own.body["task"]["job"], "request": request}
        body["task"] = {**own.body["task"], "job": job}
    return {**CARDS, uses: replace(own, body={**own.body, **body})}


def cleaning(given, start=None):
    """The loop with a step that cleans the data set ``given``, in front of all others or, with ``start``, in
    each round: then the loop carries the clean data from round to round (``${vars.data}``)."""
    document = loop()
    step = {"id": "clean", "uses": "clean-rows", "inputs": {"data": given}}
    if start is None:
        document["steps"].insert(3, step)
    else:
        rounds = document["steps"][-1]["loop"]
        rounds["steps"].insert(0, step)
        rounds["vars"]["data"] = {"start": start, "next": "${steps.clean.outputs.data}"}
    return document


def cleaning_plan():
    """A plan that allows the outside skill."""
    site = {"cards": {**CARDS, "clean-rows": CLEAN}, "fingerprint": lambda skill: "0" * 64}
    return cv_plan(skills=DEFT_SKILLS | {"clean-rows"}, offer=site)


# ---- the test set ------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "document, step",
    [
        (changed("baseline", dataset=data("benchmark")), "baseline"),
        (changed("evaluate", dataset=data("benchmark")), "rounds.evaluate"),
        (changed("train", validation=data("benchmark")), "rounds.train"),
        (changed("train", pool=data("benchmark")), "rounds.train"),
        (changed("mine", proxy=data("benchmark")), "rounds.mine"),
        (changed("mine", pool=data("benchmark")), "rounds.mine"),
        (changed("collect", pool=data("benchmark")), "rounds.collect"),
    ],
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_no_step_before_the_final_block_reads_the_test_set(document, step):
    assert cv_plan().problems(document) == [f"{step}: {CLOSED}"]


def test_the_test_set_cannot_come_through_a_value_that_the_loop_carries():
    document = cleaning(data("proxy"), start=data("benchmark"))
    inner(document, "evaluate")["inputs"]["dataset"] = "${vars.data}"
    assert cleaning_plan().problems(document) == [f"rounds.evaluate: {CLOSED}"]


def test_no_outside_skill_reads_the_test_set():
    assert cleaning_plan().problems(cleaning(data("benchmark"))) == [f"clean: {CLOSED}"]


def test_no_setting_names_the_folder_of_the_test_set():
    """Not even one of the approved plan, such as a vocabulary that lies beside the test images."""
    document = workflow_file()
    inside = methods(generates=True, vocab_dir="/data/benchmark/vocab")
    assert cv_plan(chosen=inside).problems(document) == [f"rounds.generate: {CLOSED}"]
    cv_plan(chosen=methods(generates=True, vocab_dir="/data/benchmark-2/vocab")).compile(document)


def test_the_test_set_and_its_scores_are_never_handed_on():
    assert cv_plan().problems(with_line("deliver", "test", data("benchmark"))) == [
        "deliver.test: the test set is never handed on. Leave the line out"
    ]
    score = "${steps.best-on-benchmark.outputs.evaluation}"
    assert cv_plan().problems(with_line("deliver", "test", score)) == [
        f"deliver.test: {score}: nothing outside final can read a score of the test set"
    ]


@pytest.mark.parametrize("score", ["baseline", "best-on-benchmark"])
def test_the_final_block_only_scores(score):
    reads = {"evaluation": f"${{steps.{score}.outputs.evaluation}}"}
    document = with_step("final", id="why", uses="data-gear/analyze", inputs=reads)
    assert cv_plan().problems(document) == ['why: only a score of the test set can be under "final:"']


def test_the_final_block_scores_no_other_data():
    assert cv_plan().problems(changed("best-on-benchmark", dataset=data("proxy"))) == [
        f"best-on-benchmark.dataset: takes the test set, but {data('proxy')} is the proxy set"
    ]


def test_a_plan_without_a_test_set_has_no_final_block():
    plan = cv_plan(roles=("proxy", "mining_pool"))
    document = without("benchmark")
    assert "final: the approved plan has no test set. Leave the whole block out" in plan.problems(document)
    del document["final"]
    plan.compile(document)


def test_a_test_set_of_the_plan_is_always_compared_with_the_other_data():
    """A workflow file cannot hide that the plan has one."""
    document = workflow_file("mining-only", "benchmark")
    assert cv_plan(rounds=None).problems(document) == [
        "steps: the approved plan has a test set, so its images must be compared with the other data sets."
        " Add a step that freezes ${plan.data.benchmark}"
    ]


def test_khai_itself_gives_the_test_set_to_the_mining():
    """So no row that looks like a test image is picked. No file can take it away or name another one."""
    compiled = cv_plan().compile(loop()).document
    assert inner(compiled, "mine")["inputs"]["held_out"] == data("benchmark")
    assert cv_plan().problems(changed("mine", held_out=data("proxy"))) == [
        'rounds.mine: KHAI itself connects the input "held_out". Leave the line out'
    ]
    document = workflow_file("data-gear", "generate", "benchmark")
    none = cv_plan(roles=("proxy", "mining_pool")).compile(document)
    assert "held_out" not in inner(none.document, "mine")["inputs"]


@pytest.mark.parametrize("heldout", [None, ["${inputs.proxy}"]])
def test_a_mining_card_must_leave_out_what_looks_like_a_test_image(heldout):
    request = {**CARDS["data-gear/mine"].body["task"]["job"]["request"], "heldout": heldout}
    request = {name: value for name, value in request.items() if value is not None}
    plan = cv_plan(offer={"cards": card("data-gear/mine", request)})
    assert plan.problems(loop()) == ["rounds.mine: the card data-gear/mine must take the test set as heldout"]


# ---- the check that no two data sets share an image --------------------------------------------------------
def test_the_check_compares_every_data_set_of_the_file():
    assert cv_plan().problems(changed("disjoint", benchmark=None)) == [
        f"disjoint: must compare every data set of the file. Add this line:  benchmark: {data('benchmark')}"
    ]
    assert cv_plan().problems(changed("disjoint", mining_pool=None)) == [
        f"disjoint: must compare every data set of the file. Add this line:  mining_pool: {data('pool')}"
    ]


def test_the_check_gets_each_data_set_under_its_own_role():
    swapped = changed("disjoint", proxy=data("pool"), mining_pool=data("proxy"))
    assert cv_plan().problems(swapped) == [
        f"disjoint.proxy: takes the proxy set, but {data('pool')} is the mining pool",
        f"disjoint.mining_pool: takes the mining pool, but {data('proxy')} is the proxy set",
    ]
    assert cv_plan().problems(changed("disjoint", benchmark=data("proxy"))) == [
        f"disjoint.benchmark: takes the test set, but {data('proxy')} is the proxy set"
    ]


def test_nothing_is_mined_or_trained_before_the_check():
    assert cv_plan().problems(without("disjoint")) == [
        "rounds.mine: a step that uses data-gear/data/check_disjoint must come before it",
        "rounds.train: a step that uses data-gear/data/check_disjoint must come before it",
    ]
    compiled = cv_plan().compile(loop()).document
    rounds = next(step for step in compiled["steps"] if step["id"] == "rounds")
    assert "disjoint" in rounds["needs"]


@pytest.mark.parametrize("uses, step", [("data-gear/mine", "mine"), ("data-gear/train/train", "train")])
def test_a_card_that_mines_or_trains_must_ask_for_the_check(uses, step):
    plan = cv_plan(offer={"cards": card(uses, after=[])})
    assert plan.problems(loop()) == [
        f"rounds.{step}: the card {uses} must name the check of the data sets in after:"
    ]


# ---- the data that a model is quantized with ---------------------------------------------------------------
def quantizing(role, after=("data-gear/data/check_disjoint",), **changes):
    """The loop with a step in front that quantizes the start model with the data of ``role``, and the plan
    for it: the card takes a checkpoint and a data set."""
    request = {
        "checkpoint": "${inputs.model.checkpoint}",
        "calibration": "${inputs.data}",
        "calibration_role": role,
    }
    formats = {"model": "khai.evaluation", "data": "khai.dataset.v1"}
    inputs = {name: {"format": form, "required": True} for name, form in formats.items()}
    cards = card("model-gear/quantize", request, inputs=inputs, after=list(after))
    document = loop()
    given = {"model": "${steps.baseline.outputs.evaluation}", "data": data(role)}
    document["steps"].insert(-1, {"id": "smaller", "uses": "model-gear/quantize", "inputs": given})
    chosen = methods(quantize={"name": "ptq", "params": {}})
    return document, cv_plan(chosen=chosen, offer={"cards": cards}, **changes)


def test_a_model_is_quantized_with_the_pool_and_opened_with_its_own_settings():
    """The program is none of the model, so its request says which model it is and how to open it."""
    document, plan = quantizing("pool", gpus=2)
    step = inner(plan.compile(document).document, "smaller")
    request = step["task"]["job"]["request"]
    assert (request["model"], request["pack"]) == (plan.binding.model, plan.binding.pack)
    # the plan has two GPUs, and this step uses one of them
    assert request["config"]["train"] == {**plan.binding.config["train"], "num_gpus": 1, "gpu_ids": [0]}
    assert "disjoint" in step["needs"]


@pytest.mark.parametrize(
    ("role", "problem"),
    [
        (
            "proxy",
            "smaller.data: takes the calibration set or the mining pool or the training set, but"
            f" {data('proxy')} is the proxy set",
        ),
        ("benchmark", f"smaller: {CLOSED}"),
    ],
)
def test_no_model_is_quantized_with_the_data_that_scores_it(role, problem):
    document, plan = quantizing(role)
    assert plan.problems(document) == [problem]


def test_a_model_is_quantized_only_after_the_data_sets_were_compared():
    document, plan = quantizing("pool", after=())
    assert plan.problems(document) == [
        "smaller: the card model-gear/quantize must name the check of the data sets in after:"
    ]


# A step of a skill that KHAI does not ship: it makes input tensors of a data set
TENSORS = {
    "apiVersion": "khai.skill/v1",
    "name": "make-samples",
    "version": "1.0.0",
    "description": "Write the images of a data set as input tensors.",
    "task": {"type": "docker", "image": "pytorch", "command": ["samples", "${inputs.data}"]},
    "inputs": {"data": {"format": "khai.dataset.v1", "required": False}},
    "outputs": {"samples": {"type": "array", "path": "samples.json"}},
}
CHECK = "data-gear/data/check_disjoint"


def graphs(given=None, after=(CHECK,)):
    """The loop with KHAI's own card for the graphs of a model in front, and the plan for it. ``given``:
    the lines of the step that makes its samples; None: it gets none, as for FP16."""
    document = loop()
    steps = [
        {
            "id": "export",
            "uses": "model-gear/export",
            "inputs": {"checkpoint": "${plan.start_checkpoint}"},
        },
        {
            "id": "smaller",
            "uses": "model-gear/quantize",
            "inputs": {"graphs": "${steps.export.outputs.graphs}"},
        },
    ]
    if given is not None:
        steps.insert(0, {"id": "samples", "uses": "make-samples", "inputs": given})
        steps[-1]["inputs"]["samples"] = "${steps.samples.outputs.samples}"
    document["steps"][-1:-1] = steps
    [own] = parse_cards({**TENSORS, "after": list(after)}, "make-samples")
    site = {"cards": {**CARDS, "make-samples": own}, "fingerprint": lambda skill: "0" * 64}
    chosen = methods(quantize={"name": "ptq", "params": {}})
    return document, cv_plan(chosen=chosen, skills=DEFT_SKILLS | {"make-samples"}, offer=site)


def test_graphs_that_are_quantized_without_data_need_no_check():
    document, plan = graphs()
    assert "disjoint" not in inner(plan.compile(document).document, "smaller")["needs"]


def test_graphs_are_calibrated_with_samples_of_the_pool_after_the_check():
    document, plan = graphs({"data": data("pool")})
    compiled = plan.compile(document).document
    assert "samples" in inner(compiled, "smaller")["needs"]
    assert "disjoint" in inner(compiled, "samples")["needs"]


@pytest.mark.parametrize(
    ("given", "after", "problem"),
    [
        (
            {"data": data("proxy")},
            (CHECK,),
            "smaller.samples: takes the calibration set or the mining pool or the training set, but"
            " ${steps.samples.outputs.samples} is the proxy set",
        ),
        ({"data": data("benchmark")}, (CHECK,), f"samples: {CLOSED}"),
        (
            {"data": data("pool")},
            (),
            "smaller: the card make-samples must name the check of the data sets in after:",
        ),
    ],
    ids=["of the proxy set", "of the test set", "before the check"],
)
def test_samples_of_the_wrong_data_or_before_the_check_are_refused(given, after, problem):
    document, plan = graphs(given, after)
    assert problem in plan.problems(document)


# ---- the other data sets -----------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "id, input, given, takes, gets",
    [
        ("evaluate", "dataset", "pool", "the proxy set", "the mining pool"),
        ("mine", "pool", "proxy", "the mining pool", "the proxy set"),
        ("mine", "proxy", "pool", "the proxy set", "the mining pool"),
        ("train", "validation", "pool", "the proxy set", "the mining pool"),
        ("train", "pool", "proxy", "the mining pool", "the proxy set"),
        ("collect", "pool", "proxy", "the mining pool", "the proxy set"),
    ],
)
def test_each_step_reads_the_data_that_it_is_made_for(id, input, given, takes, gets):
    """Nothing trains on the rows that models are compared on, and nothing is compared on training rows."""
    assert cv_plan().problems(changed(id, **{input: data(given)})) == [
        f"rounds.{id}.{input}: takes {takes}, but {data(given)} is {gets}"
    ]


def test_a_training_set_of_the_user_is_no_mining_pool():
    plan = cv_plan(roles=("proxy", "training", "benchmark"), rounds=None)
    document = workflow_file("train-only")
    inner(document, "train")["inputs"]["training"] = data("proxy")
    assert plan.problems(document) == [
        f"train.training: takes the training set, but {data('proxy')} is the proxy set"
    ]


def test_data_keeps_its_role_when_a_step_changes_it():
    """The rows of a cleaned mining pool are still rows of the mining pool."""
    document = cleaning(data("pool"))
    for id in ("mine", "collect", "train"):
        inner(document, id)["inputs"]["pool"] = "${steps.clean.outputs.data}"
    cleaning_plan().compile(document)
    inner(document, "evaluate")["inputs"]["dataset"] = "${steps.clean.outputs.data}"
    assert cleaning_plan().problems(document) == [
        "rounds.evaluate.dataset: takes the proxy set, but ${steps.clean.outputs.data} is the mining pool"
    ]


def test_every_role_has_a_name_in_the_messages():
    plan = cv_plan(roles=("proxy", "mining_pool", "benchmark", "calibration"))
    document = changed("evaluate", dataset=data("few"))
    few = {"folder": "${plan.data.calibration}"}
    document["steps"].insert(0, {"id": "few", "uses": "data-gear/data/snapshot", "inputs": few})
    found = plan.problems(document)
    wanted = f"rounds.evaluate.dataset: takes the proxy set, but {data('few')} is the calibration set"
    assert wanted in found


# ---- the steps that freeze a folder ------------------------------------------------------------------------
def test_a_folder_is_frozen_under_its_own_role():
    assert cv_plan().problems(changed("pool", "with", role="proxy")) == [
        "pool: role is proxy, but ${plan.data.mining_pool} is the mining pool. Use role: mining_pool"
    ]


def test_a_folder_is_frozen_once():
    """Two snapshots of one folder could differ, when a file in it changes between them."""
    again = {"id": "again", "uses": "data-gear/data/snapshot", "inputs": {"folder": "${plan.data.proxy}"}}
    document = loop()
    document["steps"].insert(1, {**again, "with": {"role": "proxy"}})
    assert cv_plan().problems(document) == [
        f"again: proxy freezes ${{plan.data.proxy}} already. Read {data('proxy')}"
    ]


def test_only_folders_of_the_plan_are_frozen():
    plan = cv_plan(values={"vocabulary": "/data/vocab"})
    plan = replace(
        plan, approved=replace(plan.approved, kinds={**plan.approved.kinds, "vocabulary": "folder"})
    )
    assert plan.problems(changed("pool", folder="${plan.vocabulary}")) == [
        "pool: freezes a folder of the approved plan, and nothing else:"
        " ${plan.data.proxy}, ${plan.data.mining_pool}, ${plan.data.benchmark}"
    ]


def test_one_wrong_folder_gives_one_problem():
    """The steps that read its data say nothing: their lines are right."""
    assert cv_plan().problems(changed("proxy", folder="${plan.start_checkpoint}")) == [
        "proxy.folder: takes folder, but ${plan.start_checkpoint} is model-checkpoint"
    ]
