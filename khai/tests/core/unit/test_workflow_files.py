# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The workflow file and its compiled form: what can be read, and the mistakes that are found."""

import copy

import pytest

from khai.core.errors import ValidationError
from khai.core.workflow.files import parse_lock, parse_workflow
from khai.core.workflow.names import StepType

FILE = {
    "apiVersion": "khai.workflow/v1",
    "kind": "Workflow",
    "metadata": {"name": "deft", "plan": "plan-1", "gear": "data", "skill": "data-gear"},
    "steps": [
        {
            "id": "proxy",
            "uses": "data-gear/data/snapshot",
            "inputs": {"folder": "${plan.data.proxy}"},
            "with": {"role": "proxy"},
        },
        {
            "id": "baseline",
            "uses": "data-gear/evaluate",
            "inputs": {"dataset": "${steps.proxy.outputs.dataset}"},
        },
        {
            "id": "rounds",
            "loop": {
                "max_rounds": "${plan.rounds}",
                "vars": {
                    "best": {
                        "start": "${steps.baseline.outputs.evaluation}",
                        "next": "${steps.keep.outputs.best}",
                    }
                },
                "steps": [
                    {"id": "gap", "uses": "data-gear/analyze", "inputs": {"evaluation": "${vars.best}"}},
                    {"id": "keep", "uses": "data-gear/keep-best/keep", "inputs": {"best": "${vars.best}"}},
                ],
            },
        },
    ],
    "final": [
        {
            "id": "score",
            "uses": "data-gear/evaluate",
            "inputs": {"checkpoint": "${vars.best.checkpoint}"},
        }
    ],
    "deliver": {"best": "${vars.best}"},
}


def mistakes(document):
    with pytest.raises(ValidationError) as refused:
        parse_workflow(document)
    assert refused.value.code == "invalid_workflow_file"
    return list(refused.value.info.details["problems"])


def test_a_file_is_read_with_its_loop_and_its_defaults():
    file = parse_workflow(FILE)
    assert [step.id for step in file.steps] == ["proxy", "baseline", "rounds"]
    assert file.steps[0].settings == {"role": "proxy"}
    assert (file.loop.max_rounds, file.loop.at_once, file.loop.allow_failed) == ("${plan.rounds}", 1, 0)
    assert [step.id for step in file.loop.steps] == ["gap", "keep"]
    assert file.final[0].id == "score" and file.deliver == {"best": "${vars.best}"}


def test_mistakes_name_the_step_and_not_its_position():
    document = copy.deepcopy(FILE)
    document["steps"][2]["loop"]["steps"][0]["use"] = document["steps"][2]["loop"]["steps"][0].pop("uses")
    document["steps"][0]["inputs"]["folder"] = "/data/proxy"
    document["steps"][2]["loop"]["max_rounds"] = "two"
    text = "\n".join(mistakes(document))
    assert 'rounds.gap: there is no field "use" here' in text
    assert 'rounds.gap: "uses" is missing' in text
    assert (
        "proxy.inputs.folder: must be one reference such as ${steps.<id>.outputs.<name>}, not /data/proxy"
    ) in text
    assert (
        "rounds.max_rounds: must be a whole number, or one reference such as ${plan.rounds}, not two"
    ) in text


def test_a_name_that_is_no_name_is_told_what_one_looks_like():
    document = copy.deepcopy(FILE)
    document["steps"][0]["id"] = "Proxy Set"
    assert any(
        "must be a short name of small letters, digits, - and _, not Proxy Set" in one
        for one in mistakes(document)
    )


def test_ids_are_unique_in_the_whole_file():
    document = copy.deepcopy(FILE)
    document["steps"][2]["loop"]["steps"][0]["id"] = "proxy"
    document["final"][0]["id"] = "keep"
    assert mistakes(document) == ["two steps have the id keep", "two steps have the id proxy"]


def test_a_file_has_one_loop_at_most():
    document = copy.deepcopy(FILE)
    second = copy.deepcopy(document["steps"][2])
    second["id"] = "more"
    for number, step in enumerate(second["loop"]["steps"]):
        step["id"] = f"other{number}"
    document["steps"].append(second)
    assert mistakes(document) == ["a file can have one loop at most"]


@pytest.mark.parametrize(
    "change, expected",
    [
        (lambda d: d.update(apiVersion="khai.workflow/v9"), "apiVersion must be khai.workflow/v1"),
        (lambda d: d.update(kind="Pipeline"), "kind: must be Workflow, not Pipeline"),
        (lambda d: d.pop("deliver"), '"deliver" is missing'),
        (lambda d: d["steps"][0]["with"].update(role="${inputs.x}"), "a workflow file cannot read inputs"),
        (lambda d: d["steps"][0]["with"].update(role="${plan.rounds+1}"), "there are no formulas"),
        (lambda d: d["steps"][0].update(uses="Deft Mine"), "proxy.uses: Deft Mine is not a valid name"),
        (lambda d: d["steps"][0].update(image="python:3"), 'proxy: there is no field "image" here'),
    ],
)
def test_a_wrong_file_says_what_to_change(change, expected):
    document = copy.deepcopy(FILE)
    change(document)
    assert any(expected in line for line in mistakes(document)), mistakes(document)


def step(name, needs=(), **fields):
    return {
        "id": name,
        "uses": "tool",
        "skill": {"version": "1.0.0", "fingerprint": "sha256:0"},
        "needs": list(needs),
        "task": {"type": "code", "function": "f"},
        "requirements": {"gpu": 0},
        "outputs": {"value": {"type": "integer"}},
        "timeout": 60,
        **fields,
    }


def lock(*steps, final=()):
    return {
        "apiVersion": "khai.workflow.lock/v1",
        "kind": "Workflow",
        "metadata": {"name": "w", "plan": "p", "gear": "data"},
        "steps": list(steps),
        "final": list(final),
        "deliver": {"value": "${steps.a.outputs.value}"},
    }


def loop(name, needs, *steps):
    return {
        "id": name,
        "needs": list(needs),
        "loop": {"max_rounds": 2, "at_once": 1, "allow_failed": 0, "vars": {}, "steps": list(steps)},
    }


def test_a_compiled_file_gives_the_engine_typed_steps():
    runtime = {"workers": 4, "dataset.train.num_workers": 2}  # a place in a model's config is a name too
    inner = step("rounds.b", ["a"], inputs={"x": "${vars.best}"}, skip_if_empty=["x"], runtime=runtime)
    workflow = parse_lock(lock(step("a"), loop("rounds", ["a"], inner), final=[step("end", ["a", "b"])]))
    b = workflow.loop.steps[0]
    assert (b.id, b.name, b.needs, b.type, b.gpus) == ("b", "rounds.b", ("a",), StepType.CODE, 0)
    assert b.skip_if_empty == ("x",) and b.runtime == runtime
    assert b.reads_round_before and not workflow.before_loop[0].reads_round_before
    assert (b.max_attempts, b.retry_on, b.on_error, b.reuse) == (1, (), None, "always")


def test_a_compiled_file_can_say_what_kind_of_values_it_hands_on():
    assert parse_lock(lock(step("a"))).delivers == {}  # a file of an earlier version
    assert parse_lock({**lock(step("a")), "delivers": {"value": "integer"}}).delivers == {"value": "integer"}


def test_a_compiled_file_needs_only_steps_before():
    with pytest.raises(ValidationError) as refused:
        parse_lock(lock(step("a", ["b"]), step("b")))
    assert "a: no step before it has the id b" in refused.value.message


def test_a_compiled_file_of_another_version_is_refused():
    with pytest.raises(ValidationError) as refused:
        parse_lock({**lock(step("a")), "apiVersion": "khai.workflow.lock/v2"})
    assert refused.value.code == "invalid_workflow_lock"
