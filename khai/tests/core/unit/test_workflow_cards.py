# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Step cards (``skill.yaml``): their form, their defaults and the mistakes that are found."""

import copy

import pytest

from khai.core.errors import ValidationError
from khai.core.workflow.cards import SANDBOX_SECONDS, parse_cards, seconds, value_kind
from khai.core.workflow.names import StepType

MINE = {
    "apiVersion": "khai.skill/v1",
    "name": "mine",
    "version": "1.0.0",
    "description": "Pick pool rows.",
    "task": {
        "type": "docker",
        "image": "pytorch",
        "job": {
            "operation": "mine",
            "component": "mine.${plan.model}",
            "method": {"mining": "${with.method}"},
            "request": {"pool": "${inputs.pool}", "exclude": ["${inputs.used.ids}"], "top": "${with.top_k}"},
        },
    },
    "requirements": {"gpu": "plan", "shm": "8g"},
    "after": ["data-gear/data/check_disjoint"],
    "inputs": {"pool": {"format": "khai.dataset.v1"}, "used": {"format": "khai.rows", "required": "in_loop"}},
    "params": {"method": {"type": "string", "default": "${plan.methods.mining}"}},
    "params_from": "mining",
    "outputs": {"selection": {"format": "khai.selection", "from": "result"}},
    "stop_if": [{"value": "${outputs.selection.count}", "equals": 0, "reason": "no_data_left"}],
    "timeout": "2h",
    "retry": {"max_attempts": 2, "on": ["worker_lost", "image_pull_failed"]},
}
REVIEW = {
    "apiVersion": "khai.skill/v1",
    "name": "review",
    "version": "1.0.0",
    "description": "Look at the rows, and choose how many to mine.",
    "task": {"type": "agent", "tools": ["read_input", "exec_python", "write_output", "submit_result"]},
    "requirements": {"sandbox": "gateway"},
    "inputs": {"gaps": {"format": "khai.gap-analysis"}},
    "outputs": {
        "max_samples": {"type": "integer", "min": 500, "required": False},
        "note": {"type": "string"},
        "rows": {"format": "khai.rows"},
    },
}
ON_GPU = {
    **REVIEW,
    "task": {**REVIEW["task"], "image": "gpu_tools"},
    "requirements": {"sandbox": "gpu", "gpu": 1, "gpu_type": "RTX", "memory": "8g", "cpus": 4},
}


def changed(card=MINE, /, **fields):
    card = copy.deepcopy(card)
    for path, value in fields.items():
        *way, last = path.split("__")
        target = card
        for name in way:
            target = target[name]
        if value is None:
            del target[last]
        else:
            target[last] = value
    return card


def mistakes(document, name="data-gear/mine"):
    with pytest.raises(ValidationError) as refused:
        parse_cards(document, name)
    assert refused.value.code == "invalid_step_card"
    return list(refused.value.info.details["problems"])


def test_a_card_with_one_step_is_named_after_its_skill():
    (card,) = parse_cards(MINE, "data-gear/mine")
    assert (card.uses, card.skill, card.version, card.type) == (
        "data-gear/mine",
        "data-gear/mine",
        "1.0.0",
        StepType.DOCKER,
    )
    assert card.body["timeout"] == 7200
    assert card.body["requirements"] == {"gpu": "plan", "shm": "8g", "network": "none", "secrets": []}
    assert card.inputs["pool"]["required"] is True and card.inputs["used"]["required"] == "in_loop"
    assert card.outputs["selection"]["required"] is True
    assert value_kind(card.inputs["pool"]) == "khai.dataset.v1"


def test_a_card_with_several_steps_names_each_one():
    step = {
        "task": {"type": "code", "function": "deft.keep"},
        "outputs": {"best": {"format": "khai.evaluation"}},
    }
    document = {
        **{name: MINE[name] for name in ("apiVersion", "version", "description")},
        "name": "keep-best",
        "steps": {"check": step, "keep": {**step, "description": "Keep the better one."}},
    }
    check, keep = parse_cards(document, "data-gear/keep-best")
    assert (check.uses, keep.uses) == ("data-gear/keep-best/check", "data-gear/keep-best/keep")
    assert (check.description, keep.description) == ("Pick pool rows.", "Keep the better one.")
    assert check.body["timeout"] == 600 and check.body["retry"] == {"max_attempts": 1, "on": []}


def test_all_mistakes_are_listed_at_once():
    found = mistakes(changed(version="1", timeout="2 hours", task__imagee="x", owner="me"))
    text = "\n".join(found)
    assert 'there is no field "owner" here' in text
    assert "version: 1 is not a valid name or value here" in text
    assert "timeout: must be a duration such as 90s, 30m or 2h, not 2 hours" in text


@pytest.mark.parametrize(
    "card, expected",
    [
        (changed(apiVersion="khai.skill/v2"), "apiVersion must be khai.skill/v1"),
        (changed(name="other"), "name must be the skill's folder name, mine"),
        (changed(task__command=["run"]), "task: a docker step has either a command or a job"),
        (changed(task__job=None), "task: a docker step has either a command or a job"),
        (changed(task__type="ssh"), "task.type: must be one of docker, code, agent, not ssh"),
        (
            changed(task__image="registry.example/tools:1"),
            "task.image: must be the name of an image of the site, such as pytorch",
        ),
        (changed(task__job__operationn="x"), 'there is no field "operationn" here'),
        (changed(outputs__selection={"format": "a"}), "a job's output says where it is in the result"),
        (changed(outputs__selection={"format": "a", "from": "other.x"}), "from: must start with result"),
        (changed(outputs__selection={"format": "folder", "from": "result.x"}), "an output is one file. Pack"),
        (
            changed(requirements={"gpu": 1, "gpu_type": "${with.width}"}),
            "requirements: ${with.width} is no value of the plan",
        ),
        (changed(outputs__selection={"from": "result"}), "must have either a format or a type"),
        (changed(inputs__extra={"format": "a"}), "inputs.extra: the task never reads this input"),
        (
            changed(task__job__request__more="${inputs.nothing}"),
            "${inputs.nothing}: the card lists no such input",
        ),
        (changed(task__job__request__more="${steps.a.outputs.b}"), "a step card cannot read steps"),
        (changed(task__job__request__more="${plan.rounds * 2}"), "there are no formulas"),
        (changed(task__job__request__more="${outputs.selection}"), "only stop_if can read an output"),
        (changed(retry__on=["bad_luck"]), "must be one of worker_lost"),
        (changed(on_error={"use": {"other": 1}}), "on_error.use.other: the step has no such output"),
        (changed(requirements__gpu=-1), "requirements.gpu: must be a number of GPUs, or plan"),
        (
            changed(requirements={"network": ["vision_model"], "secrets": ["image_checker"]}),
            "the step gets the key of image_checker, so its network must list image_checker",
        ),
        (
            changed(params__width={"type": "integer", "default": 25, "required": False}),
            "params.width: a setting with a default is never empty, so drop required",
        ),
        (
            changed(params__runtime={"type": "object"}),
            "params.runtime: a setting cannot have the name runtime",
        ),
        ("text", "the file must be a mapping"),
    ],
)
def test_a_wrong_card_says_what_to_change(card, expected):
    assert any(expected in line for line in mistakes(card)), mistakes(card)


def test_a_setting_that_takes_a_value_of_the_plan_may_be_empty():
    epochs = {"type": "integer", "default": "${plan.epochs}", "required": False}
    (card,) = parse_cards(changed(params__epochs=epochs), "data-gear/mine")
    assert card.params["epochs"] == epochs


def test_a_setting_can_be_left_to_khai():
    (card,) = parse_cards(changed(params__generate={"type": "boolean", "added_by": "khai"}), "data-gear/mine")
    assert card.params["generate"]["added_by"] == "khai"
    assert any(
        "params.generate.added_by: must be khai" in line
        for line in mistakes(changed(params__generate={"type": "boolean", "added_by": "me"}))
    )


def test_a_command_names_the_files_its_outputs_are_in():
    card = changed(
        task={
            "type": "docker",
            "image": "pose",
            "command": ["python", "${skill.dir}/run.py", "${inputs.pool}", "${inputs.used}"],
        },
        outputs={"poses": {"format": "poses", "path": "poses.json"}},
        stop_if=None,
        params_from=None,
    )
    assert parse_cards(card, "data-gear/mine")[0].outputs["poses"]["path"] == "poses.json"
    card["outputs"]["poses"]["path"] = "../poses.json"
    assert any("must stay inside the step's output folder" in line for line in mistakes(card))


def test_an_agent_has_limits_that_the_card_can_change():
    (card,) = parse_cards(REVIEW, "data-gear/review")
    assert card.type is StepType.AGENT
    assert card.body["task"]["limits"] == {"model_turns": 12, "tool_calls": 32, "seconds": 600}
    # making the sandbox takes time as well, which is not the agent's
    assert card.body["timeout"] == 600 + SANDBOX_SECONDS

    limits = {"model_turns": 4, "seconds": 90}
    only_reads = changed(
        REVIEW,
        task={"type": "agent", "tools": ["read_input", "submit_result"], "limits": limits},
        requirements=None,
        outputs__rows=None,
    )
    (card,) = parse_cards(only_reads, "data-gear/review")
    assert card.body["task"]["limits"] == {"model_turns": 4, "tool_calls": 32, "seconds": 90}
    assert card.body["timeout"] == 90
    assert parse_cards(ON_GPU, "data-gear/review")[0].body["requirements"]["gpu"] == 1


@pytest.mark.parametrize(
    "card, expected",
    [
        (
            changed(REVIEW, task__tools=["submit_result", "plan_answer"]),
            "task.tools.1: must be one of read_input, exec_python, exec_bash, write_output, submit_result,"
            " not plan_answer",
        ),
        (
            changed(REVIEW, task__tools=["exec_python", "write_output"]),
            "task.tools: an agent answers with submit_result, so the list needs it",
        ),
        (
            changed(REVIEW, requirements=None),
            "requirements.sandbox: exec_python runs scripts in a sandbox, so say which one: gateway or gpu",
        ),
        (
            changed(REVIEW, task__tools=["write_output", "submit_result"]),
            "requirements.sandbox: only exec_python and exec_bash need a sandbox. Leave the line out",
        ),
        (
            changed(REVIEW, requirements__gpu=1),
            "requirements.gpu: a step with sandbox: gateway cannot have it",
        ),
        (
            changed(REVIEW, requirements__memory="8g"),
            "requirements.memory: a step with sandbox: gateway cannot have it",
        ),
        (
            changed(REVIEW, requirements__network=["vision_model"]),
            "requirements.network: an agent step has no network",
        ),
        (
            changed(REVIEW, task__image="python"),
            "task.image: the sandbox of the gateway has the site's image. Leave the line out",
        ),
        (changed(ON_GPU, requirements__gpu=None), "requirements.gpu: sandbox: gpu needs at least one GPU"),
        (
            changed(ON_GPU, requirements__shm="8g"),
            "requirements.shm: a step with sandbox: gpu cannot have it",
        ),
        (changed(ON_GPU, task__image=None), "task.image: sandbox: gpu needs the image of the sandbox"),
        (
            changed(ON_GPU, task__image="GPU-tools"),
            "task.image: must be the name of an image of the site, such as pytorch",
        ),
        (
            changed(REVIEW, task__tools=["exec_python", "submit_result"]),
            "outputs.rows: an agent saves an output with a format with write_output, so its tools must list"
            " it",
        ),
        (
            changed(REVIEW, outputs__rows=None),
            "task.tools: write_output saves outputs with a format, and the card has none",
        ),
        (changed(REVIEW, inputs=None), "task.tools: read_input reads the inputs, and the card has none"),
        (
            changed(REVIEW, timeout="20m"),
            "timeout: the time limit of an agent is under task.limits, as seconds",
        ),
        (changed(REVIEW, outputs__note={"type": "string", "from": "result"}), "only a docker step has from:"),
        (changed(requirements__sandbox="gateway"), "requirements.sandbox: only an agent step has a sandbox"),
    ],
)
def test_a_wrong_agent_card_says_what_to_change(card, expected):
    found = mistakes(card, card["name"])
    assert any(expected in line for line in found), found


def test_a_fallback_has_every_output_that_the_step_must_give():
    use = {"max_samples": None, "rows": None}
    found = mistakes(changed(REVIEW, on_error={"use": use}), "data-gear/review")
    assert found == [
        "on_error.use: the step must always give note, so it needs a value here",
        "on_error.use: the step must always give rows, so it needs a value here",
    ]
    optional = changed(REVIEW, outputs__rows__required=False, on_error={"use": {"note": "No review."}})
    assert parse_cards(optional, "data-gear/review")[0].body["on_error"] == {"use": {"note": "No review."}}


def test_the_settings_of_a_method_are_left_to_the_site():
    """``${with.top_k}`` is a setting of the mining method, which only the site's defaults know."""
    parse_cards(MINE, "data-gear/mine")
    assert any(
        "${with.top_k}: the card lists no such setting" in line
        for line in mistakes(changed(params_from=None))
    )


@pytest.mark.parametrize(
    "text, expected", [("90s", 90), ("30m", 1800), ("2h", 7200), ("1d", 86400), (45, 45)]
)
def test_a_duration_is_read_in_seconds(text, expected):
    assert seconds(text) == expected


@pytest.mark.parametrize("text", ["2", "h", "-1h", "1.5h", 0, None, True])
def test_a_wrong_duration_is_refused(text):
    with pytest.raises(ValidationError):
        seconds(text)
