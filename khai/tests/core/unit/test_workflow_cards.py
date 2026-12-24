# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Step cards (``skill.yaml``): their form, their defaults and the mistakes that are found."""

import copy

import pytest

from khai.core.errors import ValidationError
from khai.core.workflow.cards import parse_cards, seconds, value_kind
from khai.core.workflow.names import StepType

MINE = {
    "apiVersion": "khai.skill/v1",
    "name": "deft-mine",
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
    "after": ["deft-data/check_disjoint"],
    "inputs": {"pool": {"format": "khai.dataset.v1"}, "used": {"format": "khai.rows", "required": "in_loop"}},
    "params": {"method": {"type": "string", "default": "${plan.methods.mining}"}},
    "params_from": "mining",
    "outputs": {"selection": {"format": "khai.selection", "from": "result"}},
    "stop_if": [{"value": "${outputs.selection.count}", "equals": 0, "reason": "no_data_left"}],
    "timeout": "2h",
    "retry": {"max_attempts": 2, "on": ["worker_lost", "image_pull_failed"]},
}


def changed(**fields):
    card = copy.deepcopy(MINE)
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


def mistakes(document, name="deft-mine"):
    with pytest.raises(ValidationError) as refused:
        parse_cards(document, name)
    assert refused.value.code == "invalid_step_card"
    return list(refused.value.info.details["problems"])


def test_a_card_with_one_step_is_named_after_its_skill():
    (card,) = parse_cards(MINE, "deft-mine")
    assert (card.uses, card.skill, card.version, card.type) == (
        "deft-mine",
        "deft-mine",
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
        "name": "deft-keep-best",
        "steps": {"check": step, "keep": {**step, "description": "Keep the better one."}},
    }
    check, keep = parse_cards(document, "deft-keep-best")
    assert (check.uses, keep.uses) == ("deft-keep-best/check", "deft-keep-best/keep")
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
        (changed(name="other"), "name must be the skill's folder name, deft-mine"),
        (changed(task__command=["run"]), "task: a docker step has either a command or a job"),
        (changed(task__job=None), "task: a docker step has either a command or a job"),
        (changed(task__type="ssh"), "task.type: must be one of docker, code, agent, not ssh"),
        (changed(task__job__operationn="x"), 'there is no field "operationn" here'),
        (changed(outputs__selection={"format": "a"}), "a job's output says where it is in the result"),
        (changed(outputs__selection={"format": "a", "from": "other.x"}), "from: must start with result"),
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
    (card,) = parse_cards(changed(params__epochs=epochs), "deft-mine")
    assert card.params["epochs"] == epochs


def test_a_setting_can_be_left_to_khai():
    (card,) = parse_cards(changed(params__generate={"type": "boolean", "added_by": "khai"}), "deft-mine")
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
    assert parse_cards(card, "deft-mine")[0].outputs["poses"]["path"] == "poses.json"
    card["outputs"]["poses"]["path"] = "../poses.json"
    assert any("must stay inside the step's output folder" in line for line in mistakes(card))


def test_the_settings_of_a_method_are_left_to_the_site():
    """``${with.top_k}`` is a setting of the mining method, which only the site's defaults know."""
    parse_cards(MINE, "deft-mine")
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
