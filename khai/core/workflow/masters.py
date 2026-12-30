# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Master skills: a skill that puts the steps of other skills together, such as ``data-gear``.

Its ``SKILL.md`` tells the agents what the work is for, what to ask the user and which steps there are, and
``workflow.yaml`` beside it is the ready workflow file. What KHAI's code needs to know is in the front matter
of ``SKILL.md``, which this module reads:

    name: pose-finetune
    description: Fine-tune FoundationPose and score it.
    images:                              # by the short name that the step cards use
      pose: ghcr.io/example/pose:v1.2
    models: {foundationpose: pose}       # which of these images has a model of the site
    asks:                                # what the user is asked, as far as no step card says it
      rounds: {type: integer, min: 1, max: 5, default: 2}
      data: {split: {type: string, default: train_pbr}}
    steps: [pose-train, pose-score]      # only without a workflow.yaml
    gear: pose                           # it is a gear of a plan, with this name
    code: gear.py                        # what KHAI has to know of the gear, as Python code

Without ``gear`` it is a pipeline: a plan of its own, with one gear that has the name of the skill. With
``gear``, a plan can have it next to other gears. ``code`` names a file with a class ``Gear``
(``khai.harness.cv.plan.gear``); without it the gear follows the general rules of that module.

A question is one word, or a rule with a ``type:`` or a ``format:``. A type is a plain value, such as
``integer``. The format ``folder`` is a folder, and any other format is one file. The workflow file reads an
answer as ``${plan.epochs}`` or ``${plan.data.split}``. Most questions need no line here: a step card says
already what its input or setting takes.

Without a ``workflow.yaml`` the plan supervisor writes the workflow file for each plan, from the step cards
under ``steps`` and from no other. It can then ask for ``rounds``, a whole number: the file may have a loop
with that many rounds. Without that question it may have none.
"""

import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

from khai.core.workflow.cards import VALUE_TYPES
from khai.core.workflow.names import CARD_NAME, IMAGE_NAME, STEP_NAME, VALUE_NAME
from khai.core.workflow.problems import closed, problems, refuse
from khai.core.workflow.values import value_problem

INVALID_MASTER = "invalid_master_skill"
NUMBERS = ("integer", "number")
ROUNDS = "rounds"  # the question for the rounds of a workflow file that the plan supervisor writes
# ``ghcr.io/nvidia-tao/tao-pytorch:v1.0``, or with ``@sha256:`` and a digest: a tag alone can change
_PART = r"[a-z0-9]+(?:(?:\.|_|__|-+)[a-z0-9]+)*"
_TAG, _DIGEST = r":[A-Za-z0-9_][A-Za-z0-9._-]{0,127}", r"@sha256:[0-9a-f]{64}"
IMAGE_URL = rf"(?:[A-Za-z0-9.-]+(?::[0-9]+)?/)?{_PART}(?:/{_PART})*(?:{_TAG}(?:{_DIGEST})?|{_DIGEST})"
_RULE = closed(
    {
        "type": {"enum": list(VALUE_TYPES)},
        "format": {"type": "string", "minLength": 1},
        "enum": {"type": "array", "minItems": 1},
        "min": {"type": "number"},
        "max": {"type": "number"},
        "default": {},
        "required": {"type": "boolean"},
        "description": {"type": "string"},
    }
)
_IMAGES = {
    "type": "object",
    "propertyNames": {"pattern": f"^{IMAGE_NAME}$"},
    "additionalProperties": {
        "type": "string",
        "pattern": rf"^{IMAGE_URL}\Z",
        "description": "must be the full address of an image with its tag or digest, such as"
        " ghcr.io/nvidia-tao/tao-pytorch:v1.0",
    },
}
_FIELDS = {
    "images": _IMAGES,
    "models": {
        "type": "object",
        "additionalProperties": {"type": "string", "pattern": f"^{IMAGE_NAME}$"},
    },
    "asks": {"type": "object", "minProperties": 1},
    "steps": {
        "type": "array",
        "items": {"type": "string", "pattern": f"^{CARD_NAME}$"},
        "minItems": 1,
        "uniqueItems": True,
    },
    "gear": {
        "type": "string",
        "pattern": f"^(?!.*-[0-9]+$){STEP_NAME}$",
        "description": "must be the name of a gear in a plan: lowercase letters, digits, - and _, and no"
        " number at the end",
    },
    "code": {
        "type": "string",
        "pattern": r"^(?:[A-Za-z_]\w*/)*[A-Za-z_]\w*\.py$",
        "description": "must be a Python file in the folder of the skill, such as gear.py",
    },
}
_MASTER = closed({"name": {}, "description": {}, **_FIELDS})


@dataclass(frozen=True)
class MasterSkill:
    """What the front matter of a master skill says. ``images``: the address of each image by its short name.
    ``models``: the short name of the image that has a model, by the id of the model. ``asks``: the rule of
    each question by the name that a workflow file uses after ``plan.``, such as ``data.split``; it has a
    ``type`` or a ``format``, and perhaps ``required``, ``default``, ``enum``, ``min``, ``max`` and
    ``description``. ``steps``: the step cards that the plan supervisor may use, for a skill without a
    workflow file. ``gear``: its name in a plan next to other gears; None: it is a plan of its own.
    ``code``: the file with what KHAI has to know of the gear."""

    name: str
    description: str
    images: Mapping[str, str] = field(default_factory=dict)
    models: Mapping[str, str] = field(default_factory=dict)
    asks: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    steps: tuple[str, ...] = ()
    gear: str | None = None
    code: str | None = None

    @property
    def is_composed(self) -> bool:
        """Whether the plan supervisor writes its workflow file."""
        return bool(self.steps)


def is_master(meta: Mapping[str, Any], has_workflow: bool) -> bool:
    """Whether a skill with this front matter is a master skill. ``has_workflow``: a ``workflow.yaml`` is
    beside it."""
    return has_workflow or any(name in meta for name in _FIELDS)


def parse_master(meta: Mapping[str, Any], has_workflow: bool) -> MasterSkill:
    """The master skill with this front matter. ``ValidationError`` (``invalid_master_skill``) lists every
    problem at once."""
    name = str(meta.get("name"))
    refuse(
        INVALID_MASTER, f"The front matter of the skill {name} has problems:", _problems(meta, has_workflow)
    )
    return MasterSkill(
        name=name,
        description=" ".join(str(meta.get("description")).split()),
        images=dict(meta.get("images") or {}),
        models=dict(meta.get("models") or {}),
        asks={one: dict(_rule(value)) for one, value in _questions(meta.get("asks") or {})},
        steps=tuple(meta.get("steps") or ()),
        gear=meta.get("gear"),
        code=meta.get("code"),
    )


def _problems(meta: Mapping[str, Any], has_workflow: bool) -> list[str]:
    found = problems(meta, _MASTER)
    asks, steps = meta.get("asks"), meta.get("steps")
    for one, value in asks.items() if isinstance(asks, Mapping) else ():
        found += _name_problems(one, f"asks.{one}")
        if not _is_group(value):
            found += _question_problems(value, f"asks.{one}")
        elif not value:
            found.append(f"asks.{one}: must not be empty")
        else:
            for inner, question in value.items():
                found += _name_problems(inner, f"asks.{one}.{inner}")
                found += _question_problems(question, f"asks.{one}.{inner}")
    if has_workflow and steps:
        found.append("steps: workflow.yaml says which steps there are. Leave one of the two out")
    if not has_workflow and not steps and not found:
        found.append("steps: is missing. Without a workflow.yaml it says which step cards a plan may use")
    if "code" in meta and "gear" not in meta:
        found.append("code: only a gear has it. Say with gear: what its name is in a plan")
    if not found and steps and ROUNDS in (asks or {}):
        rule = asks[ROUNDS]
        if _is_group(rule) or _rule(rule).get("type") != "integer":
            found.append(f"asks.{ROUNDS}: must be an integer: it is the number of rounds of the loop")
    return found


def _is_group(value: Any) -> bool:
    """Whether a line under ``asks`` holds several questions. A mapping with any word of a rule is one
    question."""
    return isinstance(value, Mapping) and not _RULE["properties"].keys() & value.keys()


def _questions(asks: Mapping[str, Any]) -> Iterator[tuple[str, Any]]:
    """Every question with its whole name."""
    for name, value in asks.items():
        if _is_group(value):
            yield from ((f"{name}.{inner}", question) for inner, question in value.items())
        else:
            yield name, value


def _rule(value: Any) -> Mapping[str, Any]:
    """The rule of a question, which can be one word."""
    if isinstance(value, str):
        return {"type": value} if value in VALUE_TYPES else {"format": value}
    return value


def _name_problems(name: Any, where: str) -> list[str]:
    if isinstance(name, str) and re.fullmatch(VALUE_NAME, name):
        return []
    return [f"{where}: a question has a name of letters, digits, - and _, and it starts with a letter"]


def _question_problems(value: Any, where: str) -> list[str]:
    if isinstance(value, str) and value:
        return []
    if not isinstance(value, Mapping):
        return [f"{where}: must be one word, such as folder or integer, or a rule with a type or a format"]
    if _is_group(value):
        return [f"{where}: a group of questions cannot have another group in it"]
    found = problems(value, _RULE, where)
    if found:
        return found
    if ("type" in value) == ("format" in value):
        return [f"{where}: a question must have either a type or a format"]
    limits = [word for word in ("enum", "min", "max") if word in value]
    if "format" in value:
        found += [f"{where}.{word}: only a question with a type can have it" for word in limits]
    else:
        of_numbers = [word for word in limits if word != "enum" and value["type"] not in NUMBERS]
        found += [f"{where}.{word}: only a number can have it" for word in of_numbers]
        wrong = (value_problem(one, {"type": value["type"]}) for one in value.get("enum", ()))
        found += [f"{where}.enum: {problem}" for problem in wrong if problem]
    if "default" not in value:
        return found
    if not value.get("required", True):
        found.append(f"{where}: a question with a default is never empty, so drop required")
    return found if found else [f"{where}.default: {problem}" for problem in _default_problems(value)]


def _default_problems(rule: Mapping[str, Any]) -> list[str]:
    """Why the default is no answer to its own question."""
    default = rule["default"]
    if "format" in rule:
        is_path = isinstance(default, str) and default.startswith("/")
        return [] if is_path else ["must be the full path of a file or a folder of this site"]
    problem = value_problem(default, rule)
    return [problem] if problem else []


__all__ = [
    "IMAGE_URL",
    "INVALID_MASTER",
    "MasterSkill",
    "NUMBERS",
    "ROUNDS",
    "is_master",
    "parse_master",
]
