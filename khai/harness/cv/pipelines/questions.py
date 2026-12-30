# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the user is asked for the work of a master skill.

Nobody has to write the questions down. The workflow file gives ``${plan.epochs}`` to a setting of a step, and
the step card says what that setting takes: so KHAI asks for ``epochs``, a whole number from 1 to 50. When the
plan supervisor writes the file, the step cards themselves name the values of the plan that they need.

The front matter of the ``SKILL.md`` (``asks``) has the rest: a question of which no step card says what it
takes, and one that is to have another rule than the step card. Its rule then counts instead of that of the
card, with the card's description when it has none.
"""

from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from khai.core.workflow.cards import FOLDER_FORMAT, StepCard
from khai.core.workflow.files import MAX_AT_ONCE, MAX_ROUNDS, FileLoop, FileStep, WorkflowFile
from khai.core.workflow.masters import INVALID_MASTER, MasterSkill
from khai.core.workflow.names import READY_FILE
from khai.core.workflow.problems import refuse
from khai.core.workflow.references import Reference, has_reference, references, whole
from khai.harness.workflow.words import listed

Rule = Mapping[str, Any]
# What the numbers of a loop have to be
MAX_ROUNDS_RULE: Rule = {"type": "integer", "min": 1, "max": MAX_ROUNDS}
AT_ONCE_RULE: Rule = {"type": "integer", "min": 1, "max": MAX_AT_ONCE}
ALLOW_FAILED_RULE: Rule = {"type": "integer", "min": 0, "max": MAX_ROUNDS}
_KIND = ("type", "format", "enum", "min", "max")  # what an answer has to be


@dataclass(frozen=True)
class Reading:
    """One place that reads a value of the plan. ``name``: the value, such as ``data.images``. ``rule``: what
    the place takes; None when the value is only a part of what is there, or nothing says what it takes."""

    name: str
    place: str
    rule: Rule | None = None


def questions_of(
    master: MasterSkill,
    file: WorkflowFile | None,
    cards: Mapping[str, StepCard],
    given: Collection[str] = (),
) -> dict[str, dict[str, Any]]:
    """The rule of each question by the name that a workflow file uses after ``plan.``. It has a ``type`` or a
    ``format``, ``required``, and perhaps ``default``, ``enum``, ``min``, ``max`` and ``description``.

    ``file``: the workflow file of the skill; None when the plan supervisor writes it. ``cards``: the step
    cards of the site. ``given``: the values of the plan that KHAI fills in itself, which are no questions.
    ``ValidationError`` (``invalid_master_skill``) lists every question whose rule cannot be told."""
    found, wrong = questions_and_problems(master, file, cards, given)
    refuse(INVALID_MASTER, f"KHAI cannot tell what to ask for {master.name}:", wrong)
    return found


def questions_and_problems(
    master: MasterSkill,
    file: WorkflowFile | None,
    cards: Mapping[str, StepCard],
    given: Collection[str] = (),
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """The same, and what is wrong in place of the error. A question whose rule cannot be told is left out."""
    asked = {name: {"required": True, **rule} for name, rule in master.asks.items()}
    places: dict[str, list[tuple[str, Rule | None]]] = {}
    for one in readings(file, used_cards(master, file, cards)):
        if not any(is_part(one.name, name) for name in given):
            places.setdefault(one.name, []).append((one.place, one.rule))
    found, wrong = dict(asked), []
    for name, where in places.items():
        rules = [(place, rule) for place, rule in where if rule is not None]
        if name in asked:
            if not asked[name].get("description") and (text := _description(rules)):
                found[name] = {**asked[name], "description": text}
        elif _is_answered(name, asked, places):
            continue
        elif not rules:
            wrong.append(
                f"{where[0][0]} reads ${{plan.{name}}}, but no step card says what that is. Write the"
                f" question under asks in the SKILL.md: {_shown_question(name)}"
            )
        elif others := _other_rule(rules):
            wrong.append(
                f"{listed(place for place, _ in others)} do not take the same for ${{plan.{name}}}. Write"
                f" under asks in the SKILL.md what the user is asked: {_shown_question(name)}"
            )
        else:
            found[name] = _question(rules)
    return found, wrong


def used_cards(
    master: MasterSkill, file: WorkflowFile | None, cards: Mapping[str, StepCard]
) -> dict[str, StepCard]:
    """The step cards that the work of a skill can use, as far as the site has them."""
    names = master.steps if file is None else dict.fromkeys(step.uses for _, step in every_step(file))
    return {uses: cards[uses] for uses in names if uses in cards}


def every_step(file: WorkflowFile) -> Iterator[tuple[str, FileStep]]:
    """Each step of a workflow file by its whole name."""
    for item in (*file.steps, *file.final):
        if isinstance(item, FileLoop):
            yield from ((f"{item.id}.{step.id}", step) for step in item.steps)
        else:
            yield item.id, item


def readings(file: WorkflowFile | None, cards: Mapping[str, StepCard]) -> Iterator[Reading]:
    """Every place that reads a value of the plan: in the workflow ``file``, and in the step ``cards`` that it
    uses."""
    for name, step in every_step(file) if file else ():
        card = cards.get(step.uses)
        for lines, word, rules in (
            (step.inputs, "", card.inputs if card else {}),
            (step.settings, "with.", card.params if card else {}),
        ):
            for key, value in lines.items():
                yield from _read(value, f"{READY_FILE}: {name}.{word}{key}", rules.get(key))
    if loop := file.loop if file else None:
        for key, value, rule in (
            ("max_rounds", loop.max_rounds, MAX_ROUNDS_RULE),
            ("at_once", loop.at_once, AT_ONCE_RULE),
            ("allow_failed", loop.allow_failed, ALLOW_FAILED_RULE),
            ("vars", loop.variables, None),
        ):
            yield from _read(value, f"{READY_FILE}: {loop.id}.{key}", rule)
    for uses, card in cards.items():
        for key, rule in card.params.items():
            yield from _read(rule.get("default"), f"the step card {uses}: params.{key}", rule)
        others = {name: value for name, value in card.body.items() if name != "params"}
        yield from _read(others, f"the step card {uses}", None)


def is_part(read: str, name: str) -> bool:
    """Whether who reads ``read`` reads ``name`` or a value in it."""
    return read == name or read.startswith(f"{name}.")


# ---- helpers -----------------------------------------------------------------------------------------------
def _read(value: Any, place: str, rule: Rule | None) -> Iterator[Reading]:
    if (one := whole(value)) is not None:
        found: list[tuple[Reference, Rule | None]] = [(one, rule)]
    else:
        found = [(one, None) for one in references(value)]
    for one, takes in found:
        if one.source == "plan":
            yield Reading(".".join(one.path), place, takes)


def _is_answered(name: str, asked: Mapping[str, Rule], places: Mapping[str, list[Any]]) -> bool:
    """Whether other questions already give the value ``name``: it is a whole group of them, or a value inside
    one of them, such as the name of a file."""
    if any(is_part(name, other) or is_part(other, name) for other in asked):
        return True
    has_rule, is_file = any(rule is not None for _, rule in places[name]), _is_file(places[name])
    others = {
        other: where
        for other, where in places.items()
        if other != name and any(rule is not None for _, rule in where)
    }
    return any(
        (is_part(other, name) and not is_file) or (is_part(name, other) and (_is_file(where) or not has_rule))
        for other, where in others.items()
    )


def _is_file(places: list[tuple[str, Rule | None]]) -> bool:
    """Whether a value is one file, which has a name and an address in it."""
    return any(rule and rule.get("format", FOLDER_FORMAT) != FOLDER_FORMAT for _, rule in places)


def _other_rule(rules: list[tuple[str, Rule]]) -> list[tuple[str, Rule]] | None:
    """The first place, and one that takes something else; None when all take the same."""
    first = rules[0]
    for one in rules[1:]:
        if _takes(one[1]) != _takes(first[1]):
            return [first, one]
    return None


def _takes(rule: Rule) -> dict[str, Any]:
    kinds = {name: rule[name] for name in _KIND if rule.get(name) is not None}
    return {**kinds, "default": _default(rule)}


def _default(rule: Rule) -> Any:
    """What a setting is when nobody says anything; None: nothing, or another value of the plan."""
    default = rule.get("default")
    return None if has_reference(default) else default


def _question(rules: list[tuple[str, Rule]]) -> dict[str, Any]:
    """The one question for places that take the same. One that needs a value makes it needed."""
    rule = rules[0][1]
    default, text = _default(rule), _description(rules)
    needed = default is not None or any(one.get("required", True) is not False for _, one in rules)
    return {
        "required": needed,
        **{name: rule[name] for name in _KIND if rule.get(name) is not None},
        **({} if default is None else {"default": default}),
        **({"description": text} if text else {}),
    }


def _description(rules: list[tuple[str, Rule]]) -> str | None:
    return next((rule["description"] for _, rule in rules if rule.get("description")), None)


def _shown_question(name: str) -> str:
    """How a question is written, for whoever has to write it."""
    group, _, inner = name.partition(".")
    line = "{type: …}, or a format"
    return f"{group}: {{{inner}: {line}}}" if inner else f"{group}: {line}"


__all__ = [
    "ALLOW_FAILED_RULE",
    "AT_ONCE_RULE",
    "MAX_ROUNDS_RULE",
    "Reading",
    "every_step",
    "is_part",
    "questions_and_problems",
    "questions_of",
    "readings",
    "used_cards",
]
