# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whether plans can use a pipeline on a site, before anybody asks for one.

KHAI compiles the workflow file of the pipeline with made-up answers, as it will do for a plan. So whoever
writes a pipeline hears of a wrong line at once, and not from the first plan. The file has to be right with an
answer to every question, with every default, and also when the questions stay open that need no
answer. A composed pipeline has no such file: KHAI checks whether the site can run each of its step cards.
"""

import math
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from khai.core.errors import ValidationError
from khai.core.workflow.cards import FOLDER_FORMAT
from khai.core.workflow.masters import NUMBERS
from khai.core.workflow.names import READY_FILE
from khai.core.workflow.references import Reference, whole
from khai.core.workflow.values import value_problem
from khai.harness.cv.pipelines.kit import PipelineKit, allowed, grouped
from khai.harness.cv.pipelines.pipeline import Pipeline
from khai.harness.cv.pipelines.questions import (
    ALLOW_FAILED_RULE,
    AT_ONCE_RULE,
    MAX_ROUNDS_RULE,
    every_step,
)
from khai.harness.skills import SKILL_FILE
from khai.harness.workflow.compile import Offer, compile_workflow, site_problems

_TRIAL = "plan-example"  # the plan that the trial is for
_FOLDER = "/example"
_TRIED = (1, 0, "text", True, False, [], {})  # answers that fit most questions


def why_not(pipeline: Pipeline, offer: Offer) -> list[str]:
    """Why no plan can use ``pipeline`` on the site that has this ``offer``. Empty: plans can use it."""
    offer = pipeline.on(offer)
    if pipeline.problems:
        return list(pipeline.problems)
    if pipeline.is_composed:
        return list(_cannot_run(pipeline, offer))
    answers = _made_up(pipeline)
    found = _wrong_with(pipeline, offer, answers)
    open_ones = {name: None for name, rule in pipeline.asks.items() if not rule["required"]}
    for others, said in (
        (_refused_defaults(pipeline), "with the default of"),
        (open_ones, "without an answer to"),
    ):
        more = _wrong_with(pipeline, offer, {**answers, **others}) if others else []
        found += [f"{text} ({said} {', '.join(others)})" for text in more if text not in found]
    unread = [f"{SKILL_FILE}: asks.{name}: no step reads the answer" for name in pipeline.unread]
    return [*unread, *(f"{READY_FILE}: {text}" for text in found)]


def _cannot_run(pipeline: Pipeline, offer: Offer) -> Iterator[str]:
    """Why the site cannot run the step cards of a composed pipeline. Nobody knows its workflow file yet, so
    each card counts alone."""
    for uses, card in pipeline.steps.items():
        problems = site_problems(card, card.body["task"], card.body["requirements"], offer)
        yield from (f"{uses}: {text}" for text in problems)


def _wrong_with(pipeline: Pipeline, offer: Offer, answers: Mapping[str, Any]) -> list[str]:
    try:
        approved = allowed(pipeline, _TRIAL, grouped(answers))
        compile_workflow(pipeline.written_for(_TRIAL), approved, offer, PipelineKit())
    except ValidationError as error:
        return list(error.detail["problems"])
    return []


# ---- made-up answers ---------------------------------------------------------------------------------------
def _made_up(pipeline: Pipeline) -> dict[str, Any]:
    """An answer to each question, as a user could give it."""
    found: dict[str, Any] = {}
    for name, rule in pipeline.asks.items():
        if "format" not in rule:
            found[name] = _fitting(rule, list(_readers(pipeline, name)))
        elif rule["format"] == FOLDER_FORMAT:
            found[name] = _FOLDER
        else:
            stored = {"uri": "file:///example", "sha256": "0" * 64, "schema": rule["format"]}
            found[name] = {**stored, "name": "example"}
    return found


def _refused_defaults(pipeline: Pipeline) -> dict[str, Any]:
    """The default of each question whose default some step does not take. Whoever leaves such a question to
    KHAI gets no plan."""
    return {
        name: rule["default"]
        for name, rule in pipeline.asks.items()
        if "default" in rule
        and any(value_problem(rule["default"], reader) for reader in _readers(pipeline, name))
    }


def _fitting(rule: Mapping[str, Any], readers: Sequence[Mapping[str, Any]]) -> Any:
    """A value that the question allows, if possible one that all of its readers take."""
    fits = [one for one in _candidates([rule, *readers]) if value_problem(one, rule) is None]
    for value in fits:
        if all(value_problem(value, reader) is None for reader in readers):
            return value
    return fits[0] if fits else None


def _candidates(rules: Sequence[Mapping[str, Any]]) -> Iterator[Any]:
    """Values worth a try: those that the rules name, and a few that fit most of them."""
    for rule in rules:
        if rule.get("default") is not None and rule["type"] is not None:
            yield rule["default"]
        yield from rule.get("enum", ())
        if rule.get("type") in NUMBERS:
            if "min" in rule:
                yield from (rule["min"], math.ceil(rule["min"]))
            if "max" in rule:
                yield from (rule["max"], math.floor(rule["max"]))
    yield from _TRIED


def _readers(pipeline: Pipeline, question: str) -> Iterator[Mapping[str, Any]]:
    """The rules that the answer to a question has to meet wherever the pipeline reads it."""
    wanted, file = Reference("plan", tuple(question.split("."))), pipeline.file(_TRIAL)
    for _, step in every_step(file):
        card = pipeline.steps[step.uses]
        for lines, rules in ((step.settings, card.params), (step.inputs, card.inputs)):
            yield from (rules[name] for name, one in lines.items() if name in rules and whole(one) == wanted)
    for card in pipeline.steps.values():
        yield from (rule for rule in card.params.values() if whole(rule.get("default")) == wanted)
    if loop := file.loop:
        numbers = (
            (loop.max_rounds, MAX_ROUNDS_RULE),
            (loop.at_once, AT_ONCE_RULE),
            (loop.allow_failed, ALLOW_FAILED_RULE),
        )
        yield from (rule for number, rule in numbers if whole(number) == wanted)


__all__ = ["why_not"]
