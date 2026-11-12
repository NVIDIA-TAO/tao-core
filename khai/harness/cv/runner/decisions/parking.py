# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parking a step on a decision (``errors.DecisionRequired``): what the engine saves on the step and in
its ``review_requested`` event (the contract's ``decision_requested``), and the check an answer passes
before the step runs again.

The saved request is the decision point, the question, the answer's JSON Schema, the rule's
recommendation and the evidence (``context``). The recommendation is checked against the schema when
the step parks, so the step receives a valid answer however the decision is settled.
Whoever owns the run (the CV agent's loop) settles it and gives the step its answer
(``Runner.answer_decision``); the component then runs again with the answer as
``InvocationContext.decision``.
"""

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from jsonschema import Draft202012Validator

from khai.core.validation import validate_json
from khai.harness.cv.errors import DecisionAsk, DecisionRequired


def parked(error: DecisionRequired) -> dict[str, Any]:
    """The decision request a step parks on; ``ValueError`` when its schema is not a JSON Schema or
    its recommendation is not an answer under it.
    """
    ask = error.ask
    Draft202012Validator.check_schema(ask.answer_schema)
    try:
        validate_json(ask.recommendation, ask.answer_schema)
    except ValueError as invalid:
        raise ValueError(
            f"The rule's recommendation of {ask.point} is not a valid answer: {invalid}"
        ) from None
    return {
        "point": str(ask.point),
        "question": str(error),
        "answer_schema": deepcopy(dict(ask.answer_schema)),
        "recommendation": deepcopy(dict(ask.recommendation)),
        "context": deepcopy(dict(ask.context)),
    }


def check_answer(request: Mapping[str, Any], answer: Mapping[str, Any]) -> None:
    """``ValueError`` unless ``answer`` is valid under the parked request's schema."""
    validate_json(answer, request["answer_schema"])


@dataclass(frozen=True)
class Question:
    """One decision point's question: the text and the ``DecisionAsk`` (its point, answer schema, the
    rule's recommendation and the evidence), and how a given answer is checked or clamped (``within``).
    """

    text: str
    ask: DecisionAsk
    within: Callable[[Mapping[str, Any]], Any]


def decide(request: Mapping[str, Any], context: Any, question: Question) -> Any:
    """The decision of a component's decision point: a submitted answer checked by ``within``, or
    ``DecisionRequired`` when the request asks (``request["ask"]``), else the rule's recommendation.
    """
    if context.decision is not None:
        return question.within(context.decision)
    if request.get("ask"):
        raise DecisionRequired(question.text, question.ask)
    return question.ask.recommendation


__all__ = ["Question", "check_answer", "decide", "parked"]
