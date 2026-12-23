# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Payloads of the CV decision points (AITL guidance): what the runner asks and what an answer may say.

A decision point is a handoff the runner owns: it saves the question (its allowed actions, the coded
recommendation and the evidence), the CV Agent (model role Astra) or the user answers, and the runner
validates the answer against these models and the plan's ranges before it continues. The rule always proposes
an answer first (``recommendation``) but never applies it itself: the run's answerer (the gear's agent by
default, ``answerer: agent``; ``policy`` answers with the rule, for tests and offline runs) decides, and a
decision unanswered at its deadline stops the run with ``decision_unanswered``.

The engine has one decision point of its own, ``next_branch`` (``vocab.DecisionPoint``): the KPI &
Config checker asks it after each evaluation and the answer says what is still unmet (the task, the
system) or to stop, within the coded rule (``NextBranchDecision``). Every other point is a gear's:
its ``gear.yaml`` ``decisions`` names it, with the JSON Schema of its answer and the component that
answers it, and the gear's own package holds the answer's model. ``Answer`` is what every answer
carries.

A gear's decision also runs in the gear's image, as one Job whose operation is ``decide``
(``vocab.Operation.DECIDE``): the Job's ``options`` are a ``DecideRequest`` and its result document is
a ``DecideResult`` — the ``decision`` with its ``reason``, or the ``pending`` question
(``PendingDecision``) the step parks on until the same Job is sent again with the ``answer``.
"""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal, Optional

from pydantic import Field, model_validator

from khai.core.cv.schema.common import Document, Object, OpenDocument, Text
from khai.core.cv.vocab import ArtifactSchema, Branch, DecisionPoint, ErrorCode
from khai.core.errors import ValidationError

RUN_CONTEXT_SCHEMA = ArtifactSchema.RUN_CONTEXT.value

# The fields a decide request's ``input`` may take from the run context (``{$context: <path>}``
# markers and the state's moved members): the bound model's id, its configuration entry, the
# binding facts and the run's resolved method defaults.
RUN_CONTEXT_FIELDS = frozenset({"model", "configuration", "binding", "methods"})

CONTEXT_MARKER = "$context"  # {"<marker>": <dot.path>} in a decide input names a RunContext member


def context_member(document: Mapping[str, Any], path: str) -> Any:
    """The run-context ``document``'s member ``path`` (a dot path of member names).
    ``ValidationError`` for a member the document does not carry.
    """
    value: Any = document
    for part in str(path).split("."):
        if not isinstance(value, Mapping) or part not in value:
            raise ValidationError(
                ErrorCode.INVALID_ARGUMENTS.value,
                f"the run context has no member {path!r} (missing {part!r})",
            )
        value = value[part]
    return value


def resolve_markers(value: Any, document: Optional[Mapping[str, Any]]) -> Any:
    """``value`` with every ``{$context: <path>}`` marker replaced by the run-context member it
    names (copied, so a decision's own writes never reach the shared document). ``None`` resolves
    a marker-free value as it is; ``ValidationError`` for a marker where no context was named.
    """
    if isinstance(value, Mapping):
        if set(value) == {CONTEXT_MARKER}:
            if document is None:
                raise ValidationError(
                    ErrorCode.INVALID_ARGUMENTS.value,
                    f"the request names run-context member {value[CONTEXT_MARKER]!r} "
                    "but carries no context",
                )
            return deepcopy(context_member(document, str(value[CONTEXT_MARKER])))
        return {key: resolve_markers(item, document) for key, item in value.items()}
    if isinstance(value, list):
        return [resolve_markers(item, document) for item in value]
    return value


class RunContext(Document):
    """The run-scoped facts the decide requests of one run share (kind ``khai/run-context@1``):
    written once per run, addressed by the sha256 of its canonical JSON and staged into every
    decide Job's inputs. A request names it by ``context`` and reads a member with a
    ``{$context: <dot.path>}`` marker where it would carry the value.
    """

    schema_: Literal[RUN_CONTEXT_SCHEMA] = Field(alias="schema")
    model: Optional[Text] = None  # the bound model's id
    configuration: Optional[Object] = None  # the model's configuration entry {schema, defaults, tunable}
    binding: Optional[Object] = None  # the binding facts a layout reads (``runner.steps.layout``)
    # the run's resolved method defaults {module: {default, <method>: params}}
    methods: Optional[Object] = None


class Answer(OpenDocument):
    """What every decision answer carries: its schema version and an optional rationale and evidence."""

    schema_version: Literal[1]
    rationale: Optional[Text] = None
    evidence: Optional[list[Object]] = None


class NextBranchDecision(Answer):
    """The ``next_branch`` answer: what is unmet (``task_unmet``, ``system_unmet``) or ``stop``."""

    branch: Branch


class DecideRequest(Document):
    """The ``options`` of a ``decide`` Job: which registered ``component`` decides, on which
    ``input`` (checked against the component's input schema), with the submitted ``answer`` (``None``
    until the decision was answered) and whether the gear may ask (``ask``; false: it answers from
    its own default and never returns ``pending``). ``point`` names the decision point asked, when
    the component answers one. ``context`` is the sha256 of the run's ``RunContext`` document,
    staged into the Job's inputs; absent, the input carries every field it needs itself.
    """

    component: Text
    input: Object
    ask: bool
    answer: Optional[Object] = None
    point: Optional[Text] = None
    context: Optional[Object] = None  # {"sha256": <of the RunContext document>}


class PendingDecision(Document):
    """What a decision asks before it can answer: its ``point``, the ``question``, the JSON Schema an
    answer must meet, the rule's ``recommendation`` (an answer valid under that schema) and the
    evidence the question is about (``context``).
    """

    point: Text
    question: Text
    answer_schema: Object
    recommendation: Object
    context: Object = {}


DECIDED, PENDING = frozenset({"decision", "reason"}), frozenset({"pending"})


class DecideResult(Document):
    """A ``decide`` Job's result document, exactly one of ``{"decision", "reason"}`` (the
    component's output and why) or ``{"pending": PendingDecision}``.
    """

    decision: Any = None
    reason: Optional[Text] = None
    pending: Optional[PendingDecision] = None

    @model_validator(mode="after")
    def _one_form(self):
        """Exactly the ``decision`` form or the ``pending`` form; ``ValueError`` otherwise."""
        if self.model_fields_set not in (DECIDED, PENDING):
            raise ValueError(
                f"a decide result is {sorted(DECIDED)} or {sorted(PENDING)}, got "
                f"{sorted(self.model_fields_set)}"
            )
        if self.model_fields_set == PENDING and self.pending is None:
            raise ValueError("pending names the question asked; it is not null")
        if self.model_fields_set == DECIDED and self.reason is None:
            raise ValueError("a decision carries its reason")
        return self


@dataclass(frozen=True)
class Question:
    """One decision point's question: the point, the text, the JSON Schema an answer must meet, the
    rule's recommendation (an answer valid under that schema) and the evidence the question is
    about (``context``).
    """

    point: str
    text: str
    answer_schema: Mapping[str, Any]
    recommendation: Mapping[str, Any]
    context: Mapping[str, Any]


def pending(question: Question) -> dict[str, Any]:
    """The decide result that asks ``question`` (the step parks until it is answered)."""
    return {
        "pending": {
            "point": question.point,
            "question": question.text,
            "answer_schema": deepcopy(dict(question.answer_schema)),
            "recommendation": deepcopy(dict(question.recommendation)),
            "context": deepcopy(dict(question.context)),
        }
    }


def decided(decision: Any, reason: str) -> dict[str, Any]:
    """The decide result that answers: the ``decision`` and why."""
    return {"decision": decision, "reason": reason}


# The engine's own decision points and the model of each one's answer (a gear's are in its package).
DECISION_POINTS = {DecisionPoint.NEXT_BRANCH: NextBranchDecision}
