# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Payloads of the CV decision points (AITL guidance): what the runner asks and what an answer may say.

A decision point is a handoff the runner owns: it saves the question (its allowed actions, the coded
recommendation and the evidence), the CV Agent (model role Astra) or the user answers, and the runner
validates the answer against these models and the plan's ranges before it continues. The rule always proposes
an answer first (``recommendation``) but never applies it itself: the run's answerer (the gear's agent by
default, ``answerer: agent``; ``policy`` answers with the rule, for tests and offline runs) decides, and a
decision unanswered at its deadline stops the run with ``decision_unanswered``.

| Decision point    | Asked by (step)                | The answer chooses                                    |
|-------------------|--------------------------------|-------------------------------------------------------|
| failure_modes     | ``analyze`` (data gear)        | the failure modes and root causes from the gap report |
| routing           | ``route`` (data gear)          | an allowed path per failure mode, within the policy   |
| next_branch       | ``check`` (each evaluation)    | data gear, model gear or stop, within the coded rules |
| next_fit_action   | ``fit`` (model gear)           | the next rung of the fit ladder (``vocab.FitAction``) |
| search_space      | ``search_student``             | a narrower search space inside the declared one       |
| students          | ``search_student``             | the candidates to try next, inside the space          |
| student_precision | ``fit`` (a student)            | FP, or quantization-aware distillation                |
| pareto_pick       | ``keep_pareto``                | which front member to keep (guards must hold)         |
| student_shortfall | ``keep_pareto`` (nothing fits) | stop with the best, or propose a plan revision        |

The models are the contract; the host runner's rules give each point's coded answer
(``khai.harness.cv.runner.gears.<gear>.decisions``).
"""

from typing import Literal, Optional

from pydantic import Field

from khai.core.cv.schema.common import Document, Object, OpenDocument, Text
from khai.core.cv.vocab import Branch, DecisionPoint, FitAction


class Answer(OpenDocument):
    """What every decision answer carries: its schema version and an optional rationale and evidence."""

    schema_version: Literal[1]
    rationale: Optional[Text] = None
    evidence: Optional[list[Object]] = None


class FailureModesDecision(Answer):
    """The ``failure_modes`` answer: the failure modes and root causes from the gap report."""

    failure_modes: list[Object] = Field(min_length=1)  # {mode, root_cause, samples} per failure group


class RoutingDecision(Answer):
    """The ``routing`` answer: an allowed fix per failure kind."""

    routes: dict[str, str]  # failure kind -> fix


class NextBranchDecision(Answer):
    """The ``next_branch`` answer: data gear, model gear or stop."""

    branch: Branch


class NextFitActionDecision(Answer):
    """The ``next_fit_action`` answer: the next rung of the fit ladder (``vocab.FitAction``)."""

    action: FitAction
    keep_fp16: Optional[list[Text]] = None  # mixed precision: layers kept in FP16


class StudentPrecisionDecision(Answer):
    """The ``student_precision`` answer: distil in FP, or quantization-aware distillation (``qkd``)."""

    qkd: bool  # False: distil in FP, quantize only if latency is missed


class StudentShortfallDecision(Answer):
    """The ``student_shortfall`` answer: stop with the best student, or propose a plan revision."""

    action: Literal["stop_with_best", "propose_revision"]


class SearchSpaceDecision(Answer):
    """The ``search_space`` answer: a narrower search space inside the declared one."""

    space: Object


class StudentSpec(Document):
    """One student a ``students`` answer proposes: its ``spec``."""

    model_config = {"extra": "allow"}
    spec: Object


class StudentsDecision(Answer):
    """The ``students`` answer: the candidates to try next, inside the search space."""

    students: list[StudentSpec] = Field(min_length=1)


class ParetoPickDecision(Answer):
    """The ``pareto_pick`` answer: which front member to keep (its guards must hold)."""

    chosen: Text


DECISION_POINTS = {
    DecisionPoint.FAILURE_MODES: FailureModesDecision,
    DecisionPoint.ROUTING: RoutingDecision,
    DecisionPoint.NEXT_BRANCH: NextBranchDecision,
    DecisionPoint.NEXT_FIT_ACTION: NextFitActionDecision,
    DecisionPoint.SEARCH_SPACE: SearchSpaceDecision,
    DecisionPoint.STUDENTS: StudentsDecision,
    DecisionPoint.STUDENT_PRECISION: StudentPrecisionDecision,
    DecisionPoint.PARETO_PICK: ParetoPickDecision,
    DecisionPoint.STUDENT_SHORTFALL: StudentShortfallDecision,
}
