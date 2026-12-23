# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The step graph (``khai.cv.step-graph.v1``): what the runner compiles a run's workflow into and its
engine runs.

A graph is configuration: an ordered list of steps, each naming a registered component and version, its input
(literals and links to earlier results), optional stop conditions, and the workflow part it belongs to. A link
``{$from: step, path: [...], else: <fallback>}`` reads an earlier result; ``else`` is used when that step was
skipped because a stop ended the rounds before it. Every step result is content-addressed and receipted
(``run.json``, ``receipt.json``).
"""

from typing import Annotated, Any, Literal, Optional, Union

from pydantic import Field, model_validator

from khai.core.cv.schema.common import CacheRef, Count, Document, Object, Text
from khai.core.cv.schema.methods import MethodSpec
from khai.core.cv.vocab import Comparison, Part

Path = list[Union[str, Annotated[int, Field(ge=0)]]]  # keys and list indexes


class Link(Document):
    """``{$from: step, path: [...], else: <fallback>}``: a value read from an earlier step's result; ``else``
    when that step was skipped.
    """

    source: Text = Field(alias="$from")
    path: Path
    fallback: Optional[Any] = Field(None, alias="else")


class Condition(Document):
    """One comparison of a stop rule's ``all``: the step result's value at ``path`` against ``value``."""

    path: Path
    op: Comparison
    value: Union[str, float, bool, None]


class StopRule(Document):
    """One comparison, or ``all`` comparisons (e.g. every KPI objective reached). What a stop ends depends on
    the step's part (``vocab.Part``). ``reason``: the stop cause the runner records when the rule
    fires: the engine's own (``vocab.StopCause``, its contract reason ``vocab.stop_reason``) or a
    gear's text (its contract reason: the gear's ``gear.yaml`` ``stops``).
    """

    reason: Text
    path: Optional[Path] = None
    op: Optional[Comparison] = None
    value: Union[str, float, bool, None] = None
    all: Optional[list[Condition]] = Field(None, min_length=1)

    @model_validator(mode="after")
    def _one_form(self):
        """A stop rule is one comparison (``path`` and ``op``) or an ``all`` list, exactly one of them;
        ``ValueError`` otherwise.
        """
        single = self.path is not None and self.op is not None
        if single == (self.all is not None):
            raise ValueError("a stop rule is one comparison (path, op, value) or all comparisons, not both")
        return self


class GraphStep(Document):
    """One step of the graph: the registered component and version it invokes, its input, its stop rules and
    its workflow part. ``ask``: the step calls a gear's decision and may park on its question (the run's
    answerer is not the policy); false, the decision answers from its own default.
    """

    id: str = Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_-]{0,63}$")
    component: Text
    version: Text
    input: Object
    stop_if: list[StopRule] = []
    part: Optional[Part] = None
    ask: bool = False


class ResolvedRoundFailures(Document):
    """``round_failures`` resolved for one run's graph: how many failed rounds it tolerates."""

    max: Count


class StepGraph(Document):
    """A step graph (``khai.cv.step-graph.v1``): the ordered steps the runner's engine runs."""

    schema_version: Literal[1]
    steps: list[GraphStep] = Field(min_length=1)  # at most limits.graph_steps (checked by the engine)
    round_failures: Optional[ResolvedRoundFailures] = None
    methods: Optional[dict[Text, MethodSpec]] = None  # immutable choices shared by this run's Jobs
    config: Optional[Object] = None  # the run's overrides of its binding's configuration
    context: Optional[CacheRef] = None  # the run's RunContext document, for its decide Jobs
