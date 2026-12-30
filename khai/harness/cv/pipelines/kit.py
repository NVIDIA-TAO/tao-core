# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How the workflow file of a pipeline is compiled (``khai.harness.workflow.compile``).

KHAI adds nothing to the steps of a pipeline: their cards say everything. What a plan allows is exactly the
file that the user has approved, with the user's answers as the values of ``${plan.…}``. For a composed
pipeline, it allows any file of the step cards that the user has approved.
"""

from collections.abc import Mapping
from typing import Any

from khai.core.workflow.cards import FOLDER_FORMAT, StepCard
from khai.core.workflow.masters import ROUNDS
from khai.harness.cv.formats import formats
from khai.harness.cv.pipelines.pipeline import Pipeline
from khai.harness.cv.site_files import local_path
from khai.harness.workflow.compile import Approved, Draft, OwnSettings, Part


class PipelineKit:
    """The ``Kit`` of a pipeline: it knows only the formats of values that KHAI has."""

    def settings(self, card: StepCard, approved: Approved) -> OwnSettings:
        """None: each step card in a pipeline has all of its settings itself."""
        return OwnSettings()

    def fields(self, kind: str) -> Mapping[str, str | None] | None:
        """What a file can read inside a value of this format; None for a format of the site."""
        form = formats().get(kind)
        return None if form is None else form.fields

    def finish(self, draft: Draft, approved: Approved) -> list[str]:
        """Nothing to fill in: the file has every step and every connection. A composed one can have steps in
        a place that is only for KHAI's own gears."""
        final = [step.id for step in draft.steps if step.part is Part.FINAL]
        return [f"{id}: only KHAI's own gears have steps under final. Put it under steps" for id in final]

    def settings_problem(self, card: StepCard, settings: Mapping[str, Any]) -> str | None:
        """None: a card has rules for single settings only."""
        return None


def plan_values(
    asks: Mapping[str, Mapping[str, Any]], answers: Mapping[str, Any], files: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """What ``${plan.…}`` names in the file of a pipeline: every answer, in the groups of the questions. An
    open question is empty, and a folder is its path. ``asks``: the questions (``Pipeline.asks``).
    ``answers``: by the whole name of the question. ``files``: the answers that are files, as stored ones."""
    values = {}
    for name, rule in asks.items():
        answer = answers.get(name)
        if answer is not None and rule.get("format") == FOLDER_FORMAT:
            answer = str(local_path(answer))
        values[name] = files.get(name, answer)
    return grouped(values)


def allowed(pipeline: Pipeline, plan_id: str, values: Mapping[str, Any], **more: Any) -> Approved:
    """What a plan allows: the file of its pipeline as it is, or for a composed one its step cards.
    ``values``: see ``plan_values``. ``more``: the other fields of ``Approved``, such as the GPUs of a
    step."""
    if pipeline.is_composed:
        rounds = ROUNDS if ROUNDS in pipeline.asks else None
        only: dict[str, Any] = {"cards": frozenset(pipeline.steps), "rounds": rounds}
    else:
        only = {"file": pipeline.file(plan_id)}
    return Approved(
        plan_id=plan_id,
        gear=pipeline.name,
        values=values,
        kinds={name: rule["format"] for name, rule in pipeline.asks.items() if "format" in rule},
        skills=frozenset(step.skill for step in pipeline.steps.values()),
        **only,
        **more,
    )


def grouped(values: Mapping[str, Any]) -> dict[str, Any]:
    """Values by their whole names, such as ``data.images``, in the groups that a request has."""
    found: dict[str, Any] = {}
    for name, value in values.items():
        group, _, inner = name.partition(".")
        if inner:
            found.setdefault(group, {})[inner] = value
        else:
            found[group] = value
    return found


__all__ = ["PipelineKit", "allowed", "grouped", "plan_values"]
