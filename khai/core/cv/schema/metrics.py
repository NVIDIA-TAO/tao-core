# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Metric definitions (``schema.tasks.Metric``'s home): what one measured value of a task is —
direction, unit, aggregation, bounds and the concern an unmet objective belongs to.

A definition is shared data: task profiles declare metrics in a gear's task package (the model
stack's ``config/tasks``), and the host reads them without importing a gear. ``definition_digest``
identifies a definition by its canonical JSON.
"""

from typing import Any, Optional

from pydantic import SerializerFunctionWrapHandler, field_validator, model_serializer

from khai.core.cv.kpi import Direction
from khai.core.cv.schema.common import Document, Text
from khai.core.cv.validation import digest


class MetricDefinition(Document):
    """One metric of a task: its direction, unit, aggregation, bounds and the concern it belongs
    to (``task`` when it names none: an unmet objective of it is a task miss, which a gear whose
    ``addresses`` list the concern may work on)."""

    id: Text
    description: Text
    direction: Direction
    unit: Text  # "fraction", "meters", "pixels", ...
    aggregation: Text  # how per-sample measurements become the dataset value
    bounds: tuple[Optional[float], Optional[float]] = (None, None)
    concern: Text = "task"  # e.g. "data_quality"; a stored ``null`` (v1) reads as "task"

    @field_validator("direction", mode="before")
    @classmethod
    def _direction_is_a_name(cls, value: Any) -> Any:
        """Strict ``model_validate`` takes a ``Direction``; stored data names it."""
        return Direction(value) if isinstance(value, str) and not isinstance(value, Direction) else value

    @field_validator("bounds", mode="before")
    @classmethod
    def _bounds_are_a_pair(cls, value: Any) -> Any:
        """Stored JSON holds ``bounds`` as a list; the document keeps a pair."""
        return tuple(value) if isinstance(value, list) else value

    @field_validator("concern", mode="before")
    @classmethod
    def _concern_is_a_name(cls, value: Any) -> Any:
        """A stored ``concern: null`` (v1's absent-means-task form) normalizes to ``"task"``."""
        return "task" if value is None else value

    @model_serializer(mode="wrap")
    def _declared_concern(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """A ``concern`` the definition declares, else no key (absent, not ``null``, means "task")."""
        data = handler(self)
        if self.concern == "task":
            data.pop("concern", None)
        return data


def definition_digest(definition: MetricDefinition) -> str:
    """A metric definition's identity: the SHA-256 of its canonical JSON dump."""
    return digest(definition.model_dump(mode="json"))


__all__ = ["MetricDefinition", "definition_digest"]
