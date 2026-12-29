# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Task profiles (``khai.cv.task.v1``): what one CV task is, shared by the planner and every model of the
task.

Shapes here; values are data, one file per task in ``khai.core/cv/catalog/tasks/<category>/<name>.yaml``.
Consumers load and validate these documents. The scoring and gap-analysis code is khai.op's
(``khai.op/tasks/<category>/<name>/``); it reads its numbers from the profile and holds none.
"""

from typing import Optional

from pydantic import Field, model_validator

from khai.core.cv.kpi import Direction
from khai.core.cv.schema.common import Document, NonNegativeFloat, Object, Text
from khai.core.cv.vocab import COMPONENT_VERSION, TaskCategory

_NO_OPTIONS = {"type": "object", "properties": {}, "additionalProperties": False}


class Metric(Document):
    """One metric of a task: its direction, unit, aggregation and bounds."""

    id: Text
    description: Text
    direction: Direction
    unit: Text  # "fraction", "meters", "pixels", ...
    aggregation: Text  # how per-sample measurements become the dataset value
    bounds: tuple[Optional[float], Optional[float]] = (None, None)


class AnnotationContract(Document):
    """A task's annotation format: the ground truth, the prediction and the JSON Schema of one row."""

    data_format: Text  # the name packs declare in their manifest
    description: Text  # the ground truth in words
    prediction: Text  # what ``Inferencer.postprocess`` returns for this task
    row_schema: Object  # JSON Schema of one annotated row


class GapAnalysis(Document):
    """The task's failure vocabulary and the gap analyzer's defaults."""

    failure_kinds: list[Text] = Field(min_length=1)
    # Default gap options; a binding configuration's ``gap_options`` override them
    options: Object = Field(default_factory=dict)
    slices: Object = Field(default_factory=dict)  # slice bin edges (e.g. near / far depth)
    version: Text = COMPONENT_VERSION  # the analyzer's version, recorded in every gap report


class Gate(Document):
    """The default gate of a deployed model against its reference (``khai-op evaluate --outputs``): the metric and
    how much worse than the reference's it may be, in the metric's own unit. A run may name others.
    """

    metric: Text
    max_worse: NonNegativeFloat


class ReferenceModel(Document):
    """A model known to implement the task, and where that implementation is."""

    name: Text
    source: Text  # where an implementation exists (not an installation claim)


class TaskProfile(Document):
    """What one CV task is (``khai.cv.task.v1``): its annotation, metrics (the first is the primary KPI),
    scoring protocol and options, and gap-analysis vocabulary.
    """

    id: Text  # stable identity used by models, plans and components
    category: TaskCategory
    title: Text
    description: Text
    annotation: AnnotationContract
    metrics: list[Metric] = Field(min_length=1)  # the first is the primary KPI
    protocol: Text  # versioned scoring protocol recorded with every result
    protocol_params: Object = Field(default_factory=dict)  # the protocol's fixed constants (not options)
    gate: Optional[Gate] = None  # the default gate of a deployed model; None: a run names its own
    # Scoring options a plan may set
    options_schema: Object = Field(default_factory=lambda: dict(_NO_OPTIONS))
    gap_analysis: GapAnalysis
    reference_models: list[ReferenceModel] = Field(default_factory=list)
    version: Text = COMPONENT_VERSION

    @model_validator(mode="after")
    def _gate_on_a_metric(self) -> "TaskProfile":
        """The default gate is on one of the task's metrics."""
        if self.gate is not None and self.gate.metric not in {metric.id for metric in self.metrics}:
            raise ValueError(f"the gate's metric {self.gate.metric!r} is not a metric of {self.id}")
        return self

    @property
    def primary_metric(self) -> Metric:
        """The task's primary KPI metric (the first)."""
        return self.metrics[0]


__all__ = ["AnnotationContract", "GapAnalysis", "Gate", "Metric", "ReferenceModel", "TaskProfile"]
