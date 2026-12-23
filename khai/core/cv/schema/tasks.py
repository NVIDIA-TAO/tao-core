# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Task profiles (``khai.cv.task.v1``): what one CV task is, shared by the planner and every model of the
task.

Shapes here; values are data — the task profiles a gear's ``tasks`` package declares (the model
stack's ``config/tasks/<category>/<name>.yaml``), exchanged as kind ``khai/task-contract@1``.
Consumers load and validate these documents. The scorers live in the model stack's scoring
package; analyzer settings live beside their implementations in the data repository.
"""

from collections.abc import Mapping
from typing import Any

from pydantic import Field

from khai.core.cv.schema.common import Document, Object, Sha256, Text
from khai.core.cv.schema.metrics import MetricDefinition
from khai.core.cv.vocab import COMPONENT_VERSION, TaskCategory

_NO_OPTIONS = {"type": "object", "properties": {}, "additionalProperties": False}

Metric = MetricDefinition  # the name the task profile's ``metrics`` list grew up with


class AnnotationContract(Document):
    """A task's annotation format: the ground truth, the prediction and the JSON Schema of one row."""

    data_format: Text  # the name packs declare in their manifest
    description: Text  # the ground truth in words
    prediction: Text  # what ``Inferencer.postprocess`` returns for this task
    row_schema: Object  # JSON Schema of one annotated row


class AnalyzerDeclaration(Document):
    """The analyzer metadata an image publishes for the host's task registry."""

    failure_kinds: list[Text] = Field(min_length=1)
    default_options: Object = Field(default_factory=dict)


class TaskContractRef(Document):
    """A task-contract document staged into a Job's inputs (kind ``khai/task-contract@1``):
    ``sha256`` is the profile's ``task_digest``, ``path`` the staged file (relative to the Job's
    inputs). The worker installs it (``khai.op.tasks.install``) before resolving the task.
    """

    sha256: Sha256
    path: Text


class TaskProfile(Document):
    """What one CV task is (``khai.cv.task.v1``): its annotation, metrics (the first is the primary KPI),
    scoring protocol and options.
    """

    id: Text  # stable identity used by models, plans and components
    category: TaskCategory
    title: Text
    description: Text
    annotation: AnnotationContract
    metrics: list[MetricDefinition] = Field(min_length=1)  # the first is the primary KPI
    protocol: Text  # versioned scoring protocol recorded with every result
    protocol_params: Object = Field(default_factory=dict)  # the protocol's fixed constants (not options)
    # Scoring options a plan may set
    options_schema: Object = Field(default_factory=lambda: dict(_NO_OPTIONS))
    version: Text = COMPONENT_VERSION

    @classmethod
    def parse(cls, value: Any, name: str | None = None) -> "TaskProfile":
        """Adapt old v1 profiles before strict JSON validation, dropping only the retired fields."""
        if isinstance(value, Mapping):
            value = {
                key: item for key, item in value.items() if key not in ("gap_analysis", "reference_models")
            }
        return super().parse(value, name)

    @property
    def primary_metric(self) -> MetricDefinition:
        """The task's primary KPI metric (the first)."""
        return self.metrics[0]


__all__ = ["AnalyzerDeclaration", "AnnotationContract", "Metric", "MetricDefinition",
           "TaskContractRef", "TaskProfile"]
