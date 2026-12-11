# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The CV knowledge registry document (``schema_version: 1``): typed, sourced, dated facts about models.

Every entry names where it comes from (``source``) and when a person last checked it (``verified_at``,
``verified_by``). Ids are unique within a layer; a site layer replaces a shipped entry with the same id.
"""

from datetime import date
from typing import Annotated, Literal, Optional

from pydantic import AfterValidator, Field

from khai.core.cv.document import Document, Versioned
from khai.core.cv.schema.common import ParamRange, Text
from khai.core.cv.vocab import Precision, Runtime

__all__ = [
    "Alternative",
    "Benchmark",
    "DeploySupport",
    "FormatField",
    "HparamFinding",
    "Licence",
    "RegistryDocument",
    "Source",
]


def _iso_date(value: str) -> str:
    date.fromisoformat(value)
    return value


IsoDate = Annotated[str, AfterValidator(_iso_date)]
FactId = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_.-]{0,95}$")]
# An SPDX licence id (Apache-2.0, MIT, CC-BY-NC-4.0) or a LicenseRef- for licences SPDX does not list.
LicenceId = Annotated[str, Field(pattern=r"^(LicenseRef-[A-Za-z0-9.-]+|[A-Za-z0-9][A-Za-z0-9.+-]*)$")]


class Source(Document):
    """Where a fact comes from: a repository file, a team experiment, a document, a model card or a
    tao-skill-bank file; ``revision`` pins the commit, tag or version read."""

    kind: Literal["repo", "experiment", "document", "model_card", "tao_skill_bank"]
    ref: Text
    url: Optional[Text] = None
    revision: Optional[Text] = None


class _Entry(Document):
    id: FactId
    model: Text  # the catalog model id (or a TAO network name for tao_skill_bank facts)
    source: Source
    verified_at: IsoDate
    verified_by: Text


class DeploySupport(_Entry):
    """Whether the model runs at a precision on a platform with a runtime."""

    runtime: Runtime  # trt (TensorRT) or ort (ONNX Runtime)
    precision: Precision
    platform: Text  # "any GPU", "jetson-orin", ...
    supported: bool
    notes: Optional[Text] = None


class _Measured(Document):
    label: Text
    value: float


class Benchmark(_Entry):
    """A measured metric value under stated conditions, with the comparison it was made against."""

    preset: Optional[Text] = None
    variant: Optional[Text] = None
    dataset: Text
    split: Text
    metric: Text
    value: float
    baseline: Optional[_Measured] = None
    hardware: Optional[Text] = None
    latency_ms: Optional[float] = None
    conditions: Text


class Alternative(_Entry):
    """What to try instead of the model's default, and when."""

    kind: Literal["model", "preset", "variant"]
    target: Text
    when: Text


class HparamFinding(_Entry):
    """What a hyperparameter did under stated conditions; ``range`` is the range worth searching."""

    parameter: Text  # the model config path, e.g. train.optim.vision_lr
    range: Optional[ParamRange] = None
    effect: Text
    conditions: Text


class Licence(_Entry):
    """The licence of a model's weights and code as delivered."""

    licence_id: LicenceId
    url: Optional[Text] = None
    commercial_use: Literal["yes", "no", "conditional"]
    derivatives: Optional[Text] = None
    attribution: Optional[Text] = None
    upstream: list[Text] = Field(default_factory=list)


class FormatField(_Entry):
    """A dataset row field a model uses beyond its task's annotation contract (``row_schema``)."""

    data_format: Annotated[str, Field(pattern=r"^[a-z][a-z0-9_-]*(\.[a-z0-9_-]+)*$")]
    field: Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")]
    type: Text
    required: bool
    description: Text


class RegistryDocument(Versioned):
    """One registry file: lists of entries by kind (each list optional)."""

    deploy_support: list[DeploySupport] = Field(default_factory=list)
    benchmarks: list[Benchmark] = Field(default_factory=list)
    alternatives: list[Alternative] = Field(default_factory=list)
    hparam_findings: list[HparamFinding] = Field(default_factory=list)
    licences: list[Licence] = Field(default_factory=list)
    format_fields: list[FormatField] = Field(default_factory=list)
