# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Field types the CV document models share, ``Budget``, ``CacheRef`` and the workflow setting
documents (``SettingRef``, ``Deployment``, ``SearchSpace``, ``SelectionPolicy``) that
``schema.workflow`` and ``workflows.steps`` both name.

``CacheRef`` is the unpublished, content-addressed reference CV components exchange inside a run (a local
cache object named by its sha256). A published object is a khai.core ``ArtifactRef``
(``khai.core.contracts.artifacts``).
"""

from typing import Annotated, Any, Literal, Optional

from pydantic import Field, model_validator

from khai.core.cv.document import Document, OpenDocument, Versioned, first_error
from khai.core.cv.vocab import Precision, Runtime, SearchMethod

__all__ = [
    "Budget",
    "RequestBudget",
    "CacheRef",
    "Count",
    "Deployment",
    "Document",
    "Fraction",
    "HyperparameterSpace",
    "Identifier",
    "Metrics",
    "NonNegativeFloat",
    "Object",
    "OpenDocument",
    "ParamRange",
    "Positive",
    "PositiveFloat",
    "Ref",
    "SearchSpace",
    "SelectionPolicy",
    "SETTING_KEY",
    "SettingRef",
    "Sha256",
    "Similarity",
    "Text",
    "Versioned",
    "first_error",
]

Text = Annotated[str, Field(min_length=1)]
Identifier = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,31}$")]  # workflow, step and setting ids
Sha256 = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Count = Annotated[int, Field(ge=0)]
Positive = Annotated[int, Field(ge=1)]
Fraction = Annotated[float, Field(ge=0, le=1)]
PositiveFloat = Annotated[float, Field(gt=0)]
NonNegativeFloat = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Similarity = Annotated[float, Field(ge=-1, le=1)]  # cosine similarity
Object = dict[str, Any]
Metrics = dict[str, dict[str, float]]  # {task_id: {metric_id: value}}; metadata lives in the task profile


# A budget field requests once accepted that no plan ever counted, and why it is refused now.
UNSUPPORTED_BUDGET_FIELDS = {
    "max_model_operations": (
        "budget.max_model_operations is not supported: no plan counts model operations. Bound a plan with"
        " budget.gpu_hours (GPU-hours: GPUs x hours), budget.wall_clock_s (its maximum runtime), its DEFT"
        " loops and its number of teachers (model.max_candidates)"
    ),
}


class Budget(Document):
    """One budget vocabulary for plans and run specs: GPU-hours (each of the plan's GPUs counts: 2 GPUs for
    1 hour are 2 GPU-hours) and the maximum runtime in wall-clock seconds. A field of
    ``UNSUPPORTED_BUDGET_FIELDS`` a plan stored by an earlier release carries is ignored, so the plan still
    loads; a request's is refused (``RequestBudget``)."""

    gpu_hours: Optional[float] = Field(None, gt=0)
    wall_clock_s: Optional[float] = Field(None, gt=0)

    @model_validator(mode="before")
    @classmethod
    def _unsupported_fields(cls, value: Any) -> Any:
        """``value`` without the unsupported fields: no plan ever counted them."""
        if isinstance(value, dict) and any(name in value for name in UNSUPPORTED_BUDGET_FIELDS):
            return {key: item for key, item in value.items() if key not in UNSUPPORTED_BUDGET_FIELDS}
        return value


class RequestBudget(Budget):
    """A request's budget: a field of ``UNSUPPORTED_BUDGET_FIELDS`` is refused with its reason."""

    @model_validator(mode="before")
    @classmethod
    def _unsupported_fields(cls, value: Any) -> Any:
        """``ValueError`` naming the first unsupported field ``value`` gives and why."""
        if isinstance(value, dict):
            for name, reason in UNSUPPORTED_BUDGET_FIELDS.items():
                if name in value:
                    raise ValueError(reason)
        return value


class CacheRef(Document):
    """An immutable, content-addressed object: ``sha256`` is its identity, ``uri`` a location hint and
    ``schema`` its content type (``vocab.ArtifactSchema``). Compare references by ``sha256``. Step requests
    and results carry them; the host's object cache and a Job's staged inputs hold the objects.
    """

    uri: Text
    sha256: Sha256
    schema_: Text = Field(alias="schema")


Ref = CacheRef


SETTING_KEY = "$setting"  # the one key of a setting reference


class SettingRef(Document):
    """``{$setting: name}``: the value of a workflow setting (or its default)."""

    setting: Text = Field(alias=SETTING_KEY)


class Deployment(Document):
    """Where the deployable model runs (a request's ``deployment`` block); latency / memory limits are KPI
    guards.
    """

    device: Text
    runtime: Runtime
    precision: Optional[Precision] = None
    batch: Optional[int] = Field(None, ge=1)


class SearchSpace(Document):
    """What the NAS controller may search. ``catalog``: ``candidates`` (catalog model / variant ids; default:
    the smaller members of the teacher's family). ``weight_sharing`` / ``agentic`` need ``experimental:
    true``.
    """

    method: SearchMethod
    candidates: Optional[list[Text]] = None
    options: Optional[Object] = None
    experimental: Optional[bool] = None


class SelectionPolicy(Document):
    """How mining picks pool samples near the failures (embedding neighbours in one pinned space).
    ``embedding_space`` left out: the one space the proxy and the pool rows carry, pinned when the plan is
    compiled.
    """

    embedding_space: Optional[Text] = None
    top_k: int = Field(ge=1)
    max_samples: Optional[int] = Field(ge=1)  # None: no limit
    similarity_threshold: float = Field(ge=-1, le=1)


class ParamRange(Document):
    """The search domain of one tunable config field: ``low``/``high`` (linear or ``log``-scaled, quantized
    by ``step``) or explicit ``choices``; ``type`` is filled when the range is resolved against the model's
    config schema.
    """

    low: Optional[float] = None
    high: Optional[float] = None
    scale: Literal["linear", "log"] = "linear"
    step: Optional[float] = None
    choices: Optional[tuple] = None
    type: Optional[Literal["number", "integer", "string", "boolean"]] = None

    @model_validator(mode="after")
    def _a_range(self) -> "ParamRange":
        """``low`` and ``high`` together, or ``choices``; ``ValueError`` otherwise."""
        ranged = self.low is not None or self.high is not None
        if ranged != (self.low is not None and self.high is not None) or (
            not ranged and not self.choices
        ):
            raise ValueError("a param range needs low and high together, or choices")
        return self


class HyperparameterSpace(Document):
    """A workflow's hyperparameter search space: the model's default search space plus these changes — a
    ``ParamRange`` adds or narrows a param, ``null`` removes one. ``grid_points``/``sample_attempts`` bound
    a grid's fan-out and random sampling.
    """

    params: dict[Text, Optional[ParamRange]] = Field(min_length=1)
    grid_points: Optional[int] = Field(None, ge=2)
    sample_attempts: Optional[int] = Field(None, ge=1)
