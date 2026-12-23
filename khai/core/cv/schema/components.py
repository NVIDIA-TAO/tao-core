# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The engine's component interface, its own decisions, and contracts exchanged by images.

``KINDS`` holds only keep-best and the KPI checker. Images declare all other components,
including bound model operations, with their own JSON Schemas in ``components.yaml``.
``AnalysisRequest`` (and its nested types) connects prediction to analysis; ``Selection``
connects selection to training; ``Exported`` connects export to compilation.
DeploymentCheck is the measured result that the host and model gear consume.
"""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from typing import Annotated, Any, Literal, Optional, Protocol

from pydantic import AfterValidator, ConfigDict, Field

from khai.core.cv.kpi import Kpi
from khai.core.cv.schema.common import (
    Document,
    Fraction,
    Object,
    OpenDocument,
    Ref,
    Text,
    Versioned,
)
from khai.core.cv.schema.deploy import Measurement, MeasureTarget
from khai.core.cv.validation import json_schema
from khai.core.cv.vocab import Branch, ComponentKind, Role


@dataclass(frozen=True)
class ComponentSchemas:
    """A component's request (``input``) and result (``output``) JSON Schemas at registration; ``None`` takes
    its kind's contract (``kind_schemas``).
    """

    input: Mapping[str, Any] | None = None
    output: Mapping[str, Any] | None = None


class ComponentDescriptor(Document):
    """A registered component's identity (keyword construction; Python values are coerced, not only JSON).
    ``kind`` is free text for display: a kind of ``KINDS`` names a contract (the schemas a
    component registered without its own takes); a component a gear declares
    (``components.yaml``) carries its own schemas and any kind text.
    """

    model_config = ConfigDict(strict=False)

    id: Text
    version: Text
    kind: Annotated[ComponentKind | Text, Field(union_mode="left_to_right")]
    task_profiles: tuple[str, ...] = ()
    description: str = ""
    binding_digest: str = ""


class Component(Protocol):
    """A step's component: a versioned request -> result function, registered under its ``descriptor``."""

    descriptor: ComponentDescriptor

    def invoke(self, request: dict) -> dict:
        """Receive a versioned request and return the declared result.

        Components needing local files, a workspace, compute or cached resources implement
        ``invoke_with_context(request, context)`` instead.
        """


def _unique(items: list[str]) -> list[str]:
    """``items`` when none repeats; ``ValueError`` otherwise."""
    if len(items) != len(set(items)):
        raise ValueError("items must be unique")
    return items


Ids = list[Text]
UniqueIds = Annotated[list[Text], AfterValidator(_unique), Field(json_schema_extra={"uniqueItems": True})]


# ---- analysis (the task analyzer tao-khai registers for every model) ---------------------------------------
class AnalysisContext(Document):
    """The proxy-set evaluation an analysis is about: checkpoint, dataset, predictions, protocol, label map
    and the proxy snapshot itself (a gap analysis that looks at the images is staged with them).
    """

    dataset_role: Literal[Role.PROXY.value]
    checkpoint: Ref
    dataset: Ref
    predictions: Ref
    protocol: Text
    label_map: Optional[Ref] = None
    snapshot: Optional[Ref] = None
    embeddings: Optional[Ref] = None  # the model's unit vector of each dataset row, in dataset order


class FailureOptions(Document):
    """Failure-finding thresholds (``minimum_iou``, ``confusion_fraction``, ``minimum_pixels``) and the
    evidence kept per failure (``max_evidence``).
    """

    minimum_iou: Optional[Fraction] = None
    confusion_fraction: Optional[float] = Field(None, gt=0, le=1)
    minimum_pixels: Optional[int] = Field(None, ge=1)
    max_evidence: Optional[int] = Field(None, ge=1)


class AnalysisRequest(Versioned):
    """The ``analyzer`` request: the task profile and the per-sample records to find failures in, with their
    proxy context.
    """

    task_profile: Text
    iteration: Optional[int] = Field(
        None, ge=1
    )  # the DEFT round the analyzed evaluation belongs to
    records: Optional[list[Object]] = Field(
        None, min_length=1
    )  # absent: the context's dataset rows and predictions
    root: Optional[Text] = None
    options: Optional[Object] = None
    gallery_ids: Optional[UniqueIds] = Field(None, min_length=1)
    minimum_support: Optional[int] = Field(None, ge=1)
    context: Optional[AnalysisContext] = None
    failure_options: Optional[FailureOptions] = None


# A gear's selecting component returns it and a ``train`` request reads it (``TrainRequest.selection``).
# The docstrings of this module's models travel as ``description`` in the schemas the gears generate
# from them: a reworded docstring changes those documents.
class Selection(Versioned):
    """The ``enhancer`` result: the pool samples mined for the round and their training manifest."""

    count: int = Field(ge=0)
    sample_ids: Ids
    pool: Ref
    training_manifest: Ref
    provenance: Object


# ---- checkpoint choice -------------------------------------------------------------------------------------
class Evaluation(OpenDocument):
    """An evaluation as the checkpoint selector compares it: metrics, protocol and provenance."""

    metrics: dict[str, float]
    protocol: str
    provenance: Object


# Provenance fields two evaluations must share to be compared (keep-best checkpoint choice).
COMPARABLE_PROVENANCE = ("dataset", "dataset_role", "binding_digest")


class CheckpointChoiceRequest(Versioned):
    """The ``checkpoint-selector`` request: the accepted evaluation, the candidate's, and the KPI that
    compares them.
    """

    previous: Evaluation
    candidate: Evaluation
    kpi: Kpi


class CheckpointChoice(Versioned):
    """The ``checkpoint-selector`` result: whether the candidate was accepted, and the checkpoint and
    evaluation kept.
    """

    accepted: bool
    checkpoint: Ref
    evaluation: Evaluation


# ---- the open request and the measure result ---------------------------------------------------------------
class GearRequest(OpenDocument):
    """The request of every model-gear kind and of the labeler, verifier and KPI checker: open until their
    operations are built.
    """

    ask: bool = False  # true: park on the decision and let the answerer decide; the rule recommends


class DeploymentCheck(OpenDocument):
    """The ``deployment-checker`` result: whether the model meets the deployment guards, with its
    measurements, where they were taken, the method that took them and the checkpoint they belong to (for an
    engine, the checkpoint it was exported from): a run reports them as its ``system`` metrics only for its
    best checkpoint, measured on the deployment's device.
    """

    holds: bool
    measured: Optional[Measurement] = None
    target: Optional[MeasureTarget] = None
    method: Optional[Text] = None
    checkpoint: Optional[Ref] = None


class Exported(Versioned):
    """The ``exporter`` result: ``export.json`` (``ArtifactSchema.EXPORT_METADATA``) and every file it lists
    (graphs, external data, sidecars).
    """

    metadata: Ref
    files: list[Ref] = Field(min_length=1)
    provenance: Object


# ---- the checker -------------------------------------------------------------------------------------------
class Unmet(Document):
    """What an evaluation leaves unmet: the metrics of the KPI objectives whose target it does not
    reach, and the metrics of the guards that do not hold (an in-task guard it breaks; a deployment
    limit, which no evaluation measures).
    """

    objectives: list[Text] = []
    guards: list[Text] = []


class CheckResult(OpenDocument):
    """The ``kpi-checker`` result (the verdict): what is unmet after an evaluation (``branch``:
    ``vocab.Branch``; ``unmet``: the objectives and guards by metric), and why.
    """

    branch: Branch
    reasons: list[str] = []
    unmet: Unmet = Unmet()


# The kinds tao-khai registers a component of without its own schemas, each with its (request,
# result) models. A gear's kinds are not here: its components carry their schemas.
KINDS = {
    ComponentKind.CHECKPOINT_SELECTOR: (CheckpointChoiceRequest, CheckpointChoice),
    ComponentKind.KPI_CHECKER: (GearRequest, CheckResult),
}


@lru_cache(maxsize=None)
def _schemas(kind: ComponentKind | str) -> tuple[dict[str, Any], dict[str, Any]]:
    """The (request, result) JSON Schemas of ``kind``, built once."""
    request, result = KINDS[ComponentKind(kind)]
    return json_schema(request), json_schema(result)


def kind_schemas(kind: ComponentKind | str) -> tuple[dict[str, Any], dict[str, Any]]:
    """(request, result) JSON Schemas of a kind of ``KINDS`` (fresh copies). ``ValueError`` naming
    a kind that has no contract here: a gear's kind, whose schemas its ``components.yaml`` carries.
    """
    if kind not in {member.value for member in KINDS}:
        raise ValueError(
            f"No contract for component kind {str(kind)!r} in tao-khai: the kinds are"
            f" {sorted(member.value for member in KINDS)}; a gear's component carries its own schemas"
        )
    return deepcopy(_schemas(str(kind)))
