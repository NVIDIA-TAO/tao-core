# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The CV document models, one module per document family. ``SCHEMAS`` names every published one;
``export_schemas`` writes them as self-contained JSON Schema files.
"""

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from khai.core.cv.document import Document, OpenDocument, Versioned
from khai.core.cv.schema.common import Budget, CacheRef
from khai.core.cv.schema.components import (
    KINDS,
    Component,
    ComponentDescriptor,
    ComponentSchemas,
    kind_schemas,
)
from khai.core.cv.schema.decisions import (
    DECISION_POINTS,
    DecideRequest,
    DecideResult,
    PendingDecision,
)
from khai.core.cv.schema.events import EVENT_PAYLOADS, RunEvent
from khai.core.cv.schema.export import ExportMetadata, parse_export_metadata, read_export
from khai.core.cv.schema.gears import GearRequest, GearResult
from khai.core.cv.schema.graph import Condition, GraphStep, Link, StepGraph, StopRule
from khai.core.cv.schema.memory import ExperienceRecord, MemoryHit, MemoryQuery
from khai.core.cv.schema.methods import MethodInfo, MethodSpec
from khai.core.cv.schema.metrics import MetricDefinition
from khai.core.cv.schema.mining import MiningScores
from khai.core.cv.schema.packs import (
    CONTRACT_VERSION,
    JOB_FILE,
    LAYOUT,
    RESULT_FILE,
    WORKER_MODULE,
    ModelMetadata,
    PackJob,
    PackManifest,
    PackResult,
)
from khai.core.cv.schema.plan import (
    RUN_DIGEST_FIELDS,
    Agreement,
    AgreementChanges,
    Decision,
    ExperimentDefinition,
    Goal,
    Pins,
    PlanRevision,
    RunModel,
    RunModelConfig,
    RunSpec,
    agreement_at,
    run_digest,
)
from khai.core.cv.schema.reports import RunResult
from khai.core.cv.schema.request import Request, canonical_role, workflow_id
from khai.core.cv.schema.scorers import ScorerBundle
from khai.core.cv.schema.tasks import TaskProfile
from khai.core.cv.schema.workflow import Deployment, SearchSpace, Step, Workflow, WorkflowRef
from khai.core.cv.validation import json_schema, schema_documents

# Published name -> model. ``python -m khai.core.cv schemas --out DIR`` writes each as ``<name>.json``.
SCHEMAS = {
    "request.v1": Request,
    "experiment-definition.v1": ExperimentDefinition,
    "workflow.v1": Workflow,
    "workflow-ref.v1": WorkflowRef,
    "run-spec.v1": RunSpec,
    "cache-ref.v1": CacheRef,
    "plan.v1": PlanRevision,
    "step-graph.v1": StepGraph,
    "method-spec.v1": MethodSpec,
    "method-info.v1": MethodInfo,
    "mining-scores.v1": MiningScores,
    "metric-definition.v1": MetricDefinition,
    "pack-manifest.v1": PackManifest,
    "model-metadata.v1": ModelMetadata,
    "pack-job.v1": PackJob,
    "pack-result.v1": PackResult,
    "run-event.v1": RunEvent,
    "run-result.v1": RunResult,
    "gear-request.v1": GearRequest,
    "gear-result.v1": GearResult,
    **{f"decision-{point.value.replace('_', '-')}.v1": model for point, model in DECISION_POINTS.items()},
    "decide-request.v1": DecideRequest,
    "decide-result.v1": DecideResult,
    "experience-record.v1": ExperienceRecord,
    "memory-query.v1": MemoryQuery,
    "memory-hit.v1": MemoryHit,
    "export-metadata.v1": ExportMetadata,
    "task-contract.v1": TaskProfile,
    "scorer-bundle.v1": ScorerBundle,
}


# Fields only a request has (a request and an experiment definition are both version 1; their fields tell them
# apart).
_REQUEST_ONLY = frozenset(Request.model_fields) - frozenset(ExperimentDefinition.model_fields)


def is_request(payload: dict) -> bool:
    """True for a CV request, False for an experiment definition."""
    return bool(_REQUEST_ONLY & set(payload))


def export_schemas(
    directory: str | os.PathLike[str], described: Mapping[str, dict[str, Any]] | None = None
) -> list[str]:
    """Write core and optional described-image schemas; an image cannot override a core schema."""
    documents = schema_documents(described or {}, "described schemas")
    repeated = sorted(set(documents) & set(SCHEMAS))
    if repeated:
        raise ValueError(f"An image cannot override core schema {repeated[0]!r}")
    documents = {**{name: {"$id": f"khai.cv.{name}", **json_schema(model)}
                    for name, model in SCHEMAS.items()}, **documents}
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    for name, schema in documents.items():
        (target / f"{name}.json").write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n")
    return sorted(documents)


__all__ = [
    "is_request",
    "SCHEMAS",
    "export_schemas",
    "CacheRef",
    "Document",
    "OpenDocument",
    "Versioned",
    "KINDS",
    "Component",
    "ComponentDescriptor",
    "ComponentSchemas",
    "kind_schemas",
    "DECISION_POINTS",
    "DecideRequest",
    "DecideResult",
    "PendingDecision",
    "EVENT_PAYLOADS",
    "RunEvent",
    "ExportMetadata",
    "parse_export_metadata",
    "read_export",
    "Condition",
    "GearRequest",
    "GearResult",
    "GraphStep",
    "Link",
    "StepGraph",
    "StopRule",
    "ExperienceRecord",
    "MemoryHit",
    "MemoryQuery",
    "MethodInfo",
    "MethodSpec",
    "MiningScores",
    "CONTRACT_VERSION",
    "JOB_FILE",
    "LAYOUT",
    "RESULT_FILE",
    "WORKER_MODULE",
    "PackJob",
    "PackManifest",
    "ModelMetadata",
    "PackResult",
    "RUN_DIGEST_FIELDS",
    "Agreement",
    "AgreementChanges",
    "Budget",
    "Decision",
    "ExperimentDefinition",
    "Goal",
    "Pins",
    "PlanRevision",
    "RunModel",
    "RunModelConfig",
    "RunSpec",
    "agreement_at",
    "run_digest",
    "RunResult",
    "Request",
    "canonical_role",
    "workflow_id",
    "Deployment",
    "SearchSpace",
    "Step",
    "Workflow",
    "WorkflowRef",
]
