# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The CV document models, one module per document family. ``SCHEMAS`` names every published one;
``export_schemas`` writes them as self-contained JSON Schema files.
"""

import json
import os
from pathlib import Path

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
    ParetoPickDecision,
    RoutingDecision,
    SearchSpaceDecision,
    StudentsDecision,
)
from khai.core.cv.schema.deploy import EngineMetadata, parse_engine_metadata
from khai.core.cv.schema.events import EVENT_PAYLOADS, RunEvent
from khai.core.cv.schema.export import ExportMetadata, parse_export_metadata
from khai.core.cv.schema.gears import DataGearRequest, DataGearResult, ModelGearRequest, ModelGearResult
from khai.core.cv.schema.graph import Condition, GraphStep, Link, StepGraph, StopRule
from khai.core.cv.schema.memory import ExperienceRecord, MemoryHit, MemoryQuery
from khai.core.cv.schema.methods import MethodInfo, MethodSpec
from khai.core.cv.schema.mining import ImageMiningRequest, MiningResult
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
from khai.core.cv.schema.reports import GapReport, RootCauseReport, RunManifest, RunResult, SearchReport
from khai.core.cv.schema.request import Request, canonical_role, workflow_id
from khai.core.cv.schema.workflow import Deployment, SearchSpace, SelectionPolicy, Step, Workflow, WorkflowRef
from khai.core.cv.validation import json_schema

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
    "image-mining-request.v1": ImageMiningRequest,
    "mining-result.v1": MiningResult,
    "pack-manifest.v1": PackManifest,
    "model-metadata.v1": ModelMetadata,
    "pack-job.v1": PackJob,
    "pack-result.v1": PackResult,
    "run-event.v1": RunEvent,
    "run-result.v1": RunResult,
    "run-manifest.v1": RunManifest,
    "gap-report.v1": GapReport,
    "root-cause-report.v1": RootCauseReport,
    "search-report.v1": SearchReport,
    "data-gear-request.v1": DataGearRequest,
    "data-gear-result.v1": DataGearResult,
    "model-gear-request.v1": ModelGearRequest,
    "model-gear-result.v1": ModelGearResult,
    **{f"decision-{point.value.replace('_', '-')}.v1": model for point, model in DECISION_POINTS.items()},
    "experience-record.v1": ExperienceRecord,
    "memory-query.v1": MemoryQuery,
    "memory-hit.v1": MemoryHit,
    "export-metadata.v1": ExportMetadata,
    "engine-metadata.v1": EngineMetadata,
}


# Fields only a request has (a request and an experiment definition are both version 1; their fields tell them
# apart).
_REQUEST_ONLY = frozenset(Request.model_fields) - frozenset(ExperimentDefinition.model_fields)


def is_request(payload: dict) -> bool:
    """True for a CV request, False for an experiment definition."""
    return bool(_REQUEST_ONLY & set(payload))


def export_schemas(directory: str | os.PathLike[str]) -> list[str]:
    """Write every published schema as ``<name>.json`` (self-contained JSON Schema) and return the names."""
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    for name, model in SCHEMAS.items():
        schema = {"$id": f"khai.cv.{name}", **json_schema(model)}
        (target / f"{name}.json").write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n")
    return sorted(SCHEMAS)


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
    "ParetoPickDecision",
    "RoutingDecision",
    "SearchSpaceDecision",
    "StudentsDecision",
    "EVENT_PAYLOADS",
    "RunEvent",
    "ExportMetadata",
    "parse_export_metadata",
    "parse_engine_metadata",
    "DataGearRequest",
    "DataGearResult",
    "ModelGearRequest",
    "ModelGearResult",
    "Condition",
    "GraphStep",
    "Link",
    "StepGraph",
    "StopRule",
    "ExperienceRecord",
    "MemoryHit",
    "MemoryQuery",
    "MethodInfo",
    "MethodSpec",
    "ImageMiningRequest",
    "MiningResult",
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
    "GapReport",
    "RootCauseReport",
    "RunManifest",
    "RunResult",
    "SearchReport",
    "Request",
    "canonical_role",
    "workflow_id",
    "Deployment",
    "SearchSpace",
    "SelectionPolicy",
    "Step",
    "Workflow",
    "WorkflowRef",
]
