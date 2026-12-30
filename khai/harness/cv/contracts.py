# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the Jobs of the CV worker images take, what they give, and what their work decides with.

A Job runs one operation. Most operations run a *component*: a part of the worker with a request and a result
of its own, whose forms khai.core defines (``khai.core.cv.schema.kind_schemas``). The data-set services
(``snapshot``, ``check_disjoint``) have none. ``contract`` finds the three facts of a Job by its operation and
its component.
"""

import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from khai.core.cv.resolved import EMBEDDING_SPACE, POOL, SCORING, Uses
from khai.core.cv.schema import ComponentSchemas, kind_schemas
from khai.core.cv.schema.common import Ref
from khai.core.cv.schema.components import EngineMeasureRequest
from khai.core.cv.validation import canonical_json, json_schema
from khai.core.cv.vocab import ComponentId, ComponentKind, Module, Operation, operation_component
from khai.core.errors import ValidationError
from khai.core.validation import validate_json
from khai.core.workflow.problems import problems
from khai.harness.cv.mining import METHODS, configuration_schema
from khai.harness.cv.registries.models import ModelSpec
from khai.harness.cv.registries.tasks import default_tasks

# component -> (contract kind, the operation whose Job does its work, description, the decision values it
# uses)
JOB_COMPONENTS = {
    ComponentId.GENERATOR: (
        ComponentKind.GENERATOR,
        Operation.GENERATE,
        "Generate synthetic training rows for the failure groups a round routes to generation.",
        Uses((Module.SYNTHETIC,)),
    ),
    ComponentId.POOL_CHECKER: (
        ComponentKind.CHECKER,
        Operation.PROFILE,
        "Count unused annotated sample identities before proxy diagnosis.",
        Uses(values=(POOL,)),
    ),
    ComponentId.DEPLOYMENT_CHECKER: (
        ComponentKind.DEPLOYMENT_CHECKER,
        Operation.MEASURE,
        ComponentKind.DEPLOYMENT_CHECKER.value,
        Uses((Module.MEASURE,)),
    ),
    ComponentId.DISTILLER: (
        ComponentKind.DISTILLER,
        Operation.DISTILL,
        ComponentKind.DISTILLER.value,
        Uses((Module.DISTILL,)),
    ),
    ComponentId.STUDENT_EVALUATOR: (
        ComponentKind.STUDENT_EVALUATOR,
        Operation.MEASURE,
        ComponentKind.STUDENT_EVALUATOR.value,
        Uses((Module.MEASURE,), (SCORING,)),
    ),
    ComponentId.QUANTIZER: (
        ComponentKind.QUANTIZER,
        Operation.QUANTIZE,
        ComponentKind.QUANTIZER.value,
        Uses((Module.QUANTIZE,)),
    ),
    ComponentId.GRAPH_EDITOR: (
        ComponentKind.GRAPH_EDITOR,
        Operation.EDIT_GRAPH,
        ComponentKind.GRAPH_EDITOR.value,
        Uses((Module.EDIT_GRAPH,)),
    ),
    ComponentId.PLUGIN_BUILDER: (
        ComponentKind.PLUGIN_BUILDER,
        Operation.BUILD_PLUGIN,
        ComponentKind.PLUGIN_BUILDER.value,
        Uses((Module.BUILD_PLUGIN,)),
    ),
    ComponentId.COMPILER: (
        ComponentKind.COMPILER,
        Operation.COMPILE,
        ComponentKind.COMPILER.value,
        Uses((Module.COMPILE,)),
    ),
    ComponentId.ENGINE_RUNNER: (
        ComponentKind.ENGINE_RUNNER,
        Operation.RUN_ENGINE,
        ComponentKind.ENGINE_RUNNER.value,
        Uses((Module.RUN_ENGINE,)),
    ),
    ComponentId.ENGINE_PROFILER: (
        ComponentKind.ENGINE_PROFILER,
        Operation.PROFILE_ENGINE,
        ComponentKind.ENGINE_PROFILER.value,
        Uses((Module.PROFILE_ENGINE,)),
    ),
    ComponentId.KERNEL_PROFILER: (
        ComponentKind.KERNEL_PROFILER,
        Operation.PROFILE_KERNELS,
        ComponentKind.KERNEL_PROFILER.value,
        Uses((Module.PROFILE_KERNELS,)),
    ),
}
ANALYZER_USES = Uses((Module.GAP_ANALYSIS,))
# model operation -> the decision values its Job uses (predict and evaluate score with the task's
# protocol)
OPERATION_USES = {
    Operation.PREDICT: Uses(values=(SCORING,)),
    Operation.EVALUATE: Uses(values=(SCORING,)),
    Operation.TRAIN: Uses(),
    Operation.EXPORT: Uses(),
    # the native mine flow analyzes the proxy first (its gap analysis and scoring) when the round's
    # analysis is not given, then mines in the model's own embedding space
    Operation.MINE: Uses((Module.MINING, Module.GAP_ANALYSIS), (SCORING, EMBEDDING_SPACE)),
}
OPERATION_KINDS = {
    Operation.PREDICT: ComponentKind.INFERENCER,
    Operation.EVALUATE: ComponentKind.EVALUATOR,
    Operation.TRAIN: ComponentKind.TRAINER,
    Operation.EXPORT: ComponentKind.EXPORTER,
    Operation.MINE: ComponentKind.ENHANCER,
}
_REF, _OBJECT, _TEXT = json_schema(Ref), {"type": "object"}, {"type": "string", "minLength": 1}
# A bound model's ``mine`` request: the checkpoint whose proxy failures seed it, the pool, the held-out
# roles, the iteration's mining params, the ids mined before and the round's analysis: the gap report
# the analyze step saved, the route step's result (its mining seeds) and the analyzed evaluation's proxy
# embeddings (when it has them). A request without them analyzes the proxy itself.
MINE_REQUEST_SCHEMA = {
    "type": "object",
    "required": ["schema_version", "checkpoint", "proxy", "pool", "heldout", "configuration", "exclude"],
    "additionalProperties": False,
    "properties": {
        "schema_version": {"type": "integer", "minimum": 1},
        "checkpoint": _REF,
        "proxy": _REF,
        "pool": _REF,
        "heldout": {"type": "array", "items": _REF},
        "configuration": {"anyOf": [configuration_schema(method) for method in METHODS]},
        "exclude": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
        "report": _REF,
        "routing": {"type": "object"},
        "embeddings": {"anyOf": [_REF, {"type": "null"}]},
    },
}


@dataclass(frozen=True)
class Contract:
    """The form of a Job's ``request`` and of its ``result``, as JSON Schemas, and the decision values that
    its work ``uses``."""

    request: Mapping[str, Any]
    result: Mapping[str, Any]
    uses: Uses = Uses()


# The data-set services: no model, no component. The request is the whole of the Job's options.
SERVICES = {
    Operation.SNAPSHOT: Contract(
        {
            "type": "object",
            "required": ["location", "role", "format"],
            "additionalProperties": False,
            "properties": {"location": _TEXT, "role": _TEXT, "format": _TEXT},
        },
        {
            "type": "object",
            "required": ["dataset", "profile"],
            "properties": {"dataset": _REF, "profile": _OBJECT},
        },
    ),
    Operation.CHECK_DISJOINT: Contract(
        {
            "type": "object",
            "required": ["datasets", "format"],
            "additionalProperties": False,
            "properties": {
                "datasets": {"type": "object", "minProperties": 1, "additionalProperties": _REF},
                "format": _TEXT,
            },
        },
        {"type": "object", "additionalProperties": _OBJECT},
    ),
}


def contract(operation: str, component: str | None, spec: ModelSpec | None = None) -> Contract | None:
    """The contract of the Jobs that run ``component`` (None: a data-set service) as ``operation`` for the
    model ``spec`` (None: a Job that has no model); None when the worker images have no such component."""
    if component is None:
        return SERVICES.get(operation)
    if component in JOB_COMPONENTS:
        kind, does, _, uses = JOB_COMPONENTS[component]
        request, result = kind_schemas(kind)
        if component == ComponentId.DEPLOYMENT_CHECKER:  # its kind takes any request, but the worker does not
            request = json_schema(EngineMeasureRequest)
        return Contract(request, result, uses) if operation == does else None
    if spec is None:
        return None
    if operation == Operation.ANALYZE and component == spec.analyzer:
        return Contract(*kind_schemas(ComponentKind.ANALYZER), ANALYZER_USES)
    if operation in OPERATION_USES and component == operation_component(operation, spec.id):
        schemas = operation_schemas(operation, spec)
        return Contract(schemas.input, schemas.output, OPERATION_USES[operation])
    return None


def metric_schema(spec: ModelSpec) -> dict[str, Any]:
    """The evaluator's metrics schema with the task-declared bounds of each metric."""
    properties = {}
    for key in spec.metrics:
        low, high = default_tasks().metric(spec.task_profile, key)["bounds"]
        properties[key] = {
            "type": "number",
            **({"minimum": low} if low is not None else {}),
            **({"maximum": high} if high is not None else {}),
        }
    return {
        "type": "object",
        "required": list(spec.metrics),
        "additionalProperties": False,
        "properties": properties,
    }


def operation_schemas(operation: str, spec: ModelSpec) -> ComponentSchemas:
    """The khai.core contract of one model operation; the evaluator's is narrowed to its task's
    metrics and bounds.
    """
    inputs, outputs = kind_schemas(OPERATION_KINDS[operation])
    if operation == Operation.MINE:
        inputs = deepcopy(MINE_REQUEST_SCHEMA)
    if operation == Operation.EVALUATE:
        outputs["properties"]["metrics"] = metric_schema(spec)
    return ComponentSchemas(inputs, outputs)


def without_empty(value: Any, schema: Mapping[str, Any]) -> Any:
    """``value`` without the optional fields that are null. A program of the worker images may write null for
    a field that has no value; by its contract the field is left out then."""
    if isinstance(value, Mapping):
        fields, needed = schema.get("properties") or {}, schema.get("required") or ()
        return {
            name: without_empty(one, fields.get(name) or {})
            for name, one in value.items()
            if one is not None or name not in fields or name in needed
        }
    if isinstance(value, (list, tuple)):
        return [without_empty(one, schema.get("items") or {}) for one in value]
    return value


def check_json(value: Any, schema: Mapping[str, Any], name: str) -> None:
    """``value`` (as the JSON it travels as) against ``schema``. A ``ValidationError`` otherwise, which names
    ``name`` and the first place that is wrong.
    """
    document = json.loads(canonical_json(value))
    try:
        validate_json(document, schema)
    except ValidationError as error:
        text = next(iter(problems(document, schema)), error.message)
        raise ValidationError(error.code, f"Invalid {name}: {text}", error.detail) from error


__all__ = [
    "ANALYZER_USES",
    "JOB_COMPONENTS",
    "MINE_REQUEST_SCHEMA",
    "OPERATION_KINDS",
    "OPERATION_USES",
    "SERVICES",
    "Contract",
    "check_json",
    "contract",
    "metric_schema",
    "operation_schemas",
    "without_empty",
]
