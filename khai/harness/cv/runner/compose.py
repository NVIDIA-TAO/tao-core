# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The runner's default registries: every model of the catalog, and the components a graph can name.

The working components run as Jobs (``runner.operations.OperationComponent``: the request goes to
``khai-op run`` in the operation container, the result comes back): each model's analyzer, the
annotated-pool selector, the pool check, the model-gear work and every bound model's operations
(``mine`` too, for a model that declares it). The runner adds its own decisions in-process (routing,
the iteration settings, the accumulated selection, checkpoint choice, the NAS controller).
``JOB_COMPONENTS`` maps each fixed Job component to its contract kind, the operation that runs it, its
description and its ``Uses``: the gear module whose method does its work and the decision values
(``khai.core.cv.resolved``) its Jobs carry (``Target.uses``).
"""

from collections.abc import Iterable
from copy import deepcopy
from typing import Any

from khai.core.cv.defaults import load as load_defaults
from khai.core.cv.resolved import POOL, SCORING, Uses
from khai.core.cv.schema import ComponentDescriptor, ComponentSchemas, kind_schemas
from khai.core.cv.schema.common import Ref
from khai.core.cv.schema.methods.mining import HybridMiningParams
from khai.core.cv.validation import json_schema
from khai.core.cv.vocab import (
    COMPONENT_VERSION,
    DEFT_OPERATIONS,
    ComponentId,
    ComponentKind,
    Module,
    Operation,
    operation_component,
)
from khai.harness.cv.registries.models import (
    BindingRequest,
    ModelBinding,
    ModelRegistry,
    ModelSpec,
    catalog_specs,
)
from khai.harness.cv.registries.tasks import default_tasks
from khai.harness.cv.runner.decisions.common import register_checkers
from khai.harness.cv.runner.decisions.data_gear import FailureRouter, IterationSettings
from khai.harness.cv.runner.decisions.model_gear.nas import register_model_gear
from khai.harness.cv.runner.engine.components import ComponentRegistry
from khai.harness.cv.runner.operations import OperationComponent, Target
from khai.harness.cv.runner.selections import AccumulatedSelection

# component -> (contract kind, the operation whose Job does its work, description, the decision values it
# uses)
JOB_COMPONENTS = {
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
    ComponentId.COMPILER: (
        ComponentKind.COMPILER,
        Operation.COMPILE,
        ComponentKind.COMPILER.value,
        Uses((Module.COMPILE,)),
    ),
}
ANALYZER_USES, SELECTOR_USES = Uses((Module.GAP_ANALYSIS,)), Uses((Module.MINING,))
# model operation -> the decision values its Job uses (predict and evaluate score with the task's
# protocol)
OPERATION_USES = {
    Operation.PREDICT: Uses(values=(SCORING,)),
    Operation.EVALUATE: Uses(values=(SCORING,)),
    Operation.TRAIN: Uses(),
    # the native mine flow analyzes the proxy first (its gap analysis and scoring), then mines
    Operation.MINE: Uses((Module.MINING, Module.GAP_ANALYSIS), (SCORING,)),
}
SELECTOR_DESCRIPTION = (
    "Select unchanged annotated pool rows by pinned embedding cosine similarity; exclude previously "
    "trained rows."
)
OPERATION_KINDS = {
    Operation.PREDICT: ComponentKind.INFERENCER,
    Operation.EVALUATE: ComponentKind.EVALUATOR,
    Operation.TRAIN: ComponentKind.TRAINER,
    Operation.MINE: ComponentKind.ENHANCER,
}
_REF = json_schema(Ref)
# A bound model's ``mine`` request: the checkpoint whose proxy failures seed it, the pool, the held-out
# roles, the iteration's ``hybrid_mining`` params and the ids mined before.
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
        "configuration": json_schema(HybridMiningParams),
        "exclude": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
    },
}


def default_models() -> ModelRegistry:
    """Every built-in model of the khai.core catalog."""
    return ModelRegistry(catalog_specs(), defaults=load_defaults())


def default_registry(models: ModelRegistry | None = None) -> ComponentRegistry:
    """All reusable components except model operations, which need a binding: each model's analyzer,
    the pool selector and ``JOB_COMPONENTS`` as Jobs, and the runner's decisions.
    """
    models = models if models is not None else default_models()
    registry = ComponentRegistry()
    profiles = tuple(sorted({models.get(model).task_profile for model in models.ids()}))
    for model in models.ids():
        spec = models.get(model)
        registry.register(
            OperationComponent(
                ComponentDescriptor(
                    id=spec.analyzer,
                    version=COMPONENT_VERSION,
                    kind=ComponentKind.ANALYZER,
                    task_profiles=(spec.task_profile,),
                ),
                Target(Operation.ANALYZE, None, (spec.task_profile,), spec.id, ANALYZER_USES),
            )
        )
    registry.register(
        OperationComponent(
            ComponentDescriptor(
                id=ComponentId.NEIGHBOR_SELECTOR,
                version=COMPONENT_VERSION,
                kind=ComponentKind.ENHANCER,
                task_profiles=profiles,
                description=SELECTOR_DESCRIPTION,
            ),
            Target(Operation.MINE, None, profiles, uses=SELECTOR_USES),
        )
    )
    for component, (kind, operation, description, uses) in JOB_COMPONENTS.items():
        registry.register(
            OperationComponent(
                ComponentDescriptor(
                    id=component, version=COMPONENT_VERSION, kind=kind, description=description
                ),
                Target(operation, uses=uses),
            )
        )
    # the runner's own decisions, in-process
    registry.register(FailureRouter(registry), FailureRouter.schemas)
    registry.register(IterationSettings(), IterationSettings.schemas)
    registry.register(AccumulatedSelection(), AccumulatedSelection.schemas)
    register_checkers(registry)
    register_model_gear(registry)
    return registry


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


def register_operations(
    registry: ComponentRegistry, binding: ModelBinding, operations: Iterable[str] = DEFT_OPERATIONS
) -> None:
    """Register the bound model's operations (predict, evaluate, train, mine), each one a Job on its
    binding.
    """
    for operation in operations:
        descriptor = ComponentDescriptor(
            id=operation_component(operation, binding.model),
            version=COMPONENT_VERSION,
            kind=OPERATION_KINDS[operation],
            task_profiles=(binding.profile,),
            description=f"{Operation(operation).value.capitalize()} using the bound "
            f"{binding.model} pack.",
            binding_digest=binding.fingerprint,
        )
        registry.register(
            OperationComponent(
                descriptor,
                Target(operation, binding, (binding.profile,), uses=OPERATION_USES[operation]),
            ),
            operation_schemas(operation, binding.spec),
        )


def register_model(
    registry: ComponentRegistry, request: BindingRequest, models: ModelRegistry | None = None
) -> ModelBinding:
    """Bind a model (``ModelRegistry.bind``; ``models``: the built-in ones when omitted) and register
    the operations its spec declares, and ``mine`` when its manifest does; the binding.
    """
    binding = (models if models is not None else default_models()).bind(request)
    mines = (Operation.MINE.value,) if Operation.MINE in binding.spec.manifest["operations"] else ()
    register_operations(registry, binding, (*binding.spec.operations, *mines))
    return binding
