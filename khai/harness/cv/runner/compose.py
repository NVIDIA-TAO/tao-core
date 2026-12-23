# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compose the engine's decisions and the components described by installed images.

Bound declarations expand once per catalog model (``model``), or once per model binding
(``binding``). Contracts, kinds and Job value groups belong to the declaring image.
"""

from collections.abc import Iterable
from copy import deepcopy
from typing import Any

from khai.core.cv.defaults import load as load_defaults
from khai.core.cv.resolved import Uses
from khai.core.cv.schema import ComponentDescriptor, ComponentSchemas
from khai.core.cv.vocab import COMPONENT_VERSION, operation_component
from khai.core.cv.workflows.declarations import (
    BOUND_BINDING,
    BOUND_MODEL,
    ComponentDeclaration,
    declarations,
)
from khai.harness.cv.registries.models import (
    EVALUATE_OPERATION,
    BindingRequest,
    ModelBinding,
    ModelRegistry,
    ModelSpec,
    catalog_specs,
)
from khai.harness.cv.registries.tasks import TaskRegistry, default_tasks
from khai.harness.cv.runner.decisions import register_remote_decisions
from khai.harness.cv.runner.declared import OPERATION_KIND, declared_components, register_declared
from khai.harness.cv.runner.engine.components import ComponentRegistry
from khai.harness.cv.runner.operations import OperationComponent, Target
from khai.harness.cv.runner.steps.checker import register_checkers


def default_models() -> ModelRegistry:
    """Every model of the installed catalog."""
    return ModelRegistry(catalog_specs(), defaults=load_defaults())


def default_registry(models: ModelRegistry | None = None) -> ComponentRegistry:
    """The engine's decisions, declared site components and components bound to catalog models."""
    models = models if models is not None else default_models()
    registry = ComponentRegistry()
    declared = declared_components()
    register_checkers(registry)
    register_declared(registry, declared)
    for entry in declared.values():
        if entry.bound == BOUND_MODEL:
            for model in models.ids():
                spec = models.get(model)
                name = f"{entry.operation}.{spec.id}.{spec.task_profile.split('.')[1]}"
                registry.register(
                    OperationComponent(
                        ComponentDescriptor(
                            id=name,
                            version=COMPONENT_VERSION,
                            kind=entry.kind or OPERATION_KIND,
                            task_profiles=(spec.task_profile,),
                        ),
                        Target(entry.operation, None, (spec.task_profile,), spec.id, _uses(entry)),
                    ),
                    ComponentSchemas(entry.request, entry.result),
                )
    register_remote_decisions(registry, declarations().decision_components())
    return registry


def _uses(entry: ComponentDeclaration) -> Uses:
    return Uses(tuple(entry.uses.methods), tuple(entry.uses.values))


def metric_schema(spec: ModelSpec, tasks: TaskRegistry) -> dict[str, Any]:
    """The evaluator's metrics schema with the task-declared bounds of each metric."""
    properties = {}
    for key in spec.metrics:
        low, high = tasks.metric(spec.task_profile, key)["bounds"]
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


def register_operations(
    registry: ComponentRegistry,
    binding: ModelBinding,
    operations: Iterable[str],
    tasks: TaskRegistry | None = None,
) -> None:
    """Register the binding's operations from declared contracts; refuse any undeclared operation."""
    tasks = tasks if tasks is not None else default_tasks()
    entries = {
        entry.operation: entry for entry in declared_components().values() if entry.bound == BOUND_BINDING
    }
    model_operations = {
        entry.operation for entry in declared_components().values() if entry.bound == BOUND_MODEL
    }
    operations = tuple(operations)
    for operation in operations:
        if operation not in entries and operation not in model_operations:
            raise ValueError(
                f"Operation {operation!r} of model {binding.model!r} has no installed"
                " bound component declaration"
            )
    for operation in operations:
        if operation not in entries:
            continue  # Catalog-model components were already registered by default_registry.
        entry = entries[operation]
        result = deepcopy(entry.result)
        if operation == EVALUATE_OPERATION:
            result["properties"]["metrics"] = metric_schema(binding.spec, tasks)
        registry.register(
            OperationComponent(
                ComponentDescriptor(
                    id=operation_component(operation, binding.model),
                    version=COMPONENT_VERSION,
                    kind=entry.kind or OPERATION_KIND,
                    task_profiles=(binding.profile,),
                    description=entry.summary.replace("{model}", binding.model),
                    binding_digest=binding.fingerprint,
                ),
                Target(operation, binding, (binding.profile,), uses=_uses(entry)),
            ),
            ComponentSchemas(deepcopy(entry.request), result),
        )


def register_model(
    registry: ComponentRegistry, request: BindingRequest, models: ModelRegistry | None = None
) -> ModelBinding:
    """Bind a catalog model and register every operation its manifest offers."""
    models = models if models is not None else default_models()
    binding = models.bind(request)
    register_operations(registry, binding, binding.spec.manifest["operations"], tasks=models.tasks)
    return binding
