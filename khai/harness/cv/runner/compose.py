# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The runner's default registries: every model of the catalog, and the components a graph can name.

The working components run as Jobs (``runner.operations.OperationComponent``: the request goes to
``khai-op run`` in the operation container, the result comes back): each model's analyzer, the
pool check, the synthetic-data generator, the model-gear work and every bound model's operations
(``mine`` too, for a model that declares it). The runner adds its own decisions in-process (routing,
the iteration settings, the accumulated selection, checkpoint choice, the NAS controller).
What each kind of Job takes, gives and decides with is in ``khai.harness.cv.contracts``.
"""

from collections.abc import Iterable

from khai.core.cv.defaults import load as load_defaults
from khai.core.cv.schema import ComponentDescriptor
from khai.core.cv.vocab import (
    COMPONENT_VERSION,
    DEFT_OPERATIONS,
    ComponentKind,
    Operation,
    operation_component,
)
from khai.harness.cv.contracts import (
    ANALYZER_USES,
    JOB_COMPONENTS,
    OPERATION_KINDS,
    OPERATION_USES,
    operation_schemas,
)
from khai.harness.cv.registries.models import (
    BindingRequest,
    ModelBinding,
    ModelRegistry,
    catalog_specs,
)
from khai.harness.cv.runner import gears
from khai.harness.cv.runner.engine.components import ComponentRegistry
from khai.harness.cv.runner.operations import OperationComponent, Target


def default_models() -> ModelRegistry:
    """Every built-in model of the khai.core catalog."""
    return ModelRegistry(catalog_specs(), defaults=load_defaults())


def default_registry(models: ModelRegistry | None = None) -> ComponentRegistry:
    """All reusable components except model operations, which need a binding: each model's analyzer,
    ``JOB_COMPONENTS`` as Jobs, and the runner's decisions.
    """
    models = models if models is not None else default_models()
    registry = ComponentRegistry()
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
    for component, (kind, operation, description, uses) in JOB_COMPONENTS.items():
        registry.register(
            OperationComponent(
                ComponentDescriptor(
                    id=component, version=COMPONENT_VERSION, kind=kind, description=description
                ),
                Target(operation, uses=uses),
            )
        )
    gears.register_decisions(registry)  # the runner's own decisions, in-process
    return registry


def register_operations(
    registry: ComponentRegistry, binding: ModelBinding, operations: Iterable[str] = DEFT_OPERATIONS
) -> None:
    """Register the bound model's operations (predict, evaluate, train, export, mine), each one a Job on
    its binding.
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
