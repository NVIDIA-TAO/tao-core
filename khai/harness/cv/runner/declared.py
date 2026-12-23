# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The components the installed gear declarations declare (``components.yaml``, spec 5.4): the
repo that runs a component declares it, and the engine registers it from the documents — a
``build`` entry may name it with no row for it in tao-khai.

``register_declared`` adds every declared component to a ``ComponentRegistry`` with the declared
request and result JSON Schemas, which the registry checks on every invocation:

- a component with an ``operation`` is an ``OperationComponent``: one Job of that operation,
  carrying what its ``uses`` names (``khai.core.cv.resolved.Uses``). Bound templates are
  expanded by ``compose`` rather than registered under their template names;
- a component without an ``operation`` is a decision its gear answers in its own image: a
  ``RemoteDecision`` (``runner.decisions``), which sends the decision as one ``decide`` Job to
  the image that registers the component. A name the engine's own decisions hold (the KPI &
  Config checker, keep-best) stays the engine's.
"""

from functools import lru_cache
from typing import Any

from khai.core.cv.resolved import Uses
from khai.core.cv.schema import ComponentDescriptor, ComponentSchemas
from khai.core.cv.vocab import COMPONENT_VERSION, ComponentKind
from khai.core.cv.workflows.declarations import ComponentDeclaration, declarations, register_cache_reset
from khai.harness.cv.runner.decisions import DecisionTarget, RemoteDecision
from khai.harness.cv.runner.engine.components import ComponentRegistry
from khai.harness.cv.runner.operations import OperationComponent, Target

# ``ComponentDescriptor.kind`` of a declared operation component: free text for display; a
# declared decision component uses ``ComponentKind.DECISION`` like every described decision.
OPERATION_KIND = "declared-operation"


@lru_cache(maxsize=1)
def declared_components() -> dict[str, ComponentDeclaration]:
    """Every component the installed declarations declare, by name (each entry checked:
    ``Declarations.components``).
    """
    return {
        name: ComponentDeclaration.parse(spec, f"component {name}")
        for name, spec in declarations().components().items()
    }


register_cache_reset(declared_components.cache_clear)


def _descriptor(name: str, spec: ComponentDeclaration) -> ComponentDescriptor:
    """The registry identity of declared component ``name``."""
    return ComponentDescriptor(
        id=name,
        version=COMPONENT_VERSION,
        kind=spec.kind or (OPERATION_KIND if spec.operation is not None else ComponentKind.DECISION),
        description=spec.summary,
    )


def _component(name: str, spec: ComponentDeclaration, point: str | None) -> Any:
    """The component declared as ``name``: its operation's Job, or a ``RemoteDecision`` asking
    ``point`` (the ``gear.yaml`` decision point that names it, ``None`` when none or several do).
    """
    descriptor = _descriptor(name, spec)
    if spec.operation is None:
        return RemoteDecision(descriptor, DecisionTarget(name, point))
    uses = Uses(tuple(spec.uses.methods), tuple(spec.uses.values))
    return OperationComponent(descriptor, Target(spec.operation, uses=uses))


def register_declared(
    registry: ComponentRegistry, declared: dict[str, ComponentDeclaration]
) -> None:
    """Register every component of ``declared`` with its declared schemas. A decision the registry
    already holds (one of the engine's own: the checker, keep-best) is left as it is;
    ``ValueError`` when an operation component's name is already registered — two things would
    answer one name.
    """
    points = {
        component: decision.point
        for component, decision in declarations().decision_components().items()
    }
    for name, spec in sorted(declared.items()):
        if spec.bound is not None:
            continue
        if registry.registered(name):
            if spec.operation is None:
                continue
            raise ValueError(
                f"Component {name} is declared with operation {spec.operation} and is also"
                " registered in-process by the runner: one name, one component"
            )
        registry.register(
            _component(name, spec, points.get(name)),
            ComponentSchemas(spec.request, spec.result),
        )


__all__ = [
    "OPERATION_KIND",
    "declared_components",
    "register_declared",
]
