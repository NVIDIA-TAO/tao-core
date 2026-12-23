# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The schema-checked ComponentRegistry the engine invokes steps through (contracts: the schemas a
component is registered with — a declared component's own (``runner.declared``), else its kind's
in ``khai.core.cv.schema.KINDS``).

Graphs name components; nothing else runs. The components that do work run as Jobs
(``runner.operations.OperationComponent``; the work is khai.op's ``core/runtime``); the runner's own
components are pure decisions (the KPI & Config checker, the checkpoint choice). A gear's kind has
no contract here: its component is registered with the schemas its ``components.yaml`` declares.
"""

from collections.abc import Callable, Mapping
from copy import deepcopy
from threading import RLock
from typing import Any

from jsonschema import Draft202012Validator

from khai.core.cv.schema import KINDS, Component, ComponentDescriptor, kind_schemas
from khai.core.cv.schema.components import ComponentSchemas
from khai.core.cv.schema.decisions import resolve_markers
from khai.core.cv.validation import check_json, digest
from khai.core.cv.vocab import COMPONENT_VERSION

__all__ = ["Component", "ComponentDescriptor", "ComponentRegistry", "ComponentSchemas", "check_json"]


# The reprs of schemas already found valid (repr keeps types apart: a tuple is not a JSON array).
_VALID_SCHEMAS: set[str] = set()


def _check_schema(schema: Mapping[str, Any]) -> None:
    """A valid JSON Schema (draft 2020-12). Checking against the meta-schema is slow and every
    registry registers the same kind contracts, so a schema that passed once is not checked again; an
    invalid one raises every time.
    """
    key = repr(schema)
    if key not in _VALID_SCHEMAS:
        Draft202012Validator.check_schema(schema)
        _VALID_SCHEMAS.add(key)


class ComponentRegistry:
    """Components by ``(id, version)`` with their input and output schemas, and schema-checked
    invocation (the engine invokes every step through ``invoke``). Thread-safe; a component is created
    by its factory on first use.
    """

    def __init__(self) -> None:
        self._components = {}
        self._entries = {}
        self._lock = RLock()

    def register(self, component: Component, schemas: ComponentSchemas = ComponentSchemas()) -> None:
        """Register one component instance with its schemas."""
        self.register_factory(component.descriptor, lambda: component, schemas)

    def register_factory(
        self,
        info: ComponentDescriptor,
        factory: Callable[[], Component],
        schemas: ComponentSchemas = ComponentSchemas(),
    ) -> None:
        """Register a component's descriptor and lazy ``factory`` (nothing is created here). Schemas may
        specialize a kind; a known kind's defaults are the khai.core contract (``kind_schemas``).
        ``ValueError`` for an incomplete descriptor, a new kind without both schemas, or an ``(id,
        version)`` already registered.
        """
        if not info.id or not info.version or not info.kind or not callable(factory):
            raise ValueError("Component needs identity, version, kind and a factory")
        defaults = (
            dict(zip(("input", "output"), kind_schemas(info.kind)))
            if info.kind in {k.value for k in KINDS}
            else {}
        )
        spec = {
            "input": deepcopy(schemas.input if schemas.input is not None else defaults.get("input")),
            "output": deepcopy(schemas.output if schemas.output is not None else defaults.get("output")),
        }
        if any(s is None for s in spec.values()):
            raise ValueError("A new component kind requires input and output schemas")
        for schema in spec.values():
            _check_schema(schema)
        key = (info.id, info.version)
        with self._lock:
            if key in self._entries:
                raise ValueError(f"Component already registered: {key}")
            self._entries[key] = (info, factory, spec)

    def register_function(
        self,
        info: ComponentDescriptor,
        function: Callable[[dict[str, Any]], dict[str, Any]],
        schemas: ComponentSchemas = ComponentSchemas(),
    ) -> None:
        """Register an ordinary request -> result Python callable (schemas default to its kind's
        contract).
        """

        class FunctionComponent:
            """``function`` as a component with the descriptor ``info``."""

            descriptor = info

            def invoke(self, request):
                """``function``'s result for ``request``."""
                return function(request)

        self.register(FunctionComponent(), schemas)

    def registered(self, component_id: str, version: str = COMPONENT_VERSION) -> bool:
        """Whether ``(component_id, version)`` is registered."""
        with self._lock:
            return (component_id, version) in self._entries

    def describe(self, component_id: str, version: str = COMPONENT_VERSION) -> dict[str, Any]:
        """One component version's descriptor and schemas."""
        try:
            info, _, spec = self._entries[(component_id, version)]
        except KeyError:
            raise ValueError(f"Unknown component/version: {component_id}@{version}") from None
        return {
            "id": info.id,
            "version": info.version,
            "kind": info.kind,
            "task_profiles": list(info.task_profiles),
            "description": info.description,
            "binding_digest": info.binding_digest,
            "input_schema": deepcopy(spec["input"]),
            "output_schema": deepcopy(spec["output"]),
        }

    def list(self) -> list[dict[str, Any]]:
        """Every registered component's description."""
        return [self.describe(*key) for key in sorted(self._entries)]

    def invoke(
        self, component: str | tuple[str, str], request: Mapping[str, Any], context: Any = None
    ) -> Any:
        """Validate the request, invoke ``component`` (an id at ``COMPONENT_VERSION``, or ``(id,
        version)``) with ``context`` when it needs one (``invoke_with_context``), and validate its
        result; a copy of the result. ``ValidationError`` for a request or result outside its schema,
        ``ValueError`` for a task profile the component does not serve or a missing context.
        """
        component_id, version = (
            (component, COMPONENT_VERSION) if isinstance(component, str) else component
        )
        info = self.describe(component_id, version)
        request = deepcopy(request)
        digest(request)  # Enforce the JSON boundary, including finite numbers.
        # A decide request's input may carry {$context:} markers (RunContext members the Job's
        # image resolves); check the input with them resolved (``schema.decisions``).
        checked = request
        run_context = getattr(context, "run_context", None) if context is not None else None
        if run_context is not None:
            checked = resolve_markers(request, context.artifacts.read_json(run_context))
        check_json(checked, info["input_schema"], "component request")
        if (
            info["task_profiles"]
            and "task_profile" in request
            and request["task_profile"] not in info["task_profiles"]
        ):
            raise ValueError("Component does not support the requested task")
        instance = self._instance(component_id, version)
        if hasattr(instance, "invoke_with_context"):
            if context is None:
                raise ValueError(
                    "This component requires an InvocationContext for local artifacts/workspace"
                )
            result = instance.invoke_with_context(request, context)
        else:
            result = instance.invoke(request)
        digest(result)
        check_json(result, info["output_schema"], "component result")
        return deepcopy(result)

    def _instance(self, component_id: str, version: str) -> Component:
        """The component, created by its factory on first use (lazy registration)."""
        key = (component_id, version)
        with self._lock:
            if key not in self._components:
                component = self._entries[key][1]()
                if component.descriptor != self._entries[key][0]:
                    raise ValueError("Factory descriptor differs from its registration")
                self._components[key] = component
            return self._components[key]
