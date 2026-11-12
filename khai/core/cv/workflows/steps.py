# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Describe workflow step types and resolve their options, dataset roles and input/output slots."""

import json
from collections.abc import Mapping
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal, Optional, Union

import yaml
from pydantic import Field, TypeAdapter, ValidationError

from khai.core.cv.schema.common import Document, Text, first_error
from khai.core.cv.schema.workflow import Deployment, SearchSpace, SelectionPolicy, SettingRef
from khai.core.cv.validation import json_schema
from khai.core.cv.vocab import (
    ComponentKind,
    DistillMode,
    Gear,
    Operation,
    QuantizedPrecision,
    Role,
    Slot,
    Strategy,
)

STEPS_FILE = Path(__file__).resolve().parent / "data" / "steps.yaml"

_OF_SLOT = "{of}"  # needs / gives: the slot named by option ``of``

_OPTIONAL_SLOT = "?"  # needs / gives suffix: only when option ``data`` names that slot

_DATA_OPTION = "data"  # the option ``roles`` conditions (``data:training``) and ``?`` slots read

STEP_KEYS = frozenset({"step", "id"})  # the keys of a step entry that are not options

TYPES = {
    "boolean": bool,
    "integer": int,
    "number": float,
    "text": Text,
    "texts": list[Text],
    "object": dict,
    "role": Role,
    "roles": list[Role],
    "slot": Slot,
    "data_source": Literal[Slot.SELECTION.value, Role.TRAINING.value],
    "distill_mode": DistillMode,
    "strategy": Strategy,
    "quantized_precision": QuantizedPrecision,
    "deployment": Deployment,
    "search_space": SearchSpace,
    "selection_policy": SelectionPolicy,
}


class OptionSpec(Document):
    """One step option of ``steps.yaml``: its named type (``TYPES``), default, choices and bounds, and whether
    it may be null, bound to a workflow setting (``configurable``) or required.
    """

    type: Literal[tuple(TYPES)]
    default: Optional[object] = None
    choices: Optional[list[str]] = None
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    nullable: bool = False
    configurable: bool = False
    required: bool = False

    def value_type(self) -> Any:
        """The Python type an option value must have (a setting reference allowed when ``configurable``)."""
        base = Literal[tuple(self.choices)] if self.choices else TYPES[self.type]
        if self.minimum is not None or self.maximum is not None:
            base = Annotated[base, Field(ge=self.minimum, le=self.maximum)]
        if self.nullable:
            base = Optional[base]
        return Union[base, SettingRef] if self.configurable else base


class StepType(Document):
    """One step type of ``steps.yaml``: its gear, the component kind it invokes, the model operation it
    spends, its options, the roles it reads and the slots it needs and gives.
    """

    gear: Gear = Gear.DATA_GEAR
    kind: ComponentKind
    operation: Optional[Operation] = None
    summary: Text
    options: dict[str, OptionSpec] = {}
    roles: list[str] = []
    needs: list[str] = []
    gives: list[str] = []

    def check_option(self, name: str, value: Any, where: str) -> None:
        """Validate one option value (strict JSON types); ``ValueError`` prefixed with ``where``."""
        try:
            _adapter(self, name).validate_json(json.dumps(value), strict=True)
        except ValidationError as error:
            raise ValueError(f"{where}: {first_error(error)}") from None

    def describe(self, name: str) -> dict[str, Any]:
        """The catalog entry as plain data (options as JSON Schema with their defaults), for an agent-facing
        listing of the step catalog.
        """
        options = {}
        for key, spec in self.options.items():
            schema = json_schema(spec.value_type())
            options[key] = {**schema, **({"default": spec.default} if spec.default is not None else {})}
        return {
            "id": name,
            "gear": self.gear,
            "kind": self.kind,
            "operation": self.operation,
            "summary": self.summary,
            "options": options,
            "required": [key for key, spec in self.options.items() if spec.required],
            "roles": list(self.roles),
            "needs": list(self.needs),
            "gives": list(self.gives),
        }


_ADAPTERS: dict[tuple[int, str], TypeAdapter] = {}


def _adapter(step_type: StepType, name: str) -> TypeAdapter:
    """The ``TypeAdapter`` that validates option ``name`` of ``step_type``, built once per step type and
    option.
    """
    key = (id(step_type), name)
    if key not in _ADAPTERS:
        _ADAPTERS[key] = TypeAdapter(step_type.options[name].value_type())
    return _ADAPTERS[key]


@lru_cache(maxsize=1)
def steps() -> dict[str, StepType]:
    """Every step type, by name (validated ``steps.yaml``)."""
    raw = yaml.safe_load(STEPS_FILE.read_text())
    try:
        catalog = {name: StepType.model_validate_json(json.dumps(spec)) for name, spec in raw.items()}
    except ValidationError as error:
        raise ValueError(f"Invalid step catalog: {first_error(error)}") from None
    for name, step in catalog.items():
        slots = [slot for slot in [*step.needs, *step.gives] if slot != _OF_SLOT]
        unknown = {slot.rstrip(_OPTIONAL_SLOT) for slot in slots} - set(Slot.values())
        if unknown:
            raise ValueError(f"Step catalog: {name} names unknown slots {sorted(unknown)}")
    return catalog


def step_type(name: str) -> StepType:
    """The catalog entry of a step type; ``ValueError`` naming the known types for an unknown one."""
    try:
        return steps()[name]
    except KeyError:
        raise ValueError(
            f"Unknown step type {name!r}; the catalog has {', '.join(sorted(steps()))}"
        ) from None


def options(step: Mapping[str, Any]) -> dict[str, Any]:
    """A step's options with the catalog defaults filled in (``step`` and ``id`` removed)."""
    declared = step_type(step["step"]).options
    values = {key: deepcopy(spec.default) for key, spec in declared.items() if spec.default is not None}
    values.update({key: deepcopy(value) for key, value in step.items() if key not in STEP_KEYS})
    return values


def step_roles(step: Mapping[str, Any]) -> set[str]:
    """Dataset roles a step reads (``data:training`` = the ``training`` role when option ``data`` is
    ``training``).
    """
    values, roles = options(step), set()
    for entry in step_type(step["step"]).roles:
        key, _, when = entry.partition(":")
        if when:
            if values.get(_DATA_OPTION) == when:
                roles.add(when if key == _DATA_OPTION else values[key])
            continue
        value = values.get(key)
        roles.update(value if isinstance(value, list) else [value] if value else [])
    return roles


def _slots(step: Mapping[str, Any], names: list[str]) -> list[str]:
    """``names`` (a step type's ``needs`` or ``gives``) for one step: ``{of}`` becomes the slot its ``of``
    option names, and ``slot?`` is kept only when its ``data`` option names that slot.
    """
    values, slots = options(step), []
    for slot in names:
        if slot == _OF_SLOT:
            slots.append(values["of"])
        elif slot.endswith(_OPTIONAL_SLOT):
            if values.get(_DATA_OPTION) == slot.removesuffix(_OPTIONAL_SLOT):
                slots.append(slot.removesuffix(_OPTIONAL_SLOT))
        else:
            slots.append(slot)
    return slots


def step_needs(step: Mapping[str, Any]) -> list[str]:
    """The slots a step reads (``{of}`` and ``slot?`` entries resolved against its options)."""
    return _slots(step, step_type(step["step"]).needs)


def step_gives(step: Mapping[str, Any]) -> list[str]:
    """The slots a step gives (``{of}`` and ``slot?`` entries resolved against its options)."""
    return _slots(step, step_type(step["step"]).gives)
