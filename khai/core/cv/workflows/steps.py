# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Describe workflow step types and resolve their options, dataset roles and input/output slots."""

import json
import re
from collections.abc import Mapping
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal, Optional, Union

import yaml
from pydantic import AfterValidator, Field, TypeAdapter, ValidationError

from khai.core.cv.schema.common import (
    Deployment,
    Document,
    HyperparameterSpace,
    SearchSpace,
    SelectionPolicy,
    SettingRef,
    Text,
    first_error,
)
from khai.core.cv.validation import json_schema
from khai.core.cv.vocab import (
    FIT_RUNGS,
    ComponentKind,
    DistillMode,
    Gear,
    HpoMethod,
    Operation,
    QuantizedPrecision,
    Role,
    Slot,
    Strategy,
)

STEPS_DIR = Path(__file__).resolve().parent / "steps"

_COMMON = "common"  # the steps.yaml file of the step types every gear's workflow may use

_PLACEHOLDER = re.compile(
    r"^\{(\w+)\}$"
)  # needs / gives: the slot named by this option, or omitted when null

_OPTIONAL_SLOT = "?"  # needs / gives suffix: only when option ``data`` names that slot

_DATA_OPTION = "data"  # the option ``roles`` conditions (``data:training``) and ``?`` slots read

STEP_KEYS = frozenset({"step", "id"})  # the keys of a step entry that are not options


def _unique(items: list) -> list:
    """``items`` when none repeats; ``ValueError`` otherwise."""
    if len(items) != len(set(items)):
        raise ValueError("items must be unique")
    return items


# The fit ladder's rungs to try, in order (option ``actions`` of ``fit``).
FitActions = Annotated[
    list[Literal[tuple(rung.value for rung in FIT_RUNGS)]],
    Field(min_length=1, json_schema_extra={"uniqueItems": True}),
    AfterValidator(_unique),
]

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
    "fit_actions": FitActions,
    "deployment": Deployment,
    "search_space": SearchSpace,
    "selection_policy": SelectionPolicy,
    "hyperparameter_space": HyperparameterSpace,
    "hpo_method": HpoMethod,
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
    """One step type of ``steps/<gear>.yaml``: the gear it belongs to (``None`` for the common steps every
    gear's workflow may use), the component kind it invokes, the model operation it spends, its options,
    the roles it reads and the slots it needs and gives.
    """

    gear: Optional[Gear] = None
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
    """Every step type, by name (validated ``steps/<gear>.yaml``; the file gives the gear, names are unique
    across files).
    """
    catalog = {}
    for path in sorted(STEPS_DIR.glob("*.yaml")):
        gear = None if path.stem == _COMMON else Gear(path.stem) if path.stem in Gear.values() else None
        if path.stem != _COMMON and gear is None:
            raise ValueError(f"Step catalog: {path.name} is not common.yaml or a gear of vocab.Gear")
        raw = yaml.safe_load(path.read_text())
        for name, spec in raw.items():
            spec = {**spec, "gear": gear}
            if name in catalog:
                raise ValueError(f"Step catalog: step type {name!r} is defined twice")
            try:
                catalog[name] = StepType.model_validate_json(json.dumps(spec))
            except ValidationError as error:
                raise ValueError(f"Invalid step catalog: {first_error(error)}") from None
    for name, step in catalog.items():
        slots = [slot for slot in [*step.needs, *step.gives] if not _PLACEHOLDER.match(slot)]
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
    """``names`` (a step type's ``needs`` or ``gives``) for one step: ``{name}`` becomes the slot the
    option ``name`` names (omitted when that option is null), and ``slot?`` is kept only when its ``data``
    option names that slot.
    """
    values, slots = options(step), []
    for slot in names:
        placeholder = _PLACEHOLDER.match(slot)
        if placeholder:
            named = values.get(placeholder.group(1))
            if named is not None:
                slots.append(named)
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
