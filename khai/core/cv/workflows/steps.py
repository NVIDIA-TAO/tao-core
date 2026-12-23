# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Describe workflow step types and resolve their options, dataset roles and input/output slots."""

import json
import re
from collections.abc import Mapping
from copy import deepcopy
from functools import lru_cache
from typing import Annotated, Any, Literal, Optional, Union

from pydantic import AfterValidator, Field, TypeAdapter, ValidationError, WithJsonSchema, model_validator

from khai.core.cv.loading import load
from khai.core.cv.schema.common import (
    Deployment,
    Document,
    SettingRef,
    Text,
    first_error,
)
from khai.core.cv.validation import inline_refs, json_schema
from khai.core.cv.vocab import (
    Part,
    Role,
)
from khai.core.errors import ValidationError as SchemaViolation
from khai.core.validation import validate_json, validate_schema

_PLACEHOLDER = re.compile(
    r"^\{(\w+)\}$"
)  # needs / gives: the slot named by this option, or omitted when null

_OPTIONAL_SLOT = "?"  # needs / gives suffix: only when option ``data`` names that slot

_DATA_OPTION = "data"  # the option ``roles`` conditions (``data:training``) and ``?`` slots read

STEP_KEYS = frozenset({"step", "id"})  # the keys of a step entry that are not options


# The option types tao-khai keeps (spec 5.4): the generic ones and the request types every gear
# shares. A gear's closed set of values is ``text`` with ``choices``; a gear's structure is
# ``object`` with an inline ``schema`` (a ``texts``/``roles`` option may carry an array
# ``schema``). A ``slot`` is any name: a slot exists when a step type
# gives it, and ``validate.check_workflow`` checks each need against the earlier gives.
TYPES = {
    "boolean": bool,
    "integer": int,
    "number": float,
    "text": Text,
    "texts": list[Text],
    "object": dict,
    "role": Role,
    "roles": list[Role],
    "slot": Text,
    "deployment": Deployment,
}

NAMED_TYPES = TYPES  # every name an option's ``type`` or a setting's ``$type`` takes

# what a declared step type with neither a build list nor a layout still needs, when a catalog
# marks it ``not_built`` (``runner.steps.builder`` compiles it to a ``not_built`` builder)
NOT_BUILT = "its declaration has neither a build list nor a layout"

_CHOICE_TYPES = ("text", "slot")  # the option types ``choices`` may close
_SCHEMA_TYPE = "object"  # the option type an inline ``schema`` describes
_LIST_TYPES = ("texts", "roles")  # the option types an array ``schema`` may describe


def _structured_of(schema: Mapping[str, Any]) -> Any:
    """The value type of an option with an inline ``schema``: a JSON value that fits it — a
    ``dict`` for an ``object`` option, a ``list`` for a ``texts``/``roles`` option's array
    schema. The schema is also what the catalog shows for the option, with its local references
    inlined so it can sit inside the catalog entry.
    """
    kind = list if schema.get("type") == "array" else dict

    def fits(value: Any) -> Any:
        try:
            validate_json(value, schema)
        except SchemaViolation as error:
            details = error.info.details
            path = ".".join(str(part) for part in details.get("path", ())) or "the value"
            raise ValueError(
                f"does not fit the option's schema ({path}: {details.get('validator', error.code)})"
            ) from None
        return value

    return Annotated[kind, AfterValidator(fits), WithJsonSchema(inline_refs(dict(schema)))]


class OptionSpec(Document):
    """One step option of ``steps.yaml``: its type (``TYPES``),
    default and bounds, the closed set of values of a ``text`` or ``slot`` option (``choices``), the
    JSON Schema of an ``object`` option's value or a ``texts``/``roles`` option's array (``schema``,
    inline), and whether it may be null, bound to a workflow setting (``configurable``) or required.
    """

    type: Literal[tuple(NAMED_TYPES)]
    default: Optional[object] = None
    choices: Optional[list[str]] = None
    schema_: Optional[dict[str, Any]] = Field(default=None, alias="schema")
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    nullable: bool = False
    configurable: bool = False
    required: bool = False

    @model_validator(mode="after")
    def _closed_or_structured(self) -> "OptionSpec":
        """``choices`` close a ``text`` or ``slot`` option (a non-empty list of distinct values);
        ``schema`` describes an ``object`` option or the array of a ``texts``/``roles`` option and
        is a valid JSON Schema.
        """
        if self.choices is not None:
            if self.type not in _CHOICE_TYPES:
                raise ValueError(f"choices close a {' or '.join(_CHOICE_TYPES)} option, not {self.type}")
            if not self.choices or len(set(self.choices)) != len(self.choices):
                raise ValueError("choices are a non-empty list of distinct values")
        if self.schema_ is not None:
            if not (
                self.type == _SCHEMA_TYPE
                or (self.type in _LIST_TYPES and self.schema_.get("type") == "array")
            ):
                raise ValueError(
                    f"schema describes an {_SCHEMA_TYPE} option, or an array schema a "
                    f"{'/'.join(_LIST_TYPES)} option, not {self.type}"
                )
            try:
                validate_schema(self.schema_)
            except SchemaViolation as error:
                raise ValueError(f"schema is not a valid JSON Schema ({error.code})") from None
        return self

    def value_type(self) -> Any:
        """The Python type an option value must have (a setting reference allowed when ``configurable``)."""
        if self.choices:
            base = Literal[tuple(self.choices)]
        elif self.schema_ is not None:
            base = _structured_of(self.schema_)
        else:
            base = NAMED_TYPES[self.type]
        if self.minimum is not None or self.maximum is not None:
            base = Annotated[base, Field(ge=self.minimum, le=self.maximum)]
        if self.nullable:
            base = Optional[base]
        return Union[base, SettingRef] if self.configurable else base


class BuildEntry(Document):
    """One entry of a step type's ``build`` list (spec 5.4): one Job the step adds to the plan. The
    grammar — the ``{$form: operand}`` references and what each field means — is the table of
    ``khai.harness.cv.runner.steps.build``; ``declarations.check_build`` refuses an entry that uses
    a form or field outside it.

    ``component`` names the component; ``request`` is the Job input; ``id`` suffixes the step's id
    (helper steps); ``when`` drops the entry when it resolves to false or null; ``stop_if`` are the
    Job's stop rules; ``give`` maps a slot to the result path the step gives it; ``record`` maps a
    run-state list to the result path the entry appends to it; ``prepare`` is an optional
    precondition entry (component + request) added before the step. In place of ``component``, an
    entry may name a ``capability``: ``of`` ``bound_model`` resolves to the operation the bound
    model's image published for it in ``capabilities.provides`` (``capability_not_offered`` when it
    did not); ``of`` ``task`` resolves to the engine's own component for the capability — every
    image runs it (``evaluate_predictions`` today).
    """

    component: Any = None
    capability: Optional[Text] = None
    of: Optional[Text] = None
    request: Any = {}
    id: Optional[str] = None
    when: Any = None
    stop_if: list[dict[str, Any]] = []
    give: dict[str, list[Any]] = {}
    record: dict[str, list[Any]] = {}
    prepare: Optional[dict[str, Any]] = None

    @model_validator(mode="after")
    def _one_job(self) -> "BuildEntry":
        """One Job is a component or a capability: ``capability`` needs ``of``, ``component`` allows
        nothing beside it."""
        if (self.component is None) == (self.capability is None):
            raise ValueError("an entry names a component or a capability, not both and not neither")
        if self.of is not None and self.capability is None:
            raise ValueError("an entry's `of` belongs to its capability")
        if self.capability is not None and self.of is None:
            raise ValueError("a capability entry names what it binds in `of` (`bound_model`)")
        return self


class StepType(Document):
    """One step type of a gear's ``steps.yaml``: the gear it belongs to (``None`` for the shared step
    types every gear's workflow may use), its ``kind`` (the gear's own text, for display: nothing
    branches on it), the model operation it spends, its options, the roles it reads, the slots it
    needs and gives (the gear's names: a slot exists when a step type gives it), and how it becomes
    Jobs: a ``build`` list, or ``layout`` — the decision component, registered in the home image
    of its gear, whose ``decide`` Job returns the list when the graph is built. Never both; with
    neither the step type is not built (compiling a workflow that uses it fails). ``sections``,
    when given, are the workflow parts (``vocab.Part``) the step may stand in — e.g. a step whose
    Jobs need a round number is refused outside ``round``. ``sets_precision``, when given, says the
    checkpoint the step gives carries a precision of its own: ``option`` — the one its ``precision``
    option names (a quantizer) — or ``run`` — the run decides it (a fit ladder's rungs); absent, a
    step's product keeps the precision of what it read.
    """

    gear: Optional[str] = None
    kind: Text
    operation: Optional[Text] = None  # valid when a configured image offers it (``Offers.unoffered``)
    summary: Text
    options: dict[str, OptionSpec] = {}
    roles: list[str] = []
    needs: list[str] = []
    gives: list[str] = []
    sections: Optional[list[Part]] = None  # absent: any part
    # ``typical_seconds``: the step's observed duration (the gpu-1205/qa-1205 timings) the planner's
    # wall-clock estimate falls back to when the site has no timing history.
    typical_seconds: Optional[float] = Field(None, gt=0)
    build: Optional[list[BuildEntry]] = None
    layout: Optional[Text] = None
    sets_precision: Optional[Literal["option", "run"]] = None

    @model_validator(mode="after")
    def _one_way_to_jobs(self):
        """A step type is laid out by its ``build`` list or by its ``layout`` decision, not both, and
        one whose ``precision`` option sets the precision has that option; ``ValueError`` otherwise.
        """
        if self.build is not None and self.layout is not None:
            raise ValueError("a step type has build or layout, not both")
        if self.sets_precision == "option" and "precision" not in self.options:
            raise ValueError("a step type with sets_precision: option has a precision option")
        return self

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
        kinds = slot_kinds()
        return {
            "id": name,
            "gear": self.gear,
            "kind": self.kind,
            "operation": self.operation,
            "summary": self.summary,
            "options": options,
            "required": [key for key, spec in self.options.items() if spec.required],
            "roles": list(self.roles),
            "needs": _slot_rows(self.needs, self.options, kinds),
            "gives": _slot_rows(self.gives, self.options, kinds),
            "sections": [str(part) for part in self.sections] if self.sections else None,
            "sets_precision": self.sets_precision,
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
    """Every step type, by name: the installed declarations' ``steps.yaml`` entries (the host
    installs them from the site's ``Offers``; ``declarations.builtin()`` is empty — tao-khai
    declares no step type), each validated; names are unique across gears.
    """
    # the catalog is rebuilt: its step types are new objects and the old ids may be recycled, so
    # the option adapters keyed by ``id(step_type)`` must not outlive them (``_adapter``)
    _ADAPTERS.clear()
    # declarations imports this module's ``_PLACEHOLDER`` at top level, so it is named by
    # reference and resolved through ``loading.load`` here (this module loads nothing of it at import)
    declarations = load("khai.core.cv.workflows.declarations:declarations")
    check_build = load("khai.core.cv.workflows.declarations:check_build")
    installed = declarations()
    installed.slot_kinds()  # slot_kind_conflict / slot_kind_missing
    catalog = {}
    for name, (gear, spec) in installed.step_types().items():
        try:
            catalog[name] = StepType.model_validate_json(json.dumps({**spec, "gear": gear}))
        except ValidationError as error:
            raise ValueError(f"Invalid step catalog: step type {name}: {first_error(error)}") from None
    for name, step in catalog.items():
        check_build(name, step)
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


def slot_kinds() -> dict[str, str]:
    """The installed slot-kind table ``{slot: kind id}``: ``kinds.SLOT_KINDS`` merged with every
    gear's ``slots:`` table (``Declarations.slot_kinds``; ``ValueError`` ``slot_kind_conflict`` /
    ``slot_kind_missing`` when the tables do not cover the declared slots).
    """
    declarations = load("khai.core.cv.workflows.declarations:declarations")
    return declarations().slot_kinds()


def _slot_rows(
    names: list[str], specs: dict[str, OptionSpec], kinds: Mapping[str, str]
) -> list[dict[str, Any]]:
    """A needs/gives list as ``[{slot, kind}]`` rows: ``{option}`` stands for each of the option's
    choices, ``slot?`` for the slot itself; each slot once, in order.
    """
    rows = []
    for name in names:
        match = _PLACEHOLDER.match(name)
        named = list((specs[match.group(1)].choices or [])) if match else [
            name.removesuffix(_OPTIONAL_SLOT)
        ]
        for slot in named:
            if slot not in {row["slot"] for row in rows}:
                rows.append({"slot": slot, "kind": kinds[slot]})
    return rows
