# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The catalog rules a workflow config must pass: its settings form a valid JSON Schema whose defaults
fit it, every step names a catalog type with valid options, ``{$setting: name}`` references are declared
and fit the options (and the rounds) that use them, every slot a step needs was given by an earlier part
and step, step ids are unique within a part. ``schema.workflow.Workflow.check`` calls
``check_workflow`` after the shape check; the predefined configs load through ``definitions``.
"""

from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Optional

from khai.core.cv.schema.common import SETTING_KEY
from khai.core.cv.schema.workflow import Workflow
from khai.core.cv.validation import json_schema
from khai.core.cv.vocab import Part, Slot
from khai.core.cv.workflows.declarations import declarations
from khai.core.cv.workflows.steps import (
    NAMED_TYPES,
    STEP_KEYS,
    OptionSpec,
    StepType,
    options,
    step_gives,
    step_needs,
    step_type,
)
from khai.core.validation import validate_json, validate_schema

_TYPE_KEY = "$type"  # a workflow setting declared by a named type (``steps.NAMED_TYPES``)

_TYPE_ANNOTATIONS = frozenset({"description", "title", "default", "examples"})

_BOUNDS = (
    ("minimum", "maximum"),
    ("exclusiveMinimum", "exclusiveMaximum"),
    ("minLength", "maxLength"),
    ("minItems", "maxItems"),
    ("minProperties", "maxProperties"),
)

_WIDENS = {("integer", "number")}


def is_setting(value: Any) -> bool:
    """Whether ``value`` is a setting reference ``{$setting: name}``."""
    return isinstance(value, dict) and set(value) == {SETTING_KEY}


def resolve(value: Any, settings: Mapping[str, Any], schema: Mapping[str, Any] | None = None) -> Any:
    """``value`` with ``{$setting: name}`` replaced by the setting (or its schema default; ``None`` if
    neither).
    """
    if is_setting(value):
        name = value[SETTING_KEY]
        return (
            deepcopy(settings[name])
            if name in settings
            else deepcopy(((schema or {}).get(name) or {}).get("default"))
        )
    if isinstance(value, dict):
        return {key: resolve(item, settings, schema) for key, item in value.items()}
    if isinstance(value, list):
        return [resolve(item, settings, schema) for item in value]
    return value


def settings_properties(config: Mapping[str, Any]) -> dict[str, Any]:
    """The JSON Schema properties of a workflow's settings, with ``{$type: name}`` entries expanded;
    ``ValueError`` for an entry that is not a mapping, an unknown ``$type`` or a ``$type`` with more than
    annotations.
    """
    properties = {}
    for name, spec in (config.get("settings") or {}).items():
        where = f"Workflow {config.get('id')}: setting {name}"
        if not isinstance(spec, dict):
            raise ValueError(f"{where} must be a JSON Schema object or {{$type: <name>}}")
        if _TYPE_KEY in spec:
            if spec[_TYPE_KEY] not in NAMED_TYPES:
                raise ValueError(f"{where} has unknown $type {spec[_TYPE_KEY]!r}")
            extra = set(spec) - {_TYPE_KEY} - _TYPE_ANNOTATIONS
            if extra:
                raise ValueError(f"{where}: $type takes only annotations, not {sorted(extra)}")
            properties[name] = {
                **json_schema(NAMED_TYPES[spec[_TYPE_KEY]]),
                **{k: v for k, v in spec.items() if k != _TYPE_KEY},
            }
        else:
            properties[name] = deepcopy(spec)
    return properties


def typed_settings(config: Mapping[str, Any], kind: Any) -> list[str]:
    """The names of a workflow's settings declared as ``{$type: <name of kind>}`` (``kind``: a type of
    ``steps.NAMED_TYPES``).
    """
    names = {name for name, value in NAMED_TYPES.items() if value is kind}
    return [
        name
        for name, spec in (config.get("settings") or {}).items()
        if isinstance(spec, dict) and spec.get(_TYPE_KEY) in names
    ]


def settings_schema(config: Mapping[str, Any]) -> dict[str, Any]:
    """The JSON Schema of the request block that carries a workflow's settings."""
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": settings_properties(config),
        "required": list(config.get("required_settings", [])),
    }


def check_workflow(
    config: Mapping[str, Any], name: str | None = None, given: Iterable[str] = ()
) -> Mapping[str, Any]:
    """The full check of a workflow config: the ``Workflow`` shape, then the catalog rules — the settings
    form a valid JSON Schema whose defaults fit it, every step names a catalog type with valid options,
    settings references are declared and fit the options (and the rounds) that use them, and every slot
    a step needs was given by an earlier part or step — ``given`` names the slots a run stages into the
    workflow before the first step (its ``inputs``). Steps of any gear may mix: which images offer them
    is the host's ``Offers.missing`` question, not this catalog's.
    """
    Workflow.check(config, name)
    properties = _checked_settings(config)
    _WorkflowValidator(
        config["id"],
        properties,
        deployment=bool(typed_settings(config, NAMED_TYPES["deployment"])),
        slots={Slot.CHECKPOINT.value, Slot.START.value, *given},
    ).check_loop(config)
    _check_result(config)
    return config


def _check_result(config: Mapping[str, Any]) -> None:
    """``result`` names a decision component the installed documents describe: a ``components.yaml``
    entry without an ``operation`` or a ``gear.yaml`` decision point's component. ``ValueError``
    otherwise.
    """
    result = config.get("result")
    if result is None:
        return
    declared = declarations()
    components = {
        name for name, spec in declared.components().items() if spec.get("operation") is None
    }
    known = components | set(declared.decision_components())
    if result not in known:
        raise ValueError(
            f"Workflow {config.get('id')}: result {result!r} is not a decision component the"
            " installed documents describe"
        )


def _checked_settings(config: Mapping[str, Any]) -> dict[str, Any]:
    """The expanded settings properties after checking them (``khai.core.validation``: Draft 2020-12, local
    references only): a valid schema, bounds that do not cross, defaults that fit, required ones declared.
    """
    where = f"Workflow {config.get('id')}"
    schema = settings_schema(config)
    undeclared = set(schema["required"]) - set(schema["properties"])
    if undeclared:
        raise ValueError(f"{where}: required setting {sorted(undeclared)} is not declared")
    for name, prop in schema["properties"].items():
        try:
            validate_schema(prop)
        except ValueError:
            raise ValueError(f"{where}: setting {name} is not a valid JSON Schema") from None
        crossed = [
            (low, high) for low, high in _BOUNDS if low in prop and high in prop and prop[low] > prop[high]
        ]
        if crossed:
            raise ValueError(f"{where}: setting {name} has {crossed[0][0]} above {crossed[0][1]}")
        if "default" in prop:
            _require_fit(prop["default"], prop, f"{where}: setting {name} default")
    return schema["properties"]


def _require_fit(value: Any, schema: Mapping[str, Any], where: str) -> None:
    """``ValueError`` (``<where> does not fit its schema``) unless ``value`` is valid under ``schema``
    (its ``default`` left out).
    """
    try:
        validate_json(value, {key: item for key, item in schema.items() if key != "default"})
    except ValueError:
        raise ValueError(f"{where} does not fit its schema") from None


def _json_type(schema: Mapping[str, Any]) -> Optional[str]:
    """The JSON type a schema declares (through a local ``$ref``), or ``None``."""
    if "$ref" in schema:
        return _json_type(schema.get("$defs", {}).get(schema["$ref"].rsplit("/", 1)[-1], {}))
    declared = schema.get("type")
    if declared is None and "properties" in schema:
        return "object"
    return declared if isinstance(declared, str) else None


def _setting_references(value: Any) -> list[dict[str, str]]:
    """The ``{$setting: name}`` references in an option value: the value itself, or the values of a
    mapping.
    """
    if is_setting(value):
        return [value]
    return [item for item in (value.values() if isinstance(value, dict) else []) if is_setting(item)]


@dataclass
class _WorkflowValidator:
    """One ``check_workflow`` pass over a workflow's parts in order: its id and settings, and the slots the
    steps checked so far have given.
    """

    workflow: str
    settings: Mapping[str, Any]  # name -> expanded JSON Schema
    deployment: bool = False  # the workflow declares a deployment-typed setting the run can fill
    slots: set[str] = field(
        default_factory=lambda: {Slot.CHECKPOINT.value, Slot.START.value}
    )

    def check_loop(self, config: Mapping[str, Any]) -> None:
        """Check a whole workflow: a ``rounds`` setting reference names a declared integer setting, then
        each part in order (``vocab.Part``); after the baseline, a given ``evaluation`` also gives
        ``accepted`` and its ``analysis_request``. ``ValueError`` names the first problem.
        """
        self._check_integer_setting(config["rounds"], "rounds")
        failures = (config.get("round_failures") or {}).get("max")
        if failures is not None:
            self._check_integer_setting(failures, "round_failures.max")
        for part in Part:
            self._check_section(part, config.get(part.value, []))
            if part is Part.BASELINE and Slot.EVALUATION.value in self.slots:
                self.slots.update((Slot.ACCEPTED.value, Slot.ANALYSIS_REQUEST.value))

    def _check_integer_setting(self, value: Any, what: str) -> None:
        """``value`` (``rounds``, ``round_failures.max``) may be a ``{$setting: name}`` reference only to a
        declared integer setting; ``ValueError`` otherwise.
        """
        if is_setting(value):
            name = value[SETTING_KEY]
            if name not in self.settings:
                raise ValueError(
                    f"Workflow {self.workflow}: {what} refers to undeclared setting {name}"
                )
            if _json_type(self.settings[name]) != "integer":
                raise ValueError(
                    f"Workflow {self.workflow}: {what} refers to setting {name}, not an integer"
                )

    def _check_section(self, part: Part, steps: list[Mapping[str, Any]]) -> None:
        """Check one part's steps in order: step ids unique within the part, valid options, and every slot
        a step needs given earlier; then record the slots it gives.
        """
        seen = set()
        for step in steps:
            kind = step_type(step["step"])
            name = step.get("id", step["step"])
            if name in seen:
                raise ValueError(f"Workflow {self.workflow}: step id {name} is used twice in {part.value}")
            seen.add(name)
            if kind.sections is not None and part.value not in kind.sections:
                raise ValueError(
                    f"Workflow {self.workflow}: step {name} belongs in"
                    f" {[str(allowed) for allowed in kind.sections]}, not {part.value}"
                )
            self._check_options(name, kind, step)
            absent = [slot for slot in step_needs(step) if slot not in self.slots]
            if absent:
                raise ValueError(
                    f"Workflow {self.workflow}: step {name} needs {absent}, which no earlier step gives"
                )
            self.slots.update(step_gives(step))

    def _check_options(self, name: str, kind: StepType, step: Mapping[str, Any]) -> None:
        """Check one step's options against its type: none unknown, every required one given, setting
        references declared and fitting the option (type and default), and every value valid.
        """
        where = f"Workflow {self.workflow}: step {name}"
        unknown = set(step) - STEP_KEYS - set(kind.options)
        if unknown:
            raise ValueError(f"{where} has unknown options {sorted(unknown)}")
        missing = {key for key, spec in kind.options.items() if spec.required} - set(step)
        if self.deployment:
            # the run's deployment fills a deployment-typed option the step leaves unset
            missing -= {
                key for key, spec in kind.options.items() if spec.type == "deployment"
            }
        if missing:
            raise ValueError(f"{where} needs options {sorted(missing)}")
        for key, value in options(step).items():
            for reference in _setting_references(value):
                if reference[SETTING_KEY] not in self.settings:
                    raise ValueError(f"{where} refers to undeclared setting {reference[SETTING_KEY]}")
            if is_setting(value):
                self._check_setting_type(kind.options[key], value[SETTING_KEY], f"{where} option {key}")
                self._check_setting_default(kind, key, value[SETTING_KEY])
            kind.check_option(key, value, f"{where} option {key}")

    def _check_setting_type(self, option: OptionSpec, name: str, where: str) -> None:
        """A setting used as a whole option value declares the option's JSON type (integer fits number)."""
        expected = "string" if option.choices else _json_type(json_schema(NAMED_TYPES[option.type]))
        declared = _json_type(self.settings[name])
        if expected and declared and declared != expected and (declared, expected) not in _WIDENS:
            raise ValueError(f"{where}: setting {name} is {declared}, the option takes {expected}")

    def _check_setting_default(self, kind: StepType, key: str, name: str) -> None:
        """The default of a setting used as option ``key`` is a valid value of that option."""
        setting = self.settings[name]
        if "default" in setting:
            try:
                kind.check_option(key, setting["default"], key)
            except ValueError:
                raise ValueError(
                    f"Workflow {self.workflow}: option {key}: setting {name} default does not fit it"
                ) from None
