# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hyperparameter-search domains: the pure resolution of a model config schema's ``automl`` markers
(``fields.Tunable``) into the domains a host or worker searches.

A domain names a scalar config field by its dot path; the field's own type and bounds stay the authority
on validity, and the declared domain must lie inside them. ``tunable_fields`` reads a model's JSON Schema
(``config.loader.model_schema`` or a manifest's ``config_schema``) and raises ``ValueError`` on an
invalid domain.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, Optional

from pydantic import GetJsonSchemaHandler
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import CoreSchema

from khai.core.cv.schema.common import HyperparameterSpace, ParamRange
from khai.core.validation import validate_json

SCALES = ("linear", "log")
JSON_TYPES = ("number", "integer", "string", "boolean")
_NUMERIC = ("number", "integer")


@dataclass(frozen=True)
class Tunable:
    """A hyperparameter-search candidate and the domain to search. The field's own type and bounds stay the
    authority on validity; the domain must lie inside them (``khai.core.cv.config.tuning`` checks this when
    a model's schema is read).
    """

    low: float | None = None  # numeric fields: low and high required
    high: float | None = None
    scale: Literal["linear", "log"] = "linear"  # log: low > 0
    step: float | None = None  # quantization (int fields: default 1); not with log
    choices: tuple | None = None  # explicit options; enum/bool fields with no args: every value
    default_search: bool = True  # in the model's default search

    def __get_pydantic_json_schema__(
        self, schema: CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        json_schema = handler(schema)
        json_schema["automl"] = {
            key: value
            for key, value in {
                "low": self.low,
                "high": self.high,
                "scale": self.scale,
                "step": self.step,
                "choices": list(self.choices) if self.choices is not None else None,
                "default_search": self.default_search,
            }.items()
            if value is not None
        }
        return json_schema


@dataclass(frozen=True)
class Domain:
    """The search domain of one tunable field: its dot path, JSON type and how to draw values inside the
    field's own bounds (``choices`` or ``low``/``high``, ``log``-scaled, quantized by ``step``).
    ``default_search``: in the model's default search.
    """

    path: str
    json_type: Literal["number", "integer", "string", "boolean"]
    low: Optional[float] = None
    high: Optional[float] = None
    scale: Literal["linear", "log"] = "linear"
    step: Optional[float] = None
    choices: Optional[tuple] = None
    default_search: bool = True


def _resolve(schema: Mapping[str, Any], defs: Mapping[str, Any]) -> dict[str, Any]:
    """The schema with a local ``$ref`` resolved against ``$defs``."""
    if "$ref" in schema:
        name = schema["$ref"].rsplit("/", 1)[-1]
        return _resolve(defs.get(name, {}), defs)
    return dict(schema)


def _nullable_branch(schema: Mapping[str, Any], defs: Mapping[str, Any]) -> dict[str, Any]:
    """The non-null branch of an ``anyOf``-with-null field (the domain applies to it), merged with the
    field's own keywords; the field itself otherwise.
    """
    variants = schema.get("anyOf")
    if not variants:
        types = schema.get("type")
        if isinstance(types, list):
            variants = [{"type": one} for one in types]
    if not variants:
        return _resolve(schema, defs)
    real = [_resolve(variant, defs) for variant in variants if variant.get("type") != "null"]
    if len(real) != 1:
        return _resolve(schema, defs)
    merged = {key: value for key, value in schema.items() if key not in ("anyOf", "type")}
    return {**real[0], **merged}


def _json_type(branch: Mapping[str, Any]) -> Optional[str]:
    """The scalar JSON type a resolved field schema takes, or ``None``."""
    declared = branch.get("type")
    if declared in JSON_TYPES:
        return declared
    if "enum" in branch and branch["enum"]:
        kinds = {type(value) for value in branch["enum"]}
        if kinds == {bool}:
            return "boolean"
        if kinds <= {str}:
            return "string"
        if kinds <= {int}:
            return "integer"
        if kinds <= {int, float}:
            return "number"
    return None


def _domain(path: str, schema: Mapping[str, Any], defs: Mapping[str, Any]) -> Domain:
    """The ``Domain`` of one ``automl``-marked property; ``ValueError`` on an invalid domain."""
    marker = schema["automl"]
    branch = _nullable_branch(schema, defs)
    json_type = _json_type(branch)
    if json_type is None:
        raise ValueError(f"Tunable field {path} is not a scalar (number, integer, string or boolean)")
    scale = marker.get("scale", "linear")
    if scale not in SCALES:
        raise ValueError(f"Tunable field {path}: unknown scale {scale!r}")
    choices = marker.get("choices")
    if choices is None:
        if "enum" in branch:
            choices = tuple(branch["enum"])
        elif json_type == "boolean":
            choices = (True, False)
    low, high, step = marker.get("low"), marker.get("high"), marker.get("step")
    if choices is not None:
        for value in choices:
            try:
                validate_json(value, {key: item for key, item in branch.items() if key != "automl"})
            except ValueError:
                raise ValueError(f"Tunable field {path}: choice {value!r} fails the field") from None
        return Domain(
            path, json_type, choices=tuple(choices), default_search=marker.get("default_search", True)
        )
    if json_type not in _NUMERIC:
        raise ValueError(f"Tunable field {path} is {json_type} and declares no choices")
    if low is None or high is None:
        raise ValueError(f"Tunable field {path} declares no low/high and no choices")
    if not (math.isfinite(low) and math.isfinite(high) and low < high):
        raise ValueError(f"Tunable field {path} needs finite low < high")
    for key, bound, outside in (
        ("minimum", low, lambda bound, limit: bound < limit),
        ("exclusiveMinimum", low, lambda bound, limit: bound <= limit),
        ("maximum", high, lambda bound, limit: bound > limit),
        ("exclusiveMaximum", high, lambda bound, limit: bound >= limit),
    ):
        if key in branch and outside(bound, branch[key]):
            raise ValueError(f"Tunable field {path} lies outside the field's {key} {branch[key]}")
    if json_type == "integer" and not all(float(v).is_integer() for v in (low, high, step or 1)):
        raise ValueError(f"Tunable integer field {path} needs integer low/high/step")
    if scale == "log":
        if step is not None:
            raise ValueError(f"Tunable field {path}: log scale takes no step")
        if low <= 0:
            raise ValueError(f"Tunable field {path}: log scale needs low > 0")
    return Domain(
        path,
        json_type,
        low=low,
        high=high,
        scale=scale,
        step=step,
        default_search=marker.get("default_search", True),
    )


def _tunable_specs(config_schema: Mapping[str, Any]) -> tuple[Mapping[str, Any], dict[str, Any]]:
    """The ``$defs`` and the ``automl``-marked property schemas of a config schema, by dot path."""
    defs = config_schema.get("$defs", {})
    specs: dict[str, Any] = {}

    def walk(schema: Mapping[str, Any], prefix: tuple[str, ...]) -> None:
        resolved = _nullable_branch(schema, defs)
        for name, spec in (resolved.get("properties") or {}).items():
            path = ".".join((*prefix, name))
            if isinstance(spec, dict) and "automl" in spec:
                specs[path] = spec
            else:
                child = _nullable_branch(spec, defs)
                if child.get("type") == "object" or "properties" in child:
                    walk(child, (*prefix, name))

    walk(config_schema, ())
    return defs, specs


def _property_schema(
    config_schema: Mapping[str, Any], defs: Mapping[str, Any], path: str
) -> dict[str, Any]:
    """The property schema at dot ``path`` of ``config_schema`` (each level's ``$ref``/``anyOf``
    resolved like ``_tunable_specs`` walks); ``ValueError`` when the path names no field.
    """
    node = config_schema
    for segment in path.split("."):
        properties = (_nullable_branch(node, defs)).get("properties") or {}
        if segment not in properties:
            raise ValueError(f"Tunable field {path} names no config field")
        node = properties[segment]
    return node


def _configuration_specs(
    configuration: Mapping[str, Any],
) -> tuple[Mapping[str, Any], dict[str, Any]]:
    """The ``$defs`` and the property schemas of a describe document's configuration entry
    (``{"schema", "defaults", "tunable"}`` — ``Offers.configuration``): each ``tunable`` dot path's
    field schema of ``schema`` carrying the document's resolved range as its ``automl`` marker, so
    the domain checks below read the ranges the document declares, not the schema's marks.
    """
    schema = configuration["schema"]
    defs = schema.get("$defs", {})
    specs: dict[str, Any] = {}
    for path, entry in configuration["tunable"].items():
        marker = {key: value for key, value in entry.items() if value is not None}
        specs[path] = {**_property_schema(schema, defs, path), "automl": marker}
    return defs, specs


def _domains(defs: Mapping[str, Any], specs: Mapping[str, Any]) -> dict[str, Domain]:
    """The validated ``Domain`` of every spec, by dot path."""
    return {path: _domain(path, spec, defs) for path, spec in specs.items()}


def tunable_fields(config_schema: Mapping[str, Any]) -> dict[str, Domain]:
    """The tunable fields of a model config schema, keyed by dot path, each a validated ``Domain``;
    ``ValueError`` on an invalid domain.
    """
    defs, specs = _tunable_specs(config_schema)
    return _domains(defs, specs)


def configuration_fields(configuration: Mapping[str, Any]) -> dict[str, Domain]:
    """The tunable fields a describe document's configuration entry declares, keyed by dot path,
    each a validated ``Domain``; ``ValueError`` on an invalid range or a path the schema lacks.
    """
    defs, specs = _configuration_specs(configuration)
    return _domains(defs, specs)


def tunable_map(config_schema: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The ``tunable`` ranges of a model configuration as a describe document carries them:
    ``{dot path: {low, high, scale, step, choices, default_search}}`` — ``tunable_fields`` resolved
    and validated, minus the path and the JSON type (the schema's own fields give those).
    """
    result = {}
    for path, domain in tunable_fields(config_schema).items():
        entry = {
            key: getattr(domain, key)
            for key in ("low", "high", "scale", "step", "choices", "default_search")
        }
        if entry["choices"] is not None:
            entry["choices"] = list(entry["choices"])
        result[path] = entry
    return result


def _narrows(override: Domain, declared: Domain) -> bool:
    """``override`` narrows the field's declared ``Domain``: a subset of its choices or low/high
    inside its bounds on the same scale (equal counts — the default domain narrows itself).
    """
    if declared.choices is not None:
        return override.choices is not None and set(override.choices) <= set(declared.choices)
    if override.choices is not None or override.low is None or override.high is None:
        return False
    if declared.low is not None and override.low < declared.low:
        return False
    if declared.high is not None and override.high > declared.high:
        return False
    return override.scale == declared.scale


def _check_range(
    path: str, range_: ParamRange, branch: Mapping[str, Any], declared: Domain | None = None
) -> ParamRange:
    """``range_`` as a resolved ``ParamRange`` of the field at ``path`` (its ``type`` filled); ``ValueError``
    unless the range is a valid domain inside the field's own bounds and — when ``declared`` is
    given — inside the field's declared search domain.
    """
    # ``scale`` defaults to linear, so an unstated scale cannot be told from a stated one: a log
    # declared domain keeps its scale (a stated ``log`` on a linear domain stays ``log`` and
    # ``_narrows`` refuses it as a scale change).
    scale = range_.scale
    if declared is not None and declared.scale == "log" and scale != "log":
        scale = "log"
    marker = {
        key: value
        for key, value in {
            "low": range_.low,
            "high": range_.high,
            "scale": scale,
            "step": range_.step,
            "choices": list(range_.choices) if range_.choices is not None else None,
        }.items()
        if value is not None
    }
    domain = _domain(path, {**branch, "automl": marker}, {})
    if declared is not None and not _narrows(domain, declared):
        raise ValueError(
            f"{path} widens the field's declared domain "
            "(a domain narrows: low/high inside, a choices subset, the same scale)"
        )
    return ParamRange(
        low=domain.low,
        high=domain.high,
        scale=domain.scale,
        step=domain.step,
        choices=domain.choices,
        type=domain.json_type,
    )


def _default_space(domains: Mapping[str, Domain]) -> HyperparameterSpace:
    """The default search space of resolved ``domains``: one param per field in its default search."""
    params = {}
    for path, domain in domains.items():
        if not domain.default_search:
            continue
        params[path] = ParamRange(
            low=domain.low,
            high=domain.high,
            scale=domain.scale,
            step=domain.step,
            choices=domain.choices,
            type=domain.json_type,
        )
    if not params:
        raise ValueError(
            "the model declares no default search space (no tunable field in its default search)"
        )
    return HyperparameterSpace(params=params)


def configuration_space(configuration: Mapping[str, Any]) -> HyperparameterSpace:
    """The default search space a describe document's configuration entry declares: one resolved
    param per ``tunable`` field in its default search."""
    return _default_space(configuration_fields(configuration))


def _check_space(
    space: HyperparameterSpace, defs: Mapping[str, Any], specs: Mapping[str, Any]
) -> HyperparameterSpace:
    """``space`` resolved (every param's ``type`` filled); ``ValueError`` for a param that is not
    tunable or a range outside the field's bounds."""
    resolved = {}
    for path, range_ in space.params.items():
        if path not in specs:
            raise ValueError(f"{path} is not a tunable field")
        if range_ is None:
            continue
        resolved[path] = _check_range(
            path,
            range_,
            _nullable_branch(specs[path], defs),
            _domain(path, specs[path], defs),
        )
    return HyperparameterSpace(
        params=resolved,
        grid_points=space.grid_points,
        sample_attempts=space.sample_attempts,
    )


def _merge_space(
    base: HyperparameterSpace,
    override: HyperparameterSpace,
    defs: Mapping[str, Any],
    specs: Mapping[str, Any],
) -> HyperparameterSpace:
    """``base`` with ``override`` applied over the tunable ``specs``: a range adds or replaces a
    param, ``null`` removes one; the result must stay non-empty."""
    params = dict(base.params)
    for path, range_ in override.params.items():
        if range_ is None:
            params.pop(path, None)
            continue
        if path not in specs:
            raise ValueError(f"{path} is not a tunable field")
        params[path] = range_
    if not params:
        raise ValueError("a search space needs at least one param")
    merged = HyperparameterSpace(
        params=params,
        grid_points=override.grid_points if override.grid_points is not None else base.grid_points,
        sample_attempts=(
            override.sample_attempts if override.sample_attempts is not None else base.sample_attempts
        ),
    )
    return _check_space(merged, defs, specs)


def merge_configuration_space(
    base: HyperparameterSpace,
    override: HyperparameterSpace,
    configuration: Mapping[str, Any],
) -> HyperparameterSpace:
    """``base`` with ``override`` applied over a describe document's configuration entry."""
    defs, specs = _configuration_specs(configuration)
    return _merge_space(base, override, defs, specs)


def _check_overrides(
    values: Mapping[str, Any], defs: Mapping[str, Any], specs: Mapping[str, Any]
) -> Mapping[str, Any]:
    """Flat dot-path -> value overrides checked against the tunable ``specs``: every path is tunable
    and every value is valid for the field; ``ValueError`` naming the first problem."""
    for path, value in values.items():
        if path not in specs:
            raise ValueError(f"{path} is not a tunable field")
        branch = {
            key: item
            for key, item in _nullable_branch(specs[path], defs).items()
            if key != "automl"
        }
        try:
            validate_json(value, branch)
        except ValueError:
            raise ValueError(f"{path}: {value!r} is not a valid value of the field") from None
    return values


def check_overrides(values: Mapping[str, Any], config_schema: Mapping[str, Any]) -> Mapping[str, Any]:
    """Flat dot-path -> value overrides checked: every path is a tunable field and every value is valid for
    the field; ``ValueError`` naming the first problem. Returns ``values`` unchanged.
    """
    defs, specs = _tunable_specs(config_schema)
    return _check_overrides(values, defs, specs)


def check_configuration_overrides(
    values: Mapping[str, Any], configuration: Mapping[str, Any]
) -> Mapping[str, Any]:
    """``check_overrides`` over a describe document's configuration entry."""
    defs, specs = _configuration_specs(configuration)
    return _check_overrides(values, defs, specs)


def as_config(values: Mapping[str, Any]) -> dict[str, Any]:
    """Flat dot-path -> value overrides as a nested config dict."""
    config: dict[str, Any] = {}
    for path, value in values.items():
        node = config
        *parents, leaf = path.split(".")
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = value
    return config
