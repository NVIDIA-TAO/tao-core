# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The graph language the engine executes (``khai.core.cv.schema.StepGraph``): output references, stop
conditions and the checks that run on a graph before any work.

A step's input is a literal JSON value in which ``output_of`` references stand for earlier steps'
results. Literals are validated against the component's input schema when the graph is accepted; a
reference is checked against the referenced component's output schema (path and type), and its resolved
value is validated again just before the component is invoked.
"""

import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from copy import deepcopy
from typing import Any

from jsonschema import Draft202012Validator, ValidationError, validators

from khai.core.cv.schema import Link
from khai.core.cv.vocab import NUMERIC_COMPARISONS, Comparison

ROUND_STEP = re.compile(r"^i(?P<number>[1-9][0-9]*)_")  # a round step's id: i<round>_<name>


def round_step_id(number: int, name: str) -> str:
    """The id of round ``number``'s step ``name`` in a run's graph."""
    return f"i{number}_{name}"


def round_of(step_id: str) -> int | None:
    """The round a graph step belongs to (``round_step_id``), or None outside the rounds."""
    match = ROUND_STEP.match(step_id)
    return int(match["number"]) if match else None


def stop_when(path: Sequence[str | int], value: Any, cause: str) -> dict[str, Any]:
    """A stop condition: stop when the step result's value at ``path`` equals ``value``; ``cause`` is the
    engine's own (``vocab.StopCause``) or a gear's text (``runner.results.Stop`` gives its reason).
    """
    return {"path": list(path), "op": Comparison.EQ, "value": value, "reason": cause}


def output_of(step: str, *path: str | int, fallback: Any = None) -> dict[str, Any]:
    """Reference a value from an earlier step's result. ``fallback`` (another reference or a literal)
    is used when that step was skipped because its stage stopped early, so a later stage reads the
    latest value its gear produced.
    """
    return {"$from": step, "path": list(path), **({"else": fallback} if fallback is not None else {})}


def is_link(value: Any) -> bool:
    """Whether ``value`` is an output reference (``output_of``)."""
    return isinstance(value, dict) and "$from" in value


def value_at(value: Any, path: Sequence[str | int]) -> Any:
    """A copy of the value at ``path`` inside a step result; ``ValueError`` when the path does not
    exist.
    """
    for part in path:
        if isinstance(value, list) and type(part) is int and 0 <= part < len(value):
            value = value[part]
        elif isinstance(value, dict) and isinstance(part, str) and part in value:
            value = value[part]
        else:
            raise ValueError(f"Output reference path does not exist: {path}")
    return deepcopy(value)


def matches(result: Any, condition: Mapping[str, Any]) -> bool:
    """Whether one stop condition holds on a step result; ``ValueError`` when a numeric comparison
    reads a value that is not a number.
    """
    value = value_at(result, condition["path"])
    if condition["op"] in NUMERIC_COMPARISONS and type(value) not in (int, float):
        raise ValueError("Numeric stop condition received a nonnumeric result")
    return {
        Comparison.EQ: lambda: value == condition["value"],
        Comparison.GTE: lambda: value >= condition["value"],
        Comparison.LTE: lambda: value <= condition["value"],
    }[Comparison(condition["op"])]()


def conditions(stop: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """The comparisons of one ``stop_if`` entry: its ``all`` list, or the entry itself."""
    return stop.get("all", [stop])


def schema_at(schema: Mapping[str, Any], path: Sequence[str | int]) -> dict[str, Any]:
    """The part of an output schema a reference path points at; raises when the schema rules the path
    out.
    """
    for part in path:
        types = schema.get("type", [])
        types = [types] if isinstance(types, str) else types
        expected = "array" if type(part) is int else "object"
        if types and expected not in types:
            raise ValueError(f"Output reference traverses a non-{expected} value: {path}")
        if isinstance(part, str):
            if part in schema.get("properties", {}):
                schema = schema["properties"][part]
            elif schema.get("additionalProperties") is False:
                raise ValueError(f"Output reference is not declared in schema: {path}")
            else:
                schema = schema.get("additionalProperties", {})
        elif type(part) is int:
            schema = schema.get("items", {})
        if not isinstance(schema, dict):
            schema = {}
    return schema


def _skip_links(function: Callable) -> Callable:
    """A JSON Schema keyword validator that passes output references (``output_of``) unchecked."""

    def wrapped(validator, rule, instance, schema):
        """``function`` on a literal; nothing on a reference."""
        if not is_link(instance):
            yield from function(validator, rule, instance, schema)

    return wrapped


# Validate every literal before any work. Resolved references receive full
# contract validation immediately before invocation, including value constraints.
TemplateValidator = validators.extend(
    Draft202012Validator,
    {name: _skip_links(function) for name, function in Draft202012Validator.VALIDATORS.items()},
)


def linked_validator(known: Mapping[str, Mapping[str, Any]]) -> type:
    """A template validator that also checks a reference's declared output type against the input it
    feeds. ``known`` maps the earlier steps' ids to their output schemas (filled in as the graph is
    read).
    """

    def linked_type(validator, expected, value, schema) -> Iterator[ValidationError]:
        """``type`` on a literal; on a reference, an error when the type its output schema declares
        (an integer counting as a number) shares none with ``expected``.
        """
        if not is_link(value):
            yield from Draft202012Validator.VALIDATORS["type"](validator, expected, value, schema)
            return
        source = schema_at(known[value["$from"]], value["path"]).get("type")
        if source:
            source = {source} if isinstance(source, str) else set(source)
            expected = {expected} if isinstance(expected, str) else set(expected)
            if "integer" in source:
                source.add("number")
            if not source & expected:
                yield ValidationError("Referenced output type is incompatible with the input contract")

    return validators.extend(TemplateValidator, {"type": linked_type})


def check_links(value: Any, known: Mapping[str, Mapping[str, Any]]) -> None:
    """Every reference in ``value`` is well formed and names an earlier step and a path its output
    schema allows.
    """
    if is_link(value):
        Link.check(value, "output reference")
        if value["$from"] not in known:
            raise ValueError("Output references must name an earlier step")
        schema_at(known[value["$from"]], value["path"])
        if "else" in value:
            check_links(value["else"], known)
    elif isinstance(value, dict):
        for child in value.values():
            check_links(child, known)
    elif isinstance(value, list):
        for child in value:
            check_links(child, known)


def check_size(graph: Mapping[str, Any], defaults: Mapping[str, Any]) -> None:
    """A graph has at most ``limits.graph_steps`` steps."""
    limit = defaults["limits"]["graph_steps"]
    if len(graph["steps"]) > limit:
        raise ValueError(f"A workflow graph has at most {limit} steps (limits.graph_steps)")


def check_stop_conditions(step: Mapping[str, Any], output_schema: Mapping[str, Any]) -> None:
    """Each stop condition reads a path the step's output declares; numeric comparisons have numeric
    thresholds.
    """
    for stop in step.get("stop_if", []):
        for condition in conditions(stop):
            schema_at(output_schema, condition["path"])
            if condition["op"] in NUMERIC_COMPARISONS and type(condition["value"]) not in (int, float):
                raise ValueError(f"{condition['op']} requires a numeric stop threshold")


def resolve(value: Any, results: Mapping[str, Any]) -> Any:
    """``value`` with every reference replaced by the referenced result (or its fallback when that
    step was skipped).
    """
    if is_link(value):
        if value["$from"] not in results and "else" in value:
            return resolve(value["else"], results)
        return value_at(results[value["$from"]], value["path"])
    if isinstance(value, dict):
        return {key: resolve(child, results) for key, child in value.items()}
    if isinstance(value, list):
        return [resolve(child, results) for child in value]
    return value
