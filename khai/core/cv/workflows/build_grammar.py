# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate references, operands and state in declarative step builds."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Iterator, Optional

from khai.core.cv.vocab import Answerer
from khai.core.cv.workflows.steps import _PLACEHOLDER

# ``{$state: name}``: the run state the engine itself keeps, which every build entry may read.
BUILD_STATES = frozenset({"trained", "round", "rounds", "kept", "kpi", "scoring", "patience"})
# ``record``: the engine's own run-state lists a build entry may append its result to.
BUILD_RECORDS = frozenset({"kept", "trained"})

# ---- the build grammar ---------------------------------------------------------------------------
BUILD_FORMS = frozenset(
    {
        "option",
        "setting",
        "slot",
        "dataset",
        "state",
        "binding",
        "context",
        "step",
        "answerer",
        "operation",
        "default",
        "not",
    }
)
REFERENCE_FIELDS = frozenset({"path", "optional"})  # what a reference may carry beside its form
_STOP_SHAPES = (
    frozenset({"path", "equals", "cause"}),
    frozenset({"kpi"}),
    frozenset({"path", "op", "value", "reason"}),
)
_PREPARE_FIELDS = frozenset({"component", "request"})


@dataclass(frozen=True)
class BuildReference:
    """One ``{$form: operand}`` reference of a build list, with the fields it carries beside the
    form: ``path`` (into what it resolves to) and ``optional`` (a slot no step may have given).
    """

    form: str
    operand: Any
    path: tuple = ()
    optional: bool = False


def placeholder(text: Any) -> Optional[str]:
    """The option a ``{option}`` placeholder names (``needs``, ``gives`` and build lists use
    them); ``None`` for any other value.
    """
    match = _PLACEHOLDER.match(text) if isinstance(text, str) else None
    return match.group(1) if match else None


def build_reference(value: Any) -> Optional[BuildReference]:
    """``value`` as a reference when it is a mapping with a ``$form`` key, else ``None``.
    ``ValueError`` when it has two forms, a field beside the form that is not ``path`` or
    ``optional``, a ``path`` that is not a list of names and positions, or an ``optional`` that is
    not a boolean.
    """
    if not isinstance(value, Mapping):
        return None
    forms = [key for key in value if isinstance(key, str) and key.startswith("$")]
    if not forms:
        return None
    beside = [key for key in value if key not in forms and key not in REFERENCE_FIELDS]
    if len(forms) > 1 or beside:
        raise ValueError(
            f"reference {dict(value)}: a reference is one {{$form: operand}} with only "
            f"{' and '.join(sorted(REFERENCE_FIELDS))} beside it"
        )
    path, optional = value.get("path", []), value.get("optional", False)
    if not isinstance(path, list) or any(type(part) not in (str, int) for part in path):
        raise ValueError(f"reference {dict(value)}: path is a list of names and positions")
    if not isinstance(optional, bool):
        raise ValueError(f"reference {dict(value)}: optional is true or false")
    return BuildReference(forms[0][1:], value[forms[0]], tuple(path), optional)


def _check_option(name: Any, options: frozenset) -> None:
    """``name`` is an option the step type declares."""
    if name not in options:
        raise ValueError(
            f"option {name!r}: the step type declares no such option (it has {sorted(options)})"
        )


def _one_of(known: tuple, what: str):
    """An operand check: the operand is one of ``known`` (``what``: how the message calls them)."""

    def check(operand: Any, options: frozenset) -> None:
        if operand not in known:
            raise ValueError(f"{operand!r} is not {what}: one of {', '.join(known)}")

    return check


def _check_name(operand: Any, options: frozenset) -> None:
    """An operand that names a slot or a role: a literal, a ``{option}`` placeholder or a nested
    reference.
    """
    if build_reference(operand) is not None:
        _check_value(operand, options)
    elif placeholder(operand) is not None:
        _check_option(placeholder(operand), options)
    elif not isinstance(operand, str):
        raise ValueError(f"{operand!r} is not a name, a {{option}} placeholder or a reference")


def _check_text(operand: Any, options: frozenset) -> None:
    """An operand that is a plain name (a setting, a binding field, an entry's id or position)."""
    if type(operand) not in (str, int):
        raise ValueError(f"{operand!r} is not a name")


def _check_operation(operand: Any, options: frozenset) -> None:
    """``{$operation: name}``: the name of an operation of the bound model. Any name: it is valid
    when the model's image offers it, and the list is laid out only when the binding has a
    component for it (``operation.<model>``).
    """
    if not isinstance(operand, str) or not operand:
        raise ValueError(f"{operand!r} is not the name of a model operation")


def _check_default(operand: Any, options: frozenset) -> None:
    """``{$default: [path]}``: a non-empty list of names."""
    if not isinstance(operand, list) or not operand or any(type(part) is not str for part in operand):
        raise ValueError(f"{operand!r} is not a path into the site defaults (a list of names)")


def _check_condition(value: Any, options: frozenset) -> None:
    """A ``when`` value or the operand of ``{$not: ...}``: one reference."""
    if build_reference(value) is None:
        raise ValueError(f"{value!r} is not a {{$form: operand}} reference")
    _check_value(value, options)


_OPERANDS = {
    "option": _check_option,
    "answerer": _one_of(Answerer.values(), "an answerer"),
    "operation": _check_operation,
    "slot": _check_name,
    "dataset": _check_name,
    "default": _check_default,
    "not": _check_condition,
}


def _check_value(value: Any, options: frozenset) -> None:
    """Every reference inside ``value`` uses a known form with a valid operand, and every
    ``{option}`` request key names a declared option.
    """
    reference = build_reference(value)
    if reference is not None:
        if reference.form not in BUILD_FORMS:
            known = ", ".join(f"${form}" for form in sorted(BUILD_FORMS))
            raise ValueError(f"unknown form {{${reference.form}: ...}}; the forms are {known}")
        if reference.optional and reference.form != "slot":
            raise ValueError(f"{{${reference.form}: ...}}: only {{$slot: name}} may be optional")
        try:
            _OPERANDS.get(reference.form, _check_text)(reference.operand, options)
        except ValueError as error:
            raise ValueError(f"{{${reference.form}: ...}}: {error}") from None
    elif isinstance(value, Mapping):
        for key, item in value.items():
            if placeholder(key) is not None:
                _check_option(placeholder(key), options)
            _check_value(item, options)
    elif isinstance(value, list):
        for item in value:
            _check_value(item, options)


def _check_stop(stop: Mapping[str, Any], options: frozenset) -> None:
    """One ``stop_if`` item: ``{path, equals, cause}``, ``{kpi: true}`` or the engine's own
    ``{path, op, value, reason}``, each with an optional ``when``.
    """
    if frozenset(stop) - {"when"} not in _STOP_SHAPES:
        raise ValueError(
            f"stop_if item with fields {sorted(stop)}: an item is {{path, equals, cause}}, "
            "{kpi: true} or {path, op, value, reason}, each with an optional when"
        )
    if "kpi" in stop and stop["kpi"] is not True:
        raise ValueError(f"stop_if item {{kpi: {stop['kpi']!r}}}: the value is true")
    if "when" in stop:
        _check_condition(stop["when"], options)
    for key in ("equals", "value"):
        _check_value(stop.get(key), options)


def _check_paths(entry: Mapping[str, Any], options: frozenset) -> None:
    """An entry's ``give`` (slot -> result path; ``{option}`` placeholders allowed in both) and
    ``record`` (run-state list -> result path).
    """
    for slot, path in entry["give"].items():
        for part in (slot, *path):
            if placeholder(part) is not None:
                _check_option(placeholder(part), options)
            elif type(part) not in (str, int):
                raise ValueError(f"give {slot}: {part!r} is not a name or a position")
    for state, path in entry["record"].items():
        if any(type(part) not in (str, int) for part in path):
            raise ValueError(f"record {state}: the path is a list of names and positions")


def _check_entry(entry: Mapping[str, Any], options: frozenset) -> None:
    """One ``build`` entry (a ``BuildEntry`` as plain data) against the grammar."""
    capability = entry.get("capability")
    if capability is not None:
        if not isinstance(capability, str) or not capability:
            raise ValueError(f"capability {capability!r} is not a name")
        if entry.get("of") not in ("bound_model", "task"):
            raise ValueError(
                f"capability {capability!r}: `of` is `bound_model` (the bound model's image's "
                "published operation) or `task` (the engine's own component for the capability)"
            )
    else:
        _check_value(entry["component"], options)
    _check_value(entry["request"], options)
    if entry["when"] is not None:
        _check_condition(entry["when"], options)
    for stop in entry["stop_if"]:
        _check_stop(stop, options)
    _check_paths(entry, options)
    prepare = entry["prepare"]
    if prepare is not None:
        if "component" not in prepare or set(prepare) - _PREPARE_FIELDS:
            raise ValueError(f"prepare with fields {sorted(prepare)}: it is {{component, request}}")
        _check_value(prepare["component"], options)
        _check_value(prepare.get("request"), options)


def _references(value: Any) -> Iterator[BuildReference]:
    """Every reference inside ``value``, the ones nested in a reference's operand included."""
    reference = build_reference(value)
    if reference is not None:
        yield reference
        yield from _references(reference.operand)
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _references(item)
    elif isinstance(value, list):
        for item in value:
            yield from _references(item)


def check_states(entry: Mapping[str, Any], states: frozenset) -> None:
    """Every ``{$state: name}`` of a build entry reads, and every ``record`` key appends to, the
    engine's own run state or one of ``states`` (the names the installed gears declare in
    ``gear.yaml`` ``state:``); ``ValueError`` naming the unknown name and the known ones.
    """
    readable = sorted(BUILD_STATES | states)
    for reference in _references({key: value for key, value in entry.items() if key != "record"}):
        if reference.form == "state" and reference.operand not in readable:
            raise ValueError(
                f"{{$state: ...}}: {reference.operand!r} is not run state a build entry may read: "
                f"one of {', '.join(readable)}"
            )
    recordable = sorted(BUILD_RECORDS | states)
    for state in entry.get("record") or {}:
        if state not in recordable:
            raise ValueError(f"record {state}: the run-state lists are {', '.join(recordable)}")


def check_entry(entry: Mapping[str, Any], names: "StepNames") -> None:
    """One build entry (a ``BuildEntry`` as plain data) against the grammar and the names its
    step may use (``names``); ``ValueError`` naming the problem. A declared ``build`` list and
    the list a ``layout`` decision returns pass the same check.
    """
    _check_entry(entry, names.options)
    check_states(entry, names.states)


@dataclass(frozen=True)
class StepNames:
    """The names one step type's build entries may use: its declared ``options`` and the
    run-state names the gears declare (``states``).
    """

    options: frozenset
    states: frozenset
