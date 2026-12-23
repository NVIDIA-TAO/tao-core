# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The generic step builder: a step type's ``build`` list (spec 5.4, declared in its gear's
``steps.yaml``) becomes ``plan.add``/``plan.give`` calls — no Python builder needed.

The whole grammar, one row per form. ``khai.core.cv.workflows.declarations.check_build`` refuses a
list that uses anything else when the step catalog loads; the names both sides share live there.

======================================  ==========================================================
Form                                    Meaning
======================================  ==========================================================
**A build entry** (one Job)
``component: <id or reference>``        the component: a literal id or a reference
                                        (``{$operation: evaluate}``, ``{$binding: analyzer}``)
``capability: <name>`` + ``of: bound_model``  in place of ``component``: the capability the bound
                                        model's image published in ``capabilities.provides`` —
                                        the Job's component is that entry's ``operation.<model>``
                                        (``capability_not_offered`` when the image provides it
                                        not)
``capability: <name>`` + ``of: task``       the engine's own component for the capability
                                        (``evaluate_predictions``: every image runs it)
``request: <mapping or reference>``     the Job input: a mapping of fields, or one reference for
                                        the whole input
``id: <suffix>``                        a helper Job, named ``<step id>_<suffix>``; the first kept
                                        entry without ``id`` is the step's own Job (``<step id>``),
                                        later ones take their position (``<step id>_<position>``)
``when: <reference>``                   the entry is dropped when the reference resolves to false
                                        or null
``stop_if: [<stop item>, ...]``         the Job's stop rules
``give: {<slot>: [<path>]}``            the slot then reads that path of the entry's result
                                        (``plan.give``), in the order written
``record: {<state list>: [<path>]}``    append a reference to that path of the entry's result to
                                        a run-state list: the engine's ``kept``, or a name a
                                        gear declares in ``gear.yaml`` ``state:`` (after the
                                        entry's ``give``)
``prepare: {component, request}``       one precondition Job, ``<entry id>_prepare``, added before
                                        the entry's own
**A request value**
any JSON literal                        itself
``{$option: name}``                     the step's resolved option (null for a declared option the
                                        step left unset: a nullable option without a default)
``{$setting: name}``                    a workflow setting the run was given (``plan.settings``)
``{$slot: name}``                       the reference a slot holds; ``name`` is a literal, a
                                        ``{option}`` placeholder or a nested ``{$option: ...}``
``{$dataset: role}``                    a dataset role's snapshot reference (``plan.dataset``); the
                                        role is named like a slot
``{$state: name}``                      run state, copied: the engine's own (``trained``,
                                        ``round``, ``rounds``, ``kept``, ``kpi``, ``scoring``,
                                        ``patience``) or a name a gear declares in
                                        ``gear.yaml`` ``state:`` (null until a step sets it)
``{$binding: path}``                    a field of the model binding (``model``, ``pack``,
                                        ``config``, ``options``, or a ``spec`` field such as
                                        ``analyzer``, ``failure_kinds``)
``{$context: path}``                    a member of the run's RunContext document, as its marker
                                        ``{"$context": path}`` — the value is resolved where the
                                        request runs, so use it only inside a decide request's
                                        ``input`` (the document travels in the Job's inputs)
``{$step: suffix}``                     the result reference of an earlier entry of the list (its
                                        ``id``, or its position when it has none)
``{$answerer: name}``                   true when the run's answerer is the named one
``{$operation: name}``                  the bound model's operation component
                                        (``operation.<model>``)
``{$default: [path]}``                  a site default (``plan.defaults``); the path must exist
``{$not: <reference>}``                 true when the reference resolves to false or null, else
                                        false
**Beside a reference's form**
``path: [...]``                         a path into what the reference resolves to: a result
                                        reference gets the path added (its fallback is not kept,
                                        as ``output_of(ref["$from"], *ref["path"], ...)``); any
                                        other value is walked, null when the path is absent
``optional: true``                      on ``{$slot: name}`` only: null when no step gave the slot
                                        (without it that is an error)
**A stop item**
``{path, equals, cause}``               stop when the result's value at ``path`` equals ``equals``
                                        (a literal or a reference); ``cause`` is the engine's
                                        (``StopCause``) or the gear's own text, whose contract
                                        reason its ``gear.yaml`` ``stops`` gives
``{kpi: true}``                         the rules the run's KPI makes (``kpi_stop(plan.kpi)``: none
                                        when no objective has a target)
``{path, op, value, reason}``           the engine's own stop condition, passed through
``when: <reference>``                   on any stop item: dropped when false or null
**A name written as** ``{option}``
a request key                           the field is named by the option's value
a ``give`` slot or path part            the slot or path part the option names
a ``$slot`` / ``$dataset`` operand      the slot or role the option names
======================================  ==========================================================

Rules that hold everywhere: a request field that resolves to null is left out, in the request
mapping and in the mappings written inside it (a value a reference resolves to is passed whole);
a request key or ``give`` slot whose ``{option}`` is null is left out, as ``needs`` / ``gives``
leave out such a slot; an option the step type does not declare is an error. A list that cannot
be laid out on the plan (a slot no step gave, a dataset role the run lacks, a KPI stop rule without
a KPI…) fails with a ``ValueError`` that names the step (``Step <type> (<id>)``) and the form.
"""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from khai.core.cv.errors import fail
from khai.core.cv.vocab import Answerer, ErrorCode, Operation, operation_component
from khai.core.cv.workflows.declarations import (
    BUILD_RECORDS,
    BUILD_STATES,
    BuildReference,
    build_reference,
    placeholder,
)
from khai.core.cv.workflows.engine import EVALUATE_PREDICTIONS_COMPONENT
from khai.core.errors import CapabilityError
from khai.harness.cv.runner.engine import output_of, stop_when
from khai.harness.cv.runner.engine.graph import is_link
from khai.harness.cv.runner.steps.checker import kpi_stop

_MISSING = object()


@dataclass(frozen=True)
class Scope:
    """What one step's build list resolves against: the step as errors name it (``type (id)``), its
    options (a declared option the step left unset is null), the plan being laid out, and the
    result references of the entries added so far (``{$step: suffix}``).
    """

    step: str
    options: Mapping[str, Any]
    plan: Any
    results: dict[str, Any]


# The capabilities a ``{capability: name, of: task}`` entry resolves: the engine's own components
# (``core.cv.workflows.engine.ENGINE_ENTRY``) — every image runs them, never a model's image.
_ENGINE_CAPABILITIES = {
    Operation.EVALUATE_PREDICTIONS.value: EVALUATE_PREDICTIONS_COMPONENT,
}


def _fail(scope: Scope, form: str, problem: str) -> None:
    """Raise the ``ValueError`` of a build list that cannot be laid out, naming the step and the form."""
    raise ValueError(f"Step {scope.step}: build {form}: {problem}")


def _holds(value: Any) -> bool:
    """Whether a condition's value holds: anything but false and null (``when``, ``$not``)."""
    return value is not None and value is not False


def _option(name: Any, scope: Scope) -> Any:
    """The step's resolved option ``name`` (``builder`` fills the declared options the step left
    unset with null, so only a name the step type does not declare is missing here).
    """
    if name not in scope.options:
        _fail(scope, f"reference {{$option: {name}}}", "the step has no such option")
    return scope.options[name]


def _named(value: Any, scope: Scope) -> Any:
    """A name a build list writes — a request key, a ``give`` slot or path part, the operand of
    ``$slot`` / ``$dataset``: a ``{option}`` placeholder is the option's value, a nested reference
    resolves, anything else is itself.
    """
    name = placeholder(value)
    if name is not None:
        return _option(name, scope)
    reference = build_reference(value)
    return value if reference is None else _reference(reference, scope)


def _at(value: Any, path: tuple) -> Any:
    """``path`` into a resolved value: a result reference gets the path added (without its
    fallback, as the coded builders derive one result path from another); any other value is
    walked, null when the path is absent.
    """
    if is_link(value):
        return output_of(value["$from"], *value["path"], *path)
    for part in path:
        if isinstance(value, Mapping) and part in value:
            value = value[part]
        elif isinstance(value, list) and type(part) is int and 0 <= part < len(value):
            value = value[part]
        else:
            return None
    return value


def _form_option(reference: BuildReference, scope: Scope) -> Any:
    """The step's resolved option."""
    return _option(reference.operand, scope)


def _form_setting(reference: BuildReference, scope: Scope) -> Any:
    """The workflow setting the run was given (``None`` when it was not)."""
    return scope.plan.settings.get(reference.operand)


def _form_slot(reference: BuildReference, scope: Scope) -> Any:
    """The reference the named slot holds; null for an ``optional`` slot no step gave, and for a
    slot named by a null option.
    """
    name, slots = _named(reference.operand, scope), scope.plan.slots
    if name is None or (reference.optional and name not in slots):
        return None
    if name not in slots:
        _fail(scope, f"reference {{$slot: {name}}}", "no step gave that slot")
    return slots[name]


def _form_dataset(reference: BuildReference, scope: Scope) -> Any:
    """The snapshot reference of the named dataset role."""
    role = _named(reference.operand, scope)
    try:
        return scope.plan.dataset(role)
    except KeyError:
        _fail(scope, f"reference {{$dataset: {role}}}", "the run was given no such dataset role")


def _form_state(reference: BuildReference, scope: Scope) -> Any:
    """The named run state, copied: the engine's own (``BUILD_STATES``) or one of the gears'
    (``plan.state``).
    """
    name, plan = reference.operand, scope.plan
    if name in BUILD_STATES:
        return deepcopy(getattr(plan, name))
    if name not in plan.state:
        _fail(
            scope,
            f"reference {{$state: {name}}}",
            f"the run state is one of {sorted(BUILD_STATES | set(plan.state))} (the engine's and "
            "what the gears declare in gear.yaml state)",
        )
    return deepcopy(plan.state[name])


def _form_binding(reference: BuildReference, scope: Scope) -> Any:
    """A field of the model binding (a dotted path); a field the binding lacks falls back to its
    spec's (``analyzer``, ``failure_kinds``, ``configuration``…).
    """
    binding = scope.plan.binding
    if binding is None:  # a model-free run: every binding field is null
        return None
    value: Any = binding
    for part in str(reference.operand).split("."):
        found = getattr(value, part, _MISSING)
        if found is _MISSING and value is binding:
            found = getattr(getattr(value, "spec", None), part, _MISSING)
        if found is _MISSING:
            _fail(
                scope,
                f"reference {{$binding: {reference.operand}}}",
                f"the binding has no field {part!r}",
            )
        value = found
    return value


def _form_context(reference: BuildReference, scope: Scope) -> Any:
    """The marker a decide request's input carries for a RunContext member: the run context's
    sha256 travels in the request's ``context``, and the image resolves the member there.
    """
    return {"$context": str(reference.operand)}


def _form_step(reference: BuildReference, scope: Scope) -> Any:
    """The result reference of an earlier entry of the list (its ``id`` or position)."""
    name = str(reference.operand)
    if name not in scope.results:
        _fail(
            scope,
            f"reference {{$step: {name}}}",
            f"no earlier entry of the list was added under that id or position "
            f"(added so far: {sorted(scope.results)})",
        )
    return scope.results[name]


def _form_answerer(reference: BuildReference, scope: Scope) -> Any:
    """Whether the run's answerer is the named one (a ``vocab.Answerer``)."""
    return scope.plan.answerer == Answerer(reference.operand)


def _form_operation(reference: BuildReference, scope: Scope) -> Any:
    """The bound model's operation component (``operation.<model>``)."""
    return operation_component(reference.operand, scope.plan.binding.model)


def _form_default(reference: BuildReference, scope: Scope) -> Any:
    """The site default at the operand's path (``plan.defaults``), copied; the path must exist."""
    value: Any = scope.plan.defaults
    for part in reference.operand:
        if not isinstance(value, Mapping) or part not in value:
            _fail(
                scope,
                f"reference {{$default: {reference.operand}}}",
                f"the site defaults have no {part!r} there",
            )
        value = value[part]
    return deepcopy(value)


def _form_not(reference: BuildReference, scope: Scope) -> Any:
    """True when the operand's reference resolves to false or null."""
    return not _holds(_resolve(reference.operand, scope))


# One resolver per form of ``declarations.BUILD_FORMS``.
_FORMS = {
    "option": _form_option,
    "setting": _form_setting,
    "slot": _form_slot,
    "dataset": _form_dataset,
    "state": _form_state,
    "binding": _form_binding,
    "context": _form_context,
    "step": _form_step,
    "answerer": _form_answerer,
    "operation": _form_operation,
    "default": _form_default,
    "not": _form_not,
}


def _reference(reference: BuildReference, scope: Scope) -> Any:
    """One reference resolved (``_FORMS``), then its ``path`` followed."""
    handler = _FORMS.get(reference.form)
    if handler is None:
        _fail(
            scope,
            f"reference {{${reference.form}: ...}}",
            f"unknown form; the forms are {', '.join(f'${form}' for form in sorted(_FORMS))}",
        )
    value = handler(reference, scope)
    return _at(value, reference.path) if reference.path else value


def _resolve(value: Any, scope: Scope) -> Any:
    """``value`` with every reference resolved: a mapping's fields (``_fields``) and a list's items
    recurse; a literal is copied.
    """
    reference = build_reference(value)
    if reference is not None:
        return _reference(reference, scope)
    if isinstance(value, Mapping):
        return _fields(value, scope)
    if isinstance(value, list):
        return [_resolve(item, scope) for item in value]
    return deepcopy(value)


def _fields(mapping: Mapping[str, Any], scope: Scope) -> dict:
    """A mapping the build list writes, resolved: a ``{option}`` key is the option's value, and a
    field whose key or value resolves to null is left out.
    """
    resolved = {}
    for key, value in mapping.items():
        key, value = _named(key, scope), _resolve(value, scope)
        if key is not None and value is not None:
            resolved[key] = value
    return resolved


def _component(entry: Mapping[str, Any], scope: Scope) -> str:
    """The entry's component id: a literal or a reference resolved to it; a ``{capability: name,
    of: bound_model}`` entry resolves to the ``operation.<model>`` component of the capability the
    bound model's image published (``plan.provides``), refused ``capability_not_offered`` when no
    configured image offers it; a ``{capability: name, of: task}`` entry resolves to the engine's
    own component for the capability (``_ENGINE_CAPABILITIES``) — every image runs it.
    """
    capability = entry.get("capability")
    if capability is None:
        return str(_resolve(entry.get("component"), scope))
    if entry.get("of") == "task":
        component = _ENGINE_CAPABILITIES.get(capability)
        if component is not None:
            return component
        fail(
            ErrorCode.CAPABILITY_NOT_OFFERED,
            f"Step {scope.step}: capability {capability} has no engine component "
            f"(of: task resolves {sorted(_ENGINE_CAPABILITIES)})",
            kind=CapabilityError,
            remediation="Name the component directly, or bind the capability of: bound_model",
        )
    offered = (scope.plan.provides or {}).get(capability) or {}
    operation, binding = offered.get("operation"), scope.plan.binding
    if operation is None or binding is None:
        fail(
            ErrorCode.CAPABILITY_NOT_OFFERED,
            f"Step {scope.step}: the bound model's image offers no {capability} capability "
            f"(offered: {sorted(scope.plan.provides or {}) or 'none'})",
            kind=CapabilityError,
            remediation=f"Bind a model whose image provides {capability}, or configure the site "
            "with an image that does",
        )
    return operation_component(operation, binding.model)


def _request(entry: Mapping[str, Any], scope: Scope) -> Any:
    """The entry's Job input: its ``request`` mapping's resolved fields (``schema_version`` is a
    field the gear declares when its component needs it), or the whole ``request`` reference
    resolved (the input may itself be an ``output_of`` link).
    """
    request = entry.get("request")
    return _resolve({} if request is None else request, scope)


def _kept(item: Mapping[str, Any], scope: Scope) -> bool:
    """Whether a build entry or stop item stays: it has no ``when``, or its ``when`` holds."""
    condition = item.get("when")
    return condition is None or _holds(_resolve(condition, scope))


def _stop(item: Mapping[str, Any], scope: Scope) -> list:
    """One ``stop_if`` item as graph stop conditions: the KPI's rules for ``{kpi: true}``, one
    condition for ``{path, equals, cause}`` or the engine's own ``{path, op, value, reason}``
    (``equals`` / ``value`` may be a reference).
    """
    if "kpi" in item:
        if scope.plan.kpi is None:
            _fail(scope, "stop_if {kpi: true}", "the run has no KPI")
        return kpi_stop(scope.plan.kpi)
    if "equals" in item:
        return [stop_when(item["path"], _resolve(item["equals"], scope), item["cause"])]
    stop = {key: value for key, value in item.items() if key != "when"}
    if "value" in stop:
        stop["value"] = _resolve(stop["value"], scope)
    return [stop]


def _stops(entry: Mapping[str, Any], scope: Scope) -> list:
    """The entry's ``stop_if`` as graph stop conditions, without the items their ``when`` drops."""
    stops = []
    for item in entry.get("stop_if") or []:
        if _kept(item, scope):
            stops.extend(_stop(item, scope))
    return stops


def _give_path(path: list, scope: Scope) -> list:
    """A ``give`` path with its ``{option}`` parts resolved; a part named by a null option is an
    error (a path cannot skip a part).
    """
    parts = [_named(part, scope) for part in path]
    if any(part is None for part in parts):
        _fail(scope, f"give path {path}", "an option that names a path part is null")
    return parts


def _add(entry: Mapping[str, Any], entry_id: str, scope: Scope) -> None:
    """Add one entry's Jobs to the plan (its ``prepare`` Job first), give its slots and record its
    result in the run state it names.
    """
    plan = scope.plan
    prepare = entry.get("prepare")
    if prepare:
        plan.add(f"{entry_id}_prepare", (_component(prepare, scope), _request(prepare, scope)))
    plan.add(entry_id, (_component(entry, scope), _request(entry, scope)), _stops(entry, scope))
    for slot, path in (entry.get("give") or {}).items():
        name = _named(slot, scope)
        if name is not None:
            plan.give(name, entry_id, *_give_path(path, scope))
    for state, path in (entry.get("record") or {}).items():
        _record(state, output_of(entry_id, *path), scope)


def _record(state: str, value: Any, scope: Scope) -> None:
    """Append ``value`` to the run-state list ``state``: the engine's own (``BUILD_RECORDS``) or
    one of the gears' (``plan.state``).
    """
    plan = scope.plan
    if state in BUILD_RECORDS:
        getattr(plan, state).append(value)
    elif state in plan.state:
        plan.record(state, value)
    else:
        known = sorted(BUILD_RECORDS | set(plan.state))
        _fail(scope, f"record {state}", f"the run-state lists are {known}")


def build_step(entries, step_id: str, scope: Scope) -> None:
    """Lay out one step type's ``build`` list on ``scope.plan``: each entry its ``when`` keeps adds
    its Job, gives its slots and records its result. The step's own Job is the first kept entry
    without ``id`` (it keeps ``step_id``); ``id`` suffixes helper entries (``<step_id>_<id>``),
    other unnamed entries take their position. ``{$step: suffix}`` references resolve to the
    earlier entries' ``output_of`` results — by the entry's ``id``, or its position (``"0"``,
    ``"1"``…) when it has none.
    """
    main_seen = False
    for index, entry in enumerate(entries):
        if not _kept(entry, scope):
            continue
        name = entry.get("id")
        if name is None and not main_seen:
            entry_id, main_seen = step_id, True
        else:
            entry_id = f"{step_id}_{name or index}"
        _add(entry, entry_id, scope)
        scope.results[name or str(index)] = output_of(entry_id)


def builder(name: str, declared):
    """The ``steps.builder`` callable for step type ``name`` whose declaration (``declared``: its
    ``StepType``) carries ``build``. The resolved options carry defaults only
    (``workflows.steps.options``), so a declared option without one that the step left unset is
    absent from them: it reads as null (``{$option: name}`` then leaves its request field out)
    instead of failing as an unknown option.
    """
    entries = [entry.model_dump() for entry in declared.build]
    unset = dict.fromkeys(declared.options)

    def build(plan, step_id, options):
        build_step(entries, step_id, Scope(f"{name} ({step_id})", {**unset, **options}, plan, {}))

    return build
