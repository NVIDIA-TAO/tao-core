# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A gear's decisions in its image: what a plug-in registers (``Decision``), what a decision function
receives (``DecisionCall``) and the ``decide`` flow a Job whose operation is ``decide`` runs.

A decision function is pure: JSON in (``DecisionCall.input``, the submitted ``answer`` and whether it
may ``ask``), JSON out — ``{"decision", "reason"}``, or ``{"pending": {...}}`` when it asks
(``khai.core.cv.schema.decisions``). A plug-in's ``register()`` adds each one to
``Registries.decisions`` (a ``DecisionTable``: a component registers once). ``decide`` looks the
request's component up, checks the ``input`` against its input schema, calls it and checks what it
returned: one of the two forms, a ``decision`` inside its output schema, and no ``pending`` unless
the request allowed asking. It needs no model pack and no GPU.

A request may name the run's ``RunContext`` document by ``context`` (its sha256, staged into the
Job's inputs) and carry ``{"$context": <dot.path>}`` markers where it would carry one of its
members: ``decide`` resolves them before the input check, so a decision function reads
``call.input`` exactly as if the fields had travelled inline (a request without ``context`` keeps
them inline — the recorded requests of older runs). ``call.context`` (or ``context(call)``) is the
document itself, for fields the input does not carry; each document is loaded and parsed once per
process (``_CONTEXTS``, by sha256).
"""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from khai.core.cv.schema.decisions import (
    CONTEXT_MARKER,
    RUN_CONTEXT_SCHEMA,
    DecideRequest,
    DecideResult,
    PendingDecision,
    resolve_markers,
)
from khai.core.cv.validation import check_json
from khai.core.cv.vocab import ErrorCode
from khai.core.errors import KhaiError, ValidationError

# The RunContext documents this process already parsed, by sha256 (each staged file is read once).
_CONTEXTS: dict[str, Mapping[str, Any]] = {}


@dataclass(frozen=True)
class DecisionCall:
    """What a decision function receives: its ``input``, the submitted ``answer`` (``None`` until
    the decision was answered), ``ask`` (false: answer from the gear's own default, never
    ``pending``) and the run's ``context`` (the ``RunContext`` document the request named, or
    empty when it named none).
    """

    input: Mapping[str, Any]
    answer: Mapping[str, Any] | None
    ask: bool
    context: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Decision:
    """One registered decision component: its name, the decision point it answers (``None`` for a
    rule that never asks), the JSON Schemas of ``DecisionCall.input`` and of the ``decision`` value,
    and the function.
    """

    component: str
    point: str | None
    input_schema: Mapping[str, Any]
    output_schema: Mapping[str, Any]
    decide: Callable[[DecisionCall], Mapping[str, Any]]


class DecisionTable(dict[str, Decision]):
    """``Registries.decisions``: component name -> ``Decision``. A component registers once, under
    its own name; a second registration is a ``ValidationError`` (``invalid_arguments``).
    """

    def __setitem__(self, component: str, decision: Decision) -> None:
        """Register ``decision`` under ``component`` (its own name), once."""
        if component != decision.component:
            raise ValidationError(
                ErrorCode.INVALID_ARGUMENTS.value,
                f"Decision {decision.component} cannot register under the name {component}",
            )
        if component in self:
            raise ValidationError(
                ErrorCode.INVALID_ARGUMENTS.value,
                f"Decision component {component} is registered twice",
            )
        super().__setitem__(component, decision)

    def add(self, decision: Decision) -> None:
        """Register ``decision`` under its component name."""
        self[decision.component] = decision

    def register_entries(self, entries: Mapping[str, Mapping[str, Any]]) -> None:
        """Register the decision definitions declared by a gear."""
        for component, entry in entries.items():
            self.add(Decision(component=component, **entry))

    def update(self, *tables: Mapping[str, Decision]) -> None:
        """Register every decision of ``tables`` (each one once)."""
        for table in tables:
            for component, decision in table.items():
                self[component] = decision

    def __ior__(self, table: Mapping[str, Decision]) -> "DecisionTable":
        """``decisions |= table``: the same as ``update``."""
        self.update(table)
        return self


def register_gear_decisions(tables: Any, decisions: Mapping[str, Mapping[str, Any]]) -> None:
    """Add a gear's decisions (its ``DECISIONS`` map of component name -> definition) to the
    plug-in's registries, each under its component name."""
    tables.decisions.register_entries(decisions)


def context(call: DecisionCall) -> Mapping[str, Any]:
    """The ``RunContext`` document a decision's call names (``DecisionCall.context``), empty when
    the request named none.
    """
    return call.context


def _context_sha(request: Mapping[str, Any]) -> str | None:
    """The sha256 the request's ``context`` names, or ``None``."""
    named = request.get("context")
    if named is None:
        return None
    if not isinstance(named, Mapping) or set(named) != {"sha256"}:
        raise ValidationError(
            ErrorCode.INVALID_ARGUMENTS.value,
            f"a decide request's context is {{sha256}}, not {named!r}",
        )
    return named["sha256"]


def _load_context(sha256: str, source: Any) -> Mapping[str, Any]:
    """The ``RunContext`` document ``sha256``, loaded once per process. ``source`` is the Job's
    staged inputs folder (the file ``<sha256>``), or a mapping of sha256 to document (the tests').
    ``ValidationError`` when it cannot be read or is not a run context.
    """
    cached = _CONTEXTS.get(sha256)
    if cached is not None:
        return cached
    document = None
    if isinstance(source, Mapping):
        document = source.get(sha256)
    elif source is not None:
        path = Path(source) / sha256
        if path.is_file():
            try:
                document = json.loads(path.read_text())
            except (OSError, ValueError):
                document = None
    if not isinstance(document, Mapping) or document.get("schema") != RUN_CONTEXT_SCHEMA:
        raise ValidationError(
            ErrorCode.INVALID_ARGUMENTS.value,
            f"The run context {sha256} is not a staged {RUN_CONTEXT_SCHEMA} document",
        )
    _CONTEXTS[sha256] = document
    return document


def _checked_request(request: Mapping[str, Any]) -> Mapping[str, Any]:
    """``request`` when it is a ``DecideRequest``; ``ValidationError`` (``invalid_arguments``)
    otherwise.
    """
    try:
        return DecideRequest.check(request, "decide request")
    except ValueError as error:
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, str(error)) from error


def _registered(request: Mapping[str, Any], decisions: Mapping[str, Decision]) -> Decision:
    """The registered decision a request names. ``ValidationError``: ``unknown_id`` naming the
    component and listing the registered ones, ``invalid_arguments`` when the request asks another
    decision point than the component answers.
    """
    component = request["component"]
    if component not in decisions:
        registered = ", ".join(sorted(decisions)) or "none"
        raise ValidationError(
            ErrorCode.UNKNOWN_ID.value,
            f"Unknown decision component {component} (registered: {registered})",
        )
    decision = decisions[component]
    asked = request.get("point")
    if None not in (asked, decision.point) and asked != decision.point:
        raise ValidationError(
            ErrorCode.INVALID_ARGUMENTS.value,
            f"Decision component {component} answers the point {decision.point}, not {asked}",
        )
    return decision


def _broken(decision: Decision, problem: str) -> KhaiError:
    """The error of a decision function that broke its contract (the gear's bug, not the caller's)."""
    return KhaiError(ErrorCode.SCHEMA.value, f"Decision {decision.component} {problem}")


def _checked_pending(pending: PendingDecision, decision: Decision, call: DecisionCall) -> None:
    """Refuse a ``pending`` the request did not allow (``ask`` false), one from a rule that
    answers no decision point, and one for another point than the component's.
    """
    if not call.ask:
        raise _broken(decision, "returned pending although the request does not ask (ask: false)")
    if decision.point is None:
        raise _broken(decision, "returned pending but answers no decision point")
    if pending.point != decision.point:
        raise _broken(decision, f"asked the point {pending.point}; it answers {decision.point}")


def _checked_result(result: Any, decision: Decision, call: DecisionCall) -> dict[str, Any]:
    """``result`` when it is one of the two ``DecideResult`` forms, its ``decision`` meets the
    component's output schema and its ``pending`` was allowed; ``KhaiError`` (``schema``) otherwise.
    """
    try:
        parsed = DecideResult.parse(result, "result")
    except ValueError as error:
        raise _broken(decision, f"returned no decide result: {error}") from error
    if parsed.pending is not None:
        _checked_pending(parsed.pending, decision, call)
        return dict(result)
    try:
        check_json(parsed.decision, decision.output_schema, "decision")
    except ValidationError as error:
        raise _broken(decision, f"returned a decision outside its output schema: {error}") from error
    return dict(result)


def decide(
    request: Mapping[str, Any],
    decisions: Mapping[str, Decision],
    context: Any = None,
) -> dict[str, Any]:
    """Run one decide request (``DecideRequest``) on the registered ``decisions`` and return its
    result document (``DecideResult``): the ``decision`` with its ``reason``, or the ``pending``
    question.

    ``context`` is where the request's run context is read: the Job's staged inputs folder, or a
    mapping of sha256 to document. ``ValidationError`` for a request that is not a
    ``DecideRequest``, an unknown component, a point the component does not answer, an ``input``
    outside the component's input schema, a context that cannot be read or a ``{$context:}``
    marker naming a member the document lacks; ``KhaiError`` (``schema``) when the decision
    function returns anything but a valid result. An error the decision function raises passes
    through.
    """
    request = _checked_request(request)
    decision = _registered(request, decisions)
    document = None
    sha256 = _context_sha(request)
    if sha256 is not None:
        document = _load_context(sha256, context)
    input_ = resolve_markers(request["input"], document)
    check_json(input_, decision.input_schema, f"input of decision {decision.component}")
    call = DecisionCall(input_, request.get("answer"), request["ask"], document or {})
    return _checked_result(decision.decide(call), decision, call)


__all__ = ["CONTEXT_MARKER", "Decision", "DecisionCall", "DecisionTable", "context", "decide"]
