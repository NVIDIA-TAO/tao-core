# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The agents' views of tool results.

A tool result is resent on every later model call of the turn, so a result that grows with a
site's catalog or a plan's evidence is shaped for the agent while the service's output — the
CLI's, the plan record's — never changes. An ``Action`` (``cv/loop/actions.py``) declares its
view in ``agent_view``; the khai.cv tool handler applies it to the output, after the action's
side effects. A view is pure: it never spills a result to a file and never does I/O.

- ``drop``: fields removed at dotted paths, ``[]`` walking a list's rows (``gears[].guide``
  removes each gear row's ``guide``).
- ``keep_fields``: a path that resolves to a list; each row keeps only the named fields
  (``{"steps": ("id", "gear", …)}``).
- ``detail``: agent-only parameters (``Param(agent_only=True)``) whose argument values restore
  the unshaped output — ``{"detail": {"full": "full", "schema": "full"}}`` returns the service's
  output as is when the call passes ``detail: "full"`` or ``"schema"``.
- ``select``: an optional last hook called with the unshaped output and the call's arguments; a
  ``Mapping`` result merges over the shaped view (the catalog's ``step`` puts back one row's full
  form), any other non-``None`` result replaces the view, ``None`` keeps it.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ViewSpec:
    """How a tool result is shaped for the agents (see the module docstring)."""

    drop: tuple[str, ...] = ()
    keep_fields: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    detail: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    select: Callable[[Any, Mapping[str, Any]], Any] | None = None


def apply_view(spec: ViewSpec, output: Any, arguments: Mapping[str, Any]) -> Any:
    """The result ``output`` as the model sees it, shaped by ``spec``; ``arguments`` is the
    call's, including its agent-only parameters."""
    for param, restoring in spec.detail.items():
        if arguments.get(param) in restoring:
            return output
    view = output
    for path in spec.drop:
        view = _drop_at(view, _segments(path))
    for path, fields in spec.keep_fields.items():
        view = _keep_at(view, path.split("."), fields)
    if spec.select is not None:
        selected = spec.select(output, arguments)
        if isinstance(selected, Mapping) and isinstance(view, Mapping):
            view = {**view, **selected}
        elif selected is not None:
            view = selected
    return view


def select_row(path: str, param: str, field: str = "id") -> Callable[[Any, Mapping[str, Any]], Any]:
    """A ``select`` that keeps only the ``{field: arguments[param]}`` rows of the list at ``path``
    — in full, merged over the view's shaped rows (``catalog step=<id>``)."""

    def select(output: Any, arguments: Mapping[str, Any]) -> Any:
        wanted = arguments.get(param)
        if wanted is None:
            return None
        rows = _get(output, path)
        if not isinstance(rows, list):
            return None
        return {
            path: [
                row for row in rows if isinstance(row, Mapping) and row.get(field) == wanted
            ]
        }

    return select


def _segments(path: str) -> list[tuple[str, bool]]:
    """``a.b[].c`` as ``[(a, False), (b, True), (c, False)]``: ``[]`` marks a list to walk."""
    return [
        (segment[:-2], True) if segment.endswith("[]") else (segment, False)
        for segment in path.split(".")
    ]


def _get(node: Any, path: str) -> Any:
    for segment in path.split("."):
        if not isinstance(node, Mapping):
            return None
        node = node.get(segment.removesuffix("[]"))
    return node


def _drop_at(node: Any, segments: list[tuple[str, bool]]) -> Any:
    if not isinstance(node, Mapping) or not segments:
        return node
    key, is_list = segments[0]
    if key not in node:
        return node
    node = dict(node)
    if is_list:
        rows = node.get(key)
        if isinstance(rows, list) and len(segments) > 1:
            node[key] = [_drop_at(row, segments[1:]) for row in rows]
        return node
    if len(segments) == 1:
        node.pop(key)
        return node
    node[key] = _drop_at(node[key], segments[1:])
    return node


def _keep_at(node: Any, keys: list[str], fields: tuple[str, ...]) -> Any:
    if not isinstance(node, Mapping) or not keys or keys[0] not in node:
        return node
    node = dict(node)
    if len(keys) == 1:
        rows = node[keys[0]]
        if isinstance(rows, list):
            node[keys[0]] = [
                {name: row[name] for name in fields if name in row}
                if isinstance(row, Mapping)
                else row
                for row in rows
            ]
        return node
    node[keys[0]] = _keep_at(node[keys[0]], keys[1:], fields)
    return node
