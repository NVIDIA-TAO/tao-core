# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compact repeated component schemas into local definitions."""

import json
from collections.abc import Mapping
from typing import Any, Optional


def _object_schema(node: Any) -> bool:
    """``node`` is an object schema: a mapping with a ``properties`` mapping."""
    return isinstance(node, dict) and isinstance(node.get("properties"), dict)


def _schema_key(node: Any) -> str:
    """The canonical JSON of ``node``: equal schemas share a key."""
    return json.dumps(node, sort_keys=True)


def _schema_occurrences(components: Mapping[str, Any]) -> tuple[dict, dict]:
    """Every object schema of the ``request`` and ``result`` of each component, in file order:
    ``(canonical JSON -> [(order, depth, property key, component, field), ...], canonical JSON ->
    one occurrence's node)``. The property key is the name under ``properties`` the schema sits
    at, else the nearest one above it; ``None`` at the schema's root or under no property.
    """
    found: dict[str, list] = {}
    nodes: dict[str, Any] = {}
    order = 0

    def visit(node: Any, depth: int, prop: Optional[str], component: str, field: str) -> None:
        nonlocal order
        if isinstance(node, dict):
            if _object_schema(node):
                key = _schema_key(node)
                found.setdefault(key, []).append((order, depth, prop, component, field))
                nodes.setdefault(key, node)
                order += 1
            for name, value in node.items():
                if name == "properties" and isinstance(value, dict):
                    for prop_name, sub in value.items():
                        visit(sub, depth + 1, prop_name, component, field)
                else:
                    visit(value, depth + 1, prop, component, field)
        elif isinstance(node, list):
            for item in node:
                visit(item, depth + 1, prop, component, field)

    for component, entry in components.items():
        for field in ("request", "result"):
            visit(entry.get(field) if isinstance(entry, Mapping) else None, 0, None, component, field)
    return found, nodes


def compact(components: Mapping[str, Any], names: Mapping[str, Any]) -> dict[str, Any]:
    """``components`` (``{name: entry}``, each entry's ``request`` and ``result`` expanded) with
    every object schema that occurs at least twice hoisted into a top-level ``$defs`` — first in
    the mapping — and replaced by ``{"$ref": "#/$defs/<name>"}``. ``load_components`` expands the
    result back, so expanding ``compact(x)`` gives ``x``.

    ``names`` maps a readable name to a known schema: a repeated block equal to one takes its
    name (the generators pass ``Ref`` and their repeated contract classes). Any other repeated
    block is named after the property key of its first occurrence in file order — the component
    and field when it has none — with ``-2``, ``-3`` when the name is taken. A block inside
    another is its own definition: the outer one's body references the inner's. Deterministic.
    """
    if "$defs" in components:
        raise ValueError("$defs is reserved: components may not be named it")
    occurrences, nodes = _schema_occurrences(components)
    repeated = {key: occ for key, occ in occurrences.items() if len(occ) > 1}
    if not repeated:
        return dict(components)
    named = {}
    for name, schema in names.items():
        named.setdefault(_schema_key(schema), name)
    def_names: dict[str, str] = {}
    used = set(names)
    for key in sorted(repeated, key=lambda k: min(o[0] for o in repeated[k])):
        if key in named:
            def_names[key] = named[key]  # reserved for it: no unnamed block can take it
            continue
        _, _, prop, component, field = min(repeated[key], key=lambda o: o[0])
        base = prop if prop is not None else f"{component}.{field}"
        name, suffix = base, 1
        while name in used:
            suffix += 1
            name = f"{base}-{suffix}"
        used.add(name)
        def_names[key] = name

    def resolve(node: Any) -> Any:
        """``node`` with every hoisted object schema replaced by its ``$ref``."""
        if _object_schema(node):
            name = def_names.get(_schema_key(node))
            if name is not None:
                return {"$ref": f"#/$defs/{name}"}
        if isinstance(node, dict):
            return {key: resolve(value) for key, value in node.items()}
        if isinstance(node, list):
            return [resolve(item) for item in node]
        return node

    definitions = {
        name: {key: resolve(value) for key, value in nodes[key].items()}
        for key, name in def_names.items()
    }
    compacted = {}
    for component, entry in components.items():
        spec = dict(entry) if isinstance(entry, Mapping) else entry
        if isinstance(spec, dict):
            for field in ("request", "result"):
                if field in spec:
                    spec[field] = resolve(spec[field])
        compacted[component] = spec
    return {"$defs": definitions, **compacted}
