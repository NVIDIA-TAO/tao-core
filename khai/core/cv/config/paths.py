# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One validator for model settings named by anyone but the model.

``config_path_issues`` checks a dot path (and optionally a value for it) against a model's published
configuration JSON Schema — the schema a describe document's configuration entry carries — resolving
``#/$defs/`` references like ``tuning.py`` does. The callers name config fields without owning them:
a workflow's ``epochs`` setting writes the field the manifest's ``epochs_path`` names, a request's
``settings.config`` (and a revision's, and a site default's ``gears.<gear>.config``) carries nested
overrides, and an HPO workflow's ``space`` narrows the model's ``tunable`` domains — never widens
them, never names a field the model did not mark tunable.
"""

from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

from jsonschema import Draft202012Validator

from khai.core.cv.config.tuning import configuration_space, merge_configuration_space
from khai.core.cv.schema.common import HyperparameterSpace
from khai.core.cv.validation import inline_refs, schema_at
from khai.core.cv.vocab import ErrorCode
from khai.core.errors import KhaiError, ValidationError

Issue = dict[str, Any]


def _at(root: dict[str, Any], path: str) -> tuple[dict[str, Any] | None, str]:
    """``(parent, leaf)`` of ``path`` in ``root``: the mapping holding the leaf key, or ``None``."""
    node: Any = root
    parts = path.split(".")
    for part in parts[:-1]:
        node = node.get(part) if isinstance(node, Mapping) else None
        if node is None:
            return None, parts[-1]
    return (node, parts[-1]) if isinstance(node, Mapping) else (None, parts[-1])


def upgrade_config(
    config: Mapping[str, Any], legacy: Sequence[Mapping[str, Any]] | None
) -> tuple[dict[str, Any], list[str]]:
    """``config`` with the keys ``legacy`` declares dropped or renamed, and the dot paths affected.

    ``legacy`` is the published configuration's declared drop/rename list —
    ``[{"drop": "<dot.path>", "reason": "<text>"}, ...]`` for keys the schema no longer carries and
    ``[{"rename": "<dot.path>", "to": "<dot.path>", "reason": "<text>"}, ...]`` for keys the schema
    renamed: a stored config written while they were fields still loads once every gate (schema and
    document) applies this first and logs the paths, naming their ``reason``. An absent declared
    path changes nothing; a rename whose old and new keys are both present is refused; an
    undeclared unknown key is still refused by the schema.
    """
    result = deepcopy(dict(config))
    changed = []
    for entry in legacy or ():
        if "rename" in entry:
            source, target = entry["rename"], entry["to"]
            parent, leaf = _at(result, source)
            if parent is None or leaf not in parent:
                continue
            new_parent, new_leaf = _at(result, target)
            if new_parent is not None and new_leaf in new_parent:
                raise ValidationError(
                    ErrorCode.INVALID_ARGUMENTS.value,
                    f"Config carries both {source} and {target}: keep only {target}")
            if new_parent is None:
                node = result
                for part in target.split(".")[:-1]:
                    node = node.setdefault(part, {})
                new_parent = node
            new_parent[new_leaf] = parent.pop(leaf)
            changed.append(source)
            continue
        parent, leaf = _at(result, entry["drop"])
        if parent is not None and leaf in parent:
            del parent[leaf]
            changed.append(entry["drop"])
    return result, changed


def config_path_issues(
    schema: Mapping[str, Any], path: str, value: Any = None
) -> list[Issue]:
    """The issues of a dot ``path`` — and ``value`` for it when given — against the configuration
    ``schema``: ``config_path_unknown`` when no field sits at the path, ``config_value_invalid``
    when the value fails the field's own schema (type and bounds). ``value=None`` checks the path
    alone.
    """
    field = schema_at(schema, path)
    if field is None:
        return [
            {
                "code": ErrorCode.CONFIG_PATH_UNKNOWN,
                "path": ["config", *path.split(".")],
                "message": f"The model's configuration has no field {path}",
            }
        ]
    if value is None:
        return []
    errors = sorted(
        Draft202012Validator(field).iter_errors(value), key=lambda error: list(error.path)
    )
    return [
        {
            "code": ErrorCode.CONFIG_VALUE_INVALID,
            "path": ["config", *path.split("."), *error.absolute_path],
            "message": f"{path}: {error.message}",
        }
        for error in errors
    ]


def config_override_issues(
    schema: Mapping[str, Any],
    values: Mapping[str, Any],
    base: str = "config",
    legacy: Sequence[Mapping[str, Any]] | None = None,
) -> list[Issue]:
    """The issues of nested config ``values`` overrides, leaf by leaf: each dot path is a field of
    the schema and each leaf a valid value of it. A mapping leaf validates whole against an
    object-typed field (a free-form option bag owns its own members). ``legacy`` keys the schema
    no longer declares drop out of the check (``upgrade_config``).
    """
    issues: list[Issue] = []
    values, _ = upgrade_config(values, legacy)

    def walk(node: Mapping[str, Any], path: str, value: Any) -> None:
        properties = inline_refs(node).get("properties")
        if isinstance(value, Mapping) and properties:
            for key, item in value.items():
                child_path = f"{path}.{key}" if path else key
                child = properties.get(key)
                if child is None:
                    issues.extend(config_path_issues(schema, child_path))
                else:
                    walk(child, child_path, item)
            return
        issues.extend(_value_issues(path, value, node, base))

    root = inline_refs(schema)
    for key, value in values.items():
        field = (root.get("properties") or {}).get(key)
        if field is None:
            issues.extend(config_path_issues(schema, key))
        else:
            walk(field, key, value)
    return issues


def _value_issues(
    path: str, value: Any, field: Mapping[str, Any], base: str
) -> list[Issue]:
    """``config_value_invalid`` for every way ``value`` fails the resolved ``field`` schema."""
    errors = sorted(
        Draft202012Validator(field).iter_errors(value), key=lambda error: list(error.path)
    )
    return [
        {
            "code": ErrorCode.CONFIG_VALUE_INVALID,
            "path": [base, *path.split("."), *error.absolute_path],
            "message": f"{'/'.join(path.split('.'))}: {error.message}",
        }
        for error in errors
    ]


def epochs_issues(epochs: Any, manifest: Mapping[str, Any], schema: Mapping[str, Any]) -> list[Issue]:
    """The issues of a requested ``epochs`` count for a bound model: the manifest must accept an
    epoch count (``supports_epochs``) and name the field it writes (``epochs_path``), and the
    count must satisfy that field's schema. A non-numeric count is the settings schema's check.
    """
    if not isinstance(epochs, (int, float)) or isinstance(epochs, bool):
        return []
    if not manifest.get("supports_epochs"):
        return [
            {
                "code": ErrorCode.CONFIG_VALUE_INVALID,
                "path": ["settings", "epochs"],
                "message": "does not accept an epoch count",
            }
        ]
    path = manifest.get("epochs_path")
    if not path or not schema:
        return []  # a manifest's epochs_path that names no field is refused at spec build
    field = schema_at(schema, path)
    if field is None:
        return []
    value = str(epochs) if field.get("type") == "string" else epochs
    return config_path_issues(schema, path, value)


def space_error_code(error: ValueError) -> ErrorCode:
    """The refusal code of a ``tuning`` space error: a param no tunable field owns is
    ``hpo_field_not_tunable``; a domain outside the field's own bounds is ``hpo_domain_widened``;
    a space the model cannot supply at all stays ``invalid_space``.
    """
    text = str(error)
    if "is not a tunable field" in text:
        return ErrorCode.HPO_FIELD_NOT_TUNABLE
    if "no default search space" in text or "at least one param" in text:
        return ErrorCode.INVALID_SPACE
    return ErrorCode.HPO_DOMAIN_WIDENED


def space_issues(
    space: Any, configuration: Mapping[str, Any], path: str = "space"
) -> list[Issue]:
    """The issues of a workflow's ``space`` changes against the model's described ``configuration``:
    applied over the model's default space, every param names a tunable field and every domain
    lies inside the field's own bounds.
    """
    try:
        base = configuration_space(configuration)
        changes = (
            space
            if isinstance(space, HyperparameterSpace)
            else HyperparameterSpace.parse(space, "space")
        )
        merge_configuration_space(base, changes, configuration)
    except (ValueError, KhaiError) as error:
        return [{"code": space_error_code(error), "path": [path], "message": str(error)}]
    return []
