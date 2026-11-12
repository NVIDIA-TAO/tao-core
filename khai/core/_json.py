# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Copy finite JSON values without accepting live provider objects."""

from collections.abc import Mapping
from math import isfinite
from types import MappingProxyType
from typing import Any


def freeze_json(value: Any) -> Any:
    """Return an immutable JSON tree; reject non-JSON values and non-string keys."""
    try:
        return _freeze_tree(value, frozenset())
    except RecursionError as error:
        raise ValueError("JSON tree exceeds the supported nesting depth") from error


def _freeze_tree(value: Any, ancestors: frozenset[int]) -> Any:
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and isfinite(value):
        return value
    if isinstance(value, Mapping):
        if any(type(key) is not str for key in value):
            raise ValueError("JSON object keys must be strings")
        if id(value) in ancestors:
            raise ValueError("JSON trees cannot contain cycles")
        parents = ancestors | {id(value)}
        return MappingProxyType({key: _freeze_tree(item, parents) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        if id(value) in ancestors:
            raise ValueError("JSON trees cannot contain cycles")
        parents = ancestors | {id(value)}
        return tuple(_freeze_tree(item, parents) for item in value)
    raise ValueError("Expected a finite JSON value")


def thaw_json(value: Any) -> Any:
    """Return detached JSON dictionaries/lists from a frozen JSON tree."""
    if isinstance(value, Mapping):
        return {key: thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [thaw_json(item) for item in value]
    return value
