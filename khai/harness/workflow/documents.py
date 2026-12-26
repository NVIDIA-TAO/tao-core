# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reading and writing the engine's YAML files.

The files are read by the rules of YAML 1.2, not PyYAML's 1.1: ``on``, ``off``, ``yes`` and ``no`` are plain
text (``retry: {on: [worker_lost]}`` has the key ``on``), ``1e-4`` is a number and ``2026-12-24`` stays text.
The same key twice in one mapping is refused, because the first value would be lost without a word.
"""

import re
from collections.abc import Hashable, Mapping
from typing import Any

import yaml

from khai.core.errors import ValidationError

MAX_BYTES = 256 * 1024
MAX_NODES = 100_000  # after every alias is followed, so a small file cannot unfold into a huge one
LARGE = 50  # values in a mapping that is written once, though several places hold it


class _Loader(yaml.SafeLoader):
    """PyYAML's safe loader with the plain values of YAML 1.2."""


_Loader.yaml_implicit_resolvers = {}
for _tag, _pattern, _first in (
    ("bool", r"true|True|TRUE|false|False|FALSE", "tTfF"),
    ("int", r"[-+]?[0-9]+", "-+0123456789"),
    ("float", r"[-+]?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)(?:[eE][-+]?[0-9]+)?", "-+0123456789."),
    ("null", r"~|null|Null|NULL|", "~nN\0"),
    ("merge", r"<<", "<"),
):
    _Loader.add_implicit_resolver(
        f"tag:yaml.org,2002:{_tag}",
        re.compile(rf"^(?:{_pattern})$"),
        [*_first.replace("\0", ""), *([""] if "\0" in _first else [])],
    )


def _integer(loader: _Loader, node: yaml.ScalarNode) -> int:
    return int(loader.construct_scalar(node))


def _number(loader: _Loader, node: yaml.ScalarNode) -> float:
    return float(loader.construct_scalar(node))


def _mapping(loader: _Loader, node: yaml.MappingNode) -> dict[Any, Any]:
    names = set()
    for key, _ in node.value:
        if key.tag == _MERGE:
            continue
        name = loader.construct_object(key, deep=True)
        if not isinstance(name, Hashable):
            raise yaml.constructor.ConstructorError(None, None, "a key must be plain text", key.start_mark)
        if name in names:
            raise yaml.constructor.ConstructorError(None, None, f'"{name}" is there twice', key.start_mark)
        names.add(name)
    loader.flatten_mapping(node)
    return {
        loader.construct_object(key, deep=True): loader.construct_object(value, deep=True)
        for key, value in node.value
    }


_MERGE = "tag:yaml.org,2002:merge"
_Loader.add_constructor("tag:yaml.org,2002:int", _integer)
_Loader.add_constructor("tag:yaml.org,2002:float", _number)
_Loader.add_constructor("tag:yaml.org,2002:map", _mapping)


class _Dumper(yaml.SafeDumper):
    """Block style, and each value where it is used. Only a ``LARGE`` mapping that several places hold (one
    object, such as the settings of a model that many steps run) is written once: the others point to it."""

    def ignore_aliases(self, data: Any) -> bool:
        return not (isinstance(data, dict) and _count(data, LARGE) >= LARGE)


def read_yaml(text: str, name: str) -> Any:
    """The value of a YAML file. ``ValidationError`` (``invalid_yaml``) names the line of a mistake."""
    if len(text.encode()) > MAX_BYTES:
        raise ValidationError("invalid_yaml", f"{name} is larger than {MAX_BYTES} bytes")
    try:
        value = yaml.load(text, Loader=_Loader)  # a subclass of SafeLoader: it builds plain values only
    except yaml.MarkedYAMLError as error:
        mark = error.problem_mark or error.context_mark
        place = f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""
        raise ValidationError("invalid_yaml", f"{name} is not valid YAML{place}: {error.problem}") from None
    except (yaml.YAMLError, RecursionError, ValueError):
        raise ValidationError("invalid_yaml", f"{name} is not valid YAML") from None
    _check_size(value, name)
    return value


def write_yaml(value: Mapping[str, Any], *, comment: str = "") -> str:
    """``value`` as a YAML file, its keys in their order. ``comment`` goes above it, line by line."""
    lines = "".join(f"# {line}\n" for line in comment.splitlines())
    text = yaml.dump(value, Dumper=_Dumper, sort_keys=False, allow_unicode=True, width=100)
    return lines + text


def _count(value: Any, enough: int) -> int:
    """How many plain values are in ``value``, counted up to ``enough``."""
    if not isinstance(value, (dict, list, tuple)):
        return 1
    found = 0
    for child in value.values() if isinstance(value, dict) else value:
        found += _count(child, enough - found)
        if found >= enough:
            break
    return found


def _check_size(value: Any, name: str) -> None:
    """Refuse a value that is too large once every alias is followed, and one that contains itself."""
    left, waiting = MAX_NODES, [value]
    while waiting:
        item = waiting.pop()
        left -= 1
        if left < 0:
            raise ValidationError("invalid_yaml", f"{name} unfolds into more than {MAX_NODES} values")
        if isinstance(item, dict):
            waiting.extend(item.values())
        elif isinstance(item, list):
            waiting.extend(item)


__all__ = ["read_yaml", "write_yaml"]
