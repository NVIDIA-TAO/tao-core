# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``khai.config`` declarations: which repository contributes which model configurations.

Each repo that carries configuration defines one ``ConfigSpec`` in its ``config/__init__.py`` and
publishes it as a ``khai.config`` entry point; ``specs()`` returns the installed declarations in
name order. Tests install a declaration for a block through ``installed()``, which resets every
cache that depends on the declarations (the config loader's and the catalog reader's register
their resets through ``register_cache_reset``).
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from importlib.metadata import entry_points

ENTRY_POINT_GROUP = "khai.config"


@dataclass(frozen=True)
class ConfigSpec:
    """What one repo contributes to the configuration. Defined once, in its ``config/__init__.py``.

    ``name`` is unique among the installed declarations ("pytorch", "data_services", "deploy");
    ``models`` is the import name of a package holding one folder per model configuration, or
    ``None`` when the repo contributes no models.
    """

    name: str
    models: str | None = None


_EXTRA: tuple[ConfigSpec, ...] = ()
_DEPENDENT_RESETS: list[Callable[[], None]] = []


@cache
def _entry_point_specs() -> tuple[tuple[str, ConfigSpec], ...]:
    """The ``khai.config`` entry points as ``(origin, spec)`` pairs, loaded once; the origin names
    the distribution for duplicate-name errors. ``ValueError`` when an entry point is not a
    ``ConfigSpec``.
    """
    loaded = []
    for entry in entry_points(group=ENTRY_POINT_GROUP):
        origin = entry.dist.metadata["Name"] if entry.dist is not None else entry.value
        spec = entry.load()
        if not isinstance(spec, ConfigSpec):
            raise ValueError(f"khai.config entry point {entry.name!r} of {origin} is not a ConfigSpec")
        loaded.append((origin, spec))
    return tuple(loaded)


@cache
def specs() -> tuple[ConfigSpec, ...]:
    """The installed declarations in name order: ``khai.config`` entry points and test-installed
    ones. ``ValueError`` naming both origins when a name repeats.
    """
    declared = [
        *_entry_point_specs(),
        *((spec.models or "test-installed", spec) for spec in _EXTRA),
    ]
    by_name: dict[str, ConfigSpec] = {}
    origins: dict[str, list[str]] = {}
    for origin, spec in declared:
        by_name.setdefault(spec.name, spec)
        origins.setdefault(spec.name, []).append(origin)
    repeated = {name: found for name, found in origins.items() if len(found) > 1}
    if repeated:
        name = min(repeated)
        first, second = repeated[name][:2]
        raise ValueError(f"Duplicate khai.config declaration {name!r} from {first} and {second}")
    return tuple(by_name[name] for name in sorted(by_name))


def register_cache_reset(reset: Callable[[], None]) -> None:
    """Register a cache reset for a module whose caches derive from the declarations (the config
    loader, the catalog reader); ``installed()`` runs every registered reset on entry and exit.
    """
    _DEPENDENT_RESETS.append(reset)


def _reset() -> None:
    """Drop the declaration cache and every dependent one."""
    specs.cache_clear()
    for reset in _DEPENDENT_RESETS:
        reset()


@contextmanager
def installed(spec: ConfigSpec) -> Iterator[ConfigSpec]:
    """Add ``spec`` to the declarations for the block (tests), resetting every dependent cache on
    entry and exit. ``ValueError`` when ``spec`` is not a ``ConfigSpec``; yields ``spec``.
    """
    if not isinstance(spec, ConfigSpec):
        raise ValueError("installed() takes a ConfigSpec")
    global _EXTRA
    _EXTRA = (*_EXTRA, spec)
    _reset()
    try:
        yield spec
    finally:
        _EXTRA = tuple(existing for existing in _EXTRA if existing is not spec)
        _reset()
