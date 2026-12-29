# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The stack plug-ins: which parts of the runtime run each stack's operations.

Each plug-in declares its ``operations`` (what ``khai-op run`` accepts for it) and fills the dispatch
``Registries`` through ``register()``: its native ``flows``, its dataset ``services`` and the ``components``
that answer a Job's ``options.component``. ``active()`` loads the installed ``khai.stacks`` entry points;
``registries()`` runs each active plug-in's ``register()`` once. Tests install a fake plug-in through
``installed()`` — no entry point needed.

A plug-in whose packs khai.core does not know also brings their configurations (``config``). In this image they
are models as khai's own are, and ``khai-op describe`` tells a host about them.
"""

import os
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cache
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any, Callable

from khai.core.cv.config import spec
from khai.core.cv.vocab import ErrorCode, Operation
from khai.core.errors import ValidationError

ENTRY_POINT_GROUP = "khai.stacks"
KHAI_STACK_ENV = "KHAI_STACK"


@dataclass(frozen=True)
class Registries:
    """The tables the active stacks fill."""
    flows: dict[Operation, Any] = field(default_factory=dict)          # operation -> native flow
    services: dict[Operation, Any] = field(default_factory=dict)       # operation -> dataset service
    components: list[Callable] = field(default_factory=list)           # each: (job) -> the Job components it offers
    analyzers: dict[str, type] = field(default_factory=dict)           # task profile -> its gap analyzer class
    # each provider: (the filled tables) -> {command name: run(argv)}; ``khai-op <name>`` dispatches to it
    commands: list[Callable[["Registries"], Mapping[str, Callable[[Sequence[str]], None]]]] = field(default_factory=list)


@dataclass(frozen=True)
class StackPlugin:
    """One stack's declaration: its name, the operations it runs, its built-in packs (or ``None``) with the
    ``config`` of those that khai.core does not know, its ``register()`` (fills the tables and imports its
    methods — nothing heavy outside it) and the ``shared_sources`` that enter every binding's source identity."""
    name: str                                  # free text: "data", "model", "deploy", or a new one
    operations: frozenset[Operation]           # what `khai-op run` accepts for this stack
    packs_root: Path | None                    # folder of built-in model packs, or None
    register: Callable[[Registries], None]     # adds flows, services, components; imports its methods
    packs_package: str | None = None         # the import package of its built-in packs
    shared_sources: tuple[Path, ...] = ()
    config: spec.ConfigSpec | None = None      # the model configurations that it brings to those of khai.core


_EXTRA: tuple[StackPlugin, ...] = ()


@cache
def _installed() -> tuple[StackPlugin, ...]:
    """Every plug-in installed here: the ``khai.stacks`` entry points and test-installed ones, loaded once."""
    loaded = (entry.load() for entry in entry_points(group=ENTRY_POINT_GROUP))
    return (*loaded, *_EXTRA)


@cache
def active() -> tuple[StackPlugin, ...]:
    """The active plug-ins: the ``KHAI_STACK`` subset of the installed ones (unset or empty: all of them).
    ``ValidationError`` (``invalid_arguments``) when a name is not installed.
    """
    installed = _installed()
    wanted = os.environ.get(KHAI_STACK_ENV, "").strip()
    if not wanted:
        return installed
    by_name = {plugin.name: plugin for plugin in installed}
    names = tuple(name.strip() for name in wanted.split(","))
    unknown = [name for name in names if name not in by_name]
    if unknown:
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                              f"Unknown stack {', '.join(unknown)} (installed: {', '.join(sorted(by_name))})")
    return tuple(by_name[name] for name in names)


def _brought() -> list[spec.ConfigSpec]:
    """The model configurations that the active plug-ins bring."""
    return [plugin.config for plugin in active() if plugin.config is not None]


spec.register_source(_brought)


def active_distributions() -> dict[str, str]:
    """``{distribution name: version}`` of every distribution an active plug-in's entry point belongs to."""
    names = {plugin.name for plugin in active()}
    return {entry.dist.metadata["name"].replace("-", "_"): entry.dist.version
            for entry in entry_points(group=ENTRY_POINT_GROUP)
            if entry.name in names and entry.dist is not None}


_TABLES: dict[frozenset, Registries] = {}


def registries() -> Registries:
    """The tables the active plug-ins fill: each one's ``register()`` has run exactly once, cached per
    active stack set — a KHAI_STACK-scoped selection must not leave its smaller tables for the next,
    unscoped, describe."""
    key = frozenset(plugin.name for plugin in active())
    if key not in _TABLES:
        tables = Registries()
        for plugin in active():
            plugin.register(tables)
        _TABLES[key] = tables
    return _TABLES[key]


@contextmanager
def installed(plugin: StackPlugin):
    """Install ``plugin`` for the block (tests): its register() joins the tables until the block exits."""
    global _EXTRA
    _EXTRA = (*_EXTRA, plugin)
    reset()
    try:
        yield plugin
    finally:
        _EXTRA = tuple(existing for existing in _EXTRA if existing is not plugin)
        reset()


def reset() -> None:
    """Drop every cached table and what was read of the models (tests): the next read reloads entry points and
    ``KHAI_STACK``."""
    _installed.cache_clear()
    active.cache_clear()
    _TABLES.clear()
    spec.reset()
