# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The stack plug-ins: which parts of the runtime run each stack's operations.

Each plug-in declares its ``operations`` (what ``khai-op run`` accepts for it) and fills the dispatch
``Registries`` through ``register()``: its native ``flows``, its dataset ``services``, the
``components`` that answer a Job's ``options.component`` and its gear's ``decisions`` (what a
``decide`` Job runs). ``active()`` loads the installed ``khai.stacks`` entry points (the
``KHAI_STACK`` subset); ``declaring()`` is the active plug-in whose gear declarations the image
publishes (``KHAI_DECLARES``); ``registries()`` runs each active plug-in's ``register()`` once. Tests
install a fake plug-in through ``installed()`` — no entry point needed.
"""

import os
from collections import ChainMap
from collections.abc import Mapping, MutableMapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import cache
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any, Callable

import khai.core.cv.api as core_api
import khai.op.api as op_api
from khai.core.cv.config.spec import ConfigSpec, plugin_specs
from khai.core.cv.vocab import ErrorCode, Operation
from khai.core.errors import ValidationError
from khai.op.decisions import DecisionTable

ENTRY_POINT_GROUP = "khai.stacks"
KHAI_STACK_ENV = "KHAI_STACK"
KHAI_DECLARES_ENV = "KHAI_DECLARES"


@dataclass(frozen=True)
class Registries:
    """The tables the active stacks fill."""
    flows: dict[str, Any] = field(default_factory=dict)               # operation name -> native flow
    services: MutableMapping[str, Any] = field(default_factory=dict)
    service_owners: dict[str, str] = field(default_factory=dict)
    components: list[Callable] = field(default_factory=list)           # each: (job) -> the Job components it offers
    labelers: dict[str, Callable] = field(default_factory=dict)  # task profile -> prediction labeller
    analyzers: dict[str, type] = field(default_factory=dict)           # task profile -> its gap analyzer class
    scorers: dict[str, type] = field(default_factory=dict)             # task profile -> its scorer class
    decisions: DecisionTable = field(default_factory=DecisionTable)    # component name -> Decision, each once
    # each provider: (the filled tables) -> {command name: run(argv)}; ``khai-op <name>`` dispatches to it
    commands: list[Callable[["Registries"], Mapping[str, Callable[[Sequence[str]], None]]]] = field(default_factory=list)


@dataclass(frozen=True)
class StackPlugin:
    """One stack's declaration: its name, the operations it runs, its built-in packs (or ``None``)
    and its ``register()`` (fills the tables and imports its methods — nothing heavy outside it)."""
    name: str                                  # free text: "data", "model", "deploy", or a new one
    operations: frozenset[str]                 # what `khai-op run` accepts for this stack: the engine's
                                               # operations it answers and names of the stack's own
    packs_root: Path | None                    # folder of built-in model packs, or None
    register: Callable[[Registries], None]     # adds flows, services, components; imports its methods
    packs_package: str | None = None         # the import package of its built-in packs
    config_package: str | None = None        # the import package of its model configurations, or None
    tasks_package: str | None = None         # the import package of its task profiles, or None
    scoring_package: str | None = None       # the import package of its task scorers, or None
                                           # (``capabilities.scoring``'s bundle source:
                                           # ``khai.op.scorer_bundle``)
    gear_root: Path | None = None            # the folder holding gear.yaml, steps.yaml, workflows/
    provides: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
                                             # capabilities it offers a bound model, published in
                                             # the image's ``capabilities.provides``:
                                             # name -> {operation, bound, request, gives}
    pack_slots: Mapping[str, str] = field(default_factory=dict)
                                             # its packs' slots a code bundle may override, each
                                             # with the base class (``module:Class``) an override
                                             # subclasses: ``capabilities.slots.<stack>``
    khai_api: Mapping[str, int] | None = None
                                             # the khai API majors it was built against:
                                             # ``{"op": <khai.op.api major>, "core": <khai.core.cv.api
                                             # major>}`` — required; ``plugins.active()`` refuses a
                                             # plug-in that declares none or the wrong majors, and
                                             # describe publishes it (``capabilities.plugins``)


_EXTRA: tuple[StackPlugin, ...] = ()


@cache
def _installed() -> tuple[StackPlugin, ...]:
    """Every plug-in installed here: the ``khai.stacks`` entry points and test-installed ones, loaded once."""
    loaded = (entry.load() for entry in entry_points(group=ENTRY_POINT_GROUP))
    return (*loaded, *_EXTRA)


@cache
def active() -> tuple[StackPlugin, ...]:
    """The active plug-ins: the ``KHAI_STACK`` subset of the installed ones (unset or empty: all of them).
    ``ValidationError`` (``invalid_arguments``) when a name is not installed. Each active plug-in's
    ``config_package`` becomes a configuration declaration (``config.spec``).
    """
    installed = _installed()
    wanted = os.environ.get(KHAI_STACK_ENV, "").strip()
    if not wanted:
        selected = installed
    else:
        by_name = {plugin.name: plugin for plugin in installed}
        names = tuple(name.strip() for name in wanted.split(","))
        unknown = [name for name in names if name not in by_name]
        if unknown:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                  f"Unknown stack {', '.join(unknown)} (installed: {', '.join(sorted(by_name))})")
        selected = tuple(by_name[name] for name in names)
    _check_api(selected)
    plugin_specs(tuple(
        ConfigSpec(name=plugin.name, models=plugin.config_package, tasks=plugin.tasks_package)
        for plugin in selected
        if plugin.config_package is not None or plugin.tasks_package is not None
    ))
    return selected


def _check_api(selected: tuple[StackPlugin, ...]) -> None:
    """``plugins.active()`` refuses a plug-in that declares no ``khai_api`` or whose declared majors
    differ from the installed ``khai.op.api``/``khai.core.cv.api`` majors — an image holding one fails
    ``khai-op check``/describe loudly instead of skipping the plug-in."""
    for plugin in selected:
        declared = plugin.khai_api
        wanted = {"op": op_api.API_VERSION[0], "core": core_api.API_VERSION[0]}
        if declared is None or dict(declared) != wanted:
            raise ValidationError(
                ErrorCode.API_MAJOR_MISMATCH.value,
                f"Plug-in {plugin.name} declares khai_api {declared} but this image ships "
                f"khai.op API {op_api.API_VERSION[0]}.{op_api.API_VERSION[1]} and khai.core API "
                f"{core_api.API_VERSION[0]}.{core_api.API_VERSION[1]}: declare "
                f"khai_api={wanted} in its StackPlugin (rebuild the plug-in against this API)",
            )


def declaring() -> tuple[StackPlugin, ...]:
    """The active plug-ins whose gear declarations this image publishes (``capabilities.gears``): the
    one ``KHAI_DECLARES`` names — an image describes only its own repo's declarations; the other
    active stacks still add their operations, methods and models, for routing. Unset or empty: every
    active plug-in declares. ``ValidationError`` (``invalid_arguments``) when the name is not an
    active stack. Read on every call: the variable is not part of ``active()``'s cache key.
    """
    wanted = os.environ.get(KHAI_DECLARES_ENV, "").strip()
    if not wanted:
        return active()
    selected = tuple(plugin for plugin in active() if plugin.name == wanted)
    if not selected:
        names = ", ".join(sorted(plugin.name for plugin in active()))
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                              f"{KHAI_DECLARES_ENV}={wanted} names no active stack (active: {names})")
    return selected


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
            # A plug-in sees the assembled table. Keep its writes separate until ownership is checked.
            services = ChainMap({}, tables.services)
            plugin.register(replace(tables, services=services))
            for name, handler in services.maps[0].items():
                if name == Operation.DECIDE or name in tables.service_owners:
                    previous = tables.service_owners.get(name, "the decision registry")
                    raise ValidationError(
                        ErrorCode.INVALID_ARGUMENTS.value,
                        f"Service {name} from {plugin.name} is already registered by {previous}",
                    )
                tables.services[name] = handler
                tables.service_owners[name] = plugin.name
        _TABLES[key] = tables
    return _TABLES[key]


@contextmanager
def installed(plugin: StackPlugin):
    """Install ``plugin`` for the block (tests): its register() joins the tables and its
    ``config_package`` joins the configuration declarations until the block exits."""
    global _EXTRA
    _EXTRA = (*_EXTRA, plugin)
    _installed.cache_clear()
    active.cache_clear()
    _TABLES.clear()
    try:
        active()  # reload: the fake's config_package joins the declarations for the block
    except Exception:
        _EXTRA = tuple(existing for existing in _EXTRA if existing is not plugin)
        _installed.cache_clear()
        active.cache_clear()
        _TABLES.clear()
        raise
    try:
        yield plugin
    finally:
        _EXTRA = tuple(existing for existing in _EXTRA if existing is not plugin)
        _installed.cache_clear()
        active.cache_clear()
        _TABLES.clear()
        active()  # reload: the declarations drop the fake again


def reset() -> None:
    """Drop every cached table (tests): the next read reloads entry points and ``KHAI_STACK``."""
    plugin_specs(())
    _installed.cache_clear()
    active.cache_clear()
    _TABLES.clear()
