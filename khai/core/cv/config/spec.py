# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The configuration declarations: which packages contribute the model configurations.

Every model configuration lives in a stack plug-in's ``config_package``: the worker's stack
plug-ins contribute theirs through ``StackPlugin.config_package``, and ``khai.op.plugins`` pushes
each active plug-in's declaration through ``plugin_specs()`` when it loads them (core never imports
``khai.op``). Other repositories' ``khai.config`` entry points are ignored. ``specs()`` returns the
declarations in name order: the plug-ins' and any test-installed ones (tests install a declaration
for a block through ``installed()``). Every change resets the caches that depend on the
declarations (the config loader's and the catalog reader's register their resets through
``register_cache_reset``).
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache


@dataclass(frozen=True)
class ConfigSpec:
    """One package of model configurations: a stack plug-in's ``config_package``, or one a test
    installs.

    ``name`` is unique among the declarations; ``models`` is the
    import name of a package holding one folder per model configuration, or ``None`` when the
    declaration contributes no models; ``enabled`` names the folders that are models, or ``None``
    for every folder. The config loader and the catalog reader skip a folder that is not enabled;
    it stays importable, as the base another model extends. ``tasks`` is the import name of a
    package of ``<category>/<name>.yaml`` task profiles (kind ``khai/task-contract@1``), or ``None``
    when the declaration contributes none; two declarations may name the same package, but two
    packages may not define the same profile id.
    """

    name: str
    models: str | None = None
    enabled: tuple[str, ...] | None = None
    tasks: str | None = None

    def enables(self, folder: str) -> bool:
        """Whether the ``models`` folder named ``folder`` is one of this declaration's models."""
        return self.enabled is None or folder in self.enabled


_PLUGINS: tuple[ConfigSpec, ...] = ()
_EXTRA: tuple[ConfigSpec, ...] = ()
_DEPENDENT_RESETS: list[Callable[[], None]] = []


@cache
def specs() -> tuple[ConfigSpec, ...]:
    """The declarations in name order: the active plug-ins' and the test-installed ones.
    ``ValueError`` naming both origins when a name repeats.
    """
    declared = [
        *((f"plug-in {spec.name}", spec) for spec in _PLUGINS),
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
        raise ValueError(f"Duplicate configuration declaration {name!r} from {first} and {second}")
    return tuple(by_name[name] for name in sorted(by_name))


def plugin_specs(declarations: tuple[ConfigSpec, ...]) -> None:
    """Replace the declarations the active stack plug-ins contribute (``khai.op.plugins`` calls
    this once per plug-in load, with one ``ConfigSpec`` per plug-in ``config_package``); every
    dependent cache resets when the set changes.
    """
    global _PLUGINS
    if declarations == _PLUGINS:
        return
    _PLUGINS = declarations
    _reset()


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
