# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The configuration declarations: which packages contribute the model configurations.

khai's own configurations are the only ones read: ``BUILT_IN`` declares
``khai.core.cv.config.models`` (one folder per model configuration, laid out like tao-pytorch's
``config/models``) with its sibling ``common`` building blocks, and enables only ``siglip2_pas``:
``siglip2``'s folder holds the sections PAS extends and is not a model until it is enabled. Other
repositories' ``khai.config`` entry points are ignored, so an installed gear repository never adds
models to the catalog. ``specs()`` returns the built-in declaration and any test-installed ones in
name order. Tests install a declaration for a block through ``installed()``, which resets every
cache that depends on the declarations (the config loader's and the catalog reader's register their
resets through ``register_cache_reset``).
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache


@dataclass(frozen=True)
class ConfigSpec:
    """One package of model configurations: the built-in one, or one a test installs.

    ``name`` is unique among the declarations ("khai" is the built-in one's); ``models`` is the
    import name of a package holding one folder per model configuration, or ``None`` when the
    declaration contributes no models; ``enabled`` names the folders that are models, or ``None``
    for every folder. The config loader and the catalog reader skip a folder that is not enabled;
    it stays importable, as the base another model extends.
    """

    name: str
    models: str | None = None
    enabled: tuple[str, ...] | None = None

    def enables(self, folder: str) -> bool:
        """Whether the ``models`` folder named ``folder`` is one of this declaration's models."""
        return self.enabled is None or folder in self.enabled


BUILT_IN = ConfigSpec(name="khai", models="khai.core.cv.config.models", enabled=("siglip2_pas",))

_EXTRA: tuple[ConfigSpec, ...] = ()
_DEPENDENT_RESETS: list[Callable[[], None]] = []


@cache
def specs() -> tuple[ConfigSpec, ...]:
    """The declarations in name order: ``BUILT_IN`` and the test-installed ones. ``ValueError``
    naming both origins when a name repeats.
    """
    declared = [
        ("khai", BUILT_IN),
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
