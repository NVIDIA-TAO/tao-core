# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Method registry: every gear module (``khai.core.cv.vocab.Module``) has many interchangeable methods, one file each.

A method is a ``Method`` subclass registered under ``(module, name)``. Built-in methods live in
the stacks' methods folders and register when their package is
imported; third-party methods register through the ``khai.methods`` entry-point group. A Job component looks up
the method its Job carries (the host resolved the request's ``MethodSpec``), gives it its validated params and runs it.
``describe()`` lists every installed method as a ``MethodInfo``.

Params are khai.core's (DEC-41): each method's shape is ``khai.core.cv.schema.methods.<module>``. Their values are the
Job's (``options.methods.<module>``, resolved by the host from its defaults: ``resolved``); a method receives them
complete and validated (``self.params``) and never fills a value in from the image's defaults. A method without a
khai.core params contract cannot register.
"""
from collections.abc import Callable, Iterable, Mapping
from importlib.metadata import entry_points
from typing import Any, ClassVar

from khai.core.cv.schema import MethodInfo
from khai.core.cv.schema.methods import params_model
from khai.core.cv.schema.packs import METHODS_ENTRY_POINT
from khai.core.cv.vocab import MODULE_GEAR, ErrorCode, Hook, Module
from khai.core.errors import ValidationError
from khai.op import plugins
from khai.op.resolved import checked_params

_METHODS: dict[tuple[Module, str], type["Method"]] = {}


class Method:
    """One method of one module. Subclasses set ``module`` (via the module's base class), ``name`` (via ``register``)
    and the hooks they need, and implement ``run``. Params come from the Job, validated, as ``self.params``.
    """

    module: ClassVar[Module]
    name: ClassVar[str] = ""
    requires: ClassVar[tuple[Hook, ...]] = ()                 # model / task hooks, e.g. (Hook.EMBED_ONE,), (Hook.EXPORT,)
    experimental: ClassVar[bool] = False

    def __init__(self, params: Mapping[str, Any]) -> None:
        """``params``: the method's complete params from the Job (``Resolved.method(module).params``), validated
        against its khai.core model; a missing or invalid value raises ``ValidationError``.
        """
        self.params = checked_params(self.module, self.name, params)

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """The method's result for ``request``, with the Job's ``context`` (``None`` outside a Job)."""
        raise NotImplementedError

    @classmethod
    def info(cls) -> dict[str, Any]:
        """This method's ``MethodInfo``: module, name, summary, params schema, required hooks and experimental flag."""
        return MethodInfo.check({"module": cls.module.value, "name": cls.name, "description": (cls.__doc__ or "").strip().split("\n", maxsplit=1)[0],
                                 "params_schema": params_model(cls.module, cls.name).model_json_schema(), "requires": [str(hook) for hook in cls.requires],
                                 "experimental": cls.experimental})


def register(name: str) -> Callable[[type[Method]], type[Method]]:
    """Class decorator: register a method under its module's name ``name`` (a ``vocab.Method``)."""
    name = str(name)

    def wrap(cls: type[Method]) -> type[Method]:
        """Register ``cls``; raises ``ValidationError``: ``unknown_method`` when khai.core has no params model for it,
        ``duplicate_method`` when another class holds the name.
        """
        key = (Module(cls.module), name)
        if params_model(*key) is None:
            message = (f"Method {name!r} of module {key[0].value} has no params contract: add its model to "
                       f"khai.core/cv/schema/methods/{key[0].value}.py and its values to khai.core/cv/defaults.py methods.{key[0].value}")
            raise ValidationError(ErrorCode.UNKNOWN_METHOD.value, message)
        if key in _METHODS and _METHODS[key] is not cls:
            raise ValidationError(ErrorCode.DUPLICATE_METHOD.value, f"Method {name!r} is already registered for module {key[0].value}")
        cls.name = name
        _METHODS[key] = cls
        return cls
    return wrap


def load() -> None:
    """Register the active stack plug-ins (they import their methods) and every ``khai.methods``
    entry point — cached per active stack set inside ``plugins.registries()``; calling it again under a
    wider ``KHAI_STACK`` fills the missing stacks, so it must not be cached itself."""
    plugins.registries()
    for entry in entry_points(group=METHODS_ENTRY_POINT):
        entry.load()


def get(module: Module | str, name: str) -> type[Method]:
    """The method class registered as ``name`` for ``module``; ``ValidationError`` (``unknown_method``) when none is."""
    load()
    key = (Module(module), name)
    if key not in _METHODS:
        known = ", ".join(sorted(n for m, n in _METHODS if m == key[0])) or "none"
        raise ValidationError(ErrorCode.UNKNOWN_METHOD.value, f"No method {name!r} for module {key[0].value} (installed: {known})")
    return _METHODS[key]


def names(module: Module | str | None = None) -> tuple[tuple["Module", str], ...]:
    """The ``(module, method name)`` keys registered so far, all or of one module — what ``describe``
    reports per stack. It does not load anything: the plug-ins' ``register()`` (through ``plugins.registries()``)
    fills the registry.
    """
    wanted = None if module is None else Module(module)
    return tuple(key for key in sorted(_METHODS, key=lambda kv: (kv[0].value, kv[1])) if wanted in (None, key[0]))


def methods(module: Module | str | None = None) -> list[type[Method]]:
    """Registered methods, all or of one module, sorted by module and name."""
    load()
    wanted = None if module is None else Module(module)
    return [cls for (m, n), cls in sorted(_METHODS.items(), key=lambda kv: (kv[0][0].value, kv[0][1])) if wanted in (None, m)]


def describe(modules: Iterable[Module | str] | None = None) -> list[dict[str, Any]]:
    """``MethodInfo`` of every installed method, or of those of ``modules``."""
    wanted = None if modules is None else {Module(m) for m in modules}
    return [cls.info() for cls in methods() if wanted is None or cls.module in wanted]


__all__ = ["MODULE_GEAR", "Method", "describe", "get", "load", "methods", "register"]
