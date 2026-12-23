# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Method registry: every module has many interchangeable methods, one file each. A module is a name its
methods' base class declares (``Method.module``, text): tao-khai lists none, and an image's describe document
names each registered method as ``<module>.<method>``.

A method is a ``Method`` subclass registered under ``(module, name)``. Built-in methods live in
the stacks' methods folders and register when their package is
imported; third-party methods register through the ``khai.methods`` entry-point group. A Job component looks up
the method its Job carries (the host resolved the request's ``MethodSpec``), gives it its validated params and runs it.
``describe()`` lists every installed method as a ``MethodInfo``.

Params are declared beside the method (DEC-41): each method's shape is its own ``params_model`` (a
``schema.common.Document``) and its shipped values its ``defaults`` — the contract ``describe()``
reports under ``capabilities.methods`` and the host validates a Job's ``options.methods`` against.
The entry also says whether the method is built (``Method.built``): a registered skeleton, whose
``run`` fails ``not_implemented``, declares ``built = False`` and the host routes no Job to it.
Their values are the Job's (``options.methods.<module>``, resolved by the host); a method receives
them complete and validated (``self.params``) and never fills a value in from the image's defaults.
A method without a declared params contract cannot register.
"""
from collections.abc import Callable, Iterable, Mapping
from importlib.metadata import entry_points
from typing import Any, ClassVar

from khai.core.cv.schema import MethodInfo
from khai.core.cv.schema.packs import METHODS_ENTRY_POINT
from khai.core.cv.vocab import ErrorCode, Hook
from khai.core.errors import ValidationError
from khai.op import plugins
from khai.op.resolved import _DECLARED_PARAMS, checked_params

_METHODS: dict[tuple[str, str], type["Method"]] = {}


class Method:
    """One method of one module. Subclasses set ``module`` and ``operations`` (via the module's base class), ``name``
    (via ``register``) and the hooks they need, and implement ``run``. Params come from the Job, validated, as
    ``self.params``.

    ``operations``: the operations whose Jobs carry the module's method choice, the module's home operation first
    (the one ``contract()`` reports; mining's methods also serve ``select``). No table of tao-khai says it: the
    module's base class does, and ``module_of`` answers from the registered methods.

    The method declares its params contract itself: ``params_model`` (a ``schema.common.Document``)
    and ``defaults`` (its shipped param values, what ``capabilities.methods`` reports); registration
    refuses a method without both. ``built`` says whether ``run`` does the work: a skeleton (registered
    for its contract, ``run`` failing ``not_implemented``) sets it to ``False``.
    """

    module: ClassVar[str] = ""
    operations: ClassVar[tuple[str, ...]] = ()
    name: ClassVar[str] = ""
    params_model: ClassVar[type | None] = None
    defaults: ClassVar[Mapping[str, Any] | None] = None
    requires: ClassVar[tuple[Hook, ...]] = ()                 # model / task hooks, e.g. (Hook.EMBED_ONE,), (Hook.EXPORT,)
    accepts: ClassVar[Mapping[str, Any] | None] = None        # the input a method takes, e.g. {"kind", "formats"}
    experimental: ClassVar[bool] = False
    built: ClassVar[bool] = True                              # False: a registered skeleton, ``run`` is not built
    # the bound models this method is the module default of: {"traits"|"tasks"|"data_format": [..]} —
    # a model matches when for every key it states at least one listed value
    default_for: ClassVar[Mapping | None] = None
    module_default: ClassVar[bool] = False                    # this method is its module's default
    # the precision conversions the method performs on what it accepts, each with the params that turn
    # it on: [{"from": "fp32", "to": "fp16", "params": {...}}] (the planner applies them: ``converts``)
    converts: ClassVar[tuple[Mapping[str, Any], ...]] = ()

    def __init__(self, params: Mapping[str, Any]) -> None:
        """``params``: the method's complete params from the Job (``Resolved.method(module).params``), validated
        against its params model; a missing or invalid value raises ``ValidationError``.
        """
        self.params = checked_params(self.module, self.name, params)

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """The method's result for ``request``, with the Job's ``context`` (``None`` outside a Job)."""
        raise NotImplementedError

    @classmethod
    def _contract(cls) -> type:
        """The params model the method declares (registration requires it)."""
        return cls.params_model

    @classmethod
    def _param_defaults(cls) -> dict[str, Any]:
        """The method's shipped param values (registration requires them)."""
        return dict(cls.defaults)

    @classmethod
    def contract(cls) -> dict[str, Any]:
        """This method's entry of ``capabilities.methods``: its operation, params schema and shipped values,
        whether it is built and whether it is experimental, the defaults claims it makes — ``default_for``:
        the bound models it is the module's default of, ``module_default``: it is its module's own
        default — and the precision conversions it performs (``converts``).
        """
        entry = {"operation": str(cls.operations[0]), "schema": cls._contract().model_json_schema(),
                 "defaults": cls._param_defaults(), "built": cls.built}
        if cls.experimental:
            entry["experimental"] = True
        if cls.accepts:
            entry["accepts"] = dict(cls.accepts)
        if cls.default_for:
            entry["default_for"] = dict(cls.default_for)
        if cls.module_default:
            entry["module_default"] = True
        if cls.converts:
            entry["converts"] = [dict(conversion) for conversion in cls.converts]
        return entry

    @classmethod
    def info(cls) -> dict[str, Any]:
        """This method's ``MethodInfo``: module, name, summary, params schema, required hooks, experimental flag and
        whether it is built.
        """
        return MethodInfo.check({"module": str(cls.module), "name": cls.name, "description": (cls.__doc__ or "").strip().split("\n", maxsplit=1)[0],
                                 "params_schema": cls._contract().model_json_schema(), "requires": [str(hook) for hook in cls.requires],
                                 "experimental": cls.experimental, "built": cls.built})


def register(name: str) -> Callable[[type[Method]], type[Method]]:
    """Class decorator: register a method under ``name``, its own name among its module's methods (the
    stack's text: tao-khai lists no method name)."""
    name = str(name)

    def wrap(cls: type[Method]) -> type[Method]:
        """Register ``cls``; raises ``ValidationError``: ``unknown_method`` when the method names no ``module``,
        declares no ``params_model`` and ``defaults`` or its module no ``operations``, ``duplicate_method`` when
        another class holds the name.
        """
        key = (str(cls.module), name)
        if not key[0]:
            message = f"Method {name!r} names no module: declare ``module`` on the base class of its module's methods"
            raise ValidationError(ErrorCode.UNKNOWN_METHOD.value, message)
        if not cls.operations:
            message = (f"Method {name!r} of module {key[0]} serves no operation: declare ``operations`` on "
                       f"the module's base class (its home operation first)")
            raise ValidationError(ErrorCode.UNKNOWN_METHOD.value, message)
        if cls.params_model is None or cls.defaults is None:
            message = (f"Method {name!r} of module {key[0]} has no params contract: declare ``params_model`` "
                       f"and ``defaults`` on the method class")
            raise ValidationError(ErrorCode.UNKNOWN_METHOD.value, message)
        if key in _METHODS and _METHODS[key] is not cls:
            raise ValidationError(ErrorCode.DUPLICATE_METHOD.value, f"Method {name!r} is already registered for module {key[0]}")
        cls.name = name
        _DECLARED_PARAMS[key] = cls.params_model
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


def get(module: str, name: str) -> type[Method]:
    """The method class registered as ``name`` for ``module``; ``ValidationError`` (``unknown_method``) when none is."""
    load()
    key = (str(module), name)
    if key not in _METHODS:
        known = ", ".join(sorted(n for m, n in _METHODS if m == key[0])) or "none"
        raise ValidationError(ErrorCode.UNKNOWN_METHOD.value, f"No method {name!r} for module {key[0]} (installed: {known})")
    return _METHODS[key]


def names(module: str | None = None) -> tuple[tuple[str, str], ...]:
    """The ``(module, method name)`` keys registered so far, all or of one module — what ``describe``
    reports per stack. It does not load anything: the plug-ins' ``register()`` (through ``plugins.registries()``)
    fills the registry.
    """
    wanted = None if module is None else str(module)
    return tuple(key for key in sorted(_METHODS) if wanted in (None, key[0]))


def methods(module: str | None = None) -> list[type[Method]]:
    """Registered methods, all or of one module, sorted by module and name."""
    load()
    wanted = None if module is None else str(module)
    return [cls for (m, n), cls in sorted(_METHODS.items(), key=lambda kv: kv[0]) if wanted in (None, m)]


def module_of(operation: str) -> str | None:
    """The module whose method a Job of ``operation`` carries: the one whose registered methods serve it
    (``Method.operations``); ``None`` for an operation no registered method serves (the bound model's own, a
    dataset service, a gear's decision). ``ValidationError`` (``duplicate_method``) when two modules serve it.
    """
    serving = sorted({str(cls.module) for cls in methods() if str(operation) in map(str, cls.operations)})
    if len(serving) > 1:
        names = ", ".join(serving)
        raise ValidationError(ErrorCode.DUPLICATE_METHOD.value, f"Operation {operation} is served by the methods of {names}")
    return serving[0] if serving else None


def describe(modules: Iterable[str] | None = None) -> list[dict[str, Any]]:
    """``MethodInfo`` of every installed method, or of those of ``modules``."""
    wanted = None if modules is None else {str(m) for m in modules}
    return [cls.info() for cls in methods() if wanted is None or str(cls.module) in wanted]


def contracts() -> dict[str, dict[str, Any]]:
    """``{"<module>.<method>": {"operation", "schema", "defaults", "built"}}`` of every registered method
    (``Method.contract``) — the entries ``describe()`` reports under ``capabilities.methods``. The
    worker's tools resolve a Job's decision values with it (``resolved.job_values``) the way the host
    resolves them with ``Offers.methods()``.
    """
    return {f"{cls.module}.{cls.name}": cls.contract() for cls in methods()}


__all__ = ["Method", "contracts", "describe", "get", "load", "methods", "module_of", "register"]
