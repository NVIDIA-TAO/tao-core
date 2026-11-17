# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The runner's gear packages: ``common`` (code the engine and several gears share) plus one rules
package per gear, all built in (``BUILT_IN``): ``data_gear``, ``hpo_gear`` and ``model_gear`` (the
compression steps and decisions, and the deployment steps in ``model_gear.deploy``). A step type's
builders live in the package of its core-catalog gear (``khai.core/cv/workflows/steps/<gear>.yaml``);
a gear package never imports another gear package. No ``khai.gears`` entry point is read: an installed
gear repository adds no builders, so the host plans and builds every workflow with khai alone.

Nothing is loaded at import: ``packages()``, ``gears_by_name()``, ``steps()``, ``prepare()`` and
``defaults()`` build their tables on first use and cache them, so importing this module — or a rules
package that imports it — never re-enters the package load.
"""

import importlib
from contextlib import contextmanager
from functools import cache

from khai.harness.cv.runner.gears import common
from khai.harness.cv.runner.gears.common.base import BoundRunner, RunInputs, StepPlan, not_built
from khai.harness.cv.runner.gears.common.steps import Evaluation, evaluation_request

BUILT_IN = ("data_gear", "hpo_gear", "model_gear")  # the gear rules packages, in load order


@cache
def packages():
    """The rules packages in load order: ``common`` first, then the ``BUILT_IN`` gear packages, then
    the test-installed ones."""
    return (
        (common,)
        + tuple(importlib.import_module(f"{__name__}.{name}") for name in BUILT_IN)
        + _EXTRA
    )


@cache
def gears_by_name():
    """Gear (``vocab.Gear`` or ``None`` for common) -> its rules packages, in load order."""
    gears = {}
    for package in packages():
        gears.setdefault(package.GEAR, ())
        gears[package.GEAR] += (package,)
    return gears


@cache
def _merged(table):
    """The ``table`` dicts of ``packages()`` merged; the same key twice is an ``ImportError``."""
    merged = {}
    owners = {}
    for package in packages():
        for key, value in getattr(package, table).items():
            if key in merged:
                raise ImportError(
                    f"{table} key {key} is provided by both {owners[key]} and {package.__name__}"
                )
            merged[key] = value
            owners[key] = package.__name__
    return merged


def steps():
    """The merged ``STEPS`` table (step type -> builder)."""
    return _merged("STEPS")


def prepare():
    """The merged ``PREPARE`` table (step type -> precondition layer)."""
    return _merged("PREPARE")


def defaults():
    """The merged ``DEFAULTS`` table (decision point -> decider)."""
    return _merged("DEFAULTS")


def builder(step_type):
    """The builder of ``step_type``, or a ``not_built`` builder when no installed rules package
    builds it.
    """
    return steps().get(step_type, not_built(step_type, "no installed rules package builds it"))


def register_decisions(registry) -> None:
    """Register every rules package's in-process decision components in load order."""
    for package in packages():
        package.register(registry)


def reset() -> None:
    """Drop every cached table (tests): the next read rebuilds them from the packages."""
    packages.cache_clear()
    gears_by_name.cache_clear()
    _merged.cache_clear()


_EXTRA = ()


@contextmanager
def installed(package):
    """Install ``package`` (a rules package object or its name) for the block: its steps, prepare
    functions, defaults and decisions join the tables until the block exits."""
    global _EXTRA
    _EXTRA = (*_EXTRA, importlib.import_module(package) if isinstance(package, str) else package)
    reset()
    try:
        yield package
    finally:
        _EXTRA = tuple(existing for existing in _EXTRA if existing is not package)
        reset()


__all__ = [
    "BUILT_IN",
    "BoundRunner",
    "Evaluation",
    "RunInputs",
    "StepPlan",
    "builder",
    "defaults",
    "evaluation_request",
    "gears_by_name",
    "packages",
    "prepare",
    "register_decisions",
    "reset",
    "steps",
]
