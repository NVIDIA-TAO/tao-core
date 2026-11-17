# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Resolve built-in Python defaults, YAML recipes and caller overrides without worker imports.

Model configurations are discovered through the declarations (``config/spec.py``: khai's built-in
``khai.core.cv.config.models`` and any test-installed package): every declared ``models`` package
contributes the folders its declaration enables, one per model (the built-in one enables
``siglip2_pas``; this package's own ``loader`` module is not a folder).
``config_dirs()`` returns the folders the configuration is read from — every declared models
package plus each declaration's sibling ``common`` package when it has one.
"""

import importlib
import importlib.util
import pkgutil
from collections.abc import Mapping
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import Any

import yaml

from khai.core.cv.config.spec import register_cache_reset, specs
from khai.core.cv.schema.common import Document
from khai.core.validation import validate_json, validate_schema


@lru_cache(maxsize=None)
def _configurations() -> dict[str, ModuleType]:
    """Discover the enabled model packages of every declaration once, on first use; ids come from
    folder names, never from callers. A model id declared by two packages fails naming both, and an
    enabled folder its package lacks fails naming it.
    """
    configurations = {}
    owners = {}
    for declaration in specs():
        if declaration.models is None:
            continue
        package = importlib.import_module(declaration.models)
        folders = [info.name for info in pkgutil.iter_modules(package.__path__) if info.ispkg]
        missing = sorted(set(declaration.enabled or ()) - set(folders))
        if missing:
            raise ValueError(f"{declaration.models} has no model package {missing[0]!r} to enable")
        for name in folders:
            if not declaration.enables(name):
                continue
            module = importlib.import_module(f"{declaration.models}.{name}.default_config")
            experiment = getattr(module, "ExperimentConfig", None)
            if not (isinstance(experiment, type) and issubclass(experiment, Document)):
                raise ValueError(f"Model package {name!r} must define default_config.ExperimentConfig")
            model_id = name.replace("_", "-")
            if model_id in configurations:
                raise ValueError(
                    f"Model {model_id!r} is declared by both {owners[model_id]} and {declaration.models}"
                )
            configurations[model_id] = module
            owners[model_id] = declaration.models
    return configurations


def _configuration(model_id: str) -> ModuleType:
    """Find a discovered model configuration; caller ids are looked up, never imported."""
    try:
        return _configurations()[model_id]
    except KeyError:
        raise ValueError(f"Unknown model configuration: {model_id!r}") from None


def _common_dir(models_package: str) -> Path | None:
    """The folder of the ``common`` package sibling to a declared models package (``a.b.models``
    pairs with ``a.b.common``), or ``None`` when the declaration has no parent package or the
    sibling does not exist.
    """
    parent, _, _ = models_package.rpartition(".")
    if not parent:
        return None
    found = importlib.util.find_spec(f"{parent}.common")
    if found is None or not found.submodule_search_locations:
        return None
    return Path(next(iter(found.submodule_search_locations))).resolve()


@lru_cache(maxsize=None)
def _config_dirs() -> tuple[Path, ...]:
    """The folder of every declared models package plus each declaration's sibling ``common``
    package folder when it has one, computed once."""
    directories = []
    for declaration in specs():
        if declaration.models is None:
            continue
        package = importlib.import_module(declaration.models)
        directories.append(Path(next(iter(package.__path__))).resolve())
        common = _common_dir(declaration.models)
        if common is not None:
            directories.append(common)
    return tuple(directories)


def config_dirs() -> tuple[Path, ...]:
    """The folders the configuration is read from: every declared models package and each
    declaration's sibling ``common`` package when it has one. ``ValueError`` propagates from an
    unimportable declaration.
    """
    return _config_dirs()


def merge(base: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """Deep-merge objects, replacing other values, and return an independent dictionary."""
    result = deepcopy(dict(base))
    for key, value in overrides.items():
        nested = isinstance(value, dict) and isinstance(result.get(key), dict)
        result[key] = merge(result[key], value) if nested else deepcopy(value)
    return result


def model_schema(model_id: str) -> dict[str, Any]:
    """Return a fresh validation schema for one registered model."""
    schema = _configuration(model_id).ExperimentConfig.model_json_schema()
    validate_schema(schema)
    return schema


@lru_cache(maxsize=None)
def _recipe(model_id: str) -> dict[str, Any]:
    """Read and validate a packaged YAML recipe over the model's Python defaults on first use."""
    module = _configuration(model_id)
    path = Path(module.__file__).with_name("experiment.yaml")
    overrides = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(overrides, dict):
        raise ValueError(f"Model recipe must be an object: {model_id}")
    value = merge(module.ExperimentConfig().model_dump(mode="json"), overrides)
    validate_json(value, model_schema(model_id))
    module.ExperimentConfig.check(value)
    return value


def model_ids() -> tuple[str, ...]:
    """The built-in model ids (folder names), sorted."""
    return tuple(sorted(_configurations()))


def load_model(model_id: str, overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Apply caller overrides over Python defaults and the packaged YAML recipe, then validate."""
    module = _configuration(model_id)
    value = merge(_recipe(model_id), overrides if overrides is not None else {})
    validate_json(value, model_schema(model_id))
    module.ExperimentConfig.check(value)
    return value


def model_recipe(model_id: str) -> dict[str, Any]:
    """Return the resolved defaults and schema used to assemble a compatible worker manifest."""
    return {"defaults": load_model(model_id), "config_schema": model_schema(model_id)}


def _reset_caches() -> None:
    """Drop every cache derived from the declarations (``config.spec.installed`` runs it)."""
    _configurations.cache_clear()
    _config_dirs.cache_clear()
    _recipe.cache_clear()


register_cache_reset(_reset_caches)
