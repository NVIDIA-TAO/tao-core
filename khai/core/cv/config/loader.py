# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Resolve built-in Python defaults, YAML recipes and caller overrides without worker imports.

Model configurations are discovered through the declarations (``config/spec.py``: khai's built-in
declaration enables none — every model configuration lives in a stack plug-in's ``config_package``
— and any test-installed package): every declared ``models`` package contributes the folders its
declaration enables, one per model (the ``loader`` module is not a folder).
``config_dirs()`` returns the folders the configuration is read from — every declared models
package plus each declaration's sibling ``common`` package when it has one.
"""

import importlib
import importlib.util
import logging
import pkgutil
from collections.abc import Mapping
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import Any

import yaml

from khai.core.cv.config.paths import upgrade_config
from khai.core.cv.config.spec import register_cache_reset, specs
from khai.core.cv.schema.common import Document
from khai.core.cv.validation import inline_refs
from khai.core.validation import validate_json, validate_schema

PRESETS_DIR = "presets"  # a model's named presets, one YAML file each, beside its recipe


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


_COMPOSITE = ("allOf", "anyOf", "oneOf", "not")


def merge(base: Mapping[str, Any], overrides: Mapping[str, Any],
          schema: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Deep-merge objects, replacing other values, and return an independent dictionary.

    ``schema`` (the configuration's JSON Schema, ``#/$defs`` inlined) makes composite fields atomic:
    a value a field declares with ``allOf``/``anyOf``/``oneOf``/``not`` replaces the previous one whole —
    a union member is a complete document, never a partial merge with another member's keys (the leaf
    rule ``config_override_issues`` checks overrides by). Fields absent from ``schema`` merge as before.
    """
    properties = inline_refs(schema).get("properties") if isinstance(schema, Mapping) else None
    result = deepcopy(dict(base))
    for key, value in overrides.items():
        nested = isinstance(value, Mapping) and isinstance(result.get(key), dict)
        child = inline_refs(properties.get(key)) if nested and isinstance(properties, Mapping) else None
        if isinstance(child, Mapping) and any(combiner in child for combiner in _COMPOSITE):
            nested = False
        result[key] = merge(result[key], value, child) if nested else deepcopy(value)
    return result


def model_schema(model_id: str) -> dict[str, Any]:
    """Return a fresh validation schema for one registered model."""
    schema = _configuration(model_id).ExperimentConfig.model_json_schema()
    validate_schema(schema)
    return schema


def _legacy(module: ModuleType) -> list[dict[str, Any]]:
    """The config's declared drop/rename list (``ExperimentConfig.LEGACY``: keys a stored config
    written before the schema dropped or renamed them may still carry —
    ``[{"drop", "reason"}, ...]``, ``[{"rename", "to", "reason"}, ...]``)."""
    return list(getattr(module.ExperimentConfig, "LEGACY", ()) or ())


def _upgraded(model_id: str, module: ModuleType, value: Mapping[str, Any]) -> dict[str, Any]:
    """``value`` with the config's declared legacy keys dropped or renamed, the paths logged once
    with their reasons."""
    upgraded, changed = upgrade_config(value, _legacy(module))
    if changed:
        legacy = {entry.get("drop", entry.get("rename")): entry.get("reason", "")
                  for entry in _legacy(module)}
        logging.getLogger(__name__).info(
            "Dropped or renamed legacy %s config keys: %s",
            model_id,
            ", ".join(f"{path} ({legacy[path]})" for path in changed),
        )
    return upgraded


def _base(model_id: str) -> dict[str, Any]:
    """The model's packaged YAML recipe over its Python defaults, validated: its configuration before any
    preset."""
    module = _configuration(model_id)
    path = Path(module.__file__).with_name("experiment.yaml")
    overrides = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(overrides, dict):
        raise ValueError(f"Model recipe must be an object: {model_id}")
    value = _upgraded(
        model_id, module,
        merge(module.ExperimentConfig().model_dump(mode="json"), overrides, model_schema(model_id)))
    return _validated(model_id, value)


def _validated(model_id: str, value: dict[str, Any]) -> dict[str, Any]:
    """``value`` when it is a valid configuration of the model; ``ValueError`` otherwise."""
    validate_json(value, model_schema(model_id))
    _configuration(model_id).ExperimentConfig.check(value)
    return value


@lru_cache(maxsize=None)
def _recipe(model_id: str) -> dict[str, Any]:
    """The model's defaults, resolved on first use: its base configuration (``_base``) with its default
    preset applied, when it has presets."""
    presets = _presets(model_id)
    default = next((preset for preset in presets.values() if preset.get("default")), None)
    base = _base(model_id)
    if not default:
        return base
    return _validated(model_id, merge(base, default["config"], model_schema(model_id)))


def model_ids() -> tuple[str, ...]:
    """The built-in model ids (folder names), sorted."""
    return tuple(sorted(_configurations()))


def load_model(model_id: str, overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Apply caller overrides over the model's defaults (Python defaults, the packaged YAML recipe and the
    default preset), then validate.

    The overrides are the stored/caller document: their legacy keys upgrade before the merge, so
    a rename never collides with the recipe's own current key (``mining`` → ``scoring``).
    """
    module = _configuration(model_id)
    overrides = _upgraded(model_id, module, overrides) if overrides else {}
    value = merge(_recipe(model_id), overrides, model_schema(model_id))
    return _validated(model_id, value)


@lru_cache(maxsize=None)
def _presets(model_id: str) -> dict[str, dict[str, Any]]:
    """The model's named presets by name, read and checked once. Each ``presets/<name>.yaml`` beside its
    recipe holds a ``description`` and the ``config`` it sets over the model's base configuration; exactly
    one is the ``default: true`` preset, the one a plan uses when its request names none. Every preset of
    a model sets the same settings, so choosing one replaces every value another would set. ``ValueError``
    when a preset is malformed, the base with it is not a valid configuration, no preset or several are
    the default, or the presets set different settings.
    """
    folder = Path(_configuration(model_id).__file__).with_name(PRESETS_DIR)
    presets = {}
    for path in sorted(folder.glob("*.yaml")):
        preset = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not _well_formed(preset):
            raise ValueError(
                f"Model preset {model_id}/{path.stem} must hold a description, a config and optionally "
                "default: true"
            )
        _validated(model_id, merge(_base(model_id), preset["config"], model_schema(model_id)))
        presets[path.stem] = preset
    if not presets:
        return presets
    defaults = [name for name, preset in presets.items() if preset.get("default")]
    if len(defaults) != 1:
        raise ValueError(f"Model {model_id} needs exactly one default preset, not {defaults or 'none'}")
    settings = {name: _settings(preset["config"]) for name, preset in presets.items()}
    first = settings[defaults[0]]
    for name, own in settings.items():
        if own != first:
            differ = sorted(own ^ first)
            raise ValueError(
                f"Model preset {model_id}/{name} must set the same settings as {defaults[0]}: {differ}"
            )
    return presets


def _well_formed(preset: Any) -> bool:
    """Whether a preset file holds a ``description``, a ``config`` and at most ``default: true``."""
    return (
        isinstance(preset, dict)
        and {"description", "config"} <= set(preset) <= {"description", "config", "default"}
        and isinstance(preset["description"], str)
        and isinstance(preset["config"], dict)
        and preset.get("default", True) is True
    )


def _settings(config: Mapping[str, Any], prefix: str = "") -> set[str]:
    """The dotted path of every setting ``config`` sets (a value that is not an object)."""
    paths = set()
    for key, value in config.items():
        path = f"{prefix}{key}"
        paths |= _settings(value, f"{path}.") if isinstance(value, Mapping) and value else {path}
    return paths


def model_recipe(model_id: str) -> dict[str, Any]:
    """Return the resolved defaults (with the default preset), schema and legacy list used to assemble a
    compatible worker manifest, with the model's ``presets`` when it has any."""
    recipe = {
        "defaults": load_model(model_id),
        "config_schema": model_schema(model_id),
        "legacy": _legacy(_configuration(model_id)),
    }
    presets = _presets(model_id)
    if presets:
        recipe["presets"] = deepcopy(presets)
    return recipe


def _reset_caches() -> None:
    """Drop every cache derived from the declarations (``config.spec.installed`` runs it)."""
    _configurations.cache_clear()
    _config_dirs.cache_clear()
    _recipe.cache_clear()
    _presets.cache_clear()


register_cache_reset(_reset_caches)
