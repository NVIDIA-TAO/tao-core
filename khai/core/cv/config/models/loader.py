# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve built-in Python defaults, YAML recipes and caller overrides without worker imports."""

import importlib
import pkgutil
from collections.abc import Mapping
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import Any

import yaml

from khai.core.cv.config import models
from khai.core.cv.schema.common import Document
from khai.core.validation import validate_json, validate_schema

CONFIG_DIR = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=None)
def _configurations() -> dict[str, ModuleType]:
    """Discover model packages once, on first use; ids come from folder names, never from callers."""
    configurations = {}
    for module_info in pkgutil.iter_modules(models.__path__):
        if not module_info.ispkg:
            continue
        name = module_info.name
        module = importlib.import_module(f"{models.__name__}.{name}.default_config")
        experiment = getattr(module, "ExperimentConfig", None)
        if not (isinstance(experiment, type) and issubclass(experiment, Document)):
            raise ValueError(f"Model package {name!r} must define default_config.ExperimentConfig")
        configurations[name.replace("_", "-")] = module
    return configurations


def _configuration(model_id: str) -> ModuleType:
    """Find a discovered model configuration; caller ids are looked up, never imported."""
    try:
        return _configurations()[model_id]
    except KeyError:
        raise ValueError(f"Unknown model configuration: {model_id!r}") from None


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
