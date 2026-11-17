# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The one reader of the CV catalog: model manifests (catalog metadata composed with each model's
config recipe) and task profiles — shared by the host registries and the op service.

Each declared models package holds one folder per model with its ``catalog.yaml``, read only for
the folders its declaration enables; task profiles stay under ``catalog/tasks/``. ``CATALOG`` is
the packaged task-catalog location and may be replaced by tests together with the caches'
``cache_clear()``.
"""

from copy import deepcopy
from functools import lru_cache
from importlib.resources import files
from typing import TYPE_CHECKING, Any

import yaml

from khai.core.cv.config import model_recipe
from khai.core.cv.config.spec import ConfigSpec, register_cache_reset, specs
from khai.core.cv.schema.packs import ModelMetadata, PackManifest
from khai.core.cv.schema.tasks import TaskProfile

if TYPE_CHECKING:
    from importlib.resources.abc import Traversable

CATALOG = files("khai.core.cv.catalog")  # the packaged catalog location (tasks/)


def _yaml_files(folder: "Traversable") -> list["Traversable"]:
    """The ``.yaml`` files of a catalog folder, by name."""
    files_ = (path for path in folder.iterdir() if path.name.endswith(".yaml"))
    return sorted(files_, key=lambda path: path.name)


def _model_entries(declaration: ConfigSpec) -> list[tuple[str, "Traversable"]]:
    """The ``(folder, catalog.yaml)`` pairs of the folders one declaration enables in its models
    package, by folder name."""
    if declaration.models is None:
        return []
    package = files(declaration.models)
    entries = []
    for folder in sorted(package.iterdir(), key=lambda path: path.name):
        if not folder.is_dir() or not declaration.enables(folder.name):
            continue
        entry = folder.joinpath("catalog.yaml")
        if entry.is_file():
            entries.append((folder.name, entry))
    return entries


@lru_cache(maxsize=None)
def _model_metadata() -> dict[str, dict[str, Any]]:
    """Every declared model's catalog entry by pack folder name, read and checked once; the
    entry's ``id`` must match its folder. ``ValueError`` on a misplaced entry or a repeated model
    id.
    """
    metadata = {}
    for declaration in specs():
        for folder, path in _model_entries(declaration):
            label = f"{declaration.models}/{folder}/catalog.yaml"
            entry = ModelMetadata.check(yaml.safe_load(path.read_text()), f"catalog {label}")
            if entry["id"] in {row["id"] for row in metadata.values()}:
                raise ValueError(f"Duplicate model id: {entry['id']}")
            expected = entry["id"].replace("-", "_")
            if expected != folder:
                raise ValueError(f"Model {entry['id']} must be filed as {expected}/catalog.yaml")
            metadata[folder] = entry
    return metadata


def model_metadata() -> dict[str, dict[str, Any]]:
    """The catalog's model entries by pack folder name (fresh copies), each a checked
    ``ModelMetadata``.
    """
    return deepcopy(_model_metadata())


@lru_cache(maxsize=1)
def _manifests() -> dict[str, dict[str, Any]]:
    """Every built-in pack manifest by folder name, composed once: the catalog metadata with the
    model recipe's ``defaults`` and ``config_schema``. Depends on the declarations through
    ``model_recipe``, so ``installed()`` resets it.
    """
    return {
        folder: PackManifest.check({**metadata, **model_recipe(metadata["id"])})
        for folder, metadata in _model_metadata().items()
    }


def model_manifests() -> dict[str, dict[str, Any]]:
    """The built-in model manifests by pack folder name (fresh copies), each a ``PackManifest``:
    the catalog metadata with the model recipe's ``defaults`` and ``config_schema``.
    """
    return deepcopy(_manifests())


@lru_cache(maxsize=1)
def _task_index() -> dict[tuple[str, str], TaskProfile]:
    """Every task profile by ``(category folder, file stem)``, read once; the profile's category
    must equal its folder and ids may not repeat. ``ValueError`` on a misplaced entry, a repeated
    id or an invalid profile.
    """
    profiles = {}
    identities = set()
    tasks = CATALOG.joinpath("tasks")
    for category in sorted(tasks.iterdir(), key=lambda path: path.name):
        if not category.is_dir():
            continue
        for path in _yaml_files(category):
            profile = TaskProfile.parse(
                yaml.safe_load(path.read_text()), f"task profile {category.name}/{path.name}"
            )
            if profile.category != category.name:
                raise ValueError(
                    f"Task {profile.id} is filed under {category.name}, not its category "
                    f"{profile.category}"
                )
            if profile.id in identities:
                raise ValueError(f"Duplicate task profile id: {profile.id}")
            identities.add(profile.id)
            profiles[category.name, path.name.removesuffix(".yaml")] = profile
    return profiles


def task_profiles() -> dict[str, TaskProfile]:
    """The catalog's task profiles by id."""
    return {profile.id: profile for profile in _task_index().values()}


def task_profile(category: str, name: str) -> TaskProfile:
    """The registered profile in ``tasks/<category>/<name>.yaml``; ``ValueError`` when absent."""
    try:
        return _task_index()[category, name]
    except KeyError:
        raise ValueError(f"No task profile tasks/{category}/{name}.yaml") from None


def _reset_caches() -> None:
    """Drop the caches that derive from the declarations (``config.spec.installed`` runs it)."""
    _model_metadata.cache_clear()
    _manifests.cache_clear()


register_cache_reset(_reset_caches)


__all__ = ["CATALOG", "model_manifests", "model_metadata", "task_profile", "task_profiles"]
