# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The packaged khai.core CV catalog read on the host: model manifests (catalog metadata composed with
the model's config recipe) and task profiles. The catalog is YAML data in ``khai.core.cv.catalog``; the
harness owns its loading (``docs/cv-configuration.md``). This module never imports khai.cv.
"""

from copy import deepcopy
from functools import lru_cache
from importlib.resources import files
from typing import TYPE_CHECKING, Any

import yaml

from khai.core.cv.config import model_recipe
from khai.core.cv.schema import PackManifest
from khai.core.cv.schema.packs import ModelMetadata
from khai.core.cv.schema.tasks import TaskProfile

if TYPE_CHECKING:
    from importlib.resources.abc import Traversable

CATALOG = files("khai.core.cv.catalog")  # the packaged catalog location (models/, tasks/)


def _yaml_files(folder: "Traversable") -> list["Traversable"]:
    """The ``.yaml`` files of a catalog folder, by name."""
    files_ = (path for path in folder.iterdir() if path.name.endswith(".yaml"))
    return sorted(files_, key=lambda path: path.name)


@lru_cache(maxsize=1)
def _manifests() -> dict[str, dict[str, Any]]:
    """Every built-in pack manifest, by pack folder name, read and composed once."""
    manifests = {}
    for path in _yaml_files(CATALOG.joinpath("models")):
        metadata = ModelMetadata.check(yaml.safe_load(path.read_text()), f"catalog models/{path.name}")
        model_id = metadata["id"]
        folder = model_id.replace("-", "_")
        if folder != path.name.removesuffix(".yaml"):  # one file per id, so ids cannot repeat
            raise ValueError(f"Model {model_id} must be filed as {folder}.yaml")
        manifests[folder] = PackManifest.check({**metadata, **model_recipe(model_id)})
    return manifests


@lru_cache(maxsize=1)
def _profiles() -> dict[str, TaskProfile]:
    """Every task profile, by id, read once."""
    profiles = {}
    tasks = CATALOG.joinpath("tasks")
    for category in sorted(tasks.iterdir(), key=lambda p: p.name):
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
            if profile.id in profiles:
                raise ValueError(f"Duplicate task profile id: {profile.id}")
            profiles[profile.id] = profile
    return profiles


def model_manifests() -> dict[str, dict[str, Any]]:
    """The built-in model manifests by pack folder name (fresh copies), each a ``PackManifest``:
    the catalog metadata with the model recipe's ``defaults`` and ``config_schema``.
    """
    return deepcopy(_manifests())


def task_profiles() -> dict[str, TaskProfile]:
    """The catalog's task profiles by id."""
    return dict(_profiles())


__all__ = ["CATALOG", "model_manifests", "task_profiles"]
