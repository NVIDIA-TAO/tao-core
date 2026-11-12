# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The packaged khai.core CV catalog read on the host: model manifests (catalog metadata composed with
the model's config recipe) and task profiles. The catalog is YAML data in ``khai.core.cv.catalog``;
``khai.core.cv.catalog.reader`` owns the loading (``docs/cv-configuration.md``). This module never
imports khai.op.
"""

from typing import Any

from khai.core.cv.catalog import reader
from khai.core.cv.schema.tasks import TaskProfile

CATALOG = reader.CATALOG  # the packaged catalog location (tasks/)


def model_manifests() -> dict[str, dict[str, Any]]:
    """The built-in model manifests by pack folder name (fresh copies); see ``catalog.reader``."""
    return reader.model_manifests()


def task_profiles() -> dict[str, TaskProfile]:
    """The catalog's task profiles by id; see ``catalog.reader``."""
    return reader.task_profiles()


__all__ = ["CATALOG", "model_manifests", "task_profiles"]
