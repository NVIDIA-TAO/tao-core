# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model configuration resolution and the configuration declarations (khai's built-in models)."""

from khai.core.cv.config.models.loader import (
    config_dirs,
    load_model,
    model_ids,
    model_recipe,
    model_schema,
)
from khai.core.cv.config.spec import ConfigSpec, installed, specs

__all__ = [
    "ConfigSpec",
    "config_dirs",
    "installed",
    "load_model",
    "model_ids",
    "model_recipe",
    "model_schema",
    "specs",
]
