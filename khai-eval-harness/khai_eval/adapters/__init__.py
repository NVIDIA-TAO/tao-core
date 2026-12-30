# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where each KHAI version keeps a plan's state and results. One module per version."""

from khai_eval.adapters.base import Delivery, Plan
from khai_eval.adapters.v01 import V01
from khai_eval.errors import ConfigError

ADAPTERS = {"v01": V01}

__all__ = ["ADAPTERS", "Delivery", "Plan", "adapter_for"]


def adapter_for(name: str):
    if name not in ADAPTERS:
        raise ConfigError(f"khai.adapter: {name!r} is not one of {', '.join(ADAPTERS)}")
    return ADAPTERS[name]
