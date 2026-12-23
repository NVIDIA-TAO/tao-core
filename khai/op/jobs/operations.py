# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The shared operation machinery every Job component builds on: ``Invocation`` (a component call's
arguments), ``configured_seeds`` (the recorded seed paths), ``Coverage`` (the data roles a component
touches) and ``SEED_SCOPE``. The model stack's ``ModelOperation`` base moved to the model stack's own ops
package with its packs; a Job's ``context`` is ``jobs.JobContext`` (``artifacts``, ``workspace``).
"""
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SEED_SCOPE = "Recorded explicit native configuration; the framework does not reset global Python or GPU RNG state"


@dataclass(frozen=True)
class Invocation:
    """One accepted component request: the Job's context, the verified checkpoint and the native output directory."""

    request: Mapping[str, Any]
    context: Any
    checkpoint: Path
    output: Path

    @property
    def workspace(self) -> Path:
        """The Job's workspace directory."""
        return self.context.workspace

    @property
    def artifacts(self) -> Any:
        """The Job's artifact store."""
        return self.context.artifacts


def configured_seeds(config: Mapping[str, Any], path: tuple[str, ...] = ()) -> dict[str, Any]:
    """Every configuration value whose key names a seed, keyed by its dotted path."""
    seeds = {}
    for key, value in config.items():
        if "seed" in key.lower():
            seeds[".".join((*path, key))] = value
        elif isinstance(value, dict):
            seeds.update(configured_seeds(value, (*path, key)))
    return seeds


@dataclass(frozen=True)
class Coverage:
    """Which data one operation ran on: the dataset reference, its role and how many samples it covered."""

    dataset: Mapping[str, Any]
    role: str
    sample_count: int
