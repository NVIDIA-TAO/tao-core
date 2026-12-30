# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The lines of the answer of ``khai workflow check``, about a skill (``skill_check``) or a model
(``model_check``), and the texts that both have."""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from khai.harness.skills import SKILL_FILE

OK, NOTE, ERROR = "ok", "note", "error"
SKILL = "data-gear"  # the master skill where an admin names more images and models for KHAI's gears


@dataclass(frozen=True)
class Finding:
    """One line of the answer. ``level``: ``ok``, ``note`` (a thing to know) or ``error`` (a gateway or a plan
    would refuse it). ``about``: the file, the step card or the model that it is about."""

    level: str
    about: str
    text: str


def needs_servers(names: Iterable[str]) -> str:
    """What the gateway needs for a step that calls these servers."""
    return f"it calls {', '.join(names)}, so the gateway needs that in its settings (/model)"


def in_front_matter(root: Path, *lines: str) -> str:
    """Where the images and the models of KHAI's gears are named, and the ``lines`` that are needed there."""
    return f"Write in the front matter of {root / SKILL / SKILL_FILE}: {', '.join(lines)}"


__all__ = [
    "ERROR",
    "Finding",
    "NOTE",
    "OK",
    "SKILL",
    "in_front_matter",
    "needs_servers",
]
