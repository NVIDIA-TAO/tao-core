# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small parts of the sentences that KHAI says to people and agents."""

from collections.abc import Iterable
from typing import Any


def how_many(number: int, thing: str) -> str:
    """A number of things: ``1 GPU``, ``2 GPUs``, ``3 entries``, ``1,200 rows``."""
    several = f"{thing[:-1]}ies" if thing.endswith("y") else f"{thing}s"
    return f"{number:,} {thing if number == 1 else several}"


def listed(things: Iterable[Any]) -> str:
    """``a, b and c``; ``nothing`` for none."""
    texts = [str(thing) for thing in things]
    if len(texts) < 2:
        return texts[0] if texts else "nothing"
    return f"{', '.join(texts[:-1])} and {texts[-1]}"


__all__ = ["how_many", "listed"]
