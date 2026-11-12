# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic top-K selection, with model-family diversity before variants.

K and the orientation default to ``planner.selection`` in the CV defaults (``khai.core.cv.defaults``);
``limits.candidates`` bounds K.
"""

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from khai.core.cv.planning import Candidate
from khai.core.cv.vocab import ErrorCode, Orientation
from khai.harness.cv.errors import fail

Priors = Mapping[str, Mapping[str, float]]


def _ranking(priors: Priors, field: str) -> Callable[[Candidate], tuple]:
    """Sort key: candidates with a prior first, larger prior first, then by id (stable and
    deterministic).
    """

    def key(candidate: Candidate) -> tuple:
        value = priors.get(candidate.candidate_id, {}).get(field)
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
            fail(
                ErrorCode.INVALID_PRIOR,
                "Candidate priors must be finite comparable scores; larger is better",
            )
        return (value is None, -value if value is not None else 0, candidate.candidate_id)

    return key


def _families_first(ranked: Iterable[Candidate]) -> list[Candidate]:
    """The best candidate of each family in rank order, then the remaining variants in rank order."""
    diverse, variants, families = [], [], set()
    for candidate in ranked:
        if candidate.family in families:
            variants.append(candidate)
        else:
            families.add(candidate.family)
            diverse.append(candidate)
    return diverse + variants


@dataclass(frozen=True)
class Selection:
    """How many candidates to keep (``k``), by which prior (``orientation``), from which scores
    (``priors``: candidate id -> scores). ``k`` and ``orientation`` default to ``planner.selection``.
    """

    k: int | None = None
    orientation: str | None = None
    priors: Priors | None = None


def select_candidates(
    candidates: Iterable[Candidate],
    selection: Selection = Selection(),
    *,
    defaults: dict[str, Any],
) -> tuple[Candidate, ...]:
    """The top ``k`` candidates ranked by their ``orientation`` prior, distinct families first;
    ``invalid_selection`` unless ``k`` is in ``[1, limits.candidates]`` and ``orientation`` is a
    ``vocab.Orientation``.
    """
    settings, limit = defaults["planner"]["selection"], defaults["limits"]["candidates"]
    k = settings["k"] if selection.k is None else selection.k
    orientation = selection.orientation or settings["orientation"]
    priors = selection.priors
    if type(k) is not int or not 1 <= k <= limit or orientation not in set(Orientation):
        fail(
            ErrorCode.INVALID_SELECTION,
            f"Selection requires K in [1,{limit}] (limits.candidates) and an orientation of "
            f"{Orientation.values()}",
        )
    ranked = sorted(candidates, key=_ranking(priors or {}, Orientation(orientation).value))
    return tuple(_families_first(ranked)[:k])
