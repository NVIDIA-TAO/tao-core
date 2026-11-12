# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Experience memory: what the CV host learned from finished rounds, recalled as priors.

After each completed round and each run's outcome the CV host distils records from the round's committed
events: gaps from the analyze / route events, the fix from the routing decision, the gain from the evaluate
deltas, the cost from the GPU-hour receipts. Only the host writes records. A decision point's reasoning
context reads them as priors: evidence, not rules. Plan facts never live in an agent's own memory.
"""

from typing import Literal, Optional

from khai.core.cv.schema.common import Count, Document, Fraction, Positive, Text

RECORD_PREFIX = "E-"  # an experience record's id is E-<n>: the store's n-th record


class GapShare(Document):
    """One failure kind and its share of the round's failures."""

    kind: Text
    share: Fraction


class Fix(Document):
    """What the round did about the gaps: the routing path, its method and how much (samples, steps, ...)."""

    path: Text
    method: Optional[Text] = None
    amount: Optional[float] = None


class ExperienceEnv(Document):
    """Where the record was made: on an air-gapped site or not (recall prefers the same kind), and
    optionally the device, model and harness.
    """

    air_gapped: bool
    device: Optional[Text] = None
    model: Optional[Text] = None
    harness: Optional[Text] = None


class ExperienceSource(Document):
    """The committed evidence a record was distilled from."""

    plan_id: Text
    run_id: Optional[Text] = None
    round: Optional[Count] = None
    decision_id: Optional[Text] = None


class ExperienceRecord(Document):
    """One round's lesson: for these gaps on this task, this fix gained ``gain`` (the primary metric's delta)
    for ``cost_gpu_h`` GPU-hours.
    """

    schema_version: Literal[1]
    record_id: Text  # RECORD_PREFIX + its number in the store
    task: Text  # the task profile id (recall filters on it exactly)
    gaps: list[GapShare]
    fix: Fix
    gain: float
    cost_gpu_h: float
    env: ExperienceEnv
    source: ExperienceSource
    created_at: Optional[Text] = None


class MemoryQuery(Document):
    """A recall query: records for a task, ranked by how much their gaps overlap ``gaps``."""

    task: Text
    gaps: list[GapShare] = []
    air_gapped: Optional[bool] = None  # prefer records from the same kind of site
    k: Optional[Positive] = None  # capped by the host's recall settings


class MemoryHit(Document):
    """A recalled record, its score and why it ranked."""

    record: ExperienceRecord
    score: float
    why: Text


__all__ = [
    "RECORD_PREFIX",
    "ExperienceEnv",
    "ExperienceRecord",
    "ExperienceSource",
    "Fix",
    "GapShare",
    "MemoryHit",
    "MemoryQuery",
]
