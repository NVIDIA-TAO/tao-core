# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The result envelope (design §2.2): the fixed top level of a step result the engine reads.

Stored results keep their metrics under ``result["metrics"]`` and the slot outputs a step gives as
top-level fields named by the slot; ``envelope_of`` maps them onto ``ResultEnvelope`` in place, so
no store migration is needed. ``payload`` is whatever the operation wrote beyond those — opaque to
the engine, described by the operation's published schema.
"""

from typing import Any, Mapping, Optional

from khai.core.cv.schema.common import Document, Text
from khai.core.cv.workflows.steps import slot_kinds

_RESULT_FIELDS = ("metrics", "report", "stop")


class Metric(Document):
    """One measured metric of a step result: its value, and when given the unit it was measured
    in, the concern it answers and the split it was measured on. (Not the task's metric
    *definition*, ``schema.tasks.Metric`` — this is a measurement.)
    """

    value: Any
    unit: Optional[Text] = None
    concern: Optional[Text] = None
    split: Optional[Text] = None


class ResultEnvelope(Document):
    """A step result's fixed top level: ``metrics`` what targets are judged on, ``artifacts`` the
    value each slot the step gives reads (keyed by slot name, the slot's kind the slot kind
    table's), ``report`` the human-readable artifact, ``stop`` a gear's own stop and ``payload``
    the operation-specific rest.
    """

    metrics: dict[str, Metric] = {}
    artifacts: dict[str, Any] = {}
    report: Any = None
    stop: Any = None
    payload: dict[str, Any] = {}


def envelope_of(output) -> ResultEnvelope:
    """The envelope of a stored step output (``StepOutput`` or a plain result mapping):
    ``result["metrics"]`` becomes the metrics (a bare value maps to ``{value: v}``), every
    top-level field naming a declared slot becomes an artifact, ``report``/``stop`` keep their
    fields, and the rest is the payload.
    """
    result = output.result if hasattr(output, "result") else output
    kinds = slot_kinds()
    return ResultEnvelope(
        metrics={
            name: (
                entry
                if isinstance(entry, Mapping) and "value" in entry
                else {"value": entry}
            )
            for name, entry in (result.get("metrics") or {}).items()
        },
        artifacts={name: value for name, value in result.items() if name in kinds},
        report=result.get("report"),
        stop=result.get("stop"),
        payload={
            name: value for name, value in result.items()
            if name not in kinds and name not in _RESULT_FIELDS
        },
    )
