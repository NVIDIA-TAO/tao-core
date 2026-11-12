# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run events: the lines of ``events.jsonl`` in the run workspace (``khai.cv.run-event.v1``).

The host runner appends them (``khai.harness.cv.runner``); readers page through them by ``seq``. Delivery is
at-least-once: consumers deduplicate by ``(run_id, seq)``. ``usage`` carries the run's resource counters
(``wall_s``, ``failures``, ...); it never needs CV metrics. Types: ``vocab.EventType``.
"""

from typing import Literal, Optional

from pydantic import Field

from khai.core.cv.schema.common import Object, OpenDocument, Text
from khai.core.cv.vocab import EventType

# What each event's payload carries (for readers; payloads stay open so producers can add fields).
ENGINE_ROW_FIELDS = frozenset({"event", "sequence", "time"})  # what the engine adds to an event's payload row

EVENT_PAYLOADS = {
    EventType.RUN_CREATED: "graph_digest, workflow, revision",
    EventType.RUN_STARTED: "revision, workflow, pins",
    EventType.ROUND_STARTED: "round",
    EventType.STEP_BUILT: "step, round, component (the step a round decided to run)",
    EventType.STEP_REUSED: "step, op_key (an identical committed operation is reused instead of rerun)",
    EventType.STEP_STARTED: "step, attempt, op",
    EventType.STEP_PROGRESS: "step, epoch, epochs, loss, ... (streamed training / evaluation progress)",
    EventType.STEP_COMPLETED: "step, metrics?, artifacts?, usage",
    EventType.STEP_FAILED: "step, error",
    EventType.STEP_RECOVERED: "step (receipt found after a crash)",
    EventType.RECOVERY_REQUIRED: "step (uncertain: explicit retry needed)",
    EventType.RETRY_REQUESTED: "step, attempt",
    EventType.DECISION_REQUESTED: "step, decision (the saved decision point)",
    EventType.DECISION_COMMITTED: "step, decision_id, answer, answered_by",
    EventType.BUDGET_STARTED: "deadline",
    EventType.BUDGET_EXHAUSTED: "step, message",
    EventType.PAUSED: "",
    EventType.RESUMED: "",
    EventType.STOP_REQUESTED: "command_id, reason",
    EventType.CANCELLED: "reason",
    EventType.STOPPED: "step, reason (a scientific stop: target met, pool exhausted, ...)",
    EventType.PROGRESS_DIGEST: "phase (plan | execute | evaluate | improve), round, best,"
    " budget_used, budget_left",
    EventType.RUN_FINISHED: "status, kpi_status, stop_reason",
    EventType.STEP_SKIPPED: "step (a stop ended the rounds before it; the final steps still run)",
    EventType.ROUND_FAILED: "round, step, error (a tolerated failed round; round_failures bounds them)",
}


class RunEvent(OpenDocument):
    """One line of ``events.jsonl``: a run's event of one ``type``, numbered by ``seq``. ``payload``: what
    that type carries (``EVENT_PAYLOADS``); ``time``: ``timestamp`` in epoch seconds; ``usage``: the run's
    resource counters so far.
    """

    schema_version: Literal[1]
    event_id: Text
    run_id: Text
    seq: int = Field(ge=1)
    timestamp: Text
    time: Optional[float] = None
    type: EventType
    payload: Object
    usage: Optional[Object] = None
    trace_id: Optional[str] = None
