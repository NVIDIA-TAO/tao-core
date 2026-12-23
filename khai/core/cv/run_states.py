# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run states, stop reasons and events exchanged by the runner and its readers."""

from khai.core.cv.names import Name


# ---- runs --------------------------------------------------------------------------------------------------
class RunState(Name):
    """The runner engine's run status (``run.json``)."""

    READY = "ready"
    RUNNING = "running"
    PAUSED = "paused"
    AWAITING_REVIEW = "awaiting_review"
    NEEDS_RECOVERY = "needs_recovery"
    SUCCEEDED = "succeeded"  # every step ran
    STOPPED = "stopped"  # a stop condition ended the run early (still a success)
    CANCELLED = "cancelled"
    FAILED = "failed"  # the runner process failed outside a step


TERMINAL_STATES = frozenset({RunState.SUCCEEDED, RunState.STOPPED, RunState.CANCELLED})


class StepState(Name):
    """A step's status in the runner engine's ``run.json``."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    UNCERTAIN = "uncertain"  # it may have run: a retry needs an explicit decision
    AWAITING_REVIEW = "awaiting_review"
    CANCELLED = "cancelled"
    SKIPPED = "skipped"  # a stop ended the rounds before it


# A receipt may settle these
INTERRUPTED_STEP_STATES = frozenset({StepState.RUNNING, StepState.FAILED, StepState.UNCERTAIN})


class RunResultStatus(Name):
    """How a finished run ended (``RunResult.status``)."""

    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class KpiStatus(Name):
    """Whether a run met its KPI (``RunResult.kpi_status``)."""

    MET = "met"
    UNMET = "unmet"
    NOT_EVALUATED = "not_evaluated"


class StopReason(Name):
    """Why a run stopped: the runner's scientific stops, then the resource and user stops."""

    TARGET_MET = "target_met"
    MAX_ROUNDS = "max_rounds"
    NO_GAIN = "no_gain"
    NO_DATA_LEFT = "no_data_left"
    NEEDS_REVIEW = "needs_review"  # a person must look: an unanswered decision, a gear's own review stop
    BUDGET = "budget"
    WALL_CLOCK = "wall_clock"
    FAILURES = "failures"
    USER = "user"


class StopCause(Name):
    """The engine's own detailed stop causes (kept as ``stop_cause`` for diagnosis). A gear's step
    may stop a run with a cause of its own (``stop_if`` ``cause``, free text): the gear declares
    its contract reason in ``gear.yaml`` ``stops``.
    """

    KPI_TARGET_REACHED = "kpi_target_reached"
    GRAPH_COMPLETED = "graph_completed"  # every allowed round ran
    NO_IMPROVEMENT = "no_improvement"  # the round's candidate was not better (KPI & Config checker)
    ANNOTATED_POOL_EXHAUSTED = "annotated_pool_exhausted"
    BUDGET_EXHAUSTED = "budget_exhausted"
    WALL_CLOCK_EXHAUSTED = "wall_time_budget_exhausted"
    DECISION_UNANSWERED = "decision_unanswered"  # no answer before a parked decision's deadline
    CANCEL_REQUESTED = "cancel_requested"


STOP_REASON = {
    StopCause.KPI_TARGET_REACHED: StopReason.TARGET_MET,
    StopCause.GRAPH_COMPLETED: StopReason.MAX_ROUNDS,
    StopCause.NO_IMPROVEMENT: StopReason.NO_GAIN,
    StopCause.ANNOTATED_POOL_EXHAUSTED: StopReason.NO_DATA_LEFT,
    StopCause.BUDGET_EXHAUSTED: StopReason.BUDGET,
    StopCause.WALL_CLOCK_EXHAUSTED: StopReason.WALL_CLOCK,
    StopCause.DECISION_UNANSWERED: StopReason.NEEDS_REVIEW,
    StopCause.CANCEL_REQUESTED: StopReason.USER,
}


def stop_reason(cause: StopCause | str) -> str:
    """The contract stop reason for an engine cause ("" for none and for a cause that is not the
    engine's own: a gear's, whose reason its ``gear.yaml`` ``stops`` declares).
    """
    try:
        return STOP_REASON[StopCause(cause)].value
    except ValueError:
        return ""


class EngineEvent(Name):
    """Event names the runner engine records in ``run.json``."""

    STEP_STARTED = "step_started"
    STEP_COMPLETED = "step_completed"
    STEP_FAILED = "step_failed"
    RECEIPT_RECOVERED = "receipt_recovered"
    RECOVERY_REQUIRED = "recovery_required"
    RETRY_REQUESTED = "retry_requested"
    REVIEW_REQUESTED = "review_requested"
    REVIEW_SUBMITTED = "review_submitted"
    BUDGET_STARTED = "budget_started"
    BUDGET_EXHAUSTED = "budget_exhausted"
    PAUSED = "paused"
    CANCELLED = "cancelled"
    STOPPED = "stopped"
    GRAPH_COMPLETED = "graph_completed"
    STEP_SKIPPED = "step_skipped"
    ROUND_FAILED = "round_failed"


class EventType(Name):
    """``events.jsonl`` RunEvent types (the payload each carries is
    ``khai.core.cv.schema.events.EVENT_PAYLOADS``).
    """

    RUN_CREATED = "RunCreated"
    RUN_STARTED = "RunStarted"
    ROUND_STARTED = "RoundStarted"
    STEP_BUILT = "StepBuilt"
    STEP_REUSED = "StepReused"
    STEP_STARTED = "StepStarted"
    STEP_PROGRESS = "StepProgress"
    STEP_COMPLETED = "StepCompleted"
    STEP_FAILED = "StepFailed"
    STEP_RECOVERED = "StepRecovered"
    RECOVERY_REQUIRED = "RecoveryRequired"
    RETRY_REQUESTED = "RetryRequested"
    DECISION_REQUESTED = "DecisionRequested"
    DECISION_COMMITTED = "DecisionCommitted"
    BUDGET_STARTED = "BudgetStarted"
    BUDGET_EXHAUSTED = "BudgetExhausted"
    PAUSED = "Paused"
    RESUMED = "Resumed"
    STOP_REQUESTED = "StopRequested"
    CANCELLED = "Cancelled"
    STOPPED = "Stopped"
    PROGRESS_DIGEST = "ProgressDigest"
    RUN_FINISHED = "RunFinished"
    STEP_SKIPPED = "StepSkipped"
    ROUND_FAILED = "RoundFailed"


EVENT_TYPE = {
    EngineEvent.STEP_STARTED: EventType.STEP_STARTED,
    EngineEvent.STEP_COMPLETED: EventType.STEP_COMPLETED,
    EngineEvent.STEP_FAILED: EventType.STEP_FAILED,
    EngineEvent.RECEIPT_RECOVERED: EventType.STEP_RECOVERED,
    EngineEvent.RECOVERY_REQUIRED: EventType.RECOVERY_REQUIRED,
    EngineEvent.RETRY_REQUESTED: EventType.RETRY_REQUESTED,
    EngineEvent.REVIEW_REQUESTED: EventType.DECISION_REQUESTED,
    EngineEvent.REVIEW_SUBMITTED: EventType.DECISION_COMMITTED,
    EngineEvent.BUDGET_STARTED: EventType.BUDGET_STARTED,
    EngineEvent.BUDGET_EXHAUSTED: EventType.BUDGET_EXHAUSTED,
    EngineEvent.PAUSED: EventType.PAUSED,
    EngineEvent.CANCELLED: EventType.CANCELLED,
    EngineEvent.STOPPED: EventType.STOPPED,
    EngineEvent.GRAPH_COMPLETED: EventType.RUN_FINISHED,
    EngineEvent.STEP_SKIPPED: EventType.STEP_SKIPPED,
    EngineEvent.ROUND_FAILED: EventType.ROUND_FAILED,
}
_ENGINE_EVENT = {value.value: key.value for key, value in EVENT_TYPE.items()}


def event_type(engine_event: EngineEvent | str) -> str:
    """The contract type of an engine event (unknown names pass through unchanged)."""
    try:
        return EVENT_TYPE[EngineEvent(engine_event)].value
    except ValueError:
        return engine_event


def engine_event(event: EventType | str) -> str:
    """The engine name of a contract event type (unknown names pass through unchanged)."""
    return _ENGINE_EVENT.get(str(event), str(event))


class FinalCheckpoint(Name):
    """The two checkpoints the sealed final benchmark scores."""

    BASELINE = "baseline"
    WINNER = "winner"
