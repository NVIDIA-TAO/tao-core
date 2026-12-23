# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ChatService: run persisted chat turns, committing to the store before and after the model call.

It is the turn runner of the gateway (Intake and the CV agent it hands work to). The plan runtime's
threads delegate agent execution and durable progress to this service's event loop
(``runtime/host.py``). Original history and derived summaries are committed separately.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from datetime import datetime
from typing import Any

from khai.core.errors import (
    ConflictError,
    ValidationError,
)
from khai.core.interfaces.runtime import RuntimeStore
from khai.core.telemetry import TelemetryRecorder
from khai.harness.agents.intake import IntakeAgent

_LOGGER = logging.getLogger(__name__)


from khai.harness.runtime.engine_agents import _AgentRuns  # noqa: E402
from khai.harness.runtime.engine_records import _Records  # noqa: E402
from khai.harness.runtime.engine_turns import _Turns  # noqa: E402
from khai.harness.runtime.engine_types import (  # noqa: E402,F401  (kept importable here)
    _END,
    AGENT_STATE_VERSION,
    AGENT_TASK_NAMES,
    API_VERSION,
    CHAT_STATE_VERSION,
    MAX_USER_TEXT_CHARS,
    ChatEvent,
    TurnHandle,
    TurnOutcome,
    _agent_state,
    _as_agent_reads,
    _Channel,
    _Outcome,
    _report_plan_id,
    _utc_now,
)
from khai.harness.sessions.lifecycle import SessionLifecycle  # noqa: E402


class ChatService(_AgentRuns, _Turns, _Records):
    """Persist and answer chat turns for one configured scope.

    Per turn it commits the user message with an AWAITING_MODEL invocation checkpoint,
    then checkpoints original model/tool history before each effect and any accepted
    summary before it is used. The reply, public event and completed invocation commit together.
    An unresolved tool call remains waiting, including when an error is reported publicly.
    Each CV agent has its own checkpointed invocation, a child of the turn, with a task assignment
    and a terminal result exchange only when its pending work is resolved;
    the plan joins the session's plan ids. A model failure is recorded as an error reply so the
    transcript stays consistent. When a turn created a plan (Intake approved a proposal, or a CV
    run created one) or Intake posted a plan command, ``on_plans_changed`` is called (it wakes the
    plan scheduler); a plan Intake created joins the session's plan ids and is recorded on the
    turn's invocation (``created_plan_id``).
    ``store_agent_run`` stores a run made outside any turn (the plan supervisor's, in the plan
    executor) in the session but not in its transcript.
    Turns in one session are serialized per process; a second concurrent turn is refused. Storing
    a run outside a turn takes the session's lock only to commit, after the running turn.
    A process crash during the model call leaves the user message and an AWAITING_MODEL
    invocation without a reply; nothing retries it automatically.
    """

    def __init__(
        self,
        sessions: SessionLifecycle,
        runtime: RuntimeStore,
        agent: IntakeAgent,
        clock: Callable[[], datetime] = _utc_now,
        on_plans_changed: Callable[[], None] | None = None,
        telemetry: TelemetryRecorder | None = None,
        proposal_pending: Callable[[str], Awaitable[bool]] | None = None,
    ) -> None:
        self._telemetry = telemetry
        self._proposal_pending = proposal_pending
        self._sessions = sessions
        self._runtime = runtime
        self._current_agent = agent
        self._turn_agent = ContextVar("khai_intake_agent", default=None)
        self._clock = clock
        self._on_plans_changed = on_plans_changed
        self._turns: set[str] = set()  # sessions with a turn running (a second turn is refused)
        self._locks: dict[str, asyncio.Lock] = {}  # per session: held by a turn or a CV commit
        self._tasks: set[asyncio.Task[TurnOutcome]] = set()
        self._supervising: set[tuple[str, str]] = set()
        self._supervisor_tasks: set[asyncio.Task[Any]] = set()

    @property
    def _agent(self):
        # A configuration change may swap the agent; a turn keeps the one it started with.
        return self._turn_agent.get() or self._current_agent

    def use_agent(self, agent, on_plans_changed):
        self._current_agent = agent
        self._on_plans_changed = on_plans_changed

    async def start_turn(self, session_id: str, text: str) -> TurnHandle:
        """Validate the request, then run the turn in a task that outlives the caller.

        Raises before any persistence for an unknown session, empty or oversized text, or a
        turn already running in the session.
        """
        if not text.strip():
            raise ValidationError("empty_request", "A message needs text")
        if len(text) > MAX_USER_TEXT_CHARS:
            raise ValidationError(
                "message_too_long", f"Messages are limited to {MAX_USER_TEXT_CHARS} characters"
            )
        await self._begin_turn(session_id)
        try:
            session = await self._sessions.restore(session_id)
        except BaseException:
            self._end_turn(session_id)
            raise
        channel = _Channel()
        token = self._turn_agent.set(self._current_agent)
        try:
            task = asyncio.create_task(self._run(session, text, channel))
        finally:
            self._turn_agent.reset(token)
        self._tasks.add(task)
        task.add_done_callback(lambda finished: self._finished(finished, session_id, channel))
        return TurnHandle(task, channel)

    async def post_notice(self, session_id: str, text: str, plan_id: str, request_id: str) -> None:
        """Append ``text`` to the session's transcript as a notice about ``plan_id``, with no
        model call (the plan runtime's direct notices: ``harness/planning/manager.py``).
        ``request_id`` deduplicates a retried delivery of the same notice. Raises before any
        persistence for an unknown session, empty or oversized text, or a turn running in the
        session — the caller retries later.
        """
        if not text.strip():
            raise ValidationError("empty_request", "A message needs text")
        if len(text) > MAX_USER_TEXT_CHARS:
            raise ValidationError(
                "message_too_long", f"Messages are limited to {MAX_USER_TEXT_CHARS} characters"
            )
        lock = self._session_lock(session_id)
        if session_id in self._turns or lock.locked():
            raise ConflictError("turn_in_progress", "A reply is still being produced for this session")
        async with lock:
            await self._sessions.append_notice(session_id, text, plan_id, request_id)

    def _session_lock(self, session_id: str) -> asyncio.Lock:
        return self._locks.setdefault(session_id, asyncio.Lock())

    async def _begin_turn(self, session_id: str) -> None:
        """Refuse a second turn in the session; otherwise take the session's lock, waiting only for
        a CV run's commit that holds it."""
        if session_id in self._turns:
            raise ConflictError("turn_in_progress", "A reply is still being produced for this session")
        self._turns.add(session_id)
        try:
            await self._session_lock(session_id).acquire()
        except BaseException:
            self._turns.discard(session_id)
            raise

    def _end_turn(self, session_id: str) -> None:
        self._turns.discard(session_id)
        self._session_lock(session_id).release()

    async def close(self) -> None:
        """Cancel turns still running at shutdown and wait for them to stop."""
        tasks = list((self._tasks | self._supervisor_tasks) - {asyncio.current_task()})
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def _finished(self, task: "asyncio.Task[TurnOutcome]", session_id: str, channel: _Channel) -> None:
        """Release the session, then close the stream. This runs exactly once per turn, even if the
        task never started (cancelled early), so a finished turn can never release a later turn's lock,
        and a listener sees the stream end only after the session is free again."""
        self._tasks.discard(task)
        self._end_turn(session_id)
        if not channel.complete:
            channel.put(self._failure_event(session_id, "", "internal_error", "The turn was cancelled"))
            channel.put(self._done_event(session_id, "", "failed"))
        channel.end()
        if not task.cancelled() and task.exception() is not None:
            _LOGGER.error("chat turn failed unexpectedly", exc_info=task.exception())
