# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ChatService: run persisted chat turns, committing to the store before and after the model call.

It is the turn runner of the gateway (Intake and the CV agent it hands work to). The plan runtime's
threads delegate agent execution and durable progress to this service's event loop
(``runtime/host.py``). Original history and derived summaries are committed separately.
"""

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.events import EventAudience, HarnessEvent, HarnessEventKind
from khai.core.contracts.exchanges import AgentExchange, AgentResult, AgentTask
from khai.core.contracts.invocations import (
    AgentCheckpoint,
    AgentPhase,
    CompletionRef,
    InvocationState,
    UserTurnContext,
)
from khai.core.contracts.llm import FinishReason, LLMTurn, Message, Role, pending_tool_calls
from khai.core.contracts.requests import UserRequest
from khai.core.contracts.runtime import Publication, RuntimeCommit, RuntimeReceipt
from khai.core.contracts.scope import ExchangeKey, InvocationKey, SessionKey
from khai.core.contracts.sessions import ConversationMessage, SessionState
from khai.core.contracts.tools import ToolResult
from khai.core.errors import (
    ConflictError,
    ErrorCategory,
    ErrorInfo,
    KhaiError,
    NotFoundError,
    ProviderError,
    ValidationError,
)
from khai.core.interfaces.runtime import RuntimeStore
from khai.core.telemetry import TelemetryRecorder, observe, tracer_of
from khai.core.tracing import create_child_task
from khai.harness.agents.cv_agent import CV_TASK_NAME
from khai.harness.agents.intake import CHAT_TASK_NAME, IntakeAgent
from khai.harness.agents.plan_supervisor import SUPERVISE_TASK_NAME
from khai.harness.agents.task_agent import AgentRun, empty_reply
from khai.harness.context.builder import next_window
from khai.harness.context.checkpoints import LoopCheckpoint
from khai.harness.context.summaries import ContextSummary, SummaryKind
from khai.harness.logs import bind, elapsed_ms, log_event
from khai.harness.masking import mask_secrets
from khai.harness.planning.manager import without_raw_error
from khai.harness.planning.ports import PlanAgent
from khai.harness.sessions.lifecycle import SessionLifecycle, require_gateway_message
from khai.harness.tools.loop import ToolLoopResult
from khai.harness.tools.registry import ToolContext

API_VERSION = 1  # wire version of the chat events and replies
CHAT_STATE_VERSION = 2  # layout of AgentCheckpoint.state written by this service (2: history_window, context)
AGENT_STATE_VERSION = 2  # layout of a CV agent or plan supervisor invocation's AgentCheckpoint.state
AGENT_TASK_NAMES = (CV_TASK_NAME, SUPERVISE_TASK_NAME)
MAX_USER_TEXT_CHARS = 32_000
_LOGGER = logging.getLogger(__name__)
_END = object()


@dataclass(frozen=True, kw_only=True)
class ChatEvent:
    """One server-sent event: ``accepted``, a ``tool`` for each tool call the gateway agent makes (its
    ``tool`` name and a ``summary`` snippet of its arguments), then ``message`` or ``error``, then
    ``done``; a stream that asks for them also gets a ``keepalive`` for each silent interval."""

    name: str
    data: dict[str, Any]


@dataclass(frozen=True, kw_only=True)
class TurnOutcome:
    """Final result of a turn; exactly one of reply and error is set."""

    reply: dict[str, Any] | None = None
    error: KhaiError | None = None


@dataclass(frozen=True, kw_only=True)
class _Outcome:
    """What a turn produced after its user message was committed."""

    gateway: AgentRef
    answer: ToolLoopResult | None
    failure: KhaiError | None
    agent_runs: tuple[AgentRun, ...] = ()
    window: int = 0
    progress: LoopCheckpoint | None = None
    created_plan_id: str | None = None  # the plan the gateway agent created (an approved proposal)
    reply_notices: tuple[str, ...] = ()


class _Channel:
    """Ordered events for one turn. ``end`` is idempotent, so any code path may close the stream."""

    def __init__(self) -> None:
        self._queue: asyncio.Queue[Any] = asyncio.Queue()
        self.ended = False
        self.complete = False  # the turn emitted all of its own events (success or failure)

    def put(self, event: ChatEvent) -> None:
        if not self.ended:
            self._queue.put_nowait(event)

    def end(self) -> None:
        if not self.ended:
            self.ended = True
            self._queue.put_nowait(_END)

    async def get(self) -> Any:
        return await self._queue.get()


class TurnHandle:
    """Follow one running turn. The turn finishes and persists even if nobody is listening."""

    def __init__(self, task: "asyncio.Task[TurnOutcome]", channel: _Channel) -> None:
        self._task = task
        self._channel = channel

    async def events(self, keepalive_seconds: float | None = None) -> AsyncIterator[ChatEvent]:
        """Yield events in order until the turn ends; with ``keepalive_seconds``, a ``keepalive`` event
        marks each interval that long without one, so a long turn does not look like a dead stream."""
        while True:
            if keepalive_seconds is None:
                item = await self._channel.get()
            else:
                try:
                    item = await asyncio.wait_for(self._channel.get(), keepalive_seconds)
                except TimeoutError:
                    yield ChatEvent(name="keepalive", data={})
                    continue
            if item is _END:
                return
            yield item

    async def result(self) -> dict[str, Any]:
        """Wait for the turn and return its reply view, or raise the turn's failure."""
        outcome = await asyncio.shield(self._task)
        if outcome.error is not None:
            raise outcome.error
        assert outcome.reply is not None
        return outcome.reply


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _as_agent_reads(message: ConversationMessage) -> ConversationMessage:
    """A transcript message as the gateway agent reads it in a later turn: an automatic message without
    its raw error (``without_raw_error``), which only the user and the turn it started see; the stored
    transcript keeps it."""
    content = mask_secrets(without_raw_error(message.content))
    return message if content == message.content else replace(message, content=content)


def _report_plan_id(state: InvocationState) -> str | None:
    """The plan an agent invocation's report is about; a version 1 CV checkpoint has no plan_id,
    so its task's plan is the report's plan."""
    return state.checkpoint.state.get("plan_id", state.task.input.get("plan_id"))


def _agent_state(run: AgentRun) -> dict[str, Any]:
    """A CV agent or plan supervisor invocation's checkpoint state."""
    return {
        **(run.checkpoint.to_state() if run.checkpoint is not None else {}),
        "agent_state_version": AGENT_STATE_VERSION,
        "config_fingerprint": run.fingerprint,
        "plan_id": run.plan_id,
        "report": run.report,
    }


class ChatService:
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
    ) -> None:
        self._telemetry = telemetry
        self._sessions = sessions
        self._runtime = runtime
        from contextvars import ContextVar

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
        text = mask_secrets(text)
        await self._begin_turn(session_id)
        try:
            session = await self._sessions.restore(session_id)
        except BaseException:
            self._end_turn(session_id)
            raise
        channel = _Channel()
        token = self._turn_agent.set(self._current_agent)
        try:
            task = create_child_task(tracer_of(self._telemetry), self._run(session, text, channel))
        finally:
            self._turn_agent.reset(token)
        self._tasks.add(task)
        task.add_done_callback(lambda finished: self._finished(finished, session_id, channel))
        return TurnHandle(task, channel)

    async def store_agent_run(self, session_id: str, run: AgentRun) -> None:
        """Store an agent run made outside any turn (the plan supervisor's) in the session.

        The run is a completed invocation of its agent, a child of the Intake invocation that
        handed the plan over, with its task and result exchanges; it is not in the transcript.
        It takes the session's lock only to commit, after any running turn. Raises
        ``plan_origin_not_found`` when no turn or CV run in the session created the plan.
        """
        async with self._session_lock(session_id):
            current = await self._sessions.restore(session_id)
            origin = await self._plan_origin(current, run.task.plan_id or run.plan_id)
            updated, states, exchanges = await self._with_agent_runs(current, origin, (run,))
            await self._commit(
                RuntimeCommit(
                    commit_id=f"{uuid.uuid4().hex}:agent",
                    session=updated,
                    invocations=states,
                    exchanges=exchanges,
                )
            )

    async def supervise_agent(
        self,
        session_id: str,
        agent: PlanAgent,
        plan_id: str,
        command: Mapping[str, Any] | None,
        earlier_reports: Sequence[str],
    ) -> AgentRun:
        """Execute an external plan-agent invocation with durable original checkpoints.

        Called on the chat event loop. Per-checkpoint commits take the session lock;
        model/tool execution does not hold it. An unfinished prior invocation for
        this plan is never automatically retried after interruption: it is closed as
        interrupted (``_closed_interrupted``) and this run starts afresh from the plan's
        state. Before that, the tool calls it left pending (its gateway stopped while they
        ran) are reconciled by ``agent.reconcile`` (each khai-cv write runs again with its own
        idempotency key, so one that happened returns its first response and is not repeated),
        and their results join its history. When the agent cannot reconcile one, the run is left
        as it is and this one is refused (``agent_reconciliation_required``).
        """
        identity = (session_id, plan_id)
        if identity in self._supervising:
            raise ConflictError("agent_invocation_busy", "The plan agent is already running")
        self._supervising.add(identity)
        current_task = asyncio.current_task()
        if current_task is not None:
            self._supervisor_tasks.add(current_task)
        try:
            async with self._session_lock(session_id):
                session = await self._sessions.restore(session_id)
                for key in reversed(session.invocations):
                    state = await self._sessions.stores.invocations.load(key)
                    if (
                        state is not None
                        and state.task.name == SUPERVISE_TASK_NAME
                        and _report_plan_id(state) == plan_id
                        and not state.is_terminal
                    ):
                        results = await self._reconciled(agent, session_id, session, state)
                        if results is None:
                            raise ConflictError(
                                "agent_reconciliation_required",
                                "The interrupted plan agent needs reconciliation before another attempt",
                            )
                        await self._commit(self._closed_interrupted(session, state, results))
                        log_event(
                            _LOGGER,
                            "agent.interrupted_closed",
                            session_id=session_id,
                            plan_id=plan_id,
                            invocation_id=state.key.invocation_id,
                            phase=state.checkpoint.phase.value,
                            reconciled_calls=len(results),
                        )
                        session = await self._sessions.restore(session_id)
                origin = await self._plan_origin(session, plan_id)

            async def checkpoint(snapshot: LoopCheckpoint) -> None:
                async with self._session_lock(session_id):
                    await self._persist_checkpoint(snapshot, session.key, origin.key)

            context = ToolContext(
                owner=session_id,
                session=session.key,
                parent_invocation_id=origin.key.invocation_id,
                checkpoint=checkpoint,
            )
            usage_scope = (
                self._telemetry.without_model_usage() if self._telemetry is not None else nullcontext()
            )
            with usage_scope:
                run = await agent.supervise(session_id, plan_id, command, earlier_reports, context=context)
                await self.store_agent_run(session_id, run)
                return run
        finally:
            self._supervising.discard(identity)
            if current_task is not None:
                self._supervisor_tasks.discard(current_task)

    @staticmethod
    async def _reconciled(
        agent: PlanAgent, session_id: str, session: SessionState, state: InvocationState
    ) -> tuple[ToolResult, ...] | None:
        """The results of the tool calls the interrupted invocation ``state`` left pending, from
        ``agent.reconcile`` (none when it left none); None when the agent cannot reconcile them."""
        calls = state.checkpoint.pending_calls
        if not calls:
            return ()
        reconcile = getattr(agent, "reconcile", None)
        if reconcile is None:
            return None
        context = ToolContext(
            owner=session_id,
            session=session.key,
            invocation_id=state.key.invocation_id,
            parent_invocation_id=None if state.parent is None else state.parent.invocation_id,
        )
        return await reconcile(calls, context)

    def _closed_interrupted(
        self, session: SessionState, state: InvocationState, results: Sequence[ToolResult] = ()
    ) -> RuntimeCommit:
        """``state``, an interrupted invocation, ended with an ``agent_interrupted`` error as its
        outcome: its history is kept, followed by ``results``, the reconciled results of the calls it
        left pending; nothing it did is repeated."""
        outcome = ExchangeKey(session=state.key.session, exchange_id=f"{state.key.invocation_id}:outcome")
        error = ErrorInfo(
            code="agent_interrupted",
            message="The run stopped (its gateway stopped) before it finished; a new run took over",
            category=ErrorCategory.CANCELLED,
        )
        closed = replace(
            state,
            messages=(*state.messages, *(Message.from_tool_result(result) for result in results)),
            checkpoint=replace(
                state.checkpoint,
                phase=AgentPhase.COMPLETED,
                pending_calls=(),
                state={**state.checkpoint.state, "failure": error.to_dict()},
            ),
            completion=CompletionRef(exchange=outcome),
        )
        answer = AgentExchange(
            key=outcome,
            sender=state.key,
            recipient=state.parent,
            reply_to=ExchangeKey(session=state.key.session, exchange_id=f"{state.key.invocation_id}:task"),
            request_id=state.request_id,
            task_id=state.task_id,
            time=self._timestamp(),
            error=error,
        )
        return RuntimeCommit(
            commit_id=f"{state.key.invocation_id}:interrupted",
            session=session,
            invocations=(closed,),
            exchanges=(answer,),
        )

    async def _persist_checkpoint(
        self, snapshot: LoopCheckpoint, session_key: SessionKey, root_key: InvocationKey
    ) -> None:
        """Commit original model/tool history before any subsequent external effect.

        The caller owns the session lock. Incoming invocation identities are local
        runtime context, never model-supplied arguments; verify the scope and chain.
        """
        if snapshot.session != session_key:
            raise ValidationError("checkpoint_scope_mismatch", "Checkpoint belongs to another session")
        session = await self._sessions.restore(session_key.session_id)
        key = InvocationKey(session=session_key, invocation_id=snapshot.invocation_id)
        stored = await self._sessions.stores.invocations.load(key)
        parent_key = (
            None
            if snapshot.parent_invocation_id is None
            else InvocationKey(session=session_key, invocation_id=snapshot.parent_invocation_id)
        )
        if key == root_key:
            if parent_key is not None or stored is None:
                raise ValidationError(
                    "invalid_checkpoint_parent", "Gateway checkpoint needs its accepted invocation"
                )
        elif parent_key != root_key:
            raise ValidationError(
                "invalid_checkpoint_parent", "Child checkpoint needs its owning invocation"
            )
        parent = None
        if parent_key is not None:
            parent = await self._sessions.stores.invocations.load(parent_key)
            if parent is None or parent.key not in session.invocations:
                raise ValidationError("invalid_checkpoint_parent", "Checkpoint parent is not registered")
        task = AgentTask(name=snapshot.definition.task_name, input=dict(snapshot.task))
        text = (
            str(snapshot.task["text"])
            if snapshot.definition.gateway
            else json.dumps(task.to_dict()["input"])
        )
        messages = (Message(role=Role.USER, content=text), *snapshot.exchange)
        pending = pending_tool_calls(messages)
        checkpoint = AgentCheckpoint(
            active_agent=snapshot.definition.ref,
            phase=AgentPhase.AWAITING_TOOLS if pending else snapshot.phase,
            pending_calls=pending,
            state={
                **({} if stored is None else dict(stored.checkpoint.state)),
                **snapshot.to_state(),
            },
        )
        exchanges = ()
        if stored is None:
            assert parent is not None
            stored = InvocationState(
                key=key,
                request_id=parent.request_id,
                task_id=parent.task_id,
                task=task,
                model=snapshot.definition.model,
                checkpoint=checkpoint,
                messages=messages,
                parent=parent.key,
            )
            session = replace(session, invocations=(*session.invocations, key))
            exchanges = (self._assignment(parent, stored),)
        else:
            if (
                stored.task != task
                or stored.model != snapshot.definition.model
                or stored.agent != snapshot.definition.ref
                or stored.parent != parent_key
                or stored.is_terminal
            ):
                raise ValidationError(
                    "checkpoint_binding_changed", "Checkpoint cannot change its invocation binding"
                )
            prefix = stored.messages
            if len(messages) < len(prefix) or messages[: len(prefix)] != prefix:
                raise ValidationError(
                    "checkpoint_history_changed", "Original invocation history is append-only"
                )
            stored = replace(stored, messages=messages, checkpoint=checkpoint)
        if key == root_key and snapshot.definition.compaction is not None:
            fingerprint = snapshot.definition_fingerprint
            invocation_id = key.invocation_id if snapshot.history_summary is not None else None
            refs = session.history_summary_refs
            if fingerprint not in refs or refs[fingerprint] != invocation_id:
                session = replace(session, history_summary_refs={**refs, fingerprint: invocation_id})
        await self._commit(
            RuntimeCommit(
                commit_id=f"{snapshot.invocation_id}:checkpoint:{uuid.uuid4().hex}",
                session=session,
                invocations=(stored,),
                exchanges=exchanges,
            )
        )

    def _assignment(self, parent: InvocationState, child: InvocationState) -> AgentExchange:
        """One stable task assignment per private child invocation."""
        return AgentExchange(
            key=ExchangeKey(session=child.key.session, exchange_id=f"{child.key.invocation_id}:task"),
            sender=parent.key,
            recipient=child.key,
            task=child.task,
            request_id=child.request_id,
            task_id=child.task_id,
            time=self._timestamp(),
        )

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

    async def _run(self, session: SessionState, text: str, queue: _Channel) -> TurnOutcome:
        """Run the turn, logged as ``turn.start`` and ``turn.end`` with the session's ids."""
        session_id = session.key.session_id
        request_id = uuid.uuid4().hex
        with (
            bind(session_id=session_id, request_id=request_id),
            observe(
                self._telemetry,
                "turn.completed",
                component="agent_runtime",
                category="harness",
                session_id=session_id,
                request_id=request_id,
            ) as observation,
        ):
            usage_scope = (
                self._telemetry.collect_model_usage() if self._telemetry is not None else nullcontext(None)
            )
            with usage_scope as usage:
                try:
                    log_event(_LOGGER, "turn.start")
                    started = time.monotonic()
                    outcome = await self._answer(session, text, request_id, queue)
                    error = outcome.error
                    observation.outcome = "failure" if error is not None else "success"
                    if error is not None:
                        observation.attributes["error_code"] = error.info.code
                    log_event(
                        _LOGGER,
                        "turn.end",
                        duration_ms=elapsed_ms(started),
                        ok=error is None,
                        error_code=error.info.code if error is not None else None,
                    )
                    return outcome
                finally:
                    if usage is not None:
                        measurements, complete = usage.finish()
                        observation.measurements.update(measurements)
                        observation.attributes["usage_complete"] = complete

    async def _answer(
        self, session: SessionState, text: str, request_id: str, queue: _Channel
    ) -> TurnOutcome:
        session_id = session.key.session_id
        try:
            outcome = await self._turn(session, text, request_id, queue)
        except KhaiError as error:
            outcome = TurnOutcome(error=error)
            queue.put(self._error_event(session_id, request_id, error, None))
            queue.put(self._done_event(session_id, request_id, "failed"))
        except BaseException:
            # Unexpected failure or cancellation: tell the listener, then let the task fail.
            unexpected = self._failure_event(
                session_id, request_id, "internal_error", "The turn failed unexpectedly"
            )
            queue.put(unexpected)
            queue.put(self._done_event(session_id, request_id, "failed"))
            raise
        else:
            queue.put(
                self._done_event(
                    session_id, request_id, "completed" if outcome.error is None else "failed"
                )
            )
        finally:
            queue.complete = True
        return outcome

    async def _turn(
        self, session: SessionState, text: str, request_id: str, queue: _Channel
    ) -> TurnOutcome:
        with tracer_of(self._telemetry).agent_scope(
            "khai chat turn", input={"text": text}, session_id=session.key.session_id, turn_id=request_id
        ) as status:
            outcome = await self._turn_body(session, text, request_id, queue)
            if outcome.error is not None:
                info = getattr(outcome.error, "info", None)
                status.fail(getattr(info, "code", None) or type(outcome.error).__name__)
            return outcome

    async def _turn_body(
        self, session: SessionState, text: str, request_id: str, queue: _Channel
    ) -> TurnOutcome:
        key = session.key
        gateway = self._sessions.binding.gateway
        task_id = uuid.uuid4().hex
        request = UserRequest(request_id=request_id, task_id=task_id, session=key, text=text)
        # The harness validates the submission and prepares the user's transcript entry.
        prepared = await self._sessions.prepare_accept(request)
        user_message = prepared.transcript[-1]
        history = tuple(_as_agent_reads(message) for message in prepared.transcript[:-1])
        invocation_key = InvocationKey(session=key, invocation_id=uuid.uuid4().hex)
        invocation = InvocationState(
            key=invocation_key,
            request_id=request_id,
            task_id=task_id,
            task=AgentTask(name=CHAT_TASK_NAME, input={"text": text}),
            model=self._agent.model,
            checkpoint=AgentCheckpoint(
                active_agent=gateway,
                phase=AgentPhase.AWAITING_MODEL,
                state={
                    "chat_state_version": CHAT_STATE_VERSION,
                    "config_fingerprint": self._agent.fingerprint,
                },
            ),
            messages=(Message(role=Role.USER, content=text),),
        )
        await self._commit(
            RuntimeCommit(
                commit_id=f"{request_id}:accept",
                session=replace(prepared, invocations=(*prepared.invocations, invocation_key)),
                invocations=(invocation,),
                requests=(request,),
            )
        )
        queue.put(
            ChatEvent(
                name="accepted",
                data={
                    "api_version": API_VERSION,
                    "session_id": key.session_id,
                    "request_id": request_id,
                    "message_id": user_message.message_id,
                },
            )
        )
        failure: KhaiError | None = None
        answer: ToolLoopResult | None = None

        async def checkpoint(snapshot: LoopCheckpoint) -> None:
            await self._persist_checkpoint(snapshot, key, invocation_key)

        context = ToolContext(
            owner=key.session_id,
            session=key,
            invocation_id=invocation_key.invocation_id,
            checkpoint=checkpoint,
            user_prompts=_user_prompts(prepared.transcript),
            on_tool=lambda tool, summary: queue.put(
                ChatEvent(
                    name="tool",
                    data={
                        "api_version": API_VERSION,
                        "session_id": key.session_id,
                        "request_id": request_id,
                        "tool": tool,
                        "summary": summary,
                    },
                )
            ),
        )
        window = await self._history_window(prepared)
        try:
            with bind(agent=gateway.name):
                summary = await self._history_summary(prepared, history)
                answer = await self._agent.reply(context, history, text, window, summary=summary)
            failure = self._unusable_reply(answer.turn, gateway.name, self._agent.model.max_output_tokens)
        except KhaiError as error:
            failure = error
        current = await self._sessions.restore(key.session_id)
        active = await self._sessions.stores.invocations.load(invocation_key)
        if active is None:
            raise NotFoundError("invocation_not_found", "The accepted invocation is missing")
        reply = await self._complete(
            current,
            active,
            request,
            _Outcome(
                gateway=gateway,
                answer=answer,
                failure=failure,
                agent_runs=tuple(context.agent_runs),
                window=window,
                progress=context.last_checkpoint,
                created_plan_id=context.created_plan_id,
                reply_notices=tuple(context.reply_notices.values()),
            ),
        )
        created = context.created_plan_id is not None or any(
            run.created_plan_id is not None and run.error is None for run in context.agent_runs
        )
        if self._on_plans_changed is not None and (created or context.posted_command):
            self._on_plans_changed()
        if failure is None:
            queue.put(ChatEvent(name="message", data={"api_version": API_VERSION, **reply}))
            return TurnOutcome(
                reply={
                    "api_version": API_VERSION,
                    "user_message": {"message_id": user_message.message_id, "content": text},
                    "reply": reply,
                }
            )
        queue.put(self._error_event(key.session_id, request_id, failure, reply))
        return TurnOutcome(error=failure)

    @staticmethod
    def _unusable_reply(turn: LLMTurn, agent: str = "agent", max_output_tokens: int = 0) -> KhaiError | None:
        if turn.tool_calls or turn.finish_reason is FinishReason.TOOL_USE:
            return ProviderError(
                "unexpected_tool_calls", "The model asked for tools, which this agent does not offer"
            )
        if not turn.text.strip():
            return empty_reply(agent, turn, max_output_tokens)
        return None

    async def _complete(
        self,
        session: SessionState,
        invocation: InvocationState,
        request: UserRequest,
        outcome: _Outcome,
    ) -> dict[str, Any]:
        """Commit the reply (or recorded failure), its public event, the completed invocation and
        the turn's CV agent runs."""
        gateway, answer, failure = outcome.gateway, outcome.answer, outcome.failure
        turn = answer.turn if answer is not None else None
        event_id = uuid.uuid4().hex
        if failure is None:
            assert turn is not None
            notices = [notice for notice in outcome.reply_notices if notice not in turn.text]
            text = "\n\n".join((*notices, turn.text))
            kind, error_info = HarnessEventKind.OUTPUT, None
        else:
            info = replace(failure.info, message=mask_secrets(failure.info.message))
            kind, text, error_info = (
                HarnessEventKind.ERROR,
                f"The model request failed: {info.message} ({info.code})",
                info,
            )
        text = mask_secrets(text)
        event = HarnessEvent(
            event_id=event_id,
            request_id=request.request_id,
            task_id=request.task_id,
            session=session.key,
            agent=gateway.name,
            sequence=session.next_event_sequence,
            time=self._timestamp(),
            kind=kind,
            payload={"text": text},
            error=error_info,
            invocation=invocation.key,
            audience=EventAudience.USER,
        )
        messages = self._private_history(invocation, answer)
        pending = pending_tool_calls(messages)
        state = {
            **dict(invocation.checkpoint.state),
            **(outcome.progress.to_state() if outcome.progress is not None else {}),
            **self._completion_state(turn, outcome.window, answer, outcome.created_plan_id),
        }
        if error_info is not None:
            state["failure"] = error_info.to_dict()
        completed = replace(
            invocation,
            messages=messages,
            checkpoint=AgentCheckpoint(
                active_agent=gateway,
                phase=AgentPhase.AWAITING_TOOLS if pending else AgentPhase.COMPLETED,
                pending_calls=pending,
                state=state,
            ),
            completion=None if pending else CompletionRef(event_id=event_id),
        )
        assistant_message = require_gateway_message(
            session, event, UserTurnContext(invocation=completed, request=request)
        )
        with_runs, run_states, run_exchanges = await self._with_agent_runs(
            session, completed, outcome.agent_runs
        )
        if outcome.created_plan_id is not None:
            plan_ids = tuple(dict.fromkeys((*with_runs.plan_ids, outcome.created_plan_id)))
            with_runs = replace(with_runs, plan_ids=plan_ids)
        await self._commit(
            RuntimeCommit(
                commit_id=f"{request.request_id}:complete",
                session=replace(
                    with_runs,
                    transcript=(*session.transcript, assistant_message),
                    next_event_sequence=event.sequence + 1,
                ),
                invocations=(completed, *run_states),
                exchanges=run_exchanges,
                publications=(Publication(event=event),),
            )
        )
        return {
            "session_id": session.key.session_id,
            "request_id": request.request_id,
            "message_id": assistant_message.message_id,
            "event_id": event_id,
            "sequence": event.sequence,
            "content": text,
        }

    async def _agent_records(
        self, parent: InvocationState, run: AgentRun
    ) -> tuple[InvocationState | None, tuple[AgentExchange, ...]]:
        """Finish the same checkpointed child, preserving its full original task/history.

        An unresolved tool call remains waiting with failure metadata; it cannot
        produce a terminal outcome or be silently retried.
        """
        session = parent.key.session
        key = InvocationKey(session=session, invocation_id=run.invocation_id or uuid.uuid4().hex)
        stored = await self._sessions.stores.invocations.load(key)
        task = AgentTask(
            name=run.task_name,
            input=dict(run.checkpoint.task) if run.checkpoint is not None else run.task.to_input(),
        )
        if stored is not None:
            if stored.parent != parent.key or stored.agent != run.agent or stored.model != run.model:
                raise ValidationError(
                    "agent_run_binding_changed", "Agent result differs from its checkpoint"
                )
            if stored.task != task:
                raise ValidationError(
                    "agent_run_task_changed", "Agent result cannot change its original task"
                )
            if stored.is_terminal:
                expected = _agent_state(run)
                if run.messages != stored.messages or any(
                    stored.checkpoint.state.get(name) != expected.get(name)
                    for name in ("config_fingerprint", "plan_id", "report")
                ):
                    raise ConflictError("agent_run_changed", "A finished agent run is immutable")
                return None, ()
            task = stored.task
            if (
                len(run.messages) < len(stored.messages)
                or run.messages[: len(stored.messages)] != stored.messages
            ):
                raise ValidationError(
                    "agent_run_history_changed", "Agent result cannot rewrite original messages"
                )
        pending = pending_tool_calls(run.messages)
        checkpoint = AgentCheckpoint(
            active_agent=run.agent,
            phase=AgentPhase.AWAITING_TOOLS if pending else AgentPhase.COMPLETED,
            pending_calls=pending,
            state={
                **({} if stored is None else dict(stored.checkpoint.state)),
                **_agent_state(run),
                **({} if run.error is None else {"failure": run.error.info.to_dict()}),
            },
        )
        outcome_key = ExchangeKey(session=session, exchange_id=f"{key.invocation_id}:outcome")
        if stored is None:
            state = InvocationState(
                key=key,
                request_id=parent.request_id,
                task_id=parent.task_id,
                task=task,
                model=run.model,
                checkpoint=checkpoint,
                messages=run.messages,
                parent=parent.key,
                completion=None if pending else CompletionRef(exchange=outcome_key),
            )
            assignments = (self._assignment(parent, state),)
        else:
            state = replace(
                stored,
                checkpoint=checkpoint,
                messages=run.messages,
                completion=None if pending else CompletionRef(exchange=outcome_key),
            )
            assignments = ()
        if pending:
            return state, assignments
        body: dict[str, Any] = (
            {"error": run.error.info}
            if run.error is not None
            else {"result": AgentResult(output={"plan_id": run.plan_id, "report": run.report})}
        )
        answer = AgentExchange(
            key=outcome_key,
            sender=key,
            recipient=parent.key,
            reply_to=ExchangeKey(session=session, exchange_id=f"{key.invocation_id}:task"),
            request_id=parent.request_id,
            task_id=parent.task_id,
            time=self._timestamp(),
            **body,
        )
        return state, (*assignments, answer)

    async def _plan_origin(self, session: SessionState, plan_id: str | None) -> InvocationState:
        """The Intake invocation the plan's agent runs work for: the turn that created the plan
        (it approved the proposal), or the parent of the newest CV agent or plan supervisor run
        about the plan (the run that created the plan and every later run share that parent)."""
        for key in reversed(session.invocations):
            state = await self._sessions.stores.invocations.load(key)
            if state is None:
                continue
            if state.task.name == CHAT_TASK_NAME:
                if plan_id is not None and state.checkpoint.state.get("created_plan_id") == plan_id:
                    return state
                continue
            if state.task.name not in AGENT_TASK_NAMES or state.parent is None:
                continue
            if _report_plan_id(state) == plan_id:
                parent = await self._sessions.stores.invocations.load(state.parent)
                if parent is not None:
                    return parent
        raise NotFoundError(
            "plan_origin_not_found", "No turn or CV agent run in this session created this plan"
        )

    async def _with_agent_runs(
        self, session: SessionState, parent: InvocationState, runs: Sequence[AgentRun]
    ) -> tuple[SessionState, tuple[InvocationState, ...], tuple[AgentExchange, ...]]:
        """``session`` with ``runs`` recorded as children of ``parent`` (their invocation keys, and
        the plans the successful ones worked on), plus their invocations and exchanges to commit."""
        records = [await self._agent_records(parent, run) for run in runs]
        records = [(state, exchanges) for state, exchanges in records if state is not None]
        worked_on = (plan_id for run in runs if run.error is None for plan_id in run.plan_ids)
        updated = replace(
            session,
            invocations=tuple(
                dict.fromkeys((*session.invocations, *(state.key for state, _ in records)))
            ),
            plan_ids=tuple(dict.fromkeys((*session.plan_ids, *worked_on))),
        )
        states = tuple(state for state, _ in records)
        return updated, states, tuple(exchange for _, pair in records for exchange in pair)

    def _timestamp(self) -> str:
        return self._clock().isoformat().replace("+00:00", "Z")

    @staticmethod
    def _private_history(
        invocation: InvocationState, answer: ToolLoopResult | None
    ) -> tuple[Message, ...]:
        """Keep the tool exchange and the model's actual outcome, even when empty. A final turn that
        still has tool calls cannot end the invocation (unresolved calls are only valid while
        waiting), so it goes to checkpoint state."""
        if answer is None:
            return invocation.messages
        if answer.turn.tool_calls:
            return (*invocation.messages[:1], *answer.exchange)
        return (*invocation.messages[:1], *answer.exchange, answer.turn.as_message())

    def _completion_state(
        self,
        turn: LLMTurn | None,
        window: int,
        answer: ToolLoopResult | None,
        created_plan_id: str | None = None,
    ) -> dict[str, Any]:
        """Evidence kept with the finished invocation: config identity, the history window used,
        the content-free context report, what the model reported, and the plan the turn created
        (``created_plan_id``: the proposal the user approved)."""
        state: dict[str, Any] = {
            "chat_state_version": CHAT_STATE_VERSION,
            "config_fingerprint": self._agent.fingerprint,
            "history_window": window,
        }
        if created_plan_id is not None:
            state["created_plan_id"] = created_plan_id
        if answer is not None and answer.context_report is not None:
            state["context"] = answer.context_report
        if turn is None:
            return state
        model_turn: dict[str, Any] = {
            "finish_reason": turn.finish_reason.value,
            "provider_finish_reason": turn.provider_finish_reason,
            "usage": turn.usage.to_dict(),
            "effective_model": turn.effective_model.to_dict() if turn.effective_model else None,
            "effective_reasoning_effort": turn.effective_reasoning_effort,
        }
        if turn.tool_calls:
            model_turn["rejected_tool_calls"] = [
                {"call_id": call.call_id, "name": call.name} for call in turn.tool_calls
            ]
        state["model_turn"] = model_turn
        return state

    async def _history_summary(
        self, session: SessionState, history: Sequence[ConversationMessage]
    ) -> ContextSummary | None:
        """Reuse only a source-checked public summary from this gateway configuration.

        Accepted summaries from failed or interrupted turns remain usable. Private
        exchange summaries are invocation-bound and never restored into a new turn.
        """
        definition = self._agent.definition
        if definition.compaction is None:
            return None
        fingerprint = self._agent.fingerprint
        keys: Iterable[InvocationKey]
        if fingerprint in session.history_summary_refs:
            invocation_id = session.history_summary_refs[fingerprint]
            if invocation_id is None:
                return None
            keys = (InvocationKey(session=session.key, invocation_id=invocation_id),)
        else:
            # Older sessions have no lookup result until the next gateway checkpoint.
            keys = reversed(session.invocations)
        for key in keys:
            state = await self._sessions.stores.invocations.load(key)
            if state is None or state.task.name != CHAT_TASK_NAME or state.agent != definition.ref:
                continue
            saved = state.checkpoint.state
            if saved.get("config_fingerprint") != fingerprint:
                continue
            value = saved.get("history_summary")
            if value is None:
                continue
            summary = ContextSummary.from_dict(value)
            if summary.source_kind is not SummaryKind.HISTORY:
                raise ValidationError(
                    "invalid_context_summary", "Expected a public conversation summary"
                )
            summary.validate_source(
                history,
                session.key,
                definition.ref,
                fingerprint,
                model=definition.model.model,
            )
            return summary
        return None

    async def _history_window(self, session: SessionState) -> int:
        """How many recent messages Intake gets this turn: from the latest completed Intake turn's
        window and the input tokens its last request used (``next_window``); the definition's
        window when there is none."""
        definition = self._agent.definition
        for key in reversed(session.invocations):
            state = await self._sessions.stores.invocations.load(key)
            if state is None or state.task.name != CHAT_TASK_NAME:
                continue
            if state.checkpoint.phase is not AgentPhase.COMPLETED:
                continue
            saved = state.checkpoint.state
            usage = saved.get("model_turn", {}).get("usage", {})
            window = saved.get("history_window", definition.history_messages)
            return next_window(definition, window, usage.get("input_tokens"))
        return definition.history_messages

    async def _commit(self, batch: RuntimeCommit) -> RuntimeReceipt:
        """Commit; after any failure, look the commit up in case it succeeded but was not
        acknowledged.

        Nothing is retried: a found receipt is used as the result, otherwise the original error
        is raised.
        """
        try:
            return await self._runtime.commit(batch)
        except Exception as error:
            try:
                receipt = await self._runtime.get_commit(batch.session.key, batch.commit_id)
            except Exception:
                raise error from None
            if receipt is None:
                raise
            return receipt

    def _error_event(
        self, session_id: str, request_id: str, error: KhaiError, reply: dict[str, Any] | None
    ) -> ChatEvent:
        info = error.info
        data: dict[str, Any] = {
            "api_version": API_VERSION,
            "session_id": session_id,
            "request_id": request_id,
            "error": {"code": info.code, "message": mask_secrets(info.message), "retryable": info.retryable},
        }
        if reply is not None:
            data["message_id"] = reply["message_id"]
        return ChatEvent(name="error", data=data)

    @staticmethod
    def _failure_event(session_id: str, request_id: str, code: str, message: str) -> ChatEvent:
        return ChatEvent(
            name="error",
            data={
                "api_version": API_VERSION,
                "session_id": session_id,
                "request_id": request_id,
                "error": {"code": code, "message": message, "retryable": False},
            },
        )

    @staticmethod
    def _done_event(session_id: str, request_id: str, status: str) -> ChatEvent:
        return ChatEvent(
            name="done",
            data={
                "api_version": API_VERSION,
                "session_id": session_id,
                "request_id": request_id,
                "status": status,
            },
        )


def _user_prompts(transcript: Sequence[ConversationMessage]) -> tuple[dict[str, str], ...]:
    """The user's prompts in ``transcript``, oldest first, as ``ToolContext.user_prompts``."""
    return tuple(
        {"message_id": message.message_id, "text": mask_secrets(message.content)}
        for message in transcript
        if message.role is Role.USER
    )
