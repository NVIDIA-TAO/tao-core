# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Agent runs beside a chat turn: storing runs made outside one, the CV agent's supervised
invocation and its checkpoint persistence. Methods on ``ChatService``; the class mixes this in."""


import asyncio
import json
import logging
import uuid
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import replace
from typing import Any

from khai.core.contracts.exchanges import AgentExchange, AgentTask
from khai.core.contracts.invocations import (
    AgentCheckpoint,
    AgentPhase,
    CompletionRef,
    InvocationState,
)
from khai.core.contracts.llm import Message, Role, pending_tool_calls
from khai.core.contracts.runtime import RuntimeCommit
from khai.core.contracts.scope import ExchangeKey, InvocationKey, SessionKey
from khai.core.contracts.sessions import SessionState
from khai.core.errors import (
    ConflictError,
    ErrorCategory,
    ErrorInfo,
    ValidationError,
)
from khai.harness.agents.plan_supervisor import SUPERVISE_TASK_NAME
from khai.harness.agents.task_agent import AgentRun
from khai.harness.context.checkpoints import LoopCheckpoint
from khai.harness.logs import log_event
from khai.harness.planning.ports import PlanAgent
from khai.harness.runtime.engine_types import (
    _report_plan_id,
)
from khai.harness.tools.registry import ToolContext

_LOGGER = logging.getLogger(__name__)


class _AgentRuns:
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
        this plan is never automatically retried after interruption: one that left no
        tool call pending (every effect it caused has its result recorded) is closed as
        interrupted (``_closed_interrupted``) and this run starts afresh from the plan's
        state; one with a pending call needs reconciliation (``agent_reconciliation_required``).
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
                        if state.checkpoint.pending_calls:
                            raise ConflictError(
                                "agent_reconciliation_required",
                                "The interrupted plan agent needs reconciliation before another attempt",
                            )
                        await self._commit(self._closed_interrupted(session, state))
                        log_event(
                            _LOGGER,
                            "agent.interrupted_closed",
                            session_id=session_id,
                            plan_id=plan_id,
                            invocation_id=state.key.invocation_id,
                            phase=state.checkpoint.phase.value,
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

    def _closed_interrupted(self, session: SessionState, state: InvocationState) -> RuntimeCommit:
        """``state``, an invocation interrupted with no tool call pending, ended with an
        ``agent_interrupted`` error as its outcome: its history is kept as it is, and nothing it did is
        repeated."""
        outcome = ExchangeKey(session=state.key.session, exchange_id=f"{state.key.invocation_id}:outcome")
        error = ErrorInfo(
            code="agent_interrupted",
            message="The run stopped (its gateway stopped) before it finished; a new run took over",
            category=ErrorCategory.CANCELLED,
        )
        closed = replace(
            state,
            checkpoint=replace(
                state.checkpoint,
                phase=AgentPhase.COMPLETED,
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
