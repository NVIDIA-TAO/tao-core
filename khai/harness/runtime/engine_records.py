# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The records a turn writes: agent invocations and exchanges, the plan origin, private
history and completion state, and the session commit. Methods on ``ChatService``; the class
mixes this in."""


import logging
import uuid
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from khai.core.contracts.exchanges import AgentExchange, AgentResult, AgentTask
from khai.core.contracts.invocations import (
    AgentCheckpoint,
    AgentPhase,
    CompletionRef,
    InvocationState,
)
from khai.core.contracts.llm import LLMTurn, Message, pending_tool_calls
from khai.core.contracts.runtime import RuntimeCommit, RuntimeReceipt
from khai.core.contracts.scope import ExchangeKey, InvocationKey
from khai.core.contracts.sessions import ConversationMessage, SessionState
from khai.core.errors import (
    ConflictError,
    NotFoundError,
    ValidationError,
)
from khai.harness.agents.intake import CHAT_TASK_NAME
from khai.harness.agents.task_agent import AgentRun
from khai.harness.context.builder import next_window
from khai.harness.context.summaries import ContextSummary, SummaryKind
from khai.harness.runtime.engine_types import (
    AGENT_TASK_NAMES,
    CHAT_STATE_VERSION,
    _agent_state,
    _report_plan_id,
)
from khai.harness.tools.loop import ToolLoopResult

_LOGGER = logging.getLogger(__name__)


class _Records:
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
        for key in reversed(session.invocations):
            state = await self._sessions.stores.invocations.load(key)
            if state is None or state.task.name != CHAT_TASK_NAME or state.agent != definition.ref:
                continue
            saved = state.checkpoint.state
            if saved.get("config_fingerprint") != self._agent.fingerprint:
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
                self._agent.fingerprint,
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
