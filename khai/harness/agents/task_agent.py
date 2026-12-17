# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TaskAgent: one run of an agent with its khai.cv tools for one structured task about a plan.

The CV agent, the Feedback agent and the plan supervisor work the same way, each from its
``AgentDefinition``: the context builder's request (instructions, evidence, the task as JSON with the
agent's earlier reports about the plan), then the shared tool loop until the agent answers with its
report. A model or tool-loop failure is returned in ``AgentRun``. Cancellation and
checkpoint failures propagate, leaving uncertain effects in their durable waiting state.

``SubAgent`` and ``SubAgentHandler`` run an agent that Intake hands a task through a tool (the CV
agent's ``cv_agent``, the Feedback agent's ``feedback_agent``) inside Intake's turn.
"""

import json
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.llm import AgentModelConfig, FinishReason, LLMTurn, Message, Role
from khai.core.contracts.scope import SessionKey
from khai.core.contracts.tools import ToolCall, ToolFailure, ToolFailureKind, ToolResult
from khai.core.errors import KhaiError, ProviderError, ValidationError
from khai.core.interfaces.llm import LLMPort
from khai.harness.agents.definitions import AgentDefinition
from khai.harness.context.builder import ContextBuilder, ContextInput
from khai.harness.context.checkpoints import LoopCheckpoint
from khai.harness.logs import bind, elapsed_ms, log_event
from khai.harness.tools.dispatcher import DispatchContext
from khai.harness.tools.loop import run_tool_loop
from khai.harness.tools.registry import ToolContext

_LOGGER = logging.getLogger(__name__)
HANDOFFS_EXHAUSTED = "handoffs_exhausted"  # a turn's sub-agent runs are used up (``SubAgentHandler``)


class PlanTask(Protocol):
    """The structured input of one agent run: the plan it is about (if any) and its JSON form."""

    @property
    def plan_id(self) -> str | None: ...

    def to_input(self) -> dict[str, Any]: ...


@dataclass(frozen=True, kw_only=True)
class AgentRun:
    """One agent run: which agent, its task, its private history and its report or failure.

    ``messages`` is the original private history (the task, tool exchange and final answer).
    A failed/interrupted run may retain pending tool calls; it cannot be persisted as completed.
    ``report`` is set when the run succeeded, ``error`` otherwise.
    ``created_plan_id`` is the plan the run created (``plan-create``, ``replan``), if any.
    """

    agent: AgentRef
    task_name: str
    task: PlanTask
    model: AgentModelConfig
    fingerprint: str
    messages: tuple[Message, ...]
    report: str | None = None
    error: KhaiError | None = None
    created_plan_id: str | None = None
    invocation_id: str | None = None
    checkpoint: LoopCheckpoint | None = field(default=None, repr=False)

    @property
    def plan_id(self) -> str | None:
        """The plan the run's report is about: the one it created, else the task's plan."""
        return self.created_plan_id or self.task.plan_id

    @property
    def plan_ids(self) -> tuple[str, ...]:
        """Every plan the run worked on: the task's plan and the one it created (a replan has both)."""
        return tuple(plan for plan in (self.task.plan_id, self.created_plan_id) if plan is not None)


class TaskAgent:
    """Run one internal agent (its ``AgentDefinition``) for a structured task about a plan.

    Every request is built by the context builder from the definition: its instructions (the
    agent's rules, its tools' rules and agent instructions), retrieved evidence when the definition
    has a retrieval policy, and the task as JSON with the agent's earlier reports. There are no retries
    and no fallback model: a model failure, or a run past its limits, ends the run with an error.
    """

    def __init__(self, definition: AgentDefinition, llm: LLMPort, builder: ContextBuilder) -> None:
        builder.validate_agent(definition)
        self._definition = definition
        self._llm = llm
        self._builder = builder
        self.fingerprint = definition.fingerprint(builder.dispatcher)

    @property
    def definition(self) -> AgentDefinition:
        return self._definition

    async def run(
        self,
        task: PlanTask,
        owner: str,
        earlier_reports: Sequence[str],
        session: SessionKey | None = None,
        *,
        context: ToolContext | None = None,
    ) -> AgentRun:
        """Run once for ``task`` on ``owner``'s plans, with the agent's earlier reports (oldest
        first) and, for retrieval, the chat ``session`` it works for; failures are returned, not
        raised. Logged as ``agent.start`` and ``agent.end``."""
        with bind(agent=self._definition.ref.name, plan_id=task.plan_id):
            log_event(_LOGGER, "agent.start")
            started = time.monotonic()
            run = await self._run(task, owner, earlier_reports, session, context)
            log_event(
                _LOGGER,
                "agent.end",
                level=logging.INFO if run.error is None else logging.WARNING,
                duration_ms=elapsed_ms(started),
                ok=run.error is None,
                error_code=run.error.info.code if run.error is not None else None,
                created_plan_id=run.created_plan_id,
            )
            return run

    async def reconcile(
        self, calls: Sequence[ToolCall], context: ToolContext
    ) -> tuple[ToolResult, ...] | None:
        """The outcomes of ``calls``, the tool calls an earlier run of this agent left pending when it
        stopped, each from the dispatcher's ``reconcile`` with this agent's tools; None when any of
        them cannot be known (the run then still needs reconciliation)."""
        dispatch = DispatchContext(
            allowed_tools=self._definition.allowed_tools,
            tool_timeout_seconds=self._definition.limits.tool_timeout_seconds,
            tool_context=context,
        )
        results = []
        for call in calls:
            result = await self._builder.dispatcher.reconcile(call, dispatch)
            if result is None:
                return None
            results.append(result)
        return tuple(results)

    async def _run(
        self,
        task: PlanTask,
        owner: str,
        earlier_reports: Sequence[str],
        session: SessionKey | None,
        context: ToolContext | None,
    ) -> AgentRun:
        definition = self._definition
        task_input = {**task.to_input(), "earlier_reports": list(earlier_reports)}
        task_message = Message(role=Role.USER, content=json.dumps(task_input))
        own = context or ToolContext(owner=owner, session=session)
        if own.owner != owner or own.session != session:
            raise ValidationError(
                "agent_context_mismatch", "Agent context belongs to another owner/session"
            )
        run = AgentRun(
            agent=definition.ref,
            task_name=definition.task_name,
            task=task,
            model=definition.model,
            fingerprint=self.fingerprint,
            messages=(task_message,),
            invocation_id=own.invocation_id,
        )
        context = ContextInput(
            definition=definition,
            task=task_input,
            session=session,
            invocation_id=own.invocation_id,
        )
        try:
            result = await run_tool_loop(self._llm, self._builder, context, own)
        except KhaiError as error:
            progress = own.last_checkpoint
            return replace(
                run,
                error=error,
                created_plan_id=own.created_plan_id,
                checkpoint=progress,
                messages=(task_message, *(progress.exchange if progress else ())),
            )
        run = replace(run, created_plan_id=own.created_plan_id, checkpoint=own.last_checkpoint)
        history = (task_message, *result.exchange)
        if not result.turn.text.strip():
            limit = definition.model.max_output_tokens
            empty = empty_reply(definition.ref.name, result.turn, limit, "report")
            return replace(run, messages=history, error=empty)
        return replace(run, messages=(*history, result.turn.as_message()), report=result.turn.text)


def empty_reply(agent: str, turn: LLMTurn, max_output_tokens: int, what: str = "text") -> ProviderError:
    """``empty_model_reply`` for ``agent``'s reply ``turn`` that has no text, saying why when the model
    used its whole output budget (``FinishReason.MAX_TOKENS``: a thinking model that reasoned until
    ``max_output_tokens`` and never answered; its reasoning is dropped), and logged as
    ``agent.empty_reply`` (a WARNING in the gateway log) with the finish reason and the token counts."""
    output_tokens = turn.usage.output_tokens if turn.usage is not None else None
    exhausted = turn.finish_reason is FinishReason.MAX_TOKENS
    message = f"The {agent} returned no {what}"
    if exhausted:
        message += (
            f": the model used its whole output budget ({max_output_tokens} tokens,"
            " KHAI_LLM_MAX_OUTPUT_TOKENS) before writing a reply, most likely on its reasoning (a"
            " thinking model). Raise KHAI_LLM_MAX_OUTPUT_TOKENS (/system, or the workspace config.yaml)"
            " and restart the gateway"
        )
    else:
        message += f" (finish reason {turn.finish_reason.value}, provider {turn.provider_finish_reason})"
    log_event(
        _LOGGER,
        "agent.empty_reply",
        level=logging.WARNING,
        agent=agent,
        finish_reason=turn.finish_reason.value,
        provider_finish_reason=turn.provider_finish_reason,
        output_tokens=output_tokens,
        max_output_tokens=max_output_tokens,
        reason=message,
    )
    return ProviderError(
        "empty_model_reply",
        message,
        {
            "agent": agent,
            "finish_reason": turn.finish_reason.value,
            "output_tokens": output_tokens,
            "max_output_tokens": max_output_tokens,
        },
    )


class SubAgent:
    """Run an agent that Intake hands one task through a tool, inside Intake's turn (the CV agent,
    the Feedback agent): its ``AgentDefinition`` as a ``TaskAgent``, in a child of the turn's
    context."""

    def __init__(self, definition: AgentDefinition, llm: LLMPort, builder: ContextBuilder) -> None:
        self._agent = TaskAgent(definition, llm, builder)

    async def run(self, task: PlanTask, context: ToolContext) -> AgentRun:
        """Run once for ``task`` on the context owner's plans, retrieving for the context's
        session; failures are returned, not raised. The run's tools see the turn's user prompts and
        the task it was handed (``ToolContext.handoff``: the CV agent's intent), so a proposal it makes
        names what it came from."""
        child = ToolContext(
            owner=context.owner,
            session=context.session,
            parent_invocation_id=context.invocation_id,
            checkpoint=context.checkpoint,
            reply_notices=context.reply_notices,
            user_prompts=context.user_prompts,
            handoff=task.to_input(),
        )
        return await self._agent.run(task, context.owner, (), context.session, context=child)


class SubAgentHandler:
    """A sub-agent's tool: hand the agent one task built from the call's arguments (``task``) and
    return its report.

    Each run is appended to ``context.agent_runs`` so the caller can persist it as the agent's own
    invocation; a turn starts at most ``context.max_handoffs`` of them, of every sub-agent together.
    ``label`` names the agent in a failure's message ("CV agent").
    """

    def __init__(self, agent: SubAgent, label: str, task: Callable[[Mapping[str, Any]], PlanTask]) -> None:
        self._agent = agent
        self._label = label
        self._task = task

    async def __call__(
        self, arguments: Mapping[str, Any], context: ToolContext
    ) -> Mapping[str, Any] | ToolFailure:
        if len(context.agent_runs) >= context.max_handoffs:
            return ToolFailure(
                kind=ToolFailureKind.TOOL_ERROR,
                message=f"No more {self._label} runs in this turn (at most {context.max_handoffs})",
                details={"code": HANDOFFS_EXHAUSTED},
            )
        run = await self._agent.run(self._task(arguments), context)
        context.agent_runs.append(run)
        if run.error is not None:
            info = run.error.info
            return ToolFailure(
                kind=ToolFailureKind.TOOL_ERROR,
                message=f"The {self._label} failed: {info.message}",
                details={"code": info.code},
            )
        return {"report": run.report}
