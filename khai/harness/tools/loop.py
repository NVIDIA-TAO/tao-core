# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The tool loop KHAI agents share: call the model, dispatch the tools it asks for, call it again."""

import asyncio
import logging
import re
import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from khai.core.contracts.invocations import AgentPhase
from khai.core.contracts.llm import REQUIRE_TOOL, LLMRequest, LLMTurn, Message, pending_tool_calls
from khai.core.errors import BudgetExceeded, CapabilityError, KhaiError, ProviderError
from khai.core.interfaces.llm import LLMPort
from khai.core.llm.retry import RetryPolicy, with_retries
from khai.core.telemetry import observe
from khai.harness.context.checkpoints import CheckpointPersistenceError, LoopCheckpoint
from khai.harness.context.compaction import ContextCompactor
from khai.harness.logs import elapsed_ms, log_event, notice_logger
from khai.harness.tools.dispatcher import DispatchContext
from khai.harness.tools.registry import ToolContext

if TYPE_CHECKING:
    from khai.harness.agents.definitions import ToolChoicePolicy
    from khai.harness.context.builder import ContextBuilder, ContextInput

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, kw_only=True)
class ToolLoopResult:
    """The model's final turn, the tool exchange before it (assistant calls, tool results), and
    the content-free context report (history kept, evidence retrieved; None without retrieval)."""

    turn: LLMTurn
    exchange: tuple[Message, ...] = ()
    context_report: dict[str, Any] | None = None
    checkpoint: LoopCheckpoint | None = None


async def run_tool_loop(
    llm: LLMPort,
    builder: "ContextBuilder",
    context: "ContextInput",
    tool_context: ToolContext,
) -> ToolLoopResult:
    """Run one agent run of ``context.definition``: call the model until it answers without tool
    calls, within the definition's limits.

    Each request is built by ``builder`` (instructions, evidence retrieved once for the run,
    history, task, the exchange so far). Tool calls run one after another through the dispatcher,
    which turns every outcome into a tool result. The run fails with ``tool_rounds_exhausted``
    after ``max_model_turns`` calls that still ask for tools, ``tool_calls_exhausted`` past
    ``max_tool_calls``, ``context_budget_exceeded`` when a request used more than the input
    budget (the provider's count), ``model_timeout`` when one model call takes longer than
    ``model_timeout_seconds``, and ``run_timeout`` past ``invocation_timeout_seconds``.
    """
    with observe(
        builder.telemetry,
        "agent.invocation",
        component="agent_runtime",
        category="agent",
        attributes={
            "agent_name": context.definition.ref.name,
            "agent_version": context.definition.ref.version,
            "task_name": context.definition.task_name,
            "purpose": "agent",
        },
        agent_id=context.definition.ref.name,
        invocation_id=tool_context.invocation_id,
        plan_id=context.task.get("plan_id"),
        session_id=tool_context.session.session_id if tool_context.session else None,
    ):
        limits = context.definition.limits
        try:
            return await asyncio.wait_for(
                _run(llm, builder, context, tool_context), limits.invocation_timeout_seconds
            )
        except asyncio.TimeoutError:
            raise BudgetExceeded(
                "run_timeout",
                f"The agent run exceeded {limits.invocation_timeout_seconds:g} s",
                {"invocation_timeout_seconds": limits.invocation_timeout_seconds},
            ) from None


async def _run(
    llm: LLMPort, builder: "ContextBuilder", context: "ContextInput", tool_context: ToolContext
) -> ToolLoopResult:
    definition = context.definition
    limits = definition.limits
    tool_context.max_handoffs = limits.max_handoffs
    dispatch = DispatchContext(
        allowed_tools=definition.allowed_tools,
        tool_timeout_seconds=limits.tool_timeout_seconds,
        tool_context=tool_context,
    )
    if definition.compaction is not None and tool_context.checkpoint is None:
        raise CapabilityError(
            "compaction_checkpoint_required", "Compaction requires a durable checkpoint callback"
        )
    context = replace(context, invocation_id=tool_context.invocation_id)
    exchange: tuple[Message, ...] = context.exchange
    calls, model_turns = 0, 0
    compactor = ContextCompactor(builder, llm)

    async def save(current):
        snapshot = LoopCheckpoint(
            invocation_id=tool_context.invocation_id,
            parent_invocation_id=tool_context.parent_invocation_id,
            definition=definition,
            definition_fingerprint=definition.fingerprint(builder.dispatcher),
            task=current.task,
            session=current.session,
            exchange=current.exchange,
            phase=AgentPhase.AWAITING_TOOLS
            if pending_tool_calls(current.exchange)
            else AgentPhase.AWAITING_MODEL,
            model_turns=model_turns,
            tool_calls=calls,
            summary_calls=compactor.calls,
            history_summary=current.history_summary,
            exchange_summary=current.exchange_summary,
        )
        tool_context.last_checkpoint = snapshot
        if tool_context.checkpoint is not None:
            try:
                await tool_context.checkpoint(snapshot)
            except asyncio.CancelledError:
                raise
            except Exception as error:
                raise CheckpointPersistenceError("Agent checkpoint could not be committed") from error

    # Persist the complete source before a summarizer or tools can do any work.
    await save(context)
    context = await compactor.compact(context, save)
    prepared = await builder.prepare_with_report(context)
    evidence = (*(prepared.memory or ()), *(prepared.knowledge or ()))
    report = prepared.report if prepared.policy is not None and context.session is not None else None
    if report is not None:
        log_event(
            _LOGGER,
            "context.prepared",
            history=report["history"],
            memory=report["memory"]["status"],
            knowledge=report["knowledge"]["status"],
            retrieval_seconds=round(prepared.retrieval_seconds, 3),
        )
    for index in range(limits.max_model_turns):
        if index:
            context = await compactor.compact(replace(context, exchange=exchange), save)
            request = await asyncio.to_thread(builder.build, context, evidence)
        else:
            request = prepared.request
        model_turns += 1
        await save(context)
        policy = definition.tool_choice
        if policy is not None and request.tools and _tools_required(policy, exchange):
            request = replace(request, tool_choice=REQUIRE_TOOL)
        turn = await _generate(llm, request, limits.model_timeout_seconds, builder.retries)
        retry = _retry_tool(policy, turn, exchange, request)
        if retry is not None:
            # The reply wrote what the tool call should carry instead of calling it: ask once more,
            # forcing the call. The text-only reply is dropped.
            log_event(_LOGGER, "llm.tool_choice_retry", tool=retry)
            turn = await _generate(
                llm, replace(request, tool_choice=retry), limits.model_timeout_seconds, builder.retries
            )
        if not turn.tool_calls or not definition.allowed_tools:
            return ToolLoopResult(
                turn=turn,
                exchange=exchange,
                context_report=report,
                checkpoint=tool_context.last_checkpoint,
            )
        calls += len(turn.tool_calls)
        exchange = (*exchange, turn.as_message())
        context = replace(context, exchange=exchange)
        await save(context)
        builder.check_usage(definition, turn)
        if calls > limits.max_tool_calls:
            raise ProviderError(
                "tool_calls_exhausted",
                f"The model asked for more than {limits.max_tool_calls} tool calls",
            )
        for call in turn.tool_calls:
            result = await builder.dispatcher.invoke(call, dispatch)
            exchange = (*exchange, Message.from_tool_result(result))
            context = replace(context, exchange=exchange)
            await save(context)
    raise ProviderError(
        "tool_rounds_exhausted",
        f"The model still asked for tools after {limits.max_model_turns} calls",
    )


def _tool_rounds(exchange: tuple[Message, ...]) -> tuple[dict[str, str], dict[str, bool]]:
    """Each call's tool name by call id, and each result's success by call id."""
    names = {call.call_id: call.name for message in exchange for call in message.tool_calls}
    results = {
        message.tool_call_id: message.tool_result.ok
        for message in exchange
        if message.tool_call_id is not None and message.tool_result is not None
    }
    return names, results


def _tools_required(policy: "ToolChoicePolicy", exchange: tuple[Message, ...]) -> bool:
    """``policy.require_until``: no release tool succeeded yet and no tool call failed in the run."""
    if not policy.require_until:
        return False
    names, results = _tool_rounds(exchange)
    if not all(results.values()):
        return False
    return not any(names.get(call_id) in policy.require_until for call_id in results)


_THINK = re.compile(r"<think>.*?(</think>|$)", re.DOTALL)


def _retry_tool(
    policy: "ToolChoicePolicy | None", turn: LLMTurn, exchange: tuple[Message, ...], request: LLMRequest
) -> str | None:
    """``policy.retry_tool`` when ``turn`` wrote its request (every marker) without calling it."""
    if policy is None or policy.retry_tool is None or turn.tool_calls:
        return None
    if policy.retry_tool not in {tool.name for tool in request.tools}:
        return None
    names, _ = _tool_rounds(exchange)
    if policy.retry_tool in names.values():
        return None
    lines = [line.lstrip(" \t>*#`-_").lower() for line in _THINK.sub("", turn.text).splitlines()]
    markers = [marker.lower() for marker in policy.retry_markers]
    if all(any(line.startswith(marker) for line in lines) for marker in markers):
        return policy.retry_tool
    return None


async def _generate(
    llm: LLMPort, request: LLMRequest, timeout_seconds: float, retries: RetryPolicy
) -> LLMTurn:
    """One model call, each attempt within ``timeout_seconds`` (``model_timeout``); a rate-limited
    or overloaded endpoint is retried as ``retries`` says (``khai.core.llm.retry``: exponential
    backoff, the endpoint's ``Retry-After`` first). Each attempt is logged as ``llm.call`` with its
    duration and token counts or its error, each retry as ``llm.retry`` and the failure that ends
    the retries as ``llm.retries_exhausted``, which is then raised."""
    model = request.model.model.name
    attempts = 0

    async def attempt() -> LLMTurn:
        nonlocal attempts
        attempts += 1
        started = time.monotonic()
        try:
            try:
                turn = await asyncio.wait_for(llm.generate(request), timeout_seconds)
            except asyncio.TimeoutError:
                raise ProviderError(
                    "model_timeout",
                    f"The model call exceeded {timeout_seconds:g} s",
                    {"model_timeout_seconds": timeout_seconds},
                ) from None
        except KhaiError as error:
            log_event(
                _LOGGER,
                "llm.call",
                level=logging.WARNING,
                model=model,
                attempt=attempts,
                duration_ms=elapsed_ms(started),
                error_code=error.info.code,
                status_code=error.detail.get("status_code"),
            )
            raise
        log_event(
            _LOGGER,
            "llm.call",
            model=model,
            attempt=attempts if attempts > 1 else None,
            duration_ms=elapsed_ms(started),
            finish_reason=turn.finish_reason.value,
            input_tokens=turn.usage.input_tokens,
            output_tokens=turn.usage.output_tokens,
            tool_calls=[call.name for call in turn.tool_calls] or None,
        )
        return turn

    return await with_retries(attempt, retries, on_retry=notice_logger(_LOGGER, model=model))
