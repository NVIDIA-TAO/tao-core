# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The tool loop KHAI agents share: call the model, dispatch the tools it asks for, call it again."""

import asyncio
import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from khai.core.contracts.invocations import AgentPhase
from khai.core.contracts.llm import FinishReason, LLMRequest, LLMTurn, Message, Role, pending_tool_calls
from khai.core.errors import BudgetExceeded, CapabilityError, KhaiError, ProviderError
from khai.core.interfaces.llm import LLMPort
from khai.core.llm.retry import RetryPolicy, with_retries
from khai.core.telemetry import observe, tracer_of
from khai.core.tracing import create_child_task
from khai.harness.context.checkpoints import CheckpointPersistenceError, LoopCheckpoint
from khai.harness.context.compaction import ContextCompactor
from khai.harness.context.tool_results import long_result, summarize_result, summary_key
from khai.harness.logs import elapsed_ms, log_event, notice_logger
from khai.harness.tools.dispatcher import DispatchContext
from khai.harness.tools.registry import ToolContext

if TYPE_CHECKING:
    from khai.harness.context.builder import ContextBuilder, ContextInput

_LOGGER = logging.getLogger(__name__)

# A final answer the output limit cut off (``FinishReason.MAX_TOKENS`` with text) is continued this many
# times at most, each a model call of the run, and delivered as one answer.
MAX_ANSWER_CONTINUATIONS = 3
CONTINUE_ANSWER = (
    "Your answer above was cut off by the output limit. Continue it exactly where it stopped: do not "
    "repeat any of it, do not start over, and close any open code block or table."
)
# An agent with a final tool (``AgentDefinition.final_tool``) hears why its answer is none, and that its last
# turn has come. The third wrong answer ends the run.
MAX_ANSWERS_SENT_BACK = 2
NOT_AN_ANSWER = (
    "Nobody reads this text. Go on with your task. When you are done, call `{tool}`: only that call is your "
    "answer."
)
LAST_TURN = "This is your last turn. Call `{tool}` now, with the best answer that you have."


@dataclass(frozen=True, kw_only=True)
class ToolLoopResult:
    """The model's final turn, the tool exchange before it (assistant calls, tool results), and
    the content-free context report (history kept, evidence retrieved; None without retrieval).
    ``answer`` is what the final tool returned, for an agent that has one."""

    turn: LLMTurn
    exchange: tuple[Message, ...] = ()
    context_report: dict[str, Any] | None = None
    checkpoint: LoopCheckpoint | None = None
    answer: Mapping[str, Any] | None = None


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
    which turns every outcome into a tool result. A result over the definition's
    ``long_tool_result_tokens`` is summarized by the same model while the next call reads it whole;
    the request after that carries the summary instead (``context.tool_results``). A call that
    returns the same result as an earlier one of the run (same tool, arguments and output) reuses
    its summary, logged as ``context.result_summary_reused``. The run fails
    with ``tool_rounds_exhausted``
    after ``max_model_turns`` calls that still ask for tools, ``tool_calls_exhausted`` past
    ``max_tool_calls``, ``context_budget_exceeded`` when a request used more than the input
    budget (the provider's count), ``model_timeout`` when one model call takes longer than
    ``model_timeout_seconds``, and ``run_timeout`` past ``invocation_timeout_seconds``.

    An agent with a ``final_tool`` runs until a call of that tool succeeds; what it asked for after it in
    the same turn is not run. A refused call and a turn without any call go back to the model with the
    reason, ``MAX_ANSWERS_SENT_BACK`` times at most (``no_valid_answer``). Calls of the final tool are not
    counted, and in the last turn that the limits leave, the model is told to answer.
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
        ids, _labels = builder.telemetry.context() if builder.telemetry is not None else ({}, {})
        tracer = tracer_of(builder.telemetry)

        async def traced_run() -> ToolLoopResult:
            with tracer.agent_scope(
                context.definition.ref.name,
                session_id=ids.get("session_id") or ids.get("plan_id"),
                plan_id=ids.get("plan_id"),
                invocation_id=tool_context.invocation_id,
                agent_kind=context.definition.ref.name,
            ):
                return await _run(llm, builder, context, tool_context)

        try:
            return await asyncio.wait_for(
                create_child_task(tracer, traced_run()), limits.invocation_timeout_seconds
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
    final, wrong_answers = definition.final_tool, 0
    compactor = ContextCompactor(builder, llm)

    def wrong_answer(reason: str) -> None:
        nonlocal wrong_answers
        wrong_answers += 1
        log_event(_LOGGER, "agent.answer_refused", tool=final, count=wrong_answers)
        if wrong_answers > MAX_ANSWERS_SENT_BACK:
            raise ProviderError("no_valid_answer", f"The agent gave no valid answer: {reason}")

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
            result_summaries=current.result_summaries,
        )
        if tool_context.checkpoint is not None:
            try:
                await tool_context.checkpoint(snapshot)
            except asyncio.CancelledError:
                raise
            except Exception as error:
                raise CheckpointPersistenceError("Agent checkpoint could not be committed") from error
        # Only a saved checkpoint: a run that stops while saving one (a timeout while it waits for
        # the session's lock) reports the last saved one, not a pending call that never ran.
        tool_context.last_checkpoint = snapshot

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
    parts: list[LLMTurn] = []  # the cut-off pieces of the answer being continued
    summarizing: dict[str, asyncio.Task[str | None]] = {}  # long results' summaries, by call id
    made: dict[str, asyncio.Task[str | None]] = {}  # the same, by ``summary_key``: one per result a run
    newest: set[str] = set()  # the calls of the latest model turn, whose results no call has read
    try:
        for index in range(limits.max_model_turns):
            if index and parts:  # the continuation messages go only to the model, never into the checkpoint
                continuing = replace(context, exchange=(*context.exchange, *_continued(parts)))
                request = await asyncio.to_thread(builder.build, continuing, evidence)
            elif index:
                read = [call_id for call_id in summarizing if call_id not in newest]
                if read:  # results the last call read whole: from now on, their summaries
                    summaries = dict(context.result_summaries)
                    for call_id in read:
                        summary = await summarizing.pop(call_id)
                        if summary is not None:
                            summaries[call_id] = summary
                    context = replace(context, result_summaries=summaries)
                context = await compactor.compact(context, save)
                asked = context
                last = index + 1 == limits.max_model_turns or calls >= limits.max_tool_calls
                if final is not None and last:  # only for the model, like the continuation messages
                    asked = replace(context, exchange=(*context.exchange, _user(LAST_TURN, final)))
                request = await asyncio.to_thread(builder.build, asked, evidence)
            else:
                request = prepared.request
            model_turns += 1
            await save(context)
            turn = await _generate(llm, request, limits.model_timeout_seconds, builder.retries)
            continuable = len(parts) < MAX_ANSWER_CONTINUATIONS and index + 1 < limits.max_model_turns
            if final is None and _cut_off(turn) and continuable:
                parts.append(turn)
                log_event(_LOGGER, "llm.answer_continued", continuation=len(parts), chars=len(turn.text))
                continue
            if parts and not turn.tool_calls:
                turn = _joined(parts, turn)
            parts.clear()
            if final is not None and not turn.tool_calls:
                builder.check_usage(definition, turn)
                wrong_answer(f"it did not call {final}")
                said = (turn.as_message(),) if turn.text.strip() else ()
                exchange = (*exchange, *said, _user(NOT_AN_ANSWER, final))
                context = replace(context, exchange=exchange)
                await save(context)
                continue
            if not turn.tool_calls or not definition.allowed_tools:
                return ToolLoopResult(
                    turn=turn,
                    exchange=exchange,
                    context_report=report,
                    checkpoint=tool_context.last_checkpoint,
                )
            calls += sum(call.name != final for call in turn.tool_calls)
            exchange = (*exchange, turn.as_message())
            context = replace(context, exchange=exchange)
            await save(context)
            builder.check_usage(definition, turn)
            if calls > limits.max_tool_calls:
                raise ProviderError(
                    "tool_calls_exhausted",
                    f"The model asked for more than {limits.max_tool_calls} tool calls",
                )
            newest = {call.call_id for call in turn.tool_calls}
            for call in turn.tool_calls:
                result = await builder.dispatcher.invoke(call, dispatch)
                exchange = (*exchange, Message.from_tool_result(result))
                context = replace(context, exchange=exchange)
                await save(context)
                if call.name == final:
                    if result.ok:
                        return ToolLoopResult(
                            turn=turn,
                            exchange=exchange,
                            context_report=report,
                            checkpoint=tool_context.last_checkpoint,
                            answer=result.output,
                        )
                    wrong_answer(result.failure.message)
                if long_result(call, result, limits.long_tool_result_tokens):
                    key = summary_key(call, result)
                    if key in made:  # the same call returned the same result earlier in this run
                        log_event(_LOGGER, "context.result_summary_reused", tool=call.name)
                    else:
                        made[key] = create_child_task(
                            tracer_of(builder.telemetry),
                            summarize_result(llm, definition, call, result, builder.retries),
                        )
                    summarizing[call.call_id] = made[key]
        raise ProviderError(
            "tool_rounds_exhausted",
            f"The model still asked for tools after {limits.max_model_turns} calls"
            if final is None
            else f"The agent gave no valid answer in its {limits.max_model_turns} turns",
        )
    finally:  # a summary no request will carry: the run ended
        for task in made.values():
            task.cancel()


def _user(text: str, tool: str) -> Message:
    """What KHAI tells an agent about its final ``tool``."""
    return Message(role=Role.USER, content=text.format(tool=tool))


def _cut_off(turn: LLMTurn) -> bool:
    """Whether ``turn`` is a final answer the output limit stopped mid-way."""
    return turn.finish_reason is FinishReason.MAX_TOKENS and not turn.tool_calls and bool(turn.text.strip())


def _continued(parts: list[LLMTurn]) -> tuple[Message, ...]:
    """The cut-off ``parts`` of the answer so far, each followed by the request to continue it."""
    return tuple(
        message
        for part in parts
        for message in (part.as_message(), Message(role=Role.USER, content=CONTINUE_ANSWER))
    )


def _joined(parts: list[LLMTurn], last: LLMTurn) -> LLMTurn:
    """One answer of the cut-off ``parts`` and the ``last`` turn that continued them: their texts in order,
    the last turn's finish, the summed output tokens."""
    outputs = [turn.usage.output_tokens for turn in (*parts, last)]
    usage = replace(
        last.usage,
        output_tokens=sum(outputs) if all(count is not None for count in outputs) else None,
        reasoning_output_tokens=None,
    )
    return replace(last, text="".join(turn.text for turn in (*parts, last)), usage=usage)


async def _generate(
    llm: LLMPort, request: LLMRequest, timeout_seconds: float, retries: RetryPolicy
) -> LLMTurn:
    """One model call, each attempt within ``timeout_seconds`` (``model_timeout``); a rate-limited
    or overloaded endpoint is retried as ``retries`` says (``khai.core.llm.retry``: exponential
    backoff, the endpoint's ``Retry-After`` first). Each attempt is logged as ``llm.call`` with its
    duration and token counts (input, of which cached, and output) or its error, each retry as
    ``llm.retry`` and the failure that ends the retries as ``llm.retries_exhausted``, which is then
    raised."""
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
            cached_input_tokens=turn.usage.cached_input_tokens,
            output_tokens=turn.usage.output_tokens,
            tool_calls=[call.name for call in turn.tool_calls] or None,
        )
        return turn

    return await with_retries(attempt, retries, on_retry=notice_logger(_LOGGER, model=model))
