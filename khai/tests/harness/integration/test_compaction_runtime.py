# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Original histories and summaries survive the actual SQLite coordination boundary.

These provider-boundary tests run when the sibling integrations test dependency is
installed; the harness production package does not import a concrete provider.
"""

import asyncio
import json
from types import SimpleNamespace

import pytest

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.invocations import AgentPhase
from khai.core.contracts.llm import (
    AgentModelConfig,
    FinishReason,
    LLMRequest,
    LLMTurn,
    Message,
    ModelCapabilities,
    ModelRef,
    Role,
    TokenUsage,
)
from khai.core.contracts.scope import AccessScope
from khai.core.contracts.tools import ToolCall, ToolDefinition
from khai.core.errors import ProviderError
from khai.core.telemetry import TelemetryRecorder, observe
from khai.harness.agents.definitions import AgentDefinition, ExecutionLimits
from khai.harness.agents.intake import IntakeAgent
from khai.harness.context.builder import ContextBuilder
from khai.harness.context.checkpoints import CheckpointPersistenceError
from khai.harness.context.compaction import SUMMARIZER_INSTRUCTIONS
from khai.harness.context.summaries import CompactionPolicy, ContextSummary
from khai.harness.runtime.engine import ChatService
from khai.harness.sessions.lifecycle import SessionBinding, SessionLifecycle, SessionStores
from khai.harness.tools.dispatcher import ToolDispatcher
from khai.harness.tools.registry import BoundTool, ToolEffect, ToolRegistry

sqlite = pytest.importorskip("khai.integrations.storage.sqlite")
SCOPE = AccessScope(user_id="user", workspace_id="workspace")
GATEWAY = AgentRef(name="intake", version="1")
MODEL = AgentModelConfig(model=ModelRef(provider="test", name="test-model"), max_output_tokens=100)
CAPABILITIES = ModelCapabilities(max_context_tokens=8_000, max_output_tokens=1_000, supports_tools=True)


class FixtureCounter:
    """Deterministic fixture sizes, not a claim of real-provider tokenizer fidelity."""

    def count(self, request):
        return max(1, len(json.dumps(request.to_dict())) // 4)


class Model:
    def __init__(self, respond=None):
        self.requests = []
        self.respond = respond

    async def generate(self, request):
        self.requests.append(request)
        if self.respond is not None:
            return await self.respond(request)
        return LLMTurn(text="acknowledged", finish_reason=FinishReason.END_TURN)


def _definition(*, tools=(), policy=None, gateway=True, name="intake", task_name="chat"):
    return AgentDefinition(
        ref=AgentRef(name=name, version="1"),
        task_name=task_name,
        gateway=gateway,
        instructions=f"Instructions for {name}",
        instruction_role=Role.SYSTEM,
        model=MODEL,
        limits=ExecutionLimits(
            max_model_turns=12,
            max_tool_calls=15,
            max_handoffs=2,
            max_context_tokens=4_000,
            context_reserve_tokens=100,
            model_timeout_seconds=5,
            tool_timeout_seconds=5,
            invocation_timeout_seconds=30,
        ),
        history_messages=100 if gateway else 0,
        allowed_tools=tuple(binding.ref for binding in tools),
        compaction=policy,
    )


def _builder(bindings=(), *, estimated=False):
    return ContextBuilder(
        ToolDispatcher(ToolRegistry(bindings)),
        CAPABILITIES,
        token_counter=None if estimated else FixtureCounter(),
    )


async def _open(path, model, *, bindings=(), policy=None, estimated=False, telemetry=None):
    store = await sqlite.SQLiteAgentStore.open(
        sqlite.SQLiteStoreConfig(path=path, scope=SCOPE, gateway=GATEWAY, busy_timeout_seconds=5)
    )
    sessions = SessionLifecycle(
        SessionStores(
            sessions=store.sessions,
            requests=store.requests,
            invocations=store.invocations,
            exchanges=store.exchanges,
            coordinator=store.coordinator,
        ),
        SessionBinding(scope=SCOPE, gateway=GATEWAY),
    )
    await sessions.create("session")
    builder = _builder(bindings, estimated=estimated)
    builder.telemetry = telemetry
    agent = IntakeAgent(_definition(tools=bindings, policy=policy), model, builder)
    return store, sessions, ChatService(sessions, store.coordinator, agent, telemetry=telemetry)


async def _turn(chat, text="continue"):
    return await (await chat.start_turn("session", text)).result()


async def _states(store, sessions):
    session = await sessions.restore("session")
    return [await store.invocations.load(key) for key in session.invocations]


def _tool_turn(index, name="inspect"):
    return LLMTurn(
        text="",
        finish_reason=FinishReason.TOOL_USE,
        tool_calls=(ToolCall(call_id=f"call-{index}", name=name, arguments={}),),
    )


def _binding(handler, name="inspect"):
    return BoundTool(
        definition=ToolDefinition(
            name=name,
            version="1",
            description="Inspect fixture",
            input_schema={"type": "object", "additionalProperties": False},
        ),
        handler=handler,
        effect=ToolEffect.READ_ONLY,
    )


@pytest.mark.parametrize("estimated", [False, True])
def test_summary_is_saved_before_model_failure_and_restored_after_reopening(tmp_path, estimated):
    async def scenario():
        path = tmp_path / "agent.db"
        plain = Model()
        store, sessions, chat = await _open(path, plain)
        for index in range(8):
            await _turn(
                chat, f"Requirement {index}: keep KPI 0.9 and budget 120 minutes. " + "x" * 1_800
            )
        original = (await sessions.restore("session")).transcript
        await chat.close()
        policy = CompactionPolicy(trigger_ratio=0.65, target_ratio=0.45, max_output_tokens=200)
        summaries = []

        async def fail_after_summary(request):
            if request.messages[0].content == SUMMARIZER_INSTRUCTIONS:
                summaries.append(request)
                return LLMTurn(
                    text="Requirements: keep KPI 0.9 and budget 120 minutes. Reference: history.",
                    finish_reason=FinishReason.END_TURN,
                )
            # Summary has crossed the persistence boundary before this model call.
            active = (await _states(store, sessions))[-1]
            assert active.checkpoint.state["history_summary"]["text"].startswith("Requirements:")
            raise ProviderError("offline", "Model unavailable")

        store, sessions, chat = await _open(
            path, Model(fail_after_summary), policy=policy, estimated=estimated
        )
        with pytest.raises(ProviderError, match="Model unavailable"):
            await _turn(chat)
        saved = (await _states(store, sessions))[-1]
        assert saved.is_terminal
        summary = ContextSummary.from_dict(saved.checkpoint.state["history_summary"])
        assert summary.source_count < len(original)
        assert (await sessions.restore("session")).transcript[: len(original)] == original
        assert summaries
        await chat.close()
        restored_model = Model()
        store, sessions, chat = await _open(path, restored_model, policy=policy, estimated=estimated)
        await _turn(chat, "what is the budget?")
        assert len(restored_model.requests) == 1
        messages = restored_model.requests[0].messages
        assert any(
            "120 minutes" in item.content and "context_summary" in item.content for item in messages
        )
        assert not any(item.content == SUMMARIZER_INSTRUCTIONS for item in messages)
        restored = (await _states(store, sessions))[-1]
        assert restored.checkpoint.state["history_summary"] == saved.checkpoint.state["history_summary"]
        assert (await sessions.restore("session")).transcript[: len(original)] == original
        await chat.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("estimated", [False, True])
def test_active_summary_keeps_every_original_tool_result_and_persists_pending_before_effect(
    tmp_path, estimated
):
    async def scenario():
        seen = []
        rounds = 0
        summary_requests = []

        async def inspect(arguments, context):
            active = (await _states(store, sessions))[-1]
            assert active.key.invocation_id == context.invocation_id
            assert active.checkpoint.phase is AgentPhase.AWAITING_TOOLS
            assert active.checkpoint.pending_calls[0].call_id == f"call-{len(seen) + 1}"
            seen.append(context.invocation_id)
            return {"evidence_id": f"source-{len(seen)}", "content": "z" * 3_000}

        async def respond(request):
            nonlocal rounds
            if request.messages[0].content == SUMMARIZER_INSTRUCTIONS:
                summary_requests.append(request)
                return LLMTurn(
                    text="Results: inspected sources; original evidence references retained.",
                    finish_reason=FinishReason.END_TURN,
                )
            rounds += 1
            if rounds <= 6:
                return _tool_turn(rounds)
            active = (await _states(store, sessions))[-1]
            assert active.checkpoint.state["exchange_summary"] is not None
            assert len(active.messages) == 13
            return LLMTurn(text="done", finish_reason=FinishReason.END_TURN)

        binding = _binding(inspect)
        policy = CompactionPolicy(trigger_ratio=0.65, target_ratio=0.45, max_output_tokens=200)
        model = Model(respond)
        store, sessions, chat = await _open(
            tmp_path / "active.db", model, bindings=(binding,), policy=policy, estimated=estimated
        )
        await _turn(chat)
        saved = (await _states(store, sessions))[-1]
        assert saved.is_terminal and not saved.checkpoint.pending_calls
        assert len(saved.messages) == 14
        assert len([item for item in saved.messages if item.role is Role.TOOL]) == 6
        assert all(
            "z" * 3_000 in json.dumps(item.to_dict())
            for item in saved.messages
            if item.role is Role.TOOL
        )
        assert summary_requests and len(seen) == 6
        summary = ContextSummary.from_dict(saved.checkpoint.state["exchange_summary"])
        summary.validate_source(
            saved.messages[1:-1],
            saved.key.session,
            saved.agent,
            saved.checkpoint.state["config_fingerprint"],
            saved.key.invocation_id,
            saved.model.model,
        )
        await chat.close()

    asyncio.run(scenario())


def test_interrupted_tool_remains_pending_and_is_not_replayed_on_restore(tmp_path):
    async def scenario():
        entered = asyncio.Event()
        calls = []

        async def blocked(arguments, context):
            calls.append(context.invocation_id)
            entered.set()
            await asyncio.Event().wait()

        async def respond(request):
            return _tool_turn(1)

        binding = _binding(blocked)
        path = tmp_path / "pending.db"
        store, sessions, chat = await _open(path, Model(respond), bindings=(binding,))
        handle = await chat.start_turn("session", "go")
        await asyncio.wait_for(entered.wait(), 2)
        await chat.close()
        with pytest.raises(asyncio.CancelledError):
            await handle.result()
        saved = (await _states(store, sessions))[-1]
        assert saved.checkpoint.phase is AgentPhase.AWAITING_TOOLS
        assert saved.checkpoint.pending_calls[0].call_id == "call-1"
        assert len(saved.messages) == 2 and saved.completion is None
        replacement = Model()
        store, sessions, chat = await _open(path, replacement, bindings=(binding,))
        restored = (await _states(store, sessions))[-1]
        assert restored == saved
        assert len(calls) == 1 and replacement.requests == []
        await chat.close()

    asyncio.run(scenario())


def test_failed_checkpoint_blocks_tool_effect_and_keeps_original_pending_record(tmp_path):
    async def scenario():
        effects = []

        async def effect(arguments, context):
            effects.append(context.invocation_id)
            return {}

        async def respond(request):
            return _tool_turn(1)

        store, sessions, chat = await _open(
            tmp_path / "commit.db", Model(respond), bindings=(_binding(effect),)
        )
        coordinator = chat._runtime

        class FailingCoordinator:
            async def commit(self, batch):
                if any(item.checkpoint.pending_calls for item in batch.invocations):
                    raise OSError("disk unavailable")
                return await coordinator.commit(batch)

            async def get_commit(self, *arguments):
                return await coordinator.get_commit(*arguments)

        chat._runtime = FailingCoordinator()
        with pytest.raises(CheckpointPersistenceError):
            await _turn(chat)
        assert effects == []
        saved = (await _states(store, sessions))[-1]
        assert not saved.is_terminal and saved.completion is None
        assert saved.checkpoint.phase is AgentPhase.AWAITING_MODEL
        await chat.close()

    asyncio.run(scenario())


def test_tool_limit_preserves_unexecuted_calls_in_nonterminal_checkpoint(tmp_path):
    async def scenario():
        async def effect(arguments, context):
            raise AssertionError("Limit must prevent this effect")

        async def respond(request):
            return LLMTurn(
                text="",
                finish_reason=FinishReason.TOOL_USE,
                tool_calls=tuple(
                    ToolCall(call_id=f"call-{i}", name="inspect", arguments={}) for i in range(16)
                ),
            )

        store, sessions, chat = await _open(
            tmp_path / "limit.db", Model(respond), bindings=(_binding(effect),)
        )
        with pytest.raises(ProviderError, match="more than 15"):
            await _turn(chat)
        saved = (await _states(store, sessions))[-1]
        assert saved.checkpoint.phase is AgentPhase.AWAITING_TOOLS
        assert len(saved.checkpoint.pending_calls) == 16
        assert saved.checkpoint.state["failure"]["code"] == "tool_calls_exhausted"
        assert (await sessions.restore("session")).transcript[-1].role is Role.ASSISTANT
        await chat.close()

    asyncio.run(scenario())


class UsageModel(Model):
    """Scripted provider that publishes the production provider's measured-usage event contract."""

    def __init__(self, recorder, respond):
        super().__init__(respond)
        self.recorder = recorder

    async def generate(self, request):
        with observe(
            self.recorder, "llm.call", component="model_provider", category="llm",
            attributes={"model_request_id": request.request_id},
        ) as observation:
            observation.measurements.update(input_tokens=None, output_tokens=None)
            turn = await super().generate(request)
            observation.measurements.update(
                input_tokens=turn.usage.input_tokens, output_tokens=turn.usage.output_tokens,
                cached_input_tokens=turn.usage.cached_input_tokens,
                reasoning_output_tokens=turn.usage.reasoning_output_tokens,
            )
            return turn


def test_turn_telemetry_totals_include_tool_iterations_delegation_and_compaction(tmp_path):
    async def scenario():
        events = []
        recorder = TelemetryRecorder(SimpleNamespace(emit=events.append), SCOPE)
        rounds = 0
        delegated = 0
        summaries = 0

        async def inspect(arguments, context):
            nonlocal delegated
            delegated += 1
            request = LLMRequest(
                request_id=f"delegated-{delegated}", model=MODEL,
                messages=(
                    Message(role=Role.SYSTEM, content="delegated"),
                    Message(role=Role.USER, content="inspect"),
                ),
            )
            await asyncio.create_task(model.generate(request))
            return {"evidence_id": f"source-{delegated}", "content": "z" * 3_000}

        async def respond(request):
            nonlocal rounds, summaries
            instructions = request.messages[0].content
            if instructions == SUMMARIZER_INSTRUCTIONS:
                summaries += 1
                return LLMTurn(
                    text="Inspected sources; retain evidence references.",
                    finish_reason=FinishReason.END_TURN,
                    usage=TokenUsage(input_tokens=40, output_tokens=4),
                )
            if instructions == "delegated":
                return LLMTurn(
                    text="found", finish_reason=FinishReason.END_TURN,
                    usage=TokenUsage(input_tokens=3, output_tokens=1),
                )
            rounds += 1
            usage = TokenUsage(
                input_tokens=10, output_tokens=5, cached_input_tokens=2, reasoning_output_tokens=1
            )
            if rounds <= 6:
                return LLMTurn(
                    text="", finish_reason=FinishReason.TOOL_USE,
                    tool_calls=(ToolCall(call_id=f"call-{rounds}", name="inspect", arguments={}),),
                    usage=usage,
                )
            return LLMTurn(text="done", finish_reason=FinishReason.END_TURN, usage=usage)

        model = UsageModel(recorder, respond)
        _, _, chat = await _open(
            tmp_path / "turn-usage.db", model, bindings=(_binding(inspect),), telemetry=recorder,
            policy=CompactionPolicy(trigger_ratio=0.65, target_ratio=0.45, max_output_tokens=200),
        )
        try:
            await _turn(chat)
        finally:
            await chat.close()
        assert rounds == 7 and delegated == 6 and summaries > 0
        completed = [event for event in events if event.event_name == "turn.completed"]
        calls = [event for event in events if event.event_name == "llm.call"]
        assert len(completed) == 1 and len(calls) == rounds + delegated + summaries
        event = completed[0]
        assert event.measurements["input_tokens"] == 10 * rounds + 3 * delegated + 40 * summaries
        assert event.measurements["output_tokens"] == 5 * rounds + delegated + 4 * summaries
        assert event.measurements["llm_calls"] == len(calls)
        assert event.attributes["usage_complete"] is True
        assert all(
            call.session_id == event.session_id and call.request_id == event.request_id for call in calls
        )
        assert recorder.failed_events == 0

    asyncio.run(scenario())


def test_concurrent_chat_turns_report_their_own_usage(tmp_path):
    async def scenario():
        events = []
        recorder = TelemetryRecorder(SimpleNamespace(emit=events.append), SCOPE)
        release = asyncio.Event()
        entered = 0

        async def respond(request):
            nonlocal entered
            entered += 1
            if entered == 2:
                release.set()
            await release.wait()
            tokens = int(request.messages[-1].content)
            return LLMTurn(
                text="done", finish_reason=FinishReason.END_TURN,
                usage=TokenUsage(input_tokens=tokens, output_tokens=2),
            )

        _, sessions, chat = await _open(
            tmp_path / "concurrent.db", UsageModel(recorder, respond), telemetry=recorder
        )
        await sessions.create("second")
        try:
            first = await chat.start_turn("session", "7")
            second = await chat.start_turn("second", "70")
            await asyncio.gather(first.result(), second.result())
        finally:
            await chat.close()
        turns = {event.session_id: event for event in events if event.event_name == "turn.completed"}
        assert turns["session"].measurements["input_tokens"] == 7
        assert turns["second"].measurements["input_tokens"] == 70
        assert all(event.measurements["llm_calls"] == 1 for event in turns.values())
        assert recorder.failed_events == 0

    asyncio.run(scenario())


@pytest.mark.parametrize("cancel", [False, True])
def test_failed_or_cancelled_turn_exposes_known_usage_and_missing_call_counts(tmp_path, cancel):
    async def scenario():
        events = []
        recorder = TelemetryRecorder(SimpleNamespace(emit=events.append), SCOPE)
        entered = asyncio.Event()
        rounds = 0

        async def inspect(arguments, context):
            return {"found": True}

        async def respond(request):
            nonlocal rounds
            rounds += 1
            if rounds == 1:
                return LLMTurn(
                    text="", finish_reason=FinishReason.TOOL_USE,
                    tool_calls=(ToolCall(call_id="one", name="inspect", arguments={}),),
                    usage=TokenUsage(input_tokens=11, output_tokens=3),
                )
            entered.set()
            if cancel:
                await asyncio.Event().wait()
            raise ProviderError("provider_timeout", "Provider unavailable")

        _, _, chat = await _open(
            tmp_path / "failed.db", UsageModel(recorder, respond),
            bindings=(_binding(inspect),), telemetry=recorder,
        )
        try:
            pending = await chat.start_turn("session", "inspect")
            await entered.wait()
            if cancel:
                await chat.close()
            with pytest.raises(asyncio.CancelledError if cancel else ProviderError):
                await pending.result()
        finally:
            await chat.close()
        event = next(event for event in events if event.event_name == "turn.completed")
        assert event.outcome == ("cancelled" if cancel else "failure")
        assert event.measurements["llm_calls"] == 2
        assert event.measurements["input_tokens"] is None and event.measurements["output_tokens"] is None
        assert event.measurements["known_input_tokens"] == 11
        assert event.measurements["known_output_tokens"] == 3
        assert event.measurements["llm_calls_missing_input_tokens"] == 1
        assert event.measurements["llm_calls_missing_output_tokens"] == 1
        assert event.attributes["usage_complete"] is False
        assert recorder.failed_events == 0

    asyncio.run(scenario())


SUPERVISOR = AgentRef(name="plan-supervisor", version="1")


def _stopped_supervisor_run(turn, supervisor_messages):
    """A plan-supervisor run about plan-1, a child of ``turn``, that stopped unfinished (its gateway
    stopped), with ``supervisor_messages`` as its history."""
    from khai.core.contracts.exchanges import AgentTask
    from khai.core.contracts.invocations import AgentCheckpoint, InvocationState
    from khai.core.contracts.llm import pending_tool_calls
    from khai.core.contracts.scope import InvocationKey
    from khai.harness.agents.plan_supervisor import SUPERVISE_TASK_NAME

    pending = pending_tool_calls(supervisor_messages)
    return InvocationState(
        key=InvocationKey(session=turn.key.session, invocation_id="stopped"),
        request_id=turn.request_id,
        task_id=turn.task_id,
        task=AgentTask(name=SUPERVISE_TASK_NAME, input={"plan_id": "plan-1"}),
        model=MODEL,
        checkpoint=AgentCheckpoint(
            active_agent=SUPERVISOR,
            phase=AgentPhase.AWAITING_TOOLS if pending else AgentPhase.AWAITING_MODEL,
            pending_calls=pending,
            state={},
        ),
        messages=supervisor_messages,
        parent=turn.key,
    )


class Supervisor:
    """A plan supervisor whose runs report at once."""

    def __init__(self):
        self.runs = 0

    async def supervise(self, session_id, plan_id, command, earlier_reports, context=None):
        from khai.harness.agents.plan_supervisor import SUPERVISE_TASK_NAME
        from khai.harness.agents.task_agent import AgentRun

        self.runs += 1
        task = SimpleNamespace(plan_id=plan_id, to_input=lambda: {"plan_id": plan_id})
        messages = (Message(role=Role.USER, content="{}"), Message(role=Role.ASSISTANT, content="done"))
        return AgentRun(
            agent=SUPERVISOR,
            task_name=SUPERVISE_TASK_NAME,
            task=task,
            model=MODEL,
            fingerprint="supervisor",
            messages=messages,
            report="done",
        )


async def _with_stopped_run(tmp_path, supervisor_messages):
    """A session with a supervisor run about plan-1 that stopped unfinished."""
    from dataclasses import replace

    from khai.core.contracts.runtime import RuntimeCommit

    store, sessions, service = await _open(tmp_path / "khai.db", Model())
    await (await service.start_turn("session", "fine-tune")).result()
    session = await sessions.restore("session")
    turn = await store.invocations.load(session.invocations[-1])  # the plan's origin, as its parent
    stopped = _stopped_supervisor_run(turn, supervisor_messages)
    await service._commit(
        RuntimeCommit(
            commit_id="seed",
            session=replace(session, invocations=(*session.invocations, stopped.key)),
            invocations=(stopped,),
            exchanges=(service._assignment(turn, stopped),),  # as its first checkpoint commits it
        )
    )
    return store, service, stopped


def test_a_plan_supervisor_run_stopped_with_no_call_pending_is_closed_and_a_new_run_starts(tmp_path):
    """Every effect the stopped run caused has its result recorded, so nothing is uncertain: it is closed
    as interrupted (its history kept) and the plan gets a new supervisor run, instead of waiting forever."""

    async def scenario():
        store, service, stopped = await _with_stopped_run(
            tmp_path, (Message(role=Role.USER, content='{"plan_id": "plan-1"}'),)
        )
        supervisor = Supervisor()
        run = await service.supervise_agent("session", supervisor, "plan-1", None, [])
        closed = await store.invocations.load(stopped.key)
        assert (supervisor.runs, run.report) == (1, "done")
        assert closed.is_terminal and closed.messages == stopped.messages
        assert closed.checkpoint.state["failure"]["code"] == "agent_interrupted"

    asyncio.run(scenario())


def test_a_plan_supervisor_run_stopped_with_a_call_pending_still_needs_reconciliation(tmp_path):
    """A pending call may have had its effect: the run is not closed and no new run starts."""
    from khai.core.errors import ConflictError

    async def scenario():
        call = ToolCall(call_id="call-1", name="finish", arguments={})
        messages = (
            Message(role=Role.USER, content='{"plan_id": "plan-1"}'),
            Message(role=Role.ASSISTANT, content="", tool_calls=(call,)),
        )
        store, service, stopped = await _with_stopped_run(tmp_path, messages)
        supervisor = Supervisor()
        with pytest.raises(ConflictError) as refused:
            await service.supervise_agent("session", supervisor, "plan-1", None, [])
        kept = await store.invocations.load(stopped.key)
        assert (refused.value.code, supervisor.runs, kept.is_terminal) == (
            "agent_reconciliation_required",
            0,
            False,
        )

    asyncio.run(scenario())


def test_post_notice_appends_it_without_a_model_call_and_dedups_a_retry(tmp_path):
    """A plan-runtime notice lands in the transcript as a user-role ``notice`` naming its plan —
    no invocation, no model call; the same request id is delivered once."""
    from khai.core.errors import NotFoundError

    async def scenario():
        model = Model()
        store, sessions, chat = await _open(tmp_path / "agent.db", model)
        text = "[automatic] Plan plan-1 was submitted for execution."

        await chat.post_notice("session", text, "plan-1", "plan-notice-plan-1-submitted-plan")

        (message,) = (await sessions.restore("session")).transcript
        assert (message.role, message.content, message.kind, message.plan_id) == (
            Role.USER,
            text,
            "notice",
            "plan-1",
        )
        assert model.requests == []
        await chat.post_notice("session", text, "plan-1", "plan-notice-plan-1-submitted-plan")
        assert len((await sessions.restore("session")).transcript) == 1
        with pytest.raises(NotFoundError):
            await chat.post_notice("missing", text, "plan-1", "notice-0")
        await chat.close()

    asyncio.run(scenario())


def test_post_notice_is_refused_while_a_turn_runs(tmp_path):
    from khai.core.errors import ConflictError

    async def scenario():
        started, release = asyncio.Event(), asyncio.Event()

        async def wait(request):
            started.set()
            await release.wait()
            return LLMTurn(text="done", finish_reason=FinishReason.END_TURN)

        store, sessions, chat = await _open(tmp_path / "agent.db", Model(wait))

        handle = await chat.start_turn("session", "hi")
        await started.wait()
        with pytest.raises(ConflictError) as busy:
            await chat.post_notice("session", "[automatic] Plan plan-1 ended.", "plan-1", "notice-2")
        assert busy.value.info.code == "turn_in_progress"

        release.set()
        await handle.result()
        await chat.post_notice("session", "[automatic] Plan plan-1 ended.", "plan-1", "notice-2")
        assert (await sessions.restore("session")).transcript[-1].content == (
            "[automatic] Plan plan-1 ended."
        )
        await chat.close()

    asyncio.run(scenario())


def test_the_request_view_keeps_only_the_latest_notice_per_plan(tmp_path):
    """The agent's history shows notices as ``[automatic]`` user text: only the latest notice of
    each plan, and none once the user has spoken past it; the transcript keeps them all."""

    async def scenario():
        model = Model()
        store, sessions, chat = await _open(tmp_path / "agent.db", model)
        await chat.post_notice("session", "[automatic] Plan plan-1 submitted.", "plan-1", "n-1")
        await chat.post_notice("session", "[automatic] Plan plan-1 stage ended.", "plan-1", "n-2")
        await chat.post_notice("session", "[automatic] Plan plan-2 submitted.", "plan-2", "n-3")

        await _turn(chat, "hi")

        contents = [m.content for m in model.requests[-1].messages]
        assert "[automatic] Plan plan-1 submitted." not in contents  # superseded by its plan's next
        assert "[automatic] Plan plan-1 stage ended." in contents
        assert "[automatic] Plan plan-2 submitted." in contents

        await _turn(chat, "and now?")

        contents = [m.content for m in model.requests[-1].messages]
        assert "[automatic] Plan plan-1 stage ended." not in contents  # older than the user's reply
        assert "[automatic] Plan plan-2 submitted." not in contents
        assert len((await sessions.restore("session")).transcript) == 7  # storage keeps them all
        await chat.close()

    asyncio.run(scenario())
