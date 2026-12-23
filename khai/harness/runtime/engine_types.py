# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The chat wire types and small helpers ``ChatService`` and its section mixins share:
the event/result records, the channel a turn streams through, its handle and the state helpers."""

import asyncio
import logging
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.invocations import (
    InvocationState,
)
from khai.core.contracts.llm import Role
from khai.core.contracts.sessions import ConversationMessage
from khai.core.errors import (
    KhaiError,
)
from khai.harness.agents.cv_agent import CV_TASK_NAME
from khai.harness.agents.plan_supervisor import SUPERVISE_TASK_NAME
from khai.harness.agents.task_agent import AgentRun
from khai.harness.context.checkpoints import LoopCheckpoint
from khai.harness.planning.manager import AUTOMATIC_PREFIX, without_raw_error
from khai.harness.tools.loop import ToolLoopResult

API_VERSION = 1  # wire version of the chat events and replies
CHAT_STATE_VERSION = 2  # layout of AgentCheckpoint.state written by this service (2: history_window, context)
AGENT_STATE_VERSION = 2  # layout of a CV agent or plan supervisor invocation's AgentCheckpoint.state
AGENT_TASK_NAMES = (CV_TASK_NAME, SUPERVISE_TASK_NAME)
MAX_USER_TEXT_CHARS = 32_000
_LOGGER = logging.getLogger(__name__)
_END = object()


@dataclass(frozen=True, kw_only=True)
class ChatEvent:
    """One server-sent event: ``accepted``, then ``message`` or ``error``, then ``done``."""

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

    async def events(
        self, keepalive_seconds: float | None = None
    ) -> AsyncIterator[ChatEvent]:
        """Yield events in order until the turn ends; after ``keepalive_seconds`` without one, a
        ``keepalive`` placeholder that keeps the client waiting instead of timing out."""
        while True:
            try:
                item = (
                    await asyncio.wait_for(self._channel.get(), keepalive_seconds)
                    if keepalive_seconds is not None
                    else await self._channel.get()
                )
            except TimeoutError:
                yield ChatEvent(name="keepalive", data={"api_version": API_VERSION})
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
    content = without_raw_error(message.content)
    return message if content == message.content else replace(message, content=content)


def _request_view(transcript: Sequence[ConversationMessage]) -> tuple[ConversationMessage, ...]:
    """The transcript as the gateway agent's request sees it: every message as ``_as_agent_reads``
    gives it, and a notice (``kind`` ``"notice"``) as user-role text prefixed ``[automatic]``. Of
    one plan's notices only the latest is kept, and none older than a later user message — the
    storage keeps them all; the notice was already told (or the user replied past it)."""
    last_user = max(
        (
            index
            for index, message in enumerate(transcript)
            if message.kind == "message" and message.role is Role.USER
        ),
        default=-1,
    )
    latest_notice = {
        message.plan_id: index
        for index, message in enumerate(transcript)
        if message.kind == "notice"
    }
    kept = []
    for index, message in enumerate(transcript):
        if message.kind == "notice":
            if index != latest_notice[message.plan_id] or index < last_user:
                continue
            content = message.content
            if not content.startswith(AUTOMATIC_PREFIX):
                content = f"{AUTOMATIC_PREFIX} {content}"
            message = replace(message, content=content)
        kept.append(_as_agent_reads(message))
    return tuple(kept)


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
