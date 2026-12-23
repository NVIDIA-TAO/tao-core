# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ChatHost: what the plan runtime's threads need from the chat thread, and how they call it.

The chat thread (thread 1) owns the chat database and its per-session locks, all bound to its
event loop. The plan scheduler (thread 2) and the plan executor (thread 3) never touch them
directly: they call this host boundary, scheduled on the chat thread's loop with
``asyncio.run_coroutine_threadsafe``. ``ChatService`` (``runtime/engine.py``) is the ChatHost.
"""

from collections.abc import Awaitable, Mapping, Sequence
from typing import Any, Protocol

from khai.harness.agents.task_agent import AgentRun
from khai.harness.planning.ports import PlanAgent


class TurnHandle(Protocol):
    """A running chat turn."""

    def result(self) -> Awaitable[Any]:
        """Wait for the turn to finish."""
        ...


class ChatHost(Protocol):
    """The chat thread's entry points for the plan runtime."""

    async def start_turn(self, session_id: str, text: str) -> TurnHandle:
        """Start an automatic chat turn with ``text``.

        Raises ``NotFoundError`` for an unknown session and ``ConflictError`` while a turn runs.
        """
        ...

    async def post_notice(
        self, session_id: str, text: str, plan_id: str, request_id: str
    ) -> None:
        """Append ``text`` to the session's transcript as a notice about ``plan_id``, with no
        model call.

        ``request_id`` deduplicates a retried delivery of the same notice.
        Raises ``NotFoundError`` for an unknown session and ``ConflictError`` while a turn runs.
        """
        ...

    async def store_agent_run(self, session_id: str, run: AgentRun) -> None:
        """Store an agent run made outside any chat turn as the agent's own invocation.

        Raises ``NotFoundError`` when the session, or the run that created the plan, is unknown.
        """
        ...

    async def supervise_agent(
        self,
        session_id: str,
        agent: PlanAgent,
        plan_id: str,
        command: Mapping[str, Any] | None,
        earlier_reports: Sequence[str],
    ) -> AgentRun:
        """Run a plan agent with durable checkpoints on the chat event loop.

        Refuse replay of an unfinished invocation for this plan; uncertain effects
        require explicit reconciliation rather than a fresh automated attempt.
        """
        ...
