# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the plan threads (the plan scheduler and the project supervisor) drive plans through.

They know no domain: the plans' store and rules are a ``PlanBackend`` (for CV,
``khai.harness.cv.loop.backend.CvPlanBackend`` over the khai.cv actions, or
``khai.harness.workflow.plans.backend.WorkflowPlanBackend`` for plans that run as workflows), and the agent
woken for a plan's decisions and plan commands is a ``PlanAgent`` (for CV, the plan supervisor). Plans that
need more than calls of the backend to go on have a ``PlanDriver``.
"""

from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from khai.harness.agents.task_agent import AgentRun
from khai.harness.tools.registry import ToolContext


class PlanBackend(Protocol):
    """The plans' store and rules. Blocking calls (the scheduler calls them on its thread, the
    project supervisor on a worker thread); a refusal raises ``KhaiError``."""

    def queue(self) -> Mapping[str, Any]:
        """Every owner's plans: ``queued``, ``executing``, ``commands``, ``resuming`` (failed plans
        the scheduler resumes by itself: ``owner``, ``plan_id``, ``resume_at`` and whether it has come,
        ``due``) and ``to_report`` (items with ``owner``, ``plan_id``, ``event``, an optional ``ref``,
        the ``text`` the user is told and an optional ``raw_error``, shown to the user as it is but
        kept out of the gateway agent's later turns). An executing plan may carry ``remaining_seconds``
        and a queued one ``expected_seconds``: how much longer it is expected to run, or how long once
        started (None or absent: not known); the scheduler's wait estimates read them."""
        ...

    def start(self, owner: str, plan_id: str, executor: str) -> Mapping[str, Any]:
        """Start a queued plan, leased to ``executor``."""
        ...

    def status(self, owner: str, plan_id: str, lease: str | None = None) -> Mapping[str, Any]:
        """The plan's view (``commands``, ``next``); with ``lease``, take or renew that lease
        (``plan_leased`` when another executor holds it)."""
        ...

    def runs(self, owner: str, plan_id: str, last: int) -> Sequence[str]:
        """The plan agent's last ``last`` reports about the plan, oldest first."""
        ...

    def record_run(self, owner: str, plan_id: str, run: Mapping[str, Any]) -> Mapping[str, Any]:
        """Store an agent's report about the plan; with ``command_id``, the plan command is handled."""
        ...

    def reported(self, owner: str, plan_id: str, event: str, ref: str | None = None) -> Mapping[str, Any]:
        """Record that the user was told about a ``to_report`` item: its ``event`` and ``ref``
        (opaque, as the item carries it)."""
        ...

    def resume(self, owner: str, plan_id: str, idempotency_key: str) -> Mapping[str, Any]:
        """Resume, by itself, a failed plan whose ``resuming`` item is due; ``ConflictError`` when
        it no longer waits for that (resumed or stopped meanwhile, or replaced)."""
        ...


class PlanDriver(Protocol):
    """What keeps started plans going, on threads of its own (for workflows,
    ``khai.harness.workflow.plans.driver.PlanDriver``)."""

    def start(self) -> None:
        """Start, and go on with what an earlier gateway has left."""
        ...

    def stop(self, timeout: float) -> None:
        """Stop within ``timeout`` seconds, for good. What runs outside the gateway goes on."""
        ...


class PlanAgent(Protocol):
    """The agent woken for a plan: after a stage ends (no command) or for a plan command."""

    name: str

    async def supervise(
        self,
        owner: str,
        plan_id: str,
        command: Mapping[str, Any] | None,
        earlier_reports: Sequence[str],
        *,
        context: ToolContext | None = None,
    ) -> AgentRun:
        """Act once for the plan; failures are returned in the run, not raised.

        An agent may also have ``reconcile(calls, context)``: the results of the tool calls an earlier
        run left pending when its gateway stopped, or None when one cannot be known. Without it such a
        run is never closed (``agent_reconciliation_required``)."""
        ...
