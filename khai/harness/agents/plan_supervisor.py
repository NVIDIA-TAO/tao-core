# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PlanSupervisor: the KHAI plan supervisor agent, which drives an executing plan and acts on the user's
commands about it.

The plan executor wakes it when a gear needs its workflow file, when a step has failed, and when the user
wants the plan changed (``command``). It writes, checks and starts the workflow file of a gear; the workflow
engine runs it. What it does is in ``instructions/plan-supervisor.md`` and in its skills (``khai/skills/``),
which it loads with ``skill_load``: those of ``PROCEDURES`` and those of the gears (``Skills.of_gears``).

Its memory of the plan is its earlier reports, stored with the plan. The state of the plan itself always comes
from its tools. Like every agent's, its long tool results are summarized once it read them
(``khai.harness.context.tool_results``).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.llm import AgentModelConfig, Role
from khai.core.contracts.tools import ToolCall, ToolResult
from khai.core.interfaces.llm import LLMPort
from khai.harness import __version__
from khai.harness.agents.definitions import AgentDefinition, ExecutionLimits
from khai.harness.agents.instructions import PLAN_SUPERVISOR as PLAN_SUPERVISOR_FILE
from khai.harness.agents.instructions import agent_instructions
from khai.harness.agents.plan_tools import SUPERVISOR_TOOLS, TOOL_RULES, plan_tool_refs
from khai.harness.agents.task_agent import AgentRun, TaskAgent
from khai.harness.agents.tool_support import REPORTS_SCHEMA, TEXT_SCHEMA
from khai.harness.context.builder import ContextBuilder
from khai.harness.skills import Skills
from khai.harness.tools.registry import ToolContext
from khai.harness.tools.sandbox import SANDBOX_SKILL, SANDBOX_TOOL_REFS

PLAN_SUPERVISOR = AgentRef(name="khai-plan-supervisor", version=__version__)
SUPERVISE_TASK_NAME = "plan_supervision"
DECIDE = "decide"
COMMAND = "command"
COMMAND_FIELDS = ("command_id", "kind", "text")
# the skills its instructions name; it also has those of the gears (``Skills.of_gears``)
PROCEDURES = ("next-gear", "workflow-yaml", "plan-command")

# A plan supervisor run's task input: ``SuperviseTask.to_input`` and its earlier reports.
TASK_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["instruction", "plan_id", "earlier_reports"],
    "properties": {
        "instruction": {"enum": [DECIDE, COMMAND]},
        "plan_id": TEXT_SCHEMA,
        "command": {
            "type": "object",
            "additionalProperties": False,
            "required": list(COMMAND_FIELDS),
            "properties": {name: TEXT_SCHEMA for name in COMMAND_FIELDS},
        },
        "earlier_reports": REPORTS_SCHEMA,
    },
}


@dataclass(frozen=True)
class SuperviseTask:
    """The structured input of one plan supervisor run: the plan, and the plan command to handle
    (``command_id``, ``kind``, ``text``) or none to decide after a gear."""

    plan_id: str
    command: Mapping[str, Any] | None = None

    def to_input(self) -> dict[str, Any]:
        if self.command is None:
            return {"instruction": DECIDE, "plan_id": self.plan_id}
        return {"instruction": COMMAND, "plan_id": self.plan_id, "command": dict(self.command)}


def plan_supervisor_definition(
    model: AgentModelConfig,
    limits: ExecutionLimits,
    skills: Skills,
    *,
    sandbox: bool = False,
) -> AgentDefinition:
    """The plan supervisor: its agent instructions (``instructions/plan-supervisor.md``), the rules of the
    tools for plans and the index of its skills; its tools (``SUPERVISOR_TOOLS``) and ``skill_load``.
    ``skills`` must hold every one of ``PROCEDURES``. With ``sandbox`` (the gateway has a code sandbox), also
    ``exec_bash``, ``exec_python`` and the ``run-code`` skill."""
    names = (*PROCEDURES, *skills.of_gears())
    definition = AgentDefinition(
        ref=PLAN_SUPERVISOR,
        task_name=SUPERVISE_TASK_NAME,
        instructions=f"{agent_instructions(PLAN_SUPERVISOR_FILE)}\n\n{TOOL_RULES}",
        instruction_role=Role.SYSTEM,
        model=model,
        limits=limits,
        allowed_tools=(*plan_tool_refs(SUPERVISOR_TOOLS), *(SANDBOX_TOOL_REFS if sandbox else ())),
        input_schema=TASK_SCHEMA,
    )
    return skills.add_to(definition, (*names, SANDBOX_SKILL) if sandbox else names)


class PlanSupervisor:
    """Run the plan supervisor (its ``AgentDefinition``) once for a plan. Failures are returned
    in the run, not raised. It is the plan threads' ``PlanAgent``."""

    name = PLAN_SUPERVISOR.name

    def __init__(self, definition: AgentDefinition, llm: LLMPort, builder: ContextBuilder) -> None:
        self._agent = TaskAgent(definition, llm, builder)

    async def run(
        self,
        task: SuperviseTask,
        owner: str,
        earlier_reports: Sequence[str],
        *,
        context: ToolContext | None = None,
    ) -> AgentRun:
        """Act once for ``task`` on ``owner``'s plan, given the earlier reports (oldest first). The tools see
        which plan it is (``ToolContext.handoff``)."""
        context = context or ToolContext(owner=owner)
        context.handoff = task.to_input()
        return await self._agent.run(task, owner, earlier_reports, context.session, context=context)

    async def reconcile(
        self, calls: Sequence[ToolCall], context: ToolContext
    ) -> tuple[ToolResult, ...] | None:
        """The outcomes of the tool calls an interrupted run left pending (``TaskAgent.reconcile``):
        its writes run again with their own ``idempotency_key``, so one that happened returns
        its first response and is not repeated; None when one cannot be known."""
        return await self._agent.reconcile(calls, context)

    async def supervise(
        self,
        owner: str,
        plan_id: str,
        command: Mapping[str, Any] | None,
        earlier_reports: Sequence[str],
        *,
        context: ToolContext | None = None,
    ) -> AgentRun:
        """Act once for the plan: decide after a gear (no ``command``), or handle the plan
        command (its ``command_id``, ``kind`` and ``text`` are passed on)."""
        handled = None if command is None else {key: command[key] for key in COMMAND_FIELDS}
        if context is None:
            return await self.run(SuperviseTask(plan_id, handled), owner, earlier_reports)
        return await self.run(SuperviseTask(plan_id, handled), owner, earlier_reports, context=context)
