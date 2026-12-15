# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PlanSupervisor: the KHAI plan supervisor agent, which drives an executing plan and acts on the
user's commands about it.

The plan executor wakes it for two reasons:

- ``decide``: a gear stage ended (the plan's ``next`` is ``decide``). It reads the plan's status,
  judges the latest stage against its targets and runs one decision: the next teacher
  (``propose``), the Model Gear (``model-gear``) or the end of the plan (``finish``); each
  decision writes the plan's next revision. When the plan ends, its report is the final report
  that Intake gives the user.
- ``command``: the user told Intake to change or stop the plan (a plan command, ``next`` is
  ``command``). It replaces the plan with one that has the change (``replan``) or stops it
  (``stop``); its report is what Intake tells the user.

Its memory of the plan is its earlier reports, stored with the plan (the ``runs`` action); the
plan state itself always comes from the khai.cv tools. Decisions inside a gear (gap analysis,
mining rounds, NAS candidates) will be added here as the gears ask for them.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.llm import AgentModelConfig, Role
from khai.core.interfaces.llm import LLMPort
from khai.harness import __version__
from khai.harness.agents.definitions import AgentDefinition, ExecutionLimits, ToolRef
from khai.harness.agents.khai_cv_tool import (
    PLAN_SUPERVISOR_ROLE,
    REPORTS_SCHEMA,
    TEXT_SCHEMA,
    khai_cv_instructions,
    khai_cv_tool_refs,
)
from khai.harness.agents.knowledge_tools import KNOWLEDGE_TOOL_RULES
from khai.harness.agents.task_agent import AgentRun, TaskAgent
from khai.harness.context.builder import ContextBuilder
from khai.harness.tools.registry import ToolContext

PLAN_SUPERVISOR = AgentRef(name="khai-plan-supervisor", version=__version__)
SUPERVISE_TASK_NAME = "plan_supervision"
DECIDE = "decide"
COMMAND = "command"
COMMAND_FIELDS = ("command_id", "kind", "text")

PLAN_SUPERVISOR_RULES = """\
You are the KHAI plan supervisor. You drive one fine-tune plan through its gears and act on the
user's commands about it with the khai-cv tools, following your instructions below.

You are woken with a JSON task: `instruction`, the `plan_id`, the `command` (with `command`) and
your `earlier_reports` for this plan, oldest first.

- `decide`: a gear stage ended. Read the plan's status; when `next` is `decide`, judge the latest
  stage and run the matching decision action; when it is `wait`, `queued` or `done`, change
  nothing. Make at most one decision per wake-up, then end with your report: the plan executor
  wakes you again when the next stage ends, even if a later `status` already shows it.
- `command`: the user commanded a change or a stop of the plan (`command.kind`, and
  `command.text` in Intake's words). Handle only this plan command (step 3, "Handle the user's plan
  command", below), even when a decision is also due: it is handled after.

You never talk to the user and never ask questions. End with a short report:

- after a `command`: what you did (the new plan id and the change, or the plan's status after
  the stop) or why you could not, and, when the command lacks something, start with
  `Needs from the user:` followed by exactly what is missing, in plain words;
- when the plan ends (step 7, "When the plan ends", below): the final report that Intake gives the
  user, complete: the model to deploy and its checkpoint, what it measured against every target
  and the GPU hours used; or, when nothing fits, what each teacher measured and what the user
  could change. Never shorten it to one line;
- otherwise: what the latest stage measured against its targets, what you did and why, and the
  plan's status and `next` after your action.
"""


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
    (``command_id``, ``kind``, ``text``) or none to decide after a gear stage."""

    plan_id: str
    command: Mapping[str, Any] | None = None

    def to_input(self) -> dict[str, Any]:
        if self.command is None:
            return {"instruction": DECIDE, "plan_id": self.plan_id}
        return {"instruction": COMMAND, "plan_id": self.plan_id, "command": dict(self.command)}


def plan_supervisor_definition(
    model: AgentModelConfig, limits: ExecutionLimits, knowledge_tools: tuple[ToolRef, ...] = ()
) -> AgentDefinition:
    """The plan supervisor: its rules, then the khai.cv tool rules and its agent instructions
    (``instructions/plan-supervisor.md``); the supervisor-role khai.cv tools."""
    return AgentDefinition(
        ref=PLAN_SUPERVISOR,
        task_name=SUPERVISE_TASK_NAME,
        instructions=f"{PLAN_SUPERVISOR_RULES}\n{khai_cv_instructions(PLAN_SUPERVISOR_ROLE)}"
        + (f"\n{KNOWLEDGE_TOOL_RULES}" if knowledge_tools else ""),
        instruction_role=Role.SYSTEM,
        model=model,
        limits=limits,
        allowed_tools=(*khai_cv_tool_refs(PLAN_SUPERVISOR_ROLE), *knowledge_tools),
        input_schema=TASK_SCHEMA,
    )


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
        """Act once for ``task`` on ``owner``'s plan, given the earlier reports (oldest first)."""
        return await self._agent.run(
            task,
            owner,
            earlier_reports,
            None if context is None else context.session,
            context=context,
        )

    async def supervise(
        self,
        owner: str,
        plan_id: str,
        command: Mapping[str, Any] | None,
        earlier_reports: Sequence[str],
        *,
        context: ToolContext | None = None,
    ) -> AgentRun:
        """Act once for the plan: decide after a gear stage (no ``command``), or handle the plan
        command (its ``command_id``, ``kind`` and ``text`` are passed on)."""
        handled = None if command is None else {key: command[key] for key in COMMAND_FIELDS}
        if context is None:
            return await self.run(SuperviseTask(plan_id, handled), owner, earlier_reports)
        return await self.run(SuperviseTask(plan_id, handled), owner, earlier_reports, context=context)
