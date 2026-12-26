# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PlanSupervisor: the KHAI plan supervisor agent, which drives an executing plan and acts on the
user's commands about it.

On a site that runs its plans as workflows, the plan executor wakes it when a gear needs its workflow file,
when a step has failed, and when the user wants the plan changed. It writes, checks and starts the workflow
file of a gear; the workflow engine runs it. What it does is in
``instructions/plan-supervisor-workflows.md`` and in the skills of ``PROCEDURES``. The rest of this text is
about a site that runs its plans as segments.

The plan executor wakes it for two reasons:

- ``decide``: the plan waits for it (``next`` is ``decide``): a new attempt needs its baseline, or a
  workflow segment (``cv/segments.py``) or a gear stage ended. It reads the plan's status and runs one
  thing: the attempt's next segment (``workflow-run``: the baseline, then one DEFT round each), or,
  judging the attempt's latest stage against its targets, a decision: the attempt's Model Gear
  (``model-gear``, when the teacher meets the accuracy KPI but not a latency or memory target), the
  next teacher (``propose``) or the end of the plan (``finish``); each decision writes the plan's
  next revision. When the plan ends, its
  report is the final report that Intake gives the user.
- ``command``: the user told Intake to change or stop the plan (a plan command, ``next`` is
  ``command``). It replaces the plan with one that has the change (``replan``) or stops it
  (``stop``); its report is what Intake tells the user.

Its memory of the plan is its earlier reports, stored with the plan (the ``runs`` action); the
plan state itself always comes from the khai.cv tools.

Each run starts from its instructions, the Skills index and the task only. The procedures it needs
only sometimes are skills it loads with ``skill_load`` (``khai/skills/``): ``deft-loop`` and
``workflow`` to write and run the segments, ``plan-command`` for a plan command, ``next-teacher`` to
propose the next teacher and ``run-report`` for the final report. Like every agent's, its long tool
results are summarized once it read them (``khai.harness.context.tool_results``).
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
from khai.harness.agents.instructions import WORKFLOW_SUPERVISOR, agent_instructions
from khai.harness.agents.khai_cv_tool import PLAN_SUPERVISOR_ROLE, khai_cv_instructions, khai_cv_tool_refs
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
# the skills its instructions name
SKILLS = ("deft-loop", "workflow", "plan-command", "next-teacher", "run-report")
# the same for plans that run as workflows, where it also has the skills of the gears (``Skills.of_gears``)
PROCEDURES = ("next-gear", "workflow-yaml", "plan-command")

PLAN_SUPERVISOR_RULES = """\
You are the KHAI plan supervisor. You drive one fine-tune plan through its gears and act on the
user's commands about it with the khai-cv tools, following your instructions below.

You are woken with a JSON task: `instruction`, the `plan_id`, the `command` (with `command`) and
your `earlier_reports` for this plan, oldest first.

- `decide`: the plan waits for you: a new attempt needs its baseline, or a workflow segment or a gear
  stage (Data Gear, Model Gear) ended. Read the plan's status; when `next` is `decide`, run the
  attempt's next segment or, judging the attempt's latest stage, the matching decision action (the
  Model Gear when the status shows `model_gear_due`); when it is `wait`, `queued` or `done`,
  change nothing. Run at most one segment or decision per wake-up, then end with your report: the
  plan executor wakes you again when the segment ends, even if a later `status` already shows it.
- `command`: the user commanded a change or a stop of the plan (`command.kind`, and
  `command.text` in Intake's words). Load the `plan-command` skill and handle only this plan
  command, even when a decision is also due: it is handled after.

You never talk to the user and never ask questions. End with a short report:

- after a `command`: what you did (the new plan id and the change, or the plan's status after
  the stop) or why you could not, and, when the command lacks something, start with
  `Needs from the user:` followed by exactly what is missing, in plain words;
- when the plan ends (the `run-report` skill): the final report that Intake gives the
  user, complete: the model to deploy and its checkpoint, what it measured against every target
  and the GPU hours used; or, when nothing fits, what each teacher measured and what the user
  could change. Never shorten it to one line;
- otherwise: what the last segment or stage measured (the numbers and evidence ids of its digest, or
  the failed step and its error), what you ran or decided and why, and the plan's status and `next`
  after your action.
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
    model: AgentModelConfig,
    limits: ExecutionLimits,
    skills: Skills,
    *,
    sandbox: bool = False,
    workflows: bool = False,
) -> AgentDefinition:
    """The plan supervisor: its rules, then the khai.cv tool rules, its agent instructions
    (``instructions/plan-supervisor.md``) and the index of its ``SKILLS``; the supervisor-role
    khai.cv tools and ``skill_load``. ``skills`` must hold every one of ``SKILLS``. With
    ``sandbox`` (the gateway has a code sandbox), also ``exec_bash``, ``exec_python`` and the
    ``run-code`` skill. With ``workflows`` (the site runs its plans so), the instructions, tools and skills
    for that."""
    if workflows:
        tools, names = plan_tool_refs(SUPERVISOR_TOOLS), (*PROCEDURES, *skills.of_gears())
        instructions = f"{agent_instructions(WORKFLOW_SUPERVISOR)}\n\n{TOOL_RULES}"
    else:
        tools, names = khai_cv_tool_refs(PLAN_SUPERVISOR_ROLE), SKILLS
        instructions = f"{PLAN_SUPERVISOR_RULES}\n{khai_cv_instructions(PLAN_SUPERVISOR_ROLE)}"
    definition = AgentDefinition(
        ref=PLAN_SUPERVISOR,
        task_name=SUPERVISE_TASK_NAME,
        instructions=instructions,
        instruction_role=Role.SYSTEM,
        model=model,
        limits=limits,
        allowed_tools=(*tools, *(SANDBOX_TOOL_REFS if sandbox else ())),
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
        its khai-cv writes run again with their own ``idempotency_key``, so one that happened returns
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
        """Act once for the plan: decide after a gear stage (no ``command``), or handle the plan
        command (its ``command_id``, ``kind`` and ``text`` are passed on)."""
        handled = None if command is None else {key: command[key] for key in COMMAND_FIELDS}
        if context is None:
            return await self.run(SuperviseTask(plan_id, handled), owner, earlier_reports)
        return await self.run(SuperviseTask(plan_id, handled), owner, earlier_reports, context=context)
