# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CvAgent: the KHAI CV agent, which turns the user's request into a plan proposal and reports it.

The CV agent never talks to the user and runs only inside Intake's turns. Each run gets one
structured task, a ``CvTask``, handed over by Intake through the ``cv_agent`` tool:

- ``propose``: the intent, the request Intake wrote from what the user said (Intake is the CV
  agent's prompt upsampler). The CV agent checks it against the catalog and the defaults
  (``task-draft``) and keeps it as the conversation's plan proposal (``plan-propose``); no plan
  exists yet. Intake shows the proposal to the user and, once they approve it, creates exactly
  that plan (``plan-approve``), which waits queued until the plan scheduler submits it to the plan
  executor. When the request lacks something that neither it nor the defaults give, the run ends
  with a report saying what it needs; Intake asks the user and hands over the completed request.

The CV agent only proposes plans. Everything after (judging each gear stage, deciding the next
step, and the user's commands to change or stop a plan, posted as plan commands) is the plan
supervisor's work in the plan executor (``agents/plan_supervisor.py``). The plan state always
comes from the khai.cv tools.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.llm import AgentModelConfig, Role
from khai.core.contracts.tools import ToolDefinition, ToolFailure, ToolFailureKind
from khai.core.interfaces.llm import LLMPort
from khai.harness import __version__
from khai.harness.agents.definitions import AgentDefinition, ExecutionLimits, ToolRef
from khai.harness.agents.khai_cv_tool import (
    CV_AGENT_ROLE,
    REPORTS_SCHEMA,
    TEXT_SCHEMA,
    khai_cv_instructions,
    khai_cv_tool_refs,
)
from khai.harness.agents.retrieval import RetrievalPolicy
from khai.harness.agents.task_agent import AgentRun, TaskAgent
from khai.harness.context.builder import ContextBuilder
from khai.harness.tools.registry import BoundTool, ToolContext, ToolEffect

CV_AGENT = AgentRef(name="khai-cv-agent", version=__version__)
CV_TASK_NAME = "cv_loop"
DELEGATE_TOOL_NAME = "cv_agent"
DELEGATE_TOOL = ToolRef(name=DELEGATE_TOOL_NAME, version="1")
HANDOFFS_EXHAUSTED = "handoffs_exhausted"

CV_AGENT_RULES = """\
You are the KHAI CV agent. You turn the user's request into a fine-tune plan proposal with the
khai-cv tools, following your instructions below. You never create, run, change or stop plans:
the user approves your proposal through Intake, then the plan executor and the plan supervisor
run it.

You are woken with a JSON task: the `instruction` (`propose`), the `intent` (the request Intake
wrote from what the user said) and your `earlier_reports`. Propose a plan from the intent (the
Execution Contract below).

You never talk to the user and never ask questions. End with a short report:

- that the plan is proposed and waits for the user's approval; the loop (workflow, its steps,
  rounds, teachers), the task, KPI, deployment target, datasets and budget; and every value
  filled from the defaults;
- when the intent lacks information that neither it nor the defaults give: do not create a
  plan, and start the report with `Needs from the user:` followed by exactly what is missing,
  in plain words the user understands (no field names, JSON or action names).
"""

DELEGATE_RULES = f"""\
## The `{DELEGATE_TOOL_NAME}` tool

Hand a new plan to the CV agent with one `{DELEGATE_TOOL_NAME}` call: `instruction` `propose` and
the `intent`, the request you wrote from what the user said.

The CV agent only proposes plans: it keeps the proposal for the user's approval and creates
nothing. Once the user approves it, `plan_approve` creates exactly that plan; it is then queued
and executed with the gears by itself. A change or a stop of an existing plan is not for the CV
agent: post it as a plan command (`plan_command`) for the plan supervisor.

It returns the CV agent's `report`: the proposal, or what it needs from the user.
"""


class CvInstruction(str, Enum):
    PROPOSE = "propose"


DELEGATE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["instruction", "intent"],
    "properties": {
        "instruction": {"type": "string", "enum": [item.value for item in CvInstruction]},
        "intent": {
            **TEXT_SCHEMA,
            "description": (
                "The request for the CV agent, written from what the user said: goal, model, "
                "data, KPI, DEFT loops, deployment and budget, each value marked as the user's "
                "(numbers exactly as given) or left to the defaults."
            ),
        },
    },
}

# A CV agent run's task input: the hand-over (``DELEGATE_SCHEMA``) and the agent's earlier reports.
TASK_SCHEMA = {
    **DELEGATE_SCHEMA,
    "required": [*DELEGATE_SCHEMA["required"], "earlier_reports"],
    "properties": {**DELEGATE_SCHEMA["properties"], "earlier_reports": REPORTS_SCHEMA},
}


@dataclass(frozen=True)
class CvTask:
    """The structured input of one CV agent run: the instruction and the request Intake wrote."""

    instruction: CvInstruction
    intent: str

    @property
    def plan_id(self) -> str | None:
        """A CV agent task is never about an existing plan."""
        return None

    def to_input(self) -> dict[str, Any]:
        return {"instruction": self.instruction.value, "intent": self.intent}


def cv_agent_definition(
    model: AgentModelConfig, limits: ExecutionLimits, retrieval: RetrievalPolicy | None = None
) -> AgentDefinition:
    """The CV agent: its rules, then the khai.cv tool rules and its agent instructions
    (``instructions/cv-agent.md``); the CV-agent-role khai.cv tools."""
    return AgentDefinition(
        ref=CV_AGENT,
        task_name=CV_TASK_NAME,
        instructions=f"{CV_AGENT_RULES}\n{khai_cv_instructions(CV_AGENT_ROLE)}",
        instruction_role=Role.SYSTEM,
        model=model,
        limits=limits,
        allowed_tools=khai_cv_tool_refs(CV_AGENT_ROLE),
        input_schema=TASK_SCHEMA,
        retrieval=retrieval,
    )


class CvAgent:
    """Run the CV agent (its ``AgentDefinition``) for one task handed over by Intake."""

    def __init__(self, definition: AgentDefinition, llm: LLMPort, builder: ContextBuilder) -> None:
        self._agent = TaskAgent(definition, llm, builder)

    async def run(self, task: CvTask, context: ToolContext) -> AgentRun:
        """Run once for ``task`` on the context owner's plans, retrieving for the context's
        session; failures are returned, not raised."""
        child = ToolContext(
            owner=context.owner,
            session=context.session,
            parent_invocation_id=context.invocation_id,
            checkpoint=context.checkpoint,
        )
        return await self._agent.run(task, context.owner, (), context.session, context=child)


def cv_agent_binding(agent: CvAgent) -> BoundTool:
    """The gateway's ``cv_agent`` tool as a registry binding: it stores plan proposals, so it is
    not read-only, and its deadline is the toolset's (a whole CV agent run)."""
    definition = ToolDefinition(
        name=DELEGATE_TOOL.name,
        version=DELEGATE_TOOL.version,
        description=(
            "Hand the KHAI CV agent the user's request to propose a plan for their approval. It "
            "reports the proposal, or what it needs from the user."
        ),
        input_schema=DELEGATE_SCHEMA,
    )
    return BoundTool(
        definition=definition, handler=CvAgentHandler(agent), effect=ToolEffect.SIDE_EFFECTING
    )


class CvAgentHandler:
    """Hand the CV agent one task and return its report.

    Each run is appended to ``context.agent_runs`` so the caller can persist it as the CV agent's
    own invocation. The tool's call rules are ``DELEGATE_RULES``, part of Intake's system prompt.
    """

    def __init__(self, agent: CvAgent) -> None:
        self._agent = agent

    async def __call__(
        self, arguments: Mapping[str, Any], context: ToolContext
    ) -> Mapping[str, Any] | ToolFailure:
        if len(context.agent_runs) >= context.max_handoffs:
            return ToolFailure(
                kind=ToolFailureKind.TOOL_ERROR,
                message=f"No more CV agent runs in this turn (at most {context.max_handoffs})",
                details={"code": HANDOFFS_EXHAUSTED},
            )
        task = CvTask(instruction=CvInstruction(arguments["instruction"]), intent=arguments["intent"])
        run = await self._agent.run(task, context)
        context.agent_runs.append(run)
        if run.error is not None:
            info = run.error.info
            return ToolFailure(
                kind=ToolFailureKind.TOOL_ERROR,
                message=f"The CV agent failed: {info.message}",
                details={"code": info.code},
            )
        return {"report": run.report}
