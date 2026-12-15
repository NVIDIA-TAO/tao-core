# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The KHAI CV agent, which turns the user's request into a plan proposal and reports it.

The CV agent never talks to the user and runs only inside Intake's turns. Each run gets one
structured task, a ``CvTask``, handed over by Intake through the ``cv_agent`` tool:

- ``propose``: the intent, the request Intake wrote from what the user said (Intake is the CV
  agent's prompt upsampler). The CV agent checks it against the catalog and the defaults
  (``task-draft``) and keeps it as the conversation's plan proposal (``plan-propose``); no plan
  exists yet. Intake shows the proposal to the user and, once they approve it, creates exactly
  that plan (``plan-approve``), which waits queued until the plan scheduler submits it to the plan
  executor. When the request lacks something that neither it nor the defaults give, the run ends
  with a report saying what it needs; Intake asks the user and hands over the completed request.
- ``answer``: the intent is a CV knowledge question. The CV agent answers it from the knowledge
  tools (``model_facts``, ``knowledge_search``) and the catalog, with citations; ``task-draft`` and
  ``plan-propose`` are refused in such a run, and it does not hold back an approval in the turn.

The CV agent only proposes plans and answers questions. Everything after (judging each gear stage,
deciding the next step, and the user's commands to change or stop a plan, posted as plan commands)
is the plan supervisor's work in the plan executor (``agents/plan_supervisor.py``). The plan state
always comes from the khai.cv tools.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.llm import AgentModelConfig, Role
from khai.core.contracts.tools import ToolDefinition
from khai.harness import __version__
from khai.harness.agents.definitions import AgentDefinition, ExecutionLimits, ToolRef
from khai.harness.agents.khai_cv_tool import (
    CV_AGENT_NAME,
    CV_AGENT_ROLE,
    REPORTS_SCHEMA,
    TEXT_SCHEMA,
    KhaiCvRole,
    khai_cv_instructions,
    khai_cv_tool_refs,
)
from khai.harness.agents.knowledge_tools import KNOWLEDGE_TOOL_RULES
from khai.harness.agents.retrieval import RetrievalPolicy
from khai.harness.agents.task_agent import SubAgent, SubAgentHandler
from khai.harness.tools.registry import BoundTool, ToolEffect

CV_AGENT = AgentRef(name=CV_AGENT_NAME, version=__version__)
CV_TASK_NAME = "cv_loop"
DELEGATE_TOOL_NAME = "cv_agent"
DELEGATE_TOOL = ToolRef(name=DELEGATE_TOOL_NAME, version="1")

CV_AGENT_RULES = """\
You are the KHAI CV agent. You turn the user's request into a fine-tune plan proposal with the
khai-cv tools, following your instructions below. You never create, run, change or stop plans:
the user approves your proposal through Intake, then the plan executor and the plan supervisor
run it.

You are woken with a JSON task: the `instruction` (`propose` or `answer`), the `intent` (the request
Intake wrote from what the user said) and your `earlier_reports`. With `propose`, propose a plan from
the intent (the Execution Contract below). With `answer`, the intent is a CV knowledge question (a
model, method, Astra, data layout, licence, deployment or past finding): answer it from
`model_facts`, `knowledge_search` and your planning facts only, citing what you use, and never propose,
draft or change a plan; when they do not have the answer, report that it is not in the knowledge base.

You never talk to the user and never ask questions. End with a short report:

- that the plan is proposed and waits for the user's approval; the loop (workflow, its steps,
  rounds, teachers), the task, KPI, deployment target, datasets and budget; and every value
  filled from the defaults;
- when the intent lacks information that neither it nor the defaults give: do not create a
  plan, and start the report with `Needs from the user:` followed by exactly what is missing,
  in plain words the user understands (no field names, JSON or action names).
- when the plan requires operator setup, report the tool's refusal code and the setup required.
"""

DELEGATE_RULES = f"""\
## The `{DELEGATE_TOOL_NAME}` tool

Hand a new plan to the CV agent with one `{DELEGATE_TOOL_NAME}` call: `instruction` `propose` and
the `intent`, the request you wrote from what the user said. Hand a CV knowledge question (how a
method or Astra works, what a dataset format needs, a model's licence, deploy support or measured
results, a TAO model) with `instruction` `answer` and the question as the `intent`: the CV agent
answers it from the knowledge base with citations and creates no proposal.

The CV agent only proposes plans: it keeps the proposal for the user's approval and creates
nothing. Once the user approves it, `plan_approve` creates exactly that plan; it is then queued
and executed with the gears by itself. Post changes to an existing plan's training goal and stop
requests through `plan_command`. Handle inference profile questions directly in Intake.

The CV agent reports the proposal, missing user inputs, or the operator setup required.
"""


class CvInstruction(str, Enum):
    PROPOSE = "propose"
    ANSWER = "answer"  # a CV knowledge question: answered from the knowledge tools, no plan


DELEGATE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["instruction", "intent"],
    "properties": {
        "instruction": {"type": "string", "enum": [item.value for item in CvInstruction]},
        "intent": {
            **TEXT_SCHEMA,
            "description": (
                "With propose: the user's training goal, CV teacher, data, KPI, DEFT loops, methods, "
                "training settings, deployment and budget. Preserve their numbers and mark omitted "
                "values as defaults. With answer: the user's CV knowledge question. Exclude inference "
                "profile settings and credentials."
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
    model: AgentModelConfig,
    limits: ExecutionLimits,
    retrieval: RetrievalPolicy | None = None,
    knowledge_tools: tuple[ToolRef, ...] = (),
    role: KhaiCvRole = CV_AGENT_ROLE,
) -> AgentDefinition:
    """The CV agent: its rules, then the khai.cv tool rules and its agent instructions
    (``instructions/cv-agent.md``); ``role``'s khai.cv tools. ``role``: ``CV_AGENT_ROLE`` (the planning facts
    from the catalog actions) or ``CV_AGENT_KNOWLEDGE_ROLE`` (from the knowledge base, without them)."""
    return AgentDefinition(
        ref=CV_AGENT,
        task_name=CV_TASK_NAME,
        instructions=f"{CV_AGENT_RULES}\n{khai_cv_instructions(role)}"
        + (f"\n{KNOWLEDGE_TOOL_RULES}" if knowledge_tools else ""),
        instruction_role=Role.SYSTEM,
        model=model,
        limits=limits,
        allowed_tools=(*khai_cv_tool_refs(role), *knowledge_tools),
        input_schema=TASK_SCHEMA,
        retrieval=retrieval,
    )


def cv_task(arguments: Mapping[str, Any]) -> CvTask:
    """The CV agent's task from a ``cv_agent`` call's arguments (``DELEGATE_SCHEMA``)."""
    return CvTask(instruction=CvInstruction(arguments["instruction"]), intent=arguments["intent"])


def cv_agent_binding(agent: SubAgent) -> BoundTool:
    """The gateway's ``cv_agent`` tool as a registry binding (``agent``: the CV agent): it stores plan
    proposals, so it is not read-only, and its deadline is the toolset's (a whole CV agent run). Its
    call rules are ``DELEGATE_RULES``, part of Intake's system prompt."""
    definition = ToolDefinition(
        name=DELEGATE_TOOL.name,
        version=DELEGATE_TOOL.version,
        description=(
            "Hand the KHAI CV agent the user's request to propose a plan for their approval (instruction "
            "propose), or a CV knowledge question to answer with citations (instruction answer). It "
            "reports the proposal, missing user inputs, required operator setup, or the cited answer."
        ),
        input_schema=DELEGATE_SCHEMA,
    )
    handler = SubAgentHandler(agent, "CV agent", cv_task)
    return BoundTool(definition=definition, handler=handler, effect=ToolEffect.SIDE_EFFECTING)
