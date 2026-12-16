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
from khai.harness import __version__
from khai.harness.agents.definitions import AgentDefinition, ExecutionLimits, ToolChoicePolicy, ToolRef
from khai.harness.agents.khai_cv_tool import (
    CV_AGENT_NAME,
    CV_AGENT_ROLE,
    REPORTS_SCHEMA,
    TEXT_SCHEMA,
    khai_cv_instructions,
    khai_cv_tool_refs,
)
from khai.harness.agents.retrieval import RetrievalPolicy
from khai.harness.agents.task_agent import AgentRun, SubAgent, SubAgentHandler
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
- when the plan requires operator setup, report the tool's refusal code and the setup required.
"""

DELEGATE_RULES = f"""\
## The `{DELEGATE_TOOL_NAME}` tool

Hand a new plan to the CV agent with one `{DELEGATE_TOOL_NAME}` call: `instruction` `propose` and
the `intent`, the request you wrote from what the user said.

The CV agent only proposes plans: it keeps the proposal for the user's approval and creates
nothing. Once the user approves it, `plan_approve` creates exactly that plan; it is then queued
and executed with the gears by itself. Post changes to an existing plan's training goal and stop
requests through `plan_command`. Handle inference profile questions directly in Intake.

The CV agent reports the proposal, missing user inputs, or the operator setup required.
"""


NEEDS_FROM_USER = "Needs from the user:"
NO_PROPOSAL = "proposal_not_stored"  # the CV agent's report claims a proposal that it never stored
PROPOSE_TOOL = "plan_propose"
# The CV agent calls its tools until its proposal is stored or a tool refuses a call (it then fixes
# the call or reports the refusal): a model that would only describe the proposal is made to call them.
CV_TOOL_CHOICE = ToolChoicePolicy(require_until=(PROPOSE_TOOL,))
# Intake wrote the CV agent's request (``Goal:``, ``Workflow:``…) as its reply instead of handing it
# over with ``cv_agent``: the same model call is made again, forcing ``cv_agent``.
INTAKE_TOOL_CHOICE = ToolChoicePolicy(retry_tool=DELEGATE_TOOL_NAME, retry_markers=("Goal:", "Workflow:"))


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
                "The user's training goal, CV teacher, data, KPI, DEFT loops, methods, training "
                "settings, deployment and budget. Preserve their numbers and mark omitted values "
                "as defaults. Exclude inference profile settings and credentials."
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
        tool_choice=CV_TOOL_CHOICE,
    )


def cv_task(arguments: Mapping[str, Any]) -> CvTask:
    """The CV agent's task from a ``cv_agent`` call's arguments (``DELEGATE_SCHEMA``)."""
    return CvTask(instruction=CvInstruction(arguments["instruction"]), intent=arguments["intent"])


def require_proposal(run: AgentRun) -> ToolFailure | None:
    """A CV agent run that ends without a stored proposal, unless its report asks the user for
    missing inputs (``Needs from the user:``), fails with ``proposal_not_stored``: its report (also
    one that says a plan is proposed, or explains a refusal) comes with the failure, so Intake
    never tells the user a plan waits for approval when none does.
    """
    names = {call.call_id: call.name for message in run.messages for call in message.tool_calls}
    results = [
        (names.get(message.tool_call_id), message.tool_result.ok)
        for message in run.messages
        if message.tool_call_id is not None and message.tool_result is not None
    ]
    if any(name == PROPOSE_TOOL and ok for name, ok in results):
        return None
    if (run.report or "").lstrip().startswith(NEEDS_FROM_USER):
        return None
    refused = [name for name, ok in results if name and not ok]
    return ToolFailure(
        kind=ToolFailureKind.TOOL_ERROR,
        message=(
            "No plan proposal was stored (plan_propose never succeeded), whatever the CV agent's report"
            " says: nothing waits for the user's approval. The CV agent's report: " + (run.report or "")
        ),
        details={"code": NO_PROPOSAL, "calls": [name for name, _ in results if name], "refused": refused},
    )


def cv_agent_binding(agent: SubAgent) -> BoundTool:
    """The gateway's ``cv_agent`` tool as a registry binding (``agent``: the CV agent): it stores plan
    proposals, so it is not read-only, and its deadline is the toolset's (a whole CV agent run). Its
    call rules are ``DELEGATE_RULES``, part of Intake's system prompt."""
    definition = ToolDefinition(
        name=DELEGATE_TOOL.name,
        version=DELEGATE_TOOL.version,
        description=(
            "Hand the KHAI CV agent the user's request to propose a plan for their approval. It "
            "reports the proposal, missing user inputs, or required operator setup."
        ),
        input_schema=DELEGATE_SCHEMA,
    )
    handler = SubAgentHandler(agent, "CV agent", cv_task, require_proposal)
    return BoundTool(definition=definition, handler=handler, effect=ToolEffect.SIDE_EFFECTING)
