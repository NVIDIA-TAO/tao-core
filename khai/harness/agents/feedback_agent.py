# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The KHAI Feedback agent, which explains a failure or a plan's history from its evidence, and finds,
compares and summarizes past plans.

The Feedback agent never talks to the user and runs only inside Intake's turns. Each run gets one
structured task, a ``FeedbackTask``, handed over by Intake through the ``feedback_agent`` tool: the
user's ``question`` in Intake's words, the ``plan_id`` it is about and the ``report`` Intake got about
the failure (the CV agent's, when it could not propose), each when there is one.

It gathers the evidence with tools that only read (``diagnose``: the refused calls of the conversation, or
what failed in one plan; ``plan_history``, ``read_file``, ``search_logs``; a plan's state, the proposal, the
catalog), finds the cause and reports it with that evidence; Intake tells the user. On a site that runs its
plans as segments these are the khai-cv tools of ``FEEDBACK_ROLE``, and on one that runs them as workflows
the ``FEEDBACK_TOOLS`` of ``plan_tools``. For a question about past plans (of every conversation on the
gateway), it finds them with ``plan_search`` (a query over the plan index, ``cv/report/plan_index.py``), has
each observed with ``plan_observations`` (``agents/plan_observations.py``) and compares them from those
results. Nothing it can call changes anything.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.llm import AgentModelConfig, Role
from khai.core.contracts.tools import ToolDefinition
from khai.harness import __version__
from khai.harness.agents.definitions import AgentDefinition, ExecutionLimits, ToolRef
from khai.harness.agents.instructions import FEEDBACK, agent_instructions
from khai.harness.agents.khai_cv_tool import FEEDBACK_ROLE, khai_cv_instructions, khai_cv_tool_refs
from khai.harness.agents.plan_observations import HISTORY_RULES, PLAN_OBSERVATIONS_TOOL
from khai.harness.agents.plan_tools import FEEDBACK_TOOLS, TOOL_RULES, plan_tool_refs
from khai.harness.agents.retrieval import RetrievalPolicy
from khai.harness.agents.task_agent import SubAgent, SubAgentHandler
from khai.harness.agents.tool_support import REPORTS_SCHEMA, TEXT_SCHEMA
from khai.harness.tools.registry import BoundTool, ToolEffect

FEEDBACK_AGENT = AgentRef(name="khai-feedback-agent", version=__version__)
FEEDBACK_TASK_NAME = "feedback"
FEEDBACK_TOOL_NAME = "feedback_agent"
FEEDBACK_TOOL = ToolRef(name=FEEDBACK_TOOL_NAME, version="1")

FEEDBACK_AGENT_RULES = """\
You are the KHAI Feedback agent. You explain what went wrong, or what happened to a plan, from its
evidence, and you find, compare and summarize past plans and their results, with read-only tools,
following your instructions below. You never create, change or stop anything.

You are woken with a JSON task: the user's `question` (in Intake's words), the `plan_id` it is
about and the `report` Intake got about the failure, when there are, and your `earlier_reports`.
Answer the question from the evidence (the Execution Contract below).

You never talk to the user and never ask questions. End with your report (the Output below).
"""

FEEDBACK_DELEGATE_RULES = f"""\
## The `{FEEDBACK_TOOL_NAME}` tool

Hand a question about an unexplained failure or a plan's history to the Feedback agent with one
`{FEEDBACK_TOOL_NAME}` call: the `question` in your words (what the user wants explained), the
`plan_id` when it is about one plan, and the `report` you got about the failure, as you got it
(for example the CV agent's report that it could not propose), when there is one.

Hand it a question about past plans the same way: finding, comparing or summarizing plans and their
results, of any conversation (for example "compare the mAP of the plans of the last two days" or
"which gap analysis method gives the best results"). Put in the `question` what to compare, over
which plans or time, and which results.

The Feedback agent reads the evidence (the gateway's log, the records of the plans, the files and
logs of their steps) and changes nothing. It returns its `report`: for a failure,
what failed and when, why and whose cause it is (the request, the site or KHAI), the evidence, and
what the user can do; for past plans, the answer with the plans and numbers it is based on.
"""

DELEGATE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["question"],
    "properties": {
        "question": {
            **TEXT_SCHEMA,
            "description": (
                "What the user wants explained or compared, in your words: what failed, which plan's "
                "history, or which past plans to find and compare on which results, and what they asked."
            ),
        },
        "plan_id": {**TEXT_SCHEMA, "description": "The plan the question is about, when it is about one."},
        "report": {
            **TEXT_SCHEMA,
            "description": "The report you got about the failure, as you got it, when there is one.",
        },
    },
}

# A Feedback agent run's task input: the hand-over (``DELEGATE_SCHEMA``) and the agent's earlier reports.
TASK_SCHEMA = {
    **DELEGATE_SCHEMA,
    "required": [*DELEGATE_SCHEMA["required"], "earlier_reports"],
    "properties": {**DELEGATE_SCHEMA["properties"], "earlier_reports": REPORTS_SCHEMA},
}


@dataclass(frozen=True)
class FeedbackTask:
    """The structured input of one Feedback agent run: the question Intake wrote, the plan it is
    about and the failure report Intake got (each when there is one)."""

    question: str
    plan_id: str | None = None
    report: str | None = None

    def to_input(self) -> dict[str, Any]:
        given = {"plan_id": self.plan_id, "report": self.report}
        return {
            "question": self.question,
            **{key: value for key, value in given.items() if value is not None},
        }


def feedback_task(arguments: Mapping[str, Any]) -> FeedbackTask:
    """The Feedback agent's task from a ``feedback_agent`` call's arguments (``DELEGATE_SCHEMA``)."""
    return FeedbackTask(
        question=arguments["question"], plan_id=arguments.get("plan_id"), report=arguments.get("report")
    )


def feedback_agent_definition(
    model: AgentModelConfig,
    limits: ExecutionLimits,
    retrieval: RetrievalPolicy | None = None,
    *,
    workflows: bool = False,
) -> AgentDefinition:
    """The Feedback agent: its rules, then the khai.cv tool rules and its agent instructions
    (``instructions/feedback.md``); the Feedback-role khai.cv tools and ``plan_observations``, which
    only read. With ``workflows`` (the site runs its plans so), the instructions and tools for that."""
    if workflows:
        tools = plan_tool_refs(FEEDBACK_TOOLS)
        about = f"{TOOL_RULES}{HISTORY_RULES}\n{agent_instructions(FEEDBACK, workflows=True)}"
    else:
        tools, about = khai_cv_tool_refs(FEEDBACK_ROLE), khai_cv_instructions(FEEDBACK_ROLE)
    return AgentDefinition(
        ref=FEEDBACK_AGENT,
        task_name=FEEDBACK_TASK_NAME,
        instructions=f"{FEEDBACK_AGENT_RULES}\n{about}",
        instruction_role=Role.SYSTEM,
        model=model,
        limits=limits,
        allowed_tools=(*tools, PLAN_OBSERVATIONS_TOOL),
        input_schema=TASK_SCHEMA,
        retrieval=retrieval,
    )


def feedback_agent_binding(agent: SubAgent) -> BoundTool:
    """The gateway's ``feedback_agent`` tool as a registry binding (``agent``: the Feedback agent):
    the agent only reads, so the tool is read-only; its deadline is the toolset's (a whole Feedback
    agent run). Its call rules are ``FEEDBACK_DELEGATE_RULES``, part of Intake's system prompt."""
    definition = ToolDefinition(
        name=FEEDBACK_TOOL.name,
        version=FEEDBACK_TOOL.version,
        description=(
            "Ask the KHAI Feedback agent why something failed, what happened to a plan, or to find "
            "and compare past plans and their results. It reads the evidence (the gateway's log, the "
            "records of the plans, the files and logs of their steps) and reports the cause, or the "
            "comparison, with that evidence."
        ),
        input_schema=DELEGATE_SCHEMA,
    )
    handler = SubAgentHandler(agent, "Feedback agent", feedback_task)
    return BoundTool(definition=definition, handler=handler, effect=ToolEffect.READ_ONLY)
