# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""IntakeAgent: the conversational gateway agent (Intake), the only agent that talks with the user.

It makes the user's intent clear (for the DEFT loop: the data, the accuracy KPI and the number of
loops), writes the request the CV agent plans from (it is the CV agent's prompt upsampler) and hands
it over through the ``cv_agent`` tool, which proposes the plan. It shows the proposal to the user
and, once they approve it, creates exactly that plan (``plan-approve``). With its khai.cv tools it
reads a plan's state when the user asks, and posts the user's change or stop of a plan as a plan
command for the plan supervisor. It explains the automatic messages the plan scheduler sends when a
plan is submitted for execution, when one of its gear stages ends, when its decision is overdue,
when it ends, and when the plan supervisor handled a plan command. A question about a failure or a
plan's history, and a proposal the CV agent could not make, it hands to the Feedback agent through
the ``feedback_agent`` tool, which explains it from its evidence. Its definition
(``intake_definition``) holds its instructions: its base prompt (``INTAKE_BASE_PROMPT``), its agent
instructions (``instructions/intake.md``) and its tools' rules.
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.llm import AgentModelConfig, Role
from khai.core.contracts.sessions import ConversationMessage
from khai.core.interfaces.llm import LLMPort
from khai.harness.agents.cv_agent import CV_AGENT, DELEGATE_RULES, DELEGATE_TOOL
from khai.harness.agents.definitions import AgentDefinition, ExecutionLimits
from khai.harness.agents.feedback_agent import FEEDBACK_AGENT, FEEDBACK_DELEGATE_RULES, FEEDBACK_TOOL
from khai.harness.agents.guide_tool import GUIDE_TOOL
from khai.harness.agents.instructions import INTAKE, agent_instructions
from khai.harness.agents.khai_cv_tool import (
    INTAKE_ROLE,
    KhaiCvToolSettings,
    khai_cv_instructions,
    khai_cv_tool_refs,
    role_guides,
)
from khai.harness.agents.retrieval import RetrievalPolicy
from khai.harness.context.builder import ContextBuilder, ContextInput
from khai.harness.context.summaries import ContextSummary
from khai.harness.tools.loop import ToolLoopResult, run_tool_loop
from khai.harness.tools.registry import ToolContext

CHAT_TASK_NAME = "chat"
# The gateway agent every deployment runs. Its version stays "1", the value deployments used, so the
# sessions and invocations they stored keep naming this agent.
INTAKE_AGENT = AgentRef(name="intake", version="1")
# The first words of every Intake request, ahead of its agent instructions.
INTAKE_BASE_PROMPT = "You are a helpful assistant. Answer concisely and say so when you are unsure."


def intake_instructions() -> str:
    """Intake's role prompt: ``INTAKE_BASE_PROMPT``, then Intake's agent instructions
    (``instructions/intake.md``)."""
    return f"{INTAKE_BASE_PROMPT}\n\n{agent_instructions(INTAKE)}"


def intake_tool_rules() -> str:
    """What teaches Intake its tools: the ``cv_agent`` and ``feedback_agent`` rules, then the
    Intake-role khai.cv rules."""
    return f"{DELEGATE_RULES}\n\n{FEEDBACK_DELEGATE_RULES}\n\n{khai_cv_instructions(INTAKE_ROLE)}"


# Intake's reasoning effort: ``high`` leaves the server's default (a thinking model such as Qwen3 on
# vLLM reasons before it answers); ``low`` asks it to answer without reasoning first
# (``AgentModelConfig.thinking`` False), for faster turns. The other agents always keep the default.
EFFORTS = ("high", "low")
DEFAULT_EFFORT = "high"

PLANS_UNAVAILABLE_RULE = (
    "Plans are not available yet. Never state or invent the status, progress or history of any plan "
    "or run; if asked, say that plan features are not available yet."
)


def intake_definition(
    gateway: AgentRef,
    model: AgentModelConfig,
    limits: ExecutionLimits,
    history_messages: int,
    settings: KhaiCvToolSettings | None = None,
    retrieval: RetrievalPolicy | None = None,
    effort: str = DEFAULT_EFFORT,
) -> AgentDefinition:
    """Intake as the gateway agent. With the khai.cv settings: ``INTAKE_BASE_PROMPT``, its agent
    instructions and its tools' rules, and the ``cv_agent`` and ``feedback_agent`` tools plus the
    Intake-role khai.cv tools. Without them: ``INTAKE_BASE_PROMPT`` and ``PLANS_UNAVAILABLE_RULE``,
    and no tools. ``effort`` (``EFFORTS``): ``low`` turns the model's thinking off for Intake."""
    if effort not in EFFORTS:
        raise ValueError(f"Intake effort must be one of {', '.join(EFFORTS)}")
    if settings is None:
        instructions, tools, targets = f"{INTAKE_BASE_PROMPT}\n\n{PLANS_UNAVAILABLE_RULE}", (), ()
    else:
        instructions = f"{intake_instructions()}\n\n{intake_tool_rules()}"
        tools = (DELEGATE_TOOL, FEEDBACK_TOOL, *khai_cv_tool_refs(INTAKE_ROLE))
        targets = (CV_AGENT, FEEDBACK_AGENT)
    return AgentDefinition(
        ref=gateway,
        task_name=CHAT_TASK_NAME,
        instructions=instructions,
        instruction_role=Role.SYSTEM,
        # high keeps the server's default (thinking on for a thinking model): without thinking, Qwen
        # once answered an approval without calling plan_approve and said the plan was queued.
        model=model if effort == "high" else replace(model, thinking=False),
        limits=limits,
        allowed_tools=tools,
        handoff_targets=targets,
        gateway=True,
        history_messages=history_messages,
        retrieval=retrieval,
    )


class IntakeAgent:
    """Answer one user message with the model, given the session's public history.

    Each request is built by the context builder from Intake's definition: its instructions,
    retrieved evidence, a window of recent whole exchanges, the new user message and the turn's
    tool exchange so far. While the model asks for tools the agent dispatches them and calls the
    model again, within the definition's limits. There are no retries and no fallback model.
    """

    def __init__(self, definition: AgentDefinition, llm: LLMPort, builder: ContextBuilder) -> None:
        builder.validate_agent(definition)
        self._definition = definition
        self._llm = llm
        self._builder = builder
        self._fingerprint = definition.fingerprint(builder.dispatcher)

    @property
    def definition(self) -> AgentDefinition:
        return self._definition

    @property
    def fingerprint(self) -> str:
        """Identify the definition and tool bindings behind every reply (recorded per invocation)."""
        return self._fingerprint

    @property
    def model(self) -> AgentModelConfig:
        """Return the exact model binding recorded on every invocation."""
        return self._definition.model

    async def reply(
        self,
        context: ToolContext,
        history: Sequence[ConversationMessage],
        user_text: str,
        window: int | None = None,
        *,
        summary: ContextSummary | None = None,
        tool_choice: Mapping[str, Any] | None = None,
    ) -> ToolLoopResult:
        """Return the model's final reply and tool exchange; provider failures propagate unchanged.

        Tools act in ``context``: they see only its owner's plans, and CV agent runs are collected
        in ``context.agent_runs``. ``window`` is how many recent messages of ``history`` to keep
        (default: the definition's). ``tool_choice`` is the provider's tool-choice form for the
        run's first model call (None: the model's own), used to force one named tool. A run past
        its limits fails the turn
        (``tool_rounds_exhausted``, ``tool_calls_exhausted``, ``context_budget_exceeded``,
        ``run_timeout``).
        """
        if GUIDE_TOOL in self._definition.allowed_tools:
            # An agent with guides: its refusals whose code a guide claims carry the guide's text.
            context.guides = role_guides(INTAKE_ROLE)
        turn = ContextInput(
            definition=self._definition,
            task={"text": user_text},
            history=history,
            window=window,
            session=context.session,
            invocation_id=context.invocation_id,
            history_summary=summary,
        )
        return await run_tool_loop(
            self._llm, self._builder, turn, context, tool_choice=tool_choice
        )
