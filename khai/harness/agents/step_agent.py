# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The agent of one step of a workflow: a short tool loop that follows the skill of the step.

It talks to nobody. Its task is one JSON value with the inputs of the step, its tools are the ones on the
step's card, and its answer is a call of ``submit_result``. Its instructions are those of every step's agent
(``instructions/step-agent.md``) and then the skill's own. ``harness.workflow.steps.agent`` gives it all of
that and keeps what it did.
"""

import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.llm import AgentModelConfig, ModelCapabilities, Role
from khai.core.errors import KhaiError
from khai.core.interfaces.llm import LLMPort
from khai.core.llm.retry import RetryPolicy
from khai.core.telemetry import TelemetryRecorder
from khai.core.workflow.names import AgentTool
from khai.harness import __version__
from khai.harness.agents.definitions import AgentDefinition, ExecutionLimits
from khai.harness.agents.instructions import STEP_AGENT as STEP_AGENT_TEXT
from khai.harness.agents.instructions import agent_instructions
from khai.harness.context.builder import ContextBuilder, ContextInput
from khai.harness.logs import bind, elapsed_ms, log_event
from khai.harness.tools.dispatcher import ToolDispatcher
from khai.harness.tools.loop import run_tool_loop
from khai.harness.tools.registry import BoundTool, ToolContext, ToolRegistry

_LOGGER = logging.getLogger(__name__)
STEP_AGENT = AgentRef(name="khai-step-agent", version=__version__)
TASK_NAME = "workflow_step"
_OBJECT = {"type": "object"}
TASK_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["plan_id", "step", "uses", "round", "inputs", "settings", "outputs", "limits"],
    "properties": {
        **{name: {"type": "string", "minLength": 1} for name in ("plan_id", "step", "uses")},
        "round": {"type": "integer", "minimum": 0},
        **{name: _OBJECT for name in ("inputs", "settings", "outputs", "limits", "skill_files")},
    },
}


@dataclass(frozen=True, kw_only=True)
class AgentModel:
    """The language model for the steps of a plan. ``context_reserve_tokens``: what a request leaves free
    besides the output. ``timeout_seconds``: for one answer of the model."""

    llm: LLMPort
    config: AgentModelConfig
    capabilities: ModelCapabilities
    context_reserve_tokens: int
    timeout_seconds: float
    retries: RetryPolicy = field(default_factory=RetryPolicy)
    telemetry: TelemetryRecorder | None = None


@dataclass(frozen=True)
class StepAgent:
    """One agent: the ``instructions`` of its ``skill``, its ``tools``, and its ``limits`` (``model_turns``,
    ``tool_calls`` and ``seconds``)."""

    model: AgentModel
    skill: str
    instructions: str
    tools: tuple[BoundTool, ...]
    limits: Mapping[str, float]

    @property
    def definition(self) -> AgentDefinition:
        """The agent as the tool loop runs it."""
        seconds = float(self.limits["seconds"])
        both = (agent_instructions(STEP_AGENT_TEXT), f"# Skill: {self.skill}", self.instructions)
        return AgentDefinition(
            ref=STEP_AGENT,
            task_name=TASK_NAME,
            instructions="\n\n".join(both),
            instruction_role=Role.SYSTEM,
            model=self.model.config,
            limits=ExecutionLimits(
                max_model_turns=self.limits["model_turns"],
                max_tool_calls=self.limits["tool_calls"],
                max_handoffs=0,
                max_context_tokens=self.model.capabilities.max_context_tokens,
                context_reserve_tokens=self.model.context_reserve_tokens,
                model_timeout_seconds=min(self.model.timeout_seconds, seconds),
                tool_timeout_seconds=seconds,
                invocation_timeout_seconds=seconds,
            ),
            allowed_tools=tuple(tool.ref for tool in self.tools),
            input_schema=TASK_SCHEMA,
            final_tool=AgentTool.SUBMIT_RESULT.value,
        )

    async def run(self, task: Mapping[str, Any], context: ToolContext) -> None:
        """Work until ``submit_result`` has taken an answer. A ``KhaiError`` says why there is none. Logged as
        ``agent.start`` and ``agent.end``."""
        model, definition = self.model, self.definition
        dispatcher = ToolDispatcher(ToolRegistry(self.tools), telemetry=model.telemetry)
        builder = ContextBuilder(
            dispatcher, model.capabilities, telemetry=model.telemetry, retries=model.retries
        )
        builder.validate_agent(definition)
        asked = ContextInput(definition=definition, task=task, invocation_id=context.invocation_id)
        started, answered, code = time.monotonic(), False, None
        with bind(agent=STEP_AGENT.name, plan_id=task["plan_id"], step=task["step"], round=task["round"]):
            log_event(_LOGGER, "agent.start")
            try:
                await run_tool_loop(model.llm, builder, asked, context)
                answered = True
            except KhaiError as error:
                code = error.info.code
                raise
            finally:  # it was stopped when there is neither an answer nor an error
                log_event(
                    _LOGGER,
                    "agent.end",
                    level=logging.INFO if code is None else logging.WARNING,
                    duration_ms=elapsed_ms(started),
                    ok=answered,
                    error_code=code,
                )


__all__ = ["AgentModel", "STEP_AGENT", "StepAgent", "TASK_SCHEMA"]
