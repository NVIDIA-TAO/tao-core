# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Intake answers without thinking first; the CV and Feedback agents keep the server's default."""

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.llm import AgentModelConfig, ModelRef
from khai.harness.agents.cv_agent import cv_agent_definition
from khai.harness.agents.definitions import ExecutionLimits
from khai.harness.agents.feedback_agent import feedback_agent_definition
from khai.harness.agents.intake import intake_definition

MODEL = AgentModelConfig(model=ModelRef(provider="p", name="qwen"), max_output_tokens=256)
LIMITS = ExecutionLimits(
    max_model_turns=1,
    max_tool_calls=0,
    max_handoffs=0,
    max_context_tokens=8192,
    context_reserve_tokens=512,
    model_timeout_seconds=10,
    tool_timeout_seconds=10,
    invocation_timeout_seconds=10,
)


def test_intake_turns_thinking_off_and_the_other_agents_keep_the_default():
    intake = intake_definition(AgentRef(name="intake", version="1"), MODEL, LIMITS, 10)

    assert intake.model.thinking is False
    assert cv_agent_definition(MODEL, LIMITS).model.thinking is None
    assert feedback_agent_definition(MODEL, LIMITS).model.thinking is None
    assert MODEL.thinking is None  # the shared model setting is unchanged
