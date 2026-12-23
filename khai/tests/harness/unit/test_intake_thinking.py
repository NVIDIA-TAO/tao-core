# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Intake keeps the server's thinking default at effort high (the default) and turns it off at low; the
CV agent and the Feedback agent always keep the default."""

import pytest

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.llm import AgentModelConfig, ModelRef
from khai.harness.agents.cv_agent import cv_agent_definition
from khai.harness.agents.definitions import ExecutionLimits
from khai.harness.agents.feedback_agent import feedback_agent_definition
from khai.harness.agents.intake import intake_definition

MODEL = AgentModelConfig(model=ModelRef(provider="test", name="test"), max_output_tokens=100)
LIMITS = ExecutionLimits(
    max_model_turns=1,
    max_tool_calls=0,
    max_handoffs=0,
    max_context_tokens=1000,
    context_reserve_tokens=0,
    model_timeout_seconds=30,
    tool_timeout_seconds=30,
    invocation_timeout_seconds=30,
)


def test_intake_and_the_other_agents_keep_the_servers_thinking_default():
    # Without thinking, Qwen answered "approve" without calling plan_approve and said the plan was queued.
    intake = intake_definition(AgentRef(name="intake", version="1"), MODEL, LIMITS, 10)

    assert intake.model.thinking is None
    assert cv_agent_definition(MODEL, LIMITS).model.thinking is None
    assert feedback_agent_definition(MODEL, LIMITS).model.thinking is None


def test_low_effort_turns_thinking_off_for_intake_only():
    intake = intake_definition(AgentRef(name="intake", version="1"), MODEL, LIMITS, 10, effort="low")

    assert intake.model.thinking is False
    assert MODEL.thinking is None  # the shared model setting is unchanged
    with pytest.raises(ValueError):
        intake_definition(AgentRef(name="intake", version="1"), MODEL, LIMITS, 10, effort="medium")
