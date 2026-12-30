# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The agents' instructions: they name the tools that the agent has, and nothing that KHAI does not know."""

import re
from pathlib import Path

import pytest

import khai
from khai.core.contracts.agents import AgentRef
from khai.core.contracts.llm import AgentModelConfig, ModelRef
from khai.core.workflow.names import AgentTool
from khai.harness.agents.cv_agent import cv_agent_definition
from khai.harness.agents.definitions import ExecutionLimits
from khai.harness.agents.feedback_agent import feedback_agent_definition
from khai.harness.agents.instructions import (
    CV_AGENT,
    FEEDBACK,
    INTAKE,
    PLAN_OBSERVER,
    PLAN_SUPERVISOR,
    STEP_AGENT,
    agent_instructions,
)
from khai.harness.agents.intake import intake_definition
from khai.harness.agents.plan_supervisor import PROCEDURES, plan_supervisor_definition
from khai.harness.agents.step_agent import TASK_SCHEMA
from khai.harness.agents.tool_support import KhaiCvToolSettings
from khai.harness.skills import load_skills
from khai.harness.tools.sandbox import SANDBOX_SKILL, SANDBOX_TOOL_REFS

MODEL = AgentModelConfig(model=ModelRef(provider="test", name="model"), max_output_tokens=1_000)
LIMITS = ExecutionLimits(
    max_model_turns=12,
    max_tool_calls=32,
    max_handoffs=2,
    model_timeout_seconds=60,
    tool_timeout_seconds=60,
    invocation_timeout_seconds=600,
    max_context_tokens=100_000,
    context_reserve_tokens=1_000,
)
TOOLS_TABLE = re.compile(r"^## Tools\n(.*?)^## ", re.MULTILINE | re.DOTALL)
NAME = re.compile(r"`([a-z]+(?:_[a-z0-9]+)+)`")  # a name in the code, such as `plan_id`


def intake():
    """Intake on a gateway that can plan."""
    settings = KhaiCvToolSettings(config_path=Path("khai-cv.json"))
    gateway = AgentRef(name="intake", version="1")
    return for_planning(intake_definition(gateway, MODEL, LIMITS, 10, settings))


def cv_agent():
    return for_planning(cv_agent_definition(MODEL, LIMITS))


def for_planning(definition):
    """The agent as the gateway makes it: it can load the master skills."""
    skills = load_skills()
    return skills.only(skills.masters(), "planning").add_to(definition, skills.masters())


def feedback():
    return feedback_agent_definition(MODEL, LIMITS)


def supervisor(**options):
    return plan_supervisor_definition(MODEL, LIMITS, load_skills(), **options)


def tools_of(definition):
    return {tool.name for tool in definition.allowed_tools}


def tools_in(text):
    """The tools in the first column of the instructions' table."""
    rows = re.findall(r"^\| (`.*?) \|", TOOLS_TABLE.search(text).group(1), re.MULTILINE)
    return set(re.findall(r"`(\w+)`", " ".join(rows)))


@pytest.mark.parametrize("make", [intake, cv_agent, feedback])
def test_the_instructions_name_the_tools_of_the_agent(make):
    definition = make()
    assert tools_in(definition.instructions) == tools_of(definition)


def test_the_steps_of_intake_are_numbered_in_order():
    """They refer to each other."""
    steps = re.findall(r"^(\d+)\. \*\*", agent_instructions(INTAKE), re.MULTILINE)
    assert steps == [str(number) for number in range(1, 11)]


def test_the_feedback_agent_knows_the_columns_of_past_plans():
    text = feedback().instructions
    assert text.count("- `kpi_value` (REAL)") == 1 and "json_extract" in text


def test_the_supervisor_knows_its_tools_and_its_skills():
    skills, definition = load_skills(), supervisor()
    assert tools_in(definition.instructions) == tools_of(definition)
    assert definition.instructions.startswith("# Agent: plan supervisor")
    assert definition.instructions.count("You are the KHAI plan supervisor.") == 1

    gears = skills.of_gears()
    assert {"data-gear", "data-gear/data", "data-gear/train"} <= set(gears)
    assert not set(PROCEDURES) & set(gears)
    assert definition.instructions.endswith(skills.index((*PROCEDURES, *gears)))
    own = agent_instructions(PLAN_SUPERVISOR)
    assert all(f"`{name}`" in own for name in PROCEDURES)

    with_code = supervisor(sandbox=True)
    assert set(with_code.allowed_tools) - set(definition.allowed_tools) == set(SANDBOX_TOOL_REFS)
    assert f"- `{SANDBOX_SKILL}`: " in with_code.instructions


def test_the_agent_of_a_step_knows_its_task_and_every_tool_that_a_card_can_list():
    text = agent_instructions(STEP_AGENT)
    assert tools_in(text) == {tool.value for tool in AgentTool}
    inputs = text.partition("## Inputs")[2].partition("## Tools")[0]
    for_the_log = {"plan_id"}
    assert {name for name in TASK_SCHEMA["properties"] if f"`{name}`" not in inputs} == for_the_log


def test_every_name_that_the_agents_read_is_one_that_khai_knows():
    """A name that KHAI does not have any more, or never had, would send an agent the wrong way."""
    root = Path(khai.__file__).parent
    sources = [path for part in ("core", "harness", "skills") for path in (root / part).rglob("*.*")]
    code = "\n".join(path.read_text() for path in sources if path.suffix in (".py", ".yaml"))
    known = set(re.findall(r"\b[a-z]+(?:_[a-z0-9]+)+\b", code))
    agents = (INTAKE, CV_AGENT, FEEDBACK, PLAN_SUPERVISOR, PLAN_OBSERVER, STEP_AGENT)
    texts = {name: agent_instructions(name) for name in agents}
    skills = load_skills().skills
    texts |= {name: skills[name].instructions for name in PROCEDURES}
    for name, text in texts.items():
        assert set(NAME.findall(text)) <= known, name
