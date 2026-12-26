# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The agents' instructions. An agent reads only what holds for the way its site runs its plans (as segments
or as workflows), and its instructions name the tools that it has, and nothing that KHAI does not know."""

import re
from importlib.resources import files
from pathlib import Path

import pytest

import khai
from khai.core.contracts.agents import AgentRef
from khai.core.contracts.llm import AgentModelConfig, ModelRef
from khai.core.workflow.names import AgentTool
from khai.harness.agents import instructions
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
    WORKFLOW_SUPERVISOR,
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
MARKER = re.compile(r"^\s*<!-- *(.*?) *-->\s*$", re.MULTILINE)
TOOLS_TABLE = re.compile(r"^## Tools\n(.*?)^## ", re.MULTILINE | re.DOTALL)
NAME = re.compile(r"`([a-z]+(?:_[a-z0-9]+)+)`")  # a name in the code, such as `plan_id`


def intake(workflows):
    """Intake on a gateway that can plan."""
    settings = KhaiCvToolSettings(config_path=Path("khai-cv.json"))
    gateway = AgentRef(name="intake", version="1")
    return intake_definition(gateway, MODEL, LIMITS, 10, settings, workflows=workflows)


def cv_agent(workflows):
    return cv_agent_definition(MODEL, LIMITS, workflows=workflows)


def feedback(workflows):
    return feedback_agent_definition(MODEL, LIMITS, workflows=workflows)


def supervisor(workflows, **options):
    return plan_supervisor_definition(MODEL, LIMITS, load_skills(), workflows=workflows, **options)


def tools_of(definition):
    return {tool.name for tool in definition.allowed_tools}


def tools_in(text):
    """The tools in the first column of the instructions' table."""
    rows = re.findall(r"^\| (`.*?) \|", TOOLS_TABLE.search(text).group(1), re.MULTILINE)
    return set(re.findall(r"`(\w+)`", " ".join(rows)))


@pytest.mark.parametrize("workflows", [False, True], ids=["segments", "workflows"])
@pytest.mark.parametrize(
    "agent", [INTAKE, CV_AGENT, FEEDBACK, PLAN_SUPERVISOR, WORKFLOW_SUPERVISOR, PLAN_OBSERVER, STEP_AGENT]
)
def test_no_mark_of_a_part_reaches_an_agent(agent, workflows):
    text = agent_instructions(agent, workflows=workflows)
    assert text and "<!--" not in text
    marks = MARKER.findall((files(instructions) / f"{agent}.md").read_text())
    assert set(marks) <= {"segments", "workflows", "both"}
    assert marks[-1:] in ([], ["both"]), "a part that does not end hides the rest of the file"


def test_each_site_reads_the_parts_for_its_own_plans():
    for agent in (INTAKE, CV_AGENT, FEEDBACK):
        old, new = agent_instructions(agent), agent_instructions(agent, workflows=True)
        assert old != new
        shared = set(old.splitlines()) & set(new.splitlines())
        assert len(shared) > len(new.splitlines()) / 2  # most of an agent's work is the same either way
    old, new = agent_instructions(INTAKE), agent_instructions(INTAKE, workflows=True)
    assert "`runs`" in old and "`plan_answer`" not in old
    assert "`runs`" not in new and "`plan_answer`" in new
    steps = [re.findall(r"^(\d+)\. \*\*", text, re.MULTILINE) for text in (old, new)]
    assert steps[0] == steps[1] == [str(number) for number in range(1, 11)]  # they refer to each other


@pytest.mark.parametrize("workflows", [False, True], ids=["segments", "workflows"])
@pytest.mark.parametrize("make", [intake, cv_agent, feedback])
def test_the_instructions_name_the_tools_of_the_agent(make, workflows):
    definition = make(workflows)
    assert tools_in(definition.instructions) == tools_of(definition)


def test_the_feedback_agent_knows_the_columns_of_past_plans():
    for workflows in (False, True):
        text = feedback(workflows).instructions
        assert text.count("- `kpi_value` (REAL)") == 1 and "json_extract" in text
    assert "gear session" in feedback(False).instructions
    assert "gear session" not in feedback(True).instructions and "attempt`" not in feedback(True).instructions


def test_the_supervisor_of_workflows_knows_its_tools_and_its_skills():
    skills, definition = load_skills(), supervisor(True)
    assert tools_in(definition.instructions) == tools_of(definition)
    assert definition.instructions.startswith("# Agent: plan supervisor")
    assert definition.instructions.count("You are the KHAI plan supervisor.") == 1

    gears = skills.of_gears()
    assert {"deft", "deft-data", "deft-train"} <= set(gears) and not {*PROCEDURES, "deft-loop"} & set(gears)
    assert definition.instructions.endswith(skills.index((*PROCEDURES, *gears)))
    own = agent_instructions(WORKFLOW_SUPERVISOR)
    assert all(f"`{name}`" in own for name in PROCEDURES)

    with_code = supervisor(True, sandbox=True)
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
    sources = [path for part in ("core", "harness") for path in (root / part).rglob("*.*")]
    code = "\n".join(path.read_text() for path in sources if path.suffix in (".py", ".yaml"))
    known = set(re.findall(r"\b[a-z]+(?:_[a-z0-9]+)+\b", code))
    agents = (INTAKE, CV_AGENT, FEEDBACK, WORKFLOW_SUPERVISOR, PLAN_OBSERVER, STEP_AGENT)
    texts = {name: agent_instructions(name, workflows=True) for name in agents}
    skills = load_skills().skills
    texts |= {name: skills[name].instructions for name in PROCEDURES}
    for name, text in texts.items():
        assert set(NAME.findall(text)) <= known, name
