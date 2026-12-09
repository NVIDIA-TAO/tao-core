# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""QA pass 2: the CV agent's `answer` instruction (schema, instructions, and what follows an answer run)."""

import asyncio
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from khai.harness.agents import cv_agent
from khai.harness.agents.cv_agent import (
    CV_AGENT,
    CV_AGENT_RULES,
    DELEGATE_RULES,
    DELEGATE_SCHEMA,
    TASK_SCHEMA,
    CvInstruction,
    CvTask,
    cv_task,
)
from khai.harness.agents.khai_cv_tool import APPROVAL_PENDING, APPROVE_ACTION, KhaiCvActionHandler
from khai.harness.tools.registry import ToolContext

INSTRUCTIONS = Path(cv_agent.__file__).parent / "instructions"


def test_answer_is_a_delegate_instruction_and_round_trips():
    assert DELEGATE_SCHEMA["properties"]["instruction"]["enum"] == ["propose", "answer"]
    assert TASK_SCHEMA["properties"]["instruction"]["enum"] == ["propose", "answer"]
    task = cv_task({"instruction": "answer", "intent": "What licence does siglip2 have?"})
    assert task == CvTask(CvInstruction.ANSWER, "What licence does siglip2 have?")
    assert task.to_input() == {"instruction": "answer", "intent": "What licence does siglip2 have?"}
    assert task.plan_id is None


def test_an_unknown_instruction_is_refused():
    with pytest.raises(ValueError):
        cv_task({"instruction": "explain", "intent": "x"})


def test_the_rules_and_the_cv_agent_instructions_describe_answer():
    assert "`answer`" in CV_AGENT_RULES and "`answer`" in DELEGATE_RULES
    text = " ".join((INSTRUCTIONS / "cv-agent.md").read_text().split())
    assert "## Answering a question" in text and '"Answering a question"' in text


def test_the_intent_description_covers_a_question():
    """With `answer`, the intent is a question; the schema's description only describes a training request."""
    description = DELEGATE_SCHEMA["properties"]["intent"]["description"].lower()
    assert "question" in description, description


def test_intake_tools_table_mentions_answer():
    text = (INSTRUCTIONS / "intake.md").read_text()
    row = next(line for line in text.splitlines() if line.startswith("| `cv_agent`"))
    assert "answer" in row, row


def test_intake_step_references_point_at_the_right_steps():
    text = (INSTRUCTIONS / "intake.md").read_text()
    steps = {
        int(number): title for number, title in re.findall(r"^(\d+)\. \*\*\[[^\]]*\] ([^*]+)\*\*", text, re.M)
    }
    assert sorted(steps) == list(range(1, 12))
    assert "Answer CV knowledge questions" in steps[10] and "Explain failures" in steps[11]
    for match in re.finditer(r"\(step (\d+)\)|use step (\d+)", text):
        number = int(match.group(1) or match.group(2))
        assert number in steps, match.group(0)
    # every mention of the Feedback agent's failure explanation names step 11
    for line in text.splitlines():
        if "Feedback agent's report" in line and "step" in line:
            assert "step 11" in line, line


def test_plan_approve_after_an_answer_run_in_the_same_turn_is_not_blocked():
    """The user approves the shown proposal and asks a knowledge question in one message: Intake runs
    cv_agent(answer) then plan_approve. The approval guard refuses any turn that ran the CV agent,
    though an answer run proposed nothing."""
    settings = SimpleNamespace(current_settings=None, plans_enabled=True)
    handler = KhaiCvActionHandler(settings, APPROVE_ACTION)
    context = ToolContext(owner="qa")
    context.agent_runs.append(
        SimpleNamespace(agent=CV_AGENT, task=CvTask(CvInstruction.ANSWER, "licence of siglip2?"), error=None)
    )
    try:
        result = asyncio.run(handler({"request_id": "r1"}, context))
    except Exception:  # noqa: BLE001 - past the guard the stand-in settings cannot run the action
        return
    details = getattr(result, "details", {}) or {}
    assert (details.get("error") or {}).get("code") != APPROVAL_PENDING, result
