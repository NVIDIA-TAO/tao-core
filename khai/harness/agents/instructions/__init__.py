# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The runtime agents' instructions: one Markdown file per agent, part of that agent's system
prompt. They ship with khai.harness as package data (``<agent>.md``, read with
``importlib.resources``) and are not skills (``khai/skills/``, which an agent loads only when it
needs one: ``khai.harness.skills``): no front matter, not named ``SKILL.md``.

A site runs its plans as segments or as workflows. Most of what Intake, the CV agent and the Feedback
agent do is the same either way, so they have one file for both. A line ``<!-- segments -->`` or
``<!-- workflows -->`` starts a part that is only for sites of that kind, and ``<!-- both -->`` ends it.
The plan supervisor does something else altogether, so it has a file for each. The agent of a step exists
only where plans run as workflows.
"""

import re
from importlib.resources import files

INTAKE = "intake"
CV_AGENT = "cv-agent"
FEEDBACK = "feedback"
PLAN_SUPERVISOR = "plan-supervisor"
WORKFLOW_SUPERVISOR = "plan-supervisor-workflows"
PLAN_OBSERVER = "plan-observer"
STEP_AGENT = "step-agent"
_PART = re.compile(r"<!-- (segments|workflows|both) -->")


def agent_instructions(agent: str, *, workflows: bool = False) -> str:
    """The instructions of ``agent`` (``INTAKE``, ``CV_AGENT``, ``FEEDBACK``, ``PLAN_SUPERVISOR``,
    ``WORKFLOW_SUPERVISOR``, ``PLAN_OBSERVER`` or ``STEP_AGENT``), on a site that runs its plans as
    ``workflows`` or else as segments."""
    text = (files(__name__) / f"{agent}.md").read_text(encoding="utf-8")
    shown, part, lines = ("both", "workflows" if workflows else "segments"), "both", []
    for line in text.splitlines():
        if found := _PART.fullmatch(line.strip()):
            part = found[1]
        elif part in shown:
            lines.append(line)
    return "\n".join(lines).strip()
