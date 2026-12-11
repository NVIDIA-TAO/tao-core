# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The runtime agents' instructions: one Markdown file per agent, part of that agent's system
prompt. They ship with khai.harness as package data (``<agent>.md``, read with
``importlib.resources``) and are not skills (``khai/skills/``, which an agent loads only when it
needs one: ``khai.harness.skills``): no front matter, not named ``SKILL.md``.
"""

from importlib.resources import files

INTAKE = "intake"
CV_AGENT = "cv-agent"
FEEDBACK = "feedback"
PLAN_SUPERVISOR = "plan-supervisor"
GEAR_AGENT = "gear-agent"
PLAN_OBSERVER = "plan-observer"


def agent_instructions(agent: str) -> str:
    """The instructions of ``agent`` (``INTAKE``, ``CV_AGENT``, ``FEEDBACK``, ``PLAN_SUPERVISOR``,
    ``GEAR_AGENT`` or ``PLAN_OBSERVER``)."""
    return (files(__name__) / f"{agent}.md").read_text(encoding="utf-8").strip()
