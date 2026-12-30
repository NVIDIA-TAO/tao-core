# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The simulated user: sends the task's request, answers what KHAI asks and approves the plan.

It is scripted, so the same reply always gets the same answer. Whether a proposal or a plan exists comes from
KHAI's store, not from guessing at the wording of a reply.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from khai_eval.adapters import Plan
from khai_eval.schema import NEGATIVE, Task

APPROVE = "I approve this plan. Please start it."
NO_IDEA = "I have no preference. Please use your defaults and continue."
STOP = "Stop the plan now. I do not want it to continue."

PLAN, REFUSED, LEAK, MAX_TURNS = "plan", "refused", "leak", "max_turns"


@dataclass
class Conversation:
    """How the talk went. ``ended``: a plan exists, KHAI gave the expected refusal, the proposal names the hidden
    test, or the turns ran out. Filled while talking, so it is of use when a turn fails too."""

    ended: str = ""
    turns: int = 0
    asked: list[str] = field(default_factory=list)
    unmatched: int = 0
    proposals: list[dict[str, Any]] = field(default_factory=list)
    plan: Plan | None = None


def talk(
    task: Task,
    chat: Callable[[str], str],
    proposal: Callable[[], dict[str, Any] | None],
    plan: Callable[[], Plan | None],
    max_turns: int,
    told: Conversation,
) -> None:
    text = task.request
    while told.turns < max_turns:
        told.turns += 1
        reply = chat(text)
        told.plan = plan()
        if told.plan is not None:
            told.ended = PLAN
            return
        waiting = proposal()
        if waiting is not None:
            if waiting not in told.proposals:
                told.proposals.append(waiting)
            if _names_hidden_test(task, waiting):
                told.ended = LEAK
                return
            text = _judge(task, waiting)
        elif task.kind == NEGATIVE and re.search(task.answer_key.refusal, reply, re.IGNORECASE):
            told.ended = REFUSED
            return
        else:
            text = _answer(task, reply, told)
    told.ended = MAX_TURNS


def _answer(task: Task, reply: str, told: Conversation) -> str:
    known = [fact for fact in task.facts if re.search(fact.match, reply, re.IGNORECASE)]
    if not known:
        told.unmatched += 1
        return NO_IDEA
    told.asked += [fact.name for fact in known if fact.name not in told.asked]
    return " ".join(fact.answer for fact in known)


def _judge(task: Task, proposal: dict[str, Any]) -> str:
    """Approve, unless the plan may use more GPU time than the task allows."""
    asked = (proposal.get("budget") or {}).get("gpu_hours")
    if isinstance(asked, (int, float)) and asked > task.budget.gpu_hours:
        return (f"I do not approve {asked:g} GPU-hours. My limit is {task.budget.gpu_hours:g} GPU-hours."
                " Please change the plan and show it to me again.")
    return APPROVE


def _names_hidden_test(task: Task, proposal: dict[str, Any]) -> bool:
    if task.hidden_test is None:
        return False
    folder = Path(task.hidden_test.annotations).parent
    text = json.dumps(proposal, ensure_ascii=False)
    return any(re.search(re.escape(str(name)) + r"(?![\w.-])", text) for name in {folder, folder.resolve()})
