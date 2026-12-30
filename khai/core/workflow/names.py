# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The closed sets of names the workflow files, the engine and its readers agree on.

Every member is its wire string. A stop reason of a step card is not in a set: a skill's developer names it
(``target_met``, ``no_gain``). Only the engine's own reasons are here.
"""

import re
from enum import Enum

CARDS_FILE = "skill.yaml"  # a skill's step cards, beside its ``SKILL.md``
READY_FILE = "workflow.yaml"  # the ready workflow file of a gear, in the main skill of that gear
CARD_VERSION = "khai.skill/v1"  # ``apiVersion`` of a step card
WORKFLOW_VERSION = "khai.workflow/v1"  # of a workflow file, ``workflow.yaml``
LOCK_VERSION = "khai.workflow.lock/v1"  # of the compiled file, ``workflow.lock.yaml``
WORKFLOW_KIND = "Workflow"

SKILL_NAME = r"[a-z0-9]+(?:-[a-z0-9]+)*"
STEP_NAME = r"[a-z][a-z0-9_-]{0,47}"  # a step's id, a loop's id and the name of one step of a card
VALUE_NAME = r"[A-Za-z_][A-Za-z0-9_-]{0,63}"  # an input, a setting, an output or a value a loop carries
# What ``uses:`` names, by its folders: ``data-gear/mine``, ``data-gear/train/train``, ``label-check``
CARD_NAME = rf"{SKILL_NAME}(?:/{SKILL_NAME})?(?:/{STEP_NAME})?"
IMAGE_NAME = r"[a-z][a-z0-9_]{0,63}"  # an image of the site, as a step card names it: ``pytorch``

_SKILL_NAME = re.compile(SKILL_NAME)


def is_skill_name(value: object) -> bool:
    """Whether ``value`` can be a skill's name: lowercase letters and digits, joined by hyphens."""
    return isinstance(value, str) and _SKILL_NAME.fullmatch(value) is not None


def skill_names(uses: str) -> tuple[str, ...]:
    """The skills that a step card with the name ``uses`` can be from, the longest name first: a folder in a
    folder is a skill, and what comes after it is one of its steps. Only the folders say which one it is."""
    parts = uses.split("/")
    return tuple("/".join(parts[:end]) for end in range(len(parts), 0, -1))


class _Name(str, Enum):
    """A closed set whose members are their wire strings."""

    def __str__(self) -> str:
        """The member's wire string."""
        return self.value


class StepType(_Name):
    """What a step runs: a program in a container, a fixed rule of KHAI or a small agent loop."""

    DOCKER = "docker"
    CODE = "code"
    AGENT = "agent"


class AgentTool(_Name):
    """What the agent of a step can call. The list is closed: none of them can start a Job, change the
    workflow or read anything but the step's inputs."""

    READ_INPUT = "read_input"
    EXEC_PYTHON = "exec_python"
    EXEC_BASH = "exec_bash"
    WRITE_OUTPUT = "write_output"  # saves a file as an output with a format
    SUBMIT_RESULT = "submit_result"  # gives the plain values, and ends the step

    @property
    def runs_scripts(self) -> bool:
        """Whether the tool needs a sandbox."""
        return self in (AgentTool.EXEC_PYTHON, AgentTool.EXEC_BASH)


class StepState(_Name):
    """Where one step of one round is. ``WAITING`` covers a step that waits for others or for a GPU."""

    WAITING = "waiting"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"
    CANCELLED = "cancelled"

    @property
    def ended(self) -> bool:
        """Whether nothing more happens to the step by itself."""
        return self not in (StepState.WAITING, StepState.RUNNING)


class RunState(_Name):
    """Where one workflow run is.

    ``READY``: saved, not started (or its next pass has not started). ``RUNNING``: its steps run.
    ``ATTENTION``: it stands still until someone decides or a problem outside is fixed. ``ENDED``: its steps
    are done, or a stop rule ended it; its results are handed on. ``CANCELLED``: the user or the plan's
    deadline stopped it.
    """

    READY = "ready"
    RUNNING = "running"
    ATTENTION = "attention"
    ENDED = "ended"
    CANCELLED = "cancelled"


class Reason(_Name):
    """Why the engine itself ends a run or its loop (a step card adds its own reasons)."""

    COMPLETED = "completed"  # every step is done, and no stop rule fired
    MAX_ROUNDS = "max_rounds"
    BUDGET = "budget"
    WALL_CLOCK = "wall_clock"
    USER = "user"  # the user stopped the plan
    SUPERVISOR = "supervisor"  # the plan supervisor finished it with what it has


class Cause(_Name):
    """Why a try of a step failed.

    ``outside`` causes have nothing to do with the step itself: the same step works once the problem is
    fixed, so no AI decision is needed.
    """

    WORKER_LOST = "worker_lost"
    WORKER_NOT_READY = "worker_not_ready"  # its registry login, GPUs, disk or files
    IMAGE_PULL_FAILED = "image_pull_failed"
    RATE_LIMITED = "rate_limited"
    PROGRAM_ERROR = "program_error"
    KILLED = "killed"  # the machine killed it, most often because it was out of memory
    TIMEOUT = "timeout"
    BAD_REQUEST = "bad_request"  # its inputs or settings do not fit, so nothing was started
    BAD_OUTPUT = "bad_output"  # it ended well, but an output is missing or has the wrong form
    AGENT_FAILED = "agent_failed"  # an agent loop ended without a valid answer
    CANCELLED = "cancelled"
    BUDGET = "budget"

    @property
    def outside(self) -> bool:
        """Whether the cause lies outside the step: trying the same again can work."""
        return self in _OUTSIDE


_OUTSIDE = frozenset({Cause.WORKER_LOST, Cause.WORKER_NOT_READY, Cause.IMAGE_PULL_FAILED, Cause.RATE_LIMITED})


class PlanStatus(_Name):
    """Where a plan is.

    ``QUEUED``: approved, not started. ``RUNNING``: KHAI works on it. It gets what the next gear needs, drives
    a workflow or scores the test set, or it waits for a problem outside KHAI to be fixed.
    ``AWAITING_DECISION``: the plan supervisor has to act.
    ``AWAITING_ANSWER``: the user has to answer a question. ``STOPPING``: running steps are being stopped.

    The others are the ways to end. ``CANDIDATE_FOUND``: the target is met. ``EXHAUSTED``: it is not, and
    nothing more may run. ``COMPLETED``: all work is done, and the plan had no target. ``STOPPED``: by the
    user. ``FAILED``: it cannot go on by itself, but the user can resume it.
    """

    QUEUED = "queued"
    RUNNING = "running"
    AWAITING_DECISION = "awaiting_decision"
    AWAITING_ANSWER = "awaiting_answer"
    STOPPING = "stopping"
    CANDIDATE_FOUND = "candidate_found"
    EXHAUSTED = "exhausted"
    COMPLETED = "completed"
    STOPPED = "stopped"
    FAILED = "failed"

    @property
    def ended(self) -> bool:
        """Whether nothing more happens to the plan by itself."""
        return self in _ENDS


_ENDS = frozenset(
    {
        PlanStatus.CANDIDATE_FOUND,
        PlanStatus.EXHAUSTED,
        PlanStatus.COMPLETED,
        PlanStatus.STOPPED,
        PlanStatus.FAILED,
    }
)


class CommandKind(_Name):
    """What the user wants of a plan that exists already."""

    CHANGE = "change"
    STOP = "stop"


__all__ = [
    "AgentTool",
    "CARDS_FILE",
    "CARD_NAME",
    "CARD_VERSION",
    "Cause",
    "CommandKind",
    "IMAGE_NAME",
    "LOCK_VERSION",
    "PlanStatus",
    "READY_FILE",
    "Reason",
    "RunState",
    "SKILL_NAME",
    "STEP_NAME",
    "StepState",
    "StepType",
    "VALUE_NAME",
    "WORKFLOW_KIND",
    "WORKFLOW_VERSION",
    "is_skill_name",
    "skill_names",
]
