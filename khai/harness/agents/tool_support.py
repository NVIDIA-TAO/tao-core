# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the agents' tools for plans have in common, whichever way a site runs its plans.

- ``KhaiCvToolSettings``: where the CV config is, the gateway's servers and the limits of an agent
- what a call takes from the turn of the chat that it belongs to (``origin``), and what it shows the user in
  that turn (``show_proposal``)
- the refusals that concern the turn, not the plan (``approval_refused``, ``unasked``, ``not_configured``)
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from khai.core.contracts.tools import ToolFailure, ToolFailureKind
from khai.core.errors import KhaiError, ValidationError
from khai.core.telemetry import TelemetryRecorder
from khai.harness.agents.definitions import ExecutionLimits
from khai.harness.cv.approval import PROPOSAL_NOTICES, proposal_notices
from khai.harness.planning.manager import AUTOMATIC_PREFIX
from khai.harness.tools.registry import ToolContext

DEFAULT_CV_MAX_TOOL_ROUNDS = 12
DEFAULT_CV_MAX_TOOL_CALLS = 32
DEFAULT_CV_TOOL_TIMEOUT_SECONDS = 900.0
DEFAULT_CV_RUN_TIMEOUT_SECONDS = 600.0
DEFAULT_TURN_TIMEOUT_SECONDS = 1200.0
DEFAULT_MAX_HANDOFFS = 2
MAX_OUTPUT_BYTES = 200_000

TEXT_SCHEMA = {"type": "string", "pattern": r"\S"}
# An agent task's ``earlier_reports``: the agent's earlier reports, oldest first.
REPORTS_SCHEMA = {"type": "array", "items": {"type": "string"}}
# The CV agent's name (``cv_agent.CV_AGENT``): only its run in a turn proposed the plan of that turn.
CV_AGENT_NAME = "khai-cv-agent"
APPROVAL_PENDING = "approval_pending"


@dataclass(frozen=True, kw_only=True)
class KhaiCvToolSettings:
    """Where the khai.cv config is, and the agents' tool limits.

    ``config_path`` is every action's config; ``work_dir`` (absolute) is the folder its relative paths
    resolve against, default the config file's own folder. ``max_tool_rounds`` limits the model calls of one
    agent run, ``max_tool_calls`` its tool calls, and ``tool_timeout_seconds`` is each tool call's
    deadline (``cv_agent`` runs a whole CV agent within it). A chat turn lasts at most
    ``turn_timeout_seconds`` and starts at most ``max_handoffs`` CV agent runs; a CV agent or plan
    supervisor run at most ``run_timeout_seconds``. ``compute`` (khai.integrations ``RegisteredCompute``) and
    ``model_store`` are the composition root's injected providers. The gateway supplies its DEFT
    profile in ``vlm_endpoint``, its synthetic-data services in ``sdg_endpoint`` (``/model sdg``) and only
    those profiles' key references and base URLs in ``credentials``.
    Standalone callers may use the older ``llm_endpoint``. ``vlm_check`` is an optional probe, and
    ``log_dir`` (absolute) is the gateway's log folder, which
    ``diagnose`` and ``search_logs`` read; None: no log.
    """

    config_path: Path
    plans_enabled: bool = True
    work_dir: Path | None = None
    log_dir: Path | None = None
    max_tool_rounds: int = DEFAULT_CV_MAX_TOOL_ROUNDS
    max_tool_calls: int = DEFAULT_CV_MAX_TOOL_CALLS
    tool_timeout_seconds: float = DEFAULT_CV_TOOL_TIMEOUT_SECONDS
    run_timeout_seconds: float = DEFAULT_CV_RUN_TIMEOUT_SECONDS
    turn_timeout_seconds: float = DEFAULT_TURN_TIMEOUT_SECONDS
    max_handoffs: int = DEFAULT_MAX_HANDOFFS
    compute: Any = field(default=None, compare=False, repr=False)
    model_store: Any = field(default=None, compare=False, repr=False)
    telemetry: TelemetryRecorder | None = field(default=None, compare=False, repr=False)
    llm_endpoint: Mapping[str, str] | None = field(default=None, compare=False)
    vlm_endpoint: Mapping[str, str] | None = field(default=None, compare=False)
    sdg_endpoint: Mapping[str, Any] | None = field(default=None, compare=False)
    credentials: Mapping[str, str] = field(default_factory=dict, compare=False)
    current_settings: Callable | None = field(default=None, compare=False, repr=False)
    vlm_check: Callable[[str, str], None] | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        for name in ("work_dir", "log_dir"):
            value = getattr(self, name)
            if value is not None and not Path(value).is_absolute():
                raise ValidationError("invalid_cv_setting", f"{name} must be an absolute path")
        for name in ("max_tool_rounds", "max_tool_calls"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValidationError("invalid_cv_setting", f"{name} must be a positive integer")
        if type(self.max_handoffs) is not int or self.max_handoffs < 0:
            raise ValidationError("invalid_cv_setting", "max_handoffs must be zero or more")
        for name in ("tool_timeout_seconds", "run_timeout_seconds", "turn_timeout_seconds"):
            value = getattr(self, name)
            if type(value) not in (int, float) or value <= 0:
                raise ValidationError("invalid_cv_setting", f"{name} must be positive")

    def limits(
        self,
        max_context_tokens: int,
        context_reserve_tokens: int,
        model_timeout_seconds: float,
        *,
        gateway: bool = False,
    ) -> ExecutionLimits:
        """An agent's limits with these tool settings: Intake's (``gateway``) invocation is a whole
        chat turn and may hand work to the CV agent ``max_handoffs`` times; the CV agent's and the
        plan supervisor's are ``run_timeout_seconds`` long and hand nothing off."""
        return ExecutionLimits(
            max_model_turns=self.max_tool_rounds,
            max_tool_calls=self.max_tool_calls,
            max_handoffs=self.max_handoffs if gateway else 0,
            max_context_tokens=max_context_tokens,
            context_reserve_tokens=context_reserve_tokens,
            model_timeout_seconds=model_timeout_seconds,
            tool_timeout_seconds=float(self.tool_timeout_seconds),
            invocation_timeout_seconds=(self.turn_timeout_seconds if gateway else self.run_timeout_seconds),
        )


def refused(error: KhaiError) -> ToolFailure:
    """A definite refusal: nothing has changed, and the agent can read why."""
    info = error.info
    return ToolFailure(
        kind=ToolFailureKind.TOOL_ERROR, message=info.message, details={"error": info.to_dict()}
    )


def refusal(code: str, message: str) -> ToolFailure:
    """A refusal that this turn gets, whatever the plans say."""
    return ToolFailure(kind=ToolFailureKind.TOOL_ERROR, message=message, details={"error": {"code": code}})


def not_configured() -> ToolFailure:
    """Why no plan can be made or go on: the gateway has no model for the plan supervisor."""
    return refusal(
        "deft_not_configured", "Use /model (deft vlm) to set KHAI_DEFT_MODEL and KHAI_DEFT_BASE_URL."
    )


def approval_refused(context: ToolContext) -> ToolFailure | None:
    """Why this turn cannot create the proposed plan; None when it can. Only the user approves a plan: after
    seeing the proposal, and with a message of their own."""
    if any(run.agent.name == CV_AGENT_NAME for run in context.agent_runs):
        message = "The plan was proposed in this turn: show it to the user and wait for their approval"
        return refusal(APPROVAL_PENDING, message)
    if _is_automatic(context):
        message = "This turn has no message of the user: show them the proposal and wait for their approval"
        return refusal(APPROVAL_PENDING, message)
    return None


def unasked(context: ToolContext) -> ToolFailure | None:
    """Why this turn cannot do what only the user decides: KHAI itself has started it, to tell the user
    something. None in a turn that a message of the user has started."""
    if not _is_automatic(context):
        return None
    return refusal(
        "no_user_message",
        "KHAI has started this turn itself, so the user has not said anything about this yet. Tell them what"
        " has happened, and wait for what they say",
    )


def _is_automatic(context: ToolContext) -> bool:
    prompts = context.user_prompts
    return bool(prompts) and prompts[-1]["text"].startswith(AUTOMATIC_PREFIX)


def origin(context: ToolContext) -> dict[str, Any]:
    """What an action of this turn comes from (``ORIGIN``): the user's request of the turn (``request``:
    the last of ``context.user_prompts``, ``{message_id, text}``) and, in a sub-agent's run, the intent
    it was handed (``intent``: the request Intake wrote for the CV agent); each only when known."""
    found: dict[str, Any] = {}
    if context.user_prompts:
        prompt = context.user_prompts[-1]
        found["request"] = {"message_id": str(prompt["message_id"]), "text": str(prompt["text"])}
    intent = (context.handoff or {}).get("intent")
    if isinstance(intent, str):
        found["intent"] = intent
    return found


def show_proposal(context: ToolContext, proposal: Mapping[str, Any] | None) -> None:
    """Replace the turn's proposal notices with those of ``proposal`` (``proposal_notices``: its
    recorded DEFT model, whether it uses synthetic data generation and its warnings); none when there is
    no proposal."""
    for name in PROPOSAL_NOTICES:
        context.reply_notices.pop(name, None)
    if proposal:
        context.reply_notices.update(proposal_notices(proposal))


__all__ = [
    "APPROVAL_PENDING",
    "CV_AGENT_NAME",
    "DEFAULT_CV_MAX_TOOL_CALLS",
    "DEFAULT_CV_MAX_TOOL_ROUNDS",
    "DEFAULT_CV_RUN_TIMEOUT_SECONDS",
    "DEFAULT_CV_TOOL_TIMEOUT_SECONDS",
    "DEFAULT_MAX_HANDOFFS",
    "DEFAULT_TURN_TIMEOUT_SECONDS",
    "KhaiCvToolSettings",
    "MAX_OUTPUT_BYTES",
    "REPORTS_SCHEMA",
    "TEXT_SCHEMA",
    "approval_refused",
    "not_configured",
    "origin",
    "refusal",
    "refused",
    "show_proposal",
    "unasked",
]
