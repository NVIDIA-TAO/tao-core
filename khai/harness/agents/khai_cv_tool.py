# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The khai.cv actions as agent tools: one tool per action, limited to the agent's role.

Roles: the CV agent proposes plans; Intake creates the proposed plan once the user approves it,
resumes a plan its worker's preflight check failed once the user fixed the worker, reads a plan's
state and the evidence of its failures (``DIAGNOSIS_ACTIONS``), posts the user's commands about a
plan (plan commands) and lists the site's models to answer the user's questions about them; the plan
supervisor judges each gear stage of an executing plan (reading the same evidence of a failure),
decides the next step, and replaces or stops a plan when the user commands it.

Each tool is an action of ``cv/loop/actions.py``, registered in the shared ``ToolRegistry``
(``khai_cv_bindings``) and run by the ``ToolDispatcher``: its name is the action's with ``_`` for
``-`` (``task-draft`` is ``task_draft``), its JSON arguments are the action's parameters, and the
actions that change nothing (``READ_ONLY_ACTIONS``) are read-only bindings. A role's tools are its
allowlist (``khai_cv_tool_refs``). A
call runs the action as a function call in this process (``run_action``), on a worker thread
(``run_action_async``). The plan threads reach the actions through ``CvPlanBackend``.
"""

import asyncio
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from khai.core.contracts.tools import ToolDefinition, ToolFailure, ToolFailureKind
from khai.core.errors import KhaiError, ValidationError
from khai.core.telemetry import TelemetryRecorder
from khai.harness.agents.definitions import ExecutionLimits, ToolRef
from khai.harness.agents.guide_tool import GUIDE_TOOL, guide_binding
from khai.harness.agents.guides import AgentGuides
from khai.harness.agents.instructions import CV_AGENT, FEEDBACK, PLAN_SUPERVISOR, agent_instructions
from khai.harness.agents.views import apply_view
from khai.harness.cv.approval import CREATED_NOTICE, PROPOSAL_NOTICES, created_notice, proposal_notices
from khai.harness.cv.loop.actions import (
    ACTIONS,
    ORIGIN,
    USER_MESSAGES,
    USER_PROMPTS,
    Action,
    Kind,
    Param,
    run_action,
)
from khai.harness.cv.loop.plan_index import MAX_ROWS, columns_help
from khai.harness.tools.registry import BoundTool, ToolContext, ToolEffect

DEFAULT_CV_MAX_TOOL_ROUNDS = 12
DEFAULT_CV_MAX_TOOL_CALLS = 32
DEFAULT_CV_TOOL_TIMEOUT_SECONDS = 900.0
DEFAULT_CV_RUN_TIMEOUT_SECONDS = 600.0
DEFAULT_TURN_TIMEOUT_SECONDS = 1200.0
DEFAULT_MAX_HANDOFFS = 2
MAX_OUTPUT_BYTES = 200_000

TOOL_VERSION = "1"
TEXT_SCHEMA = {"type": "string", "pattern": r"\S"}
# An agent task's ``earlier_reports``: the agent's earlier reports, oldest first.
REPORTS_SCHEMA = {"type": "array", "items": {"type": "string"}}

TOOL_RULES = """\
## khai-cv tools

The instructions below name the khai-cv tools you have (`status`, `task_draft`, `plan_propose`…). Each
tool's arguments are named in its schema; `task`, `proposal`, `decision`, `change` and `gears`
are JSON objects.

- Every tool that changes something takes an `idempotency_key`: a new one for each action, the
  same one only to retry the identical call.
- A refused call returns `{"error": {"code", "message", "details"}}` and changes nothing.
- A failed call with `outcome: unknown` may have happened: run `status`, or retry the identical
  call with the same `idempotency_key`.
- You see only the plans of this conversation.
- You do not see tool results from earlier turns. Run `status` again instead of relying on
  values from memory.
- Never invent plan state, values or ids: report only what the tools returned.
"""


@dataclass(frozen=True)
class KhaiCvRole:
    """What one agent may do with khai.cv: its actions, the agent instructions that teach it (if
    any, ``agents/instructions``), extra rules and its guides folder
    (``instructions/playbooks/<guides>``, ``agents/guides.py``: the ``guide`` tool and a refusal's
    attached guide, when it has one)."""

    actions: frozenset[str]
    instructions: str | None = None
    rules: str = ""
    guides: str | None = None


# The actions that create a plan; their output names it.
PLAN_CREATING_ACTIONS = frozenset({"plan-create", "plan-approve", "replan"})
PLAN_COMMAND_ACTION = "plan-command"
APPROVE_ACTION = "plan-approve"
PROPOSE_ACTION = "plan-propose"
RESUME_ACTION = "plan-resume"
RETRY_ACTION = "plan-retry"
FOLLOW_UP_PROPOSE_ACTION = "follow-up-propose"
FOLLOW_UP_APPROVE_ACTION = "follow-up-approve"
CLOSE_ACTION = "close"
# The actions that run a plan: refused ``deft_not_configured`` without a DEFT profile.
EXECUTABLE_PLAN_ACTIONS = (
    PLAN_CREATING_ACTIONS
    | {RESUME_ACTION, RETRY_ACTION, PROPOSE_ACTION, FOLLOW_UP_PROPOSE_ACTION, FOLLOW_UP_APPROVE_ACTION}
    # a study's stop needs no execution provider: it only revokes the study's decisions
    | {"study-propose", "study-approve"}
)
PROPOSAL_ACTION = "plan-proposal"
CATALOG_ACTION = "catalog"
READ_ACTIONS = frozenset({"status", "plan", "attempt", "runs"})
# What explains a failure: a plan attempt's evidence, the plan store's record, the text files and the
# gateway log lines of the conversation's plans (each scoped to them, secrets masked).
DIAGNOSIS_ACTIONS = frozenset({"diagnose", "plan-history", "read-file", "search-logs"})
# What finds and compares past plans, of every conversation on the gateway: the plan index's search.
HISTORY_ACTIONS = frozenset({"plan-search"})
# The actions that change nothing, bound as read-only tools: a failed call is never an unknown
# outcome to reconcile.
# Agent-written code (``schema.code``): reading, diffing and proposing bundles, editing them into
# children (a parent's approval is never inherited); approving, running and promoting them are
# Intake's, after the user saw the preview (the service enforces each bundle's level).
CODE_READ_ACTION, CODE_PROPOSE_ACTION = "code-read", "code-propose"
CODE_DIFF_ACTION, CODE_EDIT_ACTION = "code-diff", "code-edit"
CODE_COMPARE_ACTION, CODE_SESSION_ACTION = "code-compare", "code-session"
CODE_USER_ACTIONS = frozenset({"code-approve", "code-run", "code-next", "code-promote"})
# The bounded experiment studies of an idle task plan: proposing is the CV agent's and Intake's,
# approving the exact scope and stopping it are Intake's (the user confirmed the shown scope);
# its status is read-only like a run's evidence.
STUDY_STATUS_ACTION = "study-status"
STUDY_PROPOSE_ACTION, STUDY_APPROVE_ACTION, STUDY_STOP_ACTION = (
    "study-propose", "study-approve", "study-stop",
)
READ_ONLY_ACTIONS = (
    READ_ACTIONS
    | DIAGNOSIS_ACTIONS
    | HISTORY_ACTIONS
    | {
        PROPOSAL_ACTION, CATALOG_ACTION, CODE_READ_ACTION, CODE_DIFF_ACTION,
        CODE_COMPARE_ACTION, CODE_SESSION_ACTION, STUDY_STATUS_ACTION,
    }
)
APPROVAL_PENDING = "approval_pending"
# The CV agent's name (``cv_agent.CV_AGENT``): only its run in a turn proposed the plan of that turn.
CV_AGENT_NAME = "khai-cv-agent"
DIAGNOSIS_RULES = (
    "- When a plan, a stage or a step failed, call `diagnose` with the `plan_id` (and the `attempt`)"
    " before you explain it. It returns each failed step's `error`, `error_code` and `error_details`"
    " (their `remediation` says what fixes it), what the gear sessions saved (the model files they"
    " downloaded, their run's failed steps with their latest `jobs`: each Job's `result` error, the"
    " end of its log (`output`), its last `progress` and the compute `journal`'s state and"
    " `exit_code`), their last gateway log lines, the plan's execution facts from the gateway log"
    " (`events`: its stages' ends, rate limits, resumes and failed steps and Jobs) and its refused"
    " calls (`refusals`). Explain the cause and the fix from what it returned: name the exact file,"
    " setting or host it shows, and say so when the evidence does not show the cause.\n"
    "- When a draft, a proposal, an approval or a replan was refused, or the failure is not a plan's,"
    " call `diagnose` without a `plan_id`: it returns this conversation's latest refused calls"
    " (`refusals`: each one's `time`, `event`, `error_code`, `reason` and `issues`), the `proposal`"
    " waiting for approval and its `plans`. A refusal of a task that a draft completed has"
    " `from_draft`: which of the draft's tasks was refused (`refused`: `given` or `completed`) and"
    " what the draft changed in it (`changed`: each `path` with its `given` and `completed` value)."
    " When the refused task is the draft's `completed` one and an issue is about a value the draft"
    " wrote (a `changed` path), the request did not cause the refusal: KHAI refused a task it"
    " completed itself, a KHAI defect.\n"
    "- To look further: `read_file` reads a text file a result named by its absolute path (this"
    " conversation's plan folders, gear session records, its Jobs' folders such as a Job's whole"
    " `outputs/operation.log`, the models store's files), a page of"
    " lines at a time (`start`, `next_start`); `search_logs` finds the gateway log lines about this"
    " conversation's plans (`text`, `plan_id`, `since`, `until`); `plan_history` lists every attempt,"
    " stage and step of a plan with their errors, and its plan commands. They read nothing else, and"
    " secrets come back masked.\n"
)

HISTORY_RULES = (
    "- Past plans: `plan_search` and `plan_observations` see every plan this gateway ran, in every"
    " conversation (the other tools see only this conversation's plans). `plan_search` runs one"
    " SQLite `SELECT` (or `WITH` ... `SELECT`) over the table `plans`, one row per plan, and returns"
    f" at most {MAX_ROWS} rows: select the columns you compare, filter with `WHERE`, order with"
    " `ORDER BY`. Times are UTC text in SQLite's form (`created_at >= datetime('now', '-2 days')`);"
    " JSON columns are read with `json_extract` (`json_extract(mining, '$.params.top_k')`), their"
    " elements with `json_each` and their paths with `json_tree`; a configuration without a column is"
    " in `plan_config`. `workflow_kind` tells a full DEFT loop from a single workflow. A refused"
    " query (`invalid_query`) says why and lists the columns: fix it and run it again. Its columns:\n"
    + columns_help()
    + "\n"
)

# The CV agent proposes plans; it never creates one (only the user's approval does).
CODE_RULES = (
    "- When a task needs code no step offers (an unsupported dataset format, a statistic or a"
    " hypothesis test over a run's evidence, a chart, a model part to replace, a code bug), write a"
    " code bundle and `code_propose` it: an `analysis` or `chart` bundle may run on its own within the"
    " plan's budget; a `converter`, `override` or `fix` changes what a plan uses and runs only after"
    " the user approved its preview. A bundle has no network and no credentials, reads its inputs"
    " only and writes only its outputs.\n"
)
CV_AGENT_ROLE = KhaiCvRole(
    actions=READ_ACTIONS
    | {
        "catalog", "model", "task-draft", PROPOSE_ACTION, CODE_READ_ACTION, CODE_PROPOSE_ACTION,
        CODE_DIFF_ACTION, CODE_EDIT_ACTION, CODE_COMPARE_ACTION, CODE_SESSION_ACTION,
        STUDY_PROPOSE_ACTION, STUDY_STATUS_ACTION,
    },
    instructions=CV_AGENT,
    rules="- Give `plan_propose` the same `task` that `task_draft` accepted, with its `digest`.\n"
    + CODE_RULES,
)
PLAN_SUPERVISOR_ROLE = KhaiCvRole(
    actions=READ_ACTIONS
    | DIAGNOSIS_ACTIONS
    | {"catalog", "model", "revision-validate", "propose", "next-stage", "finish"}
    | {
        "replan", "stop", CODE_READ_ACTION, CODE_PROPOSE_ACTION, CODE_DIFF_ACTION,
        CODE_EDIT_ACTION, CODE_COMPARE_ACTION, CODE_SESSION_ACTION, STUDY_STATUS_ACTION,
    },
    instructions=PLAN_SUPERVISOR,
    rules=DIAGNOSIS_RULES + CODE_RULES,
)
# The Feedback agent explains a failure or a plan's history from its evidence, for Intake: it reads
# the conversation's plans, proposal and refused calls, and changes nothing.
FEEDBACK_ROLE = KhaiCvRole(
    actions=READ_ACTIONS | DIAGNOSIS_ACTIONS | HISTORY_ACTIONS | {PROPOSAL_ACTION, CATALOG_ACTION},
    instructions=FEEDBACK,
    rules=DIAGNOSIS_RULES + HISTORY_RULES,
)
# Intake: creates the proposed plan the user approved, resumes a plan that failed its worker's
# preflight check once the user fixed the worker, previews and runs a follow-up for an idle task
# plan or closes one, reads a plan's state, posts the user's commands about a plan and lists the
# site's models for the user's questions about them; it never changes an optimize plan itself.
# It hands the explanation of a failure or of a plan's history to the Feedback agent.
INTAKE_ROLE = KhaiCvRole(
    actions=READ_ACTIONS
    | {CATALOG_ACTION, PLAN_COMMAND_ACTION, PROPOSAL_ACTION, APPROVE_ACTION, RESUME_ACTION, RETRY_ACTION}
    | {FOLLOW_UP_PROPOSE_ACTION, FOLLOW_UP_APPROVE_ACTION, CLOSE_ACTION, CODE_READ_ACTION}
    | {CODE_DIFF_ACTION, CODE_COMPARE_ACTION, CODE_SESSION_ACTION}
    | {STUDY_PROPOSE_ACTION, STUDY_APPROVE_ACTION, STUDY_STATUS_ACTION, STUDY_STOP_ACTION}
    | CODE_USER_ACTIONS,
    rules=(
        "- A code bundle (`code_read`) whose level is `user` runs or reaches a plan only after the"
        " user saw its preview (its files, what it reads and gives, why) and said yes: only then call"
        " `code_approve`. `code_run` runs a bundle on an idle task plan; `code_promote` records the"
        " merge request that brings an approved bundle into its gear.\n"
        "- `plan_proposal` shows the plan proposal waiting for the user's approval. Only when the"
        " user approved it, call `plan_approve` with a new `idempotency_key`: it creates exactly"
        " that plan. It is refused in the turn the proposal was made (`approval_pending`): the"
        " user must see the proposal first.\n"
        "- Read: `status` with the `plan_id` for how a plan is going (while a gear stage runs,"
        " `active.progress` says where its run is: the DEFT `round`, the `running` step, the"
        " `next` one, `steps_done` of `steps_total`, when the teacher's loop time ends and each"
        " finished evaluation's `metrics`), `plan` for its revisions, `runs` for the plan"
        " supervisor's reports. Each of its `attempts` has the `methods` its first stage runs with"
        " (`gap_analysis`, `mining`: each one's `name` and, for one that asks a VLM, its `vlm`: the"
        " configured `model`, `base_url` and `source`). Use these fields for Astra configuration"
        " (empty: its first stage has not started).\n"
        "- You never change an optimize plan yourself. When the user wants to change or stop"
        " one, post it for the plan supervisor with `plan_command`: the `plan_id`, `kind`"
        " (`change` or `stop`), the `text` in your words and a new `idempotency_key`. A task plan"
        " (its status is `idle` when its stage ends) has no supervisor: a follow-up the user"
        " asks for goes through `follow_up_propose` (the `plan_id`, the `change` — `workflow`,"
        " any `inputs` ({from_stage, slot} names the artifact a stage gave), `settings`,"
        " `budget` — and the `reason`), which returns the preview to show the user; only when"
        " the user approves it, call `follow_up_approve`. `close` ends an idle task plan.\n"
        "- A plan whose status is `failed` (its worker did not pass the preflight check, the"
        " gateway could not read one of its input files or its data could not be staged) resumes,"
        " unchanged: only when the user says the problem is fixed and asks to run it again, call"
        " `plan_resume` with the `plan_id` and a new `idempotency_key`. The same plan continues"
        " where it stopped, its worker checked again first. A failed plan with a `resume_at` (its"
        " gap analysis' VLM endpoint rate-limited it, or its worker stopped its Jobs when the worker's"
        " accounting database was unavailable) resumes by itself then; call `plan_resume`"
        " only when the user asks to run it now, and post a `stop` plan command when they want it"
        " stopped instead.\n"
        "- A plan that ended `failed` or `exhausted` retries from where it stopped: only when the"
        " user asks to retry, call `plan_retry` with the `plan_id` and a new `idempotency_key` —"
        " an `exhausted` plan needs the user's raised budget in `retry`"
        " (`{budget: {gpu_hours: <new plan total>}}`); without one it is refused"
        " `budget_exhausted`, so name the current budget and ask for the raised total first. The"
        " failed stage's succeeded steps keep their results; its failed and not-run steps run"
        " again. When you review a failure and `plan` shows `failed`, offer retry (say the worker"
        " is checked again); when it shows `exhausted`, offer retry with a raised GPU budget and"
        " say how much the plan had. Other endings (`stopped`, `candidate_found`, `completed`)"
        " refuse `loop_finished`; one that has not ended refuses `plan_not_ended` — say so.\n"
        "- `catalog` lists every CV teacher available for training (`models`: each one's `id`, `name`,"
        " `model`, `task_profiles` and `metrics`). When the user asks which teachers there are, how"
        " many, or"
        " whether one is supported, call it and answer from its result only.\n"
    ),
    guides="intake",
)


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
    profile in ``vlm_endpoint`` and only that profile's key reference and base URL in ``credentials``.
    Standalone callers may use the older ``llm_endpoint``. ``plans_enabled`` is False without a DEFT
    profile: the plan-executing tools then refuse ``deft_not_configured``.
    ``vlm_check`` is the composition root's check of a VLM model a request chooses at one of those
    endpoints (``model, base_url`` -> None, raising the failure), which a draft runs
    (``PlanCompiler``); None: no check. ``log_dir`` (absolute) is the gateway's log folder, which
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


def tool_name(action: str) -> str:
    """The tool name of a khai.cv action: ``task-draft`` is ``task_draft``."""
    return action.replace("-", "_")


def role_guides(role: KhaiCvRole) -> AgentGuides | None:
    """The role's loaded guides (``agents/guides.py``): the packaged playbooks of
    ``instructions/playbooks/<role.guides>``; None when the role has none."""
    if role.guides is None:
        return None
    return AgentGuides.load("khai.harness.agents.instructions", role.guides)


def khai_cv_bindings(settings: KhaiCvToolSettings) -> tuple[BoundTool, ...]:
    """One registry binding per action an agent role may use, and the ``guide`` tool of each role
    that has guides: read actions are read-only."""
    agent_actions = (
        CV_AGENT_ROLE.actions | PLAN_SUPERVISOR_ROLE.actions | FEEDBACK_ROLE.actions | INTAKE_ROLE.actions
    )
    action_bindings = tuple(
        BoundTool(
            definition=_definition(action),
            handler=KhaiCvActionHandler(settings, action),
            effect=(ToolEffect.READ_ONLY if action in READ_ONLY_ACTIONS else ToolEffect.SIDE_EFFECTING),
            max_output_bytes=MAX_OUTPUT_BYTES,
        )
        for action in sorted(agent_actions)
    )
    guide_bindings = tuple(
        guide_binding(guides)
        for role in (INTAKE_ROLE, CV_AGENT_ROLE, PLAN_SUPERVISOR_ROLE, FEEDBACK_ROLE)
        if (guides := role_guides(role)) is not None
    )
    return action_bindings + guide_bindings


def khai_cv_tool_refs(role: KhaiCvRole) -> tuple[ToolRef, ...]:
    """The role's allowlist: its actions' tools and its ``guide`` tool (if it has guides), sorted
    by name."""
    refs = [ToolRef(name=tool_name(action), version=TOOL_VERSION) for action in sorted(role.actions)]
    if role.guides is not None:
        refs.append(GUIDE_TOOL)
        refs.sort(key=lambda ref: ref.name)
    return tuple(refs)


def khai_cv_instructions(role: KhaiCvRole) -> str:
    """The tool rules, the role's rules, the role's agent instructions (if it has them) and the
    table of its guide topics (if it has guides)."""
    rules = TOOL_RULES + role.rules
    instructions = rules if role.instructions is None else f"{rules}\n{agent_instructions(role.instructions)}"
    guides = role_guides(role)
    if guides is not None:
        instructions = f"{instructions}\n\n{guides.table()}"
    return instructions


class KhaiCvActionHandler:
    """Run one khai.cv action for a tool call and return its JSON output as ``{"result": …}``.

    The action runs as a function call on a worker thread (so the event loop stays free while it
    waits for the loop lock), with the configured config and the context's owner (so each
    conversation sees only its own plans and idempotency keys). An action's refusal is returned as
    a definite failure carrying the error, so the model can correct itself. A plan the action
    creates is recorded as ``context.created_plan_id``, and an action that keeps the user's prompts
    (``USER_PROMPTS``: ``plan-create``, ``plan-approve``) gets ``context.user_prompts``; a posted
    plan command or a resumed plan sets
    ``context.posted_command`` (both wake the plan scheduler). ``plan-approve`` is refused
    (``approval_pending``) in a turn that ran the CV agent: the proposal it made has not been shown
    to the user yet.
    """

    def __init__(self, settings: KhaiCvToolSettings, action: str) -> None:
        self._settings = settings
        self._action = action

    async def __call__(
        self, arguments: Mapping[str, Any], context: ToolContext
    ) -> Mapping[str, Any] | ToolFailure:
        if self._action == APPROVE_ACTION and any(
            run.agent.name == CV_AGENT_NAME for run in context.agent_runs
        ):
            return _refused(
                {"code": APPROVAL_PENDING},
                "The plan was proposed in this turn: show it to the user and wait for their approval",
                context,
            )
        settings = self._settings
        if settings.current_settings and self._action in (
            PLAN_CREATING_ACTIONS | {"task-draft", PROPOSE_ACTION, PROPOSAL_ACTION}
        ):
            settings = settings.current_settings()
        if not settings.plans_enabled and self._action in EXECUTABLE_PLAN_ACTIONS:
            return _refused(
                {"code": "deft_not_configured"},
                "Use /model (deft vlm) to set KHAI_DEFT_MODEL and KHAI_DEFT_BASE_URL.",
                context,
            )
        spec = ACTIONS[self._action]
        call = dict(arguments)
        # an agent-only parameter chooses an ``agent_view`` detail; it never reaches the action
        agent_params = {param.name for param in spec.params if param.agent_only}
        if agent_params:
            arguments = {key: value for key, value in arguments.items() if key not in agent_params}
        origin = _request_origin(context)
        if origin is not None and ORIGIN in spec.params:
            arguments = {**arguments, "origin": origin}
        if context.user_texts and USER_MESSAGES in spec.params:
            arguments = {**arguments, "user_messages": list(context.user_texts)}
        if USER_PROMPTS in spec.params:
            arguments = {**arguments, USER_PROMPTS.name: list(context.user_prompts)}
        try:
            output = await run_action_async(settings, context.owner, self._action, arguments)
        except KhaiError as error:
            info = error.info
            return _refused(info.to_dict(), info.message, context)
        if self._action in PLAN_CREATING_ACTIONS:
            context.created_plan_id = output["plan_id"]
        if self._action in (PLAN_COMMAND_ACTION, RESUME_ACTION, RETRY_ACTION):
            context.posted_command = True
        if self._action == PROPOSE_ACTION:
            _show_proposal(context, output)
        elif self._action == PROPOSAL_ACTION and context.parent_invocation_id is None:
            # A Feedback agent may inspect the proposal privately while investigating a failure.
            _show_proposal(context, output["proposal"])
        elif self._action == APPROVE_ACTION:
            _show_proposal(context, None)
            context.reply_notices[CREATED_NOTICE] = created_notice(output)
        if spec.agent_view is not None:
            output = apply_view(spec.agent_view, output, call)
        if self._action == PROPOSE_ACTION:
            # The run hands the proposal's agent view back next to the report: the ``cv_agent``
            # tool's caller reads it without a second tool result (``AgentRun.attachments``).
            context.attachments["proposal"] = output
        return {"result": output}


def _refused(error: Mapping[str, Any], message: str, context: ToolContext) -> ToolFailure:
    """A definite refusal carrying the error. When the calling agent has guides
    (``context.guides``, ``agents/guides.py``) and a guide claims the error's code, the guide's
    text rides the refusal as ``error.details.guide`` — once per topic per invocation
    (``context.shown``)."""
    error = dict(error)
    guide = context.guides.for_code(error.get("code")) if context.guides is not None else None
    if guide is not None and guide.topic not in context.shown:
        context.shown.add(guide.topic)
        error["details"] = {**dict(error.get("details") or {}), "guide": guide.text}
    return ToolFailure(
        kind=ToolFailureKind.TOOL_ERROR, message=message, details={"error": error}
    )


def _request_origin(context: ToolContext) -> Mapping[str, Any] | None:
    """What an action of this turn comes from (``ORIGIN``): the user's request of the turn
    (``request``: the last of ``context.user_prompts``, else ``context.request_message``,
    ``{message_id, text}``) and, in a sub-agent's run, the intent it was handed (``intent``: the
    request Intake wrote for the CV agent); each only when known. None outside a chat turn (the
    plan threads' calls)."""
    origin: dict[str, Any] = {}
    message = (
        context.user_prompts[-1] if context.user_prompts else context.request_message
    )
    if isinstance(message, Mapping) and message.get("message_id"):
        origin["request"] = {"message_id": str(message["message_id"]), "text": str(message.get("text", ""))}
    intent = (context.handoff or {}).get("intent")
    if isinstance(intent, str):
        origin["intent"] = intent
    return origin or None


def _show_proposal(context: ToolContext, proposal: Mapping[str, Any] | None) -> None:
    """Replace the turn's proposal notices with those of ``proposal`` (``proposal_notices``: its
    recorded DEFT model and its warnings); none when there is no proposal."""
    for name in PROPOSAL_NOTICES:
        context.reply_notices.pop(name, None)
    if proposal:
        context.reply_notices.update(proposal_notices(proposal))


async def run_action_async(
    settings: KhaiCvToolSettings, owner: str, action: str, values: Mapping[str, Any]
) -> Any:
    """Run one khai.cv action on a worker thread, so the event loop stays free while it waits for
    the loop lock; raises the action's error."""
    providers = {
        "compute": settings.compute,
        "model_store": settings.model_store,
        "base": settings.work_dir,
        "telemetry": settings.telemetry,
        "llm_endpoint": settings.llm_endpoint,
        "vlm_endpoint": settings.vlm_endpoint,
        "credentials": settings.credentials,
        "vlm_check": settings.vlm_check,
        "log_dir": settings.log_dir,
    }
    return await asyncio.to_thread(run_action, settings.config_path, owner, action, values, **providers)


def _definition(action: str) -> ToolDefinition:
    spec = ACTIONS[action]
    return ToolDefinition(
        name=tool_name(action),
        version=TOOL_VERSION,
        description=f"khai-cv {action}: {spec.help}",
        input_schema=_input_schema(spec),
    )


def _input_schema(action: Action) -> dict[str, Any]:
    """The tool's JSON schema: the action's parameters, without the plan runtime's own."""
    params = [param for param in action.params if not param.internal]
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [param.name for param in params if param.required],
        "properties": {param.name: _property(param) for param in params},
    }


def _property(param: Param) -> dict[str, Any]:
    if param.schema is not None:
        schema: dict[str, Any] = dict(param.schema())
    elif param.kind is Kind.JSON:
        schema = {"type": "object"}
    elif param.kind is Kind.INTEGER:
        schema = {"type": "integer", "minimum": 1}
    elif param.choices:
        schema = {"type": "string", "enum": list(param.choices)}
    else:
        schema = dict(TEXT_SCHEMA)
    return {**schema, "description": param.help}
