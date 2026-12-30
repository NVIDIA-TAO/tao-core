# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The agents' tools for plans.

Each tool is one entry of ``plan_tools``: what the model reads about it, its arguments, and what it does. An
agent has the tools of its role (``INTAKE_TOOLS``, ``CV_AGENT_TOOLS``, ``SUPERVISOR_TOOLS``,
``FEEDBACK_TOOLS``) and no other.

The rules for plans are enforced by the plans themselves (``khai.harness.workflow.plans.service``): a call at
the wrong time is refused, with the reason, and changes nothing. What is checked here is about the turn that a
call belongs to, which the plans do not know:

- only a turn that a message of the user has started can do what the user decides (``approval_refused``,
  ``unasked``)
- the plan supervisor changes only the plan that it was woken for
- without a model for the plan supervisor, no plan is made and none goes on

Some tools have the name of an old one (the CV tools of earlier versions), so these have a version of their
own.
"""

import asyncio
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from khai.core.contracts.tools import ToolDefinition, ToolFailure
from khai.core.errors import KhaiError
from khai.core.workflow.names import CommandKind
from khai.harness.agents.definitions import ToolRef
from khai.harness.agents.plan_observations import PlanFacts
from khai.harness.agents.tool_support import (
    MAX_OUTPUT_BYTES,
    TEXT_SCHEMA,
    approval_refused,
    not_configured,
    origin,
    refusal,
    refused,
    show_proposal,
    unasked,
)
from khai.harness.cv.approval import CREATED_NOTICE, created_notice
from khai.harness.cv.report.plan_index import MAX_ROWS, PastPlans
from khai.harness.cv.site_requests import SiteRequests, request_schema
from khai.harness.readers import DEFAULT_LOG_LINES as GATEWAY_LINES
from khai.harness.readers import MAX_LOG_LINES as MAX_GATEWAY_LINES
from khai.harness.tools.registry import BoundTool, ToolContext, ToolEffect
from khai.harness.workflow.plans.backend import WorkflowPlanBackend
from khai.harness.workflow.plans.evidence import PlanEvidence
from khai.harness.workflow.plans.records import Plan
from khai.harness.workflow.plans.service import PlanService
from khai.harness.workflow.plans.view import LOG_LINES, MAX_LOG_LINES, PlanView

TOOL_VERSION = "2"
REPORTS, MAX_REPORTS = 5, 20  # how many reports of the agents one call gives

# ---- which agent has which tools ---------------------------------------------------------------------------
READING_TOOLS = (
    "status",
    "plan",
    "reports",
    "workflow_status",
    "workflow_file",
    "step_result",
    "step_logs",
)
INTAKE_TOOLS = (
    *READING_TOOLS,
    "catalog",
    "plan_proposal",
    "plan_approve",
    "plan_command",
    "plan_answer",
    "plan_resume",
)
CV_AGENT_TOOLS = ("status", "plan", "catalog", "model", "task_draft", "plan_propose")
SUPERVISOR_TOOLS = (
    *READING_TOOLS,
    "catalog",
    "model",
    "workflow_compile",
    "workflow_run",
    "workflow_cancel",
    "ask_user",
    "finish",
    "replan",
)
FEEDBACK_TOOLS = (
    *READING_TOOLS,
    "catalog",
    "plan_proposal",
    "diagnose",
    "plan_history",
    "read_file",
    "search_logs",
    "plan_search",
)

TOOL_RULES = """\
## The tools for plans

The instructions name the tools that you have for plans (`status`, `task_draft`, `plan_propose`…). The schema
of a tool names its arguments. `task`, `change` and `settings` are JSON objects; `workflow` is the text of a
YAML file.

- Every tool that changes something takes an `idempotency_key`: a new one for each action, the same one only
  to repeat the identical call.
- A refused call returns `{"error": {"code", "message", "details"}}` and has changed nothing.
- A failed call with `outcome: unknown` may have happened. Look with `status`, or repeat the identical call
  with the same `idempotency_key`.
- You see only the plans of this conversation.
- You do not see what a tool returned in an earlier turn. Call it again instead of relying on your memory.
- Never invent the state, a value or an id of a plan: report only what the tools returned.
"""


class Plans(Protocol):
    """The plans of a gateway (``khai.harness.cv.plan.gateway.CvPlans``)."""

    service: PlanService
    backend: WorkflowPlanBackend
    evidence: PlanEvidence
    past_plans: PastPlans

    def requests(self) -> SiteRequests:
        """What a request for a plan can ask for now."""
        ...


@dataclass(frozen=True)
class Call:
    """One call of a tool: its ``arguments``, which fit the tool's schema, and the turn it belongs to."""

    plans: Plans
    context: ToolContext
    arguments: Mapping[str, Any]

    @property
    def owner(self) -> str:
        """The conversation whose plans the call may see and change."""
        return self.context.owner

    @property
    def ids(self) -> tuple[str, str]:
        """Who calls, and the id of the call: what each call of the plans that changes something takes."""
        return self.owner, self.arguments["idempotency_key"]

    @property
    def view(self) -> PlanView:
        """The plans as people and agents see them."""
        return self.plans.backend.view

    @property
    def plan(self) -> Plan:
        """The plan that the call names. One of another conversation is as unknown as one that does not
        exist."""
        return self.plans.service.owned(self.owner, self.arguments["plan_id"])

    def given(self, *names: str) -> dict[str, Any]:
        """Those of the arguments that the model has given."""
        return {name: self.arguments[name] for name in names if name in self.arguments}


@dataclass(frozen=True)
class PlanTool:
    """One tool. ``help`` and ``properties`` (its arguments, as JSON schemas) are what the model reads. Every
    argument is required except the ``optional`` ones. ``run`` does the work, on a thread of its own, and
    gives what the model gets.

    ``writes``: the tool changes something, so each call has an ``idempotency_key``. ``plans_only``: it is
    refused while the gateway has no model for the plan supervisor. ``refuses``: why this turn may not call
    it, or None. ``after``: what the turn has to know of a call that went well."""

    name: str
    help: str
    run: Callable[[Call], Any]
    properties: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    optional: tuple[str, ...] = ()
    writes: bool = False
    plans_only: bool = False
    refuses: Callable[[Call], ToolFailure | None] = lambda call: None
    after: Callable[[ToolContext, Any], None] = lambda context, output: None

    def definition(self) -> ToolDefinition:
        """The tool as the model sees it."""
        properties = {**self.properties, **({"idempotency_key": _KEY} if self.writes else {})}
        schema = {
            "type": "object",
            "additionalProperties": False,
            "required": [name for name in properties if name not in self.optional],
            "properties": properties,
        }
        return ToolDefinition(
            name=self.name, version=TOOL_VERSION, description=self.help, input_schema=schema
        )


class PlanToolHandler:
    """Runs one tool. The model gets ``{"result": …}``, or the error of a refused call."""

    def __init__(self, tool: PlanTool, plans: Plans, configured: Callable[[], bool]) -> None:
        self._tool, self._plans, self._configured = tool, plans, configured

    async def __call__(
        self, arguments: Mapping[str, Any], context: ToolContext
    ) -> Mapping[str, Any] | ToolFailure:
        tool, call = self._tool, Call(self._plans, context, arguments)
        if tool.plans_only and not self._configured():
            return not_configured()
        refusal_now = tool.refuses(call)
        if refusal_now is not None:
            return refusal_now
        try:
            output = await asyncio.to_thread(tool.run, call)
        except KhaiError as error:
            return refused(error)
        tool.after(context, output)
        return {"result": output}


def plan_tool_bindings(plans: Plans, configured: Callable[[], bool] = lambda: True) -> tuple[BoundTool, ...]:
    """Every tool, bound to ``plans``. ``configured``: whether the gateway has a model for the plan
    supervisor now."""
    return tuple(
        BoundTool(
            definition=tool.definition(),
            handler=PlanToolHandler(tool, plans, configured),
            effect=ToolEffect.SIDE_EFFECTING if tool.writes else ToolEffect.READ_ONLY,
            max_output_bytes=MAX_OUTPUT_BYTES,
        )
        for tool in plan_tools()
    )


def plan_tool_refs(names: tuple[str, ...]) -> tuple[ToolRef, ...]:
    """The tools of a role, as an agent definition names them."""
    return tuple(ToolRef(name=name, version=TOOL_VERSION) for name in names)


def past_plan_facts(plans: Plans) -> PlanFacts:
    """How ``plan_observations`` reads the facts of past plans."""

    async def read(owner: str, plan_ids: Sequence[str]) -> Mapping[str, Any]:
        return await asyncio.to_thread(plans.past_plans.facts, list(plan_ids))

    return read


# ---- the tools ---------------------------------------------------------------------------------------------
def _text(help: str) -> dict[str, Any]:
    return {**TEXT_SCHEMA, "description": help}


def _count(help: str, most: int | None = None) -> dict[str, Any]:
    return {"type": "integer", "minimum": 1, **({"maximum": most} if most else {}), "description": help}


_KEY = _text("A new id for each action; the same one only to repeat the identical call")
_PLAN = _text("The id of the plan")
_GEAR = _text("The gear, such as data, data-2 or the name of a pipeline. Without it: the newest one")
_STEP = _text("The full name of the step, such as rounds.train")
_ROUND = _count("The round. Without it: the last round that has the step")


def plan_tools() -> tuple[PlanTool, ...]:
    """Every tool."""
    return (
        *_reading_tools(),
        *_evidence_tools(),
        *_request_tools(),
        *_user_tools(),
        *_supervisor_tools(),
    )


def _reading_tools() -> tuple[PlanTool, ...]:
    """How a plan stands, and everything that its workflows have made."""
    return (
        PlanTool(
            "status",
            "How a plan stands: its status and why, what has to happen next, its gears with what they used,"
            " and the steps that run now. Without a plan_id: the plans of this conversation.",
            lambda call: (
                call.view.whole(call.plan) if "plan_id" in call.arguments else call.view.listed(call.owner)
            ),
            {"plan_id": _PLAN},
            optional=("plan_id",),
        ),
        PlanTool(
            "plan",
            "What the user approved: the complete request (spec.source_task), the values that KHAI added, and"
            " the plan that it goes on from (continues), if any. Also the settings that the user agreed to"
            " since, and the workflow files of the plan.",
            lambda call: call.view.approved(call.plan),
            {"plan_id": _PLAN},
        ),
        PlanTool(
            "reports",
            "The last reports of the plan supervisor about a plan, oldest first.",
            lambda call: call.view.reports(call.plan, call.arguments.get("last", REPORTS)),
            {"plan_id": _PLAN, "last": _count(f"How many. Without it: {REPORTS}", MAX_REPORTS)},
            optional=("last",),
        ),
        PlanTool(
            "workflow_status",
            "The workflow of a gear, step by step: the state of each step, its round, worker and GPU time,"
            " what it waits for, and why it failed.",
            lambda call: call.view.workflow(call.plan, **call.given("gear")),
            {"plan_id": _PLAN, "gear": _GEAR},
            optional=("gear",),
        ),
        PlanTool(
            "workflow_file",
            "The text of the newest workflow file of a plan, right or wrong. A wrong one comes with its"
            " problems. For a gear that has no file yet, it is the one that an earlier plan has run"
            " (earlier_file in the status), with the id of this plan in it.",
            lambda call: call.view.workflow_file(call.plan, **call.given("gear", "version")),
            {"plan_id": _PLAN, "gear": _GEAR, "version": _count("The version. Without it: the newest file")},
            optional=("gear", "version"),
        ),
        PlanTool(
            "step_result",
            "What a step was given and what came out of it: its inputs, settings, outputs and error.",
            lambda call: call.view.step_result(
                call.plan, call.arguments["step"], **call.given("round", "gear")
            ),
            {"plan_id": _PLAN, "step": _STEP, "round": _ROUND, "gear": _GEAR},
            optional=("round", "gear"),
        ),
        PlanTool(
            "step_logs",
            "The end of the log of a step, with its error. A step that still runs has a log too.",
            lambda call: call.view.step_logs(
                call.plan, call.arguments["step"], **call.given("round", "gear", "lines")
            ),
            {
                "plan_id": _PLAN,
                "step": _STEP,
                "round": _ROUND,
                "gear": _GEAR,
                "lines": _count(f"How many lines. Without it: {LOG_LINES}", MAX_LOG_LINES),
            },
            optional=("round", "gear", "lines"),
        ),
    )


def _evidence_tools() -> tuple[PlanTool, ...]:
    """What explains a failure, and what finds the plans of the past."""
    log_time = "YYYY-MM-DD, YYYY-MM-DD HH:MM or YYYY-MM-DD HH:MM:SS"
    return (
        PlanTool(
            "diagnose",
            "The evidence of what went wrong. With a plan_id: the failed steps of the plan with their errors,"
            " their files and the end of their logs, its wrong workflow files, and the calls about it that"
            " KHAI refused. Without one: the refused calls of this conversation, its proposal and its plans.",
            lambda call: (
                call.plans.evidence.of_plan(call.plan)
                if "plan_id" in call.arguments
                else call.plans.evidence.of_conversation(call.owner)
            ),
            {"plan_id": _PLAN},
            optional=("plan_id",),
        ),
        PlanTool(
            "plan_history",
            "Everything that has happened to a plan, oldest first: its workflow files, rounds and steps, what"
            " failed and was tried again, the commands, the questions and their answers.",
            lambda call: call.plans.evidence.history(call.plan),
            {"plan_id": _PLAN},
        ),
        PlanTool(
            "read_file",
            "A page of a text file from the folder of a plan of this conversation, or from the models of this"
            " site.",
            lambda call: call.plans.evidence.read_file(
                call.owner, call.arguments["path"], **call.given("start")
            ),
            {
                "path": _text("The full path of the file, as another result names it"),
                "start": _count(
                    "The first line to read. Without it: 1. The next_start of a result is where its next"
                    " page starts"
                ),
            },
            optional=("start",),
        ),
        PlanTool(
            "search_logs",
            "The newest lines of the gateway's log about a plan, or about this conversation and all its"
            " plans.",
            lambda call: call.plans.evidence.search_logs(
                call.owner,
                call.plan if "plan_id" in call.arguments else None,
                **call.given("text", "since", "until", "last"),
            ),
            {
                "text": _text("Only lines with this text, in small or capital letters"),
                "plan_id": _text("Only lines about this plan"),
                "since": _text(f"Only lines from this time on: {log_time}"),
                "until": _text("Only lines up to this time, written the same way"),
                "last": _count(f"How many lines. Without it: {GATEWAY_LINES}", MAX_GATEWAY_LINES),
            },
            optional=("text", "plan_id", "since", "until", "last"),
        ),
        PlanTool(
            "plan_search",
            "Find plans of this gateway, of every conversation: one SQLite SELECT (or WITH ... SELECT) over"
            " the table plans. It has a row for each plan, with its settings, status, results and files (the"
            f" rules name the columns). Gives at most {MAX_ROWS} rows.",
            lambda call: call.plans.past_plans.search(call.owner, call.arguments["sql"]),
            {"sql": _text("The query, such as SELECT plan_id, kpi_value FROM plans")},
        ),
    )


def _request_tools() -> tuple[PlanTool, ...]:
    """What a plan can be, and the request for one."""
    return (
        PlanTool(
            "catalog",
            "The models of this site, and what a request for a plan can say (planning): the kinds of work"
            " with their settings, the defaults, and the values that have no default. planning.pipelines, if"
            " it is there, has the pipelines that this site has added, with what each asks the user."
            " not_ready, if it is there, names the models of this site that no plan can use yet, each with"
            " the reason.",
            lambda call: call.plans.requests().catalog(**call.given("task_profile")),
            {"task_profile": _text("Only the models for this task profile")},
            optional=("task_profile",),
        ),
        PlanTool(
            "model",
            "One model of the catalog with its settings: their default values, their schema and its presets.",
            lambda call: call.plans.requests().model(call.arguments["model_id"]),
            {"model_id": _text("The id of the model in the catalog")},
        ),
        PlanTool(
            "task_draft",
            "Complete a request with the defaults and check it. Gives the complete request, a summary and a"
            " digest. Nothing is kept. With continues, the new plan goes on from one that has ended: it does"
            " not repeat the finished steps, and the summary says what it can take over (continues).",
            lambda call: call.plans.service.draft(
                call.owner, call.arguments["task"], call.arguments.get("continues")
            ),
            {
                "task": {
                    **request_schema(),
                    "description": "The request. Leave out what the user has not said; catalog.planning has"
                    " the defaults. With continues: only what is different from the request of that plan",
                },
                "continues": _text(
                    "The id of an ended plan, of any conversation, for the new one to go on from"
                ),
            },
            optional=("continues",),
        ),
        PlanTool(
            "plan_propose",
            "Keep a request as the plan that the user is asked to approve, in the place of the proposal"
            " before. This creates no plan.",
            lambda call: call.plans.service.propose(
                *call.ids,
                call.arguments["task"],
                call.arguments["digest"],
                origin(call.context),
                call.arguments.get("continues"),
            ),
            {
                "task": {"type": "object", "description": "The same request that task_draft has accepted"},
                "digest": _text("The digest that task_draft gave for it"),
                "continues": _text("The same plan as for task_draft, if the new plan goes on from one"),
            },
            optional=("continues",),
            writes=True,
            plans_only=True,
            after=show_proposal,
        ),
    )


def _user_tools() -> tuple[PlanTool, ...]:
    """What the user decides."""

    def shown(context: ToolContext, output: Any) -> None:
        if context.parent_invocation_id is None:  # another agent may read it for itself
            show_proposal(context, output["proposal"])

    def approved(context: ToolContext, output: Any) -> None:
        context.created_plan_id = output["plan_id"]
        show_proposal(context, None)
        context.reply_notices[CREATED_NOTICE] = created_notice(output)

    def said(context: ToolContext, output: Any) -> None:
        context.posted_command = True

    return (
        PlanTool(
            "plan_proposal",
            "The proposal that waits for the user's approval, if there is one.",
            lambda call: call.plans.service.proposal(call.owner),
            after=shown,
        ),
        PlanTool(
            "plan_approve",
            "Create the plan of the proposal, exactly as it was shown. Only after the user has approved it.",
            lambda call: call.plans.service.approve(*call.ids, list(call.context.user_prompts)),
            writes=True,
            plans_only=True,
            refuses=lambda call: approval_refused(call.context),
            after=approved,
        ),
        PlanTool(
            "plan_command",
            "Tell KHAI what the user wants of a plan. KHAI stops a plan at once. A change goes to the plan"
            " supervisor, and the user hears what came of it.",
            lambda call: call.plans.service.post_command(
                *call.ids,
                call.arguments["plan_id"],
                CommandKind(call.arguments["kind"]),
                call.arguments["text"],
                origin(call.context),
            ),
            {
                "plan_id": _PLAN,
                "kind": {
                    "enum": [kind.value for kind in CommandKind],
                    "description": "change: the plan is to do something else. stop: it is to end",
                },
                "text": _text(
                    "For a change: only what changes, with the numbers exactly as the user gave them, and"
                    " why. For a stop: why"
                ),
            },
            writes=True,
            refuses=lambda call: unasked(call.context),
            after=said,
        ),
        PlanTool(
            "plan_answer",
            "Give a plan that waits for the user (awaiting_answer) the user's answer to its question.",
            lambda call: call.plans.service.answer(
                *call.ids, call.arguments["plan_id"], call.arguments["answer"], call.arguments["agreed"]
            ),
            {
                "plan_id": _PLAN,
                "answer": _text("What the user said"),
                "agreed": {
                    "type": "boolean",
                    "description": "Whether the user says yes to what the supervisor asks for. With true, the"
                    " settings of the question become part of the plan",
                },
            },
            writes=True,
            refuses=lambda call: unasked(call.context),
            after=said,
        ),
        PlanTool(
            "plan_resume",
            "Go on with a failed plan where it stopped, or let a plan that waits for a problem outside KHAI"
            " try again now. Finished steps are not repeated.",
            lambda call: call.plans.service.resume(
                *call.ids, call.arguments["plan_id"], call.arguments.get("text", "")
            ),
            {
                "plan_id": _PLAN,
                "text": _text(
                    "What the user wants done about the step that failed, if they said so. Then the plan"
                    " supervisor decides about that step. Without it, the step runs again as it is"
                ),
            },
            optional=("text",),
            writes=True,
            plans_only=True,
            refuses=lambda call: unasked(call.context),
            after=said,
        ),
    )


def _supervisor_tools() -> tuple[PlanTool, ...]:
    """What the plan supervisor decides."""
    settings = {"type": "object", "additionalProperties": {"type": "object"}}

    def decides(
        name: str,
        help: str,
        run: Callable[[Call], Any],
        properties: Mapping[str, Mapping[str, Any]],
        **options: Any,
    ) -> PlanTool:
        whole = {"plan_id": _PLAN, **properties}
        return PlanTool(name, help, run, whole, writes=True, refuses=_other_plan, **options)

    def replaced(context: ToolContext, output: Any) -> None:
        context.created_plan_id = output.get("plan_id")  # None: it is a proposal

    return (
        decides(
            "workflow_compile",
            "Check a workflow file for a gear. Gives the version that workflow_run starts, or every problem"
            " of the file with how many more tries are left. Nothing is started.",
            lambda call: call.plans.service.compile(
                *call.ids, call.arguments["plan_id"], call.arguments["gear"], call.arguments["workflow"]
            ),
            {
                "gear": _text("The gear: one of next_gears in the status, or the one whose step failed"),
                "workflow": _text("The whole text of the YAML file"),
            },
        ),
        decides(
            "workflow_run",
            "Start the checked file of the next gear, or go on with it at the step that failed. KHAI wakes"
            " you when it needs you again.",
            lambda call: call.plans.service.run(
                *call.ids, call.arguments["plan_id"], **call.given("version", "note")
            ),
            {
                "version": _count(
                    "The version that workflow_compile gave. Without it, the step that failed runs again as"
                    " it is"
                ),
                "note": _text("What you changed in the file and why, for the report"),
            },
            optional=("version", "note"),
        ),
        decides(
            "workflow_cancel",
            "End the gear that runs, or whose step failed, with what it has made. KHAI then wakes you for the"
            " next gear, or ends the plan when there is none.",
            lambda call: call.plans.service.cancel(
                *call.ids, call.arguments["plan_id"], call.arguments["reason"]
            ),
            {"reason": _text("Why the gear ends")},
        ),
        decides(
            "ask_user",
            "Ask the user one question. The plan waits for the answer until its time is up. This is the only"
            " way to a setting that the plan does not have.",
            lambda call: call.plans.service.ask(
                *call.ids, call.arguments["plan_id"], call.arguments["question"], **call.given("settings")
            ),
            {
                "question": _text("One question in plain words, which yes or no can answer"),
                "settings": {
                    **settings,
                    "description": "The settings that a yes adds to the plan, by step card, such as"
                    ' {"data-gear/mine": {"top_k": 50}}',
                },
            },
            optional=("settings",),
        ),
        decides(
            "finish",
            "End the plan with the best result it has. KHAI scores the test set, delivers the result and"
            " writes the report. What the plan ends as follows from its results.",
            lambda call: call.plans.service.finish(
                *call.ids, call.arguments["plan_id"], **call.given("note")
            ),
            {"note": _text("One or two sentences for the report: why it ends here")},
            optional=("note",),
        ),
        decides(
            "replan",
            "Make the change that the user's command asks for. A plan that only does less takes the place of"
            " the old one at once. Any other change becomes a proposal that the user has to approve"
            " (approval_needed says why).",
            lambda call: call.plans.service.replan(
                *call.ids, call.arguments["plan_id"], call.arguments["change"], call.arguments["reason"]
            ),
            {
                "change": {
                    "type": "object",
                    "description": "Only the fields of the request that change, nested as in"
                    ' spec.source_task of the tool plan, such as {"deft_mining": {"iterations": 2}}, or'
                    ' {"values": {"epochs": 5}} for a pipeline of this site',
                },
                "reason": _text("What the user wants, in one sentence"),
            },
            plans_only=True,
            after=replaced,
        ),
    )


def _other_plan(call: Call) -> ToolFailure | None:
    """The supervisor was woken for one plan, so it changes no other one of the conversation."""
    mine = (call.context.handoff or {}).get("plan_id")
    if mine in (None, call.arguments["plan_id"]):
        return None
    return refusal("other_plan", f"You were woken for the plan {mine}, so you can change only that one")


__all__ = [
    "CV_AGENT_TOOLS",
    "Call",
    "FEEDBACK_TOOLS",
    "INTAKE_TOOLS",
    "PlanTool",
    "PlanToolHandler",
    "Plans",
    "SUPERVISOR_TOOLS",
    "TOOL_RULES",
    "TOOL_VERSION",
    "past_plan_facts",
    "plan_tool_bindings",
    "plan_tool_refs",
    "plan_tools",
]
