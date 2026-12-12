# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The khai.op actions: one registry for the agents' tools and the plan runtime.

``ACTIONS`` is a dispatch table: each action names its parameters (``Param``) and the
``CvService`` call it makes (its ``handler``). The gateway builds one agent tool per action, with
a JSON schema, from the parameters (``agents/khai_cv_tool.py``). ``run_action`` runs an action
with its parameter values as a function call in this process, inside a locked service session
(``cv/loop/session.py``).

Actions marked ``reconciles`` first reconcile running stages (submit, poll, cancel) and do so
again after acting, so progress needs no background process.
"""

import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from khai.core.errors import KhaiError, ValidationError
from khai.core.telemetry import TelemetryRecorder, observe
from khai.harness.cv.loop import plan_index
from khai.harness.cv.loop.records import CommandKind
from khai.harness.cv.loop.service import (
    DEFAULT_LOG_LINES,
    MAX_LOG_LINES,
    PLAN_IDS_SCHEMA,
    REPORT_EVENTS,
    CvService,
)
from khai.harness.cv.loop.session import SessionConfig, service_session
from khai.harness.cv.task_schema import draft_input_schema
from khai.harness.logs import elapsed_ms, log_event

DEFAULT_RUNS = 5
# Actions that change nothing and that the plan runtime polls: logged at DEBUG.
QUIET_ACTIONS = frozenset(
    {
        "catalog",
        "model",
        "task-draft",
        "plan-proposal",
        "status",
        "plan",
        "queue",
        "runs",
        "attempt",
        "revision-validate",
    }
)
RESULT_FIELDS = ("plan_id", "status", "revision", "attempt", "stage", "command_id", "parent_plan_id")
_LOGGER = logging.getLogger(__name__)


class Kind(str, Enum):
    """A parameter's value: text, a whole number, or a JSON object."""

    TEXT = "text"
    INTEGER = "integer"
    JSON = "json"


@dataclass(frozen=True)
class Param:
    """One parameter of an action: its name, description, kind, whether it is required and, for
    text, the allowed values. ``internal`` parameters are for the plan runtime only and are not
    part of the agents' tools."""

    name: str
    help: str
    kind: Kind = Kind.TEXT
    required: bool = True
    choices: tuple[str, ...] = ()
    internal: bool = False
    schema: Callable[[], Mapping[str, Any]] | None = None


@dataclass(frozen=True)
class Action:
    """An action: what it does, its parameters, its ``CvService`` call and whether running stages
    are reconciled around it."""

    help: str
    params: tuple[Param, ...]
    handler: Callable[[CvService, Mapping[str, Any]], Any]
    reconciles: bool


PLAN = Param("plan_id", "The plan id")
IDEMPOTENCY_KEY = Param("idempotency_key", "Unique per action; reuse it only to retry the same call")
REASON = Param("reason", "The user's reason")
# The conversation's user prompts that led to the plan (``ToolContext.user_prompts``), which the
# agent tool adds; the plan's record keeps them (``CvService.create_plan``).
USER_PROMPTS = Param(
    "user_prompts",
    "The conversation's user prompts, oldest first: [{message_id, text}]",
    Kind.JSON,
    required=False,
    internal=True,
)
# What a proposal or a plan command came from (``ToolContext``): the user's request of the turn that made
# it (``request``: ``{message_id, text}``) and, for a proposal, the intent Intake handed the CV agent
# (``intent``), which the agent tool adds; the plan's request trace keeps them (``CvService``).
ORIGIN = Param(
    "origin",
    "What it came from: {request: {message_id, text}, intent}",
    Kind.JSON,
    required=False,
    internal=True,
)


# A workflow segment (``cv/segments.py``) and one of its steps, for the plan supervisor's workflow actions.
SEGMENT = Param(
    "segment",
    "{segment, round?, steps: [{id, op | builtin, method?, params?, in: {name: @step | @seg.step | @start"
    " | @best | @best.eval | @trained | role:<name>}}]}",
    Kind.JSON,
)
STEP_REF = Param("ref", "<segment>.<step>, e.g. round-1.eval")


ACTIONS: dict[str, Action] = {
    "catalog": Action(
        "List the site's model bindings (the teachers) and the gear recipes.",
        (Param("task_profile", "Only bindings of this task profile", required=False),),
        lambda service, v: service.catalog(v.get("task_profile")),
        False,
    ),
    "model": Action(
        "Show one binding's catalog row, configuration and config schema.",
        (Param("model_id", "The binding id from the catalog"),),
        lambda service, v: service.model(v["model_id"]),
        False,
    ),
    "task-draft": Action(
        "Fill defaults and validate a TaskSpec; return it with its summary and digest.",
        (
            Param(
                "task",
                "Partial TaskSpec; use catalog.planning for defaults and missing fields",
                Kind.JSON,
                schema=draft_input_schema,
            ),
        ),
        lambda service, v: service.draft_task(v["task"]),
        False,
    ),
    "plan-create": Action(
        "Fill defaults and create the plan from the TaskSpec, queued for the plan executor.",
        (
            Param("task", "The TaskSpec that task-draft accepted", Kind.JSON),
            Param(
                "digest",
                "Only create the plan if the task matches this task-draft digest",
                required=False,
            ),
            IDEMPOTENCY_KEY,
            USER_PROMPTS,
        ),
        lambda service, v: service.create_plan(
            v["idempotency_key"], v["task"], v.get("digest"), v.get("user_prompts") or ()
        ),
        True,
    ),
    "plan-propose": Action(
        "Fill defaults and check the TaskSpec like task-draft, and keep it as this conversation's"
        " plan proposal for the user to approve (replacing the one before); creates no plan.",
        (
            Param("task", "The TaskSpec that task-draft accepted", Kind.JSON),
            Param(
                "digest",
                "Only propose the task if it matches this task-draft digest",
                required=False,
            ),
            IDEMPOTENCY_KEY,
            ORIGIN,
        ),
        lambda service, v: service.propose_plan(
            v["idempotency_key"], v["task"], v.get("digest"), v.get("origin")
        ),
        False,
    ),
    "plan-proposal": Action(
        "Show this conversation's plan proposal waiting for the user's approval, if any.",
        (),
        lambda service, v: service.proposal(),
        False,
    ),
    "plan-approve": Action(
        "Create the plan of this conversation's proposal, exactly as proposed, queued for the"
        " plan executor. Only after the user approved it.",
        (IDEMPOTENCY_KEY, USER_PROMPTS),
        lambda service, v: service.approve_plan(v["idempotency_key"], v.get("user_prompts") or ()),
        True,
    ),
    "status": Action(
        "Show the loop: state, targets, stage values, CV methods, pending plan commands, budget and 'next'.",
        (
            Param("plan_id", "The plan id; omit to list plans", required=False),
            Param(
                "lease",
                "Plan executor id: take or renew its lease on the started plan",
                required=False,
                internal=True,
            ),
        ),
        lambda service, v: service.status(v.get("plan_id"), v.get("lease")),
        True,
    ),
    "plan": Action(
        "Show the plan's revisions and the PlanSpec of one revision (default: current).",
        (PLAN, Param("revision", "Revision number", Kind.INTEGER, required=False)),
        lambda service, v: service.plan_revisions(v["plan_id"], v.get("revision")),
        False,
    ),
    "queue": Action(
        "List every owner's queued and executing plans, plans with pending plan commands and what"
        " the user was not told yet (for the plan scheduler).",
        (),
        lambda service, v: service.queue(),
        True,
    ),
    "start": Action(
        "Start a queued plan: attempt 1's Data Gear, leased to this plan executor.",
        (PLAN, Param("executor", "Plan executor id"), IDEMPOTENCY_KEY),
        lambda service, v: service.start(v["idempotency_key"], v["plan_id"], v["executor"]),
        True,
    ),
    "reported": Action(
        "Record that the user was told the plan was submitted, a gear stage ended, its decision is"
        " overdue, it has ended, or that a plan command was handled.",
        (
            PLAN,
            Param("event", "What the user was told", choices=REPORT_EVENTS),
            Param(
                "ref",
                "The queue item's ref: the plan command (handled) or the gear stage, <attempt>/<gear>"
                " (progress, decision_overdue)",
                required=False,
            ),
        ),
        lambda service, v: service.reported(v["plan_id"], v["event"], v.get("ref")),
        False,
    ),
    "plan-command": Action(
        "Post the user's command about a plan (change or stop) for the plan supervisor.",
        (
            PLAN,
            Param(
                "kind",
                "change: the user changes the plan's goal; stop: the user wants it stopped",
                choices=tuple(kind.value for kind in CommandKind),
            ),
            Param(
                "text",
                "The user's command: for change only the change, numbers exactly as given, and the"
                " reason; for stop the reason",
            ),
            IDEMPOTENCY_KEY,
            ORIGIN,
        ),
        lambda service, v: service.post_command(
            v["idempotency_key"], v["plan_id"], {"kind": v["kind"], "text": v["text"]}, v.get("origin")
        ),
        False,
    ),
    "plan-resume": Action(
        "Resume a failed plan: one whose worker failed the preflight check, once the user fixed the"
        " worker; one whose Job its host killed (most often out of memory), once it has the memory; or"
        " one whose gap analysis the VLM endpoint rate-limited, or whose Job its worker stopped when the"
        " worker's accounting database was unavailable (both also resume by themselves at their"
        " resume_at). The same plan continues where it stopped, its worker checked again first.",
        (
            PLAN,
            IDEMPOTENCY_KEY,
            Param(
                "runtime_config",
                "New values for settings that change only how the work runs, nested as in the model's"
                " config (the teacher's runtime_config, e.g. {\"dataset\": {\"train\": {\"num_workers\": 4}}}"
                " after a Job was killed for memory); the steps still to run use them",
                Kind.JSON,
                required=False,
            ),
            Param(
                "automatic",
                "The plan scheduler's own resume of a plan waiting for it (true)",
                required=False,
                internal=True,
            ),
        ),
        lambda service, v: service.resume_plan(
            v["idempotency_key"], v["plan_id"], v.get("automatic") in (True, "true"), v.get("runtime_config")
        ),
        True,
    ),
    "decision-answer": Action(
        "Answer the decision a running gear stage is parked on (status next 'gear_decision'; for the"
        " plan executor).",
        (
            PLAN,
            Param(
                "decision",
                "{step, answer, answered_by: agent | default, provenance?: versioned source/model/reason}",
                Kind.JSON,
            ),
            IDEMPOTENCY_KEY,
        ),
        lambda service, v: service.answer_decision(v["idempotency_key"], v["plan_id"], v["decision"]),
        True,
    ),
    "record-run": Action(
        "Store an agent's report about the plan.",
        (PLAN, Param("run", "{agent, report, command_id?}", Kind.JSON)),
        lambda service, v: service.record_run(v["plan_id"], v["run"]),
        False,
    ),
    "runs": Action(
        "Show the plan's last agent reports, oldest first.",
        (
            PLAN,
            Param(
                "last",
                f"How many reports (default {DEFAULT_RUNS})",
                Kind.INTEGER,
                required=False,
            ),
        ),
        lambda service, v: service.runs(v["plan_id"], v.get("last") or DEFAULT_RUNS),
        False,
    ),
    "attempt": Action(
        "Show one attempt: its revision, stage outcomes, steps and errors.",
        (PLAN, Param("number", "The attempt number", Kind.INTEGER)),
        lambda service, v: service.attempt_result(v["plan_id"], v["number"]),
        True,
    ),
    "diagnose": Action(
        "Show the evidence of a failure. Without plan_id, this conversation's: its latest refused calls"
        " from the gateway log (a draft, proposal, approval, plan, replan or revision), each with why"
        " (error code, reason, issues) and, when its task is one a draft completed, what that draft"
        " changed; its waiting proposal and its plans. With plan_id, one attempt's stages and steps"
        " with each error, its code and details (their remediation says what fixes it), what its gear"
        " sessions saved (the model files they downloaded, their run's failed steps), their last"
        " gateway log lines and the plan's refused calls. Reads only; secrets are masked.",
        (
            Param("plan_id", "The plan id; omit it for this conversation's refused calls", required=False),
            Param("attempt", "The attempt number (default: the latest)", Kind.INTEGER, required=False),
        ),
        lambda service, v: service.diagnose(v.get("plan_id"), v.get("attempt")),
        False,  # reads only what was saved: running stages are not advanced around it
    ),
    "plan-history": Action(
        "Show the plan store's record of a plan: every attempt with its stages and steps (errors, codes,"
        " details) and every plan command with its handling. Secrets are masked.",
        (PLAN,),
        lambda service, v: service.plan_history(v["plan_id"]),
        False,
    ),
    "read-file": Action(
        "Read a text file of this conversation's plan folders, its gear session records or the models"
        " store (a release's file listing, a model's training spec) by its absolute path, a page of lines"
        " at a time. Secrets are masked.",
        (
            Param("path", "The file's absolute path, as a tool result named it"),
            Param(
                "start",
                "The first line to read (default 1; a result's next_start continues)",
                Kind.INTEGER,
                required=False,
            ),
        ),
        lambda service, v: service.read_file(v["path"], v.get("start", 1)),
        False,
    ),
    "plan-search": Action(
        "Find past plans, of every conversation on this gateway: run one SQLite SELECT (or WITH ..."
        " SELECT) over the table plans, one row per plan with its configuration, status, results and"
        " files (its columns are in the rules). Returns the rows, at most"
        f" {plan_index.MAX_ROWS}; reads only.",
        (Param("sql", "One SQLite SELECT over the table plans, e.g. SELECT plan_id, kpi_value FROM plans"),),
        lambda service, v: service.search_plans(v["sql"]),
        False,  # reads only what was saved: running stages are not advanced around it
    ),
    # Not an agent tool: the plan_observations tool reads each plan's facts with it.
    "plan-facts": Action(
        "Show the facts of past plans, of any conversation, for observations of them: each plan's"
        " configuration and results from its plan.json, report.json and model card.",
        (Param("plan_ids", "The plans' ids, in order", Kind.JSON, schema=lambda: PLAN_IDS_SCHEMA),),
        lambda service, v: service.plan_facts(v["plan_ids"]),
        False,
    ),
    "search-logs": Action(
        "Find the gateway log's latest lines about this conversation's plans, with their tracebacks."
        " Secrets are masked.",
        (
            Param("text", "Text the lines contain (any case)", required=False),
            Param("plan_id", "Only this plan's lines", required=False),
            Param(
                "since",
                "From this log time: YYYY-MM-DD, YYYY-MM-DD HH:MM or YYYY-MM-DD HH:MM:SS",
                required=False,
            ),
            Param("until", "Up to this log time, in the same form", required=False),
            Param(
                "last",
                f"How many lines (default {DEFAULT_LOG_LINES}, at most {MAX_LOG_LINES})",
                Kind.INTEGER,
                required=False,
            ),
        ),
        lambda service, v: service.search_logs(
            v.get("text"), v.get("plan_id"), v.get("since"), v.get("until"), v.get("last")
        ),
        False,
    ),
    "revision-validate": Action(
        "Check a gears draft for the next revision.",
        (PLAN, Param("gears", "The gears draft", Kind.JSON)),
        lambda service, v: service.validate_revision(v["plan_id"], v["gears"]),
        True,
    ),
    "propose": Action(
        "Judge the latest stage and start the next teacher in a new revision.",
        (PLAN, Param("proposal", "{judgment, gears, reason}", Kind.JSON), IDEMPOTENCY_KEY),
        lambda service, v: service.propose(v["idempotency_key"], v["plan_id"], v["proposal"]),
        True,
    ),
    "model-gear": Action(
        "Judge the teacher and start the Model Gear.",
        (PLAN, Param("decision", "{judgment, reason}", Kind.JSON), IDEMPOTENCY_KEY),
        lambda service, v: service.start_model_gear(v["idempotency_key"], v["plan_id"], v["decision"]),
        True,
    ),
    "finish": Action(
        "End the loop: candidate_found or exhausted; completed for a workflow that judges no candidate.",
        (
            PLAN,
            Param("decision", "{kind, judgment, candidate?, reason}", Kind.JSON),
            IDEMPOTENCY_KEY,
        ),
        lambda service, v: service.finish(v["idempotency_key"], v["plan_id"], v["decision"]),
        True,
    ),
    "replan": Action(
        "Replace a plan whose goal changed: a new linked plan from the old task plus the change.",
        (
            PLAN,
            Param("change", "Partial TaskSpec with only the changed fields", Kind.JSON),
            REASON,
            IDEMPOTENCY_KEY,
        ),
        lambda service, v: service.replan(v["idempotency_key"], v["plan_id"], v["change"], v["reason"]),
        True,
    ),
    "stop": Action(
        "Stop the loop at the user's command.",
        (PLAN, REASON, IDEMPOTENCY_KEY),
        lambda service, v: service.stop(v["idempotency_key"], v["plan_id"], v["reason"]),
        True,
    ),
    # The plan supervisor's workflow segments (``CvService.run_segment``): on a site whose plans run them.
    "workflow-validate": Action(
        "Check a workflow segment as the plan's next one: every problem, nothing runs.",
        (PLAN, SEGMENT),
        lambda service, v: service.validate_segment(v["plan_id"], v["segment"]),
        False,
    ),
    "workflow-run": Action(
        "Run a workflow segment as the plan's next one; the plan waits for you again once it ended.",
        (PLAN, SEGMENT, IDEMPOTENCY_KEY),
        lambda service, v: service.run_segment(v["idempotency_key"], v["plan_id"], v["segment"]),
        True,
    ),
    "workflow-status": Action(
        "Show the plan's segments, their digests and their attempt's GPU hours, and the running one's"
        " progress.",
        (PLAN,),
        lambda service, v: service.segment_status(v["plan_id"]),
        True,
    ),
    "step-result": Action(
        "Show the result of a completed step of the plan's latest attempt.",
        (PLAN, STEP_REF),
        lambda service, v: service.step_result(v["plan_id"], v["ref"]),
        False,
    ),
    "step-logs": Action(
        "Show a step's latest Jobs: folder, error and the end of each operation log.",
        (PLAN, STEP_REF),
        lambda service, v: service.step_logs(v["plan_id"], v["ref"]),
        False,
    ),
    "workflow-cancel": Action(
        "Cancel the plan's running segment; the plan waits for you again once it stopped.",
        (PLAN, IDEMPOTENCY_KEY),
        lambda service, v: service.cancel_segment(v["idempotency_key"], v["plan_id"]),
        True,
    ),
}


def run_action(
    config_path: Path,
    owner: str,
    name: str,
    values: Mapping[str, Any],
    *,
    compute: Any = None,
    model_store: Any = None,
    base: Path | None = None,
    telemetry: TelemetryRecorder | None = None,
    llm_endpoint: Mapping[str, str] | None = None,
    log_dir: Path | None = None,
    vlm_check: Callable[[str, str], None] | None = None,
    vlm_endpoint: Mapping[str, str] | None = None,
    credentials: Mapping[str, str] | None = None,
) -> Any:
    """Run the action ``name`` for ``owner`` with its parameter values, in this thread (``compute``,
    ``model_store``: the composition root's injected providers; ``base``: the folder the config's
    relative paths resolve against, default the config file's own; ``llm_endpoint`` and
    ``vlm_endpoint``: the gateway's LLM endpoint and its gap analysis' VLM endpoint,
    ``context.ENDPOINT_PARAMS``, which the methods that call one may ask (the VLM's by default);
    ``credentials``: the API keys the gateway gives their Jobs, ``GearSite.credentials``;
    ``log_dir``: the gateway's log folder, which ``diagnose`` and ``search-logs`` read;
    ``vlm_check``: the composition root's check of a VLM model a request chooses, which a draft runs).

    Blocks while another action holds the loop lock. Returns the action's result; raises its
    error (``KhaiError``), ``unknown_action`` for a name that is not an action. Each run is logged
    as ``action.run`` with its ids and outcome, never its values.
    """

    with observe(
        telemetry,
        "cv.action",
        component="cv_service",
        category="deft",
        attributes={"operation": name},
        plan_id=values.get("plan_id"),
        session_id=owner,
    ) as observation:
        action = ACTIONS.get(name)
        if action is None:
            raise ValidationError("unknown_action", f"No khai.op action {name}", {"action": name})
        level = logging.DEBUG if name in QUIET_ACTIONS else logging.INFO
        facts = {
            "action": name,
            "owner": owner,
            "plan_id": values.get("plan_id"),
            "idempotency_key": values.get("idempotency_key"),
        }
        started = time.monotonic()
        try:
            result = _run(
                action,
                config_path,
                base,
                owner,
                values,
                compute=compute,
                model_store=model_store,
                telemetry=telemetry,
                llm_endpoint=llm_endpoint,
                vlm_endpoint=vlm_endpoint,
                credentials=credentials,
                log_dir=log_dir,
                vlm_check=vlm_check,
            )
        except KhaiError as error:
            log_event(
                _LOGGER,
                "action.run",
                level=level,
                **facts,
                duration_ms=elapsed_ms(started),
                error_code=error.info.code,
            )
            raise
        if isinstance(result, Mapping):
            if isinstance(result.get("status"), str):
                observation.attributes["status"] = result["status"]
            if isinstance(result.get("candidates"), (list, tuple)):
                observation.measurements["candidate_count"] = len(result["candidates"])
        shown = {key: result[key] for key in RESULT_FIELDS if isinstance(result, Mapping) and key in result}
        log_event(_LOGGER, "action.run", level=level, **{**facts, **shown}, duration_ms=elapsed_ms(started))
        return result


def _run(
    action: Action,
    config_path: Path,
    base: Path | None,
    owner: str,
    values: Mapping[str, Any],
    **providers: Any,
) -> Any:
    with service_session(SessionConfig.load(config_path, base), owner, **providers) as service:
        if action.reconciles:
            service.reconcile()
        result = action.handler(service, values)
        if action.reconciles:
            service.reconcile()
        return result
