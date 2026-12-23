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
from khai.harness.agents.views import ViewSpec, select_row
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
        "report",
        "status",
        "plan",
        "queue",
        "runs",
        "attempt",
        "revision-validate",
    }
)
# Actions that read the site's models, workflows or gears: their session first fetches the
# describe documents of the configured images the store lacks (``service_session`` ``describe``).
DESCRIBING_ACTIONS = frozenset(
    {
        "catalog",
        "model",
        "task-draft",
        "plan-create",
        "plan-propose",
        "revision-validate",
        "next-stage",
        "replan",
    }
)
RESULT_FIELDS = ("plan_id", "status", "revision", "attempt", "stage", "command_id", "parent_plan_id")
# A catalog step row's summary view keeps these fields (``not_built`` is kept when present); its
# ``options``, ``operation`` and ``sections`` are a ``catalog step=<id>`` away.
_STEP_ROW_FIELDS = (
    "id", "gear", "kind", "built", "not_built", "summary", "required", "roles",
    "dataset_roles", "sets_precision", "needs", "gives",
)
# The proposal fields that only repeat the full TaskSpec body; every other (the draft's
# ``summary``, ``fields``, ``warnings`` and the ``draft``/``digest`` handles) stays in the view.
_PROPOSAL_DROPPED = ("task", "defaults_applied", "first_gears")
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
    part of the agents' tools. ``agent_only`` parameters are the reverse: they appear in the
    agents' tool schema (choosing an ``agent_view`` detail), the CLI never offers them and they
    are removed from ``values`` before the action's ``handler`` runs."""

    name: str
    help: str
    kind: Kind = Kind.TEXT
    required: bool = True
    choices: tuple[str, ...] = ()
    internal: bool = False
    schema: Callable[[], Mapping[str, Any]] | None = None
    agent_only: bool = False


@dataclass(frozen=True)
class Action:
    """An action: what it does, its parameters, its ``CvService`` call, whether running stages
    are reconciled around it and, for the agents, the ``ViewSpec`` shaping its result
    (``agents/views.py``; the service's output itself never changes)."""

    help: str
    params: tuple[Param, ...]
    handler: Callable[[CvService, Mapping[str, Any]], Any]
    reconciles: bool
    agent_view: "ViewSpec | None" = None


PLAN = Param("plan_id", "The plan id")
IDEMPOTENCY_KEY = Param("idempotency_key", "Unique per action; reuse it only to retry the same call")
REASON = Param("reason", "The user's reason")
ORIGIN = Param(
    "origin",
    "The request the call serves: the user's message (``request: {message_id, text}``) and the"
    " resolved intent; injected by the tool runtime, never a model argument",
    Kind.JSON,
    required=False,
    internal=True,
)
USER_MESSAGES = Param(
    "user_messages",
    "The session's user message texts; injected by the tool runtime, never a model argument",
    Kind.JSON,
    required=False,
    internal=True,
)
# The conversation's user prompts that led to the plan (``ToolContext.user_prompts``), which the
# agent tool adds; the plan's record keeps them (``CvService.create_plan``).
USER_PROMPTS = Param(
    "user_prompts",
    "The conversation's user prompts, oldest first: [{message_id, text}]",
    Kind.JSON,
    required=False,
    internal=True,
)


ACTIONS: dict[str, Action] = {
    "catalog": Action(
        "List the site's model bindings (the models an attempt runs), the workflows a request may"
        " name with the gears each needs and its settings, the step types a custom workflow"
        " composes (kind steps: id, gear, summary, options and which are required, dataset"
        " roles, needs, gives), the gears a next stage may choose (what each addresses, its"
        " default workflow, its guide) and the stage recipes. Each step says whether it is"
        " `built` (else `not_built`: what it still needs) and each workflow whether it is `built`"
        " (else its `not_built_steps`); a plan that uses an unbuilt step fails `not_implemented`"
        " before any Job runs. Combine steps in a request's own"
        " workflow config — its gate, baseline, round and final sections each hold"
        " {\"step\": <id>, \"options\": {...}} entries — or name one step alone as"
        " {\"step\": <id>, \"options\": {...}}.",
        (
            Param(
                "task_profile",
                "Only bindings of this task profile and the workflows they can run",
                required=False,
            ),
            Param(
                "detail",
                "The catalog's summary view or the whole catalog",
                required=False,
                choices=("summary", "full"),
                agent_only=True,
            ),
            Param(
                "step",
                "One step type's id: its full row (options, operation, sections)",
                required=False,
                agent_only=True,
            ),
        ),
        lambda service, v: service.catalog(v.get("task_profile")),
        False,
        ViewSpec(
            drop=("gears[].guide",),
            keep_fields={"steps": _STEP_ROW_FIELDS},
            detail={"detail": {"full": "full"}},
            select=select_row("steps", "step"),
        ),
    ),
    "model": Action(
        "Show one binding's catalog row, configuration and config schema.",
        (
            Param("model_id", "The binding id from the catalog"),
            Param(
                "detail",
                "Without the config schema, or with it",
                required=False,
                choices=("summary", "schema"),
                agent_only=True,
            ),
        ),
        lambda service, v: service.model(v["model_id"]),
        False,
        ViewSpec(
            drop=("config_schema",),
            detail={"detail": {"schema": "full"}},
        ),
    ),
    "task-draft": Action(
        "Fill defaults and validate a TaskSpec; return it with its summary, digest and `draft`"
        " handle — pass the handle to plan-propose, never re-write the task.",
        (
            Param(
                "task",
                "Partial TaskSpec; use catalog.planning for defaults and missing fields",
                Kind.JSON,
                schema=draft_input_schema,
            ),
            Param(
                "provided",
                "Required (may be empty): every TaskSpec field path the user stated "
                "(for the provided/inferred/defaulted report)",
                Kind.JSON,
                schema=lambda: {"type": "array", "items": {"type": "string"}},
            ),
            USER_MESSAGES,
        ),
        lambda service, v: service.draft_task(
            v["task"], v["provided"], v.get("user_messages")
        ),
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
            ORIGIN,
            USER_PROMPTS,
        ),
        lambda service, v: service.create_plan(
            v["idempotency_key"],
            v["task"],
            v.get("digest"),
            v.get("origin"),
            user_prompts=v.get("user_prompts") or (),
        ),
        True,
    ),
    "plan-propose": Action(
        "Keep this conversation's plan proposal for the user to approve (replacing the one"
        " before); creates no plan. Give the `draft` handle task-draft returned — it pins the"
        " exact stored task; never re-write the task.",
        (
            Param(
                "draft",
                "The draft handle task-draft returned ({id, sha256}); pass it verbatim",
                Kind.JSON,
                required=False,
            ),
            Param(
                "task",
                "The TaskSpec that task-draft accepted; prefer the `draft` handle",
                Kind.JSON,
                required=False,
            ),
            Param(
                "digest",
                "Only propose the task if it matches this task-draft digest",
                required=False,
            ),
            Param(
                "provided",
                "Every TaskSpec field path the user stated, as given to task-draft",
                Kind.JSON,
                schema=lambda: {"type": "array", "items": {"type": "string"}},
                required=False,
            ),
            IDEMPOTENCY_KEY,
            ORIGIN,
            USER_MESSAGES,
        ),
        lambda service, v: service.propose_plan(
            v["idempotency_key"],
            v.get("task"),
            v.get("digest"),
            v.get("origin"),
            provided=v.get("provided"),
            texts=v.get("user_messages"),
            draft=v.get("draft"),
        ),
        False,
        ViewSpec(drop=_PROPOSAL_DROPPED),
    ),
    "plan-proposal": Action(
        "Show this conversation's plan proposal waiting for the user's approval, if any.",
        (),
        lambda service, v: service.proposal(),
        False,
        ViewSpec(drop=tuple(f"proposal.{path}" for path in _PROPOSAL_DROPPED)),
    ),
    "plan-approve": Action(
        "Create the plan of this conversation's proposal, exactly as proposed, queued for the"
        " plan executor. Only after the user approved it.",
        (IDEMPOTENCY_KEY, ORIGIN, USER_PROMPTS),
        lambda service, v: service.approve_plan(
            v["idempotency_key"],
            user_prompts=v.get("user_prompts") or (),
            origin=v.get("origin"),
        ),
        True,
    ),
    "status": Action(
        "Show the loop: state, targets, stage values and verdicts, the CV methods each attempt's"
        " first stage runs with, the gears a next stage can run (what each addresses, its guide),"
        " pending plan commands, budget and 'next'.",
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
    "report": Action(
        "The plan's delivery report: its report.md and the report.json record behind it"
        " (`running` while the loop runs, `final` once it ends).",
        (PLAN,),
        lambda service, v: service.report(v["plan_id"]),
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
        "Start a queued plan: attempt 1's first stage, leased to this plan executor.",
        (PLAN, Param("executor", "Plan executor id"), IDEMPOTENCY_KEY),
        lambda service, v: service.start(v["idempotency_key"], v["plan_id"], v["executor"]),
        True,
    ),
    "reported": Action(
        "Record that the user was told the plan was submitted, a stage ended, its decision is"
        " overdue, it has ended, or that a plan command was handled.",
        (
            PLAN,
            Param("event", "What the user was told", choices=REPORT_EVENTS),
            Param(
                "ref",
                "The queue item's ref: the plan command (handled) or the stage, <attempt>/<gear>"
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
                "automatic",
                "The plan scheduler's own resume of a plan waiting for it (true)",
                required=False,
                internal=True,
            ),
            Param(
                "runtime_config",
                "New values for settings that change only how the work runs, nested as in the model's"
                " config (the teacher's runtime_config, e.g. {\"dataset\": {\"train\": {\"num_workers\": 4}}}"
                " after a Job was killed for memory); the steps still to run use them",
                Kind.JSON,
                required=False,
            ),
        ),
        lambda service, v: service.resume_plan(
            v["idempotency_key"],
            v["plan_id"],
            v.get("automatic") in (True, "true"),
            v.get("runtime_config"),
        ),
        True,
    ),
    "plan-retry": Action(
        "Retry a plan that ended, from where it stopped — the user's command; the plan supervisor"
        " cannot issue it. A `failed` plan runs its last stage's failed and not-run steps again"
        " (the succeeded steps keep their recorded results). An `exhausted` plan retries only"
        " with `retry.budget.gpu_hours` raised to a new plan total. Refused when the plan has not"
        " ended (`plan_not_ended`) or ended another way (`loop_finished`), was replaced"
        " (`plan_replaced`), or is exhausted without a raise (`budget_exhausted`).",
        (
            PLAN,
            Param(
                "retry",
                "{budget?: {gpu_hours: <new plan total>, wall_clock_s?: <new plan total>},"
                " reason?: <the user's why>}",
                Kind.JSON,
                required=False,
            ),
            IDEMPOTENCY_KEY,
        ),
        lambda service, v: service.retry(v["idempotency_key"], v["plan_id"], v.get("retry")),
        True,
    ),
    "decision-answer": Action(
        "Answer the decision a running stage is parked on (status next 'gear_decision'; for the"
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
        "Show the plan store's record of a plan: every attempt with its stages and steps (errors,"
        " codes, details) and every plan command with its handling. Secrets are masked.",
        (PLAN,),
        lambda service, v: service.plan_history(v["plan_id"]),
        False,
    ),
    "read-file": Action(
        "Read a text file of this conversation's plan folders, its gear session records or the"
        " models store (a release's file listing, a model's training spec) by its absolute path, a"
        " page of lines at a time. Secrets are masked.",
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
        "Judge the latest stage and start the next model in a new revision.",
        (PLAN, Param("proposal", "{judgment?, gears, reason}", Kind.JSON), IDEMPOTENCY_KEY),
        lambda service, v: service.propose(v["idempotency_key"], v["plan_id"], v["proposal"]),
        True,
    ),
    "next-stage": Action(
        "Judge the latest stage and start the attempt's next stage: an offered gear that addresses"
        " what the stage left unmet, from the stage's checkpoint.",
        (
            PLAN,
            Param("decision", "{judgment?, gear, workflow?, settings?, reason}", Kind.JSON),
            IDEMPOTENCY_KEY,
        ),
        lambda service, v: service.start_next_stage(v["idempotency_key"], v["plan_id"], v["decision"]),
        True,
    ),
    "finish": Action(
        "End the loop: candidate_found or exhausted.",
        (
            PLAN,
            Param("decision", "{kind, judgment?, candidate?, reason}", Kind.JSON),
            IDEMPOTENCY_KEY,
        ),
        lambda service, v: service.finish(v["idempotency_key"], v["plan_id"], v["decision"]),
        True,
    ),
    "follow-up-propose": Action(
        "Preview a follow-up for an idle task plan: the change it would run ({workflow, inputs?,"
        " settings?, budget?}; an input may name {from_stage, slot} for the artifact that stage"
        " gave). Keeps it as the plan's pending follow-up.",
        (
            PLAN,
            Param("change", "{workflow, inputs?, settings?, budget?}", Kind.JSON),
            REASON,
            IDEMPOTENCY_KEY,
        ),
        lambda service, v: service.propose_follow_up(
            v["idempotency_key"], v["plan_id"], v["change"], v["reason"]
        ),
        True,
    ),
    "follow-up-approve": Action(
        "Run the idle task plan's pending follow-up: its stage starts in the same attempt.",
        (PLAN, IDEMPOTENCY_KEY),
        lambda service, v: service.approve_follow_up(v["idempotency_key"], v["plan_id"]),
        True,
    ),
    "close": Action(
        "Close an idle task plan.",
        (PLAN, REASON, IDEMPOTENCY_KEY),
        lambda service, v: service.close(v["idempotency_key"], v["plan_id"], v["reason"]),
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
    "code-read": Action(
        "Read an agent-written code bundle (its sources, status, lineage), or list this conversation's"
        " bundles without sha256. With {plan_id, image, module} instead, read one module's source"
        " inside a described image — a read-only Job on the idle task plan (one of its automatic"
        " code runs); repeat it after the stage ends and the earlier read answers from the plan's"
        " stages without running again.",
        (
            Param("plan_id", PLAN.help, required=False),
            Param("image", "The image to read in (a described image key)", required=False),
            Param("module", "The dotted module of khai or the image's stacks", required=False),
            Param("sha256", "The bundle's digest", required=False),
            Param("path", "One file of the bundle to read a slice of", required=False),
            Param("start", "The slice's first line (1-based)", Kind.INTEGER, required=False),
            Param("limit", "The slice's line count at most", Kind.INTEGER, required=False),
            Param("reason", REASON.help, required=False),
            Param("idempotency_key", IDEMPOTENCY_KEY.help, required=False),
        ),
        lambda service, v: (
            service.read_source(
                v["idempotency_key"], v["plan_id"], v["image"], v["module"], v.get("reason") or "read source"
            )
            if v.get("image") and v.get("module")
            else service.read_code(v.get("sha256"), v.get("path"), v.get("start"), v.get("limit"))
        ),
        True,
    ),
    "code-edit": Action(
        "Write a child of a code bundle by exact contextual edits (a list of {path, old, new},"
        " applied in order: old occurs once in the file — empty only to write a new file — new null"
        " deletes the file only when old is its whole text). The child is kept validated with the"
        " bundle as its parent; a parent's approval is not inherited.",
        (
            Param("sha256", "The bundle's digest"),
            Param(
                "edits", "The edits: [{path, old, new}, ...]", Kind.JSON,
                schema=lambda: {"type": "array", "items": {"type": "object"}},
            ),
            REASON,
            IDEMPOTENCY_KEY,
        ),
        lambda service, v: service.edit_code(v["idempotency_key"], v["sha256"], v["edits"], v["reason"]),
        False,
    ),
    "code-diff": Action(
        "A bounded unified diff of two bundles' sources ({sha256, other}): the changed paths and"
        " each one's diff, the sources' digests.",
        (
            Param("sha256", "The bundle's digest"),
            Param("other", "The other bundle's digest"),
        ),
        lambda service, v: service.diff_code(v["sha256"], v["other"]),
        False,
    ),
    "code-propose": Action(
        "Propose a code bundle ({schema: khai.code-bundle.v1, files: {path: source}, entry: 'module:Class',"
        " purpose: analysis|chart|converter|override|fix, reads?, gives?, lineage: {parent?, author,"
        " reason}}). It is checked and kept validated; returns its digest, approval level and preview."
        " analysis and chart bundles run on their own within the plan's budget; any other needs the"
        " user's approval of the preview first.",
        (Param("bundle", "The bundle", Kind.JSON), IDEMPOTENCY_KEY),
        lambda service, v: service.propose_code(v["idempotency_key"], v["bundle"]),
        False,
    ),
    "code-approve": Action(
        "Record that the user approved a bundle's preview (only after showing it to the user).",
        (Param("sha256", "The bundle's digest"), IDEMPOTENCY_KEY),
        lambda service, v: service.approve_code(v["idempotency_key"], v["sha256"]),
        False,
    ),
    "code-run": Action(
        "Run a bundle on an idle task plan as a follow-up stage, sandboxed (no network, no"
        " credentials, inputs read only): of names the slot it reads, gear the gear whose image"
        " runs it, resources its resource request ({gpu, requires_cuda, time_s, memory_mb}: a GPU"
        " or more memory or time than the site's sandbox policy is refused), variants a warm batch"
        " of settings objects (one Job, run_variant per settings, at most 16 — exactly one with"
        " interactive: the session's first turn), interactive a warm session's bounds"
        " ({max_turns, idle_s}: its turns charge the quota up front and it answers with a"
        " session_id code-next commands and code-session reads), from_stage an"
        " earlier finished run_code stage's position whose workspace files are the run's input"
        " (exclusive with of).",
        (
            PLAN,
            Param("sha256", "The bundle's digest"),
            Param("of", "The slot the bundle reads", required=False),
            Param("gear", "The gear whose image runs it", required=False),
            Param("resources", "The run's resource request", Kind.JSON, required=False),
            Param(
                "variants", "The warm batch's settings objects", Kind.JSON, required=False,
                schema=lambda: {"type": "array", "items": {"type": "object"}, "maxItems": 16},
            ),
            Param(
                "interactive", "The warm session's bounds {max_turns, idle_s}", Kind.JSON,
                required=False,
                schema=lambda: {
                    "type": "object", "additionalProperties": False,
                    "required": ["max_turns", "idle_s"],
                    "properties": {
                        "max_turns": {"type": "integer", "minimum": 1, "maximum": 16},
                        "idle_s": {"type": "integer", "minimum": 1, "maximum": 300},
                    },
                },
            ),
            Param(
                "from_stage", "The earlier run_code stage whose files the bundle reads",
                Kind.INTEGER, required=False,
            ),
            REASON,
            IDEMPOTENCY_KEY,
        ),
        lambda service, v: service.run_code(
            v["idempotency_key"], v["plan_id"], v["sha256"], v.get("of"), v.get("gear"), v["reason"],
            v.get("resources"), v.get("variants"), v.get("from_stage"), v.get("interactive"),
        ),
        True,
    ),
    "code-session": Action(
        "The live state of a plan's run_code session ({plan_id, session_id} — read-only):"
        " starting, waiting, running or closed (gone when its Job folder was swept — never a"
        " success), the last completed turn with its bounded summary and execution key, the close"
        " reason and the stage's own status (closed is the worker's word; the stage's status is"
        " what confirms the result).",
        (PLAN, Param("session_id", "The session's id")),
        lambda service, v: service.code_session(v["plan_id"], v["session_id"]),
        False,
    ),
    "code-next": Action(
        "Queue the next turn of a plan's run_code session ({plan_id, session_id, turn}: the turn"
        " after the last completed one — its settings object, or close true to end the session;"
        " exactly one of them). A queued acknowledgement only: the reply arrives on code-session"
        " when the worker finishes the turn; a closed session or a terminal plan takes no more.",
        (
            PLAN,
            Param("session_id", "The session's id"),
            Param("turn", "The turn to queue (the last completed turn + 1)", Kind.INTEGER),
            Param("settings", "The turn's settings object", Kind.JSON, required=False),
            Param(
                "close", "Close the session instead of a settings turn", Kind.JSON,
                required=False, schema=lambda: {"type": "boolean"},
            ),
            IDEMPOTENCY_KEY,
        ),
        lambda service, v: service.code_next(
            v["idempotency_key"], v["plan_id"], v["session_id"], v["turn"],
            v.get("settings"), _close_flag(v.get("close")),
        ),
        True,
    ),
    "code-compare": Action(
        "The execution evidence of a plan's run_code stages ({plan_id, stages} a list of their"
        " positions, at most 8 — read-only): each stage's status, Job id, bundle, workspace"
        " manifest, its recorded source and execution digests, image digest, bounded summary and"
        " gpu_seconds — for comparing revisions before choosing one.",
        (
            PLAN,
            Param(
                "stages", "The stage positions to compare", Kind.JSON,
                schema=lambda: {"type": "array", "items": {"type": "integer", "minimum": 1},
                                "minItems": 1, "maxItems": 8},
            ),
        ),
        lambda service, v: service.compare_code(v["plan_id"], v["stages"]),
        False,
    ),
    "code-promote": Action(
        "Record the merge request that brings an approved bundle into its gear (promotion is by review).",
        (
            Param("sha256", "The bundle's digest"),
            Param("merge_request", "The merge request's URL"),
            IDEMPOTENCY_KEY,
        ),
        lambda service, v: service.promote_code(v["idempotency_key"], v["sha256"], v["merge_request"]),
        False,
    ),
    "study-propose": Action(
        "Preview a bounded experiment study on an idle task plan: the objective, the earlier"
        " succeeded run_code stage whose workspace every CPU trial reads (from_stage), the"
        " trial, failure and wall-second bounds. Show the user the returned scope exactly;"
        " its digest is what study-approve approves, once they confirmed it.",
        (
            PLAN,
            Param("objective", "What the study prototypes (nonblank, at most 2000 characters)"),
            Param(
                "from_stage", "The succeeded run_code stage whose workspace the trials read",
                Kind.INTEGER,
            ),
            Param(
                "max_trials",
                "The most trials the study runs (1..16, within the plan's automatic code runs)",
                Kind.INTEGER,
            ),
            Param(
                "max_failed_trials",
                "The most rejected or failed trials before the study ends (1..max_trials)",
                Kind.INTEGER,
            ),
            Param("wall_s", "The study's wall-clock bound, seconds (1..1800)", Kind.INTEGER),
            Param(
                "session",
                "Opt the trials into live sessions: {gpu (0 or 1), max_turns (2..16),"
                " idle_s (1..300)} — omitted for plain CPU trials",
                Kind.JSON,
                required=False,
            ),
            IDEMPOTENCY_KEY,
        ),
        lambda service, v: service.propose_study(
            v["idempotency_key"], v["plan_id"], v["objective"], v["from_stage"],
            v["max_trials"], v["max_failed_trials"], v["wall_s"], v.get("session"),
        ),
        True,
    ),
    "study-approve": Action(
        "Approve the idle task plan's proposed study, exactly the preview's digest — only after"
        " the user confirmed that scope: the plan's executor then decides its trials.",
        (
            PLAN,
            Param("digest", "The proposed study's digest"),
            IDEMPOTENCY_KEY,
        ),
        lambda service, v: service.approve_study(
            v["idempotency_key"], v["plan_id"], v["digest"]
        ),
        True,
    ),
    "study-status": Action(
        "The plan's latest study (read-only): its state and version, its scope, each trial's"
        " stage, status and bounded summary or error, its rejections and its result.",
        (PLAN,),
        lambda service, v: service.study_status(v["plan_id"]),
        False,
    ),
    "study-stop": Action(
        "Revoke the plan's active study at the user's command: no more decisions; a running"
        " trial drains to stopped, never reported ended before its stage is.",
        (PLAN, IDEMPOTENCY_KEY),
        lambda service, v: service.stop_study(v["idempotency_key"], v["plan_id"]),
        True,
    ),
    "stop": Action(
        "Stop the loop at the user's command.",
        (PLAN, REASON, IDEMPOTENCY_KEY),
        lambda service, v: service.stop(v["idempotency_key"], v["plan_id"], v["reason"]),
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
    ``credentials``: the API keys the gateway gives their Jobs, ``ExecutionSite.credentials``;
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
                describe=name in DESCRIBING_ACTIONS,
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


def _close_flag(value: Any) -> bool:
    """A ``code-next`` ``close`` argument — a boolean or absent, never coerced."""
    if value is None:
        return False
    if not isinstance(value, bool):
        raise ValidationError("invalid_arguments", "code-next's close is true or absent")
    return value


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
