# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The KHAI CV service: every action the agents run, and the loop rules behind them.

The CV agent proposes a plan (``propose_plan``, kept per owner as the plan proposal); once the user
approves it, Intake creates exactly that plan (``approve_plan``). A plan made by ``create_plan``,
``approve_plan`` or ``replan`` waits ``queued`` until the plan executor starts it. The plan
supervisor drives the loop; this service decides what is allowed. After each gear stage the plan
supervisor judges the stage against its targets, then:

- accuracy not met: propose the next teacher (a new revision with its gears);
- accuracy met, a performance target (latency, memory) not met: start the Model Gear;
- every target met: finish with that stage as the candidate to deploy;
- nothing left to try: finish as exhausted.

A budget that runs out (the plan's wall time, the plan's or the attempt's GPU hours) cancels the running
stage like a stop, but returns the decision to the plan supervisor: once the wall time is used only
``finish`` is allowed (``wall_time_exhausted``), and once the GPU hours are, no next teacher fits. The
cancelled stage keeps what its gear measured before it stopped (the Data Gear's best checkpoint so far:
the kept round's, else the starting one with its baseline), so finishing delivers it, writes the final
record and reports the plan's end. A user's stop ends the plan ``stopped`` and delivers nothing.

Once the plan supervisor finished a plan whose request gave a benchmark (one its staging did not skip),
that delivers a Data Gear checkpoint and that ended inside its budget, the plan runs on (``running``,
its ``finish`` answers ``scoring``): one ``benchmark`` stage scores that checkpoint and the one its
attempt started from on the sealed benchmark
(``ServicePorts.benchmark``), on its own GPU allowance (``planner.plan.final_benchmark_gpu_hours``) apart
from the plan's budget and wall time, then the plan ends as decided and its delivery gets the score. A
plan whose wall time or GPU hours ran out starts nothing more: its record says the test set was not
scored and why. The plan supervisor, its views
(``status``, ``attempt_result``, ``diagnose``) and every decision see nothing of it: it runs after the
last decision, and only the delivery (``report.json``, ``report.md``, the model card) and the user's
``ended`` item show it.

Write actions take a caller-chosen ``idempotency_key``: repeating a call returns the first
response, and reusing a key for different arguments is a conflict. Write actions only change
stored state; ``reconcile`` is what submits, polls and cancels jobs.

Every decision of the plan supervisor (propose, model-gear, finish) writes a new revision of the plan:
the previous PlanSpec with its revision increased, the decision recorded and, for propose, the
next teacher's gears. The original plan (revision 1) and every revision are kept; attempts record
what actually ran and the revision whose gears they ran.

A service acts for one owner (a user or chat session): it lists, reads and changes only that
owner's plans, and idempotency keys are unique per owner. ``reconcile`` advances every owner's
started plans, and ``queue`` lists every owner's plans for the plan scheduler.

The user's command about an existing plan is a plan command (``plan-command``: ``change`` or
``stop``), posted by Intake and handled by the plan supervisor (``replan``, ``stop``); while a plan
has a pending command its ``next`` is ``command``. The supervisor's report marks the command
handled (``record-run`` with its ``command_id``), and the user is told.

The user is told (``queue``'s ``to_report``, recorded by ``reported``) when a plan starts
(``submitted``), when each gear stage of a running plan ends, with its values and failed steps
(``progress``), when a plan has waited for the plan supervisor's decision longer than
``ServicePorts.decision_overdue_seconds`` after a stage ended (``decision_overdue``, once per
stage), when a plan command was handled (``handled``) and when the plan ends (``ended``).

A gear stage checks its worker each time its gear session starts or resumes (the gear session's
preflight check). When the check fails, the plan fails (``failed``) with the check's report as its
reason, without a decision of the plan supervisor: its ``ended`` item carries that report as
``raw_error``, which the user sees as it is. Once the user fixed the worker, ``resume_plan`` runs
the same plan again from where it stopped.

A gap analysis whose VLM endpoint still rate-limits it after its retries (a step failed with
``vlm_rate_limited``) fails the plan the same way, with the step's error as its reason, but the
plan resumes by itself: ``queue`` lists it under ``resuming`` with its ``resume_at``
(``ServicePorts.rate_limit_resume_seconds`` after it failed), and the plan scheduler calls
``resume_plan`` with ``automatic`` once that time has come. At most
``ServicePorts.max_auto_resumes`` automatic resumes follow each other; after them the plan stays
failed until the user resumes it (which starts the count again). Meanwhile the user can resume it
at once, or stop it (``stop``: the automatic resume is cancelled and the plan is ``stopped``).

A step whose Job its worker stopped because the worker's accounting database was unavailable (a step
failed with ``worker_accounting_unavailable``: most often a disk stall; the worker restarts) fails the
plan the same way and it resumes by itself too, ``ServicePorts.worker_stopped_resume_seconds`` after it
failed, counted against the same ``max_auto_resumes``; the resume checks the worker again first.

One plan executor drives a started plan at a time: ``start`` and ``status`` with ``lease`` take or renew
its lease (``LEASE_SECONDS``), and a plan leased to another executor is refused with
``plan_leased``.

With ``ServicePorts.segments`` (not wired into the gateway yet), a plan runs the workflow segments its
supervisor writes instead of its gear stages: each attempt starts waiting for the supervisor
(``awaiting_decision``); ``run_segment`` saves its next segment (checked against the plan: every problem
refuses it as ``segment_refused``) and the next ``reconcile`` submits it; once it ended, the plan waits
for the supervisor again with the segment's digest as its reason. A segment that failed with one of
``RESUMABLE_CODES`` fails the plan as a gear stage does, and ``resume_plan`` runs it again. The
attempt's segments share one GPU allowance (``_attempt_allowance``): a segment is refused once it is
used, and a running one is cancelled when it passes it. Its Model Gear (``start_model_gear``) starts from
the attempt's kept checkpoint (its Data Gear stage record, ``_attempt_result``) and runs as a gear stage
(``_running_model_gear``), which measures what the segments do not: the deployed model's latency and
memory on the deployment target. The attempt runs no segment after it (``model_gear_started``).

Whenever the latest attempt's Data Gear stage meets the accuracy KPI but a performance target is not met
(a segment measures no latency or memory: not met), its Model Gear is due (``_model_gear_due``, the
status' ``model_gear_due``) while the wall time and GPU hours allow it: the next segment, ``propose`` and
an ``exhausted`` ``finish`` are refused (``model_gear_due``) until the supervisor starts it.
"""

import hashlib
import json
import logging
import math
import re
import shutil
import statistics
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlparse

from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.cv.container import ExecutionPort, JobState
from khai.core.cv.schema import workflow_id
from khai.core.cv.validation import atomic_json, inline_refs
from khai.core.cv.vocab import ErrorCode, Module
from khai.core.errors import BudgetExceeded, ConflictError, KhaiError, NotFoundError, ValidationError
from khai.core.interfaces.telemetry import ModelUsageReader
from khai.core.telemetry import TelemetryRecorder
from khai.harness.cv.approval import execution_disclosure
from khai.harness.cv.context import CvContext
from khai.harness.cv.defaults import DATA_ROOT_FIELD, SiteDefaults
from khai.harness.cv.documents import plain
from khai.harness.cv.errors import fail
from khai.harness.cv.extract import extract
from khai.harness.cv.gears import DRAFT_SCHEMA, GearsContext, Teachers
from khai.harness.cv.loop import plan_index, root_cause_report, run_record
from khai.harness.cv.loop.layout import DELIVERY_DIR, GAP_REPORT_FILE, MODEL_CARD, PLAN_FILE
from khai.harness.cv.loop.records import (
    DEFAULT_OWNER,
    SECONDS_PER_HOUR,
    AgentReport,
    Attempt,
    CommandKind,
    LoopStatus,
    Plan,
    PlanCommand,
    Segment,
    Stage,
    StageStatus,
    StepRecord,
    StepStatus,
)
from khai.harness.cv.loop.store import LoopStore, Proposal, StoredResponse
from khai.harness.cv.methods import plan_methods
from khai.harness.cv.planner.model_catalog import CvModelCatalog
from khai.harness.cv.recipes import RECIPE_VERSION, STAGES, StageInputs, Step
from khai.harness.cv.registries.workflows import CHECKPOINT, PlanProfile, Workflow, resolve_workflow
from khai.harness.cv.runner.mining import mining_method
from khai.harness.cv.runner.operations import killed_job
from khai.harness.cv.schema import TEXT_SCHEMA, digest, merged, require_schema
from khai.harness.cv.segment_session import SegmentSessions, segment_job_id
from khai.harness.cv.segments import BUILTINS, OP_MODULES, OPS
from khai.harness.cv.targets import ACCURACY, JUDGED_GEARS, PERFORMANCE, Gear, bound, meets, targets
from khai.harness.cv.task import (
    FROM_DEFAULT,
    INVALID_PLAN_SPEC,
    INVALID_PLAN_SPEC_MESSAGE,
    PLAN_SPEC_SCHEMA,
    PlanCompiler,
    PlanHeader,
    Replan,
)
from khai.harness.logs import log_event
from khai.harness.masking import loggable, mask_secrets, masked_json
from khai.harness.runs.bridge import StageRunner
from khai.harness.runs.supervisor import (
    WALL_TIME_REASON,
    budget_spent,
    gpu_stop_reason,
    past_deadline,
)
from khai.harness.workflow.plans import trace as request_trace

QUEUED_REASON = "waiting for the plan executor"
# A proposal made with another DEFT VLM than /model deft names now: refused at approval, flagged when shown.
DEFT_PROFILE_CHANGED = "deft_profile_changed"
# A proposal whose own checkpoint file changed since it was shown (another sha256): refused at approval.
CHECKPOINT_CHANGED = "checkpoint_changed"
# How many of the plans that most recently ran to their end give the typical run time a queued plan is
# expected to take (their median), for the queue's wait estimates.
TYPICAL_PLAN_SAMPLE = 20
_RAN_TO_END = (LoopStatus.CANDIDATE_FOUND, LoopStatus.EXHAUSTED, LoopStatus.COMPLETED)
# The diagnosis reads' bounds (``diagnose``, ``read_file``, ``search_logs``).
READ_LINES, READ_BYTES = 400, 64 * 1024  # most lines and bytes one read_file call returns
READ_LINE_BYTES = 4096  # a longer line comes back in pieces
READ_SCAN_BYTES = 64 * 1024 * 1024  # most bytes read_file passes over to reach its start line
TEXT_PROBE_BYTES = 8192  # a file with a NUL byte in its first bytes is binary
LOG_FILES = 10  # how many of the newest gateway logs a search reads
LOG_SCAN_BYTES = 64 * 1024 * 1024  # most log bytes a search reads, the newest
LOG_LINE_CHARS = 600
DEFAULT_LOG_LINES, MAX_LOG_LINES = 50, 200
GEAR_LOG_LINES = 40  # a diagnosed gear session's last log lines
TRACEBACK_LINES = 30  # unstamped lines kept after a kept log line (its traceback)
LOG_TIME = re.compile(r"\d{4}-\d{2}-\d{2}(?: \d{2}:\d{2}(?::\d{2})?)?")  # a search's since / until
LOG_STAMP = re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}")  # how a gateway log line starts
# The CV service's evidence lines, which ``diagnose`` reads back from the gateway log: each drafted task
# (``draft_task``) and each refused call, with why (``_logged_refusal``, ``validate_revision``).
DRAFTED_EVENT = "task.drafted"
REFUSAL_EVENTS = frozenset(
    {
        "task.draft_failed",
        "plan.propose_failed",
        "plan.approve_failed",
        "plan.create_failed",
        "plan.replan_failed",
        "revision.propose_failed",
        "revision.invalid",
    }
)
# What a diagnosis shows of each refusal line, besides when and what was refused.
REFUSAL_FIELDS = ("error_code", "reason", "issues", "details", "plan_id", "idempotency_key", "digest")
REFUSALS_SHOWN = 5  # a diagnosis' latest refusals
# A plan's execution facts in the gateway log that a diagnosis shows: its stages' ends, rate limits and
# resumes (``plan.*``), and each warning about its gear sessions, steps and Jobs (a failed preflight,
# session, step or Job: ``gear.*``, ``step.failed``, ``job.finished``).
EXECUTION_EVENTS = frozenset(
    {
        "plan.stage_ended",
        "plan.rate_limited",
        "plan.resumed",
        "gear.preflight",
        "gear.session",
        "gear.session_resumed",
        "step.failed",
        "job.finished",
    }
)
EVENTS_SHOWN = 20  # a plan diagnosis' latest execution facts
DRAFTS_KEPT = 20  # the latest drafts a refused task is matched with (``from_draft``)
CHANGES_SHOWN = 20  # most of a draft's changes shown with a refusal
# A plan's record, written when it is created: ``<workspace>/<plan>/plan.json`` (``PLAN_FILE``,
# ``_write_plan_record``). Version 2 adds the plan's request trace (``request_trace``).
PLAN_RECORD_VERSION = 2
# The plan's request trace (``request_trace``), relative to its folder: in its delivery folder.
TRACE_PATH = f"{DELIVERY_DIR}/{request_trace.TRACE_FILE}"
MODEL_SUFFIX = ".model"
LEASE_SECONDS = 120.0
REPORT_EVENTS = ("submitted", "ended", "handled", "progress", "decision_overdue")
# What the user is told about each event (``queue``'s ``to_report`` items carry it as ``text``).
REPORT_TEXTS = {
    "submitted": (
        "Plan {plan_id} was submitted for execution. The gears are running; you will get the"
        " result when the plan ends."
    ),
    "progress": "Progress on plan {plan_id}: {summary}.",
    "decision_overdue": (
        "Plan {plan_id} is waiting longer than expected: {summary}. It keeps waiting; the user can"
        " stop or change it."
    ),
    "ended": "Plan {plan_id} has ended ({status}). The plan supervisor's final report:\n\n{report}",
    # The end of a failed plan: its item carries the raw error (``raw_error``), shown to the user as is.
    "failed": (
        "Plan {plan_id} has failed: its worker did not pass the preflight check, so the plan stopped"
        " and nothing more runs. The raw error says what to fix on the worker; once it is fixed, the"
        " user can resume the plan, which continues where it stopped."
    ),
    # The end of a plan that judges no candidate whose workflow step failed (not resumed).
    "step_failed": (
        "Plan {plan_id} has failed: a step of its workflow failed, so the plan stopped and nothing more"
        " runs. The raw error says why; once what it names is fixed, the user can ask KHAI for a new plan."
    ),
    # The end of a plan its host killed a step's Job of (most often out of memory).
    "killed": (
        "Plan {plan_id} has failed: the host of its worker killed one of its Jobs (exit code 137, most"
        " often out of memory), so the plan stopped and nothing more runs; no teacher is counted as"
        " tried. The raw error names the step; once the host has the memory, the user can resume the"
        " plan, which runs that step again and continues where it stopped."
    ),
    "handled": (
        "The plan supervisor handled the user's command to {kind} plan {plan_id}. Its report:\n\n{report}"
    ),
    # The end of a plan its rate-limited gap analysis failed, which resumes by itself.
    "rate_limited": (
        "Plan {plan_id} has failed for now: the VLM endpoint of its gap analysis still rate-limited it"
        " (HTTP 429) after every retry, so nothing runs until it resumes by itself at {resume_at}"
        " (automatic resume {number} of {most}) and continues where it stopped. Until then the user"
        " can resume it at once, or stop it."
    ),
    # The end of a plan whose Job its worker stopped when its accounting database failed: it resumes by
    # itself.
    "worker_stopped": (
        "Plan {plan_id} has failed for now: its worker stopped its Jobs because the worker's accounting"
        " database was unavailable (most often the disk stalled), and the worker restarts. Nothing runs"
        " until the plan resumes by itself at {resume_at} (automatic resume {number} of {most}), checks"
        " its worker again and continues where it stopped. Until then the user can resume it at once,"
        " or stop it."
    ),
    "worker_stopped_final": (
        "Plan {plan_id} has failed: its worker stopped its Jobs again because the worker's accounting"
        " database was unavailable, after {most} automatic resumes, so the plan stopped and nothing"
        " more runs. Once the worker's disk keeps up (see the worker's log: System health), the user"
        " can resume the plan, which continues where it stopped."
    ),
    # The same end once the automatic resumes are used up.
    "rate_limited_final": (
        "Plan {plan_id} has failed: the VLM endpoint of its gap analysis still rate-limited it"
        " (HTTP 429) after every retry and {most} automatic resumes, so the plan stopped and nothing"
        " more runs. Once the endpoint accepts requests again, the user can resume the plan, which"
        " continues where it stopped."
    ),
}
# What the ``ended`` item of a plan whose request gave a benchmark adds: its test set
# (``run_record.test_set``).
TEST_SET_TEXT = (
    "Test set (the sealed benchmark, held out: never trained on and never used to choose, so its score is"
    " independent of the tuning-set results above): {test_set}."
)
# What the ``ended`` item of a plan that delivered a model file adds: the file and its size (the model
# card's ``size`` and ``size_bytes``).
MODEL_SIZE_TEXT = "Delivered model file: {file}, {size} ({size_bytes:,} bytes)."
PREFLIGHT_FAILED = ErrorCode.WORKER_PREFLIGHT_FAILED.value  # a step's error code that fails its plan
# A step's error code that fails its plan until the plan scheduler resumes it by itself.
RATE_LIMITED = ErrorCode.VLM_RATE_LIMITED.value
# A step's error code that fails its plan until the user resumes it: its Job's host killed it (out of memory).
JOB_KILLED = ErrorCode.JOB_KILLED.value
# A step's error code that fails its plan until the plan scheduler resumes it by itself: its worker stopped
# its Job when the worker's accounting database was unavailable.
WORKER_STOPPED = ErrorCode.WORKER_ACCOUNTING_UNAVAILABLE.value
# the failed steps resume_plan runs again
RESUMABLE_CODES = (PREFLIGHT_FAILED, RATE_LIMITED, JOB_KILLED, WORKER_STOPPED)
SEGMENT_OPS = (*OPS, *BUILTINS)  # the op and builtin kinds a plan's segments may use
SEGMENT_GPU_FIELDS = ("gpu_count", "budget_counts_gpus")  # an attempt's segments all have its first one's
FIRST_SEGMENT = "attempt {attempt} started: run its baseline segment"  # the reason it waits at first
_SEGMENT_STATUS = {
    JobState.SUCCEEDED: StepStatus.SUCCEEDED,
    JobState.FAILED: StepStatus.FAILED,
    JobState.CANCELLED: StepStatus.CANCELLED,
}
RATE_LIMIT_RESUME_SECONDS = 600.0
WORKER_STOPPED_RESUME_SECONDS = 300.0
MAX_AUTO_RESUMES = 3
# How long a plan may wait for the plan supervisor's decision after a stage ended before the user is
# told (once per stage).
DECISION_OVERDUE_SECONDS = 600.0
MAX_AGENT_RUNS = 50
_LOGGER = logging.getLogger(__name__)
VALUE_TOLERANCE = 1e-6
DECISION_KINDS = (LoopStatus.CANDIDATE_FOUND.value, LoopStatus.EXHAUSTED.value, LoopStatus.COMPLETED.value)
GAP_REPORT = "gap_report"  # the gap report's artifact name; ``GAP_REPORT_FILE`` is its delivered file
ROOT_CAUSE_LEDGER = "root_cause_ledger"  # the ledger the last gap analysis wrote (``SegmentSessions.made``)
ROOT_CAUSE_REPORT = "root_cause_report"  # the report printed from it (``root_cause_report.write``)
# the delivery folder's name of a delivered stage's artifact (``DataGearResult.artifacts``), when not its own
DELIVERY_FILES = {
    GAP_REPORT: GAP_REPORT_FILE,
    ROOT_CAUSE_LEDGER: "root_cause_ledger.json",
    "mined_selection": "mined_selection.json",
    "mined_samples": "mined_samples.jsonl",
}

_REASON = {"type": "string", "minLength": 1, "maxLength": 1000}
MAX_FACTS_PLANS = 20  # plans one ``plan_facts`` call reads
PLAN_IDS_SCHEMA = {
    "type": "array",
    "minItems": 1,
    "maxItems": MAX_FACTS_PLANS,
    "uniqueItems": True,
    "items": {"type": "string", "minLength": 1},
}
_STAGE_REF = {
    "attempt": {"type": "integer", "minimum": 1},
    "stage": {"enum": [gear.value for gear in JUDGED_GEARS]},
}
ARGUMENTS_MESSAGE = "The arguments do not match the tool schema"
# A partial TaskSpec: only the fields the user changed. The new task is checked in full later.
CHANGE_SCHEMA = {"type": "object", "minProperties": 1}
# A change that gives one of these request blocks replaces it whole; any other block is merged.
REPLACED_BLOCKS = ("data", "model", "task", "workflow")

JUDGMENT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["attempt", "stage", "targets"],
    "properties": {
        **_STAGE_REF,
        "targets": {
            "type": "object",
            "additionalProperties": {
                "type": "object",
                "additionalProperties": False,
                "required": ["value", "met"],
                "properties": {"value": {"type": ["number", "null"]}, "met": {"type": "boolean"}},
            },
        },
    },
}

PROPOSAL_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["judgment", "gears", "reason"],
    "properties": {"judgment": JUDGMENT_SCHEMA, "gears": DRAFT_SCHEMA, "reason": _REASON},
}

AGENT_RUN_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["agent", "report"],
    "properties": {"agent": TEXT_SCHEMA, "report": TEXT_SCHEMA, "command_id": TEXT_SCHEMA},
}

COMMAND_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["kind", "text"],
    "properties": {
        "kind": {"enum": [kind.value for kind in CommandKind]},
        "text": {"type": "string", "minLength": 1, "maxLength": 4000},
    },
}

MODEL_GEAR_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["judgment", "reason"],
    "properties": {"judgment": JUDGMENT_SCHEMA, "reason": _REASON},
}

DECISION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["kind", "judgment", "reason"],
    "properties": {
        "kind": {"enum": list(DECISION_KINDS)},
        "judgment": JUDGMENT_SCHEMA,
        "candidate": {
            "type": "object",
            "additionalProperties": False,
            "required": ["attempt", "stage"],
            "properties": _STAGE_REF,
        },
        "reason": _REASON,
    },
    "if": {"properties": {"kind": {"const": LoopStatus.CANDIDATE_FOUND.value}}},
    "then": {"required": ["candidate"]},
}

# The decision recorded in a plan revision: what the plan supervisor sent, with the action and
# the attempt it started (propose, model-gear) or the kind and the candidate to deploy (finish).
RECORDED_DECISION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["action", "judgment", "reason"],
    "properties": {
        "action": {"enum": ["propose", "model-gear", "finish"]},
        "attempt": _STAGE_REF["attempt"],
        "kind": DECISION_SCHEMA["properties"]["kind"],
        "candidate": {
            **DECISION_SCHEMA["properties"]["candidate"],
            "required": ["attempt", "stage", "deploy_model", "checkpoint"],
            "properties": {
                **_STAGE_REF,
                "deploy_model": TEXT_SCHEMA,
                "checkpoint": {"type": ["string", "null"]},
            },
        },
        "judgment": JUDGMENT_SCHEMA,
        "reason": _REASON,
    },
    "if": {"properties": {"action": {"const": "finish"}}},
    "then": {
        "required": ["kind"],
        "properties": {"attempt": False},
        "if": DECISION_SCHEMA["if"],
        "then": DECISION_SCHEMA["then"],
        "else": {"properties": {"candidate": False}},
    },
    "else": {"required": ["attempt"], "properties": {"kind": False, "candidate": False}},
}

REVISION_SCHEMA = {"allOf": [PLAN_SPEC_SCHEMA, {"properties": {"decision": RECORDED_DECISION_SCHEMA}}]}


def _new_plan_id() -> str:
    return f"plan-{uuid.uuid4().hex[:12]}"


@dataclass(frozen=True)
class ServicePorts:
    """``execution`` runs operation Jobs; ``model_gear`` runs Model Gear requests; ``benchmark`` scores a
    plan's final checkpoint on its sealed benchmark once (None: no plan is scored, and its record says
    so). ``context`` is
    the site the plans are made against (its bindings are the teachers), ``defaults`` the site's task
    defaults and ``stages`` the Data Gear and Model Gear stages (the scripted recipes of
    ``cv/recipes.py`` by default, or the gear sessions). ``vlm_check`` checks a VLM model a request
    chooses when it is drafted (``PlanCompiler``); None: not checked. ``workers`` lists the workers
    registered with the gateway now, with their GPUs, which give a plan its GPU type
    (``PlanCompiler``); None: no GPU type is checked or chosen."""

    store: LoopStore
    execution: ExecutionPort
    model_gear: ExecutionPort
    context: CvContext
    benchmark: ExecutionPort | None = None
    defaults: SiteDefaults = field(default_factory=SiteDefaults)
    stages: Mapping[Gear, tuple[Step, ...]] = field(default_factory=lambda: STAGES)
    clock: Callable[[], float] = time.time
    new_plan_id: Callable[[], str] = field(default=_new_plan_id)
    decision_overdue_seconds: float = DECISION_OVERDUE_SECONDS
    # A plan its rate-limited gap analysis failed resumes by itself this long after it failed, at
    # most ``max_auto_resumes`` times in a row (a resume by the user starts the count again).
    rate_limit_resume_seconds: float = RATE_LIMIT_RESUME_SECONDS
    # A plan whose Job its worker stopped (its accounting database was unavailable) resumes by itself this
    # long after it failed, counted against the same ``max_auto_resumes``.
    worker_stopped_resume_seconds: float = WORKER_STOPPED_RESUME_SECONDS
    max_auto_resumes: int = MAX_AUTO_RESUMES
    telemetry: TelemetryRecorder | None = field(default=None, compare=False, repr=False)
    # What a diagnosis reads: the gateway's log folder, the gear sessions' records folder and the Job
    # folders (``<job id>``, named after their plan: None when this process keeps none).
    log_dir: Path | None = None
    session_records: Path | None = None
    job_folders: Path | None = None
    vlm_check: Callable[[str, str], None] | None = field(default=None, compare=False, repr=False)
    workers: Callable[[], Sequence[WorkerRegistration]] | None = field(
        default=None, compare=False, repr=False
    )
    # The plan index file (``plan_index.index_path``), which plan searches read; None: no search.
    plan_index: Path | None = None
    # The plan supervisor's workflow segments (``cv/segment_session.py``): when given, plans run the
    # segments their supervisor writes instead of their gear stages.
    segments: SegmentSessions | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class WriteCall:
    """One write call: the caller's idempotency key, the action and its arguments."""

    idempotency_key: str
    action: str
    arguments: Mapping[str, Any]


class CvService:
    """Not thread-safe: callers serialize access (``run_action`` holds a file lock)."""

    def __init__(self, ports: ServicePorts, workspace: Path, owner: str = DEFAULT_OWNER) -> None:
        self._ports = ports
        self._owner = owner
        self._store = ports.store
        self._context = ports.context
        self._catalog = CvModelCatalog(ports.context)
        self._teachers = Teachers(
            ports.context, ports.defaults.model_gear, ports.defaults.teacher_wall_clock_s
        )
        self._stages = ports.stages
        self._compiler = PlanCompiler(ports.context, ports.defaults, ports.vlm_check, ports.workers)
        backends = {Gear.DATA: ports.execution, Gear.MODEL: ports.model_gear}
        if ports.benchmark is not None:
            backends[Gear.BENCHMARK] = ports.benchmark
        self._runner = StageRunner(ports.store, backends, ports.stages, telemetry=ports.telemetry)
        self._workspace = workspace
        self._recorded_profiles: dict[str, Any] = {}  # by plan: its record's DEFT profile (it never changes)
        self._run_seconds: dict[str, float] = {}  # by plan that ran to its end: how long it ran

    def catalog(self, task_profile: str | None = None) -> dict[str, Any]:
        """The site's catalog: its model rows (of ``task_profile`` when given), the recipes and the
        planning inputs; ``unknown_task`` for a task profile the site does not have, naming the ones it
        has (``details.task_profiles``: each id and category), so a filter never reads as an empty
        catalog (QAB-070)."""
        if task_profile is not None and task_profile not in self._context.tasks.ids():
            known = [
                {"id": key, "category": self._context.tasks.describe(key)["category"]}
                for key in self._context.tasks.ids()
            ]
            fail(
                ErrorCode.UNKNOWN_TASK,
                f"No task profile {task_profile!r}; the site's task profiles: "
                + ", ".join(f"{t['id']} ({t['category']})" for t in known)
                + ". Ask again with one of them, or without a task profile for every model",
                details={"task_profiles": known},
            )
        recipes = {
            gear.value: [{"step": step.name, "operation": step.operation} for step in steps]
            for gear, steps in self._stages.items()
        }
        return {
            "models": self._catalog.summaries(task_profile),
            "recipe_version": RECIPE_VERSION,
            "recipes": recipes,
            "planning": self._compiler.input_requirements(task_profile),
        }

    def model(self, model_id: str) -> dict[str, Any]:
        """A site binding's catalog row, its configuration, its named ``presets`` (each a description and
        the settings it sets) and the configuration schema, with its ``$defs`` references inlined (model
        providers reject ``$ref`` inside tool results)."""
        host = self._catalog.get(model_id)
        row = next(row for row in self._catalog.summaries() if row["id"] == host.id)
        return {
            **row,
            "config": host.binding.config,
            "presets": host.binding.spec.manifest.get("presets") or {},
            "config_schema": inline_refs(plain(host.binding.spec.manifest.get("config_schema", {}))),
            "supports_epochs": bool(host.binding.spec.manifest.get("supports_epochs")),
        }

    def draft_task(self, task: Any) -> dict[str, Any]:
        """Complete and check ``task`` (``PlanCompiler.draft``). The gateway log gets the task as given
        and as completed, with its digest (``task.drafted``, INFO), or why it was refused
        (``task.draft_failed``, ``_logged_refusal``)."""
        with self._logged_refusal("task.draft_failed", task=task):
            draft = self._compiler.draft(task)
        log_event(
            _LOGGER,
            "task.drafted",
            session_id=self._owner,
            digest=draft["digest"],
            task=masked_json(task),
            completed=masked_json(draft["task"]),
        )
        return draft

    def validate_revision(self, plan_id: str, gears: Any) -> dict[str, Any]:
        """Check a gears draft for the plan's next revision; when valid, return the full gears. An
        invalid draft's issues are logged (``revision.invalid``, WARNING)."""
        context = self._gears_context(self._owned_plan(plan_id))
        issues = self._teachers.revision_issues(gears, context)
        if issues:
            log_event(
                _LOGGER,
                "revision.invalid",
                level=logging.WARNING,
                session_id=self._owner,
                plan_id=plan_id,
                issues=masked_json(issues),
            )
            return {"valid": False, "issues": issues}
        return {"valid": True, "issues": [], "gears": self._teachers.compile(gears, context)}

    def status(self, plan_id: str | None = None, lease: str | None = None) -> dict[str, Any]:
        """The owner's plans, or one plan's view. With ``lease`` (an executor id), also take or
        renew that executor's lease on the started plan."""
        if plan_id is None:
            return {"plans": [self._brief(plan) for plan in self._store.plans(self._owner)]}
        plan = self._owned_plan(plan_id)
        if lease is not None and plan.started_at is not None and not plan.status.terminal:
            with self._store.transaction():
                plan = self._leased(plan, lease)
        return self._view(plan)

    def plan_revisions(self, plan_id: str, revision: int | None = None) -> dict[str, Any]:
        """The plan's revisions (number, decision, time) and the full PlanSpec of ``revision``
        (the current one when omitted)."""
        plan = self._owned_plan(plan_id)
        wanted = plan.revision if revision is None else revision
        spec = self._store.revision(plan_id, wanted)
        if spec is None:
            raise NotFoundError(
                "unknown_revision",
                f"Plan {plan_id} has no revision {wanted}",
                {"plan_id": plan_id, "revision": wanted},
            )
        summaries = self._store.revision_summaries(plan_id)
        return {
            "plan_id": plan_id,
            "current_revision": plan.revision,
            "revisions": [{**item, "created_at": _timestamp(item["created_at"])} for item in summaries],
            "spec": spec,
        }

    def queue(self) -> dict[str, Any]:
        """Every owner's plans, for the plan scheduler, oldest first: ``queued`` (waiting to be
        started, with no pending plan command), ``executing`` (started and not ended, with their
        lease), ``commands`` (queued or ended plans with a pending plan command, which no
        execution handles), ``resuming`` (failed plans the scheduler resumes by itself, with their
        ``resume_at`` and whether it has come: ``due``) and ``to_report`` (a start, a stage's end,
        an overdue decision, an end or a handled plan command the user has not been told about; a
        failed plan's end with its ``raw_error``).

        For the queue's wait estimates, each executing plan has ``remaining_seconds`` and each queued
        plan ``expected_seconds``: how much longer it is expected to run, or how long it is expected to
        run once started (``_expected_seconds``); None when that is not known."""
        plans = self._store.plans()
        now = self._ports.clock()
        typical = self._typical_run_seconds(plans)
        with_commands = {command.plan_id for command in self._store.pending_commands()}
        executing = [
            {
                **self._entry(plan),
                "status": plan.status.value,
                "executor_id": plan.executor_id,
                "leased": plan.lease_until is not None and plan.lease_until > now,
                "remaining_seconds": self._expected_seconds(plan, typical, now),
            }
            for plan in plans
            if plan.started_at is not None and not plan.status.terminal
        ]
        return {
            "queued": [
                {**self._entry(plan), "expected_seconds": self._expected_seconds(plan, typical, now)}
                for plan in plans
                if plan.status is LoopStatus.QUEUED and plan.plan_id not in with_commands
            ],
            "executing": executing,
            "commands": [
                {**self._entry(plan), "status": plan.status.value}
                for plan in plans
                if plan.plan_id in with_commands
                and (plan.status is LoopStatus.QUEUED or plan.status.terminal)
            ],
            "resuming": [
                {
                    **self._entry(plan),
                    "resume_at": _timestamp(plan.auto_resume_at),
                    "due": plan.auto_resume_at <= now,
                    "auto_resumes": plan.auto_resumes,
                }
                for plan in plans
                if plan.status is LoopStatus.FAILED
                and plan.auto_resume_at is not None
                and self._store.replaced_by(plan.plan_id) is None
            ],
            "to_report": [
                *(item for plan in plans for item in self._unreported(plan)),
                *(self._handled(command) for command in self._store.unreported_commands()),
            ],
        }

    def post_command(
        self, idempotency_key: str, plan_id: str, command: Any, origin: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """Post the user's command about a plan (``change`` or ``stop``) for the plan supervisor.
        ``origin``: the user's request of the turn that posted it (``request_trace.ORIGIN_SCHEMA``),
        which the request trace of a plan that replaces this one keeps."""
        call = WriteCall(idempotency_key, "post_command", {"plan_id": plan_id, "command": command})
        return self._once(call, lambda: self._post_command(self._owned_plan(plan_id), command, origin))

    def reported(self, plan_id: str, event: str, ref: str | None = None) -> dict[str, Any]:
        """Record that the user was told about ``event`` (``REPORT_EVENTS``). ``ref`` is the
        ``to_report`` item's: the plan command for ``handled``, the gear stage (``<attempt>/<gear>``)
        for ``progress`` and ``decision_overdue``."""
        if event not in REPORT_EVENTS:
            raise ValidationError(
                "invalid_event", f"event must be one of {', '.join(REPORT_EVENTS)}", {"event": event}
            )
        plan = self._owned_plan(plan_id)
        field_name = f"{event}_reported_at"
        if event == "handled":
            record, update = self._plan_command(plan_id, ref), self._store.update_command
            field_name = "reported_at"
        elif event in ("progress", "decision_overdue"):
            record, update = self._stage_ref(plan_id, ref), self._store.update_stage
        else:
            record, update = plan, self._store.update_plan
        if getattr(record, field_name) is None:
            with self._store.transaction():
                update(replace(record, **{field_name: self._ports.clock()}))
        return {"plan_id": plan_id, "event": event, **({"ref": ref} if ref else {})}

    def record_run(self, plan_id: str, run: Any) -> dict[str, Any]:
        """Store an agent's report about the plan, at its current revision. With ``command_id``,
        the report is about that plan command and marks it handled; when handling it replaced
        the plan, the plan's other pending commands move to the new plan."""
        require_schema(AGENT_RUN_SCHEMA, run, "invalid_agent_run", ARGUMENTS_MESSAGE)
        plan = self._owned_plan(plan_id)
        command = self._plan_command(plan_id, run["command_id"]) if "command_id" in run else None
        stored = AgentReport(
            plan_id=plan_id,
            revision=plan.revision,
            agent=run["agent"],
            report=run["report"],
            created_at=self._ports.clock(),
        )
        with self._store.transaction():
            self._store.add_agent_run(stored)
            if command is not None and command.handled_at is None:
                self._store.update_command(
                    replace(command, handled_at=stored.created_at, report=run["report"])
                )
                replaced_by = self._store.replaced_by(plan_id)
                if replaced_by is not None:
                    self._store.move_pending_commands(plan_id, replaced_by)
        return {"plan_id": plan_id, "revision": plan.revision}

    def runs(self, plan_id: str, last: int) -> dict[str, Any]:
        """The plan's last agent reports, oldest first."""
        self._owned_plan(plan_id)
        count = max(1, min(last, MAX_AGENT_RUNS))
        return {
            "plan_id": plan_id,
            "runs": [
                {
                    "revision": run.revision,
                    "agent": run.agent,
                    "report": run.report,
                    "created_at": _timestamp(run.created_at),
                }
                for run in self._store.agent_runs(plan_id, count)
            ],
        }

    def attempt_result(self, plan_id: str, number: int) -> dict[str, Any]:
        self._owned_plan(plan_id)
        attempt = self._attempt(plan_id, number)
        stages = [stage for stage in self._loop_stages(plan_id) if stage.attempt == number]
        return {
            "attempt": number,
            "revision": attempt.revision,
            "reason": attempt.reason,
            "stages": [self._stage_detail(stage) for stage in stages],
        }

    # --- diagnosis: read-only evidence for explaining a failure (Intake, the plan supervisor)

    def diagnose(self, plan_id: str | None = None, attempt: int | None = None) -> dict[str, Any]:
        """The evidence of a failure, to explain it. Reads only what was saved (no worker, Job or source
        is asked); secrets are masked.

        Without ``plan_id``, this conversation's (``_conversation_evidence``): its latest refused calls
        from the gateway log, each with why and the draft its task came from, its waiting proposal and
        its plans.

        With ``plan_id``, one attempt of the plan (default: its latest): the plan's status and reason,
        its latest execution facts in the gateway log (``events``: ``_execution_events``), its refused
        calls (``refusals``: a replan, a revision), the attempt's reason and, per stage, its outcome and
        steps (each failed step's ``error``, ``error_code`` and ``error_details``, whose ``remediation``
        says what fixes it), what its gear sessions saved (``sessions``: state, error, the model files
        they downloaded, their run's failed steps with their latest Jobs: each Job's result, the end of
        its log, its last progress and the compute journal's record) and each session's last gateway
        log lines (``log``)."""
        if plan_id is None:
            if attempt is not None:
                message = "attempt is one attempt of a plan: give its plan_id"
                raise ValidationError("invalid_arguments", message, {"attempt": attempt})
            return self._conversation_evidence()
        plan = self._owned_plan(plan_id)
        found: dict[str, Any] = {
            "plan_id": plan_id,
            "status": plan.status.value,
            "reason": plan.reason,
            "events": self._execution_events(plan_id),
            "refusals": self._refusals(frozenset({plan_id}), conversation=False),
        }
        number = attempt if attempt is not None else len(self._store.attempts(plan_id))
        if number == 0:
            return masked_json({**found, "attempt": None, "stages": []})
        chosen = self._attempt(plan_id, number)
        stages = []
        for stage in self._loop_stages(plan_id):
            if stage.attempt != number:
                continue
            sessions = self._runner.evidence(stage)
            for session in sessions:
                session["log"] = self._log_lines([f"[khai-gear-{session['job_id']}]"], last=GEAR_LOG_LINES)
            stages.append({**self._stage_detail(stage), "sessions": sessions})
        attempt_facts = {"attempt": number, "revision": chosen.revision, "attempt_reason": chosen.reason}
        return masked_json({**found, **attempt_facts, "stages": stages})

    def _conversation_evidence(self) -> dict[str, Any]:
        """``diagnose`` without a plan: this conversation's latest refused calls (``refusals``, from the
        gateway log: a draft, a proposal, an approval, a plan, a replan or a revision, each with why
        and, when its task is one a draft completed, what that draft changed: ``_refusal``), the
        proposal waiting for the user's approval (``proposal``) and its plans (``plans``: each one's
        status, reason and when it was created)."""
        plans = self._store.plans(self._owner)
        proposal = self._store.proposal(self._owner)
        log_dir = self._ports.log_dir
        return masked_json(
            {
                "log_dir": None if log_dir is None else str(log_dir),
                "refusals": self._refusals(frozenset(plan.plan_id for plan in plans), conversation=True),
                "proposal": None
                if proposal is None
                else {"digest": proposal.digest, "proposed_at": _timestamp(proposal.created_at)},
                "plans": [
                    {**self._brief(plan), "reason": plan.reason, "created_at": _timestamp(plan.created_at)}
                    for plan in plans
                ],
            }
        )

    def search_plans(self, sql: str) -> dict[str, Any]:
        """Find past plans: run ``sql``, one SQLite query a model wrote, over the plan index's ``plans``
        table (``plan_index.QUERY_COLUMNS``): one row per plan this gateway has, of every conversation,
        ``this_conversation`` 1 for this owner's. The index is brought up to date first. Returns
        ``plan_index.run_query``'s result; ``invalid_query`` for a query it refuses."""
        with self._plan_index() as index:
            rows = index.rows(config=plan_index.names_config(sql))
        visible = [{**row, "this_conversation": int(row["session_id"] == self._owner)} for row in rows]
        return plan_index.run_query(visible, sql)

    def plan_facts(self, plan_ids: Any) -> dict[str, Any]:
        """The facts of each plan of ``plan_ids`` (``plan_index.plan_facts``), of any conversation, for an
        observation of it: ``{"plans": [{plan_id, found, facts}]}`` in the order given. ``found`` is false,
        with no facts, for a plan this gateway does not have or whose record (``plan.json``) or run record
        (``report.json``) cannot be read."""
        require_schema(PLAN_IDS_SCHEMA, plan_ids, "invalid_arguments", ARGUMENTS_MESSAGE)
        found = []
        for plan_id in plan_ids:
            try:
                plan = self._store.plan(plan_id)
            except NotFoundError:
                found.append({"plan_id": plan_id, "found": False, "facts": None})
                continue
            documents = plan_index.read_documents(self._workspace / plan_id)
            if not (documents.record and documents.report):
                found.append({"plan_id": plan_id, "found": False, "facts": None})
                continue
            facts = plan_index.plan_facts(plan, self._store.stages(plan_id), documents)
            found.append({"plan_id": plan_id, "found": True, "facts": facts})
        return {"plans": found}

    @contextmanager
    def _plan_index(self) -> Iterator[plan_index.PlanIndex]:
        """The plan index, brought up to date with the loop store and the plans' folders."""
        path = self._ports.plan_index
        if path is None:
            raise ValidationError("plan_search_unavailable", "This gateway keeps no plan index")
        index = plan_index.PlanIndex(path)
        try:
            index.sync(self._store, self._workspace, self._ports.clock())
            yield index
        finally:
            index.close()

    def plan_history(self, plan_id: str) -> dict[str, Any]:
        """The plan store's record of the plan: every attempt with its stages and steps (errors, codes,
        details) and every plan command with its handling. A typed read of the plan store: no other
        plan or owner can be reached through it. Secrets are masked."""
        plan = self._owned_plan(plan_id)
        stages = self._loop_stages(plan_id)
        return masked_json(
            {
                "plan_id": plan_id,
                "status": plan.status.value,
                "reason": plan.reason,
                "attempts": [
                    {
                        "attempt": attempt.number,
                        "revision": attempt.revision,
                        "reason": attempt.reason,
                        "stages": [
                            self._stage_detail(stage) for stage in stages if stage.attempt == attempt.number
                        ],
                    }
                    for attempt in self._store.attempts(plan_id)
                ],
                "commands": [
                    {
                        "command_id": command.command_id,
                        "kind": command.kind.value,
                        "text": command.text,
                        "created_at": _timestamp(command.created_at),
                        "handled_at": None if command.handled_at is None else _timestamp(command.handled_at),
                        "report": command.report,
                    }
                    for command in self._store.plan_commands(plan_id)
                ],
            }
        )

    def read_file(self, path: str, start: int = 1) -> dict[str, Any]:
        """Lines of one text file a diagnosis may read, from line ``start`` (1-based): a file in one of
        this owner's plan folders, a gear session record of one of its plans, or a text file of the
        models store (a release's listing, a model's training spec). ``path`` is absolute, as a tool
        result names it; links are followed only within those places. At most ``READ_LINES`` lines and
        ``READ_BYTES`` bytes a call (``next_start``: where the next call continues, None at the end);
        secrets are masked. ``unknown_file`` for any other path, ``binary_file`` for a binary file."""
        target = self._readable(path)
        lines: list[str] = []
        size, scanned, number, next_start = 0, 0, 0, None
        with target.open("rb") as stream:
            if b"\0" in stream.read(TEXT_PROBE_BYTES):
                raise ValidationError("binary_file", f"{path} is not a text file", {"path": path})
            stream.seek(0)
            while raw := stream.readline(READ_LINE_BYTES):
                number += 1
                scanned += len(raw)
                if number < start:
                    if scanned > READ_SCAN_BYTES:
                        break
                    continue
                if len(lines) >= READ_LINES or size >= READ_BYTES:
                    next_start = number
                    break
                line = raw.decode("utf-8", "replace").rstrip("\r\n")
                lines.append(mask_secrets(line))
                size += len(raw)
        return {"path": str(target), "start": start, "lines": lines, "next_start": next_start}

    def search_logs(
        self,
        text: str | None = None,
        plan_id: str | None = None,
        since: str | None = None,
        until: str | None = None,
        last: int | None = None,
    ) -> dict[str, Any]:
        """The gateway log's latest lines about this conversation: lines naming one of its plans
        (``plan_id``: only that one) or the conversation itself, with ``text`` in them (any case) when
        given, logged from ``since`` to ``until`` when given (``YYYY-MM-DD[ HH:MM[:SS]]``, the log's
        own clock); the ``last`` ones (default ``DEFAULT_LOG_LINES``, at most ``MAX_LOG_LINES``), oldest
        first, with the traceback lines that follow them, each cut to ``LOG_LINE_CHARS`` and its secrets
        masked. Only the newest ``LOG_FILES`` logs are read. ``log_dir`` is None when this gateway keeps
        no log folder."""
        if plan_id is not None:
            self._owned_plan(plan_id)
            scope = [plan_id]
        else:
            scope = [plan.plan_id for plan in self._store.plans(self._owner)]
            if self._owner != DEFAULT_OWNER:
                scope.append(self._owner)
        for limit in (since, until):
            if limit is not None and LOG_TIME.fullmatch(limit) is None:
                raise ValidationError(
                    "invalid_arguments",
                    f"{limit!r} is not a log time: use YYYY-MM-DD, YYYY-MM-DD HH:MM or YYYY-MM-DD HH:MM:SS",
                    {"value": limit},
                )
        count = DEFAULT_LOG_LINES if last is None else max(1, min(last, MAX_LOG_LINES))
        log_dir = self._ports.log_dir
        lines = self._log_lines(scope, text=text, since=since, until=until, last=count) if scope else []
        return {"log_dir": None if log_dir is None else str(log_dir), "lines": lines}

    def _readable(self, path: str) -> Path:
        """``path`` resolved, when ``read_file`` may read it (see there); ``unknown_file`` otherwise."""
        unknown = NotFoundError(
            "unknown_file",
            f"No readable file {path}: only files of this conversation's plan folders, its gear session"
            " records, its Jobs' folders and the models store's text files can be read, by their"
            " absolute path",
            {"path": path},
        )
        candidate = Path(path)
        if not candidate.is_absolute():
            raise unknown
        try:
            target = candidate.resolve(strict=True)
        except (OSError, RuntimeError):
            raise unknown from None
        if not target.is_file():
            raise unknown
        owned = [plan.plan_id for plan in self._store.plans(self._owner)]
        if any(target.is_relative_to((self._workspace / plan_id).resolve()) for plan_id in owned):
            return target
        records = self._ports.session_records
        if (
            records is not None
            and target.parent.parent == records.resolve()
            and target.suffix == ".json"
            and any(target.name.startswith(f"{plan_id}.") for plan_id in owned)
        ):
            return target
        jobs = self._ports.job_folders
        if jobs is not None and target.is_relative_to(jobs.resolve()):
            folder = target.relative_to(jobs.resolve()).parts[0]  # a Job's folder: <plan id>.<project>.<key>
            if any(folder.startswith(f"{plan_id}.") for plan_id in owned):
                return target
        stores = self._context.stores
        if stores is not None and target.is_relative_to(stores.models.resolve()):
            return target
        raise unknown

    def _log_lines(
        self,
        tokens: list[str],
        *,
        text: str | None = None,
        since: str | None = None,
        until: str | None = None,
        last: int,
    ) -> list[str]:
        """The ``last`` gateway log lines naming one of ``tokens`` (see ``search_logs``)."""
        wanted = text.lower() if text else None
        # A token is not part of a longer id: plan-2 does not match plan-21.
        naming = re.compile("|".join(f"{re.escape(token)}(?![\\w-])" for token in tokens))
        kept: deque[str] = deque(maxlen=last)
        for log, offset in self._chosen_logs():
            follow = 0  # traceback lines still kept after a kept line
            for line in _log_file_lines(log, offset):
                if LOG_STAMP.match(line) is None:
                    if follow and line.strip():
                        kept.append(mask_secrets(line[:LOG_LINE_CHARS]))
                        follow -= 1
                    continue
                follow = 0
                stamp = line[:19]
                if (since and stamp[: len(since)] < since) or (until and stamp[: len(until)] > until):
                    continue
                if naming.search(line) is None:
                    continue
                if wanted is not None and wanted not in line.lower():
                    continue
                kept.append(mask_secrets(line[:LOG_LINE_CHARS]))
                follow = TRACEBACK_LINES
        return list(kept)

    def _chosen_logs(self) -> list[tuple[Path, int]]:
        """The gateway logs a search reads, oldest first, each with the byte its reading starts at: the
        newest ``LOG_FILES`` logs, together their newest ``LOG_SCAN_BYTES``. None without a log folder."""
        log_dir = self._ports.log_dir
        if log_dir is None or not log_dir.is_dir():
            return []
        logs = sorted(path for path in log_dir.glob("*.log") if path.is_file())[-LOG_FILES:]
        chosen, budget = [], LOG_SCAN_BYTES
        for log in reversed(logs):  # the newest bytes first, within the budget
            if budget <= 0:
                break
            size = log.stat().st_size
            chosen.append((log, max(0, size - budget)))
            budget -= size
        return chosen[::-1]

    def _log_records(self, events: frozenset[str]) -> Iterator[dict[str, Any]]:
        """The gateway log's records of ``events``, oldest first, each parsed (``_log_record``): its
        ``time``, ``level``, ``logger``, ``event`` and ``fields``. Whole lines, not cut."""
        for log, offset in self._chosen_logs():
            for line in _log_file_lines(log, offset):
                if not any(event in line for event in events):
                    continue
                record = _log_record(line)
                if record is not None and record["event"] in events:
                    yield record

    def _execution_events(self, plan_id: str) -> list[dict[str, Any]]:
        """The plan's latest execution facts in the gateway log (``EXECUTION_EVENTS``, at most
        ``EVENTS_SHOWN``, oldest first): every ``plan.*`` line and each warning or error about its gear
        sessions, steps and Jobs, each with its ``time``, ``event`` and fields (long values cut, secrets
        masked: ``loggable``)."""
        kept: deque[dict[str, Any]] = deque(maxlen=EVENTS_SHOWN)
        for record in self._log_records(EXECUTION_EVENTS):
            if record["fields"].get("plan_id") != plan_id:
                continue
            if record["event"].startswith("plan.") or record["level"] in ("WARNING", "ERROR", "CRITICAL"):
                kept.append({"time": record["time"], "event": record["event"], **loggable(record["fields"])})
        return list(kept)

    def _refusals(self, plan_ids: frozenset[str], *, conversation: bool) -> list[dict[str, Any]]:
        """The latest refused calls (``REFUSALS_SHOWN``, oldest first) of ``plan_ids`` and, with
        ``conversation``, of this conversation, from the gateway log: each one's evidence (``_refusal``),
        with the draft of the conversation its task came from."""
        drafts: deque[dict[str, Any]] = deque(maxlen=DRAFTS_KEPT)
        refusals: deque[dict[str, Any]] = deque(maxlen=REFUSALS_SHOWN)
        for record in self._log_records(REFUSAL_EVENTS | {DRAFTED_EVENT}):
            fields = record["fields"]
            if fields.get("plan_id") not in plan_ids and not (
                conversation and fields.get("session_id") == self._owner
            ):
                continue
            if record["event"] == DRAFTED_EVENT:
                drafts.append(record)
            else:
                refusals.append(_refusal(record, drafts))
        return list(refusals)

    def create_plan(
        self,
        idempotency_key: str,
        task: Any,
        expected_digest: str | None = None,
        user_prompts: Sequence[Mapping[str, str]] = (),
    ) -> dict[str, Any]:
        """Complete the task with the defaults and compile it into a plan, queued for the plan
        executor.

        With ``expected_digest``, only the exact task of that draft is compiled. ``user_prompts``:
        the conversation's user prompts, oldest first, whose latest ones the plan's record keeps
        (``_write_plan_record``). A refusal is logged with why and the task (``plan.create_failed``,
        ``_logged_refusal``).
        """
        call = WriteCall(idempotency_key, "create_plan", {"task": task, "digest": expected_digest})
        refused = {"idempotency_key": idempotency_key, "digest": expected_digest, "task": task}
        with self._logged_refusal("plan.create_failed", **refused):
            return self._once(
                call, lambda: self._create_plan(task, expected_digest, user_prompts=user_prompts)
            )

    def propose_plan(
        self,
        idempotency_key: str,
        task: Any,
        expected_digest: str | None = None,
        origin: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Complete and check the task like ``create_plan`` and keep it as this owner's plan
        proposal, replacing the one before. No plan exists until the user approves it
        (``approve_plan``). With ``expected_digest``, only the exact task of that draft is
        proposed. ``origin`` (``request_trace.ORIGIN_SCHEMA``): what the proposal came from, the user's
        request of the turn and the intent Intake handed the CV agent, which the plan's request trace
        keeps. Returns the draft (``task-draft``'s output). A refusal is logged with why and the task
        (``plan.propose_failed``, ``_logged_refusal``)."""
        call = WriteCall(idempotency_key, "propose_plan", {"task": task, "digest": expected_digest})
        refused = {"idempotency_key": idempotency_key, "digest": expected_digest, "task": task}
        with self._logged_refusal("plan.propose_failed", **refused):
            return self._once(call, lambda: self._propose_plan(task, expected_digest, origin))

    def approve_plan(
        self, idempotency_key: str, user_prompts: Sequence[Mapping[str, str]] = ()
    ) -> dict[str, Any]:
        """Create the plan of this owner's proposal, exactly as proposed, queued for the plan
        executor; the proposal is then gone. ``no_proposal`` when there is none. ``user_prompts``
        as for ``create_plan``. A refusal is logged with why (``plan.approve_failed``,
        ``_logged_refusal``)."""
        call = WriteCall(idempotency_key, "approve_plan", {})
        with self._logged_refusal("plan.approve_failed", idempotency_key=idempotency_key):
            return self._once(call, lambda: self._approve_plan(user_prompts))

    def proposal(self) -> dict[str, Any]:
        """This owner's plan proposal waiting for approval (its draft and when it was proposed),
        or ``{"proposal": None}``. A proposal made with another DEFT profile than the gateway's now
        (``/model`` → ``deft vlm``, ``_deft_profile_change``) gets a ``deft_profile_changed`` warning in
        its ``summary.warnings``, naming both: it cannot be approved until it is proposed again."""
        stored = self._store.proposal(self._owner)
        if stored is None:
            return {"proposal": None}
        draft = stored.draft
        change = self._deft_profile_change(draft["summary"])
        if change is not None:
            # Made before /model deft changed: show it as stale, so it is proposed again before approval.
            summary = draft["summary"]
            stale = {"code": DEFT_PROFILE_CHANGED, "message": _deft_change_text(change), "details": change}
            draft = {**draft, "summary": {**summary, "warnings": [*(summary.get("warnings") or ()), stale]}}
        return {"proposal": {**draft, "proposed_at": _timestamp(stored.created_at)}}

    def replan(self, idempotency_key: str, plan_id: str, change: Any, reason: str) -> dict[str, Any]:
        """Replace a plan because the user changed its goal: a new plan, linked to the old one.

        The new plan's task is the old plan's task with ``change`` applied (a partial TaskSpec;
        ``data`` or ``datasets`` replace the datasets as a whole), completed and checked like
        any new task. The old plan is stopped (unless it already ended) and keeps its history;
        the new plan records ``parent_plan_id`` and is queued like any new plan. A plan can be
        replaced once. A refusal is logged with why and the change (``plan.replan_failed``,
        ``_logged_refusal``).
        """
        call = WriteCall(idempotency_key, "replan", {"plan_id": plan_id, "change": change, "reason": reason})
        refused = {"plan_id": plan_id, "idempotency_key": idempotency_key, "change": change}
        with self._logged_refusal("plan.replan_failed", **refused):
            return self._once(call, lambda: self._replan(self._owned_plan(plan_id), change, reason))

    def start(self, idempotency_key: str, plan_id: str, executor: str) -> dict[str, Any]:
        """Start a queued plan for ``executor``: attempt 1's Data Gear, and the executor's lease."""
        call = WriteCall(idempotency_key, "start", {"plan_id": plan_id, "executor": executor})
        return self._once(call, lambda: self._start(self._owned_plan(plan_id), executor))

    def propose(self, idempotency_key: str, plan_id: str, proposal: Any) -> dict[str, Any]:
        """Judge the latest stage and start the next teacher in a new revision. A refusal is logged
        with why (``revision.propose_failed``, ``_logged_refusal``)."""
        call = WriteCall(idempotency_key, "propose", {"plan_id": plan_id, "proposal": proposal})
        refused = {"plan_id": plan_id, "idempotency_key": idempotency_key}
        with self._logged_refusal("revision.propose_failed", **refused):
            return self._once(call, lambda: self._propose(plan_id, proposal))

    def start_model_gear(self, idempotency_key: str, plan_id: str, decision: Any) -> dict[str, Any]:
        """Judge the teacher and run the Model Gear on the latest attempt."""
        call = WriteCall(idempotency_key, "start_model_gear", {"plan_id": plan_id, "decision": decision})
        return self._once(call, lambda: self._start_model_gear(plan_id, decision))

    def finish(self, idempotency_key: str, plan_id: str, decision: Any) -> dict[str, Any]:
        """End the loop with ``candidate_found`` or ``exhausted``, or ``completed`` (a workflow that judges no
        candidate: ``Workflow.profile``). The result's ``delivery`` names the delivered files and gives
        what the plan supervisor's final report quotes (``_deliver``): the KPI's change from the
        baseline and, for a plan that runs one workflow, its outcome."""
        call = WriteCall(idempotency_key, "finish", {"plan_id": plan_id, "decision": decision})
        return self._once(call, lambda: self._finish(plan_id, decision))

    def resume_plan(
        self,
        idempotency_key: str,
        plan_id: str,
        automatic: bool = False,
        runtime_config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Resume a plan that failed because its worker failed the preflight check, once the user fixed
        the worker, because its host killed a step's Job, once the host has the memory, or because the
        VLM endpoint of its gap analysis rate-limited it: the same plan (its revision, the proposal the
        user approved) runs again from where it stopped. Its failed stage runs again, and its step is
        submitted again by the next reconcile: the gear session continues its saved state, checking the
        worker again first, and runs its killed or rate-limited step again as a new attempt. The
        plan's lease is released for the plan executor, and the time it spent failed is not counted
        against its wall-clock budget. ``automatic``: the plan scheduler's resume of a plan waiting
        for it (``queue``'s ``resuming``), counted against ``max_auto_resumes``; a resume by the user
        starts that count again. ``runtime_config``: new values for settings that change only how the
        work runs (the teacher's ``runtime_config``, e.g. fewer data-loader workers after a Job was
        killed for memory), applied to the steps still to run and recorded with the gear session;
        ``not_runtime_config`` names any other setting. ``plan_not_failed`` for a plan that did not
        fail, ``plan_not_resumable`` for one a failed step of its workflow ended (a plan that judges no
        candidate: it needs a new plan), ``plan_replaced``
        for one that was replaced, ``no_automatic_resume`` for an automatic resume of a plan that
        waits for none."""
        arguments = {
            "plan_id": plan_id,
            **({"automatic": True} if automatic else {}),
            **({"runtime_config": dict(runtime_config)} if runtime_config else {}),
        }
        call = WriteCall(idempotency_key, "resume_plan", arguments)
        return self._once(
            call, lambda: self._resume_plan(self._owned_plan(plan_id), automatic, runtime_config or {})
        )

    def stop(self, idempotency_key: str, plan_id: str, reason: str) -> dict[str, Any]:
        """Stop the loop; a running stage is cancelled by the next reconciles."""
        call = WriteCall(idempotency_key, "stop", {"plan_id": plan_id, "reason": reason})
        return self._once(call, lambda: self._stop(self._owned_plan(plan_id), reason))

    def validate_segment(self, plan_id: str, segment: Any) -> dict[str, Any]:
        """Every problem with ``segment`` as the plan's next segment (``problems``: empty when it would
        run), checked against the plan and its attempt's earlier segments; nothing runs."""
        plan = self._owned_plan(plan_id)
        attempt = self._store.attempts(plan_id)[-1]
        return {"plan_id": plan_id, "problems": self._segment_problems(plan, attempt, segment)}

    def run_segment(self, idempotency_key: str, plan_id: str, segment: Any) -> dict[str, Any]:
        """Run ``segment`` as the plan's next segment, in its latest attempt: only while the plan waits for
        its supervisor, and refused with every problem (``segment_refused``) when it would not compile, or
        once the attempt's GPU allowance is used (``budget_exhausted``). It is saved before it is submitted
        (the next reconcile submits it); once it ended, the plan waits for its supervisor again."""
        call = WriteCall(idempotency_key, "run_segment", {"plan_id": plan_id, "segment": segment})
        refused = {"plan_id": plan_id, "idempotency_key": idempotency_key}
        with self._logged_refusal("plan.segment_refused", **refused):
            return self._once(call, lambda: self._run_segment(self._owned_plan(plan_id), segment))

    def segment_status(self, plan_id: str) -> dict[str, Any]:
        """The plan's status and reason, its segments (each one's attempt, status, GPU hours and digest),
        the running one's progress and, when its Model Gear is due, ``model_gear_due``."""
        view = self._view(self._owned_plan(plan_id))
        fields = ("plan_id", "status", "next", "reason", "budget", "segments", "active")
        shown = {key: view.get(key) for key in fields}
        if "model_gear_due" in view:
            shown["model_gear_due"] = view["model_gear_due"]
        return shown

    def step_result(self, plan_id: str, ref: str) -> dict[str, Any]:
        """The result of a completed step of the plan's latest attempt, ``<segment>.<step>``; refused
        (``loop_finished``) once the plan ended and what its segments made was removed (``_end_segments``)."""
        plan = self._owned_plan(plan_id)
        if plan.status.terminal and plan.status is not LoopStatus.FAILED:
            raise ConflictError(
                "loop_finished",
                f"Plan {plan_id} ended ({plan.status.value}): its step results were removed; its segments'"
                " digests remain (workflow-status)",
                {"status": plan.status.value},
            )
        job_id, step = self._step_ref(plan_id, ref)
        return {"plan_id": plan_id, "ref": ref, "result": self._segment_sessions().step_result(job_id, step)}

    def step_logs(self, plan_id: str, ref: str) -> dict[str, Any]:
        """The latest Jobs of a step of the plan's latest attempt, ``<segment>.<step>``: each one's folder,
        error, the end of its operation log and its last progress line."""
        job_id, step = self._step_ref(plan_id, ref)
        return {"plan_id": plan_id, "ref": ref, "jobs": self._segment_sessions().step_logs(job_id, step)}

    def cancel_segment(self, idempotency_key: str, plan_id: str) -> dict[str, Any]:
        """Cancel the plan's running segment: it stops at its next safe point, and the plan then waits for
        its supervisor with the segment's digest (``segment_cancelled``)."""
        call = WriteCall(idempotency_key, "cancel_segment", {"plan_id": plan_id})
        return self._once(call, lambda: self._cancel_segment(self._owned_plan(plan_id)))

    def reconcile(self) -> None:
        """Move every unfinished loop toward its plan: limits, job submission, polling and
        cancellation. A plan created with another DEFT profile is left to actions run with that
        profile (``_runs_here``): its gear sessions save and send its Astra Jobs with the profile of
        the action that submits or drives them."""
        for plan in self._store.active_plans():
            if plan.status is not LoopStatus.QUEUED and self._runs_here(plan):
                self._reconcile(plan)

    def _runs_here(self, plan: Plan) -> bool:
        """Whether this service's DEFT profile (``CvContext.vlm_endpoint``) is the one ``plan``'s record
        names (``resolved.vlm_endpoint``): the same model, base URL and credential reference. A plan
        whose record names none, or that has no readable record, runs with any profile."""
        recorded = self._recorded_profiles.get(plan.plan_id, False)
        if recorded is False:
            try:
                record = json.loads((self._workspace / plan.plan_id / PLAN_FILE).read_bytes())
                recorded = record["resolved"].get("vlm_endpoint")
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                recorded = None
            if not isinstance(recorded, Mapping):
                recorded = None
            self._recorded_profiles[plan.plan_id] = recorded
        if not recorded:
            return True
        current = self._context.vlm_endpoint
        return current is not None and _same_profile(recorded, current)

    @contextmanager
    def _logged_refusal(self, event: str, **fields: Any) -> Iterator[None]:
        """Log a call the block refuses (a ``KhaiError``) as ``event``, at WARNING: why (``_reason``,
        first on the line), then ``fields``, secret-looking text masked (``_masked``); the error is
        raised on."""
        try:
            yield
        except KhaiError as error:
            refused = masked_json({**_reason(error), **fields})
            log_event(_LOGGER, event, level=logging.WARNING, session_id=self._owner, **refused)
            raise

    def _once(self, call: WriteCall, act: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        # The fingerprint format is stored with each response; changing its keys would make
        # retries of earlier calls conflict.
        fingerprint = digest({"tool": call.action, "arguments": call.arguments})
        stored = self._store.stored_response(self._owner, call.idempotency_key)
        if stored is not None:
            if stored.fingerprint != fingerprint:
                raise ConflictError(
                    "idempotency_key_reused",
                    "This idempotency_key was already used for another call",
                    {"idempotency_key": call.idempotency_key, "action": stored.action},
                )
            return stored.response
        with self._store.transaction():
            response = act()
            self._store.add_response(
                self._owner, call.idempotency_key, StoredResponse(call.action, fingerprint, response)
            )
        return response

    def _create_plan(
        self,
        task: Any,
        expected_digest: str | None,
        replan: "Replan | None" = None,
        approved: Proposal | None = None,
        user_prompts: Sequence[Mapping[str, str]] = (),
    ) -> dict[str, Any]:
        """Compile ``task`` into a new queued plan and keep its record and request trace
        (``_write_plan_record``). ``approved``: the proposal the user approved, when the plan is one;
        ``user_prompts``: the conversation's user prompts, whose last is then the request that approved
        it; a ``replan`` comes from the change commands its parent has pending (``_change_commands``).
        The PlanSpec names the user requests the plan came from (``trace``,
        ``request_trace.spec_trace``), and so does the result (``request_trace``, with the trace
        file's path)."""
        now = self._ports.clock()
        plan_id = self._ports.new_plan_id()
        prompts = self._prompts_since_last_plan(plan_id, user_prompts)
        approval = user_prompts[-1] if approved is not None and user_prompts else None
        commands = self._change_commands(replan.parent_plan_id) if replan is not None else []
        trace = request_trace.spec_trace(prompts, TRACE_PATH, approved, approval, commands)
        header = PlanHeader(plan_id=plan_id, compiled_at=_timestamp(now), replan=replan, trace=trace)
        spec = self._compiler.compile(task, expected_digest, header)
        if approved is not None:
            _refuse_changed_checkpoint(approved.draft, spec)
        plan = Plan(
            plan_id=header.plan_id,
            spec=spec,
            status=LoopStatus.QUEUED,
            reason=QUEUED_REASON,
            created_at=now,
            owner=self._owner,
            parent_plan_id=replan.parent_plan_id if replan else None,
        )
        self._store.add_plan(plan)
        trace_file = self._write_plan_record(plan, prompts, approved, approval, commands)
        return {
            "plan_id": plan.plan_id,
            "status": plan.status.value,
            "task": spec["source_task"],
            "defaults_applied": spec["defaults_applied"],
            "request_trace": {**spec["trace"], "file": str(trace_file)},
            **self._execution_facts(plan),
        }

    def _change_commands(self, plan_id: str) -> list[PlanCommand]:
        """The user's change commands the plan has pending, oldest first: what a plan that replaces it
        comes from."""
        pending = self._store.pending_commands(plan_id)
        return [command for command in pending if command.kind is CommandKind.CHANGE]

    def _write_plan_record(
        self,
        plan: Plan,
        prompts: Sequence[Mapping[str, str]],
        approved: Proposal | None = None,
        approval: Mapping[str, str] | None = None,
        commands: Sequence[PlanCommand] = (),
    ) -> Path:
        """The new plan's record, ``<workspace>/<plan>/plan.json`` (``PLAN_FILE``, canonical JSON
        written atomically), the evidence of what it was created to run with: how it came to be
        (``origin``: ``approved`` from a proposal, ``replan`` of another plan, or ``created``), the
        proposal the user approved (``approved``: when it was proposed, its digest and the summary
        shown), the user's prompts that led to it (``user_prompts``: ``prompts``, those since the
        owner's plan before, ``_prompts_since_last_plan``), the PlanSpec (``plan``), what the PlanSpec
        leaves to the site, resolved now (``resolved``: the first teacher's CV methods with their
        complete params and its whole configuration, ``PlanCompiler.resolved``; the gateway's LLM
        endpoint and its gap analysis' VLM endpoint, without their keys; the CV defaults) and its request
        trace (``request_trace``, ``request_trace.build``: the confirmed TaskSpec with the user requests,
        the intent and the TaskSpec as the CV agent wrote it, the request that approved it, the change
        commands a replan came from). The request trace is also written to the plan's delivery folder
        (``TRACE_PATH``), and its path returned. Both are written in the plan's transaction: a plan whose
        record cannot be written is not created. Later revisions are not added to them.

        The gateway log gets the record too (``plan.approved``, or ``plan.created`` for a replan or a
        direct create): the plan as JSON, its strings' secrets masked, without the CV defaults (its
        ``plan.json`` keeps them), with where the record is."""
        if approved is not None:
            origin = "approved"
        else:
            origin = "replan" if plan.parent_plan_id is not None else "created"
        created_at = _timestamp(plan.created_at)
        trace = request_trace.build(
            spec=plan.spec,
            owner=plan.owner,
            created_at=created_at,
            origin=origin,
            prompts=prompts,
            timestamp=_timestamp,
            proposal=approved,
            approval=approval,
            commands=commands,
        )
        record = {
            "schema_version": PLAN_RECORD_VERSION,
            "plan_id": plan.plan_id,
            "owner": plan.owner,
            "created_at": created_at,
            "origin": origin,
            "approved": None
            if approved is None
            else {
                "proposed_at": _timestamp(approved.created_at),
                "digest": approved.digest,
                "summary": approved.draft["summary"],
            },
            "user_prompts": [dict(prompt) for prompt in prompts],
            "plan": plan.spec,
            "resolved": {
                **self._compiler.resolved(plan.spec["gears"]),
                "llm_endpoint": self._ports.context.llm_endpoint,
                "vlm_endpoint": self._ports.context.vlm_endpoint,
                "cv_defaults": self._ports.context.defaults,
            },
            "request_trace": trace,
        }
        path = atomic_json(self._workspace / plan.plan_id / PLAN_FILE, record)
        trace_file = atomic_json(self._workspace / plan.plan_id / TRACE_PATH, trace)
        resolved = {name: value for name, value in record["resolved"].items() if name != "cv_defaults"}
        log_event(
            _LOGGER,
            "plan.approved" if origin == "approved" else "plan.created",
            plan_id=plan.plan_id,
            session_id=plan.owner,
            origin=origin,
            record=str(path),
            request_trace=str(trace_file),
            plan=masked_json({**record, "resolved": resolved}),
        )
        return trace_file

    def _propose_plan(
        self, task: Any, expected_digest: str | None, origin: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        if origin is not None:
            require_schema(request_trace.ORIGIN_SCHEMA, origin, "invalid_arguments", ARGUMENTS_MESSAGE)
        draft = self._compiler.draft(task)
        if expected_digest is not None and draft["digest"] != expected_digest:
            raise ValidationError(
                "unconfirmed_task",
                "The task differs from the draft with that digest",
                {"expected_digest": draft["digest"]},
            )
        proposal = Proposal(task, draft["digest"], draft, self._ports.clock(), origin or None)
        self._store.put_proposal(self._owner, proposal)
        return {**draft, "proposed": True}

    def _prompts_since_last_plan(
        self, plan_id: str, user_prompts: Sequence[Mapping[str, str]]
    ) -> list[dict[str, str]]:
        """The prompts that led to the plan ``plan_id``: those of ``user_prompts`` (the conversation's,
        oldest first) after the latest one an earlier plan of this owner keeps in its record; all of them
        when no earlier record keeps one (the first plan, or plans recorded before prompts were)."""
        earlier = [other for other in self._store.plans(self._owner) if other.plan_id != plan_id]
        kept: set[str] = set()
        for other in reversed(earlier):
            try:
                record = json.loads((self._workspace / other.plan_id / PLAN_FILE).read_bytes())
                kept = {prompt["message_id"] for prompt in record.get("user_prompts") or ()}
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                kept = set()
            if kept:
                break
        start = 1 + max(
            (index for index, prompt in enumerate(user_prompts) if prompt["message_id"] in kept),
            default=-1,
        )
        return [
            {"message_id": str(prompt["message_id"]), "text": str(prompt["text"])}
            for prompt in user_prompts[start:]
        ]

    def _approve_plan(self, user_prompts: Sequence[Mapping[str, str]] = ()) -> dict[str, Any]:
        stored = self._store.proposal(self._owner)
        if stored is None:
            raise NotFoundError("no_proposal", "There is no plan proposal to approve", {})
        change = self._deft_profile_change(stored.draft["summary"])
        if change is not None:
            raise ConflictError(DEFT_PROFILE_CHANGED, _deft_change_text(change), change)
        created = self._create_plan(
            _with_proposed_gpu(stored), stored.digest, approved=stored, user_prompts=user_prompts
        )
        self._store.delete_proposal(self._owner)
        return created

    def _deft_profile_change(self, summary: Mapping[str, Any]) -> dict[str, Any] | None:
        """The DEFT VLM a proposal was made with (``summary.deft_model``, ``summary.deft_base_url``) and the
        gateway's now (``CvContext.vlm_endpoint``: ``/model`` → ``deft vlm``), ``{"proposed", "current"}``
        each ``{model, base_url}``, when they differ (a trailing slash of the URL does not count); else
        None."""
        current = self._ports.context.vlm_endpoint or {}
        proposed = {"model": summary.get("deft_model"), "base_url": summary.get("deft_base_url")}
        now = {"model": current.get("model"), "base_url": current.get("base_url")}
        if proposed["model"] == now["model"] and (
            str(proposed["base_url"] or "").rstrip("/") == str(now["base_url"] or "").rstrip("/")
        ):
            return None
        return {"proposed": proposed, "current": now}

    def _start(self, plan: Plan, executor: str) -> dict[str, Any]:
        if plan.status is not LoopStatus.QUEUED:
            raise ConflictError(
                "plan_not_queued",
                f"Plan {plan.plan_id} is {plan.status.value}, not queued",
                {"status": plan.status.value},
            )
        now = self._ports.clock()
        plan = replace(
            plan,
            status=LoopStatus.RUNNING,
            reason="attempt 1 started",
            started_at=now,
            executor_id=executor,
            lease_until=now + LEASE_SECONDS,
        )
        self._store.update_plan(plan)
        self._start_attempt(plan, "initial teacher from the task")
        if self._ports.segments is not None:
            plan = replace(plan, status=LoopStatus.AWAITING_DECISION, reason=FIRST_SEGMENT.format(attempt=1))
            self._store.update_plan(plan)
        return {"plan_id": plan.plan_id, "status": plan.status.value, "attempt": 1}

    def _leased(self, plan: Plan, executor: str) -> Plan:
        """The plan with ``executor``'s lease taken or renewed; refused while another holds it."""
        now = self._ports.clock()
        held = plan.lease_until is not None and plan.lease_until > now
        if held and plan.executor_id != executor:
            raise ConflictError(
                "plan_leased",
                f"Plan {plan.plan_id} is driven by another plan executor",
                {"executor_id": plan.executor_id},
            )
        plan = replace(plan, executor_id=executor, lease_until=now + LEASE_SECONDS)
        self._store.update_plan(plan)
        return plan

    def _post_command(
        self, plan: Plan, command: Any, origin: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        require_schema(COMMAND_SCHEMA, command, "invalid_command", ARGUMENTS_MESSAGE)
        if origin is not None:
            require_schema(request_trace.ORIGIN_SCHEMA, origin, "invalid_arguments", ARGUMENTS_MESSAGE)
        replaced_by = self._store.replaced_by(plan.plan_id)
        if replaced_by is not None:
            raise ConflictError(
                "plan_replaced",
                f"Plan {plan.plan_id} was replaced by {replaced_by}; post the command there",
                {"replaced_by": replaced_by},
            )
        kind = CommandKind(command["kind"])
        if kind is CommandKind.STOP and plan.status.terminal and not _waits_to_resume(plan):
            raise ConflictError(
                "loop_finished",
                f"The loop already ended: {plan.status.value}",
                {"status": plan.status.value},
            )
        stored = PlanCommand(
            command_id=f"command-{uuid.uuid4().hex[:12]}",
            plan_id=plan.plan_id,
            kind=kind,
            text=command["text"],
            created_at=self._ports.clock(),
            origin=origin or None,
        )
        self._store.add_command(stored)
        return {
            "command_id": stored.command_id,
            "plan_id": plan.plan_id,
            "kind": kind.value,
            "status": "pending",
        }

    def _plan_command(self, plan_id: str, command_id: str | None) -> PlanCommand:
        command = self._store.command(command_id) if command_id else None
        if command is None or command.plan_id != plan_id:
            raise NotFoundError(
                "unknown_command",
                f"Plan {plan_id} has no plan command {command_id}",
                {"plan_id": plan_id, "command_id": command_id},
            )
        return command

    def _handled(self, command: PlanCommand) -> dict[str, Any]:
        plan = self._store.plan(command.plan_id)
        return self._report(
            plan, "handled", command.command_id, kind=command.kind.value, report=command.report
        )

    def _execution_facts(self, plan: Plan) -> dict[str, Any]:
        """Carry the saved approval conditions; old records never gain an invented enforcement claim."""
        constraints = plan.spec.get("execution_constraints") or {}
        return {
            "execution_constraints": constraints,
            "execution_disclosure": execution_disclosure(constraints),
        }

    def _typical_run_seconds(self, plans: Sequence[Plan]) -> float | None:
        """The median run time of the ``TYPICAL_PLAN_SAMPLE`` plans created last that ran to their end (a
        candidate found, exhausted or completed: not failed or stopped), from their start to the end of
        their last stage; None before any did."""
        durations = []
        for plan in sorted(plans, key=lambda plan: plan.created_at, reverse=True):
            if plan.status not in _RAN_TO_END or plan.started_at is None:
                continue
            if plan.plan_id not in self._run_seconds:
                ends = [stage.ended_at for stage in self._store.stages(plan.plan_id) if stage.ended_at]
                if not ends:
                    continue
                self._run_seconds[plan.plan_id] = max(0.0, max(ends) - plan.started_at)
            durations.append(self._run_seconds[plan.plan_id])
            if len(durations) == TYPICAL_PLAN_SAMPLE:
                break
        return statistics.median(durations) if durations else None

    @staticmethod
    def _expected_seconds(plan: Plan, typical: float | None, now: float) -> float | None:
        """How long ``plan`` is expected to run from ``now``: a queued plan the typical run time
        (``typical``) and an executing one what is left of it, either way never past the maximum runtime
        the user gave it (``budget.wall_clock_s``; a default one, ``_default_runtime``, bounds the plan
        but says nothing of how long it runs). None when neither is known, or when an executing plan
        without such a limit has already run longer than the typical time."""
        bounds = []
        limited = not _default_runtime(plan)
        if plan.started_at is None:
            limit = plan.spec["budget"].get("wall_clock_s") if limited else None
            bounds += [value for value in (limit, typical) if value is not None]
        else:
            if plan.deadline is not None and limited:
                bounds.append(max(0.0, plan.deadline - now))
            if typical is not None and now - plan.started_at < typical:
                bounds.append(typical - (now - plan.started_at))
        return min(bounds) if bounds else None

    def _entry(self, plan: Plan) -> dict[str, Any]:
        return {
            "plan_id": plan.plan_id,
            "owner": plan.owner,
            "revision": plan.revision,
            **self._execution_facts(plan),
        }

    def _report(
        self, plan: Plan, event: str, ref: str | None = None, text: str | None = None, **fields: Any
    ) -> dict[str, Any]:
        """A ``to_report`` item: whose plan, the event, its ``ref`` (what ``reported`` names) and the
        ``text`` the user is told (``REPORT_TEXTS[text or event]``, filled from ``fields``; a plan's plain
        ``ended`` text, for a request that gave a benchmark, with its test set: ``TEST_SET_TEXT``, and for
        a plan that delivered a model file, with its size: ``MODEL_SIZE_TEXT``)."""
        plain = text is None
        text = REPORT_TEXTS[text or event].format(plan_id=plan.plan_id, status=plan.status.value, **fields)
        if event == "submitted":
            text += "\n\n" + self._execution_facts(plan)["execution_disclosure"]
        if event == "ended" and plain and "benchmark" in self._record_data(plan):
            text += "\n\n" + TEST_SET_TEXT.format(test_set=self._test_set(plan))
        if event == "ended" and plain:
            card = _delivered_json(self._workspace / plan.plan_id / DELIVERY_DIR, MODEL_CARD) or {}
            if card.get("file") and isinstance(card.get("size_bytes"), int) and card.get("size"):
                text += "\n\n" + MODEL_SIZE_TEXT.format(
                    file=card["file"], size=card["size"], size_bytes=card["size_bytes"]
                )
        return {
            **self._entry(plan),
            "event": event,
            "status": plan.status.value,
            "text": text,
            **({"ref": ref} if ref else {}),
        }

    def _unreported(self, plan: Plan) -> list[dict[str, Any]]:
        """What the user has not been told about the plan yet: its start, its stages' ends and an
        overdue decision while it runs, then its end. A plan that never started, or that was
        replaced, is not reported (the user asked for that); an ended plan's report covers its
        stages. A failed plan's end carries the raw error (``raw_error``: its worker's preflight
        report), which the user sees as it is."""
        if plan.started_at is None:
            return []
        items = []
        if plan.submitted_reported_at is None:
            items.append(self._report(plan, "submitted"))
        if not plan.status.terminal:
            items.extend(self._unreported_stages(plan))
        elif plan.ended_reported_at is None and self._store.replaced_by(plan.plan_id) is None:
            if plan.status is LoopStatus.FAILED:
                items.append({**self._failed_report(plan), "raw_error": plan.reason})
                return items
            runs = self._store.agent_runs(plan.plan_id, 1)
            report = (runs[0].report if runs else None) or plan.reason or "no report"
            items.append(self._report(plan, "ended", report=report))
        return items

    def _step_failed(self, plan: Plan) -> bool:
        """Whether ``plan`` failed because a step of its workflow failed (a plan that judges no
        candidate, ``_end_stage``), not its worker, its host or a rate limit: it does not resume. A plan
        that judges candidates never fails on a step, so it is never one."""
        if plan.status is not LoopStatus.FAILED or not self._judges_nothing(plan):
            return False
        stages = self._loop_stages(plan.plan_id)
        if not stages:
            return False
        steps = self._store.steps(stages[-1])
        return all(
            found(steps) is None
            for found in (_preflight_failure, _killed_failure, _rate_limited_failure, _worker_stopped_failure)
        )

    def _failed_report(self, plan: Plan) -> dict[str, Any]:
        """The ``ended`` item of a failed plan: its worker failed the preflight check (``failed``),
        a step of its workflow failed (``step_failed``), its host killed a step's Job (``killed``),
        its worker stopped its Jobs (``worker_stopped``) or its gap analysis was rate-limited
        (``rate_limited``), and it resumes by itself or no more (``..._final``). A plan run in
        segments failed with its last segment's error code."""
        stages = self._loop_stages(plan.plan_id)
        steps = self._store.steps(stages[-1]) if stages else []
        segments = self._store.segments(plan.plan_id)  # a plan run in segments: its last one failed it
        code = segments[-1].error_code if segments else None
        most = self._ports.max_auto_resumes
        if _killed_failure(steps) is not None or code == JOB_KILLED:
            return self._report(plan, "ended", text="killed")
        if self._step_failed(plan):
            return self._report(plan, "ended", text="step_failed")
        if _worker_stopped_failure(steps) is not None or code == WORKER_STOPPED:
            text = "worker_stopped"
        elif _rate_limited_failure(steps) is not None or code == RATE_LIMITED:
            text = "rate_limited"
        else:
            return self._report(plan, "ended", text="failed")
        if plan.auto_resume_at is None:
            return self._report(plan, "ended", text=f"{text}_final", most=most)
        resume_at = _timestamp(plan.auto_resume_at)
        number = plan.auto_resumes + 1
        return self._report(plan, "ended", text=text, resume_at=resume_at, number=number, most=most)

    def _unreported_stages(self, plan: Plan) -> list[dict[str, Any]]:
        """The running plan's ended stages the user was not told about (``progress``), and its
        decision when it is overdue (``decision_overdue``)."""
        stages = self._loop_stages(plan.plan_id)
        ended = [
            stage for stage in stages if stage.ended_at is not None and stage.progress_reported_at is None
        ]
        items = []
        if ended:
            attempts = self._store.attempts(plan.plan_id)
            items = [
                self._report(
                    plan,
                    "progress",
                    stage.ref,
                    summary=_progress_summary(stage, attempts[stage.attempt - 1].model_id),
                )
                for stage in ended
            ]
        latest = stages[-1] if stages else None
        if (
            plan.status is LoopStatus.AWAITING_DECISION
            and latest is not None
            and latest.ended_at is not None
            and latest.decision_overdue_reported_at is None
        ):
            waited = self._ports.clock() - latest.ended_at
            if waited >= self._ports.decision_overdue_seconds:
                summary = _overdue_summary(plan, latest, waited)
                items.append(self._report(plan, "decision_overdue", latest.ref, summary=summary))
        return items

    def _stage_ref(self, plan_id: str, ref: str | None) -> Stage:
        """The plan's stage named ``<attempt>/<gear>``."""
        attempt, _, gear = (ref or "").partition("/")
        try:
            return self._stage(plan_id, int(attempt), Gear(gear))
        except ValueError:
            raise ValidationError(
                "invalid_stage", "stage must be <attempt>/<gear>, e.g. 1/data", {"stage": ref}
            ) from None

    def _replan(self, old: Plan, change: Any, reason: str) -> dict[str, Any]:
        require_schema(CHANGE_SCHEMA, change, "invalid_change", ARGUMENTS_MESSAGE)
        replaced_by = self._store.replaced_by(old.plan_id)
        if replaced_by is not None:
            raise ConflictError(
                "plan_replaced",
                f"Plan {old.plan_id} was already replaced by {replaced_by}",
                {"replaced_by": replaced_by},
            )
        task = dict(old.spec["source_task"])
        budget = change.get("budget")
        if _default_runtime(old) and not (isinstance(budget, Mapping) and "wall_clock_s" in budget):
            # a default maximum runtime stays a default: the new plan gets the one configured now
            task["budget"] = {key: value for key, value in task["budget"].items() if key != "wall_clock_s"}
        if "workflow" in change:
            task.pop(workflow_id(task))  # the old workflow's settings go with it
        for block in REPLACED_BLOCKS:
            if block in change:
                task.pop(block, None)
        if DATA_ROOT_FIELD in change:
            task.pop("data")  # new data replaces every dataset
        created = self._create_plan(merged(task, change), None, Replan(old.plan_id, reason))
        parent_status = old.status
        if not old.status.terminal or _waits_to_resume(old):
            stopped = self._stop(old, f"replanned as {created['plan_id']}: {reason}")
            parent_status = LoopStatus(stopped["status"])
        elif old.status is LoopStatus.FAILED and self._ports.segments is not None:
            self._end_segments(old.plan_id)  # a replaced plan never resumes: what it made goes
        return {**created, "parent_plan_id": old.plan_id, "parent_status": parent_status.value}

    def _allowed(self, plan: Plan, action: str, kind: str | None = None) -> None:
        """Refuse (``action_not_allowed``) an action, or a finish kind, that the plan's workflow profile
        does not allow (``Workflow.profile``): a workflow that does not mine has no next teacher and no
        Model Gear, and one that keeps no better checkpoint ends ``completed``."""
        task = plan.spec["source_task"]
        profile = self._profile(plan)
        if action not in profile.actions or (kind is not None and kind not in profile.ends_as):
            raise ValidationError(
                "action_not_allowed",
                f"Workflow {workflow_id(task)} does not allow {action} {kind or ''}".strip(),
                {"actions": list(profile.actions), "ends_as": list(profile.ends_as)},
            )

    def _profile(self, plan: Plan) -> PlanProfile:
        """The plan profile of the plan's workflow (``Workflow.profile``)."""
        return self._workflow(plan).profile()

    def _workflow(self, plan: Plan) -> Workflow:
        """The plan's workflow: its request's predefined id or composed config."""
        return resolve_workflow(plan.spec["source_task"]["workflow"], self._context.workflows)

    def _workflow_view(self, plan: Plan) -> dict[str, Any]:
        """What the plan's workflow runs, for its supervisor to write as segments: its id, the kinds of its
        baseline, round and final steps in order, its round limit and the kinds a ``finish`` may give."""
        workflow = self._workflow(plan)
        task = plan.spec["source_task"]
        return {
            "id": workflow.id,
            "baseline": [step["step"] for step in workflow.baseline],
            "round": [step["step"] for step in workflow.round],
            "final": [step["step"] for step in workflow.final],
            "rounds": workflow.rounds(task.get(workflow_id(task), {})),
            "ends_as": list(workflow.profile().ends_as),
        }

    def _judges_nothing(self, plan: Plan) -> bool:
        """Whether the plan's workflow judges no candidate: it ends ``completed`` once its steps ran."""
        return LoopStatus.COMPLETED.value in self._profile(plan).ends_as

    def _propose(self, plan_id: str, proposal: Any) -> dict[str, Any]:
        require_schema(PROPOSAL_SCHEMA, proposal, "invalid_proposal", ARGUMENTS_MESSAGE)
        plan = self._awaiting_decision(plan_id)
        self._allowed(plan, "propose")
        self._refuse_past_deadline(plan)
        self._refuse_while_model_gear_due(plan, "the next teacher")
        self._record_judgment(plan, proposal["judgment"])
        number = len(self._store.attempts(plan_id)) + 1
        if number > plan.max_teachers:
            raise BudgetExceeded(
                "max_teachers_reached",
                f"All {plan.max_teachers} teachers are used; finish the loop",
                {"max_teachers": plan.max_teachers},
            )
        context = self._gears_context(plan)
        self._teachers.check(proposal["gears"], context)
        decision = {"action": "propose", "attempt": number, **_decision_fields(proposal)}
        plan = self._revise(plan, decision, self._teachers.compile(proposal["gears"], context))
        self._start_attempt(plan, proposal["reason"])
        if self._ports.segments is not None:
            reason = FIRST_SEGMENT.format(attempt=number)
            self._store.update_plan(replace(plan, status=LoopStatus.AWAITING_DECISION, reason=reason))
            status = LoopStatus.AWAITING_DECISION.value
            return {"plan_id": plan_id, "status": status, "attempt": number, "revision": plan.revision}
        return self._resume(plan, number, Gear.DATA, f"attempt {number} started")

    def _start_model_gear(self, plan_id: str, decision: Any) -> dict[str, Any]:
        require_schema(MODEL_GEAR_SCHEMA, decision, "invalid_decision", ARGUMENTS_MESSAGE)
        plan = self._awaiting_decision(plan_id)
        self._allowed(plan, "model-gear")
        self._refuse_past_deadline(plan)
        # A plan run in segments has its attempt's Data Gear stage once a segment kept a checkpoint
        # (``_attempt_result``): the Model Gear starts from that kept checkpoint.
        stages = self._loop_stages(plan_id)
        current = len(self._store.attempts(plan_id))
        latest = stages[-1] if stages else None
        if (
            latest is None
            or latest.attempt != current
            or latest.gear is not Gear.DATA
            or latest.status is not StageStatus.SUCCEEDED
        ):
            raise ConflictError(
                "model_gear_not_ready",
                "The Model Gear needs the latest attempt's Data Gear stage to have succeeded (a plan run in"
                " segments: a segment of the attempt kept a checkpoint)",
                {
                    "attempt": current,
                    "stage": None if latest is None or latest.attempt != current else latest.gear.value,
                },
            )
        judged = self._record_judgment(plan, decision["judgment"])["targets"]
        performance_met = all(judged[name]["met"] for name in PERFORMANCE if name in judged)
        if not judged[ACCURACY]["met"] or performance_met:
            raise ValidationError(
                "model_gear_not_needed",
                "The Model Gear runs only when the teacher meets the "
                "accuracy KPI but misses a performance target",
                {"judgment": judged},
            )
        attempt = self._attempt(plan_id, latest.attempt)
        if self._attempt_gpu_spent(attempt):
            raise BudgetExceeded(
                "attempt_gpu_budget_exhausted",
                "This attempt's teacher has no GPU hours left",
                {"attempt": attempt.number},
            )
        self._add_stage(
            Stage(plan_id=plan_id, attempt=attempt.number, gear=Gear.MODEL, status=StageStatus.RUNNING)
        )
        model_gear = {"action": "model-gear", "attempt": attempt.number, **_decision_fields(decision)}
        plan = self._revise(plan, model_gear)
        reason = f"attempt {attempt.number} Model Gear started"
        return self._resume(plan, attempt.number, Gear.MODEL, reason)

    def _revise(
        self, plan: Plan, decision: Mapping[str, Any], gears: Mapping[str, Any] | None = None
    ) -> Plan:
        """Store revision n+1 of the plan: the decision and, when there is one, the next teacher's
        gears."""
        now = self._ports.clock()
        spec = {
            **plan.spec,
            "revision": plan.revision + 1,
            "decision": dict(decision),
            "revised_at": _timestamp(now),
        }
        if gears is not None:
            spec["gears"] = dict(gears)
        require_schema(REVISION_SCHEMA, spec, INVALID_PLAN_SPEC, INVALID_PLAN_SPEC_MESSAGE)
        self._store.add_revision(plan.plan_id, spec, now)
        return replace(plan, spec=spec)

    def _resume(self, plan: Plan, attempt: int, gear: Gear, reason: str) -> dict[str, Any]:
        """Set the plan running again after a decision started ``gear`` on ``attempt``."""
        self._store.update_plan(replace(plan, status=LoopStatus.RUNNING, reason=reason))
        return {
            "plan_id": plan.plan_id,
            "status": LoopStatus.RUNNING.value,
            "attempt": attempt,
            "stage": gear.value,
            "revision": plan.revision,
        }

    def _finish(self, plan_id: str, decision: Any) -> dict[str, Any]:
        require_schema(DECISION_SCHEMA, decision, "invalid_decision", ARGUMENTS_MESSAGE)
        plan = self._awaiting_decision(plan_id)
        decision = self._ended_as(plan, decision)
        self._allowed(plan, "finish", decision["kind"])
        if decision["kind"] == LoopStatus.EXHAUSTED.value:
            self._refuse_while_model_gear_due(plan, "finishing exhausted")
        self._record_judgment(plan, decision["judgment"])
        status = LoopStatus(decision["kind"])
        outcome = {"action": "finish", "kind": status.value, **_decision_fields(decision)}
        if status is LoopStatus.CANDIDATE_FOUND:
            outcome["candidate"] = self._candidate(plan_id, decision["candidate"])
        plan = self._revise(plan, outcome)
        scoring = self._unscored_reason(plan) is None
        if scoring:  # the final checkpoint is chosen: the plan runs on while it is scored once, then ends
            status = LoopStatus.RUNNING
            self._start_scoring(plan)
        self._store.update_plan(replace(plan, status=status, reason=decision["reason"]))
        response = {"plan_id": plan_id, "status": status.value, "revision": plan.revision, "scoring": scoring}
        if "kind_asked" in decision:
            response["kind_asked"] = decision["kind_asked"]
        if "candidate" in outcome:
            response["candidate"] = outcome["candidate"]
        delivered = outcome.get("candidate") or self._best_data_gear(plan_id)
        response["delivery"] = self._deliver(plan, delivered, decision)
        if self._ports.segments is not None:  # once delivered, what the plan made is cleaned
            self._end_segments(plan_id)
        return response

    def _ended_as(self, plan: Plan, decision: Mapping[str, Any]) -> Mapping[str, Any]:
        """A workflow that judges no candidate ends only ``completed`` (``Workflow.profile``): its
        ``exhausted`` finish (nothing more to do, e.g. after a failed step its supervisor cannot fix) ends
        it ``completed``, so a plan never waits on a finish its workflow refuses; its record still reports
        the failed step (``stop_case`` ``step_failed``). The decision keeps the kind it asked for
        (``kind_asked``)."""
        ends_as = self._profile(plan).ends_as
        if decision["kind"] == LoopStatus.EXHAUSTED.value and LoopStatus.EXHAUSTED.value not in ends_as:
            if LoopStatus.COMPLETED.value in ends_as:
                return {**decision, "kind": LoopStatus.COMPLETED.value, "kind_asked": decision["kind"]}
        return decision

    def _best_data_gear(self, plan_id: str) -> dict[str, Any] | None:
        """Without a candidate, the best checkpoint the plan has: the latest succeeded Data Gear
        stage's (its run's best, which may be the starting checkpoint; a training-only run's trained
        one), or the latest one a budget cancelled after its run measured a checkpoint (the best of
        the steps it completed: the kept round's, else the starting one), named after the teacher.
        """
        for stage in reversed(self._store.stages(plan_id)):
            kept = ((stage.outcome or {}).get("artifacts") or {}).get("checkpoint")
            stopped = stage.status is StageStatus.CANCELLED and kept is not None
            if stage.gear is Gear.DATA and (stage.status is StageStatus.SUCCEEDED or stopped):
                return {
                    "attempt": stage.attempt,
                    "stage": stage.gear.value,
                    "deploy_model": self._attempt(plan_id, stage.attempt).model_id,
                    "checkpoint": stage.outcome["artifacts"].get("checkpoint"),
                }
        return None

    def _deliver(
        self, plan: Plan, candidate: Mapping[str, Any] | None, decision: Mapping[str, Any]
    ) -> dict[str, Any]:
        """The plan's delivery folder (``<workspace>/<plan>/delivery``), written whatever the plan's
        finish: the deployable model (the candidate's, else the best Data Gear checkpoint; when it is
        a local file and the workflow delivers a checkpoint: a gap analysis alone delivers no model),
        its model card (``model_card.json``: the task, the deployed model, where it came from, every
        target with its judged value and ``met``, the KPI's change from the baseline (``kpi_change``,
        ``run_record.kpi_change``), the file's sha256 and its size: ``size_bytes`` and ``size`` in MB,
        ``run_record.model_size``),
        the plan's run record (``report.json``, final) and ``report.md`` printed from it (``run_record``),
        and for a plan whose last gap analysis wrote a root-cause ledger, the ledger
        (``root_cause_ledger.json``) and its report (``root_cause_report_round_<nn>.md``,
        ``root_cause_report``; none, and the plan still delivers, for a ledger of another schema or one
        that does not read as its own).
        Returns where they are, with the delivered model's size (``model_size``: ``bytes`` and ``text``;
        None without a model file), the card's ``kpi_change`` and the record's ``outcome`` (None for the
        DEFT loop), and for a plan that ran DEFT rounds their table (``rounds``, ``run_record.rounds``: what
        each round mined or generated, its training set and its tuning-set scores after training), for the
        plan supervisor to report.
        """
        directory = self._workspace / plan.plan_id / DELIVERY_DIR
        directory.mkdir(parents=True, exist_ok=True)
        candidate = candidate or {}
        delivers_model = CHECKPOINT in self._profile(plan).delivers
        source = _local_file(candidate.get("checkpoint")) if delivers_model else None
        delivered = None
        if source is not None:
            delivered = directory / f"{candidate['deploy_model']}{source.suffix or MODEL_SUFFIX}"
            shutil.copyfile(source, delivered)
        files = _deliver_files(directory, self._made(plan.plan_id, candidate)) if candidate else {}
        ledger = _delivered_json(directory, files.get(ROOT_CAUSE_LEDGER))
        if ledger is not None and ledger.get("schema_version") == root_cause_report.SCHEMA_VERSION:
            try:
                files[ROOT_CAUSE_REPORT] = root_cause_report.write(ledger, directory).name
            except (KeyError, TypeError, ValueError) as error:  # a ledger that does not read as its schema
                log_event(_LOGGER, "plan.root_cause_report_skipped", plan_id=plan.plan_id, error=repr(error))
        task = plan.spec["source_task"]
        targets = self._view(plan)["targets"]
        judged = self._judged(plan.plan_id, candidate, decision["judgment"])
        size = delivered.stat().st_size if delivered else None
        card = {
            "plan_id": plan.plan_id,
            "revision": plan.revision,
            "task": task["task"],
            "workflow": workflow_id(task),
            "deployment": task.get("deployment"),
            "model": candidate.get("deploy_model"),
            "from": {"attempt": candidate["attempt"], "stage": candidate["stage"]} if candidate else None,
            "teacher": (self._attempt(plan.plan_id, candidate["attempt"]).model_id if candidate else None),
            "targets": {name: _card_target(target, judged.get(name, {})) for name, target in targets.items()},
            "file": delivered.name if delivered else None,
            "sha256": _sha256(delivered) if delivered else None,
            "size_bytes": size,
            "size": run_record.model_size(size) if size is not None else None,
            "source": candidate.get("checkpoint"),
            **({"files": files} if files else {}),
            **({"mined": mined} if (mined := _mined_summary(directory, files)) else {}),
        }
        record = self._write_record(self._store.plan(plan.plan_id), card)
        card["kpi_change"] = run_record.kpi_change(record)
        card["test"] = {"test_set": record["header"]["test_set"], "score": record["final"]["test"]}
        (directory / MODEL_CARD).write_text(json.dumps(card, indent=2))
        delivery = {
            "directory": str(directory),
            "model": str(delivered) if delivered else None,
            "model_size": {"bytes": size, "text": card["size"]} if size is not None else None,
            "model_card": str(directory / MODEL_CARD),
            "report": str(directory / run_record.REPORT_FILE),
            "record": str(directory / run_record.RECORD_FILE),
            "kpi_change": card["kpi_change"],
            "outcome": record["outcome"],
        }
        table = run_record.rounds(record)
        if table:
            delivery["rounds"] = table
        return delivery

    def _made(self, plan_id: str, candidate: Mapping[str, Any]) -> dict[str, Any]:
        """What the delivered stage made besides its model (``DataGearResult.artifacts``: its training's
        files, its gap report, what a mining-only plan mined)."""
        if Gear(candidate["stage"]) is not Gear.DATA:
            return {}
        stage = self._stage(plan_id, candidate["attempt"], Gear.DATA)
        made = (stage.outcome or {}).get("artifacts") or {}
        return {name: location for name, location in made.items() if name != "checkpoint"}

    def _write_record(self, plan: Plan, card: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """The plan's run record and its report into the delivery folder: ``final`` with the delivered
        model ``card`` or once a failed workflow step ended the plan (``_step_failed``), else ``running``
        (written each time a gear stage ends or its run finishes a step, and while the plan's benchmark scores
        its delivered model). Returns the record."""
        directory = self._workspace / plan.plan_id / DELIVERY_DIR
        directory.mkdir(parents=True, exist_ok=True)
        final = (card is not None and not self._scoring(plan.plan_id)) or self._step_failed(plan)
        state = run_record.FINAL if final else run_record.RUNNING
        record = run_record.build(self._record_inputs(plan, card), state)
        (directory / run_record.RECORD_FILE).write_text(json.dumps(record, indent=2))
        (directory / run_record.REPORT_FILE).write_text(run_record.render(record))
        return record

    def _record_inputs(self, plan: Plan, card: Mapping[str, Any] | None) -> dict[str, Any]:
        """What ``run_record.build`` reads, from the store: the KPI (judged by the delivered stage, else
        by the latest judged stage), the budget, every attempt's Data Gear rounds, the model card, and
        for a plan that runs one workflow rather than the DEFT loop (its plan supervisor may only
        finish it) its ``outcome``: the workflow, what its stage measured and the gap report it
        delivered, and its benchmark scoring (``test``, ``_benchmark_test``)."""
        stages = self._loop_stages(plan.plan_id)
        attempts = self._store.attempts(plan.plan_id)
        workflow = self._workflow(plan)
        profile = workflow.profile()
        data = self._record_data(plan)
        kpi = targets(plan.spec["gears"])[ACCURACY]
        judged = (card or {}).get("targets", {}).get(ACCURACY)
        if judged is None:
            latest = next((st.judgment for st in reversed(stages) if st.judgment), None) or {}
            judged = latest.get("targets", {}).get(ACCURACY, {})
        return {
            "plan_id": plan.plan_id,
            "status": plan.status.value,
            "resumable": self._resumable(plan),
            "reason": plan.reason,
            "generated_at": _timestamp(self._ports.clock()),
            "data": data,
            "kpi": {
                **kpi,
                "value": judged.get("value"),
                "met": bool(judged.get("met")) if kpi["target"] is not None else None,
            },
            "budget": self._budget_view(plan, len(attempts)),
            "attempts": [
                {
                    "number": attempt.number,
                    "teacher": attempt.model_id,
                    "methods": self._data_gear_methods(plan.plan_id, stages, attempt.number),
                    "rounds": [
                        record
                        for stage in stages
                        if stage.attempt == attempt.number and stage.gear is Gear.DATA
                        for record in ((stage.outcome or {}).get("signals") or {}).get("rounds") or []
                    ],
                }
                for attempt in attempts
            ],
            "delivered": card,
            "unjudged": LoopStatus.COMPLETED.value in profile.ends_as,
            "trains": CHECKPOINT in profile.delivers,
            "planning_model": self._model_usage(plan.plan_id),
            "progress": self._live_progress(stages),
            "wall_seconds": self._ports.clock() - plan.started_at if plan.started_at is not None else None,
            "outcome": None if "propose" in profile.actions else self._outcome(plan, workflow, stages, card),
            "test": self._benchmark_test(plan),
        }

    def _outcome(
        self, plan: Plan, workflow: Workflow, stages: Sequence[Stage], card: Mapping[str, Any] | None
    ) -> dict[str, Any]:
        """What ``run_record`` summarizes as the outcome of a plan that runs one workflow: the workflow
        (its id, title and kinds of step in order), what its delivered stage measured (else its latest
        stage that measured anything, ``_measured``) and the gap report it delivered."""
        directory = self._workspace / plan.plan_id / DELIVERY_DIR
        files = (card or {}).get("files") or {}
        return {
            "workflow": {
                "id": workflow.id,
                "title": workflow.title,
                "steps": list(dict.fromkeys(step["step"] for step in workflow.steps())),
            },
            "metrics": _measured(stages, card),
            "gap_report": _delivered_json(directory, files.get(GAP_REPORT)),
        }

    def _data_gear_methods(self, plan_id: str, stages: list[Stage], attempt: int) -> Mapping[str, Any]:
        """The CV methods the attempt's Data Gear job ran with (``{module: {name, params}}``); for a plan
        run in segments, the plan's (each segment carries them) whose module a step of the attempt's
        segments runs: a plan that analyses nothing sends nothing to a VLM."""
        for stage in stages:
            if stage.attempt == attempt and stage.gear is Gear.DATA:
                for step in self._store.steps(stage):
                    methods = (((step.job or {}).get("request") or {}).get("data_gear") or {}).get("methods")
                    if methods:
                        return methods
        segments = [segment for segment in self._store.segments(plan_id) if segment.attempt == attempt]
        ran = {
            OP_MODULES[step["op"]].value
            for segment in segments
            for step in segment.job["segment"]["steps"]
            if step.get("op") in OP_MODULES
        }
        methods = next((segment.job["methods"] for segment in segments if segment.job.get("methods")), {})
        return {module: spec for module, spec in methods.items() if module in ran}

    def _methods_view(self, methods: Mapping[str, Any]) -> dict[str, Any]:
        """``methods`` (``_data_gear_methods``), each one that asks a VLM with its ``vlm``: the model
        and endpoint its next Job asks and whose choice it is (``CvContext.vlm``)."""
        view = {}
        for module, spec in methods.items():
            vlm = self._ports.context.vlm(module, spec)
            view[module] = {**spec, "vlm": vlm} if vlm is not None else dict(spec)
        return view

    def _model_usage(self, plan_id: str) -> Mapping[str, int] | None:
        """The plan's planning-model calls and tokens, when the telemetry collector can total them."""
        recorder = self._ports.telemetry
        sink = recorder.sink if recorder is not None else None
        return sink.model_usage(recorder.scope, plan_id) if isinstance(sink, ModelUsageReader) else None

    def _live_progress(self, stages: list[Stage]) -> Mapping[str, Any] | None:
        """Where the running stage's run is (``progress``), or None when no stage runs."""
        if not stages or stages[-1].status is not StageStatus.RUNNING:
            return None
        progress = self._runner.progress(stages[-1])
        return dict(progress) if progress is not None else None

    def _judged(
        self, plan_id: str, candidate: Mapping[str, Any], judgment: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        """The judged targets of the delivered stage: the finish judgment when it judged that stage,
        else the stage's own recorded judgment (none: every target stays unmet).
        """
        if not candidate:
            return {}
        if (judgment["attempt"], judgment["stage"]) == (candidate["attempt"], candidate["stage"]):
            return judgment["targets"]
        stage = self._stage(plan_id, candidate["attempt"], Gear(candidate["stage"]))
        return (stage.judgment or {}).get("targets", {})

    def _change_runtime_config(self, stage: Stage, config: Mapping[str, Any]) -> None:
        """Give the stage's gear session ``config`` (``_check_runtime_config``)."""
        self._check_runtime_config(self._attempt(stage.plan_id, stage.attempt), config)
        self._runner.change_runtime_config(stage, config)

    def _check_runtime_config(self, attempt: Attempt, config: Mapping[str, Any]) -> None:
        """Only settings the attempt's teacher names ``runtime_config`` (they change how the work runs,
        not what it learns or measures) change on a resume, else ``not_runtime_config``."""
        manifest = self._context.host(attempt.model_id).binding.spec.manifest
        allowed = sorted(manifest.get("runtime_config") or ())
        others = sorted(path for path, _ in _settings(config) if path not in allowed)
        if others:
            raise ValidationError(
                "not_runtime_config",
                f"Only settings that change how the work runs change on resume"
                f" ({', '.join(allowed) or f'{attempt.model_id} names none'}); not {', '.join(others)}",
                {"settings": others, "allowed": allowed},
            )

    def _ended_by_killed_job(self, plan: Plan) -> bool:
        """Whether ``plan`` ended ``exhausted`` because its last stage's Job was killed (``killed_job``):
        a plan that ended so before a killed Job failed its plan instead, and that resumes like one."""
        stages = self._loop_stages(plan.plan_id)
        killed = bool(stages) and _killed_failure(self._store.steps(stages[-1])) is not None
        return plan.status is LoopStatus.EXHAUSTED and killed

    def _resumable(self, plan: Plan) -> bool:
        """Whether ``resume_plan`` runs ``plan`` again: it failed, but not on a step of its workflow,
        or a killed Job ended it."""
        failed = plan.status is LoopStatus.FAILED and not self._step_failed(plan)
        return failed or self._ended_by_killed_job(plan)

    def _resume_plan(
        self, plan: Plan, automatic: bool = False, runtime_config: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        if self._step_failed(plan):
            raise ConflictError(
                "plan_not_resumable",
                f"Plan {plan.plan_id} failed on a step of its workflow: it does not resume; fix what the"
                " step's error names, then ask for a new plan",
                {"status": plan.status.value, "reason": plan.reason},
            )
        if not self._resumable(plan):
            raise ConflictError(
                "plan_not_failed",
                f"Plan {plan.plan_id} is {plan.status.value}: only a failed plan, or one a killed Job"
                " ended, resumes",
                {"status": plan.status.value},
            )
        replaced_by = self._store.replaced_by(plan.plan_id)
        if replaced_by is not None:
            raise ConflictError(
                "plan_replaced",
                f"Plan {plan.plan_id} was replaced by {replaced_by}; it does not resume",
                {"replaced_by": replaced_by},
            )
        if automatic and not _waits_to_resume(plan):
            raise ConflictError(
                "no_automatic_resume",
                f"Plan {plan.plan_id} waits for no automatic resume",
                {"auto_resumes": plan.auto_resumes},
            )
        now = self._ports.clock()
        if self._ports.segments is not None and not self._model_gear_ended_last(plan):
            if not self._store.segments(plan.plan_id):
                raise ConflictError(
                    "plan_not_resumable",
                    f"Plan {plan.plan_id} ran gear stages, which this gateway no longer runs: it does not"
                    " resume; ask for a new plan",
                    {"status": plan.status.value},
                )
            return self._resume_segment(plan, automatic, runtime_config, now)
        stage = self._loop_stages(plan.plan_id)[-1]
        if runtime_config:
            self._change_runtime_config(stage, runtime_config)
        rate_limited = _rate_limited_failure(self._store.steps(stage)) is not None
        killed = _killed_failure(self._store.steps(stage)) is not None
        worker_stopped = _worker_stopped_failure(self._store.steps(stage)) is not None
        for step in self._store.steps(stage):
            if step.status is StepStatus.FAILED and (
                step.error_code in RESUMABLE_CODES or killed_job(step.error_code, step.error)
            ):
                self._store.update_step(
                    replace(step, status=StepStatus.PENDING, error=None, error_code=None, error_details=None)
                )
        self._store.update_stage(
            replace(
                stage,
                status=StageStatus.RUNNING,
                outcome=None,
                judgment=None,
                ended_at=None,
                progress_reported_at=None,
                decision_overdue_reported_at=None,
            )
        )
        failed_for = now - (stage.ended_at if stage.ended_at is not None else now)
        if rate_limited:
            what = "runs its rate-limited gap analysis again"
        elif killed:
            what = "runs its killed step again"
        elif worker_stopped:
            what = "checks its worker again and runs the step it stopped again"
        else:
            what = "checks its worker again"
        by = f"by itself ({plan.auto_resumes + 1} of {self._ports.max_auto_resumes})" if automatic else ""
        reason = f"resumed{' ' + by if by else ''}: attempt {stage.attempt} {stage.gear.value} gear {what}"
        if runtime_config:
            settings = ", ".join(f"{path} {value}" for path, value in _settings(runtime_config))
            reason += f", with {settings}"
        plan = replace(
            plan,
            status=LoopStatus.RUNNING,
            reason=reason,
            started_at=(plan.started_at if plan.started_at is not None else now) + failed_for,
            executor_id=None,
            lease_until=None,
            ended_reported_at=None,
            auto_resume_at=None,
            auto_resumes=plan.auto_resumes + 1 if automatic else 0,
        )
        self._store.update_plan(plan)
        log_event(
            _LOGGER,
            "plan.resumed",
            plan_id=plan.plan_id,
            revision=plan.revision,
            attempt=stage.attempt,
            gear=stage.gear.value,
            failed_for_s=round(failed_for, 1),
            automatic=automatic,
            rate_limited=rate_limited,
            worker_stopped=worker_stopped,
            auto_resumes=plan.auto_resumes,
            runtime_config=dict(runtime_config) if runtime_config else None,
        )
        return {
            "plan_id": plan.plan_id,
            "status": plan.status.value,
            "attempt": stage.attempt,
            "stage": stage.gear.value,
            "revision": plan.revision,
        }

    def _stop(self, plan: Plan, reason: str) -> dict[str, Any]:
        ran_segments = self._ports.segments is not None and bool(self._store.segments(plan.plan_id))
        if _waits_to_resume(plan):  # its automatic resume is cancelled; nothing runs meanwhile
            # a plan run in segments stops once reconcile closed its containers and cleaned what it made
            stopped = LoopStatus.STOPPING if ran_segments else LoopStatus.STOPPED
            plan = replace(plan, status=stopped, reason=reason, auto_resume_at=None)
            self._store.update_plan(plan)
            log_event(_LOGGER, "plan.auto_resume_cancelled", plan_id=plan.plan_id, revision=plan.revision)
            return {"plan_id": plan.plan_id, "status": plan.status.value}
        if plan.status.terminal:
            raise ConflictError(
                "loop_finished",
                f"The loop already ended: {plan.status.value}",
                {"status": plan.status.value},
            )
        waiting = plan.status is LoopStatus.AWAITING_DECISION
        if plan.status is LoopStatus.RUNNING or (waiting and ran_segments):
            # a plan run in segments stops once reconcile closed its open containers
            plan = replace(plan, status=LoopStatus.STOPPING, reason=reason)
        elif plan.status in (LoopStatus.AWAITING_DECISION, LoopStatus.QUEUED):
            plan = replace(plan, status=LoopStatus.STOPPED, reason=reason)
        self._store.update_plan(plan)
        return {"plan_id": plan.plan_id, "status": plan.status.value}

    def _segment_sessions(self) -> SegmentSessions:
        """The segment sessions; ``segments_not_enabled`` on a site whose plans run gear stages."""
        if self._ports.segments is None:
            raise ValidationError("segments_not_enabled", "Plans here run their gear stages, not segments")
        return self._ports.segments

    def _segment_request(self, plan: Plan, attempt: Attempt, segment: Mapping[str, Any]) -> dict[str, Any]:
        """The session request of ``segment`` in ``attempt`` (``segment_session.SEGMENT_JOB_SCHEMA``): the
        attempt's teacher, data, KPI, methods and configuration, its earlier segments, its GPU allowance,
        the plan's round limit and GPUs, and whether its budget counts each of them (``_segment_gpus``)."""
        gears = attempt.gears
        chosen = ((gears.get("methods") or {}).get(Module.MINING.value) or {}).get("name")
        mining = chosen or mining_method(self._context.defaults)
        methods, config = plan_methods(gears, self._catalog.get(attempt.model_id), mining)
        earlier = [item for item in self._store.segments(plan.plan_id) if item.attempt == attempt.number]
        if earlier:  # the last segment's request holds the runtime_config a resume gave: it carries on
            config = merged(config, earlier[-1].job["config"])
        task = plan.spec["source_task"]
        devices = _gpu_devices(task)
        return {
            "plan_id": plan.plan_id,
            "revision": attempt.revision,
            "segment": dict(segment),
            "after": [item.name for item in earlier],
            "binding": attempt.model_id,
            "checkpoint": gears["model"]["checkpoint"],
            "config": config,
            "data": dict(gears["datasets"]),
            "kpi": gears["kpi"],
            "methods": methods,
            "budget": {"gpu_hours": self._attempt_allowance(plan, attempt) / SECONDS_PER_HOUR},
            "ops": list(SEGMENT_OPS),
            "rounds": gears["data_gear"].get("iterations", 1),
            "workflow": task["workflow"],
            **({"gpu_type": task["gpu_type"]} if task.get("gpu_type") else {}),
            **({"gpu_devices": list(devices)} if devices else {}),
            **self._segment_gpus(plan, earlier),
        }

    def _segment_gpus(self, plan: Plan, earlier: Sequence[Segment]) -> dict[str, Any]:
        """How many GPUs the plan's containers get (``gpu_count``, when the plan gives it) and whether its
        GPU-hours count each of them (``budget_counts_gpus``), as its gear stages get them (``_inputs``).
        An attempt's later segments go on as its first one started: its open containers have those GPUs
        and that allowance (a first segment from before segments counted GPUs has neither)."""
        if earlier:
            return {key: earlier[0].job[key] for key in SEGMENT_GPU_FIELDS if key in earlier[0].job}
        count = plan.spec["source_task"].get("gpu_count")
        return {
            **({"gpu_count": count} if count else {}),
            **({"budget_counts_gpus": True} if _budget_counts_gpus(plan) else {}),
        }

    def _attempt_allowance(self, plan: Plan, attempt: Attempt) -> float:
        """The GPU seconds the attempt's segments may use together: what the plan had left when the attempt
        started, within the attempt's own budget. The same for each of its segments, as their shared
        compute Projects need."""
        before = self._store.gpu_seconds(plan.plan_id) - self._store.gpu_seconds(plan.plan_id, attempt.number)
        return max(0.0, min(plan.gpu_seconds - before, attempt.gpu_seconds))

    def _segment_problems(self, plan: Plan, attempt: Attempt, segment: Any) -> list[str]:
        """Every problem with ``segment`` as the attempt's next segment (``SegmentSessions.problems``)."""
        sessions = self._segment_sessions()
        if not isinstance(segment, Mapping):
            return ["a segment is a JSON object: {segment, round?, steps}"]
        return sessions.problems(self._segment_request(plan, attempt, segment))

    def _run_segment(self, plan: Plan, segment: Any) -> dict[str, Any]:
        if plan.status is not LoopStatus.AWAITING_DECISION:
            raise ConflictError(
                "plan_not_waiting",
                f"Plan {plan.plan_id} is {plan.status.value}: a segment starts only while it waits for its"
                " supervisor",
                {"status": plan.status.value},
            )
        attempt = self._store.attempts(plan.plan_id)[-1]
        if self._model_gear_ended_last(plan):
            raise ConflictError(
                "model_gear_started",
                f"Attempt {attempt.number} ran its Model Gear: its rounds are over. Finish the plan, or"
                " propose the next teacher",
                {"attempt": attempt.number},
            )
        self._refuse_while_model_gear_due(plan, "another segment")
        allowance = self._attempt_allowance(plan, attempt)
        used = self._store.gpu_seconds(plan.plan_id, attempt.number)
        if used >= allowance:
            raise BudgetExceeded(
                "budget_exhausted",
                f"Attempt {attempt.number} used its GPU allowance ({used / SECONDS_PER_HOUR:.2f} of"
                f" {allowance / SECONDS_PER_HOUR:.2f} h): finish the plan",
                {"gpu_hours_used": used / SECONDS_PER_HOUR, "gpu_hours": allowance / SECONDS_PER_HOUR},
            )
        problems = self._segment_problems(plan, attempt, segment)
        if problems:
            raise ValidationError(
                "segment_refused", "Segment refused: " + "; ".join(problems), {"problems": problems}
            )
        request = self._segment_request(plan, attempt, segment)
        name = segment["segment"]
        record = Segment(
            plan_id=plan.plan_id,
            attempt=attempt.number,
            index=len(self._store.segments(plan.plan_id)),
            name=name,
            status=StepStatus.SUBMITTING,
            job=request,
            job_id=segment_job_id(plan.plan_id, attempt.revision, name),
            created_at=self._ports.clock(),
        )
        self._store.add_segment(record)
        plan = replace(plan, status=LoopStatus.RUNNING, reason=f"segment {name} running")
        self._store.update_plan(plan)
        log_event(_LOGGER, "plan.segment_started", plan_id=plan.plan_id, attempt=attempt.number, segment=name)
        return {
            "plan_id": plan.plan_id,
            "status": plan.status.value,
            "attempt": attempt.number,
            "segment": name,
        }

    def _cancel_segment(self, plan: Plan) -> dict[str, Any]:
        segments = self._store.segments(plan.plan_id)
        if not segments or segments[-1].status.terminal:
            raise ConflictError("no_running_segment", f"Plan {plan.plan_id} runs no segment", {})
        self._segment_sessions().cancel(segments[-1].job_id)
        return {"plan_id": plan.plan_id, "segment": segments[-1].name, "status": "cancelling"}

    def _step_ref(self, plan_id: str, ref: str) -> tuple[str, str]:
        """The session and step of ``<segment>.<step>`` in the plan's latest attempt."""
        self._owned_plan(plan_id)
        name, _, step = str(ref).partition(".")
        attempt = self._store.attempts(plan_id)[-1].number if self._store.attempts(plan_id) else None
        for segment in self._store.segments(plan_id):
            if segment.attempt == attempt and segment.name == name and step:
                return segment.job_id, step
        raise NotFoundError("unknown_step", f"No step {ref} in the plan's latest attempt", {"ref": ref})

    def _reconcile_segment(self, plan: Plan) -> None:
        """Submit the plan's saved segment and poll it. A stopping plan's running segment is cancelled, and
        so is one that passed its attempt's GPU allowance; once none runs, a stopping plan closes its
        containers and stops."""
        sessions = self._segment_sessions()
        segments = self._store.segments(plan.plan_id)
        last = segments[-1] if segments else None
        if last is None or last.status.terminal:
            if plan.status is LoopStatus.STOPPING:
                self._close_segments(plan.plan_id)
                with self._store.transaction():
                    self._store.update_plan(replace(plan, status=LoopStatus.STOPPED))
            return
        if last.status is StepStatus.SUBMITTING:
            sessions.submit(last.job_id, last.job)  # a known session is not started again
            last = replace(last, status=StepStatus.SUBMITTED)
            with self._store.transaction():
                self._store.update_segment(last)
        status = sessions.status(last.job_id)
        if status is None:  # its session was never recorded: the next reconcile submits it again
            with self._store.transaction():
                self._store.update_segment(replace(last, status=StepStatus.SUBMITTING))
            return
        last = replace(last, gpu_seconds=max(last.gpu_seconds, status.gpu_seconds))
        if status.state.terminal:
            self._end_segment(plan, last, status)
            return
        with self._store.transaction():
            self._store.update_segment(last)
        allowance = self._attempt_allowance(plan, self._attempt(plan.plan_id, last.attempt))
        if plan.status is LoopStatus.STOPPING or last.gpu_seconds >= allowance:
            sessions.cancel(last.job_id)

    def _end_segment(self, plan: Plan, segment: Segment, status: Any) -> None:
        """Record the ended segment and its digest; the plan then waits for its supervisor, the digest and
        the attempt's GPU use as its reason, unless it was stopping (it stays ``stopping`` until the next
        reconcile closed its containers and cleaned what it made) or the segment failed with one of
        ``RESUMABLE_CODES`` (``failed``, resumed by the user, or by itself later after a rate limit or a
        worker stop, as a gear stage)."""
        sessions = self._segment_sessions()
        now = self._ports.clock()
        allowance = self._attempt_allowance(plan, self._attempt(plan.plan_id, segment.attempt))
        digest_text = sessions.digest(segment.job_id) or f"segment {segment.name} {status.state.value}"
        used = f"GPU: {segment.gpu_seconds / SECONDS_PER_HOUR:.2f} of {allowance / SECONDS_PER_HOUR:.2f} h"
        reason = f"{digest_text}\n{used} used by attempt {segment.attempt}"
        ended = replace(
            segment,
            status=_SEGMENT_STATUS[status.state],
            digest=digest_text,
            error_code=status.error_code,
            ended_at=now,
        )
        job_id = segment.job_id
        kept = sessions.kept(job_id, trained=self._judges_nothing(plan))
        result = self._attempt_result(
            plan, segment, kept, sessions.rounds(job_id), sessions.made(job_id, kept)
        )
        code = status.error_code
        killed = code in RESUMABLE_CODES or killed_job(code, status.error)
        resumable = status.state is JobState.FAILED and killed
        stopping = plan.status is LoopStatus.STOPPING  # it stops on the next reconcile (``_end_segments``)
        with self._store.transaction():
            self._store.update_segment(ended)
            if result is not None:
                earlier = next((s for s in self._store.stages(plan.plan_id) if s.ref == result.ref), None)
                if earlier is None:
                    self._store.add_stage(result, ())
                else:  # it keeps any judgment recorded on it
                    result = replace(earlier, status=result.status, outcome=result.outcome)
                self._store.update_stage(result)
            if resumable and not stopping:
                left = plan.auto_resumes < self._ports.max_auto_resumes
                later = code in (RATE_LIMITED, WORKER_STOPPED) and left
                delay = (
                    self._ports.worker_stopped_resume_seconds
                    if code == WORKER_STOPPED
                    else self._ports.rate_limit_resume_seconds
                )
                plan = replace(
                    plan,
                    status=LoopStatus.FAILED,
                    reason=reason,
                    auto_resume_at=now + delay if later else None,
                )
            elif not stopping:
                plan = replace(plan, status=LoopStatus.AWAITING_DECISION, reason=reason)
            self._store.update_plan(plan)
        log_event(
            _LOGGER,
            "plan.segment_ended",
            plan_id=plan.plan_id,
            attempt=segment.attempt,
            segment=segment.name,
            segment_status=ended.status.value,
            error_code=code,
            plan_status=plan.status.value,
        )

    def _close_segments(self, plan_id: str) -> None:
        """Once a plan run in segments stopped (once no segment runs): close its open containers, on every
        worker its segments ran on, and keep what its segments made, the partial artifacts of its completed
        Jobs (US-064)."""
        segments = self._store.segments(plan_id)
        if segments:
            self._segment_sessions().close([segment.job_id for segment in segments])

    def _end_segments(self, plan_id: str) -> None:
        """Once a plan run in segments ended for good (``finish``, or a failed plan a replan replaced): close
        its open containers, as ``_close_segments`` does, and remove the large files its segments made
        (``SegmentSessions.clean``, which keeps every file up to the CV defaults'
        ``planner.plan.clean_keep_bytes`` as the evidence of what ran), keeping each attempt's kept
        checkpoint. The checkpoint ``finish`` copied into the delivery
        folder is not kept in the runner's cache: the cache names an object by its sha256, which the model
        card records for the delivered file."""
        segments = self._store.segments(plan_id)
        if not segments:
            return
        sessions = self._segment_sessions()
        sessions.close([segment.job_id for segment in segments])
        directory = self._workspace / plan_id / DELIVERY_DIR
        card = _delivered_json(directory, MODEL_CARD) or {}
        delivered = card.get("sha256") if card.get("file") and (directory / card["file"]).is_file() else None
        kept = [
            checkpoint
            for stage in self._store.stages(plan_id)
            if stage.outcome
            and (checkpoint := stage.outcome["artifacts"].get("checkpoint"))
            and PurePosixPath(urlparse(str(checkpoint)).path).name != delivered
        ]
        limit = self._context.defaults["planner"]["plan"]["clean_keep_bytes"]
        removed = sessions.clean([segment.job_id for segment in segments], kept, limit)
        log_event(_LOGGER, "plan.cleaned", plan_id=plan_id, **removed)

    def _attempt_result(
        self,
        plan: Plan,
        segment: Segment,
        kept: Mapping[str, Any] | None,
        rounds: Sequence[Mapping[str, Any]],
        made: Mapping[str, str],
    ) -> Stage | None:
        """The attempt's result once ``segment`` ended, as its Data Gear stage record (``_end_segment``
        adds it the first time), which the decisions judge and ``finish`` delivers: the kept checkpoint
        (``kept``, None before a baseline; this host's copy), every target's value copied from its
        evaluation, with the step it came from, the evaluation's metrics (what the run record reports as
        measured), its ``rounds`` so far (``SegmentSessions.rounds``) and what else it ``made`` to deliver
        (``SegmentSessions.made``: the kept training's files, the last gap report). Its stage has no steps
        and no end time, so it is never reported as a stage."""
        if kept is None:
            return None
        attempt = self._attempt(plan.plan_id, segment.attempt)
        metrics = kept["evaluation"].get("metrics") or {}
        checkpoint = kept["checkpoint"]
        outcome = {
            "targets": {
                name: {**target, "value": metrics.get(target["metric"]), "step": kept["step"]}
                for name, target in targets(attempt.gears).items()
            },
            "steps": [{"step": kept["step"], "metrics": dict(metrics)}],
            "signals": {"rounds": [dict(record) for record in rounds]},
            "artifacts": {"checkpoint": checkpoint.get("uri") or checkpoint.get("source"), **made},
        }
        return Stage(
            plan_id=plan.plan_id,
            attempt=attempt.number,
            gear=Gear.DATA,
            status=StageStatus.SUCCEEDED,
            outcome=outcome,
        )

    def _resume_segment(
        self, plan: Plan, automatic: bool, runtime_config: Mapping[str, Any], now: float
    ) -> dict[str, Any]:
        """Run the plan's failed segment again: the next reconcile submits it, and its session goes on
        where it stopped (checking its worker again; a step its host killed or a rate limit failed runs
        again). ``runtime_config`` (``_check_runtime_config``) goes into the segment's request and its
        session's configuration, so its steps still to run use it, and the attempt's later segments
        keep it (``_segment_request``)."""
        segment = self._store.segments(plan.plan_id)[-1]
        job = segment.job
        if runtime_config:
            self._check_runtime_config(self._attempt(plan.plan_id, segment.attempt), runtime_config)
            job = {**job, "config": merged(job["config"], runtime_config)}
            if self._ports.segments.known(segment.job_id):  # else the reconcile submits ``job``
                self._ports.segments.change_runtime_config(segment.job_id, runtime_config)
        self._store.update_segment(
            replace(
                segment, job=job, status=StepStatus.SUBMITTING, digest=None, error_code=None, ended_at=None
            )
        )
        failed_for = now - (segment.ended_at if segment.ended_at is not None else now)
        by = f" by itself ({plan.auto_resumes + 1} of {self._ports.max_auto_resumes})" if automatic else ""
        reason = f"resumed{by}: segment {segment.name} checks its worker again and runs on"
        if runtime_config:
            reason += ", with " + ", ".join(f"{path} {value}" for path, value in _settings(runtime_config))
        plan = replace(
            plan,
            status=LoopStatus.RUNNING,
            reason=reason,
            started_at=(plan.started_at if plan.started_at is not None else now) + failed_for,
            executor_id=None,
            lease_until=None,
            ended_reported_at=None,
            auto_resume_at=None,
            auto_resumes=plan.auto_resumes + 1 if automatic else 0,
        )
        self._store.update_plan(plan)
        log_event(
            _LOGGER,
            "plan.resumed",
            plan_id=plan.plan_id,
            revision=plan.revision,
            attempt=segment.attempt,
            segment=segment.name,
            failed_for_s=round(failed_for, 1),
            automatic=automatic,
            auto_resumes=plan.auto_resumes,
            runtime_config=dict(runtime_config) if runtime_config else None,
        )
        return {
            "plan_id": plan.plan_id,
            "status": plan.status.value,
            "attempt": segment.attempt,
            "segment": segment.name,
            "revision": plan.revision,
        }

    def _reconcile(self, plan: Plan) -> None:
        """Advance the plan's running stage, or drain it once the plan is stopping or a budget ran out
        (``_budget_stop``: the wall time or the GPU hours). A budget stop ends the stage like any other
        end: the plan waits for the plan supervisor, who finishes it, so its best checkpoint so far is
        delivered and its end reported. A plan run in segments is stopped once its wall time is used and
        reconciles its segment (``_reconcile_segment``), or its running Model Gear stage as a gear stage
        (``_running_model_gear``)."""
        if self._ports.segments is not None:
            if past_deadline(plan.deadline, self._ports.clock()) and plan.status is not LoopStatus.STOPPING:
                with self._store.transaction():
                    self._stop(plan, WALL_TIME_REASON)
                plan = self._store.plan(plan.plan_id)
                if plan.status.terminal:
                    return
            if self._running_model_gear(plan) is None:
                self._reconcile_segment(plan)
                return
            # the attempt's Model Gear runs as a gear stage, below, like a plan that runs gear stages
        stages = self._store.stages(plan.plan_id)
        if stages and stages[-1].gear is Gear.BENCHMARK:
            self._score(plan, stages[-1])
            return
        stage = self._store.stages(plan.plan_id)[-1]
        if stage.status is not StageStatus.RUNNING:
            if plan.status is LoopStatus.STOPPING:
                with self._store.transaction():
                    self._store.update_plan(replace(plan, status=LoopStatus.STOPPED))
            return
        budget_reason = self._budget_stop(plan, stage)
        if plan.status is LoopStatus.STOPPING or budget_reason:
            status = self._runner.drain(stage)
        else:
            status = self._runner.advance(
                stage, self._inputs(plan, stage), lambda: bool(self._budget_stop(plan, stage))
            )
            budget_reason = self._budget_stop(plan, stage)
            if budget_reason and status is StageStatus.RUNNING:
                status = self._runner.drain(stage)
        if status is not StageStatus.RUNNING:
            self._end_stage(plan, replace(stage, status=status), budget_reason)
        else:
            self._record_progress(plan, stage)

    def _running_model_gear(self, plan: Plan) -> Stage | None:
        """The plan's running Model Gear stage, or None: a plan run in segments runs its attempt's Model Gear
        (``start_model_gear``) as a gear stage, not as a segment."""
        stages = self._loop_stages(plan.plan_id)
        if stages and stages[-1].gear is Gear.MODEL and stages[-1].status is StageStatus.RUNNING:
            return stages[-1]
        return None

    def _model_gear_due(self, plan: Plan) -> dict[str, Any] | None:
        """``{attempt, missed}`` when the plan's next step must be its Model Gear (``start_model_gear``), else
        None: the latest attempt's Data Gear stage succeeded (a plan run in segments: a segment kept a
        checkpoint), its measured KPI meets the accuracy target and a performance target (latency, memory)
        is not met (a value not measured is not met), the attempt ran no Model Gear yet, the plan's workflow
        has a Model Gear, and the wall time and GPU hours allow it to start. ``propose``, an ``exhausted``
        ``finish`` and the attempt's next segment are refused meanwhile (``model_gear_due``)."""
        stages = self._loop_stages(plan.plan_id)
        attempts = self._store.attempts(plan.plan_id)
        if not stages or not attempts or "model-gear" not in self._profile(plan).actions:
            return None
        latest = stages[-1]
        if latest.attempt != len(attempts) or latest.gear is not Gear.DATA:
            return None
        if latest.status is not StageStatus.SUCCEEDED or not latest.outcome:
            return None
        measured = latest.outcome.get("targets") or {}
        accuracy = measured.get(ACCURACY)
        if accuracy is None or not meets(accuracy.get("value"), accuracy):
            return None
        missed = [
            name
            for name in PERFORMANCE
            if name in measured
            and measured[name].get("target") is not None
            and not meets(measured[name].get("value"), measured[name])
        ]
        if not missed or past_deadline(plan.deadline, self._ports.clock()):
            return None
        if self._gpu_exhausted(plan, latest) is not None:
            return None
        return {"attempt": latest.attempt, "missed": missed}

    def _refuse_while_model_gear_due(self, plan: Plan, action: str) -> None:
        """Refuse (``model_gear_due``) ``action`` while the plan's Model Gear is due (``_model_gear_due``)."""
        due = self._model_gear_due(plan)
        if due is not None:
            raise ConflictError(
                "model_gear_due",
                f"Attempt {due['attempt']}'s teacher meets the accuracy KPI but not"
                f" {' or '.join(due['missed'])}: start the Model Gear (model_gear) instead of {action}",
                due,
            )

    def _model_gear_ended_last(self, plan: Plan) -> bool:
        """Whether the plan's latest attempt ended with its Model Gear stage (a plan run in segments: no
        segment runs after it in that attempt), which ``resume_plan`` then runs again as a gear stage."""
        stages = self._loop_stages(plan.plan_id)
        attempts = self._store.attempts(plan.plan_id)
        if not (stages and attempts and self._store.segments(plan.plan_id)):
            return False
        return stages[-1].gear is Gear.MODEL and stages[-1].attempt == len(attempts)

    def _record_progress(self, plan: Plan, stage: Stage) -> None:
        """Rewrite the plan's running record when a step of its run changed since it was written: it
        finished, or it started or started again (its ``steps``' status or attempt)."""
        progress = self._runner.progress(stage) or {}
        path = self._workspace / plan.plan_id / DELIVERY_DIR / run_record.RECORD_FILE
        written = (json.loads(path.read_text()).get("progress") if path.is_file() else None) or {}
        if any(written.get(key) != progress.get(key) for key in ("steps_done", "steps")):
            self._write_record(plan)

    def _end_stage(self, plan: Plan, stage: Stage, budget_reason: str | None) -> None:
        """Record the ended stage's outcome; the plan then waits for the plan supervisor's decision,
        unless it was stopping (``stopped``), the stage's worker failed its preflight check
        (``failed``, the check's report as its reason: nothing is decided, the plan cannot run), its
        host killed a step's Job (``failed`` with the step's error as its reason: no teacher is counted
        as tried, and the user resumes it once the host has the memory) or its gap analysis was
        rate-limited (``failed`` with the step's error as its reason, and an automatic resume
        ``rate_limit_resume_seconds`` later while ``max_auto_resumes`` allows) or its worker stopped a
        step's Job when its accounting database failed (the same, ``worker_stopped_resume_seconds``
        later). A failed stage of a
        plan that judges no candidate fails the plan, its failed steps' errors as its reason: such a
        plan has no other teacher to try, and ``completed`` would claim its steps ran."""
        attempt = self._attempt(plan.plan_id, stage.attempt)
        outcome = extract(
            self._runner.reports(stage), targets(attempt.gears), self._context.defaults["limits"]
        )
        outcome["gpu_hours_used"] = self._store.gpu_seconds(plan.plan_id, attempt.number) / SECONDS_PER_HOUR
        preflight = _preflight_failure(self._store.steps(stage))
        killed = _killed_failure(self._store.steps(stage))
        rate_limited = _rate_limited_failure(self._store.steps(stage))
        worker_stopped = _worker_stopped_failure(self._store.steps(stage))
        failed_unjudged = stage.status is StageStatus.FAILED and self._judges_nothing(plan)
        now = self._ports.clock()
        if plan.status is LoopStatus.STOPPING and self._store.segments(plan.plan_id):
            self._close_segments(plan.plan_id)  # a plan run in segments stopped in its Model Gear
        with self._store.transaction():
            self._store.update_stage(replace(stage, outcome=outcome, ended_at=now))
            if plan.status is LoopStatus.STOPPING:
                self._store.update_plan(replace(plan, status=LoopStatus.STOPPED))
            elif preflight is not None:
                self._store.update_plan(replace(plan, status=LoopStatus.FAILED, reason=preflight))
            elif killed is not None:
                self._store.update_plan(replace(plan, status=LoopStatus.FAILED, reason=killed))
            elif worker_stopped is not None or rate_limited is not None:
                resumes = plan.auto_resumes < self._ports.max_auto_resumes
                delay = (
                    self._ports.worker_stopped_resume_seconds
                    if worker_stopped is not None
                    else self._ports.rate_limit_resume_seconds
                )
                resume_at = now + delay if resumes else None
                failed = LoopStatus.FAILED
                reason = worker_stopped if worker_stopped is not None else rate_limited
                self._store.update_plan(replace(plan, status=failed, reason=reason, auto_resume_at=resume_at))
                log_event(
                    _LOGGER,
                    "plan.worker_stopped" if worker_stopped is not None else "plan.rate_limited",
                    level=logging.WARNING,
                    plan_id=plan.plan_id,
                    attempt=stage.attempt,
                    gear=stage.gear.value,
                    resume_at=_timestamp(resume_at) if resume_at is not None else None,
                    auto_resumes=plan.auto_resumes,
                    max_auto_resumes=self._ports.max_auto_resumes,
                )
            elif failed_unjudged:
                reason = _failed_steps(outcome) or _stage_ended_reason(stage)
                self._store.update_plan(replace(plan, status=LoopStatus.FAILED, reason=reason))
            else:
                reason = budget_reason or _stage_ended_reason(stage)
                self._store.update_plan(replace(plan, status=LoopStatus.AWAITING_DECISION, reason=reason))
        self._write_record(self._store.plan(plan.plan_id))
        if self._ports.telemetry is not None:
            recorder = self._ports.telemetry
            recorder.record(
                "deft.stage_completed",
                component="deft_runner",
                category="deft",
                outcome=stage.status.value,
                plan_id=plan.plan_id,
                attributes={"gear": stage.gear.value, "attempt": stage.attempt, "stop_reason": budget_reason},
                measurements={
                    "attempt_execution_seconds": outcome["gpu_hours_used"] * SECONDS_PER_HOUR,
                    "artifact_count": len(outcome["artifacts"]),
                },
            )
            for name, target in outcome["targets"].items():
                value = target.get("value")
                recorder.record(
                    "deft.metric",
                    component="results_provenance",
                    category="deft",
                    outcome="measured" if type(value) in (int, float) else "unavailable",
                    plan_id=plan.plan_id,
                    attributes={
                        "metric_name": target["metric"],
                        "gear": stage.gear.value,
                        "attempt": stage.attempt,
                        "step_id": target.get("step"),
                    },
                    measurements={
                        "value": value if type(value) in (int, float) else None,
                        "target": target.get("target")
                        if type(target.get("target")) in (int, float)
                        else None,
                    },
                )
            baseline = outcome.get("signals", {}).get("baseline_metrics", {})
            for name, value in baseline.items():
                if type(value) in (int, float):
                    recorder.record(
                        "deft.baseline_metric",
                        component="results_provenance",
                        category="deft",
                        outcome="measured",
                        plan_id=plan.plan_id,
                        attributes={"metric_name": name, "gear": stage.gear.value, "attempt": stage.attempt},
                        measurements={"value": value},
                    )
        log_event(
            _LOGGER,
            "plan.stage_ended",
            plan_id=plan.plan_id,
            revision=plan.revision,
            attempt=stage.attempt,
            gear=stage.gear.value,
            stage_status=stage.status.value,
            budget_reason=budget_reason,
            preflight_failed=preflight is not None,
        )

    def _budget_stop(self, plan: Plan, stage: Stage) -> str | None:
        """Why a budget stops the plan's running ``stage``: its wall time (``WALL_TIME_REASON``), then its
        GPU hours (``_gpu_exhausted``); None while both have time left."""
        if past_deadline(plan.deadline, self._ports.clock()):
            return WALL_TIME_REASON
        return self._gpu_exhausted(plan, stage)

    def _refuse_past_deadline(self, plan: Plan) -> None:
        """Refuse (``wall_time_exhausted``) a decision that would run more once the plan's wall time is
        used: only ``finish`` is left."""
        if past_deadline(plan.deadline, self._ports.clock()):
            raise BudgetExceeded(
                "wall_time_exhausted",
                "The plan's wall-time budget is used; finish the loop",
                {"wall_clock_s": plan.spec["budget"].get("wall_clock_s")},
            )

    # --- the final benchmark: scored once, after the last decision

    def _unscored_reason(self, plan: Plan) -> str | None:
        """Why the finished ``plan`` does not score its final checkpoint on the benchmark, or None when it
        does (``_start_scoring``): its request gave no benchmark (or its staging skipped an ``if_present``
        one), this service has no benchmark backend, it ran in workflow segments (the benchmark scores what a
        Data Gear session staged), its workflow delivers no model, it delivered no
        Data Gear checkpoint (a Model Gear student is not scored), or its budget ran out
        (``_budget_used``)."""
        if "benchmark" not in self._record_data(plan):
            return "no benchmark was given"
        if self._ports.benchmark is None or Gear.BENCHMARK not in self._stages:
            return "this KHAI service has no benchmark scorer configured"
        if self._store.segments(plan.plan_id):
            return "the benchmark does not score a plan run in workflow segments yet"
        if CHECKPOINT not in self._profile(plan).delivers:
            return "the plan's workflow delivers no model to score"
        candidate = self._delivered_candidate(plan)
        if candidate is None or candidate.get("checkpoint") is None:
            return "the plan delivered no checkpoint"
        if Gear(candidate["stage"]) is not Gear.DATA:
            return "the benchmark scores a Data Gear checkpoint; a Model Gear student is not scored yet"
        return self._budget_used(plan)

    def _budget_used(self, plan: Plan) -> str | None:
        """Why the plan's own budget leaves its final checkpoint unscored: its wall time or its GPU hours
        ran out, and no stage starts after a budget ran out (the benchmark's own allowance is for a plan
        that ended inside its budget); None while both have time left."""
        if past_deadline(plan.deadline, self._ports.clock()):
            return "the plan's wall-time budget ran out, and nothing runs after it"
        if budget_spent(self._store.gpu_seconds(plan.plan_id), plan.gpu_seconds):
            return "the plan's GPU-hour budget ran out, and nothing runs after it"
        return None

    def _delivered_candidate(self, plan: Plan) -> dict[str, Any] | None:
        """What a finished plan delivers: its decision's candidate, else its best Data Gear checkpoint."""
        return (plan.spec.get("decision") or {}).get("candidate") or self._best_data_gear(plan.plan_id)

    def _start_scoring(self, plan: Plan) -> None:
        """Add the plan's one ``benchmark`` stage, on the delivered attempt; ``reconcile`` runs it."""
        candidate = self._delivered_candidate(plan) or {}
        self._add_stage(
            Stage(
                plan_id=plan.plan_id,
                attempt=candidate["attempt"],
                gear=Gear.BENCHMARK,
                status=StageStatus.RUNNING,
            )
        )
        log_event(
            _LOGGER,
            "plan.scoring",
            plan_id=plan.plan_id,
            revision=plan.revision,
            attempt=candidate["attempt"],
            checkpoint=candidate.get("checkpoint"),
        )

    def _scoring(self, plan_id: str) -> bool:
        """Whether the plan's benchmark stage runs: its final checkpoint is chosen and is scored once while
        the plan stays ``running``, as any plan with a running stage."""
        stages = self._store.stages(plan_id)
        return bool(stages) and stages[-1].gear is Gear.BENCHMARK and stages[-1].status is StageStatus.RUNNING

    def _benchmark_hours(self) -> float:
        """The GPU hours a plan's benchmark scoring may use, apart from the plan's budget."""
        return self._context.defaults["planner"]["plan"]["final_benchmark_gpu_hours"]

    def _score(self, plan: Plan, stage: Stage) -> None:
        """Advance the plan's benchmark stage, apart from the plan's GPU budget and wall time: drained once
        a stop was asked or its own allowance (``_benchmark_hours``) is spent. Once it ended, the plan
        ends as decided (``_end_scoring``)."""
        allowance = self._benchmark_hours() * SECONDS_PER_HOUR
        spent = budget_spent(self._store.gpu_seconds(plan.plan_id, gear=Gear.BENCHMARK), allowance)
        if plan.status is LoopStatus.STOPPING or spent:
            status = self._runner.drain(stage)
        else:
            status = self._runner.advance(stage, self._inputs(plan, stage))
        if status is not StageStatus.RUNNING:
            self._end_scoring(plan, replace(stage, status=status), spent)

    def _end_scoring(self, plan: Plan, stage: Stage, spent: bool) -> None:
        """Record the benchmark stage's outcome (``test``: its scores, or why it failed), end the plan as
        its plan supervisor decided (a stop asked while it scored cancels only the scoring) and write the
        delivery again, with the scores (``_deliver``)."""
        decision = plan.spec["decision"]
        (step,) = self._store.steps(stage)
        if stage.status is StageStatus.SUCCEEDED:
            result = step.result or {}
            test = {
                "status": run_record.SCORED,
                **{key: result.get(key) for key in ("metric", "winner", "baseline", "of")},
                "checkpoint": dict((step.job or {}).get("request", {}).get("candidate") or {}),
                "gpu_hours": self._store.gpu_seconds(plan.plan_id, gear=Gear.BENCHMARK) / SECONDS_PER_HOUR,
            }
        else:
            if plan.status is LoopStatus.STOPPING:
                reason = f"stopped before it was scored ({plan.reason})"
            elif spent:
                reason = f"its own {self._benchmark_hours()} GPU-hour allowance was used before it was scored"
            else:
                reason = step.error or f"the benchmark stage {stage.status.value}"
            test = {"status": run_record.FAILED, "reason": reason}
        with self._store.transaction():
            self._store.update_stage(replace(stage, outcome={"test": test}, ended_at=self._ports.clock()))
            self._store.update_plan(
                replace(plan, status=LoopStatus(decision["kind"]), reason=decision["reason"])
            )
        plan = self._store.plan(plan.plan_id)
        self._deliver(plan, self._delivered_candidate(plan), decision)
        log_event(
            _LOGGER,
            "plan.scored",
            plan_id=plan.plan_id,
            revision=plan.revision,
            status=plan.status.value,
            test=test["status"],
            reason=test.get("reason"),
        )

    def _scoring_inputs(self, plan: Plan, stage: Stage) -> StageInputs:
        """The benchmark stage's inputs: the delivered attempt's teacher, the finish revision, the scoring's
        own allowance as its budget and what it scores (``StageInputs.scored``)."""
        attempt = self._attempt(plan.plan_id, stage.attempt)
        data_stage = self._stage(plan.plan_id, attempt.number, Gear.DATA)
        gears = {**attempt.gears, "budget": {**attempt.gears["budget"], "gpu_hours": self._benchmark_hours()}}
        return StageInputs(
            gears=gears,
            binding=self._catalog.get(attempt.model_id),
            output_root=self._workspace / plan.plan_id / f"attempt-{attempt.number}" / stage.gear.value,
            plan_id=plan.plan_id,
            revision=plan.revision,
            gpu_type=plan.spec["source_task"].get("gpu_type"),
            gpu_devices=_gpu_devices(plan.spec["source_task"]),
            scored={
                "candidate": self._delivered_candidate(plan),
                "metric": targets(attempt.gears)[ACCURACY]["metric"],
                "data_gear": self._store.steps(data_stage)[0].job_id,
            },
        )

    def _benchmark_test(self, plan: Plan) -> dict[str, Any] | None:
        """The plan's benchmark scoring for its record (``run_record.build``'s ``test``): its benchmark
        stage's outcome (``scoring`` while it runs); for a finished plan that scored none, why; for a plan
        that ended before its final checkpoint was chosen, that; None while it runs."""
        stage = next((st for st in self._store.stages(plan.plan_id) if st.gear is Gear.BENCHMARK), None)
        if stage is not None:
            return dict((stage.outcome or {}).get("test") or {"status": run_record.SCORING})
        if (plan.spec.get("decision") or {}).get("action") == "finish":
            return {"status": run_record.UNSCORED, "reason": self._unscored_reason(plan)}
        if plan.status.terminal:
            reason = "the plan ended before its final checkpoint was chosen"
            return {"status": run_record.UNSCORED, "reason": reason}
        return None

    def _record_data(self, plan: Plan) -> dict[str, Any]:
        """The request's datasets by role, without the ``if_present`` roles its staging skipped
        (``run_record.data_of``)."""
        skipped = {
            role
            for stage in self._store.stages(plan.plan_id)
            for role in (((stage.outcome or {}).get("signals") or {}).get("skipped_datasets") or {})
        }
        return run_record.data_of(plan.spec["source_task"]["data"], skipped)

    def _test_set(self, plan: Plan) -> str:
        """The plan's test set in words, as its record says it (``run_record.test_set``)."""
        return run_record.test_set(self._benchmark_test(plan))

    def _loop_stages(self, plan_id: str) -> list[Stage]:
        """The plan's Data Gear and Model Gear stages, in order: what the plan supervisor judges and sees
        (the benchmark stage is never shown to it)."""
        return [stage for stage in self._store.stages(plan_id) if stage.gear in JUDGED_GEARS]

    def _gpu_exhausted(self, plan: Plan, stage: Stage) -> str | None:
        attempt = self._attempt(plan.plan_id, stage.attempt)
        return gpu_stop_reason(
            (self._store.gpu_seconds(plan.plan_id), plan.gpu_seconds),
            (self._store.gpu_seconds(plan.plan_id, attempt.number), attempt.gpu_seconds),
        )

    def _attempt_gpu_spent(self, attempt: Attempt) -> bool:
        return budget_spent(self._store.gpu_seconds(attempt.plan_id, attempt.number), attempt.gpu_seconds)

    def _start_attempt(self, plan: Plan, reason: str) -> int:
        """Start the next attempt with the gears of the plan's current revision."""
        number = len(self._store.attempts(plan.plan_id)) + 1
        attempt = Attempt(
            plan_id=plan.plan_id,
            number=number,
            revision=plan.revision,
            gears=plan.spec["gears"],
            reason=reason,
        )
        self._store.add_attempt(attempt)
        if self._ports.segments is None:  # a plan run in segments waits for its supervisor's first one
            self._add_stage(
                Stage(plan_id=plan.plan_id, attempt=number, gear=Gear.DATA, status=StageStatus.RUNNING)
            )
        return number

    def _add_stage(self, stage: Stage) -> None:
        self._store.add_stage(stage, tuple(step.name for step in self._stages[stage.gear]))

    def _inputs(self, plan: Plan, stage: Stage) -> StageInputs:
        if stage.gear is Gear.BENCHMARK:
            return self._scoring_inputs(plan, stage)
        attempt = self._attempt(plan.plan_id, stage.attempt)
        trained_teacher = None
        if stage.gear is Gear.MODEL:
            data_stage = self._stage(plan.plan_id, attempt.number, Gear.DATA)
            trained_teacher = data_stage.outcome["artifacts"]["checkpoint"]
        output_root = self._workspace / plan.plan_id / f"attempt-{attempt.number}" / stage.gear.value
        remaining = min(
            plan.gpu_seconds - self._store.gpu_seconds(plan.plan_id),
            attempt.gpu_seconds - self._store.gpu_seconds(plan.plan_id, attempt.number),
        )
        gears = {
            **attempt.gears,
            "budget": {**attempt.gears["budget"], "gpu_hours": remaining / SECONDS_PER_HOUR},
        }
        return StageInputs(
            gears=gears,
            binding=self._catalog.get(attempt.model_id),
            output_root=output_root,
            plan_id=plan.plan_id,
            revision=self._stage_revision(plan, attempt, stage.gear),
            trained_teacher=trained_teacher,
            mining_method=((attempt.gears.get("methods") or {}).get(Module.MINING.value) or {}).get("name")
            or mining_method(self._context.defaults),
            gpu_type=plan.spec["source_task"].get("gpu_type"),
            gpu_devices=_gpu_devices(plan.spec["source_task"]),
            gpu_count=plan.spec["source_task"].get("gpu_count"),
            budget_counts_gpus=_budget_counts_gpus(plan),
        )

    def _stage_revision(self, plan: Plan, attempt: Attempt, gear: Gear) -> int:
        """The plan revision a gear stage runs: the attempt's for its Data Gear, the revision its
        ``model-gear`` decision wrote for its Model Gear (each revision runs one gear).
        """
        if gear is Gear.DATA:
            return attempt.revision
        for number in range(attempt.revision + 1, plan.revision + 1):
            decision = (self._store.revision(plan.plan_id, number) or {}).get("decision") or {}
            if decision.get("action") == "model-gear" and decision.get("attempt") == attempt.number:
                return number
        return plan.revision

    def _gears_context(self, plan: Plan) -> GearsContext:
        left = (plan.gpu_seconds - self._store.gpu_seconds(plan.plan_id)) / SECONDS_PER_HOUR
        return GearsContext(task=plan.spec["source_task"], gpu_hours_left=max(0.0, left))

    def _owned_plan(self, plan_id: str) -> Plan:
        """The plan, if it is this owner's; another owner's plan is reported as unknown."""
        plan = self._store.plan(plan_id)
        if plan.owner != self._owner:
            raise NotFoundError("unknown_plan", f"No plan {plan_id!r}", {"plan_id": plan_id})
        return plan

    def _awaiting_decision(self, plan_id: str) -> Plan:
        plan = self._owned_plan(plan_id)
        if plan.status is not LoopStatus.AWAITING_DECISION:
            raise ConflictError(
                "loop_not_awaiting_decision",
                f"The loop is {plan.status.value}",
                {"status": plan.status.value},
            )
        return plan

    def _record_judgment(self, plan: Plan, judgment: Mapping[str, Any]) -> Mapping[str, Any]:
        stages = self._store.stages(plan.plan_id)
        if not stages:  # the first segment failed before it kept a checkpoint: nothing was measured
            if any(target["value"] is not None or target["met"] for target in judgment["targets"].values()):
                raise ValidationError(
                    "judgment_mismatch",
                    "No stage measured anything yet: every target's value must be null and met false",
                    {"issues": ["no stage ran: every target is value null and met false"]},
                )
            return judgment
        latest = stages[-1]
        issues = _judgment_issues(latest, judgment)
        if issues:
            extracted = _values(latest.outcome)
            raise ValidationError(
                "judgment_mismatch",
                "The judgment does not match the extracted outcome",
                {
                    "issues": issues,
                    "attempt": latest.attempt,
                    "stage": latest.gear.value,
                    "extracted": extracted,
                },
            )
        self._store.update_stage(replace(latest, judgment=judgment))
        return judgment

    def _candidate(self, plan_id: str, reference: Mapping[str, Any]) -> dict[str, Any]:
        stage = self._stage(plan_id, reference["attempt"], Gear(reference["stage"]))
        judged = (stage.judgment or {}).get("targets", {})
        if (
            stage.status is not StageStatus.SUCCEEDED
            or not judged
            or not all(target["met"] for target in judged.values())
        ):
            raise ValidationError(
                "invalid_candidate",
                "A candidate must be a succeeded stage judged to meet every target",
                {**reference, "status": stage.status.value},
            )
        model_id = self._attempt(plan_id, stage.attempt).model_id
        deploy = stage.outcome["artifacts"].get("student", model_id) if stage.gear is Gear.MODEL else model_id
        return {
            **reference,
            "deploy_model": deploy,
            "checkpoint": stage.outcome["artifacts"].get("checkpoint"),
        }

    def _attempt(self, plan_id: str, number: int) -> Attempt:
        attempts = self._store.attempts(plan_id)
        if not 1 <= number <= len(attempts):
            raise NotFoundError(
                "unknown_attempt",
                f"Plan {plan_id} has no attempt {number}",
                {"plan_id": plan_id, "attempt": number},
            )
        return attempts[number - 1]

    def _stage(self, plan_id: str, attempt: int, gear: Gear) -> Stage:
        for stage in self._store.stages(plan_id):
            if (stage.attempt, stage.gear) == (attempt, gear):
                return stage
        raise NotFoundError(
            "unknown_stage",
            f"Attempt {attempt} has no {gear.value} gear stage",
            {"attempt": attempt, "stage": gear.value},
        )

    def _brief(self, plan: Plan) -> dict[str, Any]:
        brief = {
            "plan_id": plan.plan_id,
            "status": plan.status.value,
            "next": ("command" if self._store.pending_commands(plan.plan_id) else _next_action(plan.status)),
            "task": plan.spec["source_task"]["task"],
            "revision": plan.revision,
        }
        if plan.parent_plan_id is not None:
            brief["parent_plan_id"] = plan.parent_plan_id
        if _waits_to_resume(plan):  # its gap analysis was rate-limited: the scheduler resumes it
            brief["resume_at"] = _timestamp(plan.auto_resume_at)
        replaced_by = self._store.replaced_by(plan.plan_id)
        if replaced_by is not None:
            brief["replaced_by"] = replaced_by
        return brief

    def _view(self, plan: Plan) -> dict[str, Any]:
        attempts = self._store.attempts(plan.plan_id)
        stages = self._loop_stages(plan.plan_id)
        gears = plan.spec["gears"]
        view = {
            **self._brief(plan),
            **self._execution_facts(plan),
            "reason": plan.reason,
            # when the plan executor started it (shifted past any time it spent failed)
            "started_at": None if plan.started_at is None else _timestamp(plan.started_at),
            # the user requests the plan came from (plans created before it was kept have none)
            "request_trace": plan.spec.get("trace"),
            "targets": targets(gears),
            "workflow": self._workflow_view(plan),
            "budget": self._budget_view(plan, len(attempts)),
            "attempts": [
                {
                    **_attempt_view(attempt, stages),
                    "methods": self._methods_view(
                        self._data_gear_methods(plan.plan_id, stages, attempt.number)
                    ),
                }
                for attempt in attempts
            ],
            "active": None,
            "commands": [
                {
                    "command_id": command.command_id,
                    "kind": command.kind.value,
                    "text": command.text,
                    "created_at": _timestamp(command.created_at),
                }
                for command in self._store.pending_commands(plan.plan_id)
            ],
        }
        if plan.status is LoopStatus.AWAITING_DECISION:
            due = self._model_gear_due(plan)
            if due is not None:  # the decision the service allows next: the Model Gear
                view["model_gear_due"] = due
        if self._ports.segments is not None:
            segments = self._store.segments(plan.plan_id)
            view["segments"] = [_segment_view(segment) for segment in segments]
            if segments and not segments[-1].status.terminal:
                running = segments[-1]
                view["active"] = {"attempt": running.attempt, "segment": running.name}
                progress = self._ports.segments.progress(running.job_id)
                if progress is not None:
                    view["active"]["progress"] = dict(progress)
        scoring = [stage for stage in self._store.stages(plan.plan_id) if stage.gear is Gear.BENCHMARK]
        if scoring and scoring[0].status is StageStatus.RUNNING:  # its steps, never what it measured
            steps = self._store.steps(scoring[0])
            view["active"] = {
                "attempt": scoring[0].attempt,
                "stage": scoring[0].gear.value,
                "steps": [{"step": step.name, "status": step.status.value} for step in steps],
            }
        elif stages and stages[-1].status is StageStatus.RUNNING:
            view["active"] = {
                "attempt": stages[-1].attempt,
                "stage": stages[-1].gear.value,
                "steps": [
                    {"step": step.name, "status": step.status.value} for step in self._store.steps(stages[-1])
                ],
            }
            progress = self._runner.progress(stages[-1])
            if progress is not None:
                view["active"]["progress"] = dict(progress)
        return view

    def _budget_view(self, plan: Plan, teachers_used: int) -> dict[str, Any]:
        """The plan's limits and what it used: teachers, GPU-hours (``gpu_hours``, ``gpu_hours_used``),
        the GPUs the GPU-hours count (``_gpu_count``), its maximum runtime (``wall_clock_s``, when it has
        one) and the seconds left of it once it started (``seconds_left``)."""
        budget = {
            "max_teachers": plan.max_teachers,
            "teachers_used": teachers_used,
            "gpu_hours": plan.spec["budget"]["gpu_hours"],
            "gpu_hours_used": self._store.gpu_seconds(plan.plan_id) / SECONDS_PER_HOUR,
            **_gpu_count(plan),
        }
        if plan.spec["budget"].get("wall_clock_s") is not None:
            budget["wall_clock_s"] = plan.spec["budget"]["wall_clock_s"]
        if plan.deadline is not None:
            budget["seconds_left"] = max(0, round(plan.deadline - self._ports.clock()))
        return budget

    def _stage_detail(self, stage: Stage) -> dict[str, Any]:
        steps = [
            {
                "step": step.name,
                "status": step.status.value,
                "error": step.error,
                "error_code": step.error_code,
                "error_details": step.error_details,
                "output": step.job.get("output") if step.job else None,
                "gpu_seconds": step.gpu_seconds,
            }
            for step in self._store.steps(stage)
        ]
        return {
            "stage": stage.gear.value,
            "status": stage.status.value,
            "outcome": stage.outcome,
            "judgment": stage.judgment,
            "steps": steps,
        }


def _reason(error: KhaiError) -> dict[str, Any]:
    """Why ``error`` refused a call, as log fields: its ``error_code``, its message (``reason``), each
    of the ``issues`` it lists and its other ``details``. A refused task's ``defaults_applied`` is
    left out: what the defaults filled in is not why it was refused."""
    shown = {key: value for key, value in error.detail.items() if key not in ("issues", "defaults_applied")}
    return {
        "error_code": error.code,
        "reason": error.message,
        "issues": error.detail.get("issues"),
        "details": shown or None,
    }


def _log_file_lines(log: Path, offset: int) -> Iterator[str]:
    """The lines of the gateway log ``log`` from byte ``offset`` on (a partial first line skipped)."""
    with log.open("rb") as stream:
        if offset:
            stream.seek(offset)
            stream.readline()  # a partial line
        for raw in stream:
            yield raw.decode("utf-8", "replace").rstrip("\r\n")


# A gateway log line as ``harness/logs.py`` writes it: ``TextFormatter``'s ``time level logger [thread]
# event key=value…`` (each value bare, or JSON when it has a space or a quote, or is not a string), or
# ``JsonFormatter``'s one object (``message``: the event, its fields beside it).
_TEXT_RECORD = re.compile(
    r"(?P<time>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\S* "
    r"(?P<level>[A-Z]+) (?P<logger>\S+) \[[^\]]*\] (?P<event>\S+)"
)
_TEXT_FIELD = re.compile(r"\s+([A-Za-z_]\w*)=")
_BARE_VALUE = re.compile(r"\S*")
_JSON_RECORD_KEYS = frozenset({"time", "level", "logger", "thread", "message", "exception"})
_JSON = json.JSONDecoder()


def _log_record(line: str) -> dict[str, Any] | None:
    """One gateway log line as ``{time, level, logger, event, fields}``, from either format the gateway
    writes (``_TEXT_RECORD``); None for a line of neither (a traceback's)."""
    if line.startswith("{"):
        try:
            entry = json.loads(line)
        except ValueError:
            return None
        if not isinstance(entry, dict) or not isinstance(entry.get("message"), str):
            return None
        head = {key: entry.get(key) for key in ("time", "level", "logger")}
        fields = {key: value for key, value in entry.items() if key not in _JSON_RECORD_KEYS}
        return {**head, "event": entry["message"], "fields": fields}
    head = _TEXT_RECORD.match(line)
    if head is None:
        return None
    return {**head.groupdict(), "fields": _text_fields(line, head.end())}


def _text_fields(line: str, position: int) -> dict[str, Any]:
    """The ``key=value`` fields of a text log line from ``position``: a value JSON when it parses as a
    whole word or more, else the bare word."""
    fields: dict[str, Any] = {}
    while (field := _TEXT_FIELD.match(line, position)) is not None:
        start = field.end()
        try:
            value, position = _JSON.raw_decode(line, start)
        except ValueError:
            position = start
        if position == start or (position < len(line) and not line[position].isspace()):
            bare = _BARE_VALUE.match(line, start)
            value, position = bare.group(), bare.end()
        fields[field.group(1)] = value
    return fields


_MISSING = object()
ABSENT = "(absent)"  # a value a draft's task lacks, as given or as completed


def _refusal(record: Mapping[str, Any], drafts: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """A refusal line's evidence: when (``time``) and what (``event``) was refused, why
    (``REFUSAL_FIELDS``) and the blocks of the task or change it was given that its issues name (all of
    it when they name none). When that task is one of ``drafts`` (the conversation's earlier
    ``task.drafted`` lines), as given or as completed: ``from_draft``, the draft's time and digest, which
    of its tasks was refused (``refused``: ``given`` or ``completed``) and what the draft changed from
    the task it was given in those blocks (``changed``: each ``path``, ``given`` and ``completed``
    value, ``(absent)`` where one lacks it; at most ``CHANGES_SHOWN``, ``more_changes`` counts the
    rest)."""
    fields = record["fields"]
    found = {"time": record["time"], "event": record["event"]}
    found.update((key, fields[key]) for key in REFUSAL_FIELDS if key in fields)
    kind = next((key for key in ("task", "change") if key in fields), None)
    if kind is None:
        return found
    task = fields[kind]
    named = _named_blocks(fields.get("issues"), task)
    found[kind] = {key: task[key] for key in named} if named else task
    made = (draft for draft in reversed(list(drafts)) if task in _draft_tasks(draft))
    draft = next(made, None)
    if kind == "task" and draft is not None:
        given, completed = draft["fields"].get("task"), draft["fields"].get("completed")
        changed = [
            change for change in _changes(given, completed) if not named or _block(change["path"]) in named
        ]
        found["from_draft"] = {
            "time": draft["time"],
            "digest": draft["fields"].get("digest"),
            "refused": "completed" if task == completed else "given",
            "changed": changed[:CHANGES_SHOWN],
        }
        if len(changed) > CHANGES_SHOWN:
            found["from_draft"]["more_changes"] = len(changed) - CHANGES_SHOWN
    return found


def _named_blocks(issues: Any, task: Any) -> list[str]:
    """The top-level blocks of ``task`` that a refusal's ``issues`` name (``model`` in ``model: Value
    error, …``, ``kpi`` in ``kpi/objectives/0: …``; not ``model`` in ``methods/…/params/model``)."""
    if not isinstance(task, Mapping) or not isinstance(issues, list):
        return []
    text = "\n".join(str(issue) for issue in issues)
    return [key for key in task if re.search(rf"(?<![\w./-]){re.escape(str(key))}(?=[/:.\[\s,]|$)", text)]


def _default_runtime(plan: Plan) -> bool:
    """Whether the plan's maximum runtime (``budget.wall_clock_s``) is a default's, not the user's
    (``execution_constraints.runtime.source``, recorded when the plan was compiled)."""
    runtime = (plan.spec.get("execution_constraints") or {}).get("runtime") or {}
    return runtime.get("source") == FROM_DEFAULT


def _budget_counts_gpus(plan: Plan) -> bool:
    """Whether the plan's GPU-hour budget counts each GPU its gear containers get (GPUs x hours), as the
    budget it was approved with says (``execution_constraints.budget.multiplied_by_gpu_count``); a plan
    approved before that counts its Jobs' wall time."""
    budget = (plan.spec.get("execution_constraints") or {}).get("budget") or {}
    return budget.get("multiplied_by_gpu_count") is True


def _gpu_count(plan: Plan) -> dict[str, Any]:
    """The GPUs the plan's GPU-hours count, as approved (``execution_constraints.budget``): ``gpu_count``
    (None while not known: every GPU of a worker not chosen yet) and its ``gpu_count_basis``; nothing for a
    plan approved before its GPU-hours counted GPUs."""
    if not _budget_counts_gpus(plan):
        return {}
    budget = plan.spec["execution_constraints"]["budget"]
    return {"gpu_count": budget.get("gpu_count"), "gpu_count_basis": budget.get("gpu_count_basis")}


def _gpu_devices(task: Mapping[str, Any]) -> tuple[int, ...] | None:
    """The GPUs (host indexes) the task's gear containers get; None: every GPU."""
    devices = task.get("gpu_devices")
    return tuple(devices) if devices else None


def _refuse_changed_checkpoint(draft: Mapping[str, Any], spec: Mapping[str, Any]) -> None:
    """Refuse to create an approved plan whose own checkpoint file (``summary.start_checkpoint``) is no
    longer the one its proposal showed: its sha256 changed since (``checkpoint_changed``; propose again).
    """
    shown = (draft.get("summary") or {}).get("start_checkpoint")
    pinned = spec["gears"]["model"]["checkpoint"]
    if shown is not None and shown["sha256"] != pinned["sha256"]:
        now = {"uri": pinned["uri"], "sha256": pinned["sha256"]}
        raise ConflictError(
            CHECKPOINT_CHANGED,
            f"The checkpoint {pinned['uri']} changed since the plan was proposed (its sha256 was"
            f" {shown['sha256']}, it is {pinned['sha256']}); propose the plan again",
            {"proposed": dict(shown), "now": now},
        )


def _with_proposed_gpu(proposal: Proposal) -> Any:
    """The proposal's task with the GPU type its draft gave it (``PlanCompiler``'s default: the first
    registered worker's), so the plan runs on the GPU the user approved even when the workers registered
    since changed which one is first. Compiling it checks that a registered worker still has it
    (``gpu_type_unavailable`` otherwise)."""
    task, proposed = proposal.task, (proposal.draft.get("task") or {}).get("gpu_type")
    if isinstance(task, Mapping) and proposed is not None and task.get("gpu_type") is None:
        return {**task, "gpu_type": proposed}
    return task


def _draft_tasks(draft: Mapping[str, Any]) -> tuple[Any, Any]:
    """A ``task.drafted`` line's task as completed and as given."""
    return draft["fields"].get("completed"), draft["fields"].get("task")


def _block(path: str) -> str:
    """A ``_changes`` path's top-level block (``model`` of ``model.id``, ``kpi`` of ``kpi.objectives[0]``)."""
    return re.split(r"[.\[]", path, maxsplit=1)[0]


def _changes(given: Any, completed: Any, path: str = "") -> list[dict[str, Any]]:
    """Where ``completed`` differs from ``given`` (a draft's task as given and as completed), value by
    value: ``{path, given, completed}``, ``(absent)`` for a value one of them lacks."""
    if isinstance(given, Mapping) and isinstance(completed, Mapping):
        keys = [*given, *(key for key in completed if key not in given)]
        return [
            change
            for key in keys
            for change in _changes(
                given.get(key, _MISSING), completed.get(key, _MISSING), f"{path}.{key}" if path else str(key)
            )
        ]
    if isinstance(given, list) and isinstance(completed, list) and len(given) == len(completed):
        return [
            change
            for index, (mine, theirs) in enumerate(zip(given, completed))
            for change in _changes(mine, theirs, f"{path}[{index}]")
        ]
    if given == completed:
        return []
    shown = {"given": given, "completed": completed}
    return [{"path": path, **{key: ABSENT if value is _MISSING else value for key, value in shown.items()}}]


def _timestamp(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _judgment_issues(latest: Stage, judgment: Mapping[str, Any]) -> list[str]:
    if (judgment["attempt"], judgment["stage"]) != (latest.attempt, latest.gear.value):
        return [f"judge the latest stage: attempt {latest.attempt}, stage {latest.gear.value}"]
    extracted = latest.outcome["targets"]
    if set(judgment["targets"]) != set(extracted):
        return [f"targets: judge exactly the targets {sorted(extracted)}"]
    issues = []
    for name, target in judgment["targets"].items():
        value = extracted[name]["value"]
        if value is None and (target["value"] is not None or target["met"]):
            issues.append(f"targets/{name}: no value was reported, so value must be null and met false")
        elif value is not None and (
            target["value"] is None or not math.isclose(target["value"], value, rel_tol=VALUE_TOLERANCE)
        ):
            issues.append(f"targets/{name}: value must be the extracted {value}")
        elif (issue := _met_issue(name, target["met"], extracted[name])) is not None:
            issues.append(issue)
    return issues


def _met_issue(name: str, judged: bool, target: Mapping[str, Any]) -> str | None:
    """The issue when the judged ``met`` disagrees with the extracted ``target``, else None."""
    met = meets(target["value"], target)
    if judged == met:
        return None
    reaches = "meets" if met else "does not meet"
    threshold = f"{bound(target['direction'])} {target['target']}"
    return f"targets/{name}: {target['value']} {reaches} {threshold}, so met must be {str(met).lower()}"


def _attempt_view(attempt: Attempt, stages: list[Stage]) -> dict[str, Any]:
    own = [stage for stage in stages if stage.attempt == attempt.number]
    return {
        "attempt": attempt.number,
        "model": attempt.model_id,
        "revision": attempt.revision,
        "reason": attempt.reason,
        "stages": [_stage_view(stage) for stage in own],
    }


def _decision_fields(decision: Mapping[str, Any]) -> dict[str, Any]:
    """The judgment and reason of a decision, as recorded in the plan revision."""
    return {"judgment": decision["judgment"], "reason": decision["reason"]}


def _values(outcome: Mapping[str, Any] | None) -> dict[str, Any]:
    """Each target's extracted value from a stage outcome."""
    return {name: target["value"] for name, target in (outcome or {}).get("targets", {}).items()}


def _stage_view(stage: Stage) -> dict[str, Any]:
    values = _values(stage.outcome)
    view = {
        "stage": stage.gear.value,
        "status": stage.status.value,
        "values": values,
        "judgment": stage.judgment,
    }
    if stage.outcome and stage.outcome["artifacts"].get("student"):
        view["student"] = stage.outcome["artifacts"]["student"]
    return view


def _local_file(location: Any) -> Path | None:
    """The local file a checkpoint location names (a ``file:`` URI or a path), if it exists."""
    if not isinstance(location, str):
        return None
    path = Path(urlparse(location).path) if location.startswith("file:") else Path(location)
    return path if path.is_file() else None


def _mined_summary(directory: Path, files: Mapping[str, str]) -> dict[str, Any] | None:
    """What a mining-only plan mined, from its delivered ``mined_selection.json``: the ``count`` of pool
    samples, ``by_kind`` (per failure kind routed to mining: its failures and their proxy samples) and
    the files holding the samples; None when the plan delivered no selection."""
    selection = _delivered_json(directory, files.get("mined_selection"))
    if selection is None:
        return None
    return {
        "count": selection.get("count"),
        "by_kind": list(selection.get("by_kind") or []),
        "selection": files["mined_selection"],
        **({"samples": files["mined_samples"]} if "mined_samples" in files else {}),
    }


def _delivered_json(directory: Path, name: str | None) -> Mapping[str, Any] | None:
    """The JSON object the delivery folder holds at ``name`` (its path there), or None when there is none
    or it does not read as one."""
    if not name:
        return None
    try:
        document = json.loads((directory / name).read_text())
    except (OSError, ValueError):
        return None
    return document if isinstance(document, Mapping) else None


def _measured(stages: Sequence[Stage], card: Mapping[str, Any] | None) -> dict[str, Any]:
    """The metrics the delivered stage measured (``card``'s ``from``; without a card, the latest stage
    that measured any): those of its step that gave the KPI's value, else of its last step that
    measured anything, as the stage outcome keeps them (``limits.report_metrics``)."""
    delivered = (card or {}).get("from")
    for stage in reversed(stages):
        if delivered and (stage.attempt, stage.gear.value) != (delivered["attempt"], delivered["stage"]):
            continue
        outcome = stage.outcome or {}
        steps = [step for step in outcome.get("steps") or () if step.get("metrics")]
        if steps:
            gave_kpi = ((outcome.get("targets") or {}).get(ACCURACY) or {}).get("step")
            return dict(next((step for step in steps if step["step"] == gave_kpi), steps[-1])["metrics"])
    return {}


def _deliver_files(directory: Path, artifacts: Mapping[str, Any]) -> dict[str, str]:
    """Copy what the delivered stage made besides its checkpoint into the delivery folder: its training's
    files under ``training/``, its gap report as ``gap_report.json`` and, for a mining-only plan, what it
    mined as ``mined_selection.json`` and the mined pool rows as ``mined_samples.jsonl``
    (``DELIVERY_FILES``); name -> path in the folder of each one that is a local file."""
    files = {}
    for name, location in sorted(artifacts.items()):
        source = _local_file(location)
        if source is None:
            continue
        target = directory / DELIVERY_FILES.get(name, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        files[name] = str(target.relative_to(directory))
    return files


def _sha256(path: Path) -> str:
    digest_ = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest_.update(block)
    return digest_.hexdigest()


def _segment_view(segment: Segment) -> dict[str, Any]:
    """A segment as a plan's status shows it: ``attempt_gpu_hours`` is the GPU time its attempt had used
    by its end (or so far), so a segment's own is the difference from the one before it."""
    view = {
        "segment": segment.name,
        "attempt": segment.attempt,
        "status": segment.status.value,
        "attempt_gpu_hours": round(segment.gpu_seconds / SECONDS_PER_HOUR, 3),
    }
    if segment.digest is not None:
        view["digest"] = segment.digest
    return view


def _next_action(status: LoopStatus) -> str:
    if status is LoopStatus.AWAITING_DECISION:
        return "decide"
    if status is LoopStatus.QUEUED:
        return "queued"
    return "done" if status.terminal else "wait"


def _stage_ended_reason(stage: Stage) -> str:
    """Why a plan waits after a stage ended without running out of a budget."""
    return f"attempt {stage.attempt} {stage.gear.value} gear {stage.status.value}"


def _card_target(target: Mapping[str, Any], judged: Mapping[str, Any]) -> dict[str, Any]:
    """A target as the model card shows it: the judged value and whether it met the target, null
    for a target not given (the plan reports what it measured)."""
    shown = {**target, "met": False, **judged}
    return {**shown, "met": None} if target["target"] is None else shown


def _failed_steps(outcome: Mapping[str, Any]) -> str:
    """``<step> failed: <error>`` for each step of a stage's outcome that has an error (capped at
    ``limits.report_error_chars`` by ``extract``), joined; empty when none says why."""
    failed = [step for step in outcome.get("steps", []) if step.get("error")]
    return "; ".join(f"{step['step']} failed: {step['error']}" for step in failed)


def _rate_limited_failure(steps: list[StepRecord]) -> str | None:
    """The error of a step failed with ``vlm_rate_limited`` (its gap analysis' VLM endpoint still
    rate-limited it after its retries), or None."""
    for step in steps:
        if step.status is StepStatus.FAILED and step.error_code == RATE_LIMITED:
            return step.error or "the VLM endpoint of the gap analysis rate-limited it (HTTP 429)"
    return None


def _settings(config: Mapping[str, Any], prefix: str = "") -> list[tuple[str, Any]]:
    """Each setting of a nested ``config`` as (its dotted path, its value)."""
    found = []
    for key, value in config.items():
        path = f"{prefix}{key}"
        found.extend(_settings(value, f"{path}.") if isinstance(value, Mapping) else [(path, value)])
    return found


def _worker_stopped_failure(steps: list[StepRecord]) -> str | None:
    """The error of a step failed with ``worker_accounting_unavailable`` (its worker stopped its Job when
    the worker's accounting database was unavailable), or None."""
    for step in steps:
        if step.status is StepStatus.FAILED and step.error_code == WORKER_STOPPED:
            return step.error or "its worker stopped it: the worker's accounting database was unavailable"
    return None


def _killed_failure(steps: list[StepRecord]) -> str | None:
    """The error of a step failed with ``job_killed`` (its Job's host killed it, most often out of
    memory) and what to do, or None."""
    for step in steps:
        if step.status is StepStatus.FAILED and killed_job(step.error_code, step.error):
            error = step.error or "its Job's host killed it"
            return f"{error}; free memory on the worker's host, then ask KHAI to resume the plan"
    return None


def _waits_to_resume(plan: Plan) -> bool:
    """Whether ``plan`` failed and the plan scheduler resumes it by itself."""
    return plan.status is LoopStatus.FAILED and plan.auto_resume_at is not None


def _deft_change_text(change: Mapping[str, Mapping[str, Any]]) -> str:
    """Why a proposal cannot be approved as it is (``CvService._deft_profile_change``)."""

    def named(profile: Mapping[str, Any]) -> str:
        if not profile.get("model"):
            return "none"
        return f"{profile['model']} at {profile.get('base_url') or 'no URL'}"

    return (
        f"The DEFT VLM changed since this plan was proposed (proposed with {named(change['proposed'])};"
        f" /model deft is now {named(change['current'])}). Propose the plan again, so it uses the"
        " current DEFT VLM, and show the new proposal before approval."
    )


def _same_profile(recorded: Mapping[str, Any], current: Mapping[str, Any]) -> bool:
    """Whether two DEFT profiles (``model``, ``base_url``, ``api_key_env``) are the same; a trailing
    slash of the base URL does not count."""
    return (
        recorded.get("model") == current.get("model")
        and str(recorded.get("base_url") or "").rstrip("/") == str(current.get("base_url") or "").rstrip("/")
        and recorded.get("api_key_env") == current.get("api_key_env")
    )


def _preflight_failure(steps: list[StepRecord]) -> str | None:
    """The report of the worker's failed preflight check (the error of a step failed with
    ``worker_preflight_failed``), or None."""
    for step in steps:
        if step.status is StepStatus.FAILED and step.error_code == PREFLIGHT_FAILED:
            return step.error or "the worker failed its preflight check"
    return None


def _target_text(target: Mapping[str, Any]) -> str:
    return "no target" if target["target"] is None else f"target {_number(target['target'])}"


def _progress_summary(stage: Stage, model_id: str) -> str:
    """One line about an ended stage: its teacher and status, each target's value against its
    target, and the failed steps' errors."""
    outcome = stage.outcome or {}
    parts = [f"attempt {stage.attempt} {stage.gear.value} gear ({model_id}) {stage.status.value}"]
    measured = [
        f"{target['metric']}"
        f" {'not measured' if target['value'] is None else _number(target['value'])}"
        f" ({_target_text(target)})"
        for target in outcome.get("targets", {}).values()
    ]
    if measured:
        parts.append(", ".join(measured))
    failed = _failed_steps(outcome)
    if failed:
        parts.append(failed)
    return "; ".join(parts)


def _number(value: Any) -> str:
    return f"{value:.4g}" if isinstance(value, float) else str(value)


def _overdue_summary(plan: Plan, stage: Stage, waited: float) -> str:
    """One line about a late decision: how long, after which stage, and why the plan waits when
    that is more than the stage ending (a budget ran out)."""
    text = (
        f"the plan has waited {_duration(waited)} for the plan supervisor's decision after"
        f" attempt {stage.attempt}'s {stage.gear.value} gear ended"
    )
    return text if plan.reason == _stage_ended_reason(stage) else f"{text} ({plan.reason})"


def _duration(seconds: float) -> str:
    """``45 s`` under two minutes, ``12 min`` under two hours, else ``3.5 h``."""
    if seconds < 120:
        return f"{round(seconds)} s"
    if seconds < 7200:
        return f"{round(seconds / 60)} min"
    return f"{seconds / 3600:.1f} h"
