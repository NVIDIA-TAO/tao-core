# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The constants of the KHAI CV service and the JSON Schemas of its actions.

The constants are the names of a delivery's files, the lease, the limits and the texts the user
is told (``REPORT_TEXTS``). The schemas are those of what an action is given: a judgment, each
decision of the plan supervisor (propose, next-stage, finish), the answer to a stage's decision, a
plan command, a change of a plan's task and an agent's report; and ``REVISION_SCHEMA``, a plan
revision with the decision recorded in it.
"""

from khai.core.cv.vocab import ErrorCode
from khai.harness.agents.decision_provenance import PROVENANCE_SCHEMA
from khai.harness.cv.gears import DRAFT_SCHEMA
from khai.harness.cv.loop.layout import DELIVERY_DIR, GAP_REPORT_FILE, MODEL_CARD  # noqa: F401 — re-exported
from khai.harness.cv.loop.records import CommandKind, LoopStatus
from khai.harness.cv.schema import TEXT_SCHEMA
from khai.harness.cv.task import PLAN_SPEC_SCHEMA

QUEUED_REASON = "waiting for the plan executor"
MODEL_SUFFIX = ".model"
LEASE_SECONDS = 120.0
MAX_FACTS_PLANS = 20  # plans one ``plan_facts`` call reads
PLAN_IDS_SCHEMA = {
    "type": "array",
    "minItems": 1,
    "maxItems": MAX_FACTS_PLANS,
    "uniqueItems": True,
    "items": {"type": "string", "minLength": 1},
}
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
        "Plan {plan_id} has failed before any training ran: its worker did not pass the preflight"
        " check, the gateway could not read one of its input files or its data could not be"
        " staged, so the plan stopped and nothing more runs. The raw error says what to fix; once"
        " it is fixed, the user can resume the plan, which continues where it stopped."
    ),
    # The end of a plan that judges no candidate whose workflow step failed (it does not resume).
    "step_failed": (
        "Plan {plan_id} has failed: a step of its workflow failed, so the plan stopped and nothing"
        " more runs. The raw error says why; once what it names is fixed, the user can ask KHAI for"
        " a new plan."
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
    # The end of a plan whose Job its worker stopped when its accounting database failed: it resumes
    # by itself.
    "worker_stopped": (
        "Plan {plan_id} has failed for now: its worker stopped its Jobs because the worker's accounting"
        " database was unavailable (most often the disk stalled), and the worker restarts. Nothing runs"
        " until the plan resumes by itself at {resume_at} (automatic resume {number} of {most}), checks"
        " its worker again and continues where it stopped. Until then the user can resume it at once,"
        " or stop it."
    ),
    # The same end once the automatic resumes are used up.
    "worker_stopped_final": (
        "Plan {plan_id} has failed: its worker stopped its Jobs again because the worker's accounting"
        " database was unavailable, after {most} automatic resumes, so the plan stopped and nothing"
        " more runs. Once the worker's disk keeps up (see the worker's log: System health), the user"
        " can resume the plan, which continues where it stopped."
    ),
    # The end of a plan its rate-limited gap analysis failed, which resumes by itself.
    "rate_limited": (
        "Plan {plan_id} has failed for now: the VLM endpoint of its gap analysis still rate-limited it"
        " (HTTP 429) after every retry, so nothing runs until it resumes by itself at {resume_at}"
        " (automatic resume {number} of {most}) and continues where it stopped. Until then the user"
        " can resume it at once, or stop it."
    ),
    # The same end once the automatic resumes are used up.
    "rate_limited_final": (
        "Plan {plan_id} has failed: the VLM endpoint of its gap analysis still rate-limited it"
        " (HTTP 429) after every retry and {most} automatic resumes, so the plan stopped and nothing"
        " more runs. Once the endpoint accepts requests again, the user can resume the plan, which"
        " continues where it stopped."
    ),
}
PREFLIGHT_FAILED = ErrorCode.WORKER_PREFLIGHT_FAILED.value  # a step's error code that fails its plan
# A step's error code that fails its plan until the plan scheduler resumes it by itself.
RATE_LIMITED = ErrorCode.VLM_RATE_LIMITED.value
# A step's error code that fails its plan until the user resumes it: its Job's host killed it (out of memory).
JOB_KILLED = ErrorCode.JOB_KILLED.value
# A step's error code that fails its plan until the plan scheduler resumes it by itself: its worker
# stopped its Job when the worker's accounting database was unavailable.
WORKER_STOPPED = ErrorCode.WORKER_ACCOUNTING_UNAVAILABLE.value
# A step's error codes that fail its plan, resumable: the plan stops before any training ran and
# `plan-resume` continues it where it stopped (``site/preflight.py`` keeps the same set for the
# gear sessions, which cannot import this module).
PLAN_FAILING_CODES = frozenset(
    {
        PREFLIGHT_FAILED,
        ErrorCode.SITE_INPUT_UNREADABLE.value,
        ErrorCode.SITE_INPUT_INVALID.value,
        RATE_LIMITED,
        JOB_KILLED,
        WORKER_STOPPED,
    }
)
RATE_LIMIT_RESUME_SECONDS = 600.0
WORKER_STOPPED_RESUME_SECONDS = 300.0
MAX_AUTO_RESUMES = 3
# How long a plan may wait for the plan supervisor's decision after a stage ended before the user is
# told (once per stage).
DECISION_OVERDUE_SECONDS = 600.0
MAX_AGENT_RUNS = 50
VALUE_TOLERANCE = 1e-6
DECISION_KINDS = (LoopStatus.CANDIDATE_FOUND.value, LoopStatus.EXHAUSTED.value)
# What a plan's status says when its request gives nothing to judge a stage against.
NO_TARGET = (
    "The request has no KPI target or guard: once a stage succeeded there is nothing left to meet. "
    "Finish with candidate_found naming that stage (the judgment's targets are {}); another "
    "model would have nothing to improve."
)
# What a plan's status says when its latest stage left something unmet that no offered gear addresses.
UNADDRESSED = "no installed gear addresses {kind}: {metrics} stays unmet"

_REASON = {"type": "string", "minLength": 1, "maxLength": 1000}
_STAGE_REF = {
    "attempt": {"type": "integer", "minimum": 1},
    "stage": TEXT_SCHEMA,  # the stage's gear, by name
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
    "required": ["gears", "reason"],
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


# The next stage of the latest attempt: the gear to run, its workflow (a predefined id, a workflow
# config or one step — the request's ``workflow`` field's own shape; default: the gear's own,
# ``gear.yaml`` ``workflow``) and the settings to change (over the site's for that gear).
_WORKFLOW_VALUE = {
    "anyOf": [{"type": "string", "minLength": 1}, {"type": "object", "additionalProperties": True}]
}
_NEXT_STAGE = {"gear": TEXT_SCHEMA, "workflow": _WORKFLOW_VALUE, "settings": {"type": "object"}}
NEXT_STAGE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["gear", "reason"],
    "properties": {"judgment": JUDGMENT_SCHEMA, **_NEXT_STAGE, "reason": _REASON},
}

# An input of a follow-up change: an ``InputArtifact`` ({kind, uri, sha256?}) or a reference to the
# artifact a stage of this plan gave (``{from_stage, slot}``).
_INPUT_VALUE = {
    "anyOf": [
        {
            "type": "object",
            "additionalProperties": False,
            "required": ["kind", "uri"],
            "properties": {
                "kind": TEXT_SCHEMA,
                "uri": TEXT_SCHEMA,
                "sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
            },
        },
        {
            "type": "object",
            "additionalProperties": False,
            "required": ["from_stage", "slot"],
            "properties": {
                "from_stage": {"type": "integer", "minimum": 1},
                "slot": TEXT_SCHEMA,
            },
        },
    ]
}
# A task plan's follow-up (``propose_follow_up``): the stage to run (``workflow`` — a predefined id,
# a config or one step), its ``inputs``, ``settings`` and ``budget`` changes.
FOLLOW_UP_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["workflow"],
    "properties": {
        "workflow": _WORKFLOW_VALUE,
        "inputs": {"type": "object", "additionalProperties": _INPUT_VALUE},
        "settings": {"type": "object"},
        "budget": {
            "type": "object",
            "additionalProperties": False,
            "required": ["gpu_hours"],
            "properties": {
                "gpu_hours": {"type": "number", "exclusiveMinimum": 0},
                "wall_clock_s": {"type": "number", "exclusiveMinimum": 0},
            },
        },
    },
}

# The user's ``retry`` command for an ended plan: an optional raised budget (``gpu_hours`` is a
# new plan total) and the user's reason.
RETRY_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "budget": {
            "type": "object",
            "additionalProperties": False,
            "required": ["gpu_hours"],
            "properties": {
                "gpu_hours": {"type": "number", "exclusiveMinimum": 0},
                "wall_clock_s": {"type": "number", "exclusiveMinimum": 0},
            },
        },
        "reason": _REASON,
    },
}

DECISION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["kind", "reason"],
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
# the attempt it started (propose) or added a stage to (next-stage, with the stage's gear, workflow
# and changed settings) or the kind and the candidate to deploy (finish).
RECORDED_DECISION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["action", "reason"],
    "properties": {
        "action": {"enum": ["propose", "next-stage", "finish", "follow_up", "retry"]},
        # ``decided_by``: who made the decision — a supervisor decision carries none, the user's
        # ``retry`` command records ``user``
        "decided_by": {"enum": ["user", "supervisor"]},
        "attempt": _STAGE_REF["attempt"],
        **_NEXT_STAGE,
        "workflow_version": {"type": "integer", "minimum": 1},
        # a next-stage decision that names its own workflow config (or one step) records the
        # resolved config and its digest, so the stage resumes the same workflow
        "workflow_config": {"type": "object"},
        "workflow_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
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
        # a follow-up decision records its resolved inputs and, when the change raised it, the
        # plan's new budget
        "inputs": {"type": "object"},
        "budget": {"type": "object"},
        "judgment": JUDGMENT_SCHEMA,
        "reason": _REASON,
    },
    "allOf": [
        {
            "if": {"properties": {"action": {"const": "finish"}}},
            "then": {
                "required": ["kind", "judgment"],
                "properties": {"attempt": False, "inputs": False, "budget": False},
                "if": DECISION_SCHEMA["if"],
                "then": DECISION_SCHEMA["then"],
                "else": {"properties": {"candidate": False}},
            },
        },
        {
            "if": {"properties": {"action": {"const": "follow_up"}}},
            "then": {
                "required": ["attempt", "gear", "workflow", "inputs"],
                "properties": {"kind": False, "candidate": False, "judgment": False},
            },
            "else": {
                "properties": {"inputs": False},
                "if": {"properties": {"action": {"const": "retry"}}},
                "else": {"properties": {"budget": False}},
            },
        },
        {
            # the user's retry: no stage fields; it may carry the raised budget
            "if": {"properties": {"action": {"const": "retry"}}},
            "then": {
                "required": ["decided_by"],
                "properties": {
                    "attempt": False,
                    "gear": False,
                    "workflow": False,
                    "settings": False,
                    "workflow_version": False,
                    "workflow_config": False,
                    "workflow_sha256": False,
                    "kind": False,
                    "candidate": False,
                    "judgment": False,
                    "inputs": False,
                },
            },
        },
        {
            "if": {"properties": {"action": {"enum": ["propose", "next-stage"]}}},
            "then": {
                "required": ["attempt", "judgment"],
                "properties": {"kind": False, "candidate": False},
            },
        },
    ],
}

ANSWERED_BY = ("agent", "default")
ANSWER_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["step", "answer", "answered_by"],
    "properties": {
        "step": TEXT_SCHEMA,
        "answer": {"type": "object"},
        "answered_by": {"enum": list(ANSWERED_BY)},
        "provenance": PROVENANCE_SCHEMA,
    },
}

REVISION_SCHEMA = {"allOf": [PLAN_SPEC_SCHEMA, {"properties": {"decision": RECORDED_DECISION_SCHEMA}}]}
