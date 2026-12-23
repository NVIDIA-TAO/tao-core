# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The plan writes of the KHAI CV service: plans, plan proposals and plan revisions.

``PlanWrites`` creates a plan from a task (``create_plan``), keeps and approves an owner's plan
proposal, replaces a plan whose goal changed (``replan``), starts a queued plan with its
executor's lease (``start``, ``leased``), starts the next model the plan supervisor proposed
(``propose``) and writes every revision of a plan (``revise``: the PlanSpec with its revision
increased and the decision recorded, checked before it is stored).
"""

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from khai.core.cv.schema import workflow_id
from khai.core.cv.validation import atomic_json
from khai.core.errors import (
    BudgetExceeded,
    ConflictError,
    KhaiError,
    NotFoundError,
    ValidationError,
)
from khai.harness.cv.defaults import DATA_ROOT_FIELD
from khai.harness.cv.loop import request_trace
from khai.harness.cv.loop.layout import DELIVERY_DIR, PLAN_FILE
from khai.harness.cv.loop.records import CommandKind, LoopStatus, Plan, PlanCommand
from khai.harness.cv.loop.service.schemas import (
    ARGUMENTS_MESSAGE,
    CHANGE_SCHEMA,
    LEASE_SECONDS,
    PROPOSAL_SCHEMA,
    QUEUED_REASON,
    REPLACED_BLOCKS,
    RETRY_SCHEMA,
    REVISION_SCHEMA,
)
from khai.harness.cv.loop.service.stages import StageLifecycle, step_failed, waits_to_resume
from khai.harness.cv.loop.service.state import ServiceState, execution_facts, timestamp
from khai.harness.cv.loop.store import Proposal
from khai.harness.cv.methods import merge_stage_settings
from khai.harness.cv.runner.operations import masked_json
from khai.harness.cv.schema import digest, read_json, require_schema
from khai.harness.cv.task import (
    FROM_DEFAULT,
    INVALID_PLAN_SPEC,
    INVALID_PLAN_SPEC_MESSAGE,
    PlanHeader,
    Replan,
)
from khai.harness.cv.task_provenance import carried_fields
from khai.harness.logs import log_event

# A plan's record, written when it is created (``PLAN_FILE``, ``_write_plan_record``).
# Version 2 adds the plan's request trace (``request_trace``).
PLAN_RECORD_VERSION = 2
# The plan's request trace (``request_trace``), relative to its folder: in its delivery folder.
TRACE_PATH = f"{DELIVERY_DIR}/{request_trace.TRACE_FILE}"

# A proposal made with another DEFT profile than the gateway's now: refused at approval, flagged
# when shown.
DEFT_PROFILE_CHANGED = "deft_profile_changed"

_LOGGER = logging.getLogger(__name__)


def deft_profile_change(
    summary: Mapping[str, Any], vlm_endpoint: Mapping[str, str] | None
) -> dict[str, Any] | None:
    """The DEFT profile a proposal was made with (``summary.deft_model``, ``summary.deft_base_url``)
    and the gateway's now (``CvContext.vlm_endpoint``), ``{"proposed", "current"}`` each
    ``{model, base_url}``, when they differ (a trailing slash of the URL does not count); else None."""
    current = vlm_endpoint or {}
    proposed = {"model": summary.get("deft_model"), "base_url": summary.get("deft_base_url")}
    now = {"model": current.get("model"), "base_url": current.get("base_url")}
    if proposed["model"] == now["model"] and (
        str(proposed["base_url"] or "").rstrip("/") == str(now["base_url"] or "").rstrip("/")
    ):
        return None
    return {"proposed": proposed, "current": now}


def deft_change_text(change: Mapping[str, Mapping[str, Any]]) -> str:
    """Why a proposal cannot be approved as it is (``deft_profile_change``)."""

    def named(profile: Mapping[str, Any]) -> str:
        if not profile.get("model"):
            return "none"
        return f"{profile['model']} at {profile.get('base_url') or 'no URL'}"

    return (
        f"The DEFT VLM changed since this plan was proposed (proposed with {named(change['proposed'])};"
        f" /model deft is now {named(change['current'])}). Propose the plan again, so it uses the"
        " current DEFT VLM, and show the new proposal before approval."
    )


def _default_runtime(plan: Plan) -> bool:
    """Whether the plan's maximum runtime (``budget.wall_clock_s``) is a default's, not the user's
    (``execution_constraints.runtime.source``, recorded when the plan was compiled)."""
    runtime = (plan.spec.get("execution_constraints") or {}).get("runtime") or {}
    return runtime.get("source") == FROM_DEFAULT


def _carried_applied(draft: Mapping[str, Any], carried: Mapping[str, Any]) -> list[str]:
    """The defaults applied to ``draft`` plus the lines the stored draft of the same task
    recorded (``carried``) — a re-check of an echoed, already-completed task does not repeat
    the applied lines (a resolved device, a planner default) that produced it."""
    return list(
        dict.fromkeys(
            (draft.get("defaults_applied") or []) + (carried.get("defaults_applied") or [])
        )
    )


class PlanWrites:
    """The writes of one owner's plans; ``lifecycle`` starts, resumes and stops their stages."""

    def __init__(self, state: ServiceState, lifecycle: StageLifecycle) -> None:
        self._state = state
        self._lifecycle = lifecycle

    def create_plan(
        self,
        task: Any,
        expected_digest: str | None,
        replan: "Replan | None" = None,
        approved: Proposal | None = None,
        origin: Any = None,
        user_prompts: Sequence[Mapping[str, str]] = (),
    ) -> dict[str, Any]:
        """Compile the task into a new plan of the owner, queued for the plan executor, and store it
        with its record and request trace (``_write_plan_record``; ``replan``: the plan it replaces
        and why; ``approved``: the proposal the user approved, when the plan is one;
        ``user_prompts``: the conversation's user prompts, whose last is then the request that
        approved it; a ``replan`` comes from the change commands its parent has pending,
        ``_change_commands``). The PlanSpec names the user requests the plan came from
        (``trace``, ``request_trace.spec_trace``), and so does the result (``request_trace``, with
        the trace file's path)."""
        now = self._state.clock()
        plan_id = self._state.ports.new_plan_id()
        prompts = self._prompts_since_last_plan(plan_id, user_prompts)
        approval = user_prompts[-1] if approved is not None and user_prompts else None
        commands = self._change_commands(replan.parent_plan_id) if replan is not None else []
        trace = request_trace.spec_trace(prompts, TRACE_PATH, approved, approval, commands)
        header = PlanHeader(
            plan_id=plan_id, compiled_at=timestamp(now), replan=replan, trace=trace
        )
        spec = self._state.compiler.compile(task, expected_digest, header)
        carried = self._state.store.stored_draft(self._state.owner, spec["task_digest"])
        if carried is not None:
            spec["defaults_applied"] = _carried_applied(spec, carried)
        plan = Plan(
            plan_id=header.plan_id,
            spec=spec,
            status=LoopStatus.QUEUED,
            reason=QUEUED_REASON,
            created_at=now,
            owner=self._state.owner,
            parent_plan_id=replan.parent_plan_id if replan else None,
        )
        self._state.store.add_plan(plan)
        trace_file = self._write_plan_record(plan, prompts, approved, origin, approval, commands)
        return {
            "plan_id": plan.plan_id,
            "status": plan.status.value,
            "task": spec["source_task"],
            "defaults_applied": spec["defaults_applied"],
            "request_trace": {**spec["trace"], "file": str(trace_file)},
            **execution_facts(plan),
        }

    def _change_commands(self, plan_id: str) -> list[PlanCommand]:
        """The user's change commands the plan has pending, oldest first: what a plan that replaces it
        comes from."""
        pending = self._state.store.pending_commands(plan_id)
        return [command for command in pending if command.kind is CommandKind.CHANGE]

    def propose_plan(
        self,
        task: Any,
        expected_digest: str | None,
        origin: Any = None,
        provided: Any = None,
        texts: Any = None,
        draft_handle: Any = None,
    ) -> dict[str, Any]:
        """Keep the checked task as the owner's plan proposal, replacing the one before. The
        normal form is ``draft_handle`` — the ``{id, sha256}`` handle ``task-draft`` returned —
        whose stored draft is proposed exactly (``_propose_draft``). The full ``task`` form
        re-drafts it, classifying fields like ``task-draft`` (``provided`` unioned with what
        ``texts`` state). ``origin`` (``request_trace.ORIGIN_SCHEMA``): what the proposal came
        from — the user's request of the turn and the intent Intake handed the CV agent — which
        the plan's request trace keeps."""
        if origin is not None:
            require_schema(request_trace.ORIGIN_SCHEMA, origin, "invalid_arguments", ARGUMENTS_MESSAGE)
        if draft_handle is not None:
            return self._propose_draft(draft_handle, task, expected_digest, origin)
        if task is None:
            raise ValidationError(
                "invalid_request",
                "plan-propose takes the `draft` handle task-draft returned, or a full `task`",
                {},
            )
        draft = self._state.compiler.draft(task, provided, texts)
        if expected_digest is not None and draft["digest"] != expected_digest:
            raise ValidationError(
                "unconfirmed_task",
                "The task differs from the draft with that digest",
                {"expected_digest": draft["digest"]},
            )
        carried = self._state.store.stored_draft(self._state.owner, draft["digest"])
        if carried is not None:
            # Keep the draft-time classification: a field the service filled or resolved (a
            # default, a resolved worker device) stays ``defaulted`` though the requester
            # echoed it back or declared it ``provided`` — unless the user's messages state the
            # value: detected ``provided`` wins. One marker per field, precedence detected
            # ``provided`` > ``defaulted`` > declared ``provided`` > ``inferred``. Everything
            # else is recomputed as usual.
            kept_fields = carried.get("fields") or {}
            stated = set(self._state.compiler.detected_provided(draft["task"], texts))
            draft = {
                **draft,
                **({"draft": carried["draft"]} if carried.get("draft") else {}),
                "defaults_applied": _carried_applied(draft, carried),
                "fields": carried_fields(draft["fields"], kept_fields, stated),
            }
        proposal = Proposal(task, draft["digest"], draft, self._state.clock(), origin=origin)
        self._state.store.put_proposal(self._state.owner, proposal)
        return {**draft, "proposed": True}

    def _propose_draft(
        self, handle: Any, task: Any, expected_digest: str | None, origin: Any
    ) -> dict[str, Any]:
        """Propose the stored draft ``handle`` names, exactly as stored — the task and its field
        classification are not recomputed, so the proposal records the handle it came from. A
        ``task`` given alongside must be the stored one; ``expected_digest`` still pins it."""
        ref = handle if isinstance(handle, Mapping) else {}
        draft_id_value = ref.get("id")
        stored = (
            self._state.store.stored_draft_by_id(self._state.owner, draft_id_value)
            if isinstance(draft_id_value, str)
            else None
        )
        if stored is None:
            raise NotFoundError(
                "draft_not_found",
                f"There is no draft {draft_id_value} in this conversation: draft the task"
                " with task-draft and pass the handle it returns",
                {"draft": draft_id_value},
            )
        stored_digest, draft = stored
        task_sha256 = digest(draft["task"])
        if stored_digest != task_sha256 or ref.get("sha256") != task_sha256:
            raise ValidationError(
                "draft_changed",
                f"Draft {draft_id_value} no longer matches that task: draft it again with"
                " task-draft and pass the new handle",
                {"draft": draft_id_value, "sha256": task_sha256},
            )
        if task is not None and digest(task) != task_sha256:
            raise ValidationError(
                "invalid_request",
                f"The task differs from draft {draft_id_value}: give only the handle, or the"
                " identical task",
                {"draft": draft_id_value, "sha256": task_sha256},
            )
        if expected_digest is not None and expected_digest != task_sha256:
            raise ValidationError(
                "unconfirmed_task",
                "The task differs from the draft with that digest",
                {"expected_digest": task_sha256},
            )
        proposal = Proposal(
            draft["task"], task_sha256, draft, self._state.clock(), origin=origin
        )
        self._state.store.put_proposal(self._state.owner, proposal)
        return {**draft, "proposed": True}

    def approve_plan(
        self, origin: Any = None, user_prompts: Sequence[Mapping[str, str]] = ()
    ) -> dict[str, Any]:
        """Create the plan of the owner's proposal, then delete the proposal. A proposal made with
        another DEFT profile than the gateway's now is refused ``deft_profile_changed``."""
        stored = self._state.store.proposal(self._state.owner)
        if stored is None:
            raise NotFoundError("no_proposal", "There is no plan proposal to approve", {})
        change = deft_profile_change(stored.draft["summary"], self._state.context.vlm_endpoint)
        if change is not None:
            raise ConflictError(DEFT_PROFILE_CHANGED, deft_change_text(change), change)
        created = self.create_plan(
            stored.task, stored.digest, approved=stored, origin=origin, user_prompts=user_prompts
        )
        self._state.store.delete_proposal(self._state.owner)
        return created

    def plan_record(self, plan_id: str) -> Mapping[str, Any] | None:
        """The plan's ``plan.json`` record (``PLAN_FILE``), or None when it cannot be read."""
        path = self._state.workspace / plan_id / PLAN_FILE
        if not path.is_file():
            return None
        try:
            return read_json(path, "plan")
        except (KhaiError, OSError):
            return None

    def _write_plan_record(
        self,
        plan: Plan,
        prompts: Sequence[Mapping[str, str]],
        approved: Proposal | None = None,
        origin: Any = None,
        approval: Mapping[str, str] | None = None,
        commands: Sequence[PlanCommand] = (),
    ) -> Path:
        """The new plan's record, ``<workspace>/<plan>/plan.json`` (``PLAN_FILE``, canonical JSON
        written atomically), the evidence of what it was created to run with: how it came to be
        (``origin``: ``approved`` from a proposal, ``replan`` of another plan, or ``created``, the
        session and the request/approval message ids behind it), the
        proposal the user approved (``approved``: when it was proposed, its digest and the summary
        shown), the user's prompts that led to it (``user_prompts``: ``prompts``, those since the
        owner's plan before, ``_prompts_since_last_plan``),
        the PlanSpec (``plan``), what the PlanSpec leaves to the site, resolved now
        (``resolved``: the first teacher's CV methods with their complete params and its whole
        configuration, ``PlanCompiler.resolved``; the gateway's LLM endpoint and its gap analysis' VLM
        endpoint, without their keys; the CV defaults) and its request
        trace (``request_trace``, ``request_trace.build``: the confirmed TaskSpec with the user requests,
        the intent and the TaskSpec as the CV agent wrote it, the request that approved it, the change
        commands a replan came from). The request trace is also written to the plan's delivery folder
        (``TRACE_PATH``), and its path returned. Both are written in the plan's transaction: a plan whose
        record cannot be written is not created. Later revisions are not added to them.

        The gateway log gets the record too (``plan.approved``, or ``plan.created`` for a replan or a
        direct create): the plan as JSON, its strings' secrets masked, without the CV defaults (its
        ``plan.json`` keeps them), with where the record is."""
        if approved is not None:
            kind = "approved"
        else:
            kind = "replan" if plan.parent_plan_id is not None else "created"
        created_at = timestamp(plan.created_at)
        trace = request_trace.build(
            spec=plan.spec,
            owner=plan.owner,
            created_at=created_at,
            origin=kind,
            prompts=prompts,
            timestamp=timestamp,
            proposal=approved,
            approval=approval,
            commands=commands,
        )
        record = {
            "schema_version": PLAN_RECORD_VERSION,
            "plan_id": plan.plan_id,
            "owner": plan.owner,
            "created_at": created_at,
            "origin": self._origin_record(plan, kind, approved, origin),
            "approved": None
            if approved is None
            else {
                "proposed_at": timestamp(approved.created_at),
                "digest": approved.digest,
                "summary": approved.draft["summary"],
                **({"draft": approved.draft["draft"]} if approved.draft.get("draft") else {}),
            },
            "user_prompts": [dict(prompt) for prompt in prompts],
            "plan": plan.spec,
            "resolved": {
                **self._state.compiler.resolved(plan.spec["gears"]),
                "llm_endpoint": self._state.context.llm_endpoint,
                "vlm_endpoint": self._state.context.vlm_endpoint,
                "cv_defaults": self._state.context.defaults,
            },
            "request_trace": trace,
        }
        path = atomic_json(self._state.workspace / plan.plan_id / PLAN_FILE, record)
        trace_file = atomic_json(self._state.workspace / plan.plan_id / TRACE_PATH, trace)
        resolved = {name: value for name, value in record["resolved"].items() if name != "cv_defaults"}
        log_event(
            _LOGGER,
            "plan.approved" if kind == "approved" else "plan.created",
            plan_id=plan.plan_id,
            session_id=plan.owner,
            origin=kind,
            record=str(path),
            request_trace=str(trace_file),
            plan=masked_json({**record, "resolved": resolved}),
        )
        return trace_file

    def _prompts_since_last_plan(
        self, plan_id: str, user_prompts: Sequence[Mapping[str, str]]
    ) -> list[dict[str, str]]:
        """The prompts that led to the plan ``plan_id``: those of ``user_prompts`` (the conversation's,
        oldest first) after the latest one an earlier plan of this owner keeps in its record; all of them
        when no earlier record keeps one (the first plan, or plans recorded before prompts were)."""
        earlier = [
            other
            for other in self._state.store.plans(self._state.owner)
            if other.plan_id != plan_id
        ]
        kept: set[str] = set()
        for other in reversed(earlier):
            try:
                record = json.loads(
                    (self._state.workspace / other.plan_id / PLAN_FILE).read_bytes()
                )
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

    @staticmethod
    def _origin_record(
        plan: Plan, kind: str, approved: Proposal | None, origin: Any
    ) -> dict[str, Any]:
        """Where the plan came from: its ``kind`` (``approved``/``replan``/``created``), the
        session that owns it, ``message_id`` of the request message whose task it serves (the
        message the proposal was drafted from, or the create call's own request) and, for an
        approved proposal, ``approval_message_id`` of the message that approved it."""
        message_id = None
        request = (approved.origin or {}).get("request") if approved is not None else None
        if request is None:
            request = (origin or {}).get("request")
        if isinstance(request, Mapping):
            message_id = request.get("message_id")
        record = {"kind": kind, "session_id": plan.owner}
        if message_id is not None:
            record["message_id"] = message_id
        if approved is not None:
            approval = (origin or {}).get("request") or {}
            approval_id = approval.get("message_id") if isinstance(approval, Mapping) else None
            if approval_id is not None:
                record["approval_message_id"] = approval_id
        return record

    def replan(self, old: Plan, change: Any, reason: str) -> dict[str, Any]:
        """Create the plan that replaces ``old`` (its task with ``change`` applied) and stop ``old``
        unless it already ended."""
        require_schema(CHANGE_SCHEMA, change, "invalid_change", ARGUMENTS_MESSAGE)
        replaced_by = self._state.store.replaced_by(old.plan_id)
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
            task["budget"] = {
                key: value for key, value in task["budget"].items() if key != "wall_clock_s"
            }
        if "workflow" in change:
            task.pop("workflow_version", None)
            task.pop(workflow_id(task))  # the old workflow's settings go with it
        for block in REPLACED_BLOCKS:
            if block in change:
                task.pop(block, None)
        if DATA_ROOT_FIELD in change:
            task.pop("data")  # new data replaces every dataset
        created = self.create_plan(merge_stage_settings(task, change), None, Replan(old.plan_id, reason))
        parent_status = old.status
        if not old.status.terminal or waits_to_resume(old):
            stopped = self._lifecycle.stop(old, f"replanned as {created['plan_id']}: {reason}")
            parent_status = LoopStatus(stopped["status"])
        return {**created, "parent_plan_id": old.plan_id, "parent_status": parent_status.value}

    def retry(self, plan: Plan, retry: Mapping[str, Any]) -> dict[str, Any]:
        """Retry a plan that ended, from where it stopped — the user's ``retry`` command, which
        the plan supervisor cannot issue.

        A ``failed`` plan resumes its last stage; an ``exhausted`` one retries only with a raised
        budget (``retry {budget: {gpu_hours: <new total>}}``; without one, ``budget_exhausted``
        naming the current budget — the GPU total is what the plan ran out of; a value that is
        not a raise is ``invalid_retry``). The retry is recorded as a revision whose decision is
        ``{action: retry, decided_by: user, reason}`` with the raised budget; the attempt's
        revision is pointed at it so its raised gears' budget applies, and the last stage runs
        again from its recorded step results (``StageLifecycle.retry_plan``). ``loop_finished``
        for a plan that ended another way, ``plan_not_ended`` for one that has not ended and
        ``plan_not_resumable`` for one a failed step of its workflow ended (a plan that judges no
        candidate: it needs a new plan), ``plan_replaced`` for one a replan replaced."""
        require_schema(RETRY_SCHEMA, retry, "invalid_retry", ARGUMENTS_MESSAGE)
        if plan.status.terminal and plan.status not in (LoopStatus.FAILED, LoopStatus.EXHAUSTED):
            raise ConflictError(
                "loop_finished",
                f"The loop already ended: {plan.status.value}",
                {"status": plan.status.value},
            )
        if not plan.status.terminal:
            raise ConflictError(
                "plan_not_ended",
                f"Plan {plan.plan_id} is {plan.status.value}: a plan retries once it ended"
                " failed or exhausted",
                {"status": plan.status.value},
            )
        replaced_by = self._state.store.replaced_by(plan.plan_id)
        if replaced_by is not None:
            raise ConflictError(
                "plan_replaced",
                f"Plan {plan.plan_id} was replaced by {replaced_by}; it does not retry",
                {"replaced_by": replaced_by},
            )
        if step_failed(self._state.store, plan):
            raise ConflictError(
                "plan_not_resumable",
                f"Plan {plan.plan_id} failed on a step of its workflow: it does not resume; fix what"
                " the step's error names, then ask for a new plan",
                {"status": plan.status.value, "reason": plan.reason},
            )
        budget = retry.get("budget") or {}
        if plan.status is LoopStatus.EXHAUSTED and not budget.get("gpu_hours"):
            raise BudgetExceeded(
                "budget_exhausted",
                f"Plan {plan.plan_id} exhausted its GPU budget: retry it with a raised total"
                " ({budget: {gpu_hours: <new total>}})",
                {"budget": dict(plan.spec["budget"])},
            )
        fields = gears = None
        attempt = None
        if budget:
            gpu_hours = budget["gpu_hours"]
            current = plan.spec["budget"]["gpu_hours"]
            if gpu_hours <= current:
                raise ValidationError(
                    "invalid_retry",
                    f"A retry's gpu_hours raises the plan's budget of {current} GPU hours:"
                    f" {gpu_hours} does not",
                    {"gpu_hours": gpu_hours, "current": current},
                )
            attempt = self._state.store.attempts(plan.plan_id)[-1]
            fields = {"budget": {**plan.spec["budget"], **budget}}
            gears = {**attempt.gears, "budget": {**attempt.gears["budget"], "gpu_hours": gpu_hours}}
        decision = {
            "action": "retry",
            "decided_by": "user",
            "reason": retry.get("reason") or "the user asked to retry",
            **({"budget": dict(budget)} if budget else {}),
        }
        with self._state.store.transaction():
            plan = self.revise(plan, decision, gears=gears, fields=fields)
            if attempt is not None:
                self._state.store.update_attempt_revision(
                    plan.plan_id, attempt.number, plan.revision
                )
            return self._lifecycle.retry_plan(plan)

    def revise(
        self,
        plan: Plan,
        decision: Mapping[str, Any],
        gears: Mapping[str, Any] | None = None,
        fields: Mapping[str, Any] | None = None,
    ) -> Plan:
        """Store revision n+1 of the plan: the decision and, when there is one, the next model's
        gears (``fields``: top-level spec fields the decision changes, e.g. a follow-up's raised
        ``budget``)."""
        now = self._state.clock()
        spec = {
            **plan.spec,
            **(dict(fields) if fields else {}),
            "revision": plan.revision + 1,
            "decision": dict(decision),
            "revised_at": timestamp(now),
        }
        if gears is not None:
            spec["gears"] = dict(gears)
        require_schema(REVISION_SCHEMA, spec, INVALID_PLAN_SPEC, INVALID_PLAN_SPEC_MESSAGE)
        self._state.store.add_revision(plan.plan_id, spec, now)
        return replace(plan, spec=spec)

    def propose(self, plan_id: str, proposal: Any) -> dict[str, Any]:
        """Judge the latest stage and start the next attempt with the proposal's gears, in a new
        revision."""
        require_schema(PROPOSAL_SCHEMA, proposal, "invalid_proposal", ARGUMENTS_MESSAGE)
        plan = self._state.awaiting_decision(plan_id)
        proposal = {
            **proposal,
            "judgment": self._lifecycle.record_judgment(plan, proposal.get("judgment")),
        }
        number = len(self._state.store.attempts(plan_id)) + 1
        if number > plan.max_teachers:
            raise BudgetExceeded(
                "max_teachers_reached",
                f"All {plan.max_teachers} models are used; finish the loop",
                {"max_teachers": plan.max_teachers},
            )
        context = self._state.gears_context(plan)
        self._state.teachers.check(proposal["gears"], context)
        decision = {"action": "propose", "attempt": number, **decision_fields(proposal)}
        plan = self.revise(plan, decision, self._state.teachers.compile(proposal["gears"], context))
        stage = self._lifecycle.start_attempt(plan, proposal["reason"])
        return self._lifecycle.resume(plan, stage, f"attempt {number} started")

    def start(self, plan: Plan, executor: str) -> dict[str, Any]:
        """Set the queued plan running for ``executor``, with its lease, and start attempt 1."""
        if plan.status is not LoopStatus.QUEUED:
            raise ConflictError(
                "plan_not_queued",
                f"Plan {plan.plan_id} is {plan.status.value}, not queued",
                {"status": plan.status.value},
            )
        now = self._state.clock()
        plan = replace(
            plan,
            status=LoopStatus.RUNNING,
            reason="attempt 1 started",
            started_at=now,
            executor_id=executor,
            lease_until=now + LEASE_SECONDS,
        )
        self._state.store.update_plan(plan)
        self._lifecycle.start_attempt(plan, "initial model from the task")
        return {"plan_id": plan.plan_id, "status": plan.status.value, "attempt": 1}

    def leased(self, plan: Plan, executor: str) -> Plan:
        """The plan with ``executor``'s lease taken or renewed; refused while another holds it."""
        now = self._state.clock()
        held = plan.lease_until is not None and plan.lease_until > now
        if held and plan.executor_id != executor:
            raise ConflictError(
                "plan_leased",
                f"Plan {plan.plan_id} is driven by another plan executor",
                {"executor_id": plan.executor_id},
            )
        plan = replace(plan, executor_id=executor, lease_until=now + LEASE_SECONDS)
        self._state.store.update_plan(plan)
        return plan


def decision_fields(decision: Mapping[str, Any]) -> dict[str, Any]:
    """The judgment and reason of a decision, as recorded in the plan revision."""
    return {"judgment": decision["judgment"], "reason": decision["reason"]}
