# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The plans of a gateway: what the user, the agents and the plan threads can do with them.

A plan goes this way:

1. An agent proposes it (``propose``) and the user approves exactly what was shown (``approve``). It waits in
   the queue until the plan threads start it (``start``).
2. For each gear, KHAI first gets what it needs on this site, then the plan supervisor is woken. It writes the
   gear's workflow file, has it checked (``compile``) and starts it (``run``). KHAI drives the run
   (``khai.harness.workflow.plans.work``).
3. When a step fails in a way that KHAI cannot solve, the supervisor is woken again. It tries the step again
   or changes the file (``compile``, ``run``), ends the gear (``cancel``), ends the plan (``finish``) or asks
   the user (``ask``).
4. When nothing is left to run, KHAI scores the test set, delivers the best result and writes the report.

The user can change a plan that runs (``post_command``, ``replan``). A plan that has failed can be resumed
(``resume``). A new plan can go on from any plan that has ended (``propose`` with ``continues``). In each case
finished steps are not done again.

What is guaranteed is enforced here, whatever an agent does: a plan runs only as it was approved, each
request id counts once, only one decision at a time is taken, and a plan that has ended stays as it is.
"""

import logging
import threading
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from typing import Any

from khai.core.cv.validation import digest
from khai.core.errors import ConflictError, KhaiError, NotFoundError, ValidationError
from khai.core.workflow.names import CommandKind, PlanStatus, Reason, RunState, StepState
from khai.harness.logs import log_event
from khai.harness.masking import loggable
from khai.harness.workflow.compile import compile_workflow, joined_settings, settings_problems
from khai.harness.workflow.documents import read_yaml
from khai.harness.workflow.engine import WORKFLOW_FILE
from khai.harness.workflow.plans.domain import Header, NewPlan, PlanFacts
from khai.harness.workflow.plans.earlier import finished_work
from khai.harness.workflow.plans.parts import PREPARING, RUN_OVER, PlanParts
from khai.harness.workflow.plans.record import Source, new_prompts, write_record
from khai.harness.workflow.plans.records import (
    CODE,
    SUPERVISOR,
    USER,
    AgentReport,
    Decision,
    Plan,
    PlanCommand,
    PlanLimits,
    Proposal,
    Question,
    Refusal,
    WrittenFile,
    timestamp,
)
from khai.harness.workflow.plans.store import SavedResponse
from khai.harness.workflow.store import NewRun, RunRecord

_LOGGER = logging.getLogger(__name__)
QUEUED_REASON = "waiting for its turn"
AGREED = "agreed_settings"  # in a summary: the settings that the user has agreed to in the plan before
_GO_ON_FROM_IT = "A new plan can go on from it: propose one that continues it"


class _Call:
    """One call that changes something. A repeated call with the same request id is ``answered`` already: it
    gets the first ``response``, and nothing happens again."""

    def __init__(
        self, parts: PlanParts, owner: str, request_id: str, action: str, arguments: Mapping[str, Any]
    ) -> None:
        self._store, self._owner, self._request_id, self._action = parts.store, owner, request_id, action
        self._fingerprint = digest({"tool": action, "arguments": arguments})
        saved = self._store.response(owner, request_id)
        if saved is not None and saved.fingerprint != self._fingerprint:
            raise ConflictError(
                "idempotency_key_reused",
                "This idempotency_key was already used for another call",
                {"idempotency_key": request_id, "action": saved.action},
            )
        self.answered, self.response = saved is not None, saved.response if saved else None

    def answer(self, response: dict[str, Any]) -> dict[str, Any]:
        """Save the response, in the same transaction as what the call has changed."""
        saved = SavedResponse(self._action, self._fingerprint, response)
        self._store.add_response(self._owner, self._request_id, saved)
        return response


class PlanService:
    """The plans of ``parts``. ``owner`` is always the conversation that a plan belongs to; nobody else sees
    the plan. ``changed`` is called after each call that changed something, so the plans' driver looks at
    once."""

    def __init__(self, parts: PlanParts, *, changed: Callable[[], None] = lambda: None) -> None:
        self.parts, self.store, self.engine = parts, parts.store, parts.engine
        self.changed = changed
        self._locks: dict[str, threading.RLock] = {}

    # ---- a plan before it exists -------------------------------------------------------------------------
    def draft(self, owner: str, task: Any, continues: str | None = None) -> dict[str, Any]:
        """Complete and check a request, without keeping anything of it. The ``digest`` names exactly this
        draft, also the plan that it goes on from (``propose``)."""
        with self._refusals_kept(owner, "draft", {"task": task, **_given(continues=continues)}):
            draft = self._drafted(task, continues)[1]
            return {**draft, "digest": _digest_of(draft, continues)}

    def _drafted(self, task: Any, continues: str | None) -> tuple[Any, dict[str, Any]]:
        """The whole request, and the same complete and checked. With ``continues``, ``task`` says only what
        is different from the request of that plan, and the summary says what the new plan can take over and
        whether it would get further."""
        requests = self.parts.requests()
        if continues is None:
            return task, requests.draft(task)
        if continues in self.parts.old_plans:
            raise self._too_old(continues)
        before = self.store.plan(continues)
        self._refuse_replaced(before)
        if not before.status.ended:
            raise ConflictError(
                "plan_not_ended",
                f"The plan {continues} is {before.status}. A new plan can go on from it once it has ended."
                " Until then, the user can change the plan itself",
                {"status": before.status.value},
            )
        task, earlier = requests.changed(_as_draft(before.spec), task), self.parts.facts(before)
        draft = requests.draft(task, earlier)
        facts, warnings = requests.continued(earlier, draft)
        about = {
            "plan_id": continues,
            "status": before.status.value,
            "reason": before.reason,
            "ended_at": timestamp(before.ended_at),
            **finished_work(self.parts, before),
            **facts,
        }
        return task, _summary_with(
            draft,
            continues=about,
            **{AGREED: requests.kept_settings(before, draft)},
            warnings=[*(draft["summary"].get("warnings") or ()), *warnings],
        )

    def propose(
        self,
        owner: str,
        request_id: str,
        task: Any,
        expected_digest: str | None = None,
        origin: Mapping[str, Any] | None = None,
        continues: str | None = None,
    ) -> dict[str, Any]:
        """Complete and check a request, and keep it as the conversation's proposal, in the place of the one
        before. With ``expected_digest``, only the exact request of that draft is taken. ``origin``: the
        user's request and the intent that it came from (``trace.ORIGIN_SCHEMA``). ``continues``: a plan that
        has ended, in any conversation of this site. The new plan goes on from it, with limits of its own;
        ``task`` then says only what is different."""
        arguments = {"task": task, "digest": expected_digest, **_given(continues=continues)}
        with self._call(owner, request_id, "propose", arguments) as call:
            if call.answered:
                return call.response
            task, draft = self._drafted(task, continues)
            shown = {**draft, "digest": _digest_of(draft, continues)}
            if expected_digest is not None and shown["digest"] != expected_digest:
                raise ValidationError(
                    "unconfirmed_task",
                    "The task, or the plan that it goes on from, differs from the draft with that digest",
                    {"expected_digest": shown["digest"]},
                )
            now, about = self.store.clock(), {"origin": origin or None, "continues": continues}
            proposal = Proposal(owner, task, draft["digest"], shown, now, **about)
            with self.store.transaction():
                self.store.put_proposal(proposal)
                return call.answer({**shown, "proposed": True})

    def proposal(self, owner: str) -> dict[str, Any]:
        """What waits for the user's approval, with a warning when the site has changed so that it cannot be
        approved any more."""
        proposal = self.store.proposal(owner)
        if proposal is None:
            return {"proposal": None}
        draft = dict(proposal.draft)
        stale = self.parts.requests().stale(draft)
        if stale is not None:
            summary = draft["summary"]
            draft["summary"] = {**summary, "warnings": [*(summary.get("warnings") or ()), dict(stale)]}
        return {"proposal": {**draft, "proposed_at": timestamp(proposal.created_at)}}

    def approve(
        self, owner: str, request_id: str, prompts: Sequence[Mapping[str, str]] = ()
    ) -> dict[str, Any]:
        """Create the plan of the conversation's proposal, exactly as it was shown. ``prompts``: every request
        of the user in this conversation; the last one is the approval. A changed plan can be approved once
        the user has heard of it, which is when KHAI tells them what the supervisor did about their wish."""
        with self._call(owner, request_id, "approve", {}) as call:
            if call.answered:
                return call.response
            proposal = self.store.proposal(owner)
            if proposal is None:
                raise NotFoundError("no_proposal", "There is no plan proposal to approve", {})
            if not self._was_told(proposal):
                raise ConflictError(
                    "approval_pending",
                    "The user has not heard of this changed plan yet; KHAI tells them next. Show them the"
                    " proposal then, and wait for their approval",
                    {"plan_id": proposal.replaces["plan_id"]},
                )
            stale = self.parts.requests().stale(proposal.draft)
            if stale is not None:
                raise ConflictError(stale["code"], stale["message"], stale["details"])
            source = Source(
                self._new_prompts(owner, prompts),
                proposal,
                prompts[-1] if prompts else None,
                self._commands_of(proposal),
            )
            plan, new = self._compiled(proposal, source)
            with self.store.transaction():
                response = self._create(plan, new, source, proposal)
                self.store.drop_proposal(owner)
                return call.answer(response)

    def replan(
        self, owner: str, request_id: str, plan_id: str, change: Mapping[str, Any], reason: str
    ) -> dict[str, Any]:
        """Change a plan as the user wants it (their ``change`` command, which waits for an answer): a new
        plan takes its place, and what is done already is not done again. When the new plan only does less,
        it is created at once, with what is left of the old plan's limits. When it can cost more or does
        something new, it is a proposal that the user approves first (``approval_needed`` says why); until
        then the old plan goes on. Without such a command, nobody changes a plan."""
        arguments = {"plan_id": plan_id, "change": change, "reason": reason}
        with self._call(owner, request_id, "replan", arguments) as call:
            if call.answered:
                return call.response
            plan = self.owned(owner, plan_id)
            self._refuse_replaced(plan)
            in_hand = next(iter(self.store.commands(plan_id, pending=True)), None)
            if in_hand is None:
                raise ConflictError(
                    "no_command",
                    f"The user wants no change of the plan {plan_id} now, and only they change a plan. For a"
                    " setting that the plan does not have, ask them (ask_user)",
                    {},
                )
            if not change:
                raise ValidationError(
                    "invalid_change", "The change says nothing. Give the fields that are different now", {}
                )
            requests, waiting = self.parts.requests(), self.store.proposal(owner)
            on_top = waiting is not None and (waiting.replaces or {}).get("plan_id") == plan_id
            task = requests.changed(waiting.draft if on_top else _as_draft(plan.spec), change)
            draft = requests.draft(task, self.parts.facts(plan))
            draft = _summary_with(draft, **{AGREED: requests.kept_settings(plan, draft)})
            why = list(requests.costs_more(plan.spec, draft))
            if plan.status.ended:
                why.insert(0, f"{plan_id} has ended, so this is a new plan with a budget of its own")
            replaces = {"plan_id": plan_id, "reason": reason, "command_id": in_hand.command_id}
            proposal = Proposal(
                owner,
                task,
                draft["digest"],
                _summary_with(draft, replaces={**replaces, "approval_needed": why}),
                self.store.clock(),
                origin=in_hand.origin,
                replaces=replaces,
                continues=plan.continues,
            )
            if why:
                with self.store.transaction():
                    self.store.put_proposal(proposal)
                    return call.answer({**proposal.draft, "proposed": True, "approval_needed": why})
            source = Source(commands=self._commands_of(proposal))
            successor, new = self._compiled(proposal, source)
            successor = replace(successor, limits=self._what_is_left(plan, new.limits))
            with self.store.transaction():
                return call.answer(self._create(successor, new, source, proposal, in_hand))

    # ---- the user's wishes for a plan ----------------------------------------------------------------------
    def post_command(
        self,
        owner: str,
        request_id: str,
        plan_id: str,
        kind: CommandKind,
        text: str,
        origin: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Take in what the user wants of a plan. KHAI stops a plan at once; for a change it wakes the
        supervisor. A plan that has ended stays as it is: a new one can go on from it (``propose``)."""
        arguments = {"plan_id": plan_id, "kind": kind.value, "text": text}
        with self._call(owner, request_id, "command", arguments) as call:
            if call.answered:
                return call.response
            with self.store.transaction():
                plan = self.owned(owner, plan_id)
                self._refuse_replaced(plan)
                if plan.status.ended:
                    hint = "" if kind is CommandKind.STOP else f". {_GO_ON_FROM_IT}"
                    raise ConflictError(
                        "plan_ended",
                        f"The plan {plan_id} has ended already: {plan.status}{hint}",
                        {"status": plan.status.value},
                    )
                command = PlanCommand(
                    f"command-{_new_id()}", plan_id, kind, text, self.store.clock(), origin or None
                )
                self.store.add_command(command)
                if kind is CommandKind.STOP:
                    self._stop_for_user(plan, command)
                status = "handled" if kind is CommandKind.STOP else "pending"
                return call.answer(
                    {
                        "command_id": command.command_id,
                        "plan_id": plan_id,
                        "kind": kind.value,
                        "status": status,
                    }
                )

    def _stop_for_user(self, plan: Plan, command: PlanCommand) -> None:
        """Stop a plan with no agent in between. The user hears of it with the plan's end."""
        self.parts.end(plan, Decision(USER, "the user stopped it", PlanStatus.STOPPED, score=False))
        self.store.handle_command(command.command_id, "KHAI stops the plan and keeps what it has made.")
        self.store.tell(plan.plan_id, "handled", command.command_id)

    def answer(self, owner: str, request_id: str, plan_id: str, answer: str, agreed: bool) -> dict[str, Any]:
        """The user's answer to the supervisor's question. With ``agreed``, the settings of the question are
        part of the plan from now on. A step that has failed may be repaired again."""
        arguments = {"plan_id": plan_id, "answer": answer, "agreed": agreed}
        with self._call(owner, request_id, "answer", arguments) as call:
            if call.answered:
                return call.response
            with self.store.transaction():
                plan = self.owned(owner, plan_id)
                if plan.status is not PlanStatus.AWAITING_ANSWER:
                    raise ConflictError(
                        "no_question",
                        f"The plan {plan_id} asks nothing; it is {plan.status}",
                        {"status": plan.status.value},
                    )
                question = self.store.questions(plan_id)[-1]
                self.store.answer(question.question_id, answer, agreed)
                settings = dict(plan.settings)
                for card, values in question.settings.items() if agreed else ():
                    settings[card] = joined_settings(settings.get(card, {}), values)
                failed = self._failed_run(plan)
                if failed is not None:
                    self.engine.allow_repairs(failed.run_id)
                self.store.update(
                    plan_id,
                    status=PlanStatus.AWAITING_DECISION,
                    settings=settings,
                    reason="the user has answered the supervisor's question",
                )
                return call.answer(
                    {
                        "plan_id": plan_id,
                        "question_id": question.question_id,
                        "agreed": agreed,
                        "status": PlanStatus.AWAITING_DECISION.value,
                    }
                )

    def resume(self, owner: str, request_id: str, plan_id: str, text: str = "") -> dict[str, Any]:
        """Go on with a failed plan at the step where it stopped, with what is left of its limits. A plan that
        waits for a problem outside KHAI tries again now. ``text``: what the user wants done about the step
        that failed. The supervisor then decides about that step, instead of KHAI running it again as it
        is."""
        with self._call(owner, request_id, "resume", {"plan_id": plan_id, "text": text}) as call:
            if call.answered:
                return call.response
            with self.store.transaction():
                plan = self.owned(owner, plan_id)
                self._refuse_replaced(plan)
                waits = plan.status is PlanStatus.RUNNING and plan.retry_at is not None
                if not waits and plan.status is not PlanStatus.FAILED:
                    hint = f". {_GO_ON_FROM_IT}" if plan.status.ended else ""
                    raise ConflictError(
                        "plan_not_failed",
                        f"The plan {plan_id} is {plan.status}, so there is nothing to resume{hint}",
                        {"status": plan.status.value},
                    )
                status = self._go_on(plan, text)
                return call.answer({"plan_id": plan_id, "status": status.value})

    def _go_on(self, plan: Plan, text: str) -> PlanStatus:
        """Bring back a plan that has failed or waits. A step that failed runs again, because the user may
        have solved the problem. When the user has said what to do, or the supervisor could not repair the
        step, the supervisor decides. Between two gears, KHAI gets ready for the next one again."""
        failed, now = self._failed_run(plan), self.store.clock()
        if plan.ended_at is not None and not self._has_its_files(plan):
            raise ConflictError(
                "plan_files_deleted",
                f"KHAI has deleted large files of the plan {plan.plan_id}, because it ended long ago."
                f" {_GO_ON_FROM_IT}. The steps whose files are gone run again",
                {"ended_at": timestamp(plan.ended_at)},
            )
        if text and failed is None:
            raise ConflictError(
                "no_failed_step",
                f"No step of the plan {plan.plan_id} has failed, so the supervisor can do nothing with what"
                " the user says. Resume the plan without it",
                {"status": plan.status.value},
            )
        if plan.status is not PlanStatus.FAILED and not text:
            return self.store.update(plan.plan_id, retry_at=now).status
        gave_up = plan.decision is not None and plan.decision.by == SUPERVISOR
        decides = failed is not None and (bool(text) or not gave_up)
        if failed is not None:
            self.engine.allow_repairs(failed.run_id)
            if not decides:
                self.engine.retry(failed.run_id, repair=False)
        self.store.forget_told(plan.plan_id, "ended")
        stood_still = now - plan.ended_at if plan.ended_at is not None else 0.0
        return self.store.update(
            plan.plan_id,
            status=PlanStatus.AWAITING_DECISION if decides else PlanStatus.RUNNING,
            reason=f"the user resumed it{f' and says: {text}' if text else ''}",
            decision=None,
            delivery=None,
            ended_at=None,
            retry_at=None,
            lost_seconds=plan.lost_seconds + stood_still,
        ).status

    def _has_its_files(self, plan: Plan) -> bool:
        """Whether everything is still here that the steps of an ended plan have made."""
        store = self.engine.store
        made = [
            one.outputs
            for run in store.runs(plan.plan_id)
            for one in store.tries(run.run_id)
            if one.state is StepState.SUCCEEDED
        ]
        return self.parts.holds(made)

    # ---- the supervisor's decisions ------------------------------------------------------------------------
    def compile(self, owner: str, request_id: str, plan_id: str, gear: str, workflow: str) -> dict[str, Any]:
        """Check a workflow file: for the next gear, or in the place of the one whose step failed. Gives the
        ``version`` that ``run`` starts, or every problem of the file. Nothing is started. After
        ``PlanOptions.wrong_files`` wrong files in a row the plan has failed."""
        arguments = {"plan_id": plan_id, "gear": gear, "workflow": workflow}
        with self._call(owner, request_id, "compile", arguments) as call:
            if call.answered:
                return call.response
            plan = self._deciding(owner, plan_id)
            facts = self.parts.facts(plan)
            number, version = self._place_of(facts, gear)
            approved, kit = self.parts.domain(plan_id).approved(facts, gear)
            lock, notes, problems = None, (), ()
            try:
                compiled = compile_workflow(
                    read_yaml(workflow, WORKFLOW_FILE), approved, self.parts.offer(plan_id), kit
                )
                lock, notes = compiled.document, compiled.notes
            except ValidationError as error:
                problems = tuple(error.detail.get("problems") or [error.message])
            file = WrittenFile(
                0, plan_id, gear, number, version, workflow, lock, problems, notes, self.store.clock()
            )
            with self.store.transaction():
                self._deciding(owner, plan_id)  # the user may have stopped it meanwhile
                self.store.add_file(file)
                if lock is not None:
                    return call.answer({"version": version, "notes": list(notes)})
                left = self.parts.options.wrong_files - self._wrong_files(plan)
                if left <= 0:
                    listed = "\n".join(f"- {problem}" for problem in problems)
                    reason = f"the workflow file of the gear {gear} was wrong too often. The last problems:"
                    self._fail(plan, f"{reason}\n{listed}")
                return call.answer({"version": None, "problems": list(problems), "tries_left": max(0, left)})

    def run(
        self, owner: str, request_id: str, plan_id: str, version: int | None = None, note: str = ""
    ) -> dict[str, Any]:
        """Start the compiled file ``version`` of the next gear, or go on with it at the step that failed.
        Without a version, the failed step runs again as it is. ``note``: what was changed and why, for the
        report."""
        arguments = {"plan_id": plan_id, "version": version, "note": note}
        with self._call(owner, request_id, "run", arguments) as call:
            if call.answered:
                return call.response
            plan = self._deciding(owner, plan_id)
            facts = self.parts.facts(plan)
            last = facts.last
            with self.store.transaction():
                self._deciding(owner, plan_id)
                if last is None or last.state is not RunState.ATTENTION:
                    run = self.engine.create(self._new_run(facts, self._file(facts, version, 1)))
                elif version in (None, last.version):
                    run = self.engine.retry(last.run_id)
                else:
                    file = self._file(facts, version, last.version + 1)
                    run = self.engine.change(last.run_id, file.source, file.lock, note)
                self.store.update(plan_id, status=PlanStatus.RUNNING, reason=f"the gear {run.gear} runs")
                return call.answer(
                    {
                        "plan_id": plan_id,
                        "run_id": run.run_id,
                        "gear": run.gear,
                        "version": run.version,
                        "status": PlanStatus.RUNNING.value,
                    }
                )

    def cancel(self, owner: str, request_id: str, plan_id: str, reason: str) -> dict[str, Any]:
        """End the gear that runs, or whose step failed, with what it has. The plan goes on: the supervisor is
        woken for the next gear, or the plan ends when none is left."""
        arguments = {"plan_id": plan_id, "reason": reason}
        with self._call(owner, request_id, "cancel", arguments) as call:
            if call.answered:
                return call.response
            with self.store.transaction():
                plan = self.owned(owner, plan_id)
                run = next(reversed(self.engine.store.runs(plan_id)), None)
                open_plan = plan.status in (PlanStatus.RUNNING, PlanStatus.AWAITING_DECISION)
                if not open_plan or plan.decision or run is None or run.state in RUN_OVER:
                    raise ConflictError(
                        "no_workflow_runs",
                        f"No workflow of the plan {plan_id} runs now; the plan is {plan.status}",
                        {"status": plan.status.value},
                    )
                self.engine.store.request_stop(run.run_id, Reason.SUPERVISOR.value)
                self.store.update(
                    plan_id,
                    status=PlanStatus.RUNNING,
                    retry_at=None,
                    reason=f"the supervisor ends the gear {run.gear}: {reason}",
                )
                return call.answer({"plan_id": plan_id, "gear": run.gear, "status": PlanStatus.RUNNING.value})

    def ask(
        self,
        owner: str,
        request_id: str,
        plan_id: str,
        question: str,
        settings: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Ask the user, and wait for the answer until the plan's time is up. ``settings``, by step card, are
        added to the plan when the user agrees: the only way to a setting that can change the result."""
        arguments = {"plan_id": plan_id, "question": question, "settings": settings or {}}
        with self._call(owner, request_id, "ask", arguments) as call:
            if call.answered:
                return call.response
            plan = self._deciding(owner, plan_id)
            problems = self._settings_problems(self.parts.facts(plan), settings) if settings else []
            if problems:
                raise ValidationError(
                    "invalid_settings",
                    f"The plan cannot take these settings: {'; '.join(problems)}",
                    {"problems": problems},
                )
            asked = Question(f"question-{_new_id()}", plan_id, question, settings or {}, self.store.clock())
            with self.store.transaction():
                self._deciding(owner, plan_id)
                self.store.add_question(asked)
                status = PlanStatus.AWAITING_ANSWER
                self.store.update(plan_id, status=status, reason="the user has to answer a question")
                return call.answer(
                    {"plan_id": plan_id, "question_id": asked.question_id, "status": status.value}
                )

    def finish(self, owner: str, request_id: str, plan_id: str, note: str = "") -> dict[str, Any]:
        """End the plan with the best result it has. What it ends as is judged from the results, never by the
        supervisor. KHAI then scores the test set, delivers the result and writes the report. ``note``: the
        supervisor's words for the report."""
        with self._call(owner, request_id, "finish", {"plan_id": plan_id, "note": note}) as call:
            if call.answered:
                return call.response
            plan = self._deciding(owner, plan_id)
            facts = self.parts.facts(plan)
            if facts.last is None:
                raise ConflictError(
                    "nothing_has_run",
                    f"No gear of the plan {plan_id} has run yet. Write its workflow file, or ask the user",
                    {},
                )
            verdict = self.parts.domain(plan_id).verdict(facts)
            failed = verdict.status is PlanStatus.FAILED
            decision = Decision(
                SUPERVISOR, verdict.reason, PlanStatus.FAILED if failed else None, not failed, note
            )
            with self.store.transaction():
                self._deciding(owner, plan_id)
                self.parts.end(plan, decision)
                return call.answer(
                    {"plan_id": plan_id, "ends_as": verdict.status.value, "reason": verdict.reason}
                )

    # ---- the plan threads ----------------------------------------------------------------------------------
    def start(self, owner: str, plan_id: str, executor: str) -> dict[str, Any]:
        """Start a queued plan; it belongs to ``executor`` now. KHAI gets ready for its first gear, and then
        the supervisor is woken."""
        with self.store.transaction():
            plan = self.owned(owner, plan_id)
            if plan.status is not PlanStatus.QUEUED:
                raise ConflictError(
                    "plan_not_queued",
                    f"Plan {plan_id} is {plan.status}, not queued",
                    {"status": plan.status.value},
                )
            now = self.store.clock()
            plan = self.store.update(
                plan_id,
                status=PlanStatus.RUNNING,
                reason=PREPARING,
                started_at=now,
                executor_id=executor,
                lease_until=now + self.parts.options.lease_seconds,
            )
        log_event(_LOGGER, "plan.started", plan_id=plan_id, session_id=owner, executor=executor)
        self.changed()
        return {"plan_id": plan_id, "status": plan.status.value}

    def lease(self, owner: str, plan_id: str, executor: str) -> Plan:
        """The plan, which belongs to ``executor`` for a while. ``plan_leased`` when it belongs to another."""
        with self.store.transaction():
            plan, now = self.owned(owner, plan_id), self.store.clock()
            if plan.executor_id != executor and (plan.lease_until or 0.0) > now:
                raise ConflictError(
                    "plan_leased",
                    f"Plan {plan_id} is driven by another plan executor",
                    {"executor_id": plan.executor_id},
                )
            until = now + self.parts.options.lease_seconds
            return self.store.update(plan_id, executor_id=executor, lease_until=until)

    def record_run(self, owner: str, plan_id: str, run: Mapping[str, Any]) -> dict[str, Any]:
        """Keep what an agent reported (``agent``, ``report``). With ``command_id``, that command is handled.
        A supervisor that decides nothing for ``PlanOptions.idle_reports`` turns ends the plan as failed, so
        it is not woken for ever."""
        command_id = run.get("command_id")
        with self.store.transaction():
            plan = self.owned(owner, plan_id)
            report = AgentReport(plan_id, run["agent"], run["report"], self.store.clock(), command_id)
            self.store.add_report(report)
            if command_id:
                self.store.handle_command(command_id, report.report)
            elif plan.status is PlanStatus.AWAITING_DECISION:
                most = self.parts.options.idle_reports
                said = [one for one in self.store.reports(plan_id, most) if one.created_at >= plan.since]
                if len([one for one in said if one.command_id is None]) >= most:
                    waits = f"the plan waits for the plan supervisor, which decides nothing: {plan.reason}"
                    self._fail(plan, f"{waits}\nIt said: {report.report}")
        self.changed()
        return {"plan_id": plan_id, "stored": True}

    # ---- helpers -------------------------------------------------------------------------------------------
    @contextmanager
    def _call(
        self, owner: str, request_id: str, action: str, arguments: Mapping[str, Any]
    ) -> Iterator[_Call]:
        """A call that changes something. The calls of one conversation run one after the other."""
        with self._locks.setdefault(owner, threading.RLock()):
            with self._refusals_kept(owner, action, arguments, idempotency_key=request_id):
                yield _Call(self.parts, owner, request_id, action, arguments)
        self.changed()

    @contextmanager
    def _refusals_kept(
        self, owner: str, action: str, arguments: Mapping[str, Any], **ids: str
    ) -> Iterator[None]:
        """Keep and log each refusal with its reason, so that an agent can explain it later
        (``khai.harness.workflow.plans.evidence``). What the refused call has begun is undone by then."""
        try:
            yield
        except KhaiError as error:
            given, details = loggable(arguments), loggable(error.detail)
            why = {"error_code": error.code, "reason": error.message, "details": details}
            log_event(
                _LOGGER,
                f"plan.{action}_refused",
                level=logging.WARNING,
                session_id=owner,
                **ids,
                **{**given, **why},
            )
            now, plan_id = self.store.clock(), given.get("plan_id")
            refusal = Refusal(owner, action, error.code, error.message, details, given, now, plan_id)
            self.store.add_refusal(refusal)
            raise

    def owned(self, owner: str, plan_id: str) -> Plan:
        """The plan; another conversation's plan is as unknown as one that does not exist. ``old_plan`` for
        one from before the workflows: there is nothing left to do with it."""
        old = self.parts.old_plans.get(plan_id)
        plan = old or self.store.plan(plan_id)
        if plan.owner != owner:
            raise NotFoundError("unknown_plan", f"There is no plan {plan_id}", {"plan_id": plan_id})
        if old is not None:
            raise self._too_old(plan_id)
        return plan

    def _too_old(self, plan_id: str) -> ConflictError:
        """Why nobody can do anything with a plan from before the workflows, and what is left of it."""
        old = self.parts.old_plans[plan_id]
        folder = self.parts.folder(plan_id)
        left = f"its report, {old.report}" if old.report else f"its folder, {folder}"
        return ConflictError(
            "old_plan",
            f"The plan {plan_id} ended ({old.status}) with an earlier version of KHAI. It"
            " cannot be resumed, changed or stopped, and no plan can go on from it. What it has left is"
            f" {left}",
            {"status": old.status, "reason": old.reason, "report": old.report},
        )

    def _deciding(self, owner: str, plan_id: str) -> Plan:
        """The plan, which waits for the supervisor's decision."""
        plan = self.owned(owner, plan_id)
        if plan.status is not PlanStatus.AWAITING_DECISION:
            raise ConflictError(
                "no_decision_due",
                f"The plan {plan_id} is {plan.status} ({plan.reason}), so there is nothing to decide now",
                {"status": plan.status.value},
            )
        return plan

    def _failed_run(self, plan: Plan) -> RunRecord | None:
        """The run of the newest gear, when it stands still because a step has failed."""
        last = next(reversed(self.engine.store.runs(plan.plan_id)), None)
        return last if last is not None and last.state is RunState.ATTENTION else None

    def _was_told(self, proposal: Proposal) -> bool:
        """Whether the user knows what waits for their approval. An agent shows them a proposal in the turn
        that made it. A changed plan is made while nobody talks to the user, so they hear of it with the
        answer to their command."""
        replaces = proposal.replaces
        return replaces is None or ("handled", replaces["command_id"]) in self.store.told(replaces["plan_id"])

    def _refuse_replaced(self, plan: Plan) -> None:
        replaced_by = self.store.replaced_by(plan.plan_id)
        if replaced_by is not None:
            raise ConflictError(
                "plan_replaced",
                f"The plan {plan.plan_id} was replaced by {replaced_by}. Use that one",
                {"replaced_by": replaced_by},
            )

    def _fail(self, plan: Plan, reason: str) -> None:
        """End a plan that cannot go on by itself. What it has stays as it is, so the user can resume it."""
        self.parts.end(plan, Decision(CODE, reason, PlanStatus.FAILED, score=False))

    # ---- helpers for a new plan ----------------------------------------------------------------------------
    def _new_prompts(self, owner: str, prompts: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
        """The user's requests since the conversation's plan before."""
        return new_prompts(list(self.parts.folders(owner).values()), prompts)

    def _commands_of(self, proposal: Proposal) -> list[PlanCommand]:
        """The user's command that a changed plan comes from."""
        replaces = proposal.replaces
        if replaces is None:
            return []
        commands = self.store.commands(replaces["plan_id"])
        return [one for one in commands if one.command_id == replaces["command_id"]]

    def _compiled(self, proposal: Proposal, source: Source) -> tuple[Plan, NewPlan]:
        """The plan of a proposal, not saved yet."""
        now, plan_id = self.store.clock(), f"plan-{_new_id()}"
        header = Header(plan_id, timestamp(now), source.ids(), proposal.replaces)
        new = self.parts.requests().create(proposal, header)
        plan = Plan(
            plan_id=plan_id,
            owner=proposal.owner,
            status=PlanStatus.QUEUED,
            reason=QUEUED_REASON,
            spec=new.spec,
            limits=new.limits,
            created_at=now,
            since=now,
            servers=new.servers,
            settings=proposal.draft["summary"].get(AGREED) or {},
            parent_plan_id=(proposal.replaces or {}).get("plan_id"),
            continues=proposal.continues,
        )
        return plan, new

    def _create(
        self,
        plan: Plan,
        new: NewPlan,
        source: Source,
        proposal: Proposal,
        in_hand: PlanCommand | None = None,
    ) -> dict[str, Any]:
        """Save a new plan with its record. The plan whose place it takes ends, and hands on the commands that
        nobody has handled yet, all but the one ``in_hand``."""
        before = self.owned(plan.owner, plan.parent_plan_id) if plan.parent_plan_id else None
        if before is not None:
            self._refuse_replaced(before)
        self.store.add(plan)
        trace_file = write_record(self.parts.folder(plan.plan_id), plan, new, source)
        response = {
            "plan_id": plan.plan_id,
            "status": plan.status.value,
            "task": plan.spec["source_task"],
            "defaults_applied": plan.spec["defaults_applied"],
            "request_trace": {**source.ids(), "file": str(trace_file)},
            **_given(continues=plan.continues),
            **self.parts.requests().terms(plan.spec),
        }
        if before is None:
            return response
        self.store.move_commands(before.plan_id, plan.plan_id, keep=[in_hand.command_id] if in_hand else [])
        if not before.status.ended:
            reason = f"replaced by {plan.plan_id}: {proposal.replaces['reason']}"
            before = self.parts.end(before, Decision(SUPERVISOR, reason, PlanStatus.STOPPED, score=False))
        self.store.tell(before.plan_id, "ended")  # the user wanted it, so there is nothing to tell
        return {**response, "parent_plan_id": before.plan_id, "parent_status": before.status.value}

    def _what_is_left(self, plan: Plan, limits: PlanLimits) -> PlanLimits:
        """The limits of a plan that takes the place of ``plan`` without a new approval: what that one used of
        them counts, so nobody gets more than what was approved."""
        used, took = self.parts.gpu_seconds(plan), plan.limits.wall_seconds_before
        if plan.started_at is not None:
            took += self.store.clock() - plan.started_at - plan.lost_seconds
        gpu_gone = limits.gpu_seconds is not None and used >= limits.gpu_seconds
        time_gone = limits.wall_seconds is not None and took >= limits.wall_seconds
        if gpu_gone or time_gone:
            raise ConflictError(
                "nothing_left",
                f"The plan {plan.plan_id} has used {used / 3600:.2f} GPU-hours and {took / 3600:.1f} hours,"
                " which is all that the change leaves. End the gear or finish the plan instead",
                {"gpu_hours_used": used / 3600, "hours_used": took / 3600},
            )
        return replace(limits, gpu_seconds_before=used, wall_seconds_before=took)

    # ---- helpers for a workflow file -----------------------------------------------------------------------
    def _place_of(self, facts: PlanFacts, gear: str) -> tuple[int, int]:
        """The number of the gear and the version that a file for it gets now."""
        last = facts.last
        if last is not None and last.state is RunState.ATTENTION:
            if gear != last.gear:
                raise ConflictError(
                    "gear_not_over",
                    f"A step of the gear {last.gear} has failed. Repair that gear, or end it"
                    " (workflow_cancel) before another one starts",
                    {"gear": last.gear},
                )
            return last.number, last.version + 1
        allowed = [choice.gear for choice in self.parts.choices(facts)]
        if gear not in allowed:
            raise ValidationError(
                "gear_not_allowed",
                f"The gear {gear} may not run now. {f'Allowed: {allowed}' if allowed else 'No gear may'}",
                {"gears": allowed},
            )
        return (last.number if last else 0) + 1, 1

    def _file(self, facts: PlanFacts, version: int | None, wanted: int) -> WrittenFile:
        """The newest right file for the place where the plan is now. One from before the last change of the
        plan's state does not count: it was checked against other facts."""
        plan, standing = facts.plan, facts.last is not None and facts.last.state is RunState.ATTENTION
        number = facts.last.number + (0 if standing else 1) if facts.last else 1
        for file in reversed(self.store.files(plan.plan_id)):
            if (file.number, file.version) != (number, wanted) or file.created_at < plan.since:
                break
            if file.lock is not None and version in (None, wanted):
                return file
        raise ConflictError(
            "not_compiled",
            "There is no checked workflow file for this. Call workflow_compile first, and run the version"
            " that it gives",
            {"version": version},
        )

    def _new_run(self, facts: PlanFacts, file: WrittenFile) -> NewRun:
        plan = facts.plan
        return NewRun(
            run_id=f"{plan.plan_id}-{file.number}-{file.gear}",
            plan_id=plan.plan_id,
            gear=file.gear,
            number=file.number,
            folder=facts.folder / f"{file.number}-{file.gear}",
            source=file.source,
            lock=file.lock,
            limits=self.parts.limits(plan),
            handed={run.gear: dict(run.delivered or {}) for run in facts.runs},
        )

    def _wrong_files(self, plan: Plan) -> int:
        """How many files in a row were wrong, since the plan waits for this decision."""
        count = 0
        for file in reversed(self.store.files(plan.plan_id)):
            if file.lock is not None or file.created_at < plan.since:
                break
            count += 1
        return count

    def _settings_problems(self, facts: PlanFacts, settings: Mapping[str, Mapping[str, Any]]) -> list[str]:
        """What is wrong with settings that the user would be asked for: nothing, when one of the gears can
        use them that the supervisor may write a file for now."""
        last, plan_id = facts.last, facts.plan.plan_id
        if last is not None and last.state is RunState.ATTENTION:
            gears = [last.gear]
        else:
            gears = [choice.gear for choice in self.parts.choices(facts)]
        if not gears:
            return ["no gear may run any more"]
        domain, offer, found = self.parts.domain(plan_id), self.parts.offer(plan_id), []
        for gear in gears:
            approved, kit = domain.approved(facts, gear)
            found.append(settings_problems(settings, approved, offer, kit))
        return min(found, key=len)


def _as_draft(spec: Mapping[str, Any]) -> dict[str, Any]:
    """The request that a plan came from, as its draft had it."""
    return {"task": spec["source_task"], "defaults_applied": spec["defaults_applied"]}


def _summary_with(draft: Mapping[str, Any], **more: Any) -> dict[str, Any]:
    """The draft, with ``more`` that the user is shown, as far as there is anything to show."""
    return {**draft, "summary": {**draft["summary"], **_given(**more)}}


def _digest_of(draft: Mapping[str, Any], continues: str | None) -> str:
    """What names a draft: its request, and the plan that it goes on from. Without that plan the same request
    would do all of the work again, so it is another draft."""
    return digest({"request": draft["digest"], "continues": continues}) if continues else draft["digest"]


def _given(**values: Any) -> dict[str, Any]:
    """Only the values that are not empty."""
    return {name: value for name, value in values.items() if value}


def _new_id() -> str:
    return uuid.uuid4().hex[:12]


__all__ = ["PlanService", "QUEUED_REASON"]
