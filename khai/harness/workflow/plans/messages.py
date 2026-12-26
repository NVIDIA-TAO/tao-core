# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the user has to hear about the plans.

Nothing is sent from here. ``unsent`` gives what the user has not been told yet. The plan scheduler says it in
the chat and then has it marked (``PlanStore.tell``), so a restart neither loses nor repeats a message. Each
item names its plan, the ``event``, a ``ref`` that tells two events of the same kind apart, and the ``text``.
"""

from collections.abc import Collection, Iterator
from typing import Any

from khai.core.workflow.names import PlanStatus, RunState, StepState
from khai.harness.workflow.plans.domain import PlanFacts
from khai.harness.workflow.plans.earlier import taken_from, taken_over
from khai.harness.workflow.plans.parts import RUN_OVER, PlanParts
from khai.harness.workflow.plans.records import Plan, PlanCommand, timestamp
from khai.harness.workflow.store import OPEN, RunRecord

EVENTS = ("submitted", "progress", "waiting", "question", "decision_overdue", "handled", "ended")
_RUNNING = tuple(status for status in PlanStatus if not status.ended and status is not PlanStatus.QUEUED)
_ASKS = (PlanStatus.AWAITING_DECISION, PlanStatus.AWAITING_ANSWER)  # what runs next is still to be decided


class Messages:
    """The messages about the plans of ``parts``."""

    def __init__(self, parts: PlanParts) -> None:
        self.parts, self.store = parts, parts.store

    def unsent(self) -> list[dict[str, Any]]:
        """What the user has not been told yet: about the plans that run, the commands that were handled and
        the plans that have ended."""
        items = []
        for plan in self.store.plans(statuses=_RUNNING):
            if plan.started_at is not None:
                told = self.store.told(plan.plan_id)
                items += [one for one in self._of(plan, told) if (one["event"], one["ref"]) not in told]
        items += [self._handled(command) for command in self.store.answers_to_tell()]
        return items + [self._ended(plan) for plan in self.store.ends_to_tell()]

    # ---- a plan that runs --------------------------------------------------------------------------------
    def _of(self, plan: Plan, told: Collection[tuple[str, str]]) -> Iterator[dict[str, Any]]:
        """Everything there is to say about a plan that runs, told already or not. Only for the rounds and the
        gears, whose results take a while to read, what the user was ``told`` is left out here."""
        facts = self.parts.facts(plan)
        started = (
            f"Plan {plan.plan_id} was submitted for execution. You will hear how it goes on, when it needs"
            " you, and when it has ended."
        )
        if plan.continues:
            started += (
                f" It goes on from the plan {plan.continues}, whose finished steps are not done again. You"
                " only hear of the rounds that bring something new."
            )
        more = self.parts.domain(plan.plan_id).started_text(facts)
        yield _item(plan, "submitted", "", _joined(started, more))
        for run in facts.runs:
            yield from self._progress(facts, run, told)
        if plan.retry_at is not None:
            yield self._waiting(facts)
        elif plan.status is PlanStatus.RUNNING:
            for run in facts.runs:
                yield from self._waiting_steps(plan, run)
        elif plan.status is PlanStatus.AWAITING_ANSWER:
            yield self._question(plan)
        elif plan.status is PlanStatus.AWAITING_DECISION:
            if self.store.clock() - plan.since >= self.parts.options.overdue_seconds:
                yield _item(
                    plan,
                    "decision_overdue",
                    f"{plan.since:.0f}",
                    f"Plan {plan.plan_id} waits longer than expected for the plan supervisor: {plan.reason}."
                    " It keeps waiting. The user can stop or change it.",
                )

    def _progress(
        self, facts: PlanFacts, run: RunRecord, told: Collection[tuple[str, str]]
    ) -> Iterator[dict[str, Any]]:
        """What each round of a gear has brought, and then the gear itself, once it is clear that the plan
        goes on after it. If not, the end of the plan says the same. A round that an earlier plan has already
        done says nothing new."""
        plan, store = facts.plan, self.parts.engine.store
        news = {
            f"{run.number}/r{round.round}": round for round in store.rounds(run.run_id) if round.state != OPEN
        }
        goes_on = run is not facts.runs[-1] or plan.status in _ASKS
        if run.state in RUN_OVER and goes_on:
            news[f"{run.number}"] = None
        news = {ref: round for ref, round in news.items() if ("progress", ref) not in told}
        tries = store.tries(run.run_id) if news else []
        for ref, round in news.items():
            its_own = [one for one in tries if round is not None and one.key.round == round.round]
            if taken_from(store, plan.plan_id, its_own):
                continue
            text = self.parts.domain(plan.plan_id).progress_text(facts, run, round)
            if text:
                yield _item(plan, "progress", ref, f"Progress on plan {plan.plan_id}: {text}.")

    def _waiting(self, facts: PlanFacts) -> dict[str, Any]:
        """The plan waits until a problem is solved. The user hears it once for each step that failed."""
        plan = facts.plan
        failed = [_place(run, one["step"], one["round"]) for run in facts.runs for one in _failures(run)]
        return _item(
            plan,
            "waiting",
            failed[0] if failed else "khai",
            f"Plan {plan.plan_id} stands still: {plan.reason}. KHAI tries again by itself, the next time at"
            f" {timestamp(plan.retry_at)}, so the plan goes on once the problem is solved. The user can also"
            " have it tried now (resume), or stop the plan.",
        )

    def _waiting_steps(self, plan: Plan, run: RunRecord) -> Iterator[dict[str, Any]]:
        """Steps that have waited for a worker or a GPU for a while."""
        if run.state is not RunState.RUNNING:
            return
        store, now = self.parts.engine.store, self.store.clock()
        waiting = [
            one for one in store.tries(run.run_id) if one.state is StepState.WAITING and one.waiting_for
        ]
        events = store.events(run.run_id, limit=100_000) if waiting else []
        for record in waiting:
            key = record.key
            since = [
                event["at"]
                for event in events
                if (event["kind"], event["step"], event["round"]) == ("step_waiting", key.step, key.round)
            ]
            if since and now - min(since) >= self.parts.options.waiting_seconds:
                yield _item(
                    plan,
                    "waiting",
                    f"{_place(run, key.step, key.round)}/worker",
                    f"Plan {plan.plan_id} goes on later: the step {key.step} waits for {record.waiting_for}.",
                )

    def _question(self, plan: Plan) -> dict[str, Any]:
        question = self.store.questions(plan.plan_id)[-1]
        until = f" until {timestamp(plan.deadline)}" if plan.deadline is not None else ""
        added = [
            f"{card}: {name} = {value}"
            for card, settings in question.settings.items()
            for name, value in settings.items()
        ]
        text = _joined(
            f"Plan {plan.plan_id} needs an answer from the user, and waits for it{until}. The plan supervisor"
            " asks:",
            question.text,
            f"With a yes, KHAI adds this to the plan: {'; '.join(added)}." if added else "",
        )
        return _item(plan, "question", question.question_id, text)

    # ---- commands and the end ------------------------------------------------------------------------------
    def _handled(self, command: PlanCommand) -> dict[str, Any]:
        plan = self.store.plan(command.plan_id)
        text = _joined(
            f"The plan supervisor has handled the user's command to {command.kind} plan {plan.plan_id}. Its"
            " report:",
            command.report,
            self._changed_plan(plan, command),
        )
        return _item(plan, "handled", command.command_id, text)

    def _changed_plan(self, plan: Plan, command: PlanCommand) -> str:
        """What came of the user's change, as KHAI has saved it, whatever the supervisor's report says: a new
        plan, a proposal that they have to approve, or nothing."""
        new_id = self.store.replaced_by(plan.plan_id)
        if new_id is not None:
            trace = self.store.plan(new_id).spec.get("trace") or {}
            if command.command_id in trace.get("commands", ()):
                return f"The changed plan is {new_id}. It has taken the place of {plan.plan_id}."
        proposal = self.store.proposal(plan.owner)
        if proposal is None or (proposal.replaces or {}).get("command_id") != command.command_id:
            return ""
        why = "\n".join(f"- {one}" for one in proposal.draft["summary"]["replaces"]["approval_needed"])
        return (
            "The changed plan is a proposal that waits for the user's approval. They have to approve it"
            f" because:\n{why}\n\nShow the user the proposal, and ask whether they approve it. Until then"
            f" nothing changes for plan {plan.plan_id}."
        )

    def _ended(self, plan: Plan) -> dict[str, Any]:
        text = self.parts.domain(plan.plan_id).ended_text(self.parts.facts(plan))
        if plan.status is PlanStatus.FAILED:
            failed = (
                f"Plan {plan.plan_id} has failed, so nothing more runs. The raw error says why. Once the"
                " problem is solved, the user can resume the plan: it goes on where it stopped, and finished"
                " steps are not repeated."
            )
            return _item(plan, "ended", "", _joined(failed, text), raw_error=plan.reason)
        note = plan.decision.note if plan.decision else ""
        said = f"The plan supervisor adds: {note}" if note else ""
        return _item(plan, "ended", "", _joined(text, self._taken_over(plan), said))

    def _taken_over(self, plan: Plan) -> str:
        """What the plan did not have to do again."""
        found = [
            f"{one['steps']} of {one['plan_id']} ({one['gpu_hours']:g} GPU-hours)"
            for one in taken_over(self.parts.engine.store, plan.plan_id)
        ]
        return f"Finished steps that were not done again: {', '.join(found)}." if found else ""


def _item(plan: Plan, event: str, ref: str, text: str, **more: Any) -> dict[str, Any]:
    return {
        "plan_id": plan.plan_id,
        "owner": plan.owner,
        "status": plan.status.value,
        "event": event,
        "ref": ref,
        "text": text,
        **more,
    }


def _failures(run: RunRecord) -> list[dict[str, Any]]:
    """The failed steps that a run stands still for, or those of the test set."""
    standing = run.detail if run.state is RunState.ATTENTION else run.detail.get("final", {})
    return standing.get("failures") or []


def _place(run: RunRecord, step: str, round: int) -> str:
    return f"{run.number}/{step}/r{round}"


def _joined(*parts: str) -> str:
    """The parts of a message that say something, as paragraphs."""
    return "\n\n".join(part for part in parts if part)


__all__ = ["EVENTS", "Messages"]
