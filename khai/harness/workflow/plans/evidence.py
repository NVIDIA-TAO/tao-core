# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What KHAI has saved about a plan that did not go as it should, for an agent that has to explain it.

``of_plan`` and ``of_conversation`` collect the evidence of a failure: the steps that failed, the end of their
logs, the workflow files that were wrong and the calls that KHAI refused. ``history`` is everything that
happened to a plan, in the order of time. ``read_file`` and ``search_logs`` look further. All of them read
only what is saved here: no worker and no server is asked.

An agent sees the plans of its own conversation, and secrets are masked. Nobody sees anything of the test
set's score before the plan has ended: no decision may depend on it. ``closed_folders`` says where it is, for
those who read the files themselves.
"""

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from khai.core.cv.validation import digest
from khai.core.errors import ConflictError, NotFoundError
from khai.core.workflow.files import parse_lock
from khai.core.workflow.names import PlanStatus, StepState
from khai.harness.masking import masked_json
from khai.harness.readers import LogReader, read_page, read_tail
from khai.harness.workflow.plans.parts import PlanParts
from khai.harness.workflow.plans.records import Plan, Refusal, WrittenFile, timestamp
from khai.harness.workflow.plans.view import PlanView, log_of
from khai.harness.workflow.steps import progress_of
from khai.harness.workflow.store import FINAL, RunRecord, StepKey, TryRecord

SHOWN_REFUSALS, SHOWN_FAILURES, SHOWN_FILES = 5, 5, 3  # of each, the newest
SHOWN_EVENTS = 400  # of a plan's history, the newest
STEP_LOG_LINES, STEP_LOG_CHARS = 40, 8000  # the end of a failed step's log
STEP_FILES = 40  # names of the files in a failed step's folder
_PAGE = 500  # events that are read at once
_UNTOLD = frozenset(
    {"step_started"}
)  # events of a run that the history leaves out: the end of a step says all

Event = tuple[float, str, dict[str, Any]]  # when, what, and the facts


class PlanEvidence:
    """The evidence about the plans of ``parts``. ``logs``: the gateway's log. ``shared``: folders whose text
    files every conversation may read, such as the one with the model files."""

    def __init__(self, parts: PlanParts, logs: LogReader, shared: Sequence[Path] = ()) -> None:
        self.parts, self.logs, self.shared = parts, logs, tuple(shared)
        self.view, self.store, self.runs = PlanView(parts), parts.store, parts.engine.store

    # ---- a failure ---------------------------------------------------------------------------------------
    def of_conversation(self, owner: str) -> dict[str, Any]:
        """The evidence when no plan has failed: the last calls of the conversation that KHAI refused, the
        proposal that waits for the user's approval, and the plans."""
        waits = self.store.proposal(owner)
        proposal = waits and {
            "digest": waits.digest,
            "proposed_at": timestamp(waits.created_at),
            **({"replaces": waits.replaces} if waits.replaces else {}),
            **({"continues": waits.continues} if waits.continues else {}),
        }
        refusals = [_refusal(one) for one in self.store.refusals(owner, SHOWN_REFUSALS)]
        return masked_json({"refusals": refusals, "proposal": proposal, **self.view.listed(owner)})

    def of_plan(self, plan: Plan) -> dict[str, Any]:
        """The evidence about a plan: why it has its status, its newest failed tries of steps
        (``failures``, of ``failures_total``), its newest wrong workflow files and its refused calls."""
        failures = self._failures(plan)
        wrong = [file for file in self.store.files(plan.plan_id) if file.problems]
        refusals = self.store.refusals(plan.owner, SHOWN_REFUSALS, plan.plan_id)
        waits = {} if plan.retry_at is None else {"tries_again_at": timestamp(plan.retry_at)}
        return masked_json(
            {
                **self.view.brief(plan),
                "reason": plan.reason,
                **waits,
                "failures": [self._failure(*one) for one in failures[-SHOWN_FAILURES:]],
                "failures_total": len(failures),
                "wrong_files": [_wrong_file(file) for file in wrong[-SHOWN_FILES:]],
                "refusals": [_refusal(one) for one in refusals],
            }
        )

    def _failures(self, plan: Plan) -> list[tuple[RunRecord, TryRecord, StepState]]:
        """Every failed try of a plan, oldest first, each with the state of the newest try of its step."""
        found = []
        for run in self.runs.runs(plan.plan_id):
            tries = [one for one in self.runs.tries(run.run_id) if one.part != FINAL or plan.status.ended]
            newest = {(one.key.step, one.key.round): one.state for one in tries}  # they come oldest first
            found += [
                (run, one, newest[one.key.step, one.key.round])
                for one in tries
                if one.state is StepState.FAILED
            ]
        return sorted(found, key=lambda one: one[1].ended_at or 0.0)

    @staticmethod
    def _failure(run: RunRecord, record: TryRecord, now: StepState) -> dict[str, Any]:
        """A failed try: what failed and why (``cause``, ``message``, ``details``), how far it had come
        (``progress``), what is ``now`` with the step, and where its files are."""
        folder, key = record.key.folder(run.folder), record.key
        log, progress = log_of(folder), progress_of(folder)
        files = sorted(str(one.relative_to(folder)) for one in folder.rglob("*") if one.is_file())
        return {
            "gear": run.gear,
            "step": key.step,
            "round": key.round,
            "attempt": key.attempt,
            "worker": record.worker_id,
            "started_at": _time(record.started_at),
            "ended_at": _time(record.ended_at),
            **(record.error or {}),
            **({"progress": progress} if progress else {}),
            "now": now.value,
            "folder": str(folder),
            "files": files[:STEP_FILES],
            "log": read_tail(log, STEP_LOG_LINES)[-STEP_LOG_CHARS:] if log else "",
        }

    # ---- what has happened -------------------------------------------------------------------------------
    def history(self, plan: Plan) -> dict[str, Any]:
        """Everything that has happened to a plan, oldest first: each event with its ``time`` and ``what`` it
        was. ``left_out``: how many older events are not shown."""
        events = sorted([*self._of_the_plan(plan), *self._of_its_runs(plan)], key=lambda event: event[0])
        shown = events[-SHOWN_EVENTS:]
        return masked_json(
            {
                "plan_id": plan.plan_id,
                "status": plan.status.value,
                "reason": plan.reason,
                "left_out": len(events) - len(shown),
                "events": [{"time": timestamp(at), "what": what, **facts} for at, what, facts in shown],
            }
        )

    def _of_the_plan(self, plan: Plan) -> Iterator[Event]:
        """What the user, the agents and KHAI did about the plan."""
        builds_on = {"replaces": plan.parent_plan_id, "continues": plan.continues}
        yield plan.created_at, "created", {name: one for name, one in builds_on.items() if one}
        if plan.started_at is not None:
            yield plan.started_at, "started", {}
        for file in self.store.files(plan.plan_id):
            state = (
                {"state": "wrong", "problems": list(file.problems)} if file.problems else {"state": "right"}
            )
            yield file.created_at, "workflow_file", {"gear": file.gear, "version": file.version, **state}
        for refusal in self.store.refusals(plan.owner, SHOWN_EVENTS, plan.plan_id):
            facts = {"action": refusal.action, "code": refusal.code, "message": refusal.message}
            yield refusal.created_at, "refused", facts
        for command in self.store.commands(plan.plan_id):
            yield command.created_at, "command", {"kind": command.kind.value, "text": command.text}
            if command.handled_at is not None:
                facts = {"kind": command.kind.value, "report": command.report}
                yield command.handled_at, "command_handled", facts
        for question in self.store.questions(plan.plan_id):
            yield question.asked_at, "question", {"text": question.text, "settings": question.settings}
            if question.answered_at is not None:
                yield question.answered_at, "answer", {"answer": question.answer, "agreed": question.agreed}
        if plan.ended_at is not None:
            yield plan.ended_at, "ended", {"status": plan.status.value, "reason": plan.reason}

    def _of_its_runs(self, plan: Plan) -> Iterator[Event]:
        """What the engine has written down about the plan's workflows."""
        for run in self.runs.runs(plan.plan_id):
            closed = set() if plan.status.ended else self.view.final_steps(run)
            for event in self._events(run.run_id):
                kind, at, step = event.pop("kind"), event.pop("at"), event["step"]
                if kind in _UNTOLD or step in closed:
                    continue
                if "failures" in event:  # their messages stand with the ends of the steps
                    event["failures"] = [f"{one['step']}: {one['cause']}" for one in event["failures"]]
                facts = {name: value for name, value in event.items() if value is not None and name != "seq"}
                yield at, kind, {"gear": run.gear, **facts}

    def _events(self, run_id: str) -> Iterator[dict[str, Any]]:
        after = 0
        while page := self.runs.events(run_id, after, _PAGE):
            after = page[-1]["seq"]
            yield from page

    # ---- to look further ---------------------------------------------------------------------------------
    def read_file(self, owner: str, path: str, start: int = 1) -> dict[str, Any]:
        """A page of a text file (``read_page``): one in the folder of a plan of this conversation, or in a
        shared folder. ``path`` is a full path, as the other results name it. A link that leads out of those
        folders is not followed."""
        target = _file(path)
        for plan_id, folder in self.parts.folders(owner).items() if target else ():
            if target.is_relative_to(folder.resolve()):
                if plan_id not in self.parts.old_plans:  # those have ended
                    self._refuse_test_set(self.store.plan(plan_id), target)
                return read_page(target, start)
        if target and any(target.is_relative_to(folder.resolve()) for folder in self.shared):
            return read_page(target, start)
        raise NotFoundError(
            "unknown_file",
            f"There is no file {path} that you can read. You can read the text files in the folders of this"
            " conversation's plans and those of the models, by their full path",
            {"path": path},
        )

    def closed_folders(self) -> list[Path]:
        """The folders with what the test set shows, of all the plans that have not ended. A step that has not
        had its turn has no folder yet, but it is named here."""
        going_on = self.store.plans(statuses=[status for status in PlanStatus if not status.ended])
        return [folder for plan in going_on for folder in self._closed_folders(plan)]

    def _closed_folders(self, plan: Plan) -> dict[Path, str]:
        """The folders of the steps that score the test set, each with the name of its step."""
        return {
            StepKey(run.run_id, step.name, 0, 1).folder(run.folder): step.name
            for run in self.runs.runs(plan.plan_id)
            for step in parse_lock(self.runs.lock_document(run.run_id)).final
        }

    def _refuse_test_set(self, plan: Plan, target: Path) -> None:
        """Nobody reads what the test set shows before the plan has ended."""
        for folder, step in {} if plan.status.ended else self._closed_folders(plan).items():
            if target.is_relative_to(folder.resolve()):
                raise ConflictError(
                    "test_set_closed",
                    "What the test set shows can be read once the plan has ended: no decision may depend"
                    " on it",
                    {"step": step},
                )

    def search_logs(
        self,
        owner: str,
        plan: Plan | None = None,
        *,
        text: str | None = None,
        since: str | None = None,
        until: str | None = None,
        last: int | None = None,
    ) -> dict[str, Any]:
        """The last lines of the gateway's log about a plan, or about this conversation and all its plans
        (``LogReader.search``)."""
        names = [plan.plan_id] if plan else [*self.parts.folders(owner), owner]
        return self.logs.search(names, text=text, since=since, until=until, last=last)


def _file(path: str) -> Path | None:
    """The file at a full ``path``, with every link followed; None when there is none."""
    try:
        target = Path(path).resolve(strict=True) if Path(path).is_absolute() else None
    except (OSError, RuntimeError, ValueError):  # no such file, links in a circle, or no path at all
        return None
    return target if target is not None and target.is_file() else None


def _refusal(refusal: Refusal) -> dict[str, Any]:
    """A refused call, with what it was ``given``. ``completed_by_khai``: the request was exactly one that
    KHAI itself had completed, so the user's words are not what it was refused for."""
    given = refusal.arguments
    own = refusal.code == "invalid_task" and given.get("digest") == digest(given.get("task"))
    return {
        "time": timestamp(refusal.created_at),
        "action": refusal.action,
        "code": refusal.code,
        "message": refusal.message,
        "details": refusal.details,
        "given": given,
        **({"completed_by_khai": True} if own else {}),
        **({"plan_id": refusal.plan_id} if refusal.plan_id else {}),
    }


def _wrong_file(file: WrittenFile) -> Mapping[str, Any]:
    return {
        "gear": file.gear,
        "version": file.version,
        "written_at": timestamp(file.created_at),
        "problems": list(file.problems),
    }


def _time(seconds: float | None) -> str | None:
    return None if seconds is None else timestamp(seconds)


__all__ = ["PlanEvidence"]
