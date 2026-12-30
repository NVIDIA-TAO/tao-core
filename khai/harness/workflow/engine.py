# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The workflow engine: runs compiled workflow files.

A run is one gear of a plan. ``create`` saves it with its files, ``advance`` drives it in the calling thread
until it ends or stands still, and after a restart ``advance`` goes on where the last pass stopped. A run
that stands still (``ATTENTION``) goes on after ``retry`` (the same step again) or ``change`` (a new version
of the file), or ends with ``finish``. ``score`` runs the ``final:`` steps, once the plan supervisor has
ended the plan.

Several runs can be driven at the same time, each by a thread of its own; they share the workers, and the
booked GPUs in the database keep their steps apart.
"""

import logging
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from khai.core.errors import ConflictError
from khai.core.workflow.files import LockedStep, parse_lock
from khai.core.workflow.names import Reason, RunState, StepState, StepType
from khai.harness.workflow.documents import write_yaml
from khai.harness.workflow.driver import Driver, DriverOptions, DriverParts
from khai.harness.workflow.images import ImagePort
from khai.harness.workflow.steps import StepRunner, progress_of
from khai.harness.workflow.store import (
    FINAL,
    MAIN,
    NewRun,
    RunBusy,
    RunRecord,
    StepKey,
    TryRecord,
    WorkflowStore,
)
from khai.harness.workflow.workers import Fleet, Placer

_LOGGER = logging.getLogger(__name__)
MAX_REPAIRS = 2  # how often the plan supervisor may repair the same step of the same round
WORKFLOW_FILE, LOCK_FILE, VERSIONS_DIR = "workflow.yaml", "workflow.lock.yaml", "versions"
_LOCK_COMMENT = "Written by KHAI's compile step. The engine runs this file; do not edit it."
_RESTING = (RunState.ENDED, RunState.CANCELLED, RunState.ATTENTION)  # nothing happens by itself
_MEASURED = ("metrics", "message")  # of what a program says while it runs: what may tell a score


class WorkflowEngine:
    """Runs workflows on ``fleet`` and in the gateway. ``runners``: one for each step type the site has.
    ``earlier_plans(plan_id)``: the plans whose saved results the plan may use besides its own.
    ``holds(outputs)``: whether the files that saved outputs name still exist (``ObjectStore.holds``).
    ``images``: lets a worker pull an image. None: nothing is pulled before a step needs it, and every image
    of a file has to be named by its digest."""

    def __init__(
        self,
        store: WorkflowStore,
        runners: Mapping[StepType, StepRunner],
        fleet: Fleet,
        *,
        options: DriverOptions = DriverOptions(),
        clock: Callable[[], float] = time.time,
        earlier_plans: Callable[[str], Sequence[str]] = lambda plan_id: (),
        holds: Callable[[Mapping[str, Any]], bool] = lambda outputs: True,
        images: ImagePort | None = None,
    ) -> None:
        self.store = store
        placer = Placer(store, fleet)
        self._parts = DriverParts(store, runners, placer, options, clock, earlier_plans, holds, images)
        self._drivers: dict[str, Driver] = {}
        self._lock = threading.Lock()
        self._closed = False
        freed = store.release_ended()
        if freed:
            _LOGGER.info("Freed %d GPU bookings of steps that had ended", freed)

    # ---- runs --------------------------------------------------------------------------------------------
    def create(self, new: NewRun) -> RunRecord:
        """Save a run and write its files. The same run again gives what is saved."""
        parse_lock(new.lock)
        run = self.store.create_run(new)
        _write_files(run.folder, run.version, new.source, new.lock)
        return run

    def advance(self, run_id: str) -> RunRecord:
        """Drive the run in this thread until it ends, stands still, or the engine closes. ``RunBusy`` when it
        is being driven already. A run that has ended or stands still is returned as it is."""
        with self.store.driving(run_id):
            run = self.store.run(run_id)
            return run if run.state in _RESTING else self._drive(run)

    def _drive(self, run: RunRecord) -> RunRecord:
        """One pass over a run that this thread holds."""
        driver = Driver(self._parts, run, parse_lock(self.store.lock_document(run.run_id)))
        with self._lock:
            if self._closed:
                return run
            self._drivers[run.run_id] = driver
        try:
            return driver.go()
        finally:
            with self._lock:
                self._drivers.pop(run.run_id, None)

    def score(self, run_id: str) -> RunRecord:
        """Run the ``final:`` steps of a run whose main part has ended: the test set is scored here, and only
        here. Again on the same run, it does what is still missing. A run the user stopped is not scored, and
        one whose file has no such steps stays as it is."""
        with self.store.driving(run_id):
            run = self.store.run(run_id)
            if run.part == MAIN:
                if run.state is not RunState.ENDED:
                    raise ConflictError(
                        "run_not_ended", f"The run {run_id} has not ended, so it cannot be scored"
                    )
                if not parse_lock(self.store.lock_document(run_id)).final:
                    return run
                self.store.clear_stop(run_id)  # the supervisor's: it ended the main part, not the score
                run = self.store.update_run(run_id, part=FINAL, state=RunState.READY)
            elif run.state is RunState.ENDED:
                for record in self._failed(run):
                    self._next_try(record, by_itself=True)
                run = self.store.update_run(run_id, state=RunState.READY)
            return self._drive(run)

    def stop(self, run_id: str, reason: Reason = Reason.USER) -> RunRecord:
        """Stop a run. The request is saved first; a running step is stopped by its driver, which ends the run
        once its worker confirms. A run nobody drives is stopped by this call, which then takes as long."""
        run = self.store.run(run_id)
        if run.state in (RunState.ENDED, RunState.CANCELLED):
            return run
        self.store.request_stop(run_id, reason.value)
        with self._lock:
            driver = self._drivers.get(run_id)
        if driver is None:
            try:
                with self.store.driving(run_id):
                    run = self.store.run(run_id)
                    return run if run.state in (RunState.ENDED, RunState.CANCELLED) else self._drive(run)
            except RunBusy:  # a driver took it at this moment, and looks at the request first
                return self.store.run(run_id)
        driver.wake()
        return self.store.run(run_id)

    def finish(self, run_id: str) -> RunRecord:
        """End a run that stands still with what it has: the plan supervisor's choice after a failure."""
        return self.stop(run_id, Reason.SUPERVISOR)

    # ---- repairs -----------------------------------------------------------------------------------------
    def retry(self, run_id: str, *, repair: bool = True) -> RunRecord:
        """Prepare a new try of every failed step; ``advance`` runs it. ``repair``: the plan supervisor asked,
        which it may do ``MAX_REPAIRS`` times for the same step (``repair_limit``). KHAI itself also asks,
        after a problem outside the step, and so does the user who resumes a plan: that does not count."""
        run = self._standing_still(run_id)
        failed = self._failed(run)
        if repair:
            self._count_repairs(run, failed, "retry")
        for record in failed:
            self._next_try(record, by_itself=not repair)
        return self.store.update_run(run_id, state=RunState.READY, detail={})

    def change(self, run_id: str, source: str, lock: Mapping[str, Any], note: str = "") -> RunRecord:
        """Take a new version of the workflow file. It is used for the steps that have not run yet: finished
        steps keep their results, and failed ones run again in their new form."""
        run = self._standing_still(run_id)
        workflow = parse_lock(lock)
        steps = {step.name for step in workflow.every_step}
        failed = [record for record in self._failed(run) if record.key.step in steps]
        self._count_repairs(run, failed, "change")
        version = self.store.add_version(run_id, source, lock, note)
        for record in failed:
            self._next_try(record)
        _write_files(run.folder, version, source, lock)
        self.store.add_event(run_id, "version_added", version=version, note=note)
        return self.store.update_run(run_id, state=RunState.READY, detail={})

    def allow_repairs(self, run_id: str) -> None:
        """The user has stepped in: from now on the supervisor may repair each step ``MAX_REPAIRS`` times
        again."""
        self.store.add_event(run_id, "repairs_allowed")

    def _standing_still(self, run_id: str) -> RunRecord:
        run = self.store.run(run_id)
        if run.state is not RunState.ATTENTION:
            raise ConflictError(
                "run_not_waiting", f"The run {run_id} is {run.state}, so there is nothing to repair"
            )
        return run

    def _failed(self, run: RunRecord) -> list[TryRecord]:
        """The newest try of every step that failed and was not left out with its round."""
        newest = {(record.key.step, record.key.round): record for record in self.store.tries(run.run_id)}
        return [
            record
            for record in newest.values()
            if record.state is StepState.FAILED
            and record.part == run.part
            and not (record.error or {}).get("details", {}).get("round_left_out")
        ]

    def _next_try(self, record: TryRecord, *, by_itself: bool = False) -> None:
        """Let a failed step run once more. ``by_itself``: no agent asked for it."""
        key = record.key
        if by_itself:
            self.store.add_event(key.run_id, "tried_again", step=key.step, round=key.round)
        again = StepKey(key.run_id, key.step, key.round, key.attempt + 1)
        self.store.save_try(TryRecord(again, record.part, StepState.WAITING, reuse=record.reuse))

    def _count_repairs(self, run: RunRecord, failed: list[TryRecord], kind: str) -> None:
        """Save one repair for each failed step; refuse the one that would be too many."""
        done: list[tuple[str, int]] = []
        for event in self.store.events(run.run_id, limit=100_000):
            if event["kind"] == "repairs_allowed":
                done.clear()
            elif event["kind"] == "repair":
                done.append((event["step"], event["round"]))
        for record in failed:
            if done.count((record.key.step, record.key.round)) >= MAX_REPAIRS:
                raise ConflictError(
                    "repair_limit",
                    f"{record.key.step} was repaired {MAX_REPAIRS} times already. Finish with the best model"
                    " so far, or ask the user",
                )
        for record in failed:
            self.store.add_event(
                run.run_id, "repair", step=record.key.step, round=record.key.round, repair=kind
            )

    # ---- what the user and the supervisor see --------------------------------------------------------------
    def results(self, run_id: str) -> Mapping[str, Any]:
        """What the run hands on: its results, or those it has so far when it has not ended yet."""
        run = self.store.run(run_id)
        if run.delivered is not None:
            return run.delivered
        return Driver(self._parts, run, parse_lock(self.store.lock_document(run_id))).results()

    def status(self, run_id: str) -> dict[str, Any]:
        """The run and its steps, for people and agents: each step's state, worker, round and GPU time, how
        far a running step is, what a waiting step waits for, and what failed."""
        run = self.store.run(run_id)
        workflow = parse_lock(self.store.lock_document(run_id))
        newest = {(record.key.step, record.key.round): record for record in self.store.tries(run_id)}
        rounds = self.store.rounds(run_id)

        def view(step: LockedStep, round: int = 0) -> dict[str, Any]:
            return _step_view(step, round, newest.get((step.name, round)), run.folder)

        steps = [view(step) for step in workflow.before_loop]
        for record in rounds:
            steps += [view(step, record.round) for step in workflow.loop.steps]
        if run.part == FINAL:
            steps += [view(step) for step in workflow.final]
        return {
            "run_id": run_id,
            "gear": run.gear,
            "state": run.state.value,
            "reason": run.reason,
            "version": run.version,
            **({"stopping": run.stop_request} if run.stop_request and run.state is RunState.RUNNING else {}),
            **({"round": rounds[-1].round, "max_rounds": workflow.loop.max_rounds} if rounds else {}),
            "gpu_hours": round(sum(record.gpu_seconds for record in self.store.tries(run_id)) / 3600, 3),
            "steps": steps,
            **({"detail": run.detail} if run.detail else {}),
        }

    def driven(self) -> list[str]:
        """The runs that are being driven now."""
        with self._lock:
            return list(self._drivers)

    @property
    def closed(self) -> bool:
        """Whether it drives nothing any more, because the gateway stops."""
        return self._closed

    def close(self) -> None:
        """Stop driving. Running steps stay on their workers; the next ``advance`` finds them again."""
        with self._lock:
            self._closed = True
            drivers = list(self._drivers.values())
        for driver in drivers:
            driver.detach()


def _step_view(step: LockedStep, round: int, record: TryRecord | None, run_folder: Path) -> dict[str, Any]:
    view: dict[str, Any] = {"step": step.name, "uses": step.uses, **({"round": round} if round else {})}
    if record is None:
        return {**view, "state": StepState.WAITING.value}
    view["state"] = record.state.value
    if record.key.attempt > 1:
        view["attempt"] = record.key.attempt
    if record.worker_id:
        view["worker"] = record.worker_id
    if record.gpus:
        view["gpus"] = list(record.gpus)
        view["gpu_hours"] = round_hours(record.gpu_seconds)
    if record.waiting_for:  # also a running step: its worker still pulls the image, or gets the files
        view["waiting_for"] = record.waiting_for
    if record.state is StepState.RUNNING and (progress := progress_of(record.key.folder(run_folder))):
        if record.part == FINAL:  # nobody sees what is measured on the test set
            progress = {name: value for name, value in progress.items() if name not in _MEASURED}
        view["progress"] = progress
    if record.reused_from:
        view["taken_from"] = dict(record.reused_from)
    if record.error:
        view["error"] = {"cause": record.error["cause"], "message": record.error["message"]}
    return view


def round_hours(seconds: float) -> float:
    """GPU-seconds as GPU-hours, to a few seconds."""
    return round(seconds / 3600, 3)


def _write_files(folder: Path, version: int, source: str, lock: Mapping[str, Any]) -> None:
    """The files of a version: the newest ones beside the steps, and each version's own in ``versions/``."""
    kept = folder / VERSIONS_DIR / str(version)
    text = write_yaml(lock, comment=_LOCK_COMMENT)
    for place in (kept, folder):
        place.mkdir(parents=True, exist_ok=True)
        (place / WORKFLOW_FILE).write_text(source, encoding="utf-8")
        (place / LOCK_FILE).write_text(text, encoding="utf-8")


__all__ = ["LOCK_FILE", "MAX_REPAIRS", "WORKFLOW_FILE", "WorkflowEngine"]
