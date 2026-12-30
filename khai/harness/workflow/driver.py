# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One pass over one workflow run: which step starts when, when a round is over, when the loop stops.

Every decision is made in the thread that calls ``Driver.go``. Each running step has a thread of its own
(``tries``) that reports through a queue. Whatever the driver decides is saved before it is acted on, and
everything it knows can be read back from the database, so a pass that is cut off goes on in a new one.

The rules:

- Before the first step starts, the workers pull the images of the file (``images``). Each step then runs in
  the very image that the first worker got, also after a restart.
- A step starts when the steps it needs are over, and steps that do not need each other run side by side.
- A step without a value for an input it must have is skipped, and its outputs are empty.
- Rounds may overlap (``at_once``). A step that reads a value of the loop waits until the round before is
  over. Rounds end, and stop rules are looked at, in the order of the rounds.
- A stop rule ends the loop, or skips it when it fires before the loop. Later rounds are cancelled. The steps
  after the loop still run.
- After a failure nothing new starts; what runs may finish.
- When the budget or the time is used up, everything that runs is stopped. Fixed rules (``code`` steps) may
  still finish the round, so that a model that was just scored is not lost. The loop ends in the first round
  that is cut off.
"""

import logging
import queue
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any

from khai.core.contracts.images import ImageState, is_pinned
from khai.core.cv.validation import atomic_json
from khai.core.errors import KhaiError, ValidationError
from khai.core.workflow.cards import GPU_SANDBOX
from khai.core.workflow.files import REUSE_NEVER, LockedLoop, LockedStep, LockedWorkflow
from khai.core.workflow.names import Cause, Reason, RunState, StepState, StepType
from khai.core.workflow.references import fill
from khai.harness.logs import log_event
from khai.harness.workflow.budget import Budget, RoundCost, StepLimit
from khai.harness.workflow.fingerprints import step_fingerprint
from khai.harness.workflow.images import ImagePort, ImagePulls, Wanted
from khai.harness.workflow.steps import StepCall, StepFailed, StepRunner
from khai.harness.workflow.store import (
    DONE,
    FAILED_ROUND,
    FINAL,
    MAIN,
    OPEN,
    STOPPED_ROUND,
    RoundRecord,
    RunRecord,
    StepKey,
    TryRecord,
    WorkflowStore,
)
from khai.harness.workflow.tries import Ended, Progress, TryThread
from khai.harness.workflow.values import check_settings
from khai.harness.workflow.workers import NoPlace, Placement, Placer

_LOGGER = logging.getLogger(__name__)
_ASKED = (Reason.USER, Reason.SUPERVISOR)  # someone ended the run: not even a fixed rule starts any more


@dataclass(frozen=True)
class DriverOptions:
    """How often the driver looks. ``poll_seconds``: at a running step. ``tick_seconds``: at the budget, the
    clock, a stop request and free workers. ``grace_seconds``: how much longer than its limit a step may
    run before the engine stops it itself (its worker stops it at the limit). ``useful_seconds``: with less
    than this left of the budget or the time, a step in a container is not worth starting.
    ``avoid_seconds``: how long a worker that was lost, or could not take a step, is passed over for that
    step; with no other worker, the step waits as long."""

    poll_seconds: float = 2.0
    tick_seconds: float = 5.0
    grace_seconds: float = 120.0
    useful_seconds: float = 30.0
    avoid_seconds: float = 60.0
    rate_limit_pause_seconds: float = 60.0


@dataclass
class DriverParts:
    """What every driver of an engine shares."""

    store: WorkflowStore
    runners: Mapping[StepType, StepRunner]
    placer: Placer
    options: DriverOptions = field(default_factory=DriverOptions)
    clock: Callable[[], float] = time.time
    # the plans whose saved results a plan may use besides its own
    earlier_plans: Callable[[str], Sequence[str]] = lambda plan_id: ()
    # whether the files that saved outputs name still exist
    holds: Callable[[Mapping[str, Any]], bool] = lambda outputs: True
    images: ImagePort | None = None  # None: a step gets its image when it starts


class _Turn(Enum):
    """What came of a step's turn: its thread runs, it waits for something, or it is over already (skipped,
    taken from a saved result, or refused), so that the next steps can be looked at."""

    RUNS = "runs"
    WAITS = "waits"
    OVER = "over"


@dataclass(frozen=True)
class _LoopStop:
    """Why the loop ends: the rule's reason, and the step and round it fired in (round 0: before the loop)."""

    reason: str
    step: str | None
    round: int


class Driver:
    """One pass over ``run``: its main part, or its ``final`` part once the main part has ended."""

    def __init__(self, parts: DriverParts, run: RunRecord, workflow: LockedWorkflow) -> None:
        self.parts, self.store, self.options = parts, parts.store, parts.options
        self.run, self.workflow, self.part = run, workflow, run.part
        self.loop: LockedLoop | None = workflow.loop
        self.budget = Budget(self.store, run.plan_id, run.limits, run.part, clock=parts.clock)
        self.events: queue.Queue[Progress | Ended | None] = queue.Queue()
        self.threads: dict[StepKey, TryThread] = {}
        self.tries: dict[tuple[str, int], TryRecord] = {}
        for record in self.store.tries(run.run_id):  # in the order they started, so the newest try stays
            self.tries[(record.key.step, record.key.round)] = record
        self.rounds = {record.round: record for record in self.store.rounds(run.run_id)}
        self.inner = {step.id for step in self.loop.steps} if self.loop else set()
        self.main = {
            step.id: step for step in (*workflow.before_loop, *(self.loop.steps if self.loop else ()))
        }
        self.stop = self._saved_stop()  # why the loop ends, once a rule has fired
        self.no_more: str | None = None  # why no further round starts, though no rule has fired
        self.halt: Reason | None = None  # why everything stops
        self.pauses: dict[tuple[str, int], float] = {}  # not before this time: a retry after a rate limit
        self.detached = False
        self.pulls: ImagePulls | None = None
        self.may_start = False  # once the images are there
        self.told: dict[tuple[str, str], ImageState] = {}  # what the events say of the pulls already

    # ---- from outside ------------------------------------------------------------------------------------
    def wake(self) -> None:
        """Look at the database now: a stop was requested, or a GPU became free."""
        self.events.put(None)

    def detach(self) -> None:
        """End the pass and leave running steps on their workers."""
        self.detached = True
        self.wake()

    def results(self) -> dict[str, Any]:
        """What the run would hand on if it ended now."""
        return fill(self.workflow.deliver, self._scope(0))

    # ---- the pass ----------------------------------------------------------------------------------------
    def go(self) -> RunRecord:
        """Drive the run until it ends, stands still for someone's decision, or the gateway closes."""
        try:
            self._begin()
            while not self.detached:
                self._check_limits()
                self._settle()
                if self._waits_for_images():
                    self._take_events()
                    continue
                turns = [self._start(step, round) for step, round in list(self._startable())]
                if _Turn.OVER in turns:
                    continue  # it may be the turn of other steps now
                if not self.threads and _Turn.WAITS not in turns:
                    return self._finish()
                self._take_events()
            return self.store.run(self.run.run_id)
        finally:  # what still runs stays on its worker, and the next pass finds it
            if self.pulls is not None:
                self.pulls.stop()
            for thread in self.threads.values():
                thread.detach()
            for thread in self.threads.values():
                thread.join(self.options.poll_seconds + self.options.tick_seconds)

    def _begin(self) -> None:
        now = self.parts.clock()
        self.run = self.store.update_run(
            self.run.run_id, state=RunState.RUNNING, detail={}, started_at=self.run.started_at or now
        )
        self._event("run_started", part=self.part, version=self.run.version)
        for record in list(self.tries.values()):
            if record.state is StepState.RUNNING:
                self._resume(record)
        self._pull_images()

    # ---- the images --------------------------------------------------------------------------------------
    def _pull_images(self) -> None:
        """Ask the workers for the images of this part that no worker has pulled for the run yet."""
        if self.parts.images is None:
            return
        steps = self.workflow.final if self.part == FINAL else self.main.values()
        wanted = [
            Wanted(step.id, image, step.requirements)
            for step in steps
            if (image := self._image(step)) is not None and image not in self.run.images
        ]
        self.pulls = ImagePulls(
            self.parts.images, self.parts.placer.fleet, wanted, self.wake, self.options.poll_seconds
        )
        self.pulls.start()

    def _waits_for_images(self) -> bool:
        """Whether nothing new may start yet, because the workers still pull. An image that nobody can pull
        ends the main part here, before a step has used any time; a ``final`` step fails alone."""
        if self.pulls is None:
            return False
        self._note_pulls()
        if self.may_start or self.halt is not None:
            return False
        turn = next(self._startable(), None)
        if turn is None:
            return False
        step, round = turn
        record = self._waiting_record(step, round)
        if not self.pulls.is_over():
            self._wait(record, self.pulls.waiting_for())
            return True
        self.may_start = True
        failure = self.pulls.failure() if self.part == MAIN else None
        if failure is not None:
            self._fail(step, record, StepFailed(Cause.IMAGE_PULL_FAILED, failure))
        return False

    def _note_pulls(self) -> None:
        """Save the digests that the workers have told, and what is new about the pulls."""
        pinned = self.pulls.pinned()
        if pinned.items() - self.run.images.items():
            images = {**pinned, **self.run.images}  # the first digest stays
            self.run = self.store.update_run(self.run.run_id, images=images)
        for place, state in self.pulls.states().items():
            if self.told.get(place) != state:
                self.told[place] = state
                worker, image = place
                told = {"image": state.pinned} if state.pinned else {}
                error = {"message": state.error} if state.error else {}
                self._event(f"image_{state.state.value}", worker=worker, name=image, **told, **error)

    def _image(self, step: LockedStep) -> str | None:
        """The address of the image that a worker needs for the step, as the file has it."""
        return step.task.get("image") if self._needs_worker(step) else None

    def _with_image(self, step: LockedStep) -> LockedStep | None:
        """The step in the very image that was pulled for the run. None: no worker has pulled it yet."""
        image = self._image(step)
        if self.pulls is None or image is None or is_pinned(image):
            return step
        pinned = self.run.images.get(image)
        return None if pinned is None else replace(step, task={**step.task, "image": pinned})

    def _waiting_record(self, step: LockedStep, round: int) -> TryRecord:
        return self.tries.get((step.name, round)) or TryRecord(
            StepKey(self.run.run_id, step.name, round, 1), self.part, StepState.WAITING, reuse=step.reuse
        )

    # ---- the pass goes on --------------------------------------------------------------------------------
    def _resume(self, record: TryRecord) -> None:
        """Watch a try again that ran when the gateway stopped."""
        step = self._step_named(record.key.step)
        if step is None:  # a newer version of the file has no such step
            self._save(replace(record, state=StepState.CANCELLED, ended_at=self.parts.clock()))
            self.store.release(record.key)
            return
        placement = Placement(record.worker_id, record.gpus) if record.worker_id else None
        self._watch(self._with_image(step) or step, record, placement, resumed=True)

    def _take_events(self) -> None:
        """Wait for news of the running steps, at most one tick, and take in all there is."""
        try:
            event = self.events.get(timeout=self.options.tick_seconds)
        except queue.Empty:
            return
        while True:
            if isinstance(event, Progress):
                self._progress(event)
            elif isinstance(event, Ended):
                self._ended(event)
            try:
                event = self.events.get_nowait()
            except queue.Empty:
                return

    def _check_limits(self) -> None:
        """Stop everything when the plan's budget or time is used up, or when someone asked for it."""
        asked = self.store.run(self.run.run_id).stop_request
        if asked and self.halt not in _ASKED:
            self._halt(Reason(asked))
        elif self.halt is None and (reason := self.budget.spent()) is not None:
            self._halt(reason)

    def _halt(self, reason: Reason) -> None:
        """Stop every running step. A fixed rule takes no time and cannot be cut off, so it may finish."""
        self.halt = reason
        self._event("halted", reason=reason.value)
        for thread in self.threads.values():
            if thread.call.step.type is not StepType.CODE:
                thread.stop()

    # ---- the order of the steps ---------------------------------------------------------------------------
    def _startable(self) -> Iterator[tuple[LockedStep, int]]:
        """The steps whose turn it is, in the order of the file; earlier rounds first. A ``final`` step does
        not wait for the others: one score that failed does not take the other one away."""
        if self.halt in _ASKED or (self.part == MAIN and self._failures()):
            return
        for step, round in self._places():
            record = self.tries.get((step.name, round))
            if record is not None and record.state is not StepState.WAITING:
                continue
            if self.halt is not None and step.type is not StepType.CODE:
                continue
            if all(self._over(need, round) for need in step.needs):
                yield step, round

    def _places(self) -> Iterator[tuple[LockedStep, int]]:
        """Every step that may run in this part now, with its round: rounds that are not open, and a round
        that a rule has ended, are left out."""
        if self.part == FINAL:
            yield from ((step, 0) for step in self.workflow.final)
            return
        for item in self.workflow.steps:
            if isinstance(item, LockedStep):
                yield item, 0
                continue
            for record in self._open_rounds():
                if self._held(record.round):
                    continue
                before_is_over = record.round == 1 or self._closed(record.round - 1)
                for step in item.steps:
                    if before_is_over or not step.reads_round_before:
                        yield step, record.round

    def _over(self, need: str, round: int) -> bool:
        """Whether the step or the loop a step needs is over. The ``final`` part takes what the main part
        left: a step that never ran has empty outputs."""
        if self.loop is not None and need == self.loop.id:
            return self.part == FINAL or self._loop_over()
        step = self.main.get(need)
        if step is None:
            record = next((self.tries.get((s.name, 0)) for s in self.workflow.final if s.id == need), None)
            return record is not None and record.state.ended
        if self.part == FINAL:
            return True
        record = self.tries.get((step.name, round if need in self.inner else 0))
        return record is not None and record.state in (StepState.SUCCEEDED, StepState.SKIPPED)

    # ---- rounds and stop rules ----------------------------------------------------------------------------
    def _settle(self) -> None:
        """Bring rounds and stop rules up to date with the steps that have ended."""
        if self.part == FINAL or self.loop is None:
            self._note_stop_without_loop()
            return
        if self.stop is None:
            self.stop = self._stop_before_loop()
        while self._settle_round():
            pass
        self._open_more()

    def _settle_round(self) -> bool:
        """Look at the first open round: check its stop rules, and close it when it is over. Whether it was
        closed, so the next one can be looked at."""
        record = next(iter(self._open_rounds()), None)
        if record is None:
            return False
        counts, stop = self._round_rules(record.round)
        if stop is not None and self.stop is None:
            self.stop = stop
            self._event("loop_stopped", step=stop.step, round=stop.round, reason=stop.reason)
            for thread in self._threads_after(record.round):
                thread.stop()
        if not self._round_done(record.round):
            return False
        failed, ended = self._round_failed(record.round), self.stop
        if ended is None and self.halt is not None and not self._round_complete(record.round):
            # the loop ends in this round, whatever the rules of a later one say
            ended = self.stop = _LoopStop(self.halt.value, None, record.round)
        state = FAILED_ROUND if failed else STOPPED_ROUND if ended and ended.round <= record.round else DONE
        before = self._variables(record.round)
        closed = replace(
            record,
            state=state,
            variables=before if failed else self._next_variables(record.round, before),
            counts=record.counts if failed else counts,
            stop={"reason": ended.reason, "step": ended.step} if state == STOPPED_ROUND else None,
            ended_at=self.parts.clock(),
        )
        self._save_round(closed)
        self._event(
            "round_ended", round=record.round, state=state, gpu_seconds=self._cost(record.round).gpu_seconds
        )
        return True

    def _round_done(self, round: int) -> bool:
        """Whether nothing more happens in a round: no step runs, and none is left that will."""
        if any(thread.call.key.round == round for thread in self.threads.values()):
            return False
        if self.halt is not None:
            return not any(step_round == round for _, step_round in self._startable())
        return self._held(round) or self._round_complete(round)

    def _round_complete(self, round: int) -> bool:
        """Whether every step of the round has had its turn."""
        return all(self._over(step.id, round) for step in self.loop.steps)

    def _open_more(self) -> None:
        """Start further rounds, as many as may overlap, while there are rounds, budget and time left."""
        loop = self.loop
        if not all(self._over(need, 0) for need in loop.needs):
            return
        while self.stop is None and self.halt is None and self.no_more is None and not self._failures():
            number, open_rounds = len(self.rounds) + 1, self._open_rounds()
            if number > loop.max_rounds:
                self.no_more = Reason.MAX_ROUNDS.value
                return
            if len(open_rounds) >= loop.at_once:
                return
            misfit = self.budget.next_round_fits(
                self._last_cost(), [self._cost(record.round) for record in open_rounds]
            )
            if misfit is not None:
                self.no_more = misfit.value
                self._event("no_more_rounds", round=number - 1, reason=misfit.value)
                return
            self._save_round(RoundRecord(number, OPEN, None, {}, None, self.parts.clock()))
            self._event("round_started", round=number)

    def _loop_over(self) -> bool:
        """Whether the loop does nothing more: it was stopped or ran out of rounds, and no round is open."""
        ended = self.stop is not None or self.no_more is not None or self.halt is not None
        return ended and not self._open_rounds()

    def _open_rounds(self) -> list[RoundRecord]:
        return [self.rounds[number] for number in sorted(self.rounds) if self.rounds[number].state == OPEN]

    def _closed(self, round: int) -> bool:
        return round in self.rounds and self.rounds[round].state != OPEN

    def _held(self, round: int) -> bool:
        """Whether nothing new starts in an open round: the loop has stopped in it or before it, or one of its
        own rules has fired and only waits for the rounds before it to be over."""
        if self.stop is not None and self.stop.round <= round:
            return True
        return self._round_rules(round)[1] is not None or self._round_failed(round)

    def _round_failed(self, round: int) -> bool:
        """Whether a step of the round failed for good and the loop goes on without the round."""
        records = (self.tries.get((step.name, round)) for step in self.loop.steps)
        return any(record is not None and self._left_out(record) for record in records)

    def _left_out(self, record: TryRecord) -> bool:
        """Whether a failed step only costs its round. A problem outside the step does not count as a failed
        round, because the round could still work."""
        return bool(
            record.state is StepState.FAILED and (record.error or {}).get("details", {}).get("round_left_out")
        )

    def _round_rules(self, round: int) -> tuple[dict[str, int], _LoopStop | None]:
        """The stop rules of a round's finished steps: the new ``in_a_row`` counts, and the first rule that
        fires, in the order of the file."""
        counts, stop = dict(self._counts(round)), None
        for step in self.loop.steps:
            record = self.tries.get((step.name, round))
            if record is None or record.state is not StepState.SUCCEEDED:
                continue
            for number, rule in enumerate(step.stop_if):
                name, needed = f"{step.id}/{number}", rule.get("in_a_row")
                if "in_a_row" in rule and needed is None:
                    continue  # the plan leaves the number empty, so the rule is off
                holds = _holds(rule, record.outputs)
                if needed is not None:
                    counts[name] = counts.get(name, 0) + 1 if holds else 0
                    holds = counts[name] >= needed
                if holds and stop is None:
                    stop = _LoopStop(rule["reason"], step.name, round)
        return counts, stop

    def _counts(self, round: int) -> Mapping[str, int]:
        """The ``in_a_row`` counts after the last round before ``round`` that counted."""
        earlier = [self.rounds[number] for number in sorted(self.rounds) if number < round]
        return next((record.counts for record in reversed(earlier) if record.state == DONE), {})

    def _stop_before_loop(self) -> _LoopStop | None:
        """The first stop rule that fired in a step outside the loop. A rule that counts rounds in a row has
        no meaning there."""
        for step in self.workflow.before_loop:
            record = self.tries.get((step.name, 0))
            if record is None or record.state is not StepState.SUCCEEDED:
                continue
            for rule in step.stop_if:
                if "in_a_row" not in rule and _holds(rule, record.outputs):
                    self._event("loop_stopped", step=step.name, round=0, reason=rule["reason"])
                    return _LoopStop(rule["reason"], step.name, 0)
        return None

    def _note_stop_without_loop(self) -> None:
        if self.part == MAIN and self.stop is None:
            self.stop = self._stop_before_loop()

    def _saved_stop(self) -> _LoopStop | None:
        """The stop a round was closed with in an earlier pass."""
        for record in self.rounds.values():
            if record.state == STOPPED_ROUND and record.stop:
                return _LoopStop(record.stop["reason"], record.stop["step"], record.round)
        return None

    def _threads_after(self, round: int) -> list[TryThread]:
        return [thread for thread in self.threads.values() if thread.call.key.round > round]

    # ---- values ------------------------------------------------------------------------------------------
    def _scope(self, round: int) -> dict[str, Any]:
        """What the references of a step in ``round`` read (0: outside the loop)."""
        steps = {}
        for step in (*self.main.values(), *self.workflow.final):
            record = self.tries.get((step.name, round if step.id in self.inner else 0))
            done = record is not None and record.state is StepState.SUCCEEDED
            steps[step.id] = {"outputs": record.outputs if done else {}}
        return {
            "steps": steps,
            "vars": self._variables(round) if round else self._last_variables(),
            "gears": self.run.handed,
            "loop": {"round": round} if round else {},
        }

    def _variables(self, round: int) -> Mapping[str, Any]:
        """The values the loop hands to ``round``: those of the last round before it, or the start values."""
        for number in range(round - 1, 0, -1):
            record = self.rounds.get(number)
            if record is not None and record.variables is not None:
                return record.variables
        return self._start_variables()

    def _last_variables(self) -> Mapping[str, Any]:
        return self._variables(len(self.rounds) + 1) if self.loop is not None else {}

    def _start_variables(self) -> dict[str, Any]:
        scope = {
            "steps": {
                step.id: {"outputs": record.outputs}
                for step in self.workflow.before_loop
                if (record := self.tries.get((step.name, 0))) and record.state is StepState.SUCCEEDED
            },
            "gears": self.run.handed,
        }
        return {name: fill(rule["start"], scope) for name, rule in self.loop.variables.items()}

    def _next_variables(self, round: int, before: Mapping[str, Any]) -> dict[str, Any]:
        """What a round hands on. A value the round did not make keeps the one from before."""
        scope = self._scope(round)
        values = {name: fill(rule["next"], scope) for name, rule in self.loop.variables.items()}
        return {name: before.get(name) if value is None else value for name, value in values.items()}

    # ---- one step ----------------------------------------------------------------------------------------
    def _start(self, step: LockedStep, round: int) -> _Turn:
        """Start a step whose turn it is."""
        place = (step.name, round)
        record = self._waiting_record(step, round)
        if self.pauses.get(place, 0.0) > time.monotonic():
            return _Turn.WAITS
        if step.type not in self.parts.runners:
            self._fail(step, record, StepFailed(Cause.BAD_REQUEST, f"This KHAI cannot run {step.type} steps"))
            return _Turn.OVER
        scope, pulled = self._scope(round), self._with_image(step)
        try:
            inputs = fill(step.inputs, scope)
            if any(inputs.get(name) is None for name in step.skip_if_empty):
                self._skip(record, [name for name in step.skip_if_empty if inputs.get(name) is None])
                return _Turn.OVER
            if pulled is None:
                return self._start_without_image(step, record)
            step = pulled
            settings = check_settings(fill(step.settings, scope), step.check_with)
            runtime = fill(step.runtime, scope)
            fingerprint = step_fingerprint(step, inputs, settings, scope["loop"])
        except (StepFailed, KhaiError) as error:
            failed = error if isinstance(error, StepFailed) else StepFailed(Cause.BAD_REQUEST, error.message)
            self._fail(step, record, failed)
            return _Turn.OVER
        request = {"inputs": inputs, "with": settings, "runtime": runtime}
        if self._take_saved(step, replace(record, fingerprint=fingerprint, request=request)):
            return _Turn.OVER
        same = self._running_with(fingerprint)
        if same is not None:
            self._wait(record, f"{same}, which does the same work")
            return _Turn.WAITS
        limit = self.budget.step_limit(step)
        placement = None
        if self._needs_worker(step):
            if limit.reason is not None and limit.seconds < self.options.useful_seconds:
                self._halt(limit.reason)
                return _Turn.OVER
            most = self.run.limits.gpus
            placement = self.parts.placer.place(record.key, step, self._near(step, round), most)
            if isinstance(placement, NoPlace):
                self._wait(record, placement.waiting_for)
                return _Turn.WAITS
        request |= _limit_fields(limit)
        started = replace(
            record,
            state=StepState.RUNNING,
            fingerprint=fingerprint,
            request=request,
            waiting_for=None,
            worker_id=placement.worker_id if placement else None,
            gpus=placement.gpus if placement else (),
            started_at=self.parts.clock(),
            error=None,
        )
        self._save(started)  # before anything starts, so a restart finds the step
        atomic_json(self._folder(started.key) / "request.json", request)
        self._event(
            "step_started",
            step=step.name,
            round=round,
            attempt=record.key.attempt,
            worker=started.worker_id,
            gpus=list(started.gpus),
        )
        self._watch(step, started, placement, resumed=False)
        return _Turn.RUNS

    def _start_without_image(self, step: LockedStep, record: TryRecord) -> _Turn:
        """What becomes of a step whose image is only known by its tag so far."""
        image = self._image(step)
        failure = self.pulls.failure(image)
        if failure is not None:
            self._fail(step, record, StepFailed(Cause.IMAGE_PULL_FAILED, failure))
            return _Turn.OVER
        self._wait(record, self.pulls.waiting_for(image))
        return _Turn.WAITS

    def _watch(
        self, step: LockedStep, record: TryRecord, placement: Placement | None, *, resumed: bool
    ) -> None:
        request = record.request
        call = StepCall(
            key=record.key,
            plan_id=self.run.plan_id,
            step=step,
            inputs=request["inputs"],
            settings=request["with"],
            runtime=request["runtime"],
            scope={"loop": {"round": record.key.round} if record.key.round else {}},
            folder=self._folder(record.key),
            limit_seconds=request["limit_seconds"],
            placement=placement,
            used_seconds=record.program_seconds,
        )
        thread = TryThread(
            self.parts.runners[step.type],
            call,
            self.events,
            resumed=resumed,
            poll_seconds=self.options.poll_seconds,
            grace_seconds=self.options.grace_seconds,
        )
        self.threads[record.key] = thread
        thread.start()

    def _needs_worker(self, step: LockedStep) -> bool:
        return step.type is StepType.DOCKER or step.requirements.get("sandbox") == GPU_SANDBOX

    def _near(self, step: LockedStep, round: int) -> list[str]:
        """The workers that ran the steps this one needs, the nearest first: the files are there already."""
        found = []
        for need in reversed(step.needs):
            needed = self.main.get(need)
            record = needed and self.tries.get((needed.name, round if need in self.inner else 0))
            if record and record.worker_id and record.worker_id not in found:
                found.append(record.worker_id)
        return found

    def _take_saved(self, step: LockedStep, record: TryRecord) -> bool:
        """Take the saved result of the same work, if there is one."""
        if step.reuse == REUSE_NEVER:
            return False
        plans = self.parts.earlier_plans(self.run.plan_id)
        saved = self.store.saved_result(record.fingerprint, plans, self.run.plan_id)
        if saved is None or not self.parts.holds(saved.outputs):
            return False
        now = self.parts.clock()
        source = saved.reused_from or asdict(saved.key)  # the try whose program really made it
        self._save(
            replace(
                record,
                state=StepState.SUCCEEDED,
                outputs=saved.outputs,
                reused_from=source,
                waiting_for=None,
                started_at=now,
                ended_at=now,
            )
        )
        folder = self._folder(record.key)
        atomic_json(folder / "request.json", record.request)
        atomic_json(folder / "result.json", {"outputs": saved.outputs, "reused_from": source})
        self._event("step_reused", step=step.name, round=record.key.round, source=source)
        return True

    def _running_with(self, fingerprint: str) -> str | None:
        """The running step that does the same work, if one does."""
        for key in self.threads:
            record = self.tries.get((key.step, key.round))
            if record is not None and record.fingerprint == fingerprint and record.reuse != REUSE_NEVER:
                return str(key)
        return None

    def _skip(self, record: TryRecord, empty: list[str]) -> None:
        now = self.parts.clock()
        self._save(
            replace(
                record,
                state=StepState.SKIPPED,
                waiting_for=None,
                started_at=now,
                ended_at=now,
                request={"empty_inputs": empty},
            )
        )
        self._event("step_skipped", step=record.key.step, round=record.key.round, empty=empty)

    def _wait(self, record: TryRecord, waiting_for: str) -> None:
        """Save what a step waits for, when that is news."""
        saved = self.tries.get((record.key.step, record.key.round))
        if saved is None or saved.waiting_for != waiting_for:
            self._save(replace(record, waiting_for=waiting_for))
            self._event("step_waiting", step=record.key.step, round=record.key.round, waiting_for=waiting_for)

    # ---- news of a step ----------------------------------------------------------------------------------
    def _progress(self, event: Progress) -> None:
        record = self.tries[(event.key.step, event.key.round)]
        if event.status.waiting_for:
            self._wait(record, event.status.waiting_for)
        elif record.waiting_for:
            self._save(replace(record, waiting_for=None))
        seconds = event.status.program_seconds
        if seconds > 0:
            self.store.use_time(event.key, seconds, seconds * len(record.gpus))

    def _ended(self, event: Ended) -> None:
        thread = self.threads.pop(event.key)
        step, record = thread.call.step, self.tries[(event.key.step, event.key.round)]
        seconds = max(record.program_seconds, event.status.program_seconds)
        record = replace(
            record,
            program_seconds=seconds,
            gpu_seconds=seconds * len(record.gpus),
            uncertain=event.status.uncertain,
            waiting_for=None,
        )
        self.store.release(event.key)
        if event.state is StepState.WAITING:
            if record.worker_id:
                self.parts.placer.avoid(
                    event.key, record.worker_id, self.options.avoid_seconds, event.waiting_for
                )
            else:
                self.pauses[(event.key.step, event.key.round)] = time.monotonic() + self.options.tick_seconds
            self._save(
                replace(
                    record,
                    state=StepState.WAITING,
                    worker_id=None,
                    gpus=(),
                    started_at=None,
                    waiting_for=event.waiting_for,
                )
            )
            self._event("step_waiting", step=step.name, round=event.key.round, waiting_for=event.waiting_for)
        elif event.state is StepState.SUCCEEDED:
            self._succeed(step, record, event.outputs)
        elif event.state is StepState.CANCELLED:
            self._save(
                replace(
                    record,
                    state=StepState.CANCELLED,
                    ended_at=self.parts.clock(),
                    error=event.error.to_dict() if event.error else None,
                )
            )
            self._event("step_ended", step=step.name, round=event.key.round, state=StepState.CANCELLED.value)
        else:
            self._failed(step, record, event.error)

    def _succeed(
        self,
        step: LockedStep,
        record: TryRecord,
        outputs: Mapping[str, Any],
        error: Mapping[str, Any] | None = None,
    ) -> None:
        atomic_json(
            self._folder(record.key) / "result.json",
            {"outputs": outputs, **({"error": error} if error else {})},
        )
        self._save(
            replace(
                record,
                state=StepState.SUCCEEDED,
                outputs=outputs,
                error=error,
                waiting_for=None,
                ended_at=self.parts.clock(),
            )
        )
        self._event(
            "step_ended",
            step=step.name,
            round=record.key.round,
            state=StepState.SUCCEEDED.value,
            gpu_seconds=round(record.gpu_seconds, 1),
        )

    def _failed(self, step: LockedStep, record: TryRecord, error: StepFailed) -> None:
        """A try failed: try again, use the card's fallback, leave the round out, or stand still."""
        request = record.request or {}
        if error.cause is Cause.TIMEOUT and request.get("limit_reason"):
            # the program reached the end of the plan's budget or time, not its own time limit
            if self.halt is None:
                self._halt(Reason(request["limit_reason"]))
            self._save(
                replace(
                    record,
                    state=StepState.CANCELLED,
                    ended_at=self.parts.clock(),
                    error={**error.to_dict(), "cause": Cause.BUDGET.value},
                )
            )
            self._event(
                "step_ended",
                step=step.name,
                round=record.key.round,
                state=StepState.CANCELLED.value,
                cause=Cause.BUDGET.value,
            )
            return
        if (
            error.cause.value in step.retry_on
            and record.key.attempt < step.max_attempts
            and self.halt is None
        ):
            self._try_again(record, error)
            return
        if step.on_error is not None:
            use = {name: step.on_error["use"].get(name) for name in step.outputs}
            self._succeed(step, record, use, error.to_dict())
            return
        self._fail(step, record, error)

    def _try_again(self, record: TryRecord, error: StepFailed) -> None:
        """Save the failed try and prepare the next one, on another worker when one fits."""
        key = record.key
        self._save(
            replace(record, state=StepState.FAILED, ended_at=self.parts.clock(), error=error.to_dict())
        )
        if record.worker_id and error.cause.outside:
            recovery = f"the worker {record.worker_id}, which just had a problem ({error.cause})"
            self.parts.placer.avoid(key, record.worker_id, self.options.avoid_seconds, recovery)
        if error.cause is Cause.RATE_LIMITED:
            self.pauses[(key.step, key.round)] = time.monotonic() + self.options.rate_limit_pause_seconds
        again = StepKey(key.run_id, key.step, key.round, key.attempt + 1)
        self._save(TryRecord(again, record.part, StepState.WAITING, reuse=record.reuse))
        self._event(
            "step_retried",
            step=key.step,
            round=key.round,
            attempt=again.attempt,
            cause=error.cause.value,
            message=error.message,
        )

    def _fail(self, step: LockedStep, record: TryRecord, error: StepFailed) -> None:
        """A step failed for good. In a loop that may lose rounds only its round is lost."""
        saved = error.to_dict()
        if step.id in self.inner and self.part == MAIN and not error.cause.outside:
            lost = sum(self._round_failed(number) for number in self.rounds)
            if self._round_failed(record.key.round) or lost < self.loop.allow_failed:
                saved["details"] = {**saved["details"], "round_left_out": True}
                for thread in self.threads.values():
                    if thread.call.key.round == record.key.round:
                        thread.stop()
        self._save(
            replace(
                record,
                state=StepState.FAILED,
                waiting_for=None,
                error=saved,
                started_at=record.started_at or self.parts.clock(),
                ended_at=self.parts.clock(),
            )
        )
        atomic_json(self._folder(record.key) / "error.json", saved)
        self._event(
            "step_ended",
            step=step.name,
            round=record.key.round,
            state=StepState.FAILED.value,
            cause=error.cause.value,
            message=error.message,
        )

    def _failures(self) -> list[TryRecord]:
        """The failed steps that somebody has to decide about."""
        return [
            record
            for (name, _), record in self.tries.items()
            if record.state is StepState.FAILED
            and record.part == self.part
            and not self._left_out(record)
            and self._step_named(name) is not None
        ]

    # ---- the end of the pass -----------------------------------------------------------------------------
    def _finish(self) -> RunRecord:
        """Nothing runs and nothing waits: save how the run stands."""
        failures = self._failures()
        detail = {
            **({"failures": [_failure(record) for record in failures]} if failures else {}),
            **({"halted": self.halt.value} if self.halt else {}),
        }
        if self.part == FINAL:
            return self._end(RunState.ENDED, self.run.reason, {"final": detail} if detail else {})
        if self.halt in _ASKED:
            state = RunState.CANCELLED if self.halt is Reason.USER else RunState.ENDED
            return self._end(state, self.halt.value, detail)
        if failures and self.halt is None:
            self._event("attention", **detail)
            self.run = self.store.update_run(self.run.run_id, state=RunState.ATTENTION, detail=detail)
            return self.run
        rule = self.stop.reason if self.stop else None
        reason = rule or (self.halt.value if self.halt else None) or self.no_more or Reason.COMPLETED.value
        if self.halt is None:
            self._check_nothing_is_left()
        return self._end(RunState.ENDED, reason, detail)

    def _check_nothing_is_left(self) -> None:
        """A step that never got its turn would mean that the order of the file is wrong."""
        left = [step.name for step in self.workflow.before_loop if (step.name, 0) not in self.tries]
        if left or (self.loop is not None and not self._loop_over()):
            raise ValidationError(
                "workflow_stuck",
                f"The workflow {self.run.run_id} stands still, but steps are left",
                {"steps": left},
            )

    def _end(self, state: RunState, reason: str | None, detail: Mapping[str, Any]) -> RunRecord:
        changes: dict[str, Any] = {
            "state": state,
            "reason": reason,
            "detail": detail,
            "ended_at": self.parts.clock(),
        }
        if self.part == MAIN:
            changes["delivered"] = self.results()
        self.run = self.store.update_run(self.run.run_id, **changes)
        self._event("run_ended", part=self.part, state=state.value, reason=reason)
        return self.run

    # ---- small helpers -----------------------------------------------------------------------------------
    def _step_named(self, name: str) -> LockedStep | None:
        steps = (*self.main.values(), *self.workflow.final)
        return next((step for step in steps if step.name == name), None)

    def _cost(self, round: int) -> RoundCost:
        """What a round has used so far."""
        record = self.rounds[round]
        used = sum(
            max(tried.gpu_seconds, 0.0)
            for tried in self.store.tries(self.run.run_id)
            if tried.key.round == round
        )
        return RoundCost(used, (record.ended_at or self.parts.clock()) - record.started_at)

    def _last_cost(self) -> RoundCost | None:
        """What the last round that ran to its end took."""
        done = [number for number in sorted(self.rounds) if self.rounds[number].state == DONE]
        return self._cost(done[-1]) if done else None

    def _folder(self, key: StepKey) -> Path:
        folder = key.folder(self.run.folder)
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def _save(self, record: TryRecord) -> None:
        self.tries[(record.key.step, record.key.round)] = record
        self.store.save_try(record)

    def _save_round(self, record: RoundRecord) -> None:
        self.rounds[record.round] = record
        self.store.save_round(self.run.run_id, record)

    def _event(self, kind: str, *, step: str | None = None, round: int | None = None, **data: Any) -> None:
        self.store.add_event(self.run.run_id, kind, step=step, round=round, **data)
        log_event(
            _LOGGER,
            f"workflow.{kind}",
            run_id=self.run.run_id,
            plan_id=self.run.plan_id,
            step=step,
            round=round,
            **data,
        )


def _holds(rule: Mapping[str, Any], outputs: Mapping[str, Any] | None) -> bool:
    """Whether the value a stop rule names equals the one it waits for; ``true`` is not ``1``."""
    value, wanted = fill(rule["value"], {"outputs": outputs or {}}), rule["equals"]
    return isinstance(value, bool) == isinstance(wanted, bool) and value == wanted


def _limit_fields(limit: StepLimit) -> dict[str, Any]:
    return {"limit_seconds": limit.seconds, "limit_reason": limit.reason.value if limit.reason else None}


def _failure(record: TryRecord) -> dict[str, Any]:
    """A failed step as the supervisor and the user see it."""
    return {
        "step": record.key.step,
        "round": record.key.round,
        "attempt": record.key.attempt,
        "worker": record.worker_id,
        **(record.error or {}),
    }


__all__ = ["Driver", "DriverOptions", "DriverParts"]
