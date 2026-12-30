# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Helpers for the workflow engine's tests: compiled files in a few lines, workers with GPUs, and programs
that do what a test says.

``Programs`` stands in for the containers on the workers. It lives outside the engine, as real containers do,
so a test can close an engine and give the same programs to a new one.
"""

import threading
import time
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import GpuInfo, OutdatedWorker, WorkerRegistration
from khai.core.workflow.names import LOCK_VERSION, Cause, StepState, StepType
from khai.harness.workflow.driver import DriverOptions
from khai.harness.workflow.engine import WorkflowEngine
from khai.harness.workflow.steps import StepCall, StepDeferred, StepFailed, StepStatus
from khai.harness.workflow.steps.code import CodeSteps
from khai.harness.workflow.store import NewRun, RunLimits, StepKey, WorkflowStore

A100, RTX = "NVIDIA A100 80GB PCIe", "NVIDIA RTX PRO 6000 Blackwell Server Edition"
FAST = DriverOptions(
    poll_seconds=0.004,
    tick_seconds=0.02,
    grace_seconds=5.0,
    avoid_seconds=0.03,
    rate_limit_pause_seconds=0.05,
)
WAIT = 60.0  # when a test gives up. Most waits take milliseconds, but a busy disk makes each save slow


def step(
    id: str,
    *,
    needs: Iterable[str] = (),
    type: str = "docker",
    gpu: int = 0,
    inputs: Mapping[str, Any] | None = None,
    settings: Mapping[str, Any] | None = None,
    outputs: Iterable[str] | Mapping[str, Any] = ("out",),
    task: Mapping[str, Any] | None = None,
    requirements: Mapping[str, Any] | None = None,
    timeout: int = 3600,
    attempts: int = 1,
    retry_on: Iterable[str] = (),
    **more: Any,
) -> dict[str, Any]:
    """One step of a compiled file. ``more``: any other field of it (``stop_if``, ``on_error``, ``reuse``)."""
    listed = outputs if isinstance(outputs, Mapping) else {name: {"required": False} for name in outputs}
    return {
        "id": id,
        "uses": f"test-{id.rsplit('.', 1)[-1].replace('_', '-')}",
        "skill": {"version": "1.0", "fingerprint": "f"},
        "needs": list(needs),
        "task": {"type": type, **(task or {})},
        "requirements": {"gpu": gpu, **(requirements or {})},
        "inputs": dict(inputs or {}),
        "with": dict(settings or {}),
        "outputs": dict(listed),
        "timeout": timeout,
        "retry": {"max_attempts": attempts, "on": list(retry_on)},
        **more,
    }


def loop(
    id: str,
    steps: list[dict[str, Any]],
    *,
    needs: Iterable[str] = (),
    max_rounds: int = 3,
    at_once: int = 1,
    allow_failed: int = 0,
    vars: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The loop of a compiled file; its steps get their full names."""
    named = [{**one, "id": f"{id}.{one['id']}"} for one in steps]
    return {
        "id": id,
        "needs": list(needs),
        "loop": {
            "max_rounds": max_rounds,
            "at_once": at_once,
            "allow_failed": allow_failed,
            "vars": dict(vars or {}),
            "steps": named,
        },
    }


def lock(
    *steps: dict[str, Any],
    final: Iterable[dict[str, Any]] = (),
    deliver: Mapping[str, str] | None = None,
    plan: str = "plan-1",
    gear: str = "data_gear",
) -> dict[str, Any]:
    """A compiled file."""
    first = next(iter(steps))
    return {
        "apiVersion": LOCK_VERSION,
        "kind": "Workflow",
        "metadata": {"name": "test", "plan": plan, "gear": gear},
        "steps": list(steps),
        "final": list(final),
        "deliver": dict(deliver or {"result": f"${{steps.{first['id']}.outputs.out}}"}),
    }


def worker(worker_id: str, *names: str) -> WorkerRegistration:
    """A registered worker with one GPU of each name, indexed in order."""
    return WorkerRegistration(
        worker_id=worker_id,
        instance_id=f"{worker_id}-boot",
        scope=AccessScope(user_id="user", workspace_id="workspace"),
        target_id=f"{worker_id}-host",
        gpus=tuple(GpuInfo(index=index, name=name, memory_mib=97_887) for index, name in enumerate(names)),
    )


class Workers:
    """The registered workers; a test connects and disconnects them."""

    def __init__(self, *workers: WorkerRegistration) -> None:
        self.connected = list(workers)
        self.outdated: list[OutdatedWorker] = []

    def workers(self) -> list[WorkerRegistration]:
        """The workers connected now."""
        return list(self.connected)

    def outdated_workers(self) -> list[OutdatedWorker]:
        """Those that the gateway cannot use for their version."""
        return list(self.outdated)


class Program:
    """One program a step started: it runs until its play ends it."""

    def __init__(self, call: StepCall) -> None:
        self.key, self.placement = call.key, call.placement
        self.inputs, self.settings = dict(call.inputs), dict(call.settings)
        self.image = call.step.task.get("image")
        self.limit_seconds = call.limit_seconds
        self.state = StepState.RUNNING
        self.outputs: Mapping[str, Any] = {}
        self.error: StepFailed | None = None
        self.seconds = 0.0

    def succeed(self, seconds: float | None = None, **outputs: Any) -> None:
        """End well with ``outputs``."""
        self.seconds = self.seconds if seconds is None else seconds
        self.outputs, self.state = outputs, StepState.SUCCEEDED

    def fail(self, cause: Cause = Cause.PROGRAM_ERROR, message: str = "it failed") -> None:
        """End with a failure."""
        self.error, self.state = StepFailed(cause, message), StepState.FAILED


Play = Callable[[Program], None]


class Programs:
    """The containers of a test. ``plays``: what the program of a step does when it starts, by step name or
    ``name#round``; it may end the program at once, or leave it running for the test to end. A step without a
    play ends well at once, with its step name and round as ``out``."""

    def __init__(self, **plays: Play) -> None:
        self.plays: dict[str, Play] = {name.replace("__", "."): play for name, play in plays.items()}
        self.started: list[Program] = []
        self.by_key: dict[StepKey, Program] = {}
        self.released: list[StepKey] = []
        self.lock = threading.RLock()
        self.refuse_stop = False

    # ---- the four calls of a step runner
    def start(self, call: StepCall) -> None:
        """Start the program, once."""
        with self.lock:
            if call.key in self.by_key:
                return
            program = Program(call)
            play = self.plays.get(f"{call.key.step}#{call.key.round}") or self.plays.get(call.key.step)
            if play is None:
                program.succeed(out=self.named(call.key))
            else:
                play(program)
            self.by_key[call.key] = program
            self.started.append(program)

    def poll(self, call: StepCall) -> StepStatus:
        """The program's state."""
        with self.lock:
            program = self.by_key.get(call.key)
            if program is None:
                return StepStatus(StepState.WAITING)
            return StepStatus(program.state, program.seconds, error=program.error)

    def cancel(self, call: StepCall) -> StepStatus:
        """Stop the program if it runs, and let go of its container."""
        with self.lock:
            if self.refuse_stop:
                raise StepFailed(Cause.WORKER_LOST, "the worker does not answer")
            self.released.append(call.key)
            program = self.by_key.get(call.key)
            if program is not None and program.state is StepState.RUNNING:
                program.state = StepState.CANCELLED
            return StepStatus(StepState.CANCELLED, program.seconds if program else 0.0)

    def outputs(self, call: StepCall) -> Mapping[str, Any]:
        """The program's outputs; its container goes."""
        with self.lock:
            self.released.append(call.key)
            return self.by_key[call.key].outputs

    # ---- what a test asks
    @staticmethod
    def named(key: StepKey) -> str:
        """What a step without a play puts out: ``mine`` or ``rounds.mine#2``."""
        return f"{key.step}#{key.round}" if key.round else key.step

    def names(self) -> list[str]:
        """Every program that was started, in order: ``rounds.mine#2``, ``eval``, ``eval~2`` (a second try)"""
        with self.lock:
            return [
                self.named(program.key) + (f"~{program.key.attempt}" if program.key.attempt > 1 else "")
                for program in self.started
            ]

    def running(self) -> list[str]:
        """The programs that run now."""
        with self.lock:
            return [self.named(one.key) for one in self.started if one.state is StepState.RUNNING]

    def program(self, name: str) -> Program:
        """The newest program of ``name``; waits until it has started."""
        until(lambda: name in [self.named(one.key) for one in self.started], f"{name} starts")
        with self.lock:
            return [one for one in self.started if self.named(one.key) == name][-1]


def ends(seconds: float = 0.0, **outputs: Any) -> Play:
    """A play that ends well at once after ``seconds`` of program time."""
    return lambda program: program.succeed(seconds, **outputs)


def fails(
    cause: Cause = Cause.PROGRAM_ERROR,
    message: str = "it failed",
    *,
    times: int | None = None,
    then: Play | None = None,
) -> Play:
    """A play that fails, always or only the first ``times`` tries."""
    left = [times]

    def play(program: Program) -> None:
        if left[0] is None or left[0] > 0:
            left[0] = None if left[0] is None else left[0] - 1
            program.fail(cause, message)
        elif then is not None:
            then(program)
        else:
            program.succeed(out=Programs.named(program.key))

    return play


def runs(program: Program) -> None:
    """A play that leaves the program running until the test ends it."""


def defers(times: int) -> Play:
    """A play that cannot start the first ``times`` times, because another program uses the GPU."""
    left = [times]

    def play(program: Program) -> None:
        if left[0] > 0:
            left[0] -= 1
            raise StepDeferred("a GPU that no other program uses")
        program.succeed(out="started in the end")

    return play


def until(condition: Callable[[], Any], what: str) -> Any:
    """Wait until ``condition`` holds; its value."""
    deadline = time.monotonic() + WAIT
    while not (value := condition()):
        assert time.monotonic() < deadline, f"waited {WAIT:.0f} s, but it never happened that {what}"
        time.sleep(0.002)
    return value


class Clock:
    """A clock a test sets."""

    def __init__(self, now: float = 1_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class RunningClock:
    """The real time. A test can put it ``ahead``."""

    def __init__(self) -> None:
        self.ahead = 0.0

    def __call__(self) -> float:
        return time.time() + self.ahead


class Site:
    """A gateway with an engine: its folder, its workers and its programs. ``restart`` closes the engine and
    starts a new one on the same folder, workers and programs. ``agents`` makes what runs its agent steps
    (``agent_support``), a new one for each engine. ``images`` lets the workers pull
    images; None: nothing is pulled."""

    def __init__(
        self,
        folder: Path,
        *workers: WorkerRegistration,
        rules: Mapping[str, Any] | None = None,
        programs: Programs | None = None,
        options: DriverOptions = FAST,
        clock: Callable[[], float] = time.time,
        agents: Callable[[], Any] | None = None,
        images: Any = None,
        **plays: Play,
    ) -> None:
        self.folder, self.new_agents, self.images = folder, agents, images
        self.fleet = Workers(*(workers or (worker("w1", RTX),)))
        self.programs = programs or Programs(**plays)
        self.rules, self.options, self.clock = dict(rules or {}), options, clock
        self.earlier: dict[str, list[str]] = {}
        self.engine = self._engine()

    def _engine(self) -> WorkflowEngine:
        self.store = WorkflowStore(self.folder / "engine.sqlite")
        self.agents = self.new_agents() if self.new_agents else None
        return WorkflowEngine(
            self.store,
            {
                StepType.DOCKER: self.programs,
                StepType.CODE: CodeSteps(lambda step: self.rules[step.task["function"]]),
                **({StepType.AGENT: self.agents} if self.agents else {}),
            },
            self.fleet,
            options=self.options,
            clock=self.clock,
            earlier_plans=lambda plan_id: self.earlier.get(plan_id, []),
            images=self.images,
        )

    def restart(self) -> None:
        """Close the engine, as a gateway that stops does, and start it again."""
        self.engine.close()
        if self.agents:
            self.agents.close()
        until(lambda: not self.engine.driven(), "the engine lets go of its runs")
        self.store.close()
        self.engine = self._engine()

    def create(
        self,
        document: Mapping[str, Any],
        run_id: str = "run-1",
        plan_id: str = "plan-1",
        *,
        number: int = 1,
        limits: RunLimits | None = None,
        handed: Mapping[str, Any] | None = None,
    ) -> str:
        """Save a run of ``document``; its id."""
        self.engine.create(
            NewRun(
                run_id=run_id,
                plan_id=plan_id,
                gear=document["metadata"]["gear"],
                number=number,
                folder=self.folder / "runs" / run_id,
                source="the supervisor's file",
                lock=document,
                limits=limits or RunLimits(),
                handed=handed or {},
            )
        )
        return run_id

    def run(self, document: Mapping[str, Any], **options: Any) -> Any:
        """Create a run and drive it until it ends or stands still."""
        return self.engine.advance(self.create(document, **options))

    @contextmanager
    def background(self, run_id: str = "run-1", work: Callable[[str], Any] | None = None) -> Any:
        """Drive a run (or do other ``work`` on it) in a thread of its own while the test looks on. The thread
        has to end by itself."""
        ended: list[Any] = []

        def drive() -> None:
            try:
                ended.append((work or self.engine.advance)(run_id))
            except BaseException as error:  # the test's own thread raises it
                ended.append(error)

        thread = threading.Thread(target=drive, daemon=True)
        thread.start()
        yield ended
        thread.join(WAIT)
        assert not thread.is_alive(), f"the run still goes on: {self.programs.running()}"
        if isinstance(ended[0], BaseException):
            raise ended[0]

    def states(self, run_id: str = "run-1") -> dict[str, str]:
        """The state of every step that had its turn, by name and round."""
        return {Programs.named(record.key): record.state.value for record in self.store.tries(run_id)}

    def outputs(self, name: str, run_id: str = "run-1") -> Any:
        """The outputs of a step (``rounds.mine#2``)."""
        return next(
            (
                record.outputs
                for record in reversed(self.store.tries(run_id))
                if Programs.named(record.key) == name
            ),
            None,
        )

    def events(self, *kinds: str, run_id: str = "run-1") -> list[dict[str, Any]]:
        """The run's events of the given kinds."""
        return [event for event in self.store.events(run_id, limit=10_000) if event["kind"] in kinds]
