# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The runner engine: executes a graph's ordered steps over registered components, with explicit
recovery.

Each step's start and end is a log line too (``step.started``, ``step.completed``, ``step.failed``,
``step.awaiting_decision``, ``step.cancelled``), beside the run's own events.

A graph is configuration, not code: a list of steps naming registered components, literal inputs,
references to earlier outputs (``output_of``), and optional stop conditions (``graph``). Every step
result is content-addressed and receipted, so a restarted host resumes without silently replaying
uncertain work.
"""

import logging
import math
import shutil
import time
from collections.abc import Callable, Hashable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock
from typing import Any

from khai.core.cv.runs import RECEIPT_FILE, ControlRequest
from khai.core.cv.schema import StepGraph
from khai.core.cv.schema.decisions import resolve_markers
from khai.core.cv.validation import digest, json_schema
from khai.core.cv.vocab import (
    INTERRUPTED_STEP_STATES,
    TERMINAL_STATES,
    ArtifactSchema,
    EngineEvent,
    Part,
    Retry,
    RunState,
    StepState,
    StopCause,
)
from khai.core.errors import BudgetExceeded
from khai.harness.cv.documents import SCHEMA_VERSION
from khai.harness.cv.errors import DecisionRequired, RunCancelled
from khai.harness.cv.runner.engine.control import RunControl
from khai.harness.cv.runner.engine.graph import (
    check_links,
    check_size,
    check_stop_conditions,
    conditions,
    linked_validator,
    matches,
    resolve,
    round_of,
)
from khai.harness.cv.runner.engine.receipts import Invocation
from khai.harness.cv.runner.operations import mask_secrets
from khai.harness.cv.runner.steps.parking import check_answer, parked
from khai.harness.logs import log_event

_LOGGER = logging.getLogger(__name__)

class RunBusy(RuntimeError):
    """Another process holds the run's lock (one runner process per run)."""


class RecoveryRequired(RuntimeError):
    """A failed/interrupted step must be explicitly retried, never replayed silently."""


class Resources:
    """Live objects the components of one runner share (``InvocationContext.resources``); never
    serialized. A factory runs once per key, so a key names everything its value depends on; ``close``
    callbacks release the handles when the owner closes.
    """

    def __init__(self) -> None:
        self._values = {}
        self._lock = RLock()

    def get(
        self, key: Hashable, factory: Callable[[], Any], *, close: Callable[[Any], None] | None = None
    ) -> Any:
        """The shared value of ``key``, made by ``factory`` on first use; ``close`` releases it."""
        with self._lock:
            if key not in self._values:
                self._values[key] = (factory(), close)
            return self._values[key][0]

    def close(self) -> None:
        """Close every value, newest first; the first error is raised once all are closed."""
        with self._lock:
            values, self._values = self._values, {}
        first_error = None
        for value, close in reversed(list(values.values())):
            if close:
                try:
                    close(value)
                except Exception as error:
                    first_error = first_error or error
        if first_error:
            raise first_error

    def __enter__(self) -> "Resources":
        """The resources, closed on exit."""
        return self

    def __exit__(self, *args: object) -> None:
        """Close every value."""
        self.close()


@dataclass(frozen=True)
class InvocationContext:
    """What a component may use besides its request: the runner's artifact cache, the step's Jobs
    (``runner.operations.StepOperations``; ``None`` when the runner was composed without an
    ExecutionPort), a fresh workspace, shared live resources, run control, the answer to the
    decision the step parked on and whether the step may park on a question (``ask``: the graph
    step's own flag; false under the policy answerer).
    """

    artifacts: Any
    operations: Any
    workspace: Path
    resources: Resources
    control: Any = None
    decision: Any = None
    ask: bool = False
    run_context: Any = None  # the run's RunContext artifact reference (the graph's ``context``)
    methods: Mapping[str, Any] = field(default_factory=dict)
    config: Mapping[str, Any] = field(
        default_factory=dict
    )  # the run's overrides of its binding's configuration


@dataclass
class _Pass:
    """One foreground pass over a saved run: its state, the committed results by step id and its
    control.
    """

    run: dict[str, Any]
    results: dict[str, Any]
    control: RunControl

    @property
    def stopped(self) -> dict[str, Any] | None:
        """``{reason, step}`` once a baseline or round step stopped the loop (the final steps still
        run).
        """
        return self.run.get("stop")


@dataclass(frozen=True)
class RunnerOptions:
    """A runner's parts: ``defaults`` (the CV defaults the engine reads) and its optional parts.
        ``resources``: the live objects its components share (one per runner
    when omitted). ``before_step(StepStart)`` is called before each step starts (e.g. to charge a budget;
    ``BudgetExceeded`` stops the run). ``operations``: the revision's Jobs
    (``runner.operations.RevisionOperations``); without it, components that run as Jobs cannot be
    invoked. ``methods``: the described method contracts (``Offers.methods()``) the steps' mining
    params resolve against; empty: the built-in contracts serve until they leave. ``provides``:
    the described capabilities (``Offers.provides()``) a build entry's ``{capability: name}``
    resolves through; empty: every such entry fails ``capability_not_offered``.
    """

    defaults: Mapping[str, Any] = field(default_factory=dict)
    resources: Resources | None = None
    before_step: Callable[["StepStart"], None] | None = None
    operations: Any = None
    methods: Mapping[str, Any] = field(default_factory=dict)
    provides: Mapping[str, Any] = field(default_factory=dict)  # described capabilities (Offers.provides())


@dataclass(frozen=True)
class StepStart:
    """One step about to start: its run, step id, attempt and component."""

    run_id: str
    step: str
    attempt: int
    component: str


@dataclass(frozen=True)
class RunLimits:
    """A run's time limits: a wall-time budget in seconds and a deadline (Unix time), both enforced
    by cancelling the run, and ``loop_seconds``, a soft limit on its loop: once it is used up, the
    KPI & Config checker starts no new round (the running round finishes).
    """

    wall_time_seconds: float | None = None
    deadline: float | None = None
    loop_seconds: float | None = None


class Runner:
    """The runner: executes compiled graphs in the foreground. Construct with the same registrations on
    resume.

    ``providers`` supplies the runner's host stores (``artifacts``: the local artifact cache, ``runs``:
    run state and events; ``runner.workspace.WorkspaceProviders``). Step workspaces are created under
    ``providers.work``; the work itself runs as Jobs through ``options.operations``. ``run(graph)``
    creates a new run; ``resume(run_id)`` advances a saved one.
    """

    def __init__(self, registry: Any, providers: Any, options: RunnerOptions = RunnerOptions()) -> None:
        self.registry = registry
        self.runs, self.artifacts = providers.runs, providers.artifacts
        self.operations = options.operations
        self.workspace = Path(providers.work).resolve()
        self.defaults = options.defaults or providers.defaults
        self.methods = options.methods or {}
        self.provides = options.provides or {}
        self.resources = options.resources if options.resources is not None else Resources()
        self._owns_resources = options.resources is None
        self.before_step = options.before_step

    def catalog(self) -> dict[str, Any]:
        """The registered components and the step graph's JSON Schema."""
        return {"components": self.registry.list(), "graph_schema": json_schema(StepGraph)}

    def validate(self, graph: Mapping[str, Any]) -> dict[str, Any]:
        """Check a graph before any work: its contract and size, every step's component, literal
        inputs, references and stop conditions. Returns the graph digest and each step's component
        binding digest.
        """
        graph = deepcopy(graph)
        digest(graph)
        StepGraph.check(graph, "workflow graph")
        check_size(graph, self.defaults)
        # A decide request's input may carry {$context:} markers (RunContext members, resolved
        # where the Job runs); check a step's input with them resolved (``schema.decisions``).
        document = None
        if graph.get("context") is not None:
            document = self.artifacts.read_json(graph["context"])
        known, bindings = {}, {}
        validator = linked_validator(known)
        for step in graph["steps"]:
            if step["id"] in known:
                raise ValueError("Graph step IDs must be unique")
            info = self.registry.describe(step["component"], step["version"])
            check_links(step["input"], known)
            errors = list(
                validator(info["input_schema"]).iter_errors(
                    resolve_markers(step["input"], document)
                )
            )
            if errors:
                raise ValueError(f"Invalid input for step {step['id']}: {errors[0].message}")
            check_stop_conditions(step, info["output_schema"])
            known[step["id"]] = info["output_schema"]
            bindings[step["id"]] = digest(info)
        return {"valid": True, "graph_digest": digest(graph), "bindings": bindings}

    def create(
        self,
        graph: Mapping[str, Any],
        limits: RunLimits = RunLimits(),
        idempotency_key: str | None = None,
    ) -> str:
        """Save a checked run of ``graph`` and return its id; the same ``idempotency_key`` returns the
        same run.
        """
        wall_time_seconds, deadline = limits.wall_time_seconds, limits.deadline
        for name, seconds in (
            ("Wall-time budget", wall_time_seconds),
            ("Loop time", limits.loop_seconds),
        ):
            if seconds is not None and (
                type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0
            ):
                raise ValueError(f"{name} must be finite and positive")
        if deadline is not None and (type(deadline) not in (int, float) or not math.isfinite(deadline)):
            raise ValueError("Deadline must be a finite Unix timestamp")
        validation = self.validate(graph)
        self.artifacts.verify_tree(graph)
        value = {
            "schema_version": SCHEMA_VERSION,
            "graph": deepcopy(graph),
            **validation,
            "status": RunState.READY,
            "reason": None,
            "wall_time_seconds": wall_time_seconds,
            **({"deadline": deadline} if deadline is not None else {}),
            **({"loop_seconds": limits.loop_seconds} if limits.loop_seconds is not None else {}),
            "steps": {
                step["id"]: {"status": StepState.PENDING, "attempt": 0} for step in graph["steps"]
            },
        }
        return self.runs.create(value, idempotency_key=idempotency_key)["id"]

    def status(self, run_id: str) -> dict[str, Any]:
        """The saved run with its control request."""
        return {**self.runs.get(run_id), "control": self.runs.control(run_id)}

    def events(self, run_id: str, *, after: int = 0, limit: int | None = None) -> list[dict[str, Any]]:
        """The run's events after sequence ``after``, one page (``limit``; default
        ``runner.engine.event_page``).
        """
        return self.runs.events(
            run_id, after, limit or self.defaults["runner"]["engine"]["event_page"]
        )

    def pause(self, run_id: str) -> dict[str, Any]:
        """Request a pause at the next safe point; the run's status."""
        self.runs.control(run_id, ControlRequest.PAUSE)
        return self.status(run_id)

    def cancel(self, run_id: str) -> dict[str, Any]:
        """Request cancellation: an idle run ends at once, a live one at its next safe point. An
        abandoned run with a live Job stays non-terminal until the Job's cancellation is confirmed
        (an acknowledgement is not a confirmation).
        """
        self.runs.control(run_id, ControlRequest.CANCEL)
        # Advance idle state immediately. A live host observes the independent
        # request and forwards it to its running Job (``ExecutionPort.cancel``).
        try:
            with self.runs.lock(run_id):
                run = self.runs.get(run_id)
                if run["status"] in TERMINAL_STATES:
                    return self.status(run_id)
                if self._reconcile_cancel(run):
                    run.update(status=RunState.CANCELLED, reason=StopCause.CANCEL_REQUESTED)
                    self.runs.save(run, {"event": EngineEvent.CANCELLED})
        except RunBusy:
            pass  # the process advancing the run observes the request and stops itself
        return self.status(run_id)

    def _reconcile_cancel(self, run: dict[str, Any]) -> bool:
        """True when nothing still runs on the worker: for every step mid-run, each Job its
        submission records name is asked to stop and waited on for its terminal state (as
        ``OperationClient.cancel_and_confirm`` does). A Job unconfirmed in time leaves the run
        non-terminal: the step stays as it was.
        """
        for key, state in run["steps"].items():
            if state["status"] not in (StepState.RUNNING, StepState.UNCERTAIN):
                continue
            if self.operations is not None and not self.operations.cancel_jobs(run["id"], key):
                return False
            state.update(status=StepState.CANCELLED, finished_at=time.time())
        return True

    def continue_run(self, run_id: str) -> dict[str, Any]:
        """Withdraw a pause and resume the run; a cancellation cannot be withdrawn."""
        if self.runs.control(run_id)["request"] == ControlRequest.CANCEL:
            raise ValueError("Cancellation cannot be withdrawn")
        self.runs.control(run_id, ControlRequest.CONTINUE)
        return self.resume(run_id)

    def answer_decision(
        self,
        run_id: str,
        step_id: str,
        answer: Mapping[str, Any],
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Give the step parked on a decision its answer (valid under the parked schema); the next
        ``resume`` runs the step again with it. ``ValueError`` when the step is not parked or the
        answer is invalid. Optional opaque ``metadata`` is saved atomically with the answer;
        consumers can reconstruct their receipt after a crash without replaying the decision.
        """
        with self.runs.lock(run_id):
            run = self.runs.get(run_id)
            state = run["steps"].get(step_id)
            if (
                run["status"] != RunState.AWAITING_REVIEW
                or not state
                or state["status"] != StepState.AWAITING_REVIEW
            ):
                raise ValueError(f"Step {step_id} is not parked on a decision")
            if state.get("decision_deadline") and time.time() > state["decision_deadline"]:
                raise ValueError(f"Step {step_id} is past its decision deadline")
            check_answer(state["decision_request"], answer)
            self.artifacts.verify_tree(answer)
            reference = self.artifacts.put_json(answer, ArtifactSchema.REQUEST)
            state.setdefault("decisions", []).append(reference)
            if metadata is not None:
                state.setdefault("decision_metadata", []).append(
                    {
                        "decision": reference,
                        "metadata": dict(metadata),
                    }
                )
            state.update(status=StepState.PENDING, attempt=state["attempt"] + 1, decision=reference)
            run.update(status=RunState.READY, reason=None)
            self.runs.save(
                run, {"event": EngineEvent.REVIEW_SUBMITTED, "step": step_id, "decision": reference}
            )
        return self.status(run_id)

    def pending_decision(self, run_id: str) -> dict[str, Any] | None:
        """The parked step's saved decision request plus its ``step`` and ``decision_deadline``, or
        None when nothing is parked: what a gear session reports to the plan scheduler so it can wake
        the run's gear agent.
        """
        run = self.runs.get(run_id)
        if run["status"] != RunState.AWAITING_REVIEW:
            return None
        for key, state in run["steps"].items():
            if state["status"] == StepState.AWAITING_REVIEW and state.get("decision_request"):
                return {
                    **state["decision_request"],
                    "step": key,
                    "decision_deadline": state.get("decision_deadline"),
                }
        return None

    def result(self, run_id: str, step_id: str | None = None) -> Any:
        """Every completed step's verified result by step id, or one step's result."""
        run = self.runs.get(run_id)
        values = {}
        for key, state in run["steps"].items():
            if state["status"] == StepState.COMPLETED:
                self.artifacts.verify_tree(state["result"])
                values[key] = self.artifacts.read_json(state["result"])
        if step_id is not None:
            if step_id not in values:
                raise ValueError(f"Step has no completed result: {step_id}")
            return values[step_id]
        return values

    def run(self, graph: Mapping[str, Any]) -> dict[str, Any]:
        """Create a run of ``graph`` and advance it in the foreground."""
        return self.resume(self.create(graph))

    def resume(self, run_id: str) -> dict[str, Any]:
        """Advance a saved run in the foreground until it completes, stops, pauses, is cancelled or
        parks on a decision (a parked run stays parked until its answer, unless it is cancelled).
        Raises ``RecoveryRequired`` for an interrupted step without a receipt, and re-raises a step's
        failure.
        """
        control = RunControl(
            self.runs, run_id, heartbeat_s=self.defaults["runner"]["engine"]["heartbeat_s"]
        )
        with self.runs.lock(run_id), control.observing():
            run = self.runs.get(run_id)
            self._check_unchanged(run)
            current = _Pass(run, self.result(run_id), control)
            if run["status"] in TERMINAL_STATES:
                return run
            if run["status"] == RunState.AWAITING_REVIEW:
                return self._settle_parked(current)
            self._start_budget(run, control)
            for step in run["graph"]["steps"]:
                halted = self._advance(current, step)
                if halted is not None:
                    return halted
            return self._complete(current)

    def retry_step(self, run_id: str, step_id: str) -> None:
        """Authorize a new attempt of a failed or uncertain step, after inspecting or stopping any
        orphan Job; the next ``resume`` runs it. ``ValueError`` for a terminal run, a step in any other
        state, or a step whose receipt was committed (``resume`` recovers it).

        Completed results are never discarded. Intentional reruns of completed
        experiments use ``create()`` with a new run ID.
        """
        with self.runs.lock(run_id):
            run = self.runs.get(run_id)
            state = run["steps"].get(step_id)
            if (
                run["status"] in TERMINAL_STATES
                or not state
                or state["status"] not in {StepState.FAILED, StepState.UNCERTAIN}
            ):
                raise ValueError("Only a failed or uncertain step can be retried")
            if (self._workspace(run, step_id) / RECEIPT_FILE).exists():
                raise ValueError("A committed receipt exists; use resume to recover it")
            state.update(status=StepState.PENDING, attempt=state["attempt"] + 1)
            run.update(status=RunState.READY, reason=None)
            self.runs.save(
                run, {"event": EngineEvent.RETRY_REQUESTED, "step": step_id, "attempt": state["attempt"]}
            )

    def reattach_step(self, run_id: str, step_id: str) -> None:
        """Run an interrupted (``UNCERTAIN``) step again in the same attempt: its host stopped while
        it ran, and its Job, keyed by the attempt, may still run or have ended. The next ``resume``
        invokes it again, and its Job client re-attaches that Job (its status first, never a second
        submit) instead of starting a new attempt. ``ValueError`` for a terminal run, a step in any
        other state, or a committed receipt (``resume`` recovers it).
        """
        with self.runs.lock(run_id):
            run = self.runs.get(run_id)
            state = run["steps"].get(step_id)
            if run["status"] in TERMINAL_STATES or not state or state["status"] != StepState.UNCERTAIN:
                raise ValueError("Only an uncertain step can be re-attached")
            workspace = self._workspace(run, step_id)
            if (workspace / RECEIPT_FILE).exists():
                raise ValueError("A committed receipt exists; use resume to recover it")
            shutil.rmtree(workspace, ignore_errors=True)  # the attempt's scratch; its Job lives in the cache
            state.update(status=StepState.PENDING)
            run.update(status=RunState.READY, reason=None)
            self.runs.save(
                run, {"event": EngineEvent.RETRY_REQUESTED, "step": step_id, "attempt": state["attempt"]}
            )

    def close(self) -> None:
        """Close the resources this runner created."""
        if self._owns_resources:
            self.resources.close()

    def __enter__(self) -> "Runner":
        """The runner, closed on exit."""
        return self

    def __exit__(self, *args: object) -> None:
        """Close the runner."""
        self.close()

    # --- one pass over a run
    # -------------------------------------------------------------------------------------

    def _check_unchanged(self, run: Mapping[str, Any]) -> None:
        """The saved graph and the registered components' contracts are still the ones the run was
        created with.
        """
        current = self.validate(run["graph"])
        if current["bindings"] != run["bindings"] or current["graph_digest"] != run["graph_digest"]:
            raise ValueError("Saved graph or component contracts/bindings have changed")
        self.artifacts.verify_tree(run["graph"])

    def _start_budget(self, run: dict[str, Any], control: RunControl) -> None:
        """Fix the wall-time deadline and the loop deadline when a budgeted run first starts, and hand
        them to ``control`` (the first cancels the run, the second only ends its loop).
        """
        if "loop_seconds" in run and "loop_deadline" not in run:
            run["loop_deadline"] = time.time() + run["loop_seconds"]
            self.runs.save(
                run, {"event": EngineEvent.BUDGET_STARTED, "loop_deadline": run["loop_deadline"]}
            )
        control.loop_deadline = run.get("loop_deadline")
        if run.get("wall_time_seconds") is None and "deadline" not in run:
            return
        if "deadline" not in run:
            run["deadline"] = time.time() + run["wall_time_seconds"]
            self.runs.save(run, {"event": EngineEvent.BUDGET_STARTED, "deadline": run["deadline"]})
        control.deadline = run["deadline"]

    def _advance(self, current: _Pass, step: Mapping[str, Any]) -> dict[str, Any] | None:
        """Take one step of the pass. Returns the run when the pass must end here, otherwise None."""
        if self._skip_if_stopped(current, step):
            return None
        run, key = current.run, step["id"]
        if run["steps"][key]["status"] == StepState.SKIPPED:
            return None
        try:
            current.control.check_cancelled()
        except RunCancelled as error:
            return self._cancelled(run, error)
        if self.runs.control(run["id"])["request"] == ControlRequest.PAUSE:
            return self._pause(run)
        if run["steps"][key]["status"] in INTERRUPTED_STEP_STATES:
            self._recover(current, key)
        if run["steps"][key]["status"] != StepState.COMPLETED:
            halted = self._execute(current, step)
            if halted is not None:
                return halted
        return self._apply_stops(current, step)

    def _skip_if_stopped(self, current: _Pass, step: Mapping[str, Any]) -> bool:
        """After a baseline or round stop, skip every step but the final ones."""
        if current.stopped is None or step.get("part") == Part.FINAL:
            return False
        state = current.run["steps"][step["id"]]
        if state["status"] != StepState.SKIPPED:
            state["status"] = StepState.SKIPPED
            self.runs.save(current.run, {"event": EngineEvent.STEP_SKIPPED, "step": step["id"]})
        return True

    def _recover(self, current: _Pass, key: str) -> None:
        """Settle an interrupted step from its receipt; without one, require an explicit retry."""
        run = current.run
        state = run["steps"][key]
        receipt = self._workspace(run, key) / RECEIPT_FILE
        if not receipt.is_file():
            state["status"] = (
                StepState.UNCERTAIN if state["status"] == StepState.RUNNING else state["status"]
            )
            run.update(
                status=RunState.NEEDS_RECOVERY,
                reason=f"Step {key} requires explicit retry; inspect its workspace first",
            )
            self.runs.save(run, {"event": EngineEvent.RECOVERY_REQUIRED, "step": key})
            raise RecoveryRequired(f"{run['id']}: {run['reason']}")
        result = Invocation.for_step(run, key).read(receipt)
        self.artifacts.verify_tree(result)
        state.update(status=StepState.COMPLETED, result=result)
        self.runs.save(run, {"event": EngineEvent.RECEIPT_RECOVERED, "step": key})
        current.results[key] = self.artifacts.read_json(state["result"])

    def _execute(self, current: _Pass, step: Mapping[str, Any]) -> dict[str, Any] | None:
        """Run one pending step: admit it, record its start, invoke its component and commit the
        result. Returns the run when the step ended the pass (budget, a decision, cancellation),
        otherwise None.
        """
        run, key = current.run, step["id"]
        state = run["steps"][key]
        request = resolve(step["input"], current.results)
        if (
            str(step["component"]).startswith("analyze.")
            and round_of(key) is not None
            and isinstance(request, dict)
        ):
            # the analyzer's report belongs to the round its step runs in; its request may be the
            # baseline evaluation's, which no round produced
            request = {**request, "iteration": round_of(key)}
        self.artifacts.verify_tree(request)
        if self.before_step:
            try:
                self.before_step(StepStart(run["id"], key, state["attempt"], step["component"]))
            except BudgetExceeded as error:
                return self._stop(
                    run,
                    StopCause.BUDGET_EXHAUSTED,
                    {"event": EngineEvent.BUDGET_EXHAUSTED, "step": key, "message": str(error)},
                )
        state.update(
            status=StepState.RUNNING,
            started_at=time.time(),
            request=self.artifacts.put_json(request, ArtifactSchema.REQUEST),
            request_digest=digest(request),
        )
        run.update(status=RunState.RUNNING, reason=None)
        self.runs.save(
            run, {"event": EngineEvent.STEP_STARTED, "step": key, "attempt": state["attempt"]}
        )
        log_event(
            _LOGGER,
            "step.started",
            run_id=run["id"],
            step=key,
            attempt=state["attempt"],
            component=f"{step['component']}@{step['version']}",
            workspace=str(self._workspace(run, key)),
        )
        try:
            current.results[key] = self._invoke(current, step, request)
        except DecisionRequired as error:
            return self._park(run, key, error)
        except RunCancelled as error:
            state.update(status=StepState.CANCELLED, finished_at=time.time())
            log_event(
                _LOGGER,
                "step.cancelled",
                run_id=run["id"],
                step=key,
                attempt=state["attempt"],
                reason=error.code,
            )
            return self._cancelled(run, error, step=key)
        except BaseException as error:
            if not self._fail(run, key, error):
                raise
        return None

    def _invoke(self, current: _Pass, step: Mapping[str, Any], request: Any) -> Any:
        """Invoke the step's component in a fresh workspace, then commit its result: artifact,
        receipt, run state.
        """
        run, key = current.run, step["id"]
        state = run["steps"][key]
        workspace = self._workspace(run, key)
        workspace.mkdir(parents=True, exist_ok=False)
        decision = self.artifacts.read_json(state["decision"]) if state.get("decision") else None
        operations = (
            self.operations.step(run["id"], key, state["attempt"], current.control)
            if self.operations is not None
            else None
        )
        result = self.registry.invoke(
            (step["component"], step["version"]),
            request,
            context=InvocationContext(
                self.artifacts,
                operations,
                workspace,
                self.resources,
                current.control,
                decision,
                bool(step.get("ask", False)),
                run["graph"].get("context"),
                run["graph"].get("methods") or {},
                run["graph"].get("config") or {},
            ),
        )
        self.artifacts.verify_tree(result)
        reference = self.artifacts.put_json(result, ArtifactSchema.RESULT)
        Invocation.for_step(run, key).commit(workspace, reference)
        state.update(
            status=StepState.COMPLETED,
            result=reference,
            finished_at=time.time(),
            duration_seconds=time.time() - state["started_at"],
        )
        self.runs.save(run, {"event": EngineEvent.STEP_COMPLETED, "step": key})
        log_event(
            _LOGGER,
            "step.completed",
            run_id=run["id"],
            step=key,
            attempt=state["attempt"],
            seconds=round(state["duration_seconds"], 1),
        )
        return result

    def _park(self, run: dict[str, Any], key: str, error: DecisionRequired) -> dict[str, Any]:
        """Park the step on its decision request (``decisions.parking``); the event carries the
        request. A request whose default is not a valid answer is the component's bug: the step fails.
        """
        state = run["steps"][key]
        try:
            request = parked(error)
        except ValueError as invalid:
            if not self._fail(run, key, invalid):
                raise
            return None
        deadline = time.time() + self.defaults["runner"]["engine"]["decision_timeout_s"]
        state.update(
            status=StepState.AWAITING_REVIEW,
            decision_request=request,
            decision_deadline=deadline,
            finished_at=time.time(),
        )
        run.update(status=RunState.AWAITING_REVIEW, reason=request["question"])
        self.runs.save(
            run,
            {
                "event": EngineEvent.REVIEW_REQUESTED,
                "step": key,
                "attempt": state["attempt"],
                "decision_deadline": deadline,
                **request,
            },
        )
        log_event(
            _LOGGER,
            "step.awaiting_decision",
            run_id=run["id"],
            step=key,
            attempt=state["attempt"],
            question=request["question"],
        )
        return run

    def _settle_parked(self, current: _Pass) -> dict[str, Any]:
        """A parked run waits for its answer; a cancellation requested meanwhile ends it."""
        try:
            current.control.check_cancelled()
        except RunCancelled as error:
            return self._cancelled(current.run, error)
        for key, state in current.run["steps"].items():
            if state["status"] == StepState.AWAITING_REVIEW:
                expired = self._expire_decision(current.run, key)
                if expired is not None:
                    return expired
        return current.run

    def _expire_decision(self, run: dict[str, Any], step_id: str) -> dict[str, Any] | None:
        """When the parked step's decision deadline has passed, stop the run with
        ``decision_unanswered`` (the step is skipped: its answer never comes). Returns the stopped
        run, or None while the deadline is still open.
        """
        state = run["steps"][step_id]
        if state["status"] != StepState.AWAITING_REVIEW or time.time() <= state["decision_deadline"]:
            return None
        state.update(status=StepState.SKIPPED, finished_at=time.time())
        return self._stop(
            run,
            StopCause.DECISION_UNANSWERED.value,
            {
                "event": EngineEvent.STOPPED,
                "step": step_id,
                "reason": StopCause.DECISION_UNANSWERED.value,
            },
        )

    def _fail(self, run: dict[str, Any], key: str, error: BaseException) -> bool:
        """Record a step's failure (an interruption that is not an ``Exception`` leaves its outcome
        uncertain). Returns whether the run tolerates it: a round step's definite failure below the
        graph's ``round_failures.max`` counts as a failed round (``round_failed``) — the step stays
        FAILED, the rest of its round is skipped and the next round runs. Anything else needs
        explicit recovery and is re-raised by the caller.
        """
        state = run["steps"][key]
        state.update(
            status=StepState.FAILED if isinstance(error, Exception) else StepState.UNCERTAIN,
            error=f"{type(error).__name__}: {error}",
            finished_at=time.time(),
            error_detail={
                "code": type(error).__name__,
                "message": str(error),
                "retry": Retry.EXPLICIT_INSPECTION.value,
                "step": key,
                # a KhaiError's stable code and whether it says a new attempt may succeed
                "error_code": getattr(error, "code", None),
                "retryable": bool(getattr(error, "retryable", False)),
            },
        )
        tolerated = self._tolerated(run, key, error)
        log_event(
            _LOGGER,
            "step.failed",
            level=logging.WARNING,
            run_id=run["id"],
            step=key,
            attempt=state["attempt"],
            outcome=state["status"],  # failed, or uncertain for an interruption
            error_code=state["error_detail"]["error_code"] or state["error_detail"]["code"],
            error=mask_secrets(state["error_detail"]["message"]),
            tolerated=tolerated,  # a failed round the run goes on from
        )
        if tolerated:
            return True
        run.update(status=RunState.NEEDS_RECOVERY, reason=f"Step {key}: {state['error']}")
        self.runs.save(run, {"event": EngineEvent.STEP_FAILED, "step": key, "error": state["error"]})
        return False

    def _tolerated(self, run: dict[str, Any], key: str, error: BaseException) -> bool:
        """Whether the failure is a tolerated failed round: the failed step is in a round (a
        definite ``Exception`` failure — an uncertain one still needs explicit recovery) and the
        run's failed rounds stay under the graph's ``round_failures.max``.
        """
        steps = {step["id"]: step for step in run["graph"]["steps"]}
        max_failed = (run["graph"].get("round_failures") or {}).get("max", 0)
        if (
            not isinstance(error, Exception)
            or steps[key].get("part") != Part.ROUND
            or run.get("failed_rounds", 0) >= max_failed
        ):
            return False
        # Only continue when every Job the failed step submitted is confirmed terminal; a Job
        # still running (a timeout whose cancellation was unconfirmed, a lost Job) must not run
        # alongside the next round's.
        if self.operations is not None:
            for job in self.operations.jobs(run["id"], key):
                status = self.operations.client.compute.status(job)
                if status is not None and not status.state.terminal:
                    return False
        run["failed_rounds"] = run.get("failed_rounds", 0) + 1
        failed_round = round_of(key)
        for step_id, step in steps.items():
            if (
                step_id != key
                and step.get("part") == Part.ROUND
                and round_of(step_id) == failed_round
                and run["steps"][step_id]["status"] == StepState.PENDING
            ):
                run["steps"][step_id].update(
                    status=StepState.SKIPPED, finished_at=time.time()
                )
                self.runs.save(
                    run, {"event": EngineEvent.STEP_SKIPPED, "step": step_id}
                )
        run.update(status=RunState.RUNNING, reason=None)
        self.runs.save(
            run,
            {
                "event": EngineEvent.ROUND_FAILED,
                "round": failed_round,
                "step": key,
                "error": run["steps"][key]["error"],
            },
        )
        return True

    def _apply_stops(self, current: _Pass, step: Mapping[str, Any]) -> dict[str, Any] | None:
        """The first ``stop_if`` entry that holds on the step's result stops the loop. In the baseline
        or a round it ends the rounds (the final steps still run, then the run stops with its reason);
        anywhere else (the gate, a final step, a graph without parts) it stops the run now. Returns
        the run when it stopped, otherwise None.
        """
        key = step["id"]
        for stop in step.get("stop_if", []):
            if not all(matches(current.results[key], condition) for condition in conditions(stop)):
                continue
            if step.get("part") in (Part.BASELINE, Part.ROUND):
                if current.stopped is None:
                    current.run["stop"] = {"reason": stop["reason"], "step": key}
                    self.runs.save(
                        current.run,
                        {"event": EngineEvent.STOPPED, "step": key, "reason": stop["reason"]},
                    )
                return None
            return self._stop(
                current.run,
                stop["reason"],
                {"event": EngineEvent.STOPPED, "step": key, "reason": stop["reason"]},
            )
        return None

    def _complete(self, current: _Pass) -> dict[str, Any]:
        """Every step is done: the run succeeds, unless a cancellation or the deadline arrived
        meanwhile.
        """
        run = current.run
        try:
            current.control.check_cancelled()
        except RunCancelled as error:
            return self._cancelled(run, error)
        if current.stopped is not None:
            run.update(status=RunState.STOPPED, reason=current.stopped["reason"])
        else:
            run.update(status=RunState.SUCCEEDED, reason=StopCause.GRAPH_COMPLETED)
        self.runs.save(run, {"event": EngineEvent.GRAPH_COMPLETED})
        return run

    def _workspace(self, run: Mapping[str, Any], step_id: str) -> Path:
        """The step's workspace for its current attempt: ``<work>/<run_id>/<step_id>/<attempt>``."""
        return self.workspace / run["id"] / step_id / str(run["steps"][step_id]["attempt"])

    def _stop(self, run: dict[str, Any], reason: str, event: dict[str, Any]) -> dict[str, Any]:
        """Save the run stopped for ``reason`` with ``event``; the run."""
        run.update(status=RunState.STOPPED, reason=reason)
        self.runs.save(run, event)
        return run

    def _pause(self, run: dict[str, Any]) -> dict[str, Any]:
        """Save the run paused; the run."""
        run.update(status=RunState.PAUSED, reason=None)
        self.runs.save(run, {"event": EngineEvent.PAUSED})
        return run

    def _cancelled(self, run: dict[str, Any], error: RunCancelled, **event: Any) -> dict[str, Any]:
        """Save the run cancelled with the stop cause of ``error`` (``event``: extra event fields); the
        run.
        """
        run.update(status=RunState.CANCELLED, reason=error.code)
        self.runs.save(run, {"event": EngineEvent.CANCELLED, "reason": error.code, **event})
        return run
