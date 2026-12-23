# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""StepPlan: what a step builder sees while a workflow config is turned into the runner's step graph."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import InitVar, dataclass, field
from functools import cached_property
from typing import Any

from khai.core.cv.vocab import COMPONENT_VERSION, Answerer, ErrorCode, Slot
from khai.core.errors import CapabilityError
from khai.harness.cv.errors import fail
from khai.harness.cv.runner.engine import output_of


@dataclass(frozen=True)
class BoundRunner:
    """A runner and the model binding whose run it builds and runs."""

    runner: Any
    binding: Any


class NoResult(Exception):
    """A run that ended without a session result: the session fails with this reason."""


@dataclass(frozen=True)
class EndedRun:
    """A session whose run ended, as the session result reads it (``gear_result``): the session
    ``record`` (its job, its run spec, the decisions answered), the engine's ``run`` record, the
    ``runner`` that ran it (``artifacts``: the artifact cache), its step ``results`` and
    ``default()``: the result parts of a workflow that declares no ``result`` decision
    (``run_parts``, given by the session: the run result's flat metrics, best checkpoint, stop
    reason and cause, what the ``final`` steps gave, empty ``details``).
    """

    record: Mapping[str, Any]
    run: Mapping[str, Any]
    runner: Any
    run_parts: Callable[["EndedRun"], dict[str, Any]]

    @cached_property
    def results(self) -> Mapping[str, Any]:
        """The run's step results by step id (read once)."""
        return self.runner.result(self.run["id"])

    def default(self) -> dict[str, Any]:
        """The result parts of a workflow without a ``result`` decision; ``NoResult`` when the
        run did not succeed."""
        return self.run_parts(self)


@dataclass(frozen=True)
class RunInputs:
    """What one workflow run starts from: the workflow, the checkpoint, dataset references by role,
    the KPI, the task's scoring options, the workflow settings and the no-gain patience
    (how many rounds in a row may end without a kept checkpoint before the loop stops).
    """

    workflow: str
    checkpoint: Mapping[str, Any] | None
    datasets: Mapping[str, Any]
    answerer: Answerer
    kpi: Any = None
    scoring: Mapping[str, Any] | None = None
    settings: Mapping[str, Any] | None = None
    patience: int = 1
    methods: Mapping[str, Any] | None = None
    config: Mapping[str, Any] | None = None  # the run's overrides of its binding's configuration
    inputs: Mapping[str, Any] | None = None  # slot -> the staged InputArtifact {uri, sha256, schema}
    # the plan's earlier analysis-bundle results, marked ``evidence_only``: the run's decide
    # requests carry them as evidence (the run-context document's ``evidence`` member)
    evidence: Sequence[Mapping[str, Any]] = ()


@dataclass
class StepPlan:
    """The graph being built, the named slots (``vocab.Slot``) steps pass results through, and the run's
    inputs.

    ``slots`` hold references to earlier step results; ``snapshots`` are the role snapshots' profiles
    the ``check_disjoint`` Job returned; ``trained`` lists the sample ids trained so far, so later rounds
    never mine them again; ``kept`` lists each keep-best step's ``accepted`` flag (the checker's
    improvement rule). ``part`` is the workflow section being laid out (``vocab.Part``);
    ``round`` / ``rounds`` are the round being laid out (0 outside the rounds) and the workflow's round
    count; ``settings`` are the run's workflow settings; ``patience`` is how many rounds in a row may
    end without a kept checkpoint before the checker ends the loop.

    ``state`` is the gears' own run state: one entry per name an installed gear declares in
    ``gear.yaml`` ``state:`` (``state_names``), null until a step sets it. Build lists read it
    (``{$state: name}``) and append to it (``record``); a layout decision receives it and returns
    its updates. ``asking`` are the decision components whose steps may park on a question
    in this run (none when the run's answerer is the policy).
    """

    runner: Any
    binding: Any
    checkpoint: InitVar[Mapping[str, Any] | None]
    datasets: Mapping[str, Any]
    kpi: Any
    scoring: Mapping[str, Any] | None
    snapshots: Mapping[str, Any]
    answerer: Answerer
    defaults: Mapping[str, Any] = field(default_factory=dict)
    methods: Mapping[str, Any] = field(default_factory=dict)  # described method contracts (Offers.methods())
    provides: Mapping[str, Any] = field(default_factory=dict)  # described capabilities (Offers.provides())
    choices: Mapping[str, Any] = field(default_factory=dict)  # this run's resolved method choices
    settings: Mapping[str, Any] = field(default_factory=dict)
    part: str | None = None
    slots: dict = field(init=False)
    sources: dict = field(init=False)  # slot -> the step that last gave it
    trained: list = field(default_factory=list)
    steps: list = field(default_factory=list)
    state_names: frozenset = frozenset()
    asking: frozenset = frozenset()
    state: dict = field(init=False)
    step_options: list = field(default_factory=list)  # (step type, resolved) pairs for every step
    kept: list = field(default_factory=list)
    round: int = 0
    rounds: int = 0
    patience: int = 1
    inputs: InitVar[Mapping[str, Any] | None] = None
    context_ref: Any = None  # the run's RunContext artifact reference, for its decide Jobs
    evidence: Sequence[Mapping[str, Any]] = ()  # earlier bundle runs' results, evidence_only

    def __post_init__(self, checkpoint, inputs):
        """Start with the checkpoint and start slots filled (``start`` lets every round re-train it —
        neither when the run has no checkpoint), then each run input staged into its slot in the value
        shape a step giving it would produce (``{uri, sha256, schema}``, its kind as the schema).
        """
        self.slots = {} if checkpoint is None else {
            Slot.CHECKPOINT: checkpoint,
            Slot.START: checkpoint,
        }
        self.slots.update(inputs or {})
        self.sources = {}
        self.state = dict.fromkeys(self.state_names)

    def add(self, step_id, call, stop_if=()):
        """Add a step calling ``call`` (``(component, request)``) in the current part; what its stops
        end depends on that part (``vocab.Part``). A step that calls an ``asking`` decision
        component carries ``ask``: it may park on the decision's question.
        """
        component, request = call
        self.steps.append(
            {
                "id": step_id,
                "component": component,
                "version": COMPONENT_VERSION,
                "input": request,
                **({"stop_if": list(stop_if)} if stop_if else {}),
                **({"part": self.part} if self.part else {}),
                **({"ask": True} if component in self.asking else {}),
            }
        )

    def record(self, name, value):
        """Append ``value`` to the gear's run-state list ``name`` (made on its first record)."""
        if self.state.get(name) is None:
            self.state[name] = []
        self.state[name].append(value)

    def give(self, slot, step_id, *path):
        """The slot now reads ``step_id``'s result; it falls back to its previous value when a stop
        skipped that step (the final steps still run and read the latest value).
        """
        self.slots[slot] = output_of(step_id, *path, fallback=self.slots.get(slot))
        self.sources[slot] = step_id

    def dataset(self, role):
        """The snapshot reference of dataset role ``role``."""
        return self.datasets[role]


NOT_BUILT_ATTR = "not_built_reason"  # a ``not_built`` builder's attribute: what the step still needs


def not_built(step, reason):
    """The builder of a step type whose implementation does not exist yet: compiling a workflow that
    uses it fails with ``not_implemented`` naming the step, before any job runs (never a step that
    succeeds without doing its work). The builder keeps ``reason`` as ``NOT_BUILT_ATTR``, so a
    catalog can show the step as not built (``not_built_reason``).
    """

    def builder(plan, step_id, options):
        """Fail ``not_implemented`` for ``step`` (``reason``: what it still needs)."""
        fail(
            ErrorCode.NOT_IMPLEMENTED,
            f"Step {step} ({step_id}) is not built yet: {reason}",
            kind=CapabilityError,
            remediation=f"Use a workflow without {step} until it lands",
        )

    setattr(builder, NOT_BUILT_ATTR, reason)
    return builder


def not_built_reason(builder) -> str | None:
    """What a step builder still needs when it is a ``not_built`` one; None for a built step."""
    return getattr(builder, NOT_BUILT_ATTR, None)
