# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""StepPlan: what a step builder sees while a workflow config is turned into the runner's step graph."""

from collections.abc import Mapping
from dataclasses import InitVar, dataclass, field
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


@dataclass(frozen=True)
class RunInputs:
    """What one workflow run starts from: the workflow, the checkpoint, dataset references by role,
    the KPI, the task's scoring options, the workflow settings and the no-gain patience
    (how many rounds in a row may end without a kept checkpoint before the loop stops).
    """

    workflow: str
    checkpoint: Mapping[str, Any]
    datasets: Mapping[str, Any]
    answerer: Answerer
    kpi: Any = None
    scoring: Mapping[str, Any] | None = None
    settings: Mapping[str, Any] | None = None
    patience: int = 1


@dataclass
class StepPlan:
    """The graph being built, the named slots (``vocab.Slot``) steps pass results through, and the run's
    inputs.

    ``slots`` hold references to earlier step results; ``snapshots`` are the role snapshots' profiles
    the ``check_disjoint`` Job returned; ``trained`` lists the sample ids trained so far, so later rounds
    never mine them again; ``kept`` lists each ``keep_best``'s ``accepted`` flag (the checker's
    improvement rule). ``part`` is the workflow section being laid out (``vocab.Part``);
    ``selection_source``: set by a gear whose train steps train on more than the
    selection slot: a callable ``(plan, train_step_id)`` that adds what it needs and returns the
    reference of the selection to train on (the data gear joins every iteration's selection);
    ``round`` / ``rounds`` are the round being laid out (0 outside the rounds) and the workflow's round
    count; ``settings`` are the run's workflow settings; ``patience`` is how many rounds in a row may
    end without a kept checkpoint before the checker ends the loop.
    """

    runner: Any
    binding: Any
    checkpoint: InitVar[Mapping[str, Any]]
    datasets: Mapping[str, Any]
    kpi: Any
    scoring: Mapping[str, Any] | None
    snapshots: Mapping[str, Any]
    answerer: Answerer
    defaults: Mapping[str, Any] = field(default_factory=dict)
    settings: Mapping[str, Any] = field(default_factory=dict)
    part: str | None = None
    slots: dict = field(init=False)
    sources: dict = field(init=False)  # slot -> the step that last gave it
    trained: list = field(default_factory=list)
    steps: list = field(default_factory=list)
    search_history: list = field(default_factory=list)  # model gear: each round's student scores
    trial_history: list = field(default_factory=list)  # hpo gear: each finished trial's record
    hpo_space: Any = None  # hpo gear: the resolved search space (set by prepare_propose_trial)
    hpo_prior: Any = None  # hpo gear: the knowledge registry findings that narrowed it (fact refs)
    step_options: list = field(default_factory=list)  # (step type, resolved) pairs for every step
    kept: list = field(default_factory=list)
    round: int = 0
    rounds: int = 0
    patience: int = 1
    selection_source: Any = None

    def __post_init__(self, checkpoint):
        """Start with the checkpoint and start slots filled (``start`` lets every round
        re-train it)."""
        self.slots = {Slot.CHECKPOINT: checkpoint, Slot.START: checkpoint}
        self.sources = {}

    def add(self, step_id, call, stop_if=()):
        """Add a step calling ``call`` (``(component, request)``) in the current part; what its stops
        end depends on that part (``vocab.Part``).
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
            }
        )

    def give(self, slot, step_id, *path):
        """The slot now reads ``step_id``'s result; it falls back to its previous value when a stop
        skipped that step (the final steps still run and read the latest value).
        """
        self.slots[slot] = output_of(step_id, *path, fallback=self.slots.get(slot))
        self.sources[slot] = step_id

    def dataset(self, role):
        """The snapshot reference of dataset role ``role``."""
        return self.datasets[role]


NOT_BUILT = "not_built_reason"  # a ``not_built`` builder's attribute: what the step still needs


def not_built(step, reason):
    """The builder of a step type whose implementation does not exist yet: compiling a workflow that
    uses it fails with ``not_implemented`` naming the step, before any job runs (never a step that
    succeeds without doing its work). The builder keeps ``reason`` as ``NOT_BUILT``, so a catalog can
    show the step as not built (``not_built_reason``).
    """

    def builder(plan, step_id, options):
        """Fail ``not_implemented`` for ``step`` (``reason``: what it still needs)."""
        fail(
            ErrorCode.NOT_IMPLEMENTED,
            f"Step {step} ({step_id}) is not built yet: {reason}",
            kind=CapabilityError,
            remediation=f"Use a workflow without {step} until it lands",
        )

    setattr(builder, NOT_BUILT, reason)
    return builder


def not_built_reason(builder) -> str | None:
    """What a step builder still needs when it is a ``not_built`` one; None for a built step."""
    return getattr(builder, NOT_BUILT, None)

SETTINGS_SLOT = "iteration_settings"  # the iteration's settings step (the harness's own slot)
# the proxy embeddings of the evaluation the round analyzes (the harness's own slot; absent after a predict step)
EMBEDDINGS_SLOT = "proxy_embeddings"
