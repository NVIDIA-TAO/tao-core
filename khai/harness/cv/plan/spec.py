# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a checked CV request asks for.

A request names a workflow: a predefined one, such as ``deft_mining``, or one that KHAI composed from what the
user wants. The workflow engine does not run this document. It says what the plan does (its steps), how often
(its rounds), and what the plan delivers. From that KHAI picks the ready workflow file of a gear, its plan
values and the way the plan is judged.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from khai.core.cv.schema import workflow_id
from khai.core.cv.vocab import Role, Slot
from khai.core.workflow.names import PlanStatus
from khai.harness.cv.plan.data import used_data
from khai.harness.cv.registries.workflows import (
    CHECKPOINT,
    MAKE_IMAGES,
    PlanProfile,
    Workflow,
    WorkflowRegistry,
    resolve,
    resolve_workflow,
)
from khai.harness.cv.targets import targets

DATA_GEAR = "data"  # the gear that makes the model better with data. Every plan starts with it
PATIENCE = "no_gain_patience"  # under ``decisions``: how many rounds in a row may bring no better model
IMAGES = "images"  # in the limits that the user sees: the address of each image of the work, by its name
SERVERS = "servers"  # in the limits that the user sees: the servers that the work calls
TEST_SET_HOURS = "test_set_gpu_hours"  # in their ``budget``: what the score of the test set has on top
EXTRA_GEARS = "gears"  # in a request, and in the limits: what the plan may do after its Data Gear
EXTRA_STEPS = "extra_steps"  # the same for steps of the site's own skills in its Data Gears
MINED_ROWS = "mined_rows"  # in the limits, under ``rounds``: an agent may limit the rows (``review``)
# In the limits of a gear that makes small copies of the best model: at which precisions, and the role of the
# data for an INT8 copy
PRECISIONS, CALIBRATION = "precisions", "calibration"
WHY_NOT = "why_not"  # in the limits, under ``deployment``: why KHAI cannot build an engine for it here
NEXT_MODEL = "propose"  # the action that only the DEFT loop has, in a plan profile (``Workflow.profile``)
ROUNDS = "rounds"  # the plan value that limits the loop of a Data Gear
# What ``${plan.…}`` can name in a Data Gear, by its first name (``khai.harness.cv.plan.values``)
PLAN_VALUES = frozenset(
    {
        "model",
        "task",
        "data_format",
        "start_checkpoint",
        "data",
        "target",
        "methods",
        ROUNDS,  # only the DEFT loop has it
        "epochs",
        "patience",
    }
)
# Those of them that are no text and no number: a file, the folders and two groups of values
NO_PLAIN_VALUES = frozenset({"start_checkpoint", "data", "target", "methods"})
# The plan value with the groups that the user wants images of. Only a plan that makes nothing but images has
# it, so it is not in ``PLAN_VALUES``: a step card of a site's own skill cannot count on it.
IMAGE_GROUPS = "image_groups"


def kind_of(gear: str) -> str:
    """The kind of a gear, by its name in a plan: ``data`` for ``data-2``."""
    kind, _, number = gear.rpartition("-")
    return kind if kind and number.isdigit() else gear


@dataclass(frozen=True)
class PlannedWork:
    """The work of a request. ``task``: the complete request. ``gears``: its settings for its first model
    (``khai.harness.cv.gears``). ``constraints``: what the user is shown about its limits. ``max_models``: how
    many models it may try, one after the other."""

    task: Mapping[str, Any]
    gears: Mapping[str, Any]
    constraints: Mapping[str, Any]
    max_models: int
    workflow: Workflow

    @classmethod
    def of_plan(cls, spec: Mapping[str, Any], workflows: WorkflowRegistry) -> "PlannedWork":
        """The work of an approved plan."""
        workflow = resolve_workflow(spec["source_task"]["workflow"], workflows)
        most = spec["scope"]["max_teachers"]
        return cls(spec["source_task"], spec["gears"], spec["execution_constraints"], most, workflow)

    @classmethod
    def of_draft(cls, draft: Mapping[str, Any], workflows: WorkflowRegistry) -> "PlannedWork":
        """The work of a request that is not approved yet."""
        summary, workflow = draft["summary"], resolve_workflow(draft["task"]["workflow"], workflows)
        most = summary["loop"]["max_teachers"]
        return cls(draft["task"], draft["first_gears"], summary["execution_constraints"], most, workflow)

    # ---- what it does ------------------------------------------------------------------------------------
    @property
    def profile(self) -> PlanProfile:
        """What the plan needs, delivers and may end as."""
        return self.workflow.profile()

    def does(self, *kinds: str) -> bool:
        """Whether the work has a step of each of these kinds."""
        return set(kinds) <= {step["step"] for step in self.workflow.steps()}

    @property
    def is_loop(self) -> bool:
        """Whether it is the DEFT loop: rounds that mine and train."""
        return NEXT_MODEL in self.profile.actions

    @property
    def keeps_best(self) -> bool:
        """Whether its own steps compare models, and keep the one that is closer to the target."""
        return PlanStatus.CANDIDATE_FOUND.value in self.profile.ends_as

    @property
    def is_judged(self) -> bool:
        """Whether its result is judged against the target: by its own steps, or by a gear after them. Any
        other work ends when its steps have run."""
        return self.keeps_best or bool(self.extra_gears)

    @property
    def makes_copies(self) -> bool:
        """Whether one of its gears may make small copies of its best model."""
        return any(PRECISIONS in settings for settings in self.extra_gears.values())

    @property
    def trains(self) -> bool:
        """Whether it makes a model."""
        return CHECKPOINT in self.profile.delivers

    @property
    def scores_model(self) -> bool:
        """Whether the user wants to know how good the trained model is."""
        scored = any(
            step["step"] == "evaluate" and step.get("of") == Slot.CANDIDATE for step in self.workflow.round
        )
        return scored or self.does("keep_best")

    @property
    def scores_start(self) -> bool:
        """Whether it scores the model that it starts from."""
        return any(step["step"] == "evaluate" for step in self.workflow.baseline)

    @property
    def scores_test_set(self) -> bool:
        """Whether the model that it makes is scored on the test set, once and at the end."""
        return (self.trains or self.makes_copies) and Role.BENCHMARK.value in self.task["data"]

    # ---- its data and its settings -------------------------------------------------------------------------
    @property
    def data(self) -> dict[str, Any]:
        """The data of the request that it uses, by role: what its steps read, the test set, and what an INT8
        copy of the model is made with."""
        roles = tuple(one[CALIBRATION] for one in self.extra_gears.values() if one.get(CALIBRATION))
        return used_data(self.workflow, self.task["data"], also=roles)

    @property
    def settings(self) -> Mapping[str, Any]:
        """The settings of its workflow that the request has."""
        return self.task.get(workflow_id(self.task)) or {}

    @property
    def rounds(self) -> int:
        """How many rounds it may run."""
        return self.workflow.rounds(self.settings)

    @property
    def epochs(self) -> int | None:
        """The epochs of each training. None: as many as the model says itself."""
        return self._option("train", "epochs")

    @property
    def kinds(self) -> list[str] | None:
        """The kinds of failure that it mines for. None: every kind that the gap analysis knows."""
        return self._option("route", "routed_kinds")

    @property
    def only_kinds(self) -> list[str] | None:
        """The kinds of failure that it is about, so that all others are left out. None: all."""
        return self._option("route", "only_kinds")

    @property
    def image_groups(self) -> list[str] | None:
        """The groups that the user wants synthetic images of, when the work is to make these images. None: it
        is other work (in the DEFT loop, a round chooses the groups)."""
        return self._option(MAKE_IMAGES, "groups")

    @property
    def uses_model(self) -> bool:
        """Whether any of its steps works with a model. Making images does not, so it needs no start model."""
        return any(step["step"] != MAKE_IMAGES for step in self.workflow.steps()) or bool(self.extra_gears)

    def _option(self, kind: str, name: str) -> Any:
        """The value of an option of the first step of a kind; None without one."""
        step = next((one for one in self.workflow.steps() if one["step"] == kind), {})
        return resolve(step.get(name), self.settings, self.workflow.settings)

    @property
    def patience(self) -> int:
        """After how many rounds in a row without a better model the loop stops."""
        return (self.gears.get("decisions") or {}).get(PATIENCE, 1)

    @property
    def mined_rows(self) -> Mapping[str, Any] | None:
        """Between which numbers an agent may limit how many rows a round mines
        (``khai.harness.cv.plan.review``). None: no agent has a say in it."""
        return self.constraints["rounds"].get(MINED_ROWS)

    @property
    def extra_gears(self) -> Mapping[str, Mapping[str, Any]]:
        """What it may do after its Data Gear, each gear with all of its settings, as the user has seen them
        (``khai.harness.cv.plan.gear.Gear.shown``)."""
        return self.constraints.get(EXTRA_GEARS) or {}

    @property
    def extra_steps(self) -> Mapping[str, Mapping[str, Any]]:
        """The steps of the site's own skills that each Data Gear also runs, by step card, with everything
        that the user has seen of them (``khai.harness.cv.plan.extra_steps``)."""
        return self.constraints.get(EXTRA_STEPS) or {}

    # ---- its targets and limits ----------------------------------------------------------------------------
    @property
    def targets(self) -> dict[str, dict[str, Any]]:
        """Its targets by name, the accuracy first (``khai.harness.cv.targets``)."""
        return targets(self.gears)

    @property
    def has_target(self) -> bool:
        """Whether the user has said what is good enough. Without that the plan only measures."""
        return any(one["target"] is not None for one in self.targets.values())

    @property
    def gpus(self) -> int:
        """How many GPUs each step that needs one gets, and that the budget counts."""
        return self.constraints["budget"].get("gpu_count") or 1

    @property
    def gpu_limit(self) -> int | None:
        """How many GPUs the whole plan may have at the same time: the number that the user has given. None:
        the user has said nothing."""
        return self.task.get("gpu_count") or len(self.task.get("gpu_devices") or ()) or None

    @property
    def test_set_hours(self) -> float:
        """The GPU-hours that the score of the test set has, on top of the budget."""
        return self.constraints["budget"].get(TEST_SET_HOURS) or 0.0

    @property
    def gpu_devices(self) -> tuple[int, ...] | None:
        """The GPUs that the user named, by their index on the worker."""
        named = self.task.get("gpu_devices")
        return tuple(named) if named else None


__all__ = [
    "CALIBRATION",
    "DATA_GEAR",
    "EXTRA_GEARS",
    "EXTRA_STEPS",
    "IMAGE_GROUPS",
    "MINED_ROWS",
    "PATIENCE",
    "NO_PLAIN_VALUES",
    "PLAN_VALUES",
    "PRECISIONS",
    "PlannedWork",
    "ROUNDS",
    "SERVERS",
    "TEST_SET_HOURS",
    "WHY_NOT",
    "kind_of",
]
