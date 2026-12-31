# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the workflow file of a gear may use of an approved CV plan.

A file never repeats a value that the user has approved. It says ``${plan.epochs}``, and here is what that
means: for this plan, this gear and the model that the gear works on. This module has the values that every
gear can use. Each gear adds its own (``khai.harness.cv.plan.gear.Gear.approved``): the DEFT loop has
``rounds``, and a search for better training settings has ``trials``.
"""

from collections.abc import Mapping
from typing import Any

from khai.core.cv.kpi import objectives
from khai.core.workflow.files import parse_lock
from khai.harness.cv.context import CvContext
from khai.harness.cv.jobs import pin_gpus
from khai.harness.cv.plan.data import folder
from khai.harness.cv.plan.models import GearModel
from khai.harness.cv.plan.prepare import MODELS, SKIPPED, WORKER
from khai.harness.cv.plan.spec import PlannedWork
from khai.harness.cv.registries.bindings import HostBinding
from khai.harness.cv.registries.models import BindingRequest, ModelBinding
from khai.harness.cv.roles import DATA
from khai.harness.cv.schema import merged
from khai.harness.cv.targets import own_kpi
from khai.harness.workflow.compile import Approved
from khai.harness.workflow.plans.domain import PlanFacts
from khai.harness.workflow.store import WorkflowStore

START = "start_checkpoint"
# The step cards that train a model
TRAINING_STEPS = ("data-gear/train/train", "data-gear/train/train_on_set")


def bind_model(context: CvContext, host: HostBinding, changes: Mapping[str, Any], gpus: int) -> ModelBinding:
    """The model with the plan's changes of its configuration, for Jobs that get ``gpus`` GPUs. ``ValueError``
    when the model does not take them."""
    own = host.binding
    pack = None if own.pack == own.spec.id else own.pack
    config = pin_gpus(merged(own.config, changes), gpus)
    return context.models.bind(BindingRequest(own.model, pack, config, own.options, own.timeout_seconds))


def task_name(binding: ModelBinding) -> str:
    """The short name of the task of a model, as step cards use it: ``retrieval``."""
    return binding.spec.analyzer.rsplit(".", 1)[1]


def given_data(work: PlannedWork, prepared: Mapping[str, Any]) -> dict[str, str]:
    """The folders that the plan reads, by role: those of its request, without what is not there."""
    skipped = prepared.get(SKIPPED) or ()
    return {role: folder(entry) for role, entry in work.data.items() if role not in skipped}


class GearValues:
    """What a plan allows the file of any of its gears, for ``Gear.approved``. ``facts``: the plan as things
    stand. ``work``: what it does. KHAI has prepared the gear
    (``khai.harness.cv.plan.prepare``). ``beyond_target``: the model before meets the target, and the gear
    looks for a better one all the same."""

    def __init__(
        self,
        context: CvContext,
        store: WorkflowStore,
        facts: PlanFacts,
        work: PlannedWork,
        beyond_target: bool = False,
    ) -> None:
        self.context, self.store, self.facts, self.work = context, store, facts, work
        self.beyond_target = beyond_target
        self.data = given_data(work, facts.plan.prepared)

    def binding(self, model: GearModel) -> ModelBinding:
        """The model with its settings, with the GPUs that a step of the plan gets. Every gear uses these
        settings, because only scores of the same settings can be compared."""
        return bind_model(self.context, model.host, self.files(model)["config"], self.work.gpus)

    def files(self, model: GearModel) -> Mapping[str, Any]:
        """What KHAI has prepared of the model, such as its start ``checkpoint``."""
        return self.facts.plan.prepared[MODELS][model.host.id]

    def reads(self, after: str | None) -> dict[str, Mapping[str, str]]:
        """What the file of a gear can read when it goes on from the gear ``after``: nothing for None. It can
        read no other gear, because that one may have had another model."""
        if after is None:
            return {}
        source = next(run for run in self.facts.runs if run.gear == after)
        return {after: _hands_on(self.store, source.run_id)}

    def reads_all(self, gear: str) -> dict[str, Mapping[str, str]]:
        """What the file of ``gear`` can read when it may read every other gear."""
        others = [run for run in self.facts.runs if run.gear != gear]
        return {run.gear: _hands_on(self.store, run.run_id) for run in others}

    def approved(
        self, gear: str, model: GearModel, binding: ModelBinding, values: Mapping[str, Any], **more: Any
    ) -> Approved:
        """What the plan allows the file of ``gear``. ``values``: the ones that only this gear has. ``more``:
        see ``Approved``; every gear says its ``skills``, ``gpus``, ``rounds`` and ``settings``, and what it
        reads of other ``gears``."""
        work, plan = self.work, self.facts.plan
        start = self.files(model).get("checkpoint")  # none for work that uses no model
        folders = {f"{DATA}.{role}": "folder" for role in self.data}
        return Approved(
            plan_id=plan.plan_id,
            gear=gear,
            values={**self._common(binding, start), **values},
            kinds={**({START: start["schema"]} if start else {}), **folders, **more.pop("kinds", {})},
            gpu_type=work.task.get("gpu_type"),
            worker=plan.prepared.get(WORKER),
            gpu_devices=work.gpu_devices,
            **more,
        )

    def _common(self, binding: ModelBinding, start: Mapping[str, Any] | None) -> dict[str, Any]:
        """The values that every gear can use."""
        target = own_kpi(binding, self.work.gears["kpi"])
        if self.beyond_target:  # without its number a target says which model is better, and never "enough"
            goals = objectives(target)
            goals = [{name: one for name, one in goal.items() if name != "target"} for goal in goals]
            target = {**target, "objectives": goals}
        return {
            "model": binding.model,
            "task": task_name(binding),
            "data_format": binding.format,
            **({START: start} if start else {}),
            DATA: self.data,
            "target": target,
        }


def _hands_on(store: WorkflowStore, run_id: str) -> Mapping[str, str]:
    """The kind of each value that an earlier gear hands on."""
    return parse_lock(store.lock_document(run_id)).delivers


__all__ = [
    "GearValues",
    "START",
    "TRAINING_STEPS",
    "bind_model",
    "given_data",
    "task_name",
]
