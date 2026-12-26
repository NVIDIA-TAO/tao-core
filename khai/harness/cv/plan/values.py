# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What an approved CV plan allows the workflow file of a gear.

A file never repeats a value that the user has approved. It says ``${plan.epochs}``, and here is what that
means: for this plan, this gear and the model that the gear works on. Each kind of gear has values of its own:
the Data Gear has ``rounds``, a search for better training settings has ``trials`` and ``search``, and the
Model Gear has ``precisions``, ``deployment`` and ``limits``.
"""

from collections.abc import Mapping
from typing import Any

from khai.core.cv.kpi import objectives
from khai.core.cv.vocab import Module, Role
from khai.core.workflow.files import parse_lock
from khai.harness.cv.context import CvContext
from khai.harness.cv.hpo.space import searched_epochs
from khai.harness.cv.jobs import pin_gpus
from khai.harness.cv.kit import HYPERPARAMETERS, CvKit
from khai.harness.cv.plan.choices import (
    MODEL_SKILLS,
    SEARCH_SKILLS,
    allowed_skills,
    copied,
    read_later,
)
from khai.harness.cv.plan.copies import LOCAL, PRECISIONS, copy_methods
from khai.harness.cv.plan.data import folder
from khai.harness.cv.plan.extra_gears import SPACE
from khai.harness.cv.plan.extra_steps import approved_settings, approved_steps
from khai.harness.cv.plan.models import GearModel
from khai.harness.cv.plan.prepare import MODELS, SKIPPED, WORKER
from khai.harness.cv.plan.review import has_review
from khai.harness.cv.plan.spec import EXTRA_GEARS, HPO_GEAR, MODEL_GEAR, ROUNDS, PlannedWork
from khai.harness.cv.registries.bindings import HostBinding
from khai.harness.cv.registries.models import BindingRequest, ModelBinding
from khai.harness.cv.roles import DATA
from khai.harness.cv.schema import merged
from khai.harness.cv.targets import deployment_limits, own_kpi
from khai.harness.workflow.compile import Approved, joined_settings
from khai.harness.workflow.plans.domain import PlanFacts
from khai.harness.workflow.store import WorkflowStore

# The plan value that limits the loop of a gear: ``ROUNDS`` of a Data Gear, and of a search and a Model Gear
TRIALS, MAX_PRECISIONS = "trials", "max_precisions"
START = "start_checkpoint"
TRAINING_STEPS = ("deft-train/train", "deft-train/train_on_set")  # the step cards that train a model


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
    """What a plan allows the files of its gears, each with the kit that completes the file. ``facts``: the
    plan as things stand. ``work``: what it does. KHAI has prepared the gear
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

    def data_gear(self, gear: str, model: GearModel) -> tuple[Approved, CvKit]:
        """The gear that makes a model better with data. It also has the steps of the site's own skills that
        the user has asked for."""
        work, files = self.work, self._files(model)
        methods = _with_detector(model.methods, files.get("detector"))
        binding = bind_model(self.context, model.host, files["config"], work.gpus)
        values = {
            "methods": {module: one["name"] for module, one in methods.items()},
            **({ROUNDS: work.rounds} if work.is_loop else {}),
            "epochs": work.epochs,
            "patience": work.patience,
        }
        settings = dict(self.facts.plan.settings)
        for uses, own in approved_settings(work).items():
            settings[uses] = joined_settings(own, settings.get(uses, {}))  # agreed to since the approval
        approved = self._approved(
            gear,
            files,
            self._values(binding, files) | values,
            gears={
                run.gear: _hands_on(self.store, run.run_id) for run in self.facts.runs if run.gear != gear
            },
            skills=allowed_skills(
                work,
                test_set=Role.BENCHMARK in self.data,
                generates=model.generates,
                reviews=has_review(work, methods, self.facts.plan.settings),
            ),
            steps=approved_steps(work),
            gpus=work.gpus,
            rounds=ROUNDS if work.is_loop else None,
            settings=settings,
        )
        kit = CvKit(
            self.context.defaults,
            binding,
            methods,
            kinds=work.kinds,
            only_kinds=work.only_kinds,
            scores_model=work.scores_model,
            read_later=read_later(work),
        )
        return approved, kit

    def search(
        self, gear: str, model: GearModel, after: str, space: Mapping[str, Any]
    ) -> tuple[Approved, CvKit]:
        """The gear that searches for better training settings. ``after``: the gear that it goes on from; the
        file can read no other one, whose model may be another. ``space``: what it tries out."""
        work, files, wanted = self.work, self._files(model), self.work.extra_gears[HPO_GEAR]
        # with the GPUs of the whole plan: only scores of the same model settings can be compared
        binding = bind_model(self.context, model.host, files["config"], work.gpus)
        agreed, settings = _agreed(self.facts.plan.settings)
        space = _without(space, agreed, work)
        searched = searched_epochs(space)
        values = {
            TRIALS: wanted["trials"],
            "search": {**{name: wanted[name] for name in ("method", "seed", "default_first")}, SPACE: space},
            "epochs": None if searched else wanted["epochs"] or work.epochs,
            "patience": None,  # a trial that brings nothing says nothing about the next one
        }
        approved = self._approved(
            gear,
            files,
            self._values(binding, files) | values,
            gears=self._reads(after),
            skills=SEARCH_SKILLS,
            gpus=wanted["gpus_per_trial"],
            rounds=TRIALS,
            settings=settings,
        )
        # a search over the number of epochs begins with the one of the plan
        own = {searched: work.epochs} if searched and work.epochs else {}
        training = {card: {**own, **agreed.get(card, {})} for card in TRAINING_STEPS}
        return approved, CvKit(self.context.defaults, binding, {}, training=training)

    def copies(self, gear: str, model: GearModel, after: str) -> tuple[Approved, CvKit]:
        """The gear that makes small copies of the best model, which the gear ``after`` has given."""
        work, files, place = self.work, self._files(model), self.work.task["deployment"]
        precisions = work.extra_gears[MODEL_GEAR][PRECISIONS]
        # with the GPUs of the whole plan: only scores of the same model settings can be compared
        binding = bind_model(self.context, model.host, files["config"], work.gpus)
        methods = copy_methods(work.task, precisions)
        values = {
            PRECISIONS: list(precisions),
            MAX_PRECISIONS: len(precisions),
            "deployment": {
                "device": place["device"],
                "runtime": place["runtime"],
                "batch": place.get("batch"),
                "gpu_type": None if place["device"] == LOCAL else place["device"],
            },
            "limits": deployment_limits(work.gears["kpi"]),
            "methods": {
                module: one["name"] if isinstance(one, Mapping) else [each["name"] for each in one]
                for module, one in methods.items()
            },
        }
        approved = self._approved(
            gear,
            files,
            self._values(binding, files) | values,
            gears=self._reads(after),
            skills=MODEL_SKILLS,
            gpus=work.gpus,
            rounds=MAX_PRECISIONS,
            settings=self.facts.plan.settings,
        )
        return approved, CvKit(self.context.defaults, binding, methods, copied=copied(work, after))

    def _reads(self, after: str) -> dict[str, Mapping[str, str]]:
        """What the file of a gear can read when it goes on from the gear ``after``."""
        source = next(run for run in self.facts.runs if run.gear == after)
        return {after: _hands_on(self.store, source.run_id)}

    def _files(self, model: GearModel) -> Mapping[str, Any]:
        return self.facts.plan.prepared[MODELS][model.host.id]

    def _values(self, binding: ModelBinding, files: Mapping[str, Any]) -> dict[str, Any]:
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
            START: files["checkpoint"],
            DATA: self.data,
            "target": target,
        }

    def _approved(
        self, gear: str, files: Mapping[str, Any], values: Mapping[str, Any], **more: Any
    ) -> Approved:
        work, plan = self.work, self.facts.plan
        folders = {f"{DATA}.{role}": "folder" for role in self.data}
        return Approved(
            plan_id=plan.plan_id,
            gear=gear,
            values=values,
            kinds={START: files["checkpoint"]["schema"], **folders},
            gpu_type=work.task.get("gpu_type"),
            worker=plan.prepared.get(WORKER),
            gpu_devices=work.gpu_devices,
            **more,
        )


def _agreed(settings: Mapping[str, Mapping[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    """What the user has agreed to since the approval: the settings of the trainings, by step card, and all
    others. In a search the first are not all that a training gets, so they go into the model's settings."""
    training = {card: one[HYPERPARAMETERS] for card, one in settings.items() if one.get(HYPERPARAMETERS)}
    others = {
        card: {name: value for name, value in one.items() if name != HYPERPARAMETERS}
        for card, one in settings.items()
    }
    return training, {card: one for card, one in others.items() if one}


def _without(space: Mapping[str, Any], agreed: Mapping[str, Any], work: PlannedWork) -> dict[str, Any]:
    """``space`` without the settings that the user has given a value since: it stays as it is, unless the
    request itself names the setting for the search."""
    named = (work.task[EXTRA_GEARS][HPO_GEAR].get(SPACE) or {}).get("params") or {}
    given = {name for settings in agreed.values() for name in settings} - set(named)
    left = {name: one for name, one in space["params"].items() if name not in given}
    return {**space, "params": left or space["params"]}


def _with_detector(
    methods: Mapping[str, Mapping[str, Any]], detector: str | None
) -> dict[str, Mapping[str, Any]]:
    """``methods`` with the file that finds the people in synthetic images."""
    if detector is None:
        return dict(methods)
    module = Module.SYNTHETIC.value
    params = {**methods[module]["params"], "detector": detector}
    return {**methods, module: {**methods[module], "params": params}}


def _hands_on(store: WorkflowStore, run_id: str) -> Mapping[str, str]:
    """The kind of each value that an earlier gear hands on."""
    return parse_lock(store.lock_document(run_id)).delivers


__all__ = [
    "GearValues",
    "MAX_PRECISIONS",
    "START",
    "TRAINING_STEPS",
    "TRIALS",
    "bind_model",
    "given_data",
    "task_name",
]
