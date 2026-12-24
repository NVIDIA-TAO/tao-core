# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What an approved CV plan allows the workflow file of a gear.

A file never repeats a value that the user has approved. It says ``${plan.epochs}``, and here is what that
means: for this plan, this gear and the model that the gear works on.
"""

from collections.abc import Mapping
from typing import Any

from khai.core.cv.vocab import Module, Role
from khai.core.workflow.files import parse_lock
from khai.harness.cv.context import CvContext
from khai.harness.cv.jobs import pin_gpus
from khai.harness.cv.kit import CvKit
from khai.harness.cv.plan.choices import allowed_skills
from khai.harness.cv.plan.data import folder, used_data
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

ROUNDS = "rounds"  # the plan value that limits the loop
START = "start_checkpoint"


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
    data, skipped = used_data(work.workflow, work.task["data"]), prepared.get(SKIPPED) or ()
    return {role: folder(entry) for role, entry in data.items() if role not in skipped}


def approved_gear(
    context: CvContext,
    store: WorkflowStore,
    facts: PlanFacts,
    gear: str,
    work: PlannedWork,
    model: GearModel,
) -> tuple[Approved, CvKit]:
    """What the plan allows the file of ``gear``, which works on ``model``, and the kit that completes the
    file. KHAI has prepared the gear (``khai.harness.cv.plan.prepare``)."""
    prepared = facts.plan.prepared
    files, data = prepared[MODELS][model.host.id], given_data(work, prepared)
    methods = _with_detector(model.methods, files.get("detector"))
    binding = bind_model(context, model.host, files["config"], work.gpus)
    values = {
        "model": binding.model,
        "task": task_name(binding),
        "data_format": binding.format,
        START: files["checkpoint"],
        DATA: data,
        "target": own_kpi(binding, work.gears["kpi"]),
        "methods": {module: one["name"] for module, one in methods.items()},
        **({ROUNDS: work.rounds} if work.is_loop else {}),
        "epochs": work.epochs,
        "patience": work.patience,
    }
    approved = Approved(
        plan_id=facts.plan.plan_id,
        gear=gear,
        values=values,
        kinds={START: files["checkpoint"]["schema"], **{f"{DATA}.{role}": "folder" for role in data}},
        gears={run.gear: _hands_on(store, run.run_id) for run in facts.runs if run.gear != gear},
        skills=allowed_skills(work, test_set=Role.BENCHMARK in data, generates=model.generates),
        gpus=work.gpus,
        gpu_type=work.task.get("gpu_type"),
        worker=prepared.get(WORKER),
        gpu_devices=work.gpu_devices,
        rounds=ROUNDS if work.is_loop else None,
        settings=facts.plan.settings,
    )
    kit = CvKit(
        context.defaults,
        binding,
        methods,
        kinds=work.kinds,
        only_kinds=work.only_kinds,
        scores_model=work.scores_model,
    )
    return approved, kit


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


__all__ = ["ROUNDS", "START", "approved_gear", "bind_model", "given_data", "task_name"]
