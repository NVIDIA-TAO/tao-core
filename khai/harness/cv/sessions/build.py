# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The run spec of a session, built from its job: the only part of a session that reads a workflow.

The data the workflow reads is staged and checked (``staged_data``), the experiment is checked
(``runner.staging.check_experiment``) and the run is stamped with the job's gear (``run_spec``). A
workflow of the request's own travels in the job (``workflow_sources``). The runner that runs the
spec has the request's model bound (``bound_runner``).
"""

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from khai.core.cv.container import Stage
from khai.core.cv.schema.workflow import Deployment
from khai.core.cv.vocab import ArtifactSchema, ErrorCode
from khai.core.cv.workflows.validate import typed_settings
from khai.harness.cv.context import CvContext
from khai.harness.cv.errors import fail
from khai.harness.cv.methods import effective_methods
from khai.harness.cv.recipes import held_out
from khai.harness.cv.registries.models import BindingRequest
from khai.harness.cv.registries.workflows import Workflow, recorded_version, resolve_workflow
from khai.harness.cv.runner.compose import default_registry, register_model
from khai.harness.cv.runner.engine import Runner, RunnerOptions
from khai.harness.cv.runner.operations import DatasetOperations, OperationScope, RevisionOperations
from khai.harness.cv.runner.staging import (
    CheckInputs,
    StagingContext,
    check_datasets,
    check_experiment,
    objective,
    pin_gpus,
    stage_datasets,
)
from khai.harness.cv.runner.steps import BoundRunner
from khai.harness.cv.runner.workflows import WorkflowSources
from khai.harness.cv.runner.workspace import WorkspaceProviders
from khai.harness.cv.schema import merged
from khai.harness.cv.sessions.records import SessionCancel
from khai.harness.cv.site.site import ExecutionSite, budget_site
from khai.harness.logs import log_event

Staged = tuple[StagingContext, dict[str, Any], dict[str, Any], dict[str, str]]

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Driver:
    """What a session's driver builds its run spec with: the runner with the model bound, the
    workspace providers and the session's cancel control (a cancel stops the staging Job that runs).
    """

    bound: BoundRunner
    providers: WorkspaceProviders
    control: SessionCancel


def approved_workflow(context: CvContext, job: Mapping[str, Any], spec: Mapping[str, Any]) -> Workflow:
    """Resolve the approved definition before opening workers or staging any files."""
    workflow = resolve_workflow(
        job["workflow"], context.workflows, given=job.get("inputs") or {}
    )
    pin = job.get("workflow_version", spec.get("workflow_version"))
    workflow.check_version(recorded_version(job["workflow"], pin))
    if "workflow_version" in spec:
        workflow.check_version(spec["workflow_version"])
    return workflow


def run_spec(
    context: CvContext,
    job: Mapping[str, Any],
    driver: Driver,
    staged: Callable[[Mapping[str, Any], Mapping[str, Any], Driver], Staged],
) -> dict[str, Any]:
    """The revision's run spec, from the session's job: the data the workflow reads staged and
    checked (``staged``: the sessions' ``staged``), the experiment checked
    (``runner.staging.check_experiment``: the binding, the GPUs, the starting checkpoint, the
    operations, the settings against the workflow's own schema, the dataset roles), the run stamped
    with the job's gear. A workflow of the request's own (a config, or one step) is pinned by
    reference.
    """
    workflow = approved_workflow(context, job, {})
    host = context.host(job["binding"]) if job.get("binding") else None
    # a mining workflow's methods resolve (``effective_methods``: the request's choices, the
    # site's, the bound model manifest's and the described contracts' defaults); another workflow's
    # resolve the same way but the request's own choices ride verbatim — a workflow that never
    # mines does not check a mining method it happens to carry
    choices = (
        effective_methods(context, job.get("methods"), host)
        if workflow.mines()
        else {
            **effective_methods(context, None, host),
            **{module: dict(spec) for module, spec in (job.get("methods") or {}).items()},
        }
    )
    read = _read_by(workflow, {**job["datasets"], **job["heldout"]})
    staging, datasets, snapshots, skipped = staged(job, read, driver)
    goal = (
        objective(context, {"task": [host.binding.profile], "kpi": job["kpi"]}, [host])
        if host is not None
        else {}
    )
    experiment = {
        "binding": host.id if host is not None else None,
        "checkpoint": _starting_checkpoint(job.get("checkpoint"), driver.bound),
        "workflow": job["workflow"],
        "settings": _settings(workflow, job),
        "given": list(job.get("inputs") or {}),
    }
    _, workflow, settings = check_experiment(
        staging, experiment, CheckInputs(goal, datasets, snapshots)
    )
    pinned = {"workflow_ref": workflow.ref()} if isinstance(job["workflow"], Mapping) else {}
    return {
        "plan_id": job["plan_id"],
        "revision": job["revision"],
        "decisions": job["decisions"],
        "workflow": workflow.id,
        "workflow_version": workflow.version,
        **pinned,
        "settings": settings,
        "config": dict(job.get("config") or {}),
        **({"binding": host.id} if host is not None else {}),
        **({"checkpoint": experiment["checkpoint"]} if experiment.get("checkpoint") else {}),
        "datasets": datasets,
        **({"skipped_datasets": skipped} if skipped else {}),
        "inputs": dict(job.get("inputs") or {}),
        **({"evidence": [dict(item) for item in job["evidence"]]} if job.get("evidence") else {}),
        "kpi": job["kpi"],
        "gear": job["gear"],
        "budget": job["budget"],
        **({"methods": choices} if choices else {}),
    }


def workflow_sources(context: CvContext, job: Mapping[str, Any]) -> WorkflowSources:
    """Where the run spec's workflow comes from. A request's own workflow (a config, or one
    step) travels in the session's job: the run resolves the reference its spec pins from it.
    A predefined one is the runner's own.
    """
    if not isinstance(job["workflow"], Mapping):
        return WorkflowSources()
    workflow = resolve_workflow(
        job["workflow"], context.workflows, given=job.get("inputs") or {}
    )
    return WorkflowSources(configs={workflow.sha256: workflow.config})


def staged_data(
    site: ExecutionSite, job: Mapping[str, Any], data: Mapping[str, Any], driver: Driver
) -> Staged:
    """``data`` (the job's datasets the workflow reads, by role) staged (snapshots by role) and
    checked (disjoint roles): the staging context, the dataset references, their profiles and the
    ``if_present`` roles skipped as not there; ``dataset`` when a role cannot be staged. A cancel
    of the session cancels the staging Job that runs (``driver.control``).
    """
    context = site.context
    host = context.host(job["binding"]) if job.get("binding") else None
    scope = OperationScope(
        job["plan_id"],
        job["revision"],
        context.defaults["runner"]["default_run_id"],
        Stage.PLANNING,
    )
    budgeted = budget_site(site, job)
    services = DatasetOperations(budgeted.client(driver.providers), scope, driver.control)
    staging = StagingContext(
        context,
        services,
        driver.bound.runner.artifacts,
        budgeted.gpus,
        pinned=getattr(budgeted, "gpu_devices", None) is not None,
    )
    datasets, issues, skipped = stage_datasets(
        staging,
        data,
        host.binding.format if host is not None else None,
        host.binding.profile if host is not None else None,
    )
    for role, location in skipped.items():
        log_event(
            _LOGGER,
            "gear.dataset_skipped",
            gear=job.get("gear"),
            job_id=job.get("plan_id"),
            role=role,
            uri=location,
        )
    snapshots, found = (
        check_datasets(staging, datasets, host.binding.profile if host is not None else None)
        if not issues
        else ({}, [])
    )
    issues += found
    if issues:
        fail(ErrorCode.SITE_INPUT_INVALID, "; ".join(issue["message"] for issue in issues))
    return staging, datasets, snapshots, skipped


def bound_runner(site: ExecutionSite, job: Mapping[str, Any]) -> tuple[BoundRunner, WorkspaceProviders]:
    """A runner of the session's revision with the request's model bound (its configuration
    overridden by the request's ``config``, and run on all the plan's GPUs when it names them:
    ``pin_gpus``).
    """
    context = site.context
    host = context.host(job["binding"]) if job.get("binding") else None
    model = host.binding if host is not None else None
    registry = default_registry(context.models)
    binding = None
    if model is not None:
        pack = None if model.pack == model.model else model.pack
        config = merged(model.config, job["config"])
        if job.get("gpu_devices"):
            config = pin_gpus(config, len(job["gpu_devices"]))
        binding = register_model(
            registry,
            BindingRequest(model.model, pack, config, timeout_seconds=model.timeout_seconds),
            models=context.models,
        )
    providers = site.providers
    operations = RevisionOperations(budget_site(site, job).client(providers), job["plan_id"], job["revision"])
    runner = Runner(
        registry,
        providers,
        RunnerOptions(
            defaults=context.defaults,
            operations=operations,
            methods=site.offers().methods(),
            provides=site.offers().provides(),
        ),
    )
    return BoundRunner(runner, binding), providers


def _read_by(workflow: Workflow, data: Mapping[str, Any]) -> dict[str, Any]:
    """The request's datasets a session stages: the roles the workflow's steps read, the roles it
    accepts without reading them (``optional_roles``), and a sealed role held out (no role of the
    run may share samples with it, so it is staged and checked against the others). A role the
    workflow never reads is not staged, so it is neither snapshot nor checked against the others.
    """
    roles = {*workflow.dataset_roles, *workflow.optional_roles}
    return {
        role: dataset
        for role, dataset in data.items()
        if role in roles or held_out(role, dataset)
    }


def _settings(workflow: Workflow, job: Mapping[str, Any]) -> dict[str, Any]:
    """The job's workflow settings, every setting the workflow declares of the deployment type
    filled with the job's deployment (by type, whatever the setting's name; a job without a
    deployment fills none).
    """
    settings = dict(job["settings"])
    if job.get("deployment"):
        settings |= {name: job["deployment"] for name in typed_settings(workflow.config, Deployment)}
    return settings


def _starting_checkpoint(checkpoint: Any, bound: BoundRunner) -> Any:
    """The job's starting checkpoint as the artifact reference a run spec pins: a reference as it
    is (a catalog source became one when the model files were prepared), a URI's file stored in the
    artifact cache; ``invalid_checkpoint`` for a URI that is no readable file on this machine.
    """
    if not isinstance(checkpoint, str):
        return checkpoint
    path = Path(urlsplit(checkpoint).path)
    if not path.is_file():
        fail(ErrorCode.INVALID_CHECKPOINT, f"The checkpoint {checkpoint} is not a readable file")
    return bound.runner.artifacts.put_file(path, ArtifactSchema.CHECKPOINT)
