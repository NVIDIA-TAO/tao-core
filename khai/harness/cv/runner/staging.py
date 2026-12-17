# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Staging: what a gear session does with its request's data before its revision's run spec runs.

* ``stage_datasets``: each role's location becomes a content-addressed snapshot reference (a ``probe``
  then a ``snapshot`` Job);
* ``check_datasets``, ``check_experiment``, ``check_plan``: the checks on staged data before the first
  Job. The role snapshots index and share no sample (one ``check_disjoint`` Job); one binding fits the
  ``objective`` (the request's KPI with the task's metric identity), the data format, the GPUs and the
  checkpoint (``check_host``), and the workflow's operations, settings and dataset roles, or a plan run
  in segments' operations, mining and gap analysis vocabulary.

Every read of data is a Job through the dataset services (``DatasetReader``, implemented by
``runner.operations.DatasetOperations``); staging never opens data itself. Failures raise ``KhaiError``
with a stable code.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from khai.core.cv.schema.packs import DATASET_MANIFEST_FILE
from khai.core.cv.schema.plan import MetricIdentity
from khai.core.cv.vocab import (
    BINDING_OPERATIONS,
    ArtifactSchema,
    ErrorCode,
    Module,
    Operation,
    PoolSource,
    Role,
)
from khai.core.errors import ErrorCategory, KhaiError
from khai.harness.cv.context import CvContext
from khai.harness.cv.errors import RunCancelled, fail
from khai.harness.cv.registries.bindings import HostBinding
from khai.harness.cv.registries.workflows import Workflow, resolve_workflow
from khai.harness.cv.runner.mining import mining_method

Issue = dict[str, Any]


class DatasetReader(Protocol):
    """The dataset services staging reads data through, each call one Job on a worker
    (``runner.operations.DatasetOperations``).
    """

    def probe(self, uri: str) -> dict[str, Any]:
        """A location's profile: reachability, layout, counts, size, transfer mode."""

    def profile(self, reference: Mapping[str, Any]) -> dict[str, Any]:
        """A snapshot's counts, classes and embedding coverage."""

    def snapshot(self, location: str, kind: Mapping[str, Any]) -> dict[str, Any]:
        """``{dataset, profile}``: the location as a content-addressed snapshot."""

    def check_disjoint(
        self, datasets: Mapping[str, Any], data_format: str | None = None
    ) -> dict[str, Any]:
        """The role snapshots' profiles; fails when two roles share a sample or an image."""



@dataclass(frozen=True)
class StagingContext:
    """What staging reads: the CV context (``cv``), the dataset services (``datasets``), the host's
    artifact cache (``artifacts``: ``path``, ``read_json``) for checkpoints and the GPUs the Jobs can
    use (``gpus``; None: not configured, not checked). ``pinned``: the plan's containers get only
    ``gpus`` GPUs (its ``gpu_devices``), so the binding's training is checked as it runs there
    (``pin_gpus``).
    """

    cv: CvContext
    datasets: DatasetReader
    artifacts: Any
    gpus: int | None = None
    pinned: bool = False


# The configuration sections whose operations run on GPUs (``num_gpus``, ``gpu_ids``).
GPU_SECTIONS = ("train", "evaluate", "inference")


def pin_gpus(config: Mapping[str, Any], count: int) -> dict[str, Any]:
    """``config`` for a container that sees ``count`` GPUs (a plan's ``gpu_devices``, numbered 0..count-1
    inside it): each of its ``GPU_SECTIONS``, and each other section that names ``num_gpus`` or
    ``gpu_ids``, runs on all of them (``num_gpus: count``, ``gpu_ids: [0..count-1]``). Sections the
    config does not have are left to their defaults."""
    pinned = dict(config)
    for name, section in config.items():
        if isinstance(section, Mapping) and (
            name in GPU_SECTIONS or "num_gpus" in section or "gpu_ids" in section
        ):
            pinned[name] = {**section, "num_gpus": count, "gpu_ids": list(range(count))}
    return pinned


@dataclass(frozen=True)
class Staging:
    """One role's data to stage: where it is and the format the bindings read."""

    role: str
    location: str
    data_format: str


@dataclass(frozen=True)
class CheckInputs:
    """What a binding is checked against once the data is staged: the ``objective``, the snapshot
    references by role (``datasets``) and their profiles (``snapshots``).
    """

    objective: Mapping[str, Any]
    datasets: Mapping[str, Mapping[str, Any]]
    snapshots: Mapping[str, Mapping[str, Any]]


# --- Staging and profiles
# ------------------------------------------------------------------------------------------


def stage(context: StagingContext, staging: Staging) -> dict[str, Any]:
    """The content-addressed snapshot reference of one prepared location: a ``probe`` Job reads its
    listing, then a ``snapshot`` Job keyed by that listing (unchanged files re-attach the earlier
    snapshot; changed files snapshot again). The seam for importers: a location in another source
    format would be converted here first.
    """
    probed = context.datasets.probe(staging.location)
    if not probed["reachable"]:
        raise ValueError(f"{staging.location} is not reachable on the site")
    kind = {"role": staging.role, "format": staging.data_format, "listing": probed["listing"]}
    return context.datasets.snapshot(staging.location, kind)["dataset"]


def _location(role: str, entry: Any) -> tuple[str | None, list[Issue]]:
    """The location of one data entry, or the issue it raises."""
    if isinstance(entry, str):
        return entry, []
    if "uri" in entry:
        return entry["uri"], []
    if role == Role.MINING_POOL:
        unsupported = [source for source in entry if source != PoolSource.REAL]
        if unsupported:
            return None, [
                {
                    "code": ErrorCode.NOT_IMPLEMENTED,
                    "path": ["data", role, unsupported[0]],
                    "message": f"A {unsupported[0]} mining pool is not supported yet; "
                    "give the real pool only",
                }
            ]
        return _location(role, entry[PoolSource.REAL])
    return None, [
        {"code": ErrorCode.SCHEMA, "path": ["data", role], "message": "Give a location or {uri: ...}"}
    ]


def stage_datasets(
    context: StagingContext, data: Mapping[str, Any], data_format: str
) -> tuple[dict[str, Any], list[Issue], dict[str, str]]:
    """Every role's snapshot reference, an issue per role that cannot be staged, and the ``if_present``
    roles skipped because their location was not there (``data``: a normalized request's ``data``
    block). An ``if_present`` location that probes unreachable is left out without an issue; any other
    staging failure of it is an issue like any role's.
    """
    datasets, issues, skipped = {}, [], {}
    for role, entry in data.items():
        location, found = _location(role, entry)
        issues += found
        if location is None:
            continue
        try:
            if (
                isinstance(entry, Mapping)
                and entry.get("if_present")
                and not context.datasets.probe(location)["reachable"]
            ):
                skipped[role] = location
                continue
            datasets[role] = stage(context, Staging(role, location, data_format))
        except RunCancelled:  # a stop while the data stages cancels the session; it says nothing of the data
            raise
        except (KhaiError, ValueError, OSError) as error:
            message = f"{location} could not be staged as a {data_format} dataset: {error}"
            if not _job_failure(error):  # a failed Job's error says the cause; the data may be fine
                message += f". Prepare it in the task's layout ({DATASET_MANIFEST_FILE} and images/)"
            issues.append({"code": ErrorCode.DATASET, "path": ["data", role], "message": message})
    return datasets, issues, skipped


def _job_failure(error: Exception) -> bool:
    """A staging Job that ended without a worker's result (a crash, a lost process): its error is
    the backend's, carrying the process's last output, not a finding about the data."""
    return isinstance(error, KhaiError) and error.info.category is ErrorCategory.PROVIDER


# --- Checks on staged data
# -----------------------------------------------------------------------------------------


def objective(
    context: CvContext, request: Mapping[str, Any], hosts: Sequence[HostBinding]
) -> dict[str, Any]:
    """The normalized request's objective: its task, the first objective's metric identity (from the
    task profile), the target, every objective and guard, and ``simulation`` when a binding simulates.
    """
    task = request["task"][0]
    profile = context.tasks.describe(task)
    objectives = (request.get("kpi") or {}).get("objectives") or [{"metric": profile["primary_metric"]}]
    declared = context.tasks.metric(task, objectives[0]["metric"])
    goals = [
        {
            "metric": goal["metric"],
            **({"target": goal["target"]} if goal.get("target") is not None else {}),
            **({"task": goal["task"]} if goal.get("task", task) != task else {}),
        }
        for goal in objectives
    ]
    kpi = {
        "objectives": goals,
        **({"guards": request["kpi"]["guards"]} if (request.get("kpi") or {}).get("guards") else {}),
    }
    return {
        "task_profile": task,
        "simulation": any(host.simulation for host in hosts),
        "metric": {key: declared[key] for key in ("id", "direction", "unit")}
        | {"protocol": profile["protocol"]},
        **({"target": goals[0]["target"]} if "target" in goals[0] else {}),
        "kpi": kpi,
    }


def check_datasets(
    context: StagingContext, datasets: Mapping[str, Mapping[str, Any]]
) -> tuple[dict[str, Any], list[Issue]]:
    """(snapshot profiles by role, issues): every role snapshot indexes and no two roles share samples
    or images by content digest (``dataset`` names the role that failed to read; ``role_overlap`` the
    leak).
    """
    if not datasets:
        return {}, []
    try:
        return context.datasets.check_disjoint(datasets), []
    except KhaiError as error:
        issue = {
            "path": list(error.detail.get("path") or ["datasets"]),
            "code": error.code,
            "message": error.message,
        }
        if error.detail.get("overlaps"):
            issue["overlaps"] = error.detail["overlaps"]
        return {}, [issue]


def _check_binding(
    host: HostBinding, objective: Mapping[str, Any], snapshots: Mapping[str, Mapping[str, Any]]
) -> None:
    """The binding serves the objective's task and metric protocol, its simulation flag and the data
    format.
    """
    binding = host.binding
    metric = binding.spec.metric
    if objective["task_profile"] != binding.profile or objective["metric"] != {
        k: metric[k] for k in MetricIdentity.model_fields
    }:
        fail(ErrorCode.INCOMPATIBLE_OBJECTIVE, "Task and metric/protocol must match the model binding")
    if objective["simulation"] != host.simulation:
        fail(ErrorCode.SIMULATION_MISMATCH, "Synthetic bindings and real objectives cannot be mixed")
    if any(profile["format"] != binding.format for profile in snapshots.values()):
        fail(ErrorCode.INCOMPATIBLE_DATASET, "Dataset format differs from the selected binding")


def _check_gpus(host: HostBinding, gpus: int | None, pinned: bool = False) -> None:
    """The binding's training fits the GPUs: ``train.num_gpus`` processes, one per GPU of
    ``train.gpu_ids``, all on the ``gpus`` the Jobs can use (unchecked when not configured); on
    ``pinned`` GPUs, its training as the runner gives it them (``pin_gpus``)."""
    config = pin_gpus(host.binding.config, gpus) if pinned and gpus else host.binding.config
    train = config.get("train")
    if gpus is None or not isinstance(train, Mapping):
        return
    wanted = int(train.get("num_gpus") or 1)
    ids = train.get("gpu_ids") or []
    if wanted > gpus or any(int(gpu) >= gpus for gpu in ids):
        fail(
            ErrorCode.INVALID_BINDING,
            f"Binding {host.binding.id} trains on {wanted} GPUs (train.num_gpus, gpu_ids {list(ids)}) "
            f"but the Jobs can use {gpus}: set train.num_gpus and train.gpu_ids in the binding's config",
        )


def _check_checkpoint(context: StagingContext, checkpoint: Mapping[str, Any]) -> None:
    """The starting checkpoint is a nonempty model-checkpoint artifact."""
    path = context.artifacts.path(checkpoint)
    if checkpoint["schema"] != ArtifactSchema.CHECKPOINT or not path.stat().st_size:
        fail(ErrorCode.INVALID_CHECKPOINT, "A nonempty model-checkpoint artifact is required")


def _check_settings(workflow: Workflow, settings: Mapping[str, Any]) -> None:
    """The settings are the workflow's and satisfy its settings schema."""
    unknown = set(settings) - set(workflow.settings)
    if unknown:
        fail(
            ErrorCode.INVALID_SETTINGS,
            f"Workflow {workflow.id} does not accept settings {sorted(unknown)}",
        )
    issues = workflow.settings_issues(settings, ["settings"])
    if issues:
        fail(ErrorCode.INVALID_SETTINGS, "; ".join(issue["message"] for issue in issues))


def check_host(
    context: StagingContext, host: HostBinding, checkpoint: Mapping[str, Any], inputs: CheckInputs
) -> None:
    """The teacher fits a run on staged data: its binding is current, serves the objective's task and
    metric protocol and the data format, its training fits the GPUs, and ``checkpoint`` is a nonempty
    model checkpoint."""
    context.cv.check_fresh(host)
    _check_binding(host, inputs.objective, inputs.snapshots)
    _check_gpus(host, context.gpus, context.pinned)
    _check_checkpoint(context, checkpoint)


def check_plan(
    context: StagingContext, host: HostBinding, plan: Mapping[str, Any], inputs: CheckInputs
) -> None:
    """A plan run in segments, checked once its data is staged and before any of its Jobs: its teacher
    (``check_host``), the binding permits the model operations among the plan's ``ops``, the model mines
    when the plan may mine (``stage_methods``) and Astra's vocabulary is there when the plan's gap
    analysis reads it (``check_vocab``). ``plan``: ``{checkpoint, ops, methods, config}``."""
    check_host(context, host, plan["checkpoint"], inputs)
    missing = [op for op in plan["ops"] if op in BINDING_OPERATIONS and op not in host.operations]
    if missing:
        fail(
            ErrorCode.UNSUPPORTED_OPERATION,
            f"Binding {host.id} does not permit the plan's model operations {missing}",
        )
    if Operation.MINE in plan["ops"]:
        stage_methods(context, host, plan.get("methods") or {}, inputs)
    check_vocab(context, plan.get("config") or {})


def check_vocab(context: StagingContext, config: Mapping[str, Any]) -> None:
    """The dataset's PAS vocabulary folder is there when the gap analysis reads it
    (``gap_options.vocab_dir`` of the teacher's ``config``): a probe Job."""
    vocab = (config.get("gap_options") or {}).get("vocab_dir")
    if vocab and not context.datasets.probe(vocab)["reachable"]:
        fail(
            ErrorCode.DATASET,
            f"The Astra gap analysis reads the dataset's PAS vocabulary at {vocab} (attribute_vocab.json, "
            "accessory_vocab.json), which is not there: prepare it with the dataset",
        )


def check_experiment(
    context: StagingContext, experiment: Mapping[str, Any], inputs: CheckInputs
) -> tuple[HostBinding, Workflow, dict[str, Any]]:
    """(host binding, workflow, settings) for one feasible experiment (``{binding, checkpoint,
    workflow, settings?}``) on staged data; raises ``KhaiError``/``ValueError`` otherwise. The run's
    methods are staged by ``stage_methods``.
    """
    host = context.cv.host(experiment["binding"])
    check_host(context, host, experiment["checkpoint"], inputs)
    workflow = resolve_workflow(experiment["workflow"], context.cv.workflows)
    if not set(workflow.operations) <= set(host.operations):
        fail(
            ErrorCode.UNSUPPORTED_OPERATION, "Binding does not permit all operations this workflow needs"
        )
    settings = dict(experiment.get("settings", {}))
    _check_settings(workflow, settings)
    missing = set(workflow.required_roles) - set(inputs.datasets)
    if missing:
        fail(
            ErrorCode.MISSING_DATASETS,
            f"Workflow {workflow.id} requires dataset roles {sorted(missing)}",
        )
    return host, workflow, settings


def stage_methods(
    context: StagingContext, host: HostBinding, methods: Mapping[str, Any], inputs: CheckInputs
) -> dict[str, Any]:
    """The run's methods (``{module: {name, params}}``) for ``host``: every mining method runs the
    binding's model's own ``mine``, which encodes the data itself, so the model must mine.
    """
    staged = {module: dict(spec) for module, spec in methods.items()}
    mining = staged.get(Module.MINING.value) or {"name": mining_method(context.cv.defaults)}
    if Operation.MINE not in host.binding.spec.manifest["operations"]:
        fail(
            ErrorCode.UNSUPPORTED_OPERATION,
            f"Binding {host.id} cannot mine with {mining['name']}: its model has no mine operation",
        )
    return staged
