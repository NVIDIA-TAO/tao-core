# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compiling workflows: configuration over the one runner loop (D56). The predefined configs are the
installed gear declarations' ``workflows`` (a gear ships them in ``gear/workflows/``); a run spec may
name a custom one by ``workflow_ref``, whose config travels once in the plan's request and is
compiled the same way.

No workflow is shipped with tao-khai: which ones a site has is what its images describe (each
gear's ``gear.yaml`` names its own, ``workflow``).

A workflow is one run's loop: an optional ``gate``, a ``baseline`` once, up to ``rounds``
repetitions of ``round`` and ``final`` steps. A stop in the gate ends the run; a stop in the baseline or
a round ends the rounds and the final steps still run (the engine skips the rest). A config composes step
types from the installed declarations and binds their options to settings; the step library
(``khai.harness.cv.runner.steps``) builds each one — a declared ``build`` list, or the list its
gear's ``layout`` decision returns (one ``decide`` Job while the graph is built, with the
``prepare`` Jobs it asks for). ``build`` is the one entry point: it validates the settings against
the config, checks the inputs once (checkpoint, dataset formats, role separation), then lays out
the sections as the runner's step graph. No workflow has code of its own.
"""

import json
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from khai.core.cv.kinds import SLOT_KINDS
from khai.core.cv.resolved import method_choices
from khai.core.cv.schema import Deployment
from khai.core.cv.schema.code import CODE_FILES_SCHEMA, MAX_CODE_FILES, CodeBundle
from khai.core.cv.schema.components import AnalysisRequest
from khai.core.cv.schema.export import read_export
from khai.core.cv.validation import file_sha256
from khai.core.cv.vocab import (
    Answerer,
    ArtifactSchema,
    ErrorCode,
    Part,
    Slot,
    operation_component,
)
from khai.core.cv.workflows.declarations import declarations
from khai.core.cv.workflows.steps import step_type
from khai.core.cv.workflows.validate import typed_settings
from khai.core.errors import CapabilityError
from khai.core.validation import validate_json
from khai.harness.cv.documents import SCHEMA_VERSION
from khai.harness.cv.errors import fail
from khai.harness.cv.methods import CONFIG_FIELD
from khai.harness.cv.registries.workflows import (
    WorkflowRegistry,
    default_workflows,
    options,
    resolve,
    resolve_ref,
)
from khai.harness.cv.runner.cache import is_reference
from khai.harness.cv.runner.declared import declared_components
from khai.harness.cv.runner.engine.graph import output_of, round_of, round_step_id
from khai.harness.cv.runner.steps import StepPlan, builder
from khai.harness.cv.runner.steps.checker import resolve_kpi
from khai.harness.cv.runner.steps.layout import run_context_document
from khai.harness.cv.schema import merged

# the proxy embeddings of the evaluation the round analyzes (absent after a predict step)
EMBEDDINGS_SLOT = "proxy_embeddings"


def check_settings(workflow, settings):
    """Settings against the workflow's schema; integers must be integers (JSON Schema would accept 2.0
    or true). Fails ``invalid_settings``.
    """
    try:
        validate_json(settings, workflow.settings_schema())
    except ValueError as error:
        fail(
            ErrorCode.INVALID_SETTINGS,
            f"{workflow.id} settings: {error}",
            remediation=f"See the settings of {workflow.id}: khai.op workflows",
        )
    for key, value in settings.items():
        if workflow.settings.get(key, {}).get("type") == "integer" and type(value) is not int:
            fail(ErrorCode.INVALID_SETTINGS, f"{workflow.id} setting {key} must be an integer")


def for_spec(spec, defaults, workflows=None, configs=None):
    """The registry a run spec's workflow resolves in, verified by the spec's ``workflow_ref``
    checksum.

    Predefined: the runner's own file, which must match the pinned checksum. Custom: its config from
    ``configs`` (the plan's workflow configs, from its request), checked like a predefined one. A spec
    without a ref (hand-written, research) runs the predefined workflow it names.
    """
    ref = spec.get("workflow_ref")
    if ref is None:
        registry = workflows or default_workflows()
        registry.get(spec["workflow"]).check_version(spec["workflow_version"])
        return registry
    if ref["id"] != spec["workflow"]:
        fail(
            ErrorCode.WORKFLOW_MISMATCH,
            f"Run spec names workflow {spec['workflow']} but its ref is {ref['id']}",
        )
    workflow = resolve_ref(
        ref, configs, workflows, defaults=defaults, given=spec.get("inputs") or ()
    )
    workflow.check_version(spec["workflow_version"])
    return WorkflowRegistry([workflow])


@dataclass(frozen=True)
class WorkflowSources:
    """Where a run spec's workflow comes from: a registry (default: the predefined workflows) and the
    plan's custom workflow configs, from its request (sha256 -> config).
    """

    workflows: WorkflowRegistry | None = None
    configs: Mapping[str, Any] | None = None


def step_name(step: Mapping[str, Any]) -> str:
    """A step's id in the graph: its own ``id``, else its step type."""
    return step.get("id", step["step"])


def _roundstep_name(number: int, step: Mapping[str, Any]) -> str:
    """A round step's id in the graph: its name, prefixed with its round."""
    return round_step_id(number, step_name(step))


def _check_model_operations(binding: Any, steps: Sequence[Mapping[str, Any]]) -> None:
    """Every step that runs an operation of the bound model runs one the model's manifest offers
    (a build list, a gear's layout included, may call an operation only some models have).
    ``unsupported_operation`` naming the step, the operation and the model otherwise.
    """
    if binding is None:  # a model-free run: no model-pack operation can be named
        return
    offered = sorted(binding.spec.manifest["operations"])
    components = {
        operation_component(entry.operation, binding.model): entry.operation
        for entry in declared_components().values()
        if entry.bound == "binding"
    }
    for step in steps:
        operation = components.get(step["component"])
        if operation is not None and operation not in offered:
            fail(
                ErrorCode.UNSUPPORTED_OPERATION,
                f"Step {step['id']} runs the bound model's {operation} operation, which model "
                f"{binding.model} does not offer (it offers: {', '.join(offered)})",
                kind=CapabilityError,
                remediation=f"Bind a model that offers {operation}, or configure the site so "
                "that the step does not need it",
            )


def _stage_inputs(runner, inputs: Mapping[str, Any] | None) -> dict[str, Any]:
    """Stage the run's inputs through the artifact store, one per named slot (a request's
    ``inputs``): each ``{kind, uri, sha256?}`` becomes the ``{uri, sha256, schema}`` reference a
    step giving that slot would put in it (its kind as the schema). A given ``sha256`` is
    verified on read (``artifacts.path``); an absent one is computed at staging, which is the
    provenance of what ran.
    """
    staged = {}
    for name, artifact in (inputs or {}).items():
        artifact = dict(artifact)
        if artifact.get("sha256") is None:
            artifact["sha256"] = file_sha256(_local_file(artifact["uri"], f"inputs.{name}"))
        stager = _INPUT_STAGERS.get(artifact["kind"])
        if stager is None:
            raise ValueError(
                f"Run input {name}: no stager for kind {artifact['kind']!r} "
                f"(stageable: {sorted(_INPUT_STAGERS)})"
            )
        staged[name] = stager(runner, name, artifact)
    return staged


def _checked_input(runner, artifact: Mapping[str, Any]) -> Path:
    """The verified local file of an ``{uri, sha256, schema}`` reference for the input artifact:
    the store's copy when it holds the digest (an artifact a container path names), else the
    verified file the URI names."""
    return runner.artifacts.path(
        {"uri": artifact["uri"], "sha256": artifact["sha256"], "schema": artifact["kind"]}
    )


def _analysis_request_value(runner, name: str, artifact: Mapping[str, Any]) -> dict[str, Any]:
    """The ``AnalysisRequest`` an ``analysis_request`` input stages as (the value ``predict``
    gives: the document itself): the JSON verified, parsed and every artifact reference its
    ``context`` lists verified by digest.
    """
    path = _checked_input(runner, artifact)
    request = AnalysisRequest.parse(
        json.loads(path.read_text()), f"input {name}"
    ).model_dump(mode="json")
    for ref in runner.artifacts.references(request):
        runner.artifacts.verify_held(ref)
    return request


_INPUT_STAGERS = {  # kind id -> stager(runner, name, artifact) -> the slot's value
    SLOT_KINDS["exported"]: None,  # _exported_value, bound below its definition
    SLOT_KINDS["analysis_request"]: _analysis_request_value,
}



def _exported_value(runner, name: str, artifact: Mapping[str, Any]) -> dict[str, Any]:
    """The ``Exported`` value an ``exported`` input stages as (the shape an ``export`` step gives):
    ``export.json`` the input's ``uri`` names, verified and parsed (``read_export`` — a
    batch-size-form document upgrades), ``files`` a verified reference for every file it lists,
    provenance the input's name.
    """
    metadata = {
        "uri": artifact["uri"],
        "sha256": artifact["sha256"],
        "schema": ArtifactSchema.EXPORT_METADATA.value,
    }
    path = runner.artifacts.path(metadata)
    export = read_export(json.loads(path.read_text()))  # a batch-size-form file upgrades
    files = []
    for graph in export.graphs:
        for entry in (graph.file, *graph.external_data):
            files.append(_staged_file(runner, path, entry))
    for entry in export.sidecars:
        files.append(_staged_file(runner, path, entry))
    checkpoint = runner.artifacts.held(export.source, ArtifactSchema.CHECKPOINT.value) or {
        "schema": ArtifactSchema.CHECKPOINT.value,
        "sha256": export.source,
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "metadata": metadata,
        "files": files,
        "provenance": {"input": name, "checkpoint": checkpoint},
    }


def _staged_file(runner, export_json: Path, entry: Any) -> dict[str, str]:
    """The verified reference of one file ``export.json`` lists (its digest is the metadata's).
    The file sits beside ``export.json``, or, for an artifact-store-resident export (a
    ``{from_stage, slot}`` follow-up input), under the store by its digest."""
    ref = (
        {
            "uri": (export_json.parent / entry.path).resolve().as_uri(),
            "sha256": entry.sha256,
            "schema": ArtifactSchema.DATASET_FILE.value,
        }
        if (export_json.parent / entry.path).is_file()
        else runner.artifacts.held(entry.sha256, ArtifactSchema.DATASET_FILE.value)
    )
    if ref is None:
        raise ValueError(
            f"inputs: {entry.path} is neither beside {export_json.name} nor in the artifact store"
        )
    runner.artifacts.verify_held(ref)
    return ref


def _code_value(runner, name: str, artifact: Mapping[str, Any]) -> dict[str, str]:
    """The reference a ``code`` input stages as: the bundle the input's ``uri`` names, its bytes
    verified and parsed (``CodeBundle``: valid sources, an entry in its files)."""
    path = _checked_input(runner, artifact)
    CodeBundle.parse(json.loads(path.read_text()), f"inputs.{name}")
    reference = {"uri": artifact["uri"], "sha256": artifact["sha256"], "schema": ArtifactSchema.CODE_BUNDLE.value}
    return runner.artifacts.held(artifact["sha256"], reference["schema"]) or reference


def _code_workspace_value(runner, name: str, artifact: Mapping[str, Any]) -> dict[str, Any]:
    """The value a ``code_workspace`` input stages as (the files a ``run_code`` Job's workspace
    manifest names — a ``{from_stage, slot: code_workspace}`` input): the manifest's bytes verified
    and parsed, every file reference it holds verified held; the ``{name: ref}`` a consumer's
    ``input`` becomes (``input.<name>`` inside the Job — the files' relative names, never paths a
    model named)."""
    path = _checked_input(runner, artifact)
    manifest = json.loads(path.read_text())
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema") != CODE_FILES_SCHEMA
        or not isinstance(manifest.get("files"), dict)
    ):
        raise ValueError(f"inputs.{name}: not a {CODE_FILES_SCHEMA} manifest")
    files = manifest["files"]
    if len(files) > MAX_CODE_FILES:
        raise ValueError(f"inputs.{name}: the manifest names more than {MAX_CODE_FILES} files")
    staged = {}
    for relative, reference in sorted(files.items()):
        if (
            not isinstance(relative, str)
            or not relative
            or relative.startswith("/")
            or any(part in ("", ".", "..") for part in relative.split("/"))
        ):
            raise ValueError(f"inputs.{name}: {relative!r} is no relative file name")
        if (
            not is_reference(reference)
            or reference["schema"] != ArtifactSchema.DATASET_FILE.value
        ):
            raise ValueError(f"inputs.{name}: manifest file {relative!r} is no artifact reference")
        held = runner.artifacts.held(reference["sha256"], ArtifactSchema.DATASET_FILE.value)
        if held is None:
            raise ValueError(f"inputs.{name}: manifest file {relative!r} is not held")
        runner.artifacts.verify_held(held)
        staged[relative] = held
    return staged


_INPUT_STAGERS[SLOT_KINDS["code"]] = _code_value
_INPUT_STAGERS[SLOT_KINDS["exported"]] = _exported_value
_INPUT_STAGERS[SLOT_KINDS["code_workspace"]] = _code_workspace_value


def _local_file(uri: str, where: str) -> Path:
    """The local file a ``file://`` uri names; ``ValueError`` for any other scheme (staging of
    non-local artifacts is the Storage Controller's, not this builder's)."""
    parsed = urlparse(uri)
    if parsed.scheme != "file" or parsed.netloc or parsed.query or parsed.fragment:
        raise ValueError(f"Run input {where}: staging needs a local file URI, not {uri!r}")
    return Path(unquote(parsed.path))


def build(bound, inputs, workflows=None):
    """The validated step graph of one workflow run (``bound``: ``steps.BoundRunner``; ``inputs``:
    ``steps.RunInputs``). Deterministic: same inputs -> same graph.

    Checks first, in order: the settings, the dataset roles (``missing_datasets``), the KPI, the cached
    checkpoint, one ``check_disjoint`` Job over the roles the workflow reads (so the runner needs an
    ExecutionPort; no Job when it reads none). Then each section is laid out with its part; a step
    laid out by its gear's ``layout`` decision brings its own preconditions (the decision refuses,
    or asks for ``prepare`` Jobs). Last, every Job of the bound model the graph names is an
    operation the model offers (``unsupported_operation``), and the runner validates the graph.
    """
    runner, binding = bound.runner, bound.binding
    choices = method_choices(runner.defaults, inputs.methods, runner.methods)
    workflow = (workflows or default_workflows()).get(inputs.workflow)
    settings, datasets, checkpoint = dict(inputs.settings or {}), inputs.datasets, inputs.checkpoint
    check_settings(workflow, settings)
    missing = set(workflow.required_roles) - set(datasets)
    if missing:
        fail(
            ErrorCode.MISSING_DATASETS,
            f"Workflow {workflow.id} requires dataset roles {sorted(missing)}",
        )
    roles = {role: ref for role, ref in datasets.items() if role in workflow.dataset_roles}

    kpi = resolve_kpi(binding, inputs.kpi) if binding is not None else None
    if checkpoint is not None:
        runner.artifacts.verify_held(checkpoint)
    staged_inputs = _stage_inputs(runner, inputs.inputs)
    # A worker reads the data; a workflow that reads no role (one export step) has none to check
    if roles:
        if runner.operations is None:
            raise ValueError(
                "Building a workflow checks its datasets as a Job: "
                "compose the runner with an ExecutionPort"
            )
        snapshots = runner.operations.datasets().check_disjoint(
            roles,
            binding.format if binding is not None else None,
            (binding.profile,) if binding is not None else (),
        )
    else:
        snapshots = {}
    declared = declarations()
    asks = inputs.answerer != Answerer.POLICY  # under the policy a gear's decision never asks
    plan = StepPlan(
        runner,
        binding,
        checkpoint=checkpoint,
        datasets=roles,
        kpi=kpi,
        scoring=inputs.scoring,
        snapshots=snapshots,
        answerer=inputs.answerer,
        defaults=runner.defaults,
        methods=runner.methods,
        provides=runner.provides,
        choices=choices,
        settings=settings,
        patience=inputs.patience,
        inputs=staged_inputs,
        evidence=tuple(inputs.evidence or ()),
        state_names=declared.state_names(),
        asking=frozenset(declared.decision_components()) if asks else frozenset(),
    )
    plan.rounds = workflow.rounds(settings)  # known before any step is laid out (a layout reads it)

    # A declared option of the deployment type a step leaves unset takes the run's deployment: the
    # request's ``deployment`` block fills the workflow's deployment-typed settings.
    deployment = next(
        (
            deepcopy(settings[name])
            for name in typed_settings(workflow.config, Deployment)
            if settings.get(name) is not None
        ),
        None,
    )

    def run_options(step):
        """The step's resolved options: an unset option of the ``deployment`` type takes the run's
        deployment target (``None`` when the run has none).
        """
        values = resolve(options(step), settings, workflow.settings)
        if deployment is not None:
            for key, spec in step_type(step["step"]).options.items():
                if spec.type == "deployment" and values.get(key) is None:
                    values[key] = deepcopy(deployment)
        return values

    plan.step_options = [
        (step["step"], run_options(step))
        for step in workflow.steps()
    ]

    # The run's decide context, written once: every decide Job names its sha256 and reads the
    # members its requests mark ``{$context:}`` (none for a model-free run).
    document = run_context_document(plan)
    if document:
        plan.context_ref = runner.artifacts.put_json(document, ArtifactSchema.RUN_CONTEXT)

    def lay_out(section, part, name):
        """Add ``section``'s steps to the graph in ``part``, each with the id ``name(step)``."""
        plan.part = part
        for step in section:
            builder(step["step"])(plan, name(step), run_options(step))

    lay_out(workflow.gate, Part.GATE, step_name)
    lay_out(workflow.baseline, Part.BASELINE, step_name)
    if Slot.EVALUATION in plan.slots:
        # After a baseline its evaluation is accepted, and the first round analyzes it
        evaluation = plan.slots[Slot.EVALUATION]
        plan.slots[Slot.ACCEPTED] = evaluation
        for slot, leaf in ((Slot.ANALYSIS_REQUEST, "analysis_request"), (EMBEDDINGS_SLOT, "embeddings")):
            plan.slots[slot] = output_of(evaluation["$from"], *evaluation["path"], leaf)
    for number in range(1, plan.rounds + 1):
        plan.round = number
        lay_out(workflow.round, Part.ROUND, partial(_roundstep_name, number))
    lay_out(workflow.final, Part.FINAL, step_name)
    graph = deepcopy({"schema_version": SCHEMA_VERSION, "steps": plan.steps})
    if choices:
        graph["methods"] = deepcopy(choices)
    config = merged(dict(settings.get(CONFIG_FIELD) or {}), dict(inputs.config or {}))
    if config:
        graph[CONFIG_FIELD] = deepcopy(config)
    if workflow.round_failures is not None:
        graph["round_failures"] = {"max": workflow.max_failed_rounds(settings)}
    if plan.context_ref is not None:
        graph["context"] = dict(plan.context_ref)
    _check_model_operations(binding, graph["steps"])
    runner.validate(graph)
    return graph


__all__ = [
    "WorkflowSources",
    "build",
    "check_settings",
    "for_spec",
    "round_of",
    "round_step_id",
    "step_name",
]
