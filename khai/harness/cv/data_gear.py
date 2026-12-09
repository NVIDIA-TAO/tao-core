# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Data Gear: the DEFT loop for one teacher, as its own session on the workflow runner (``cv/runner``).

The Data Gear is a loop, not a fixed list of steps: each round it evaluates the teacher, diagnoses its
failures, mines pool samples near them, fine-tunes and keeps the better checkpoint, until the KPI is
met, the rounds stop improving (``decisions.no_gain_patience`` rounds in a row without a kept
checkpoint) or its budget runs out. The workflow (``deft_mining`` by default) says
which steps run; the runner runs them as Jobs and decides inside the loop with the coded rules. The
fine-tune loop only starts the session, polls it and reads its final outcome.

- ``DataGearSession`` is the stage's single step. Its job is khai.core's session request
  (``khai.core.cv.schema.gears.DataGearRequest``: the teacher, the unsealed datasets, the KPI, the
  deployment, the request's methods over the CV defaults (its mining method, else the CV defaults',
  ``runner.mining``), the epochs, the binding's configuration, the budget)
  inside the loop's envelope (``SESSION_JOB_SCHEMA``) with what that request does not carry: the plan
  and revision, the starting checkpoint as an artifact reference, the decision settings (who answers
  them, the no-gain patience), the workflow settings it has no field for and the sealed roles the
  mining step holds out.
- ``DataGearSessions`` is the gear's backend (an ``ExecutionPort``). ``submit`` converts the envelope
  into the run's job (``job``), records it and starts a driver thread. The driver opens the gear's
  containers (``GearSite.open``), stages the data (``runner.staging``: snapshots, the disjoint and
  experiment checks, which pin the mining policy's embedding space for the neighbour selector), builds
  the revision's run spec and runs it (``runner.run_spec.run_revision``), its Jobs in those containers.
  ``status`` reads the session record; a session no driver of this process advances is resumed by a
  new one (the run is saved, so it continues where it stopped). ``result`` is a
  ``khai.core.cv.schema.gears.DataGearResult``.

Who answers a decision the run parks on is the envelope's ``decisions.answerer``: ``policy`` (the
scripted flow) never parks; ``agent`` parks, the session reports the decision (``pending_decision``)
and resumes when it is answered (``answer_decision``, by the plan executor through an agent task).
"""

from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Any

from khai.core.cv.container import JobState
from khai.core.cv.defaults import method_params, with_methods
from khai.core.cv.schema.common import Ref
from khai.core.cv.schema.gears import DataGearRequest, DataGearResult
from khai.core.cv.schema.packs import CheckpointSource
from khai.core.cv.validation import json_schema
from khai.core.cv.vocab import Disposition, ErrorCode, Gear, Method, Module, Role
from khai.harness.cv.context import ENDPOINT_PARAMS
from khai.harness.cv.errors import fail
from khai.harness.cv.gear_session import GearSessions, SessionCancel, SessionState
from khai.harness.cv.recipes import StageInputs, Step, StepOutput, location, sealed
from khai.harness.cv.registries.workflows import MINED_SELECTION, Workflow, resolve_workflow
from khai.harness.cv.runner.gears import BoundRunner
from khai.harness.cv.runner.gears.common.decisions.checker import resolve_kpi
from khai.harness.cv.runner.mining import DETERMINISTIC_V2, KNN, METHODS
from khai.harness.cv.runner.operations import VERDICTS_DETAILED_KEY
from khai.harness.cv.runner.report import iteration_records
from khai.harness.cv.runner.results import (
    ANALYZER_PREFIX,
    MINER_PREFIX,
    ROUTER_PREFIX,
    ResultScope,
    last_result,
    run_result,
    training_of,
)
from khai.harness.cv.runner.staging import (
    CheckInputs,
    check_experiment,
    objective,
    stage_methods,
)
from khai.harness.cv.runner.workflows import WorkflowSources
from khai.harness.cv.runner.workspace import WorkspaceProviders
from khai.harness.cv.schema import TEXT_SCHEMA

PART = "Data Gear"

DEFAULT_WORKFLOW = "deft_mining"  # a session request that names no workflow (one written before it could)
# ``DataGearResult.artifacts``: ``training/<file>`` for the files of the training that made the checkpoint
TRAINING_ARTIFACTS = "training"
GAP_REPORT = "gap_report"
VERDICTS_DETAILED = "astra_verdicts_detailed"  # the VLM checks of the gap analysis, one JSON line per claim
# a mining-only run's: what it mined (``MINED_SELECTION``) and the mined pool rows (``MINED_SAMPLES``)
MINED_SAMPLES = "mined_samples"

_OBJECT = {"type": "object"}
SESSION_JOB_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["request", "plan_id", "revision", "checkpoint", "decisions", "settings", "heldout"],
    "properties": {
        "request": json_schema(DataGearRequest),
        "plan_id": TEXT_SCHEMA,
        "revision": {"type": "integer", "minimum": 1},
        "checkpoint": {"oneOf": [json_schema(Ref), json_schema(CheckpointSource)]},  # a Ref, or a source
        "decisions": _OBJECT,  # {answerer, no_gain_patience?}
        "settings": _OBJECT,  # the workflow settings the request has no field for (iterations, ...)
        "heldout": _OBJECT,  # the sealed roles by role: the mining step excludes their samples
    },
}
DATA_GEAR_RESULT_SCHEMA = json_schema(DataGearResult)


class DataGearSession(Step):
    """The stage's single step: the session request for the revision's teacher. Its result carries
    the final metrics and the trained checkpoint, which the Model Gear starts from.
    """

    name, operation = "data_gear", "data_gear"
    job_schema = SESSION_JOB_SCHEMA
    result_schema = DATA_GEAR_RESULT_SCHEMA
    reports_targets = True

    def artifacts(self, output: StepOutput) -> dict[str, Any]:
        return {"checkpoint": output.result["checkpoint"], **output.result.get("artifacts", {})}

    def _job(self, inputs: StageInputs, done: Mapping[str, StepOutput]) -> dict[str, Any]:
        gears = inputs.gears
        settings = dict(gears["data_gear"])
        config = settings.pop("config", {})
        own = inputs.binding.binding.spec.manifest.get("methods") or {}  # the teacher's catalog methods
        chosen = {
            Module.MINING.value: {"name": inputs.mining_method},
            **{module: {"name": name} for module, name in own.items()},
            **(gears.get("methods") or {}),
        }
        if chosen.get(Module.GAP_ANALYSIS.value, {}).get("name") in VOCABULARY_METHODS:
            vocab = {"vocab_dir": vocab_dir(gears["datasets"])}
            config = {**config, "gap_options": {**vocab, **config.get("gap_options", {})}}
        for module, spec in chosen.items():  # each valid over khai.core's params contract
            method_params(module, spec["name"], spec.get("params"))
        data_gear: dict[str, Any] = {
            # the request's methods over the teacher's, with only the params they give: the run
            # completes them over the site's CV defaults (``with_methods``), e.g. the gateway's VLM for Astra
            "methods": {
                module: {"name": spec["name"], "params": dict(spec.get("params") or {})}
                for module, spec in chosen.items()
            },
            "config": config,
        }
        if "epochs" in settings:
            data_gear["epochs"] = settings.pop("epochs")
        workflow = gears.get("workflow") or DEFAULT_WORKFLOW
        data_gear["workflow"] = workflow
        model = gears["model"]
        deployment = gears["model_gear"].get("deployment")
        if deployment is None and "deployment" in resolve_workflow(workflow).profile().requires:
            fail(ErrorCode.INVALID_SETTINGS, "A Data Gear session needs the request's deployment")
        request = {
            "schema_version": 1,
            "teacher": {
                "model_id": model["model_id"],
                "pack": model["model_id"],  # the site binding: the session resolves its pack
                "checkpoint": model["checkpoint"].get("uri") or model["checkpoint"]["source"],
            },
            "datasets": {
                role: data for role, data in gears["datasets"].items() if not _held_out(role, data)
            },
            "kpi": gears["kpi"],
            **({"deployment": deployment} if deployment is not None else {}),
            "data_gear": data_gear,
            "budget": dict(gears["budget"]),
            "output": f"{inputs.plan_id}/revision-{inputs.revision}/{Gear.DATA_GEAR.value}",
            **({"gpu_type": inputs.gpu_type} if inputs.gpu_type else {}),
            **({"gpu_devices": list(inputs.gpu_devices)} if inputs.gpu_devices else {}),
        }
        return {
            "request": request,
            "plan_id": inputs.plan_id,
            "revision": inputs.revision,
            "checkpoint": model["checkpoint"],
            "decisions": gears["decisions"],
            "settings": settings,
            "heldout": {role: data for role, data in gears["datasets"].items() if _held_out(role, data)},
        }


def _held_out(role: str, data: Any) -> bool:
    """A sealed role (the benchmark): never in the session request, only held out from mining."""
    return role == "benchmark" or sealed(data)


class DataGearSessions(GearSessions):
    """The Data Gear backend: DEFT sessions on the workflow runner (see the module docstring)."""

    part = PART
    request_schema = SESSION_JOB_SCHEMA

    def job(self, envelope: Mapping[str, Any]) -> dict[str, Any]:
        job = run_job(envelope)
        methods = job["methods"]
        gap = with_methods(self._site.context.defaults, methods)["methods"]["gap_analysis"]
        astra = self._site.context.vlm_endpoint or gap[Method.ASTRA_ATTRIBUTE]
        job["decision_endpoint"] = {key: astra[key] for key in ("model", "base_url")}
        if gap["default"] == Method.ASTRA_ATTRIBUTE:
            # Pin the worker's route too, including its credential reference, across gateway restarts.
            params = methods.get("gap_analysis", {}).get("params", {})
            methods["gap_analysis"] = {
                "name": Method.ASTRA_ATTRIBUTE.value,
                "params": {**params, **{key: astra[key] for key in ENDPOINT_PARAMS}},
            }
        return job

    def vlm_endpoint(self, job: Mapping[str, Any]) -> Mapping[str, str] | None:
        """The gap analysis' VLM endpoint when it runs Astra with its VLM checks (``verify``), else None:
        the session checks it from inside its containers before staging (``GearSite.check_vlm``)."""
        gap = with_methods(self._site.context.defaults, job.get("methods") or {})["methods"]["gap_analysis"]
        if gap["default"] != Method.ASTRA_ATTRIBUTE:
            return None
        params = gap[Method.ASTRA_ATTRIBUTE.value]
        if params.get("verify") is False or not all(params.get(key) for key in ("model", "base_url")):
            return None
        return {key: str(params.get(key) or "") for key in ENDPOINT_PARAMS}

    def workflow_sources(self, job: Mapping[str, Any]) -> WorkflowSources:
        """A custom workflow (a config in the job) by its sha256, for the run to resolve it."""
        if not isinstance(job["workflow"], Mapping):
            return WorkflowSources()
        workflow = resolve_workflow(job["workflow"], self._site.context.workflows)
        return WorkflowSources(configs={workflow.sha256: dict(job["workflow"])})

    def finished(
        self, record: dict[str, Any], bound: BoundRunner, run: Mapping[str, Any]
    ) -> dict[str, Any]:
        spec, defaults = record["spec"], self._site.context.defaults
        scope = ResultScope(
            spec, bound.binding.profile, resolve_kpi(bound.binding, spec["kpi"]), defaults
        )
        results = bound.runner.result(run["id"])
        summary = run_result(results, bound.runner.runs.get(run["id"]), scope)
        if summary["status"] != JobState.SUCCEEDED.value:
            return {**record, "state": SessionState.FAILED, "error": summary["stop_cause"] or "failed"}
        metrics: dict[str, float] = {}
        for task_metrics in summary["metrics"].values():
            metrics.update(task_metrics)
        best = summary.get("best_checkpoint") or spec["checkpoint"]
        record_run = bound.runner.runs.get(run["id"])
        trained = training_of(results, record_run, best)
        workflow = resolve_workflow(record["job"]["workflow"], self._site.context.workflows)
        mined = _mined(results, record_run, bound) if MINED_SELECTION in workflow.profile().delivers else {}
        result = {
            "status": JobState.SUCCEEDED.value,
            "metrics": metrics,
            "checkpoint": bound.runner.artifacts.path(best).as_uri(),
            "rounds": iteration_records(
                results,
                bound.runner.artifacts.read_json,
                record.get("decisions", []),
                record.get("gpu_by_step"),
                record.get("execution_by_step"),
            ),
            "skipped_datasets": dict(spec.get("skipped_datasets") or {}),
            "report": f"{summary['stop_reason']}: {summary['stop_cause']}",
            "artifacts": {
                **{
                    f"{TRAINING_ARTIFACTS}/{name}": bound.runner.artifacts.path(ref).as_uri()
                    for name, ref in ((trained or {}).get("artifacts") or {}).items()
                },
                **_gap_report(results, record_run, bound),
                **mined,
            },
        }
        DataGearResult.check(result, "Data Gear result")
        return {**record, "state": SessionState.SUCCEEDED, "result": result}

    def spec(
        self,
        job: Mapping[str, Any],
        bound: BoundRunner,
        providers: WorkspaceProviders,
        control: SessionCancel,
    ) -> dict[str, Any]:
        """The revision's run spec: the data staged and checked, the experiment and its methods checked
        (Astra's vocabulary must be in the dataset).
        """
        context = self._site.context
        host = context.host(job["binding"])
        workflow = resolve_workflow(job["workflow"], context.workflows)
        read = {role: data for role, data in job["data"].items() if _staged_role(workflow, role, data)}
        staging, datasets, snapshots, skipped = self.staged(
            {**job, "data": read}, bound, providers, control
        )
        goal = objective(context, {"task": [host.binding.profile], "kpi": job["kpi"]}, [host])
        experiment = {
            "binding": host.id,
            "checkpoint": job["checkpoint"],
            "workflow": job["workflow"],
            "settings": job["settings"],
        }
        inputs = CheckInputs(goal, datasets, snapshots)
        _, workflow, settings = check_experiment(staging, experiment, inputs)
        methods = (
            stage_methods(staging, host, job.get("methods", {}), inputs)
            if workflow.mines()
            else {module: dict(spec) for module, spec in job.get("methods", {}).items()}
        )
        vocab = (job.get("config") or {}).get("gap_options", {}).get("vocab_dir")
        if vocab and not staging.datasets.probe(vocab)["reachable"]:
            fail(
                ErrorCode.DATASET,
                f"The Astra gap analysis reads the dataset's PAS vocabulary at {vocab} (attribute_vocab.json, "
                "accessory_vocab.json), which is not there: prepare it with the dataset",
            )
        if job.get("deployment") and "deployment" in workflow.settings:
            settings = {**settings, "deployment": job["deployment"]}
        return {
            "plan_id": job["plan_id"],
            "revision": job["revision"],
            "decisions": job["decisions"],
            "workflow": workflow.id,
            "workflow_version": workflow.version,
            **({"workflow_ref": workflow.ref()} if isinstance(job["workflow"], Mapping) else {}),
            "settings": settings,
            "methods": methods,
            "binding": host.id,
            "checkpoint": job["checkpoint"],
            "datasets": datasets,
            **({"skipped_datasets": skipped} if skipped else {}),
            "kpi": job["kpi"],
            "gear": Gear.DATA_GEAR.value,
            "budget": job["budget"],
        }


def _staged_role(workflow: Workflow, role: str, data: Any) -> bool:
    """Whether the session stages ``role``: one the workflow reads or accepts, or a sealed role held out
    (no role of the run may share samples with it). A role the workflow never reads is not staged, so it
    is neither snapshot nor checked against the others."""
    return role in {*workflow.dataset_roles, *workflow.optional_roles} or _held_out(role, data)


def _gap_report(results: Mapping[str, Any], run: Mapping[str, Any], bound: BoundRunner) -> dict[str, str]:
    """The last gap analysis's report, saved as a JSON artifact (``GAP_REPORT``), when the run analysed
    failures."""
    report = last_result(results, run, ANALYZER_PREFIX)
    if report is None:
        return {}
    artifacts = bound.runner.artifacts
    detailed = report.get(VERDICTS_DETAILED_KEY)
    made = {GAP_REPORT: artifacts.path(artifacts.put_json({k: v for k, v in report.items() if k != VERDICTS_DETAILED_KEY})).as_uri()}
    if isinstance(detailed, Mapping):
        made[VERDICTS_DETAILED] = artifacts.path(detailed).as_uri()
    return made


def _mined(results: Mapping[str, Any], run: Mapping[str, Any], bound: BoundRunner) -> dict[str, str]:
    """What a mining-only run mined, when its mine step ran: the selection (``MINED_SELECTION``: the mined
    pool sample ids and their count, the pool, the method's provenance, and ``by_kind``: per failure kind
    routed to mining, its failures and their proxy samples the mining started from), saved as a JSON
    artifact, and the mined pool rows (``MINED_SAMPLES``: the selection's training manifest)."""
    selection = last_result(results, run, MINER_PREFIX)
    if selection is None:
        return {}
    artifacts = bound.runner.artifacts
    document = {
        **selection,
        "by_kind": mined_by_kind(
            last_result(results, run, ANALYZER_PREFIX), last_result(results, run, ROUTER_PREFIX)
        ),
    }
    made = {MINED_SELECTION: artifacts.path(artifacts.put_json(document)).as_uri()}
    if isinstance(selection.get("training_manifest"), Mapping):
        made[MINED_SAMPLES] = artifacts.path(selection["training_manifest"]).as_uri()
    return made


def mined_by_kind(
    report: Mapping[str, Any] | None, routing: Mapping[str, Any] | None
) -> list[dict[str, Any]]:
    """Per failure kind the routing sent to mining (``propose``): how many of its failures and how many
    distinct proxy samples the mining started from; empty without both the report and the routing."""
    if not report or not routing:
        return []
    kinds = {failure["id"]: failure["kind"] for failure in report.get("failures", [])}
    counts: dict[str, dict[str, Any]] = {}
    for decision in routing.get("decisions", []):
        kind = kinds.get(decision["failure_id"])
        if decision.get("disposition") != Disposition.PROPOSE or kind is None:
            continue
        entry = counts.setdefault(kind, {"kind": kind, "failures": 0, "query_samples": set()})
        entry["failures"] += 1
        entry["query_samples"].update(decision.get("query_sample_ids", ()))
    return [
        {"kind": kind, "failures": entry["failures"], "query_samples": len(entry["query_samples"])}
        for kind, entry in sorted(counts.items())
    ]


# gap analyses that read the dataset's PAS vocabulary (``options.gap_options.vocab_dir``)
VOCABULARY_METHODS = (Method.ASTRA_ATTRIBUTE, Method.DETERMINISTIC_V2)


def vocab_dir(datasets: Mapping[str, Any]) -> str:
    """The PAS vocabulary a dataset carries: ``vocab/`` beside its proxy role's folder."""
    return str(PurePosixPath(location(datasets[Role.PROXY.value]).removeprefix("file://")).parent / "vocab")


def run_job(envelope: Mapping[str, Any]) -> dict[str, Any]:
    """The run's job from a session envelope: khai.core's ``DataGearRequest`` in the runner's terms
    (the workflow, its settings, the methods, the binding), with
    the envelope's plan, revision, checkpoint, decisions and held-out roles.
    """
    request = DataGearRequest.check(envelope["request"], "Data Gear request")
    data_gear = request["data_gear"]
    workflow = data_gear.get("workflow") or DEFAULT_WORKFLOW
    if resolve_workflow(workflow).mines():
        _check_mining(workflow, data_gear["methods"])
    settings = dict(envelope["settings"])
    if data_gear.get("epochs") is not None:
        settings["epochs"] = data_gear["epochs"]
    return {
        "plan_id": envelope["plan_id"],
        "revision": envelope["revision"],
        "binding": request["teacher"]["model_id"],
        "checkpoint": envelope["checkpoint"],
        "workflow": workflow,
        "settings": settings,
        "methods": dict(data_gear["methods"]),
        "config": dict(data_gear.get("config", {})),
        "data": {**request["datasets"], **envelope["heldout"]},
        "kpi": request["kpi"],
        "decisions": envelope["decisions"],
        "budget": request["budget"],
        "deployment": request.get("deployment"),
        "gpu_type": request.get("gpu_type"),
        "gpu_devices": request.get("gpu_devices"),
    }


def _check_mining(workflow: str | Mapping[str, Any], methods: Mapping[str, Any]) -> None:
    """A mining workflow's methods: a mining method the runner has, and ``deterministic_v2`` mining only
    with the ``deterministic_v2`` gap analysis; ``invalid_settings`` otherwise."""
    name = workflow if isinstance(workflow, str) else workflow["id"]
    mining = methods.get(Module.MINING.value) or {"name": KNN, "params": {}}
    if mining["name"] not in METHODS:
        fail(
            ErrorCode.INVALID_SETTINGS,
            f"The {name} workflow mines with one of {', '.join(METHODS)}, not {mining['name']}",
        )
    gap_analysis = (methods.get(Module.GAP_ANALYSIS.value) or {}).get("name")
    if mining["name"] == DETERMINISTIC_V2 and gap_analysis != DETERMINISTIC_V2:
        fail(
            ErrorCode.INVALID_SETTINGS,
            f"{DETERMINISTIC_V2} mining mines the gaps of the {DETERMINISTIC_V2} gap analysis, "
            f"not of {gap_analysis}",
        )


DATA_GEAR_STEPS: tuple[Step, ...] = (DataGearSession(),)
