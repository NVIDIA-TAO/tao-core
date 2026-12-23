# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A gear session's result (``khai.core.cv.schema.gears.GearResult``) once its run ended, the same
for every gear.

``session_result`` builds it: the header's ``status``, ``gear`` and ``workflow``, the KPI & Config
checker's last verdict of the run, and the parts the workflow's result gives — its declared
``result`` decision (one ``decide`` Job of the run, ``_decided``), else ``run_parts``, the run
result mapped as it is: so a gear that declares only a workflow needs no code here, and a gear
that names a ``result`` decision answers it in its own image. The result is checked
against the header and its ``details`` against the ``result`` schema the gear's ``gear.yaml``
declares (``Offers.gears``); nothing else reads ``details``.

``current_record`` reads a session record written before the request and the result were one
document for every gear.
"""

from collections.abc import Mapping
from typing import Any

from khai.core.cv.container import JobState
from khai.core.cv.schema.gears import GearResult
from khai.core.cv.vocab import ArtifactSchema, ComponentId
from khai.core.cv.workflows.engine import RUN_CODE_STEP
from khai.harness.cv.context import CvContext
from khai.harness.cv.documents import SCHEMA_VERSION
from khai.harness.cv.offers import Offers
from khai.harness.cv.registries.workflows import (
    MINED_SELECTION,
    Workflow,
    resolve_workflow,
    step_gives,
)
from khai.harness.cv.runner.cache import is_reference
from khai.harness.cv.runner.operations import DecisionOperations, OperationScope
from khai.harness.cv.runner.results import (
    ANALYZER_PREFIX,
    MINER_PREFIX,
    ROUTER_PREFIX,
    ResultScope,
    last_result,
    run_result,
    training_of,
)
from khai.harness.cv.runner.steps import BoundRunner, EndedRun, NoResult
from khai.harness.cv.runner.steps.checker import resolve_kpi
from khai.harness.cv.runner.workflows import step_name
from khai.harness.cv.schema import schema_issues

# ``GearResult.artifacts``: ``training/<file>`` for the files of the training that made the checkpoint
TRAINING_ARTIFACTS = "training"
GAP_REPORT = "gap_report"
# a mining-only run's: what it mined (``MINED_SELECTION``) and the mined pool rows (``MINED_SAMPLES``)
MINED_SAMPLES = "mined_samples"
PROVENANCE = "provenance"  # a step result's field naming what it read: its inputs, not what it gave
RESULT_PARTS = frozenset({"metrics", "checkpoint", "model_id", "report", "details"})
RESULT_STEP = "result"  # the name a workflow's result decision Job carries in its run's operations
# The artifact schemas whose content is one JSON document (``ObjectStore.read_json`` reads them):
# a result decision's ``documents`` carries each one the step results reference. Checkpoints,
# datasets, manifests, logs and other files are not documents.
JSON_DOCUMENTS = frozenset(
    {
        ArtifactSchema.JSON,
        ArtifactSchema.PREDICTIONS,
        ArtifactSchema.REQUEST,
        ArtifactSchema.RESULT,
        ArtifactSchema.DELIVERY,
        ArtifactSchema.ENVIRONMENT,
        ArtifactSchema.EXPORT_METADATA,
        ArtifactSchema.ENGINE_METADATA,
        ArtifactSchema.MINING_SCORES,
    }
)


def session_result(
    ended: EndedRun, bound: BoundRunner, context: CvContext, offers: Offers
) -> dict[str, Any]:
    """The result of the session whose run ended; ``NoResult`` when the run gives none,
    ``ValueError`` for a result that is not a ``GearResult``, a result decision that breaks its
    contract or ``details`` the gear's ``result`` schema refuses.
    """
    record, job = ended.record, ended.record["job"]
    spec = record["spec"]
    workflow = resolve_workflow(
        job["workflow"], context.workflows, given=job.get("inputs") or {}
    )
    component = workflow.result
    if component is not None:
        parts = _decided(ended, bound, context, workflow, component)
    else:
        parts = ended.default()
    result = {
        "schema_version": SCHEMA_VERSION,
        "status": JobState.SUCCEEDED.value,
        "gear": job["gear"],
        "workflow": spec["workflow"],
        **_verdict(ended),
        "details": {},
        **parts,
        # the ``if_present`` roles staging left out (their location was not there)
        **({"skipped_datasets": dict(spec["skipped_datasets"])}
           if spec.get("skipped_datasets") else {}),
    }
    GearResult.check(result, f"{job['gear']} session result")
    _check_details(result, offers)
    return result


def run_parts(ended: EndedRun, bound: BoundRunner, context: CvContext) -> dict[str, Any]:
    """What every workflow's run gives, from its run result (``runner.results.run_result``): every
    task's metrics in one flat dict, the file URI of the best checkpoint (the starting one when the
    run kept none), ``<stop reason>: <stop cause>`` as the report, the references the workflow's
    ``final`` steps gave by slot name with the kept trial's ``hyperparameters`` of a search (one
    JSON document), and empty ``details``. ``NoResult`` with the stop cause when the run did not
    succeed.
    """
    summary, parts = _run_parts(ended, bound, context)
    if summary["status"] != JobState.SUCCEEDED.value:
        raise NoResult(summary["stop_cause"] or "failed")
    return parts


def _run_parts(
    ended: EndedRun, bound: BoundRunner, context: CvContext
) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(summary, parts)``: the run result summary and the default parts of ``run_parts``, built
    for a run of any terminal state (a result decision reads them when the run did not succeed).
    """
    record, runner, step_results = ended.record, bound.runner, ended.results
    spec = record["spec"]
    kpi = resolve_kpi(bound.binding, spec.get("kpi")) if bound.binding is not None else None
    scope = ResultScope(
        spec, bound.binding.profile if bound.binding is not None else spec.get("task"),
        kpi, context.defaults,
    )
    summary = run_result(step_results, runner.runs.get(ended.run["id"]), scope)
    metrics: dict[str, float] = {}
    for task_metrics in summary["metrics"].values():
        metrics.update(task_metrics)
    best = summary.get("best_checkpoint") or spec.get("checkpoint")
    record_run = runner.runs.get(ended.run["id"])
    trained = training_of(step_results, record_run, best)
    workflow = resolve_workflow(
        record["job"]["workflow"], context.workflows, given=record["job"].get("inputs") or {}
    )
    artifacts = _final_artifacts(workflow, step_results)
    artifacts.update(
        {
            **{
                f"{TRAINING_ARTIFACTS}/{name}": [ref]
                for name, ref in ((trained or {}).get("artifacts") or {}).items()
            },
            **_gap_report(step_results, record_run, bound),
            **(
                _mined(step_results, record_run, bound)
                if MINED_SELECTION in workflow.profile().delivers
                else {}
            ),
        }
    )
    if summary.get("hyperparameters"):  # a search: the kept trial's, as one JSON document
        kept = runner.artifacts.put_json(summary["hyperparameters"])
        artifacts["hyperparameters"] = [kept]  # the search's own slot name (a gear's, not the engine's)
    parts = {
        "metrics": metrics,
        **({"checkpoint": runner.artifacts.path(best).as_uri()} if best is not None else {}),
        "report": f"{summary['stop_reason']}: {summary['stop_cause']}",
        "artifacts": artifacts,
        "details": {},
    }
    return summary, parts


# --- a workflow's ``result`` decision: one decide Job of the ended run ----------------------------


def _decided(
    ended: EndedRun,
    bound: BoundRunner,
    context: CvContext,
    workflow: Workflow,
    component: str,
) -> dict[str, Any]:
    """The result parts of the workflow's ``result`` decision ``component``: one ``decide`` Job of
    the run (``ask: false`` — a result decision never asks), keyed by the run so a repeated
    ``finished`` re-attaches it. ``NoResult`` on the decision's ``no_result``; ``ValueError`` for a
    ``pending``, a document that is not ``{schema_version, result | no_result}`` or a ``result``
    part outside ``RESULT_PARTS``.
    """
    summary, base = _run_parts(ended, bound, context)
    request = {
        "component": component,
        "input": _result_input(ended, bound, context, workflow, summary, base),
        "ask": False,
    }
    run_context = ended.run.get("graph", {}).get("context")
    if run_context is not None:
        request["context"] = {"sha256": run_context["sha256"]}
    answer = _ask_result(ended, request, run_context)
    if "pending" in answer:
        raise ValueError(
            f"Result decision {component} returned a pending question; a result decision never asks"
        )
    decision = answer["decision"]
    if (
        not isinstance(decision, Mapping)
        or decision.get("schema_version") != SCHEMA_VERSION
        or not ({"result", "no_result"} & set(decision))
    ):
        raise ValueError(
            f"Result decision {component} returned no result document"
            f" (expected {{schema_version, result}} or {{schema_version, no_result}})"
        )
    if "no_result" in decision:
        raise NoResult(str(decision["no_result"]))
    given = decision["result"]
    if not isinstance(given, Mapping):
        raise ValueError(f"Result decision {component} returned a result that is not a mapping")
    unknown = set(given) - RESULT_PARTS
    if unknown:
        raise ValueError(
            f"Result decision {component} gave unknown result part(s) {sorted(unknown)};"
            f" it gives only {sorted(RESULT_PARTS)}"
        )
    parts = dict(base)
    for key, value in given.items():
        if key == "checkpoint" and is_reference(value):
            value = ended.runner.artifacts.path(value).as_uri()
        parts[key] = value
    return parts


def _result_input(
    ended: EndedRun,
    bound: BoundRunner,
    context: CvContext,
    workflow: Workflow,
    summary: Mapping[str, Any],
    base: Mapping[str, Any],
) -> dict[str, Any]:
    """The ``input`` of a workflow's ``result`` decide request: the stage, the resolved workflow
    settings, the task's KPI (``kpi``), the default result parts of the run (``run``), every
    step's result document (``results``), the steps in run order with their stored result
    reference, the decisions the session answered, the run's GPU-seconds by step
    (``gpu_by_step``), the time each counts against the plan's execution budget
    (``execution_by_step``) and the JSON documents those results reference (``documents``, by sha256).
    """
    record, run = ended.record, ended.run
    return {
        "schema_version": SCHEMA_VERSION,
        "gear": record["job"]["gear"],
        "workflow": record["spec"]["workflow"],
        "settings": record["spec"].get("settings") or {},
        "kpi": record["spec"].get("kpi") or {},
        "run": {
            "status": summary["status"],
            "stop_reason": summary["stop_reason"],
            "stop_cause": summary["stop_cause"],
            **{key: base[key] for key in ("metrics", "checkpoint", "report", "artifacts")},
        },
        "results": dict(ended.results),
        "steps": _run_steps(run, workflow),
        "decisions": list(record.get("decisions", [])),
        "gpu_by_step": record.get("gpu_by_step"),
        "execution_by_step": record.get("execution_by_step"),
        "documents": _documents(ended),
    }


def _run_steps(run: Mapping[str, Any], workflow: Workflow) -> list[dict[str, Any]]:
    """The run's steps in run order: ``{"id", "step", "state", "result"}`` — ``step`` the step
    type the workflow names for the id (``None`` for a step the workflow does not name),
    ``state`` the step's status in the run record, ``result`` its stored result's artifact
    reference (None before it completes).
    """
    types = {step_name(step): step["step"] for step in workflow.steps()}
    listed = []
    for step in run["graph"]["steps"]:
        step_id = step["id"]
        name = step_id.split("_", 1)[1] if step_id.startswith("i") and "_" in step_id else step_id
        listed.append(
            {
                "id": step_id,
                "step": types.get(step_id, types.get(name)),
                "state": run["steps"][step_id]["status"],
                "result": run["steps"][step_id].get("result"),
            }
        )
    return listed


def _documents(ended: EndedRun) -> dict[str, Any]:
    """``{sha256: document}`` of every JSON artifact the step results reference that the run's
    artifact store holds (``JSON_DOCUMENTS`` schemas only). One the store cannot read as JSON
    reads as absent.
    """
    artifacts = ended.runner.artifacts
    documents = {}
    for reference in references(ended.results):
        if reference.get("schema") not in JSON_DOCUMENTS or not artifacts.has(reference["sha256"]):
            continue
        try:
            documents[reference["sha256"]] = artifacts.read_json(reference)
        except (OSError, ValueError):
            continue
    return documents


def _ask_result(ended: EndedRun, request: Mapping[str, Any], run_context: Any = None) -> dict[str, Any]:
    """Run the result decision's ``decide`` Job and return its ``DecideResult`` document. The Job
    is scoped by the run (``<stage>.decide.result``), so asking again for the same ended run
    re-attaches it instead of submitting a second one. ``run_context`` is the graph's run-context
    reference, staged into the Job's inputs when present.
    """
    operations = ended.runner.operations
    scope = OperationScope(
        operations.plan_id, operations.revision, ended.run["id"], operations.stage
    )
    inputs = (run_context,) if run_context is not None else ()
    return DecisionOperations(operations.client, scope).decide(request, RESULT_STEP, inputs)


def _verdict(ended: EndedRun) -> dict[str, Any]:
    """``{"verdict": ...}``: the result of the run's last KPI & Config checker step, as it is;
    nothing for a run no checker judged.
    """
    step_results = ended.results
    given = [
        step_results[step["id"]]
        for step in ended.run["graph"]["steps"]
        if step.get("component") == ComponentId.KPI_CHECKER.value
        and isinstance(step_results.get(step["id"]), Mapping)
    ]
    return {"verdict": dict(given[-1])} if given else {}


def _check_details(result: Mapping[str, Any], offers: Offers) -> None:
    """The result's ``details`` satisfy the ``result`` schema its gear declares; a gear that
    declares none leaves them unchecked.
    """
    schema = offers.gears().get(result["gear"], {}).get("result")
    issues = schema_issues(schema, result["details"]) if schema is not None else []
    if issues:
        raise ValueError(f"Invalid {result['gear']} session result: details: {issues[0]}")


def _gap_report(
    step_results: Mapping[str, Any], run: Mapping[str, Any], bound: BoundRunner
) -> dict[str, list[Any]]:
    """The last gap analysis's report, saved as a JSON artifact (``GAP_REPORT``), when the run analysed
    failures."""
    report = last_result(step_results, run, ANALYZER_PREFIX)
    if report is None:
        return {}
    return {GAP_REPORT: [bound.runner.artifacts.put_json(report)]}


def _mined(
    step_results: Mapping[str, Any], run: Mapping[str, Any], bound: BoundRunner
) -> dict[str, list[Any]]:
    """What a mining-only run mined, when its mine step ran: the selection (``MINED_SELECTION``: the mined
    pool sample ids and their count, the pool, the method's provenance, and ``by_kind``: per failure kind
    routed to mining, its failures and their proxy samples the mining started from), saved as a JSON
    artifact, and the mined pool rows (``MINED_SAMPLES``: the selection's training manifest)."""
    selection = last_result(step_results, run, MINER_PREFIX)
    if selection is None:
        return {}
    artifacts = bound.runner.artifacts
    document = {
        **selection,
        "by_kind": mined_by_kind(
            last_result(step_results, run, ANALYZER_PREFIX),
            last_result(step_results, run, ROUTER_PREFIX),
        ),
    }
    made = {MINED_SELECTION: [artifacts.put_json(document)]}
    if isinstance(selection.get("training_manifest"), Mapping):
        made[MINED_SAMPLES] = [selection["training_manifest"]]
    return made


def mined_by_kind(
    report: Mapping[str, Any] | None, routing: Mapping[str, Any] | None
) -> list[dict[str, Any]]:
    """Per failure kind the routing sent to mining (``disposition`` ``"propose"``, the routing
    contract's): how many of its failures and how many distinct proxy samples the mining started
    from; empty without both the report and the routing."""
    if not report or not routing:
        return []
    kinds = {failure["id"]: failure["kind"] for failure in report.get("failures", [])}
    counts: dict[str, dict[str, Any]] = {}
    for decision in routing.get("decisions", []):
        kind = kinds.get(decision["failure_id"])
        if decision.get("disposition") != "propose" or kind is None:
            continue
        entry = counts.setdefault(kind, {"kind": kind, "failures": 0, "query_samples": set()})
        entry["failures"] += 1
        entry["query_samples"].update(decision.get("query_sample_ids", ()))
    return [
        {"kind": kind, "failures": entry["failures"], "query_samples": len(entry["query_samples"])}
        for kind, entry in sorted(counts.items())
    ]


def _final_artifacts(workflow: Workflow, step_results: Mapping[str, Any]) -> dict[str, list[Any]]:
    """What the workflow's ``final`` steps gave, by slot name: the artifact references in the result
    of the step that gave the slot (the last one, when two give it). A step that did not run, or
    whose result holds no reference, gives nothing.
    """
    given: dict[str, list[Any]] = {}
    for step in workflow.final:
        result = step_results.get(step_name(step))
        if not isinstance(result, Mapping):
            continue
        if step.get("step") == RUN_CODE_STEP:
            given.update(_code_artifacts(result))
            continue
        found = references({key: value for key, value in result.items() if key != PROVENANCE})
        if found:
            given.update({slot: found for slot in step_gives(step)})
    return given


def _code_artifacts(result: Mapping[str, Any]) -> dict[str, list[Any]]:
    """A ``run_code`` result's trusted slots: its ``workspace`` files manifest gives
    ``code_workspace``, its published ``files`` and that manifest give ``code_result`` — a
    reference the bundle's summary forged never reaches a slot."""
    workspace = result.get("workspace")
    manifest = [workspace] if is_reference(workspace) else []
    given = {}
    files = references(result.get("files")) + manifest
    if files:
        given["code_result"] = files
    if manifest:
        given["code_workspace"] = manifest
    return given


def references(value: Any) -> list[Any]:
    """Every artifact reference in ``value``, in order, each once."""
    if is_reference(value):
        return [value]
    children = value.values() if isinstance(value, Mapping) else value if isinstance(value, list) else ()
    found: dict[str, Any] = {}
    for child in children:
        for reference in references(child):
            found.setdefault(reference["sha256"], reference)
    return list(found.values())


# --- records written before one request and one result served every gear

OLD_DATA, OLD_CHECKPOINT = "data", "teacher"  # a run job's datasets, and a URI it started from
OLD_ROUNDS, OLD_MODEL = "rounds", "student"  # a result's history, and the model it delivered


def current_record(record: Mapping[str, Any], gear: str) -> dict[str, Any]:
    """``record`` as the session reads it. A record written before the request was one envelope
    keeps its run job under other keys (``_current_job``) and its result's gear-specific parts at
    the top level (``_current_result``); ``gear``: the gear whose sessions folder holds it.
    """
    current = {**record, "job": _current_job(record["job"], gear)}
    if "result" in current:
        current["result"] = _current_result(current["result"], current)
    return current


def _current_job(job: Mapping[str, Any], gear: str) -> dict[str, Any]:
    """An old run job (it names its datasets ``data``, sealed roles among them) with the
    envelope's keys: ``datasets`` (every role: the session stages both groups alike), an empty
    ``heldout``, the folder's ``gear``, and ``checkpoint`` for the URI one gear named ``teacher``.
    """
    if OLD_DATA not in job:
        return dict(job)
    current = {"gear": gear, "heldout": {}, **job, "datasets": job[OLD_DATA]}
    del current[OLD_DATA]
    if OLD_CHECKPOINT in current:
        current["checkpoint"] = current.pop(OLD_CHECKPOINT)
    return current


def _current_result(result: Mapping[str, Any], record: Mapping[str, Any]) -> dict[str, Any]:
    """An old result (no ``schema_version``) under the header: its ``rounds`` as
    ``details.rounds``, its ``student.model_id`` as ``model_id``, the ``gear`` and ``workflow`` of
    the session's run spec; a field it left null is left out.
    """
    if "schema_version" in result:
        return dict(result)
    spec = record["spec"]
    current = {"schema_version": SCHEMA_VERSION, "gear": spec["gear"], "workflow": spec["workflow"], **result}
    if OLD_ROUNDS in current:
        current["details"] = {OLD_ROUNDS: current.pop(OLD_ROUNDS)}
    delivered = current.pop(OLD_MODEL, None)
    if delivered:
        current["model_id"] = delivered["model_id"]
    return {key: value for key, value in current.items() if value is not None}
