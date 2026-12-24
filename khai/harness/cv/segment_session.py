# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Segment sessions: a plan's workflow segments (``cv/segments.py``), each run on the worker as one session.

The plan supervisor writes one segment at a time; the CV service submits each as a session of
``SegmentSessions`` (job id ``segment_job_id``). The session is a gear session (``gear_session.py``): its
driver checks the worker, opens the plan's containers, checks Astra's VLM endpoint when the plan's gap
analysis uses it, and prepares the model files, each time it starts or resumes. Its own parts:

- ``spec``: the plan's data staged and checked once (the first segment stages every role and checks them
  disjoint; the later ones read what it saved), the earlier segments' results read from their runs
  (``after``, in order), and the segment compiled against them and the plan's ``Envelope``. A segment
  the engine refuses fails its session with every reason (``segment_refused``).
- ``run_id``: one runner run per segment, keyed ``<plan>.r<revision>.<segment>``, so a resumed session
  continues it.
- ``finished``: the supervisor's wake message (``segments.summary``), the session's ``result`` when every
  step ran, else its ``error``. ``digest`` writes that message for any ended segment, also one a failed
  step's error, the worker or a refusal ended before ``finished`` ran.

A segment that ends keeps the plan's containers open for the next one: only a failed or cancelled one stops
them. ``close`` closes them when the plan ends, on every worker its segments ran on: each segment chooses its
worker when it starts, and the GPU-hours the attempt's segments used on another one count too
(``_used_elsewhere``).
"""

import glob
import json
import logging
import os
import re
import shutil
from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlparse

from khai.core.cv.container import (
    JOB_FILE,
    LOG_FILE,
    MANIFEST_FILE,
    OUTPUTS_DIR,
    PROGRESS_FILE,
    RESULT_FILE,
    JobState,
)
from khai.core.cv.defaults import method_params, with_methods
from khai.core.cv.runs import RUN_FILE, RUNS_DIR
from khai.core.cv.schema.common import Ref
from khai.core.cv.schema.packs import CheckpointSource
from khai.core.cv.schema.request import GpuCount, GpuDevices, GpuType
from khai.core.cv.validation import atomic_json, json_schema
from khai.core.cv.vocab import ErrorCode, Method, Module, Operation, Role, RunState
from khai.core.errors import NotFoundError
from khai.harness.cv.errors import fail
from khai.harness.cv.gear_session import (
    BUDGET_GPUS,
    GearSessions,
    SessionCancel,
    SessionState,
    _worker_of,
    astra_endpoint,
    pin_sdg,
    pin_vlm,
    routes,
)
from khai.harness.cv.recipes import location
from khai.harness.cv.registries.workflows import resolve_workflow
from khai.harness.cv.runner.cache import CONTAINERS, is_reference
from khai.harness.cv.runner.engine import RunLimits
from khai.harness.cv.runner.gears import BoundRunner
from khai.harness.cv.runner.gears.common.decisions.checker import resolve_kpi
from khai.harness.cv.runner.mining import mining_configuration
from khai.harness.cv.runner.report import iteration_records
from khai.harness.cv.runner.staging import CheckInputs, StagingContext, check_plan, objective
from khai.harness.cv.runner.workspace import WorkspaceProviders
from khai.harness.cv.schema import TEXT_SCHEMA
from khai.harness.cv.segments import (
    Done,
    Envelope,
    SegmentError,
    best,
    check,
    compile_segment,
    last_trained,
    round_results,
    summary,
)
from khai.harness.logs import log_event

PART = "Segments"
SEGMENT_REFUSED = "segment_refused"
# What a plan made besides its checkpoint, by name (``DataGearResult.artifacts``, ``SegmentSessions.made``):
# ``training/<file>`` for the files of the training that made the checkpoint, the last gap report and the
# root-cause ledger that gap analysis wrote.
TRAINING_ARTIFACTS = "training"
GAP_REPORT = "gap_report"
ROOT_CAUSE_LEDGER = "root_cause_ledger"
STAGED_DIR = "staged"  # <sessions>/staged/<plan>.<revision>.json: the plan's staged data
# The files of a Job's folder that outlive its plan whatever their size: its request and what a diagnosis
# reads (``GearSessions._job_evidence``).
KEPT_JOB_FILES = frozenset(
    (JOB_FILE, f"{OUTPUTS_DIR}/{RESULT_FILE}", f"{OUTPUTS_DIR}/{LOG_FILE}", PROGRESS_FILE)
)
RECEIPT_FILE = "receipt.json"  # a run step's receipt in its workspace: its request digest and result
SHA256 = re.compile(r"^[0-9a-f]{64}$")
_LOGGER = logging.getLogger(__name__)
_OBJECT = {"type": "object"}
_NAMES = {"type": "array", "items": TEXT_SCHEMA}
SEGMENT_JOB_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "plan_id",
        "revision",
        "segment",
        "after",
        "binding",
        "checkpoint",
        "config",
        "data",
        "kpi",
        "methods",
        "budget",
        "ops",
        "rounds",
    ],
    "properties": {
        "plan_id": TEXT_SCHEMA,
        "revision": {"type": "integer", "minimum": 1},
        "segment": _OBJECT,  # checked when it compiles
        "after": _NAMES,  # the plan's earlier segments, in the order they ran
        "binding": TEXT_SCHEMA,
        "checkpoint": {"oneOf": [json_schema(Ref), json_schema(CheckpointSource)]},
        "config": _OBJECT,  # over the binding's configuration
        "data": _OBJECT,  # every data role of the plan, the sealed benchmark included
        "kpi": _OBJECT,
        "methods": _OBJECT,  # the plan's methods ({module: {name, params}}); a step's method is over them
        "budget": _OBJECT,
        "ops": _NAMES,  # the op and builtin kinds the plan allows
        "rounds": {"type": "integer", "minimum": 0},
        "gpu_type": json_schema(GpuType),
        "gpu_devices": json_schema(GpuDevices),
        "gpu_count": json_schema(GpuCount),
        # the GPU-hours count each GPU the plan's containers get (GPUs x hours); wall time when left out
        "budget_counts_gpus": {"type": "boolean"},
        # the plan's workflow (a predefined id or a composed config), which the run spec pins (US-090)
        "workflow": {"oneOf": [TEXT_SCHEMA, _OBJECT]},
    },
}


# The gap analysis methods that read the dataset's PAS vocabulary (``vocab_dir``).
VOCABULARY_METHODS = (Method.ASTRA_ATTRIBUTE, Method.DETERMINISTIC_V2)


def plan_methods(
    gears: Mapping[str, Any], binding: Any, mining_method: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The methods a plan's runs use and the teacher's configuration, from the plan's ``gears``:

    - methods (``{module: {name, params}}``): ``mining_method``, then the teacher's catalog methods
      (``binding``'s manifest), then the plan's own, each valid over khai.core's params contract and with
      only the params it gives (the run completes them over the site's CV defaults, ``with_methods``: e.g.
      the gateway's VLM for Astra);
    - the configuration (the Data Gear's ``config``), which points a gap analysis that reads the dataset's
      PAS vocabulary at it (``gap_options.vocab_dir``); a synthetic method that writes PAS rows gets the
      same folder (``vocab_dir``).
    """
    config = dict(gears["data_gear"].get("config") or {})
    own = binding.binding.spec.manifest.get("methods") or {}
    chosen = {
        Module.MINING.value: {"name": mining_method},
        **{module: {"name": name} for module, name in own.items()},
        **(gears.get("methods") or {}),
    }
    if chosen.get(Module.GAP_ANALYSIS.value, {}).get("name") in VOCABULARY_METHODS:
        vocab = {"vocab_dir": vocab_dir(gears["datasets"])}
        config = {**config, "gap_options": {**vocab, **config.get("gap_options", {})}}
    synthetic = chosen.get(Module.SYNTHETIC.value)
    if synthetic is not None and synthetic["name"] == Method.ZIMAGE_T2I_V2:
        params = {"vocab_dir": vocab_dir(gears["datasets"]), **(synthetic.get("params") or {})}
        chosen[Module.SYNTHETIC.value] = {**synthetic, "params": params}
    for module, spec in chosen.items():
        method_params(module, spec["name"], spec.get("params"))
    methods = {
        module: {"name": spec["name"], "params": dict(spec.get("params") or {})}
        for module, spec in chosen.items()
    }
    return methods, config


def vocab_dir(datasets: Mapping[str, Any]) -> str:
    """The PAS vocabulary a dataset carries: ``vocab/`` beside its proxy role's folder."""
    return str(PurePosixPath(location(datasets[Role.PROXY.value]).removeprefix("file://")).parent / "vocab")


def segment_job_id(plan_id: str, revision: int, segment: str) -> str:
    """The session id of a plan revision's segment."""
    return f"{plan_id}.{revision}.{segment}"


class SegmentSessions(GearSessions):
    """The plan's segments on the workflow runner (see the module docstring)."""

    part = PART
    request_schema = SEGMENT_JOB_SCHEMA

    def job(self, request: Mapping[str, Any]) -> dict[str, Any]:
        job = {**request, "methods": {module: dict(spec) for module, spec in request["methods"].items()}}
        pin_vlm(self._site.context, job["methods"])
        pin_sdg(self._site.context, job["methods"])
        return job

    def vlm_endpoint(self, job: Mapping[str, Any]) -> Mapping[str, str] | None:
        return astra_endpoint(self._site.context.defaults, job["methods"])

    def spec(
        self,
        job: Mapping[str, Any],
        bound: BoundRunner,
        providers: WorkspaceProviders,
        control: SessionCancel,
    ) -> dict[str, Any]:
        """The segment compiled: the plan's staged data, the earlier segments' results, the plan's bounds."""
        envelope = self._envelope(job, bound, self._staged_data(job, bound, providers, control))
        history = [self._done(job, name, bound) for name in job["after"]]
        try:
            compiled = compile_segment(job["segment"], envelope, history)
        except SegmentError as error:
            fail(SEGMENT_REFUSED, f"Segment refused: {error}", details={"problems": error.problems})
        methods = {module: dict(spec) for module, spec in job["methods"].items()}
        for module, choice in compiled.methods.items():
            same = methods.get(module, {}).get("name") == choice["name"]
            earlier = (methods[module].get("params") or {}) if same else {}
            methods[module] = {"name": choice["name"], "params": {**earlier, **choice["params"]}}
        pin_vlm(self._site.context, methods)
        pin_sdg(self._site.context, methods)
        name = job["segment"]["segment"]
        return {
            "plan_id": job["plan_id"],
            "revision": job["revision"],
            "segment": name,
            "key": f"{job['plan_id']}.r{job['revision']}.{name}",
            **self._workflow_pin(job),
            "graph": compiled.graph,
            "methods": methods,
        }

    def _workflow_pin(self, job: Mapping[str, Any]) -> dict[str, Any]:
        """The plan's workflow the run spec pins (US-090 AC4), as the Data Gear's does: its id and exact
        version and, for a composed one, its ``workflow_ref`` (with the config's sha256); nothing for a
        request written before segments named it."""
        if not job.get("workflow"):
            return {}
        workflow = resolve_workflow(job["workflow"], self._site.context.workflows)
        return {
            "workflow": workflow.id,
            "workflow_version": workflow.version,
            **({"workflow_ref": workflow.ref()} if isinstance(job["workflow"], Mapping) else {}),
        }

    def problems(self, request: Mapping[str, Any]) -> list[str]:
        """Every problem with the request's segment as it would compile now (``segments.check``), without
        running anything: before the plan's first segment staged its data, its roles stand for their
        staged references."""
        job = self.job(request)
        bound, _ = self._runner(job)
        path = self._sessions / STAGED_DIR / f"{job['plan_id']}.{job['revision']}.json"
        staged = json.loads(path.read_text())["datasets"] if path.is_file() else None
        roles = staged if staged is not None else {role: {} for role in job["data"]}
        history = [self._done(job, name, bound) for name in job["after"]]
        return check(job["segment"], self._envelope(job, bound, roles), history)

    def step_result(self, job_id: str, step: str) -> Any:
        """The result of a completed step of the segment ``job_id``; ``not_found`` otherwise."""
        record, run = self._load(job_id), None
        if record is not None:
            run = self._run_of(record)
        runner = None if run is None else self._runner(record["job"], record["spec"])[0].runner
        results = {} if runner is None else runner.result(run["id"])
        if step not in results:
            raise NotFoundError("no_result", f"Step {step} of {job_id} has no result", {"step": step})
        return results[step]

    def step_logs(self, job_id: str, step: str) -> list[dict[str, Any]]:
        """The step's latest Jobs as this host keeps them (``GearSessions._step_jobs``: each one's folder,
        result error, the end of its operation log, its last progress line and the compute journal's
        record); empty for a host step or one that submitted no Job."""
        record = self._load(job_id)
        run = None if record is None else self._run_of(record)
        return [] if run is None else self._step_jobs(run["id"], step, {})

    def run_key(self, spec: Mapping[str, Any]) -> str:
        return spec["key"]

    def run_id(self, job: Mapping[str, Any], bound: BoundRunner, spec: Mapping[str, Any]) -> str:
        return bound.runner.create(spec["graph"], RunLimits(), idempotency_key=spec["key"])

    def finished(self, record: dict[str, Any], bound: BoundRunner, run: Mapping[str, Any]) -> dict[str, Any]:
        text = summary(record["job"]["segment"], run, bound.runner.result(run["id"]))
        if run["status"] in (RunState.SUCCEEDED, RunState.STOPPED):
            result = {"status": JobState.SUCCEEDED.value, "summary": text}
            return {**record, "state": SessionState.SUCCEEDED, "result": result}
        return {**record, "state": SessionState.FAILED, "error": text}

    def digest(self, job_id: str) -> str | None:
        """The supervisor's wake message for an ended segment: ``segments.summary`` of its run, or why it
        ended before its run started; None for an unknown segment or one still running."""
        record = self._load(job_id)
        if record is None or record["state"] not in (
            SessionState.SUCCEEDED,
            SessionState.FAILED,
            SessionState.CANCELLED,
        ):
            return None
        segment = record["job"]["segment"]
        run = self._run_of(record)
        if run is None:
            ended = "segment_cancelled" if record["state"] == SessionState.CANCELLED else "segment_failed"
            reason = ": ".join(str(part) for part in (record.get("error_code"), record.get("error")) if part)
            return f"{ended} {segment.get('segment')} · no step ran · {reason or 'it ended before its run'}"
        runner = self._runner(record["job"], record["spec"])[0].runner
        return summary(segment, run, runner.result(run["id"]))

    def kept(self, job_id: str, trained: bool = False) -> dict[str, Any] | None:
        """The plan's kept checkpoint once the segment ``job_id`` ended (``segments.best`` over it and the
        segments before it): ``{checkpoint, evaluation, step}``; None before a baseline evaluation. With
        ``trained`` (a plan that judges nothing keeps what it trained), the last trained checkpoint once a
        train step ran (``segments.last_trained``). The checkpoint is this host's copy (its URI the runner
        cache's file, not the worker's): the start checkpoint as the plan's first segment prepared it, a
        trained one by its digest."""
        record = self._load(job_id)
        if record is None:
            return None
        job = record["job"]
        bound, _ = self._runner(job)
        history = [self._done(job, name, bound) for name in (*job["after"], job["segment"]["segment"])]
        kept = (trained and last_trained(history)) or best(self._envelope(job, bound, {}), history)
        if kept is None:
            return None
        checkpoint = kept["checkpoint"]
        if not is_reference(checkpoint):  # the start checkpoint as the request names it
            checkpoint = (record.get("prepared") or {}).get("checkpoint") or checkpoint
        if is_reference(checkpoint):
            checkpoint = bound.runner.artifacts.held(checkpoint["sha256"], checkpoint["schema"]) or checkpoint
        return {**kept, "checkpoint": checkpoint}

    def made(self, job_id: str, kept: Mapping[str, Any] | None) -> dict[str, str]:
        """What the plan made besides its ``kept`` checkpoint (``kept``) once the segment ``job_id`` ended,
        by URI on this host, as the Data Gear delivered it: the files of the training that made it
        (``training/<name>``), the last gap analysis (``gap_report``: its result written into this
        segment's run workspace, which ``clean`` removes) and the root-cause ledger it wrote
        (``root_cause_ledger``: the runner's cached copy of its ``provenance.ledger``, when it wrote one);
        empty for a segment that ran no step."""
        record = self._load(job_id)
        run = None if record is None else self._run_of(record)
        if run is None:
            return {}
        job = record["job"]
        bound, providers = self._runner(job)
        history = [self._done(job, name, bound) for name in (*job["after"], job["segment"]["segment"])]
        kept_sha = ((kept or {}).get("checkpoint") or {}).get("sha256")
        made: dict[str, str] = {}
        report = None
        for done in history:
            for step in done.segment["steps"]:
                result = done.results.get(step["id"])
                if not isinstance(result, Mapping):
                    continue
                if step.get("op") == "analyze":
                    report = result
                elif step.get("op") == "train" and (result.get("checkpoint") or {}).get("sha256") == kept_sha:
                    for name, ref in (result.get("artifacts") or {}).items():
                        local = bound.runner.artifacts.held(ref["sha256"], ref["schema"])
                        if local is not None:
                            made[f"{TRAINING_ARTIFACTS}/{name}"] = local["uri"]
        if report is not None:
            path = providers.work / run["id"] / f"{GAP_REPORT}.json"
            atomic_json(path, report)
            made[GAP_REPORT] = path.as_uri()
            ledger = (report.get("provenance") or {}).get("ledger")
            if is_reference(ledger):
                local = bound.runner.artifacts.held(ledger["sha256"], ledger["schema"])
                if local is not None:
                    made[ROOT_CAUSE_LEDGER] = local["uri"]
        return made

    def rounds(self, job_id: str) -> list[dict[str, Any]]:
        """The plan's rounds once the segment ``job_id`` ended, as the run record reads them
        (``runner.report.iteration_records`` over ``segments.round_results``): each segment that trained,
        its cost its session's GPU and execution seconds by step and the GPUs its budget counted on its
        worker (``cost.gpus``, as the Data Gear's rounds have; none when it counted wall time), and how long
        its last generate step took (the wall seconds its run's step state keeps); empty for an unknown
        segment."""
        record = self._load(job_id)
        if record is None:
            return []
        job = record["job"]
        bound, _ = self._runner(job)
        history = [self._done(job, name, bound) for name in (*job["after"], job["segment"]["segment"])]
        results, names = round_results(self._envelope(job, bound, {}), history)
        steps = {done.segment["segment"]: done.segment["steps"] for done in history}
        usage: dict[str, float] = {}
        execution: dict[str, float | None] = {}
        generation: dict[str, float] = {}
        gpus: dict[int, int | None] = {}
        for number, name in enumerate(names, start=1):
            ran = self._load(segment_job_id(job["plan_id"], job["revision"], name)) or {}
            gpus[number] = (ran.get("job") or {}).get(BUDGET_GPUS)
            usage.update({f"i{number}_{step}": s for step, s in (ran.get("gpu_by_step") or {}).items()})
            execution.update(
                {f"i{number}_{step}": s for step, s in (ran.get("execution_by_step") or {}).items()}
            )
            made = [step["id"] for step in steps[name] if step.get("op") == Operation.GENERATE.value]
            state = ((self._run_of(ran) or {}).get("steps") or {}).get(made[-1]) if made else None
            if state and state.get("duration_seconds") is not None:
                generation[f"i{number}_generate"] = state["duration_seconds"]
        read = bound.runner.artifacts.read_json
        return [
            {**entry, "cost": {**entry["cost"], "gpus": gpus[entry["iteration"]]}}
            if "cost" in entry and gpus.get(entry["iteration"])
            else entry
            for entry in iteration_records(results, read, (), usage, execution, generation)
        ]

    def close(self, job_ids: Sequence[str]) -> None:
        """Close the plan's containers once it ends, on every worker its segments (``job_ids``, in the order
        they ran) ran on, the last one's first. An earlier worker that is not connected is passed by: a call
        would wait for it, and a worker without its gateway stops its containers by itself (its
        ``host_disconnect_timeout_seconds``)."""
        records = [record for job_id in reversed(job_ids) if (record := self._load(job_id)) is not None]
        if not records:
            return
        plan_id, compute = records[0]["job"]["plan_id"], self._site.compute
        if not routes(compute):
            self._site.release(plan_id, SessionState.SUCCEEDED)
            return
        workers = list(dict.fromkeys(worker for record in records if (worker := _worker_of(record))))
        for worker in workers:
            if worker != workers[0] and worker not in {item.worker_id for item in compute.workers()}:
                _LOGGER.warning(
                    "worker %s is not connected: the containers plan %s left there are not closed now",
                    worker,
                    plan_id,
                )
                continue
            on_worker = replace(self._site, compute=compute.for_worker(worker))
            on_worker.release(plan_id, SessionState.SUCCEEDED)

    def clean(
        self, job_ids: Sequence[str], keep: Collection[str] = (), limit: int | None = None
    ) -> dict[str, int]:
        """Remove what an ended plan's segments (``job_ids``: every one of them) made, once its containers
        are closed: its Jobs' data (each Job folder keeps ``KEPT_JOB_FILES``), its runs' step workspaces and
        every object of the runner's cache that only its runs and staged data name. An object that another
        run, staged data or session record names stays, and so do ``keep`` (artifact URIs: each attempt's
        kept checkpoint) and the plan's start checkpoints. Its runs' and sessions' records stay.

        With ``limit`` (bytes), only what is larger goes, such as checkpoints, embeddings and staged data
        copies: every Job output, cached object and step file up to it stays as the evidence of what ran
        (a Job's ``outputs/manifest.json`` only when every file it lists stayed, a step's receipt only when
        every object it names stayed); a Job's inputs (links to the data) go. Returns how many objects, Job
        files and step workspaces (or their files) it removed, and their bytes.
        """
        providers = self._site.providers
        records = {job_id: record for job_id in job_ids if (record := self._load(job_id)) is not None}
        runs = [run for run in (self._run_of(record) for record in records.values()) if run is not None]
        staged = {
            self._sessions / STAGED_DIR / f"{record['job']['plan_id']}.{record['job']['revision']}.json"
            for record in records.values()
        }
        objects = providers.artifacts.root
        own = _digests(objects, [*runs, *(_read(path) for path in staged), *records.values()])
        own_runs = {run["id"] for run in runs}
        run_files = (providers.runs.root / RUNS_DIR).glob(f"*/{RUN_FILE}")
        other_runs = [p for p in run_files if p.parent.name not in own_runs]
        other_sessions = [p for p in self._sessions.parent.glob("*/*.json") if p.stem not in records]
        other_staged = [p for p in (self._sessions / STAGED_DIR).glob("*.json") if p not in staged]
        others = _digests(objects, [_read(path) for path in (*other_runs, *other_sessions, *other_staged)])
        # the teacher's model files (prepared once, reused by later plans) and the kept checkpoints
        teacher = [(record.get("prepared"), record["job"].get("checkpoint")) for record in records.values()]
        kept = _digests(objects, teacher) | {PurePosixPath(urlparse(str(uri)).path).name for uri in keep}
        removed = {"objects": 0, "job_files": 0, "workspaces": 0, "bytes": 0}
        for sha in sorted(own - others - kept):
            path = objects / sha
            if path.is_file() and (limit is None or path.stat().st_size > limit):
                removed["bytes"] += _remove(path)
                removed["objects"] += 1
        for run in runs:
            workspace = providers.work / run["id"]
            if not workspace.is_dir():
                continue
            if limit is None:
                removed["bytes"] += _remove(workspace)
                removed["workspaces"] += 1
            else:
                files, size = _trim_workspace(workspace, limit, objects)
                removed["workspaces"] += files
                removed["bytes"] += size
        jobs = self._site.jobs if self._site.execution is not None else None
        for plan_id in {record["job"]["plan_id"] for record in records.values()}:
            for folder in jobs.glob(f"{glob.escape(plan_id)}.*") if jobs is not None else ():
                files, size = _empty_job_folder(folder, limit)
                removed["job_files"] += files
                removed["bytes"] += size
        log_event(_LOGGER, "gear.cleaned", gear=self.part, job_ids=list(job_ids), **removed)
        return removed

    def _release(self, record: Mapping[str, Any]) -> None:
        """A segment that ran keeps the plan's containers open for the next one."""
        if record["state"] != SessionState.SUCCEEDED:
            super()._release(record)

    def _settled(self, record: Mapping[str, Any]) -> bool:
        """A segment that ran ends with its containers open: its plan's usage is final only once it ends."""
        return record["state"] == SessionState.SUCCEEDED or super()._settled(record)

    def _used_elsewhere(self, record: Mapping[str, Any]) -> float:
        """The GPU seconds the attempt's earlier segments used on workers other than the segment's own: an
        attempt's segments share one allowance. Segments run one at a time and each one's record keeps the
        attempt's total at its end, so what a segment added to the total before it was used on its worker;
        that worker, which may be gone, is not asked again."""
        job, worker = record["job"], _worker_of(record)
        total = elsewhere = 0.0
        for name in job.get("after") or ():
            earlier = self._load(segment_job_id(job["plan_id"], job["revision"], name))
            used = float((earlier or {}).get("gpu_seconds", 0.0))
            if used > total:
                elsewhere += used - total if _worker_of(earlier) != worker else 0.0
                total = used
        return elsewhere

    def _staged_data(
        self,
        job: Mapping[str, Any],
        bound: BoundRunner,
        providers: WorkspaceProviders,
        control: SessionCancel,
    ) -> dict[str, Any]:
        """The plan's dataset references by role: staged and checked disjoint by its first segment, which
        saves them; read back by the others."""
        path = self._sessions / STAGED_DIR / f"{job['plan_id']}.{job['revision']}.json"
        if path.is_file():
            return dict(json.loads(path.read_text())["datasets"])
        staging, datasets, snapshots, skipped = self.staged(job, bound, providers, control)
        self._check(job, staging, datasets, snapshots)
        rows = {role: profile.get("sample_count") for role, profile in snapshots.items()}
        atomic_json(path, {"datasets": datasets, "skipped": skipped, "rows": rows})
        return dict(datasets)

    def _pool_rows(self, job: Mapping[str, Any]) -> int | None:
        """The mining pool's row count staging recorded (None before staging, or for a plan staged
        before it recorded counts)."""
        path = self._sessions / STAGED_DIR / f"{job['plan_id']}.{job['revision']}.json"
        saved = _read(path) if path.is_file() else None
        count = ((saved or {}).get("rows") or {}).get(Role.MINING_POOL.value)
        return count if type(count) is int and count > 0 else None

    def _check(
        self,
        job: Mapping[str, Any],
        staging: StagingContext,
        datasets: Mapping[str, Any],
        snapshots: Mapping[str, Any],
    ) -> None:
        """The plan checked on its staged data before its first Job runs (``staging.check_plan``); a
        failed check fails its first segment with no step run, and is made again when it resumes."""
        context = self._site.context
        host = context.host(job["binding"])
        goal = objective(context, {"task": [host.binding.profile], "kpi": job["kpi"]}, [host])
        check_plan(staging, host, job, CheckInputs(goal, datasets, snapshots))

    def _envelope(self, job: Mapping[str, Any], bound: BoundRunner, roles: Mapping[str, Any]) -> Envelope:
        """What the plan lets the segment do (``segments.Envelope``), over its staged ``roles``: staging
        checked them disjoint, so mine and train may run. A round can generate when the plan's synthetic
        method has its generator and verifier (``pin_sdg``); it generates only the groups it can make."""
        synthetic = with_methods(bound.runner.defaults, job["methods"])["methods"][Module.SYNTHETIC.value]
        params = synthetic.get(synthetic["default"]) or {}
        return Envelope(
            model=bound.binding.model,
            analyzer=bound.binding.spec.analyzer,
            roles=roles,
            start=job["checkpoint"],
            kpi=resolve_kpi(bound.binding, job["kpi"]),
            mining=mining_configuration(bound.runner.defaults),
            failure_kinds=tuple(bound.binding.spec.failure_kinds),
            ops=frozenset(job["ops"]),
            rounds=job["rounds"],
            disjoint=True,
            epochs=bound.binding.spec.supports_epochs,
            methods={module: spec["name"] for module, spec in job["methods"].items()},
            pool_rows=self._pool_rows(job),
            generator=bool(params.get("generator") and params.get("verifier")),
            sdg_groups=tuple(params.get("groups") or ()),
        )

    def _done(self, job: Mapping[str, Any], name: str, bound: BoundRunner) -> Done:
        """An earlier segment of the plan and its completed steps' results."""
        record = self._load(segment_job_id(job["plan_id"], job["revision"], name))
        if record is None:
            fail(ErrorCode.INVALID_ARGUMENTS, f"The plan has no earlier segment {name}")
        run = self._run_of(record)
        return Done(record["job"]["segment"], bound.runner.result(run["id"]) if run is not None else {})


def _read(path: Path) -> Any:
    """A JSON file's value; None for one that is gone or unreadable (another process may be writing it)."""
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _digests(objects: Path, values: Sequence[Any]) -> set[str]:
    """The digest of every artifact reference in ``values`` and, through the container artifacts the
    cache ``objects`` still holds, of the references nested in them."""
    found: set[str] = set()
    pending = list(values)
    while pending:
        value = pending.pop()
        if is_reference(value):
            sha = str(value["sha256"])
            if sha not in found and SHA256.match(sha):
                found.add(sha)
                if value["schema"] in CONTAINERS:
                    pending.append(_read(objects / sha))
        elif isinstance(value, Mapping):
            pending.extend(value.values())
        elif isinstance(value, (list, tuple)):
            pending.extend(value)
    return found


def _named(value: Any) -> set[str]:
    """The digest of every artifact reference written in ``value`` itself (not those nested in the objects
    they name)."""
    if is_reference(value):
        return {str(value["sha256"])} if SHA256.match(str(value["sha256"])) else set()
    if isinstance(value, Mapping):
        return set().union(*(_named(item) for item in value.values()))
    if isinstance(value, (list, tuple)):
        return set().union(*(_named(item) for item in value))
    return set()


def _remove(path: Path) -> int:
    """Remove a file, a link or a folder tree (never what a link points to); the bytes it held."""
    try:
        if path.is_dir() and not path.is_symlink():
            size = sum(
                (Path(top) / name).lstat().st_size for top, _, names in os.walk(path) for name in names
            )
            shutil.rmtree(path)
            return size
        size = path.lstat().st_size
        path.unlink()
        return size
    except FileNotFoundError:
        return 0


def _empty_job_folder(folder: Path, limit: int | None = None) -> tuple[int, int]:
    """Remove everything in a Job's folder but ``KEPT_JOB_FILES`` and, with ``limit``, its output files up to
    that size, without following a link (its inputs may link the user's datasets: only the link goes); its
    ``outputs/manifest.json`` stays only when every file it lists stayed. How many files and bytes it
    removed."""
    files = size = 0
    for top, folders, names in os.walk(folder, topdown=False):
        here = Path(top)
        for name in [*names, *(name for name in folders if (here / name).is_symlink())]:
            path = here / name
            if not _kept_job_file(folder, path, limit):
                size += _remove(path)
                files += 1
        if here != folder and not here.is_symlink() and not any(here.iterdir()):
            here.rmdir()
    manifest = folder / OUTPUTS_DIR / MANIFEST_FILE
    if manifest.is_file() and not _listed_files_kept(manifest):
        size += _remove(manifest)
        files += 1
    return files, size


def _kept_job_file(folder: Path, path: Path, limit: int | None) -> bool:
    """Whether a Job folder's file outlives its plan: one of ``KEPT_JOB_FILES``, or an output (not a link)
    up to ``limit`` bytes."""
    relative = path.relative_to(folder).as_posix()
    if relative in KEPT_JOB_FILES:
        return True
    if limit is None or path.is_symlink() or not path.is_file() or not relative.startswith(f"{OUTPUTS_DIR}/"):
        return False
    return path.stat().st_size <= limit


def _listed_files_kept(manifest: Path) -> bool:
    """Whether every file a Job's ``outputs/manifest.json`` lists is still in its outputs folder."""
    entries = (_read(manifest) or {}).get("files") or []
    return all(
        (manifest.parent / str(entry.get("path") or "")).is_file()
        for entry in entries
        if isinstance(entry, Mapping) and entry.get("path")
    )


def _trim_workspace(workspace: Path, limit: int, objects: Path) -> tuple[int, int]:
    """Remove a run workspace's files larger than ``limit`` (and its links), then each step receipt that
    names an object the runner's cache no longer holds; how many files and bytes it removed."""
    files = size = 0
    for top, folders, names in os.walk(workspace, topdown=False):
        here = Path(top)
        for name in [*names, *(name for name in folders if (here / name).is_symlink())]:
            path = here / name
            if path.is_symlink() or path.lstat().st_size > limit:
                size += _remove(path)
                files += 1
    for receipt in workspace.rglob(RECEIPT_FILE):
        if any(not (objects / sha).is_file() for sha in _named(_read(receipt))):
            size += _remove(receipt)
            files += 1
    for top, _, _ in os.walk(workspace, topdown=False):
        here = Path(top)
        if here != workspace and not any(here.iterdir()):
            here.rmdir()
    return files, size
