# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A plan on the production stages (``loop.session.session_ports``) without a worker: the service,
the stage runner and every stage's gear session (its request, staging, checks, run spec, graph,
engine and result) are the real ones; only the Jobs are scripted (``ScriptedOperations`` in place of
``runner.operations.OperationClient``). No container, GPU or gear package is needed, so nothing here
shows that an operation works: the system tier (``tests/system``) runs the real Jobs.

The site binds the ``siglip2-pas`` model the shipped images' describe documents declare (it offers
``export`` and a ``config_schema``, which the ``export`` step and the HPO search space need) as
``TEACHER``, starting from a checkpoint file in the session's artifact cache. A scripted evaluation
reports ``START_METRICS`` for that checkpoint, ``TRAINED_METRICS`` for one a train Job made and
``TUNED_METRICS`` for one a train Job made with a trial's hyperparameters.
"""

import json
import tempfile
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from harness_cv_support import describe_documents
from recorded_decides import answer as recorded_answer

from khai.core.cv.defaults import load as load_cv_defaults
from khai.core.cv.validation import digest
from khai.core.cv.vocab import ArtifactSchema, Operation
from khai.harness.cv.context import CvContext
from khai.harness.cv.loop.service import CvService, ServicePorts
from khai.harness.cv.loop.service.code import CODE_DIR
from khai.harness.cv.loop.session import session_ports
from khai.harness.cv.loop.store import LoopStore
from khai.harness.cv.offers import ImageRouting, Offers
from khai.harness.cv.recipes import SESSION_STEP
from khai.harness.cv.registries.bindings import BindingCatalog
from khai.harness.cv.registries.models import ModelRegistry, catalog_specs
from khai.harness.cv.runner.operations import REQUEST_OPTION, Job, Outcome, Submission
from khai.harness.cv.runner.workspace import WorkspaceProviders
from khai.harness.cv.sessions.records import SESSIONS_DIR
from khai.harness.cv.site.site import RUNNER_DIR
from khai.op import plugins
from khai.op.code import resolve_override, run_code
from khai.op.source import read_source

MODEL, TEACHER = "siglip2-pas", "pas"
PROFILE = "embedding.retrieval.v1"
METRIC = "retrieval_map"
PROTOCOL = "khai-retrieval-cosine-map.v1"
SPACE = "fixture-v1"
START_METRICS = {"retrieval_map": 0.40, "recall_at_1": 0.30, "recall_at_5": 0.50}
TRAINED_METRICS = {"retrieval_map": 0.80, "recall_at_1": 0.70, "recall_at_5": 0.90}
TUNED_METRICS = {"retrieval_map": 0.85, "recall_at_1": 0.75, "recall_at_5": 0.95}
EXECUTOR = "executor-1"
REPORT = "report.json"
WAIT_SECONDS, POLL_SECONDS = 30.0, 0.02
MANIFEST = "annotations.jsonl"

Answer = Callable[["ScriptedOperations", Mapping[str, Any]], Any]


def _probe(client: "ScriptedOperations", options: Mapping[str, Any]) -> dict[str, Any]:
    return {"reachable": True, "listing": digest(options["uri"])}


def _snapshot(client: "ScriptedOperations", options: Mapping[str, Any]) -> dict[str, Any]:
    """A role's location as a snapshot bundle in the cache (a manifest file, no images)."""
    rows = client.cache.put_json(
        {"role": options["role"], "location": options["location"]}, ArtifactSchema.DATASET_FILE
    )
    bundle = {"manifest": MANIFEST, "files": {MANIFEST: rows}}
    return {"dataset": client.cache.put_json(bundle, ArtifactSchema.DATASET), "profile": {}}


def _check_disjoint(client: "ScriptedOperations", options: Mapping[str, Any]) -> dict[str, Any]:
    return {
        role: {"format": options["format"] or client.data_format, "embedding_spaces": [SPACE]}
        for role in options["datasets"]
    }


def _check_embeddings(client: "ScriptedOperations", options: Mapping[str, Any]) -> dict[str, Any]:
    return {"space": options["space"], "datasets": len(options["datasets"])}


def _scores(client: "ScriptedOperations", checkpoint: Mapping[str, Any]) -> dict[str, float]:
    """The metrics a scripted evaluation reports for ``checkpoint`` (see the module docstring)."""
    if checkpoint["sha256"] == client.start["sha256"]:
        return dict(START_METRICS)
    return dict(TUNED_METRICS if client.cache.read_json(checkpoint)["tuned"] else TRAINED_METRICS)


def _evaluate(client: "ScriptedOperations", options: Mapping[str, Any]) -> dict[str, Any]:
    request = options[REQUEST_OPTION]
    return {
        "schema_version": 1,
        "metrics": _scores(client, request["checkpoint"]),
        "protocol": PROTOCOL,
        "predictions": client.cache.put_json({"of": request["checkpoint"]["sha256"]}),
        "embeddings": None,
        "assets": [],
        "provenance": {
            "checkpoint": request["checkpoint"],
            "dataset": request["dataset"],
            "dataset_role": request["dataset_role"],
            "binding_digest": options["binding_digest"],
        },
    }


class TrainerBase:
    """The fake pack's ``trainer`` slot base: a train Job's ``overrides`` resolve against it, as a
    worker's ``resolve_override`` checks the class against the slot's real base."""


def _train(client: "ScriptedOperations", options: Mapping[str, Any]) -> dict[str, Any]:
    """A new checkpoint per train Job: its weights name the Job's request and whether it trained
    with a trial's hyperparameters (``tuned``); ``ad_hoc_code`` marks the override bundles the
    request's ``overrides`` ran — each resolved from its staged bundle against the slot base, as a
    worker resolves it (a class that breaks the slot's interface fails the Job)."""
    request = options[REQUEST_OPTION]
    weights = {"request": digest(request), "tuned": bool(request.get("hyperparameters"))}
    provenance = {key: request[key] for key in ("epochs", "hyperparameters") if key in request}
    overrides = request.get("overrides") or {}
    if overrides:
        digests = set()
        with tempfile.TemporaryDirectory() as folder:
            inputs = Path(folder) / "inputs"
            inputs.mkdir()
            for slot, spec in overrides.items():
                bundle = spec["bundle"]
                sha256 = bundle["sha256"] if isinstance(bundle, Mapping) else bundle
                digests.add(sha256)
                source = client.cache.path(bundle) if isinstance(bundle, Mapping) else client.code_file(sha256)
                (inputs / sha256).write_bytes(source.read_bytes())
                resolve_override(slot, TrainerBase, spec, inputs)
        provenance["ad_hoc_code"] = sorted(digests)
    return {
        "schema_version": 1,
        "checkpoint": client.cache.put_json(weights, ArtifactSchema.CHECKPOINT),
        "trained_sample_ids": [],
        "provenance": provenance,
    }


def _export(client: "ScriptedOperations", options: Mapping[str, Any]) -> dict[str, Any]:
    checkpoint = options[REQUEST_OPTION]["checkpoint"]
    graph = client.cache.put_json({"onnx_of": checkpoint["sha256"]}, ArtifactSchema.ONNX_MODEL)
    # a real ``khai.export.v1`` document: the graph's ``file.path`` is its object name, the cache
    # layout a staged ``exported`` input (``{from_stage, slot}``) reads back
    metadata = client.cache.put_json(
        {
            "schema": "khai.export.v1",
            "model": "siglip2-pas",
            "format": "onnx",
            "opset_version": 17,
            "batch_size": -1,
            "source": checkpoint["sha256"],
            "producer": {"package": "scripted", "version": "1"},
            "graphs": [
                {
                    "name": "vision",
                    "file": {
                        "path": graph["sha256"],
                        "sha256": graph["sha256"],
                        "size_bytes": client.cache.path(graph).stat().st_size,
                    },
                    "inputs": [{"name": "i", "dtype": "float32", "shape": [1]}],
                    "outputs": [{"name": "o", "dtype": "float32", "shape": [1]}],
                }
            ],
            "validation": {"onnx_checker": True},
        },
        ArtifactSchema.EXPORT_METADATA,
    )
    return {
        "schema_version": 1,
        "metadata": metadata,
        "files": [graph],
        "provenance": {"checkpoint": checkpoint},
    }


def _compile(client: "ScriptedOperations", options: Mapping[str, Any]) -> dict[str, Any]:
    """The deploy gear's compile Job: an engine artifact per exported graph (``exported`` is the
    staged ``inputs.exported`` — the whole ``khai.export.v1`` document)."""
    request = options[REQUEST_OPTION]
    exported = request.get("exported") or {}
    metadata = exported.get("metadata") or {}
    graphs = (metadata.get("graphs") or [{"name": "graph"}]) if isinstance(metadata, Mapping) else []
    engines = []
    for graph in graphs:
        name = graph.get("name", "graph") if isinstance(graph, Mapping) else "graph"
        engines.append(
            {
                "graph": name,
                "engine": client.cache.put_json(
                    {"engine_of": name}, ArtifactSchema.TRT_ENGINE
                ),
                "metadata": client.cache.put_json(
                    {"engine": name}, ArtifactSchema.ENGINE_METADATA
                ),
            }
        )
    return {
        "schema_version": 1,
        "engines": engines,
        "checkpoint": client.cache.put_json(
            {"checkpoint_of": metadata.get("sha256")}, ArtifactSchema.CHECKPOINT
        ),
        "precision": (request.get("deployment") or {}).get("precision") or "fp16",
        "hardware": {
            "arch": "aarch64",
            "compute_capability": "8.7",
            "cuda": "12.4",
            "driver": "540.0",
            "gpu": "jetson-agx-orin",
            "memory_mb": 65536,
            "platform": "jetson",
            "tensorrt": "10.0",
        },
        "provenance": {"exported": metadata.get("sha256")},
    }


def _measure(client: "ScriptedOperations", options: Mapping[str, Any]) -> dict[str, Any]:
    """The deploy gear's check (measure) Job: the deployment guards hold (``holds`` ends the run)."""
    request = options[REQUEST_OPTION]
    return {
        "schema_version": 1,
        "holds": True,
        "measured": {"latency_ms": 12.0},
        "provenance": {"compiled": request.get("compiled")},
    }


def _decide(client: "ScriptedOperations", options: Mapping[str, Any]) -> dict[str, Any]:
    """A gear's ``decide`` Job (a layout, a decision point, a workflow's result): the gear's
    recorded answer to exactly this request (``recorded_decides``)."""
    return recorded_answer(options, client.cache)


def _run_code(client: "ScriptedOperations", options: Mapping[str, Any]) -> dict[str, Any]:
    """A ``run_code`` Job: the staged bundle run as a worker runs it (``khai.op.code.run_code``,
    in memory), its inputs and the bundle read from the cache, its files written to a scratch
    folder."""
    request = options[REQUEST_OPTION]
    bundle = request["bundle"]
    with tempfile.TemporaryDirectory() as folder:
        inputs, outputs = Path(folder) / "inputs", Path(folder) / "outputs"
        inputs.mkdir()
        (inputs / bundle["sha256"]).write_bytes(client.cache.path(bundle).read_bytes())  # as staged
        return run_code({"request": request}, client.cache, inputs, outputs)


def _read_source(client: "ScriptedOperations", options: Mapping[str, Any]) -> dict[str, Any]:
    """A ``read_source`` Job: the module's source read as a worker reads it (``khai.op.source``);
    the read activates this test environment's real plug-ins — reset their caches so the host's
    declarations stay the suite's fixture ones."""
    try:
        return read_source(options[REQUEST_OPTION])
    finally:
        plugins.reset()


ANSWERS: dict[str, Answer] = {
    Operation.PROBE.value: _probe,
    Operation.SNAPSHOT.value: _snapshot,
    Operation.CHECK_DISJOINT.value: _check_disjoint,
    Operation.CHECK_EMBEDDINGS.value: _check_embeddings,
    "evaluate": _evaluate,
    "train": _train,
    "export": _export,
    "compile": _compile,
    "measure": _measure,
    Operation.DECIDE.value: _decide,
    Operation.RUN_CODE.value: _run_code,
    Operation.READ_SOURCE.value: _read_source,
}


class ScriptedOperations:
    """Stands in for ``OperationClient``: every Job answers at once from ``ANSWERS`` (by its
    operation) and its operation is appended to ``ran``; an operation without an answer fails the
    test, so a workflow can never pass on a Job this module does not script.
    """

    def __init__(self, workspace: WorkspaceProviders, site: "ScriptedSite") -> None:
        self.cache, self.work = workspace.artifacts, Path(workspace.work)
        self.defaults = site.context.defaults
        self.methods = site.offers().methods()  # the described contracts ``resolve`` checks
        self.start = site.start
        self.data_format = site.context.host(TEACHER).binding.format
        self.ran = site.ran
        self.site = site

    def code_file(self, sha256: str) -> Path:
        """The stored code bundle ``<workspace>/code/<sha256>.json`` a request's digest names."""
        return self.site.root / "work" / CODE_DIR / f"{sha256}.json"

    def run(self, submission: Submission, job: Job) -> Outcome:
        operation = job.payload["operation"]
        if operation not in ANSWERS:
            raise AssertionError(f"no scripted answer for a {operation} Job ({submission.step_id})")
        self.ran.append(operation)
        document = ANSWERS[operation](self, job.payload["options"])
        report = self.cache.put_json(document)
        return Outcome({"operation": operation, "report": REPORT}, {REPORT: report})

    def jobs(self, run_id: str, step_id: str) -> list[dict[str, Any]]:
        return []

    def cancel_jobs(self, run_id: str, step_id: str) -> bool:
        return True


def site_offers() -> Offers:
    """The three shipped images' describe documents as the site's offers — where the catalog's
    models and their configurations live now that tao-khai packages none (``describe_documents``
    completes them with the method contracts and the step-declared operations the stack verbs do
    not list)."""
    return Offers.from_documents(
        describe_documents(),
        ImageRouting("pytorch", ("pytorch", "deploy", "data_services"), {}),
    )


class ScriptedSite:
    """A gear site whose worker passes its preflight check and whose Jobs are scripted. ``ran``:
    the operation of every Job its sessions ran, in order; ``start``: the teacher's checkpoint.
    A subclass names another site: ``model`` (the catalog model ``TEACHER`` binds) and
    ``overrides`` (the site's values over the CV defaults).
    """

    gpus = None
    model_store = None
    model = MODEL
    overrides: Mapping[str, Any] = {}

    def __init__(self, root: Path, offers: Offers | None = None) -> None:
        self.root, self.ran, self.vlm_checks = root, [], []
        defaults = load_cv_defaults(self.overrides)
        root.mkdir(parents=True, exist_ok=True)  # a restarted service shares the store's root
        weights = root / "start.pth"
        weights.write_text("untrained weights")
        providers = WorkspaceProviders(root / RUNNER_DIR, defaults=defaults)
        self.start = providers.artifacts.put_file(weights, ArtifactSchema.CHECKPOINT)
        offers = site_offers() if offers is None else offers
        # The catalog is always the shipped images' describe fixtures (a custom ``offers`` may name
        # no models); the context's describe-store view is ``offers`` itself.
        models = ModelRegistry(catalog_specs(offers=site_offers()), defaults=defaults)
        binding = {"id": TEACHER, "model": self.model, "checkpoint": self.start}
        bindings = BindingCatalog(models, [binding], defaults=defaults)
        self.context = CvContext(bindings, defaults=defaults, offers=offers)

    def offers(self) -> Offers:
        """The site's offers as ``ExecutionSite.offers`` gives them (the describe-store view)."""
        return self.context.offers

    @property
    def providers(self) -> WorkspaceProviders:
        return WorkspaceProviders(self.root / RUNNER_DIR, defaults=self.context.defaults)

    def client(self, providers: WorkspaceProviders) -> ScriptedOperations:
        return ScriptedOperations(providers, self)

    def preflight(self, plan_id: str, project_id: str) -> dict[str, Any]:
        return {"worker_id": "scripted", "sharing": "mounts"}

    def open(self, plan_id: str, project_id: str) -> "ScriptedSite":
        """Nothing to open (no Job of this site runs in a container); the opened site is itself."""
        return self

    def check_vlm(self, plan_id: str, project_id: str, endpoint: Mapping[str, str]) -> None:
        """The VLM check passes (recorded on ``vlm_checks``: a data gear's astra session asks it)."""
        self.vlm_checks.append((plan_id, project_id, dict(endpoint)))

    def sweep_jobs(self) -> None:
        """The retention sweep: the scripted site's Job folders are its own to keep."""

    def release(self, plan_id: str, session_state: str) -> None:
        """Nothing to release."""


class SessionHarness:
    """A service over a real SQLite file whose stages are real gear sessions on a ``ScriptedSite``
    (the production ports: one ``GearSessions`` per stage name).
    ``offers``: what the site's images describe (None: the shipped images' describe fixtures).
    A subclass names another site class (``site_type``).
    """

    site_type = ScriptedSite

    def __init__(
        self, root: Path, offers: Offers | None = None, execution: Any = None
    ) -> None:
        self.site = self.site_type(root / "gears", offers)
        ports = ServicePorts(
            store=LoopStore(root / "loop.sqlite"),
            stages=session_ports(self.site),
            context=self.site.context,
            new_plan_id=lambda: "plan-1",
            execution=execution,
        )
        self.service = CvService(ports, root / "work")

    def start(self, task: Mapping[str, Any]) -> str:
        """Draft, create and start the plan of ``task``, as Intake and the plan executor do."""
        draft = self.service.draft_task(task)
        plan_id = self.service.create_plan("create-1", task, draft["digest"])["plan_id"]
        self.service.start("start-1", plan_id, EXECUTOR)
        return plan_id

    def run_stage(self, plan_id: str) -> dict[str, Any]:
        """Reconcile until the plan no longer waits for its running stage; its status view."""
        deadline = time.monotonic() + WAIT_SECONDS
        while time.monotonic() < deadline:
            self.service.reconcile()
            status = self.service.status(plan_id)
            if status["next"] != "wait":
                return status
            time.sleep(POLL_SECONDS)
        raise AssertionError(f"the stage of {plan_id} did not end: {self.service.status(plan_id)}")

    def stage(self, plan_id: str) -> dict[str, Any]:
        """The first attempt's stages in detail: status, outcome, judgment and steps."""
        return self.service.attempt_result(plan_id, 1)

    def session(self, plan_id: str, position: int = 1) -> dict[str, Any]:
        """The saved record of the session of the first attempt's stage at ``position`` (its job,
        run spec, result): filed under the stage's name — the gear's, suffixed with its position
        when the attempt ran that gear already (a task plan's follow-ups may)."""
        stages = self.stage(plan_id)["stages"]
        name = stages[position - 1]["stage"]
        stem = name
        if any(own["stage"] == name for own in stages[: position - 1]):
            stem = f"{name}-{position}"
        record = self.site.root / SESSIONS_DIR / name / f"{plan_id}.1.{stem}.{SESSION_STEP}.json"
        return json.loads(record.read_text())


def stage_request(workflow: Any, **fields: Any) -> dict[str, Any]:
    """A CV request for ``workflow`` on ``TEACHER`` with a GPU budget and the given fields."""
    return {
        "schema_version": 1,
        "workflow": workflow,
        "task": PROFILE,
        "model": {"id": TEACHER},
        "budget": {"gpu_hours": 2},
        **fields,
    }


def data(*roles: str) -> dict[str, str]:
    """A location per dataset role (staging is scripted: nothing is read there)."""
    return {role: f"s3://data/{role}" for role in roles}
