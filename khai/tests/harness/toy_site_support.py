# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A gateway whose images describe toy gears only, for the gear plug-in acceptance test.

``ToyGateway`` keeps the files a gateway keeps: the CV config (``khai-cv.json``, with the images
under ``gears.data.execution.images``), the site file and the describe store. An image is added
the way a site adds one (``install``: its describe document goes into the store, its pinned
reference into the config) and removed the same way (``remove``). Every action then runs as
``loop.session.service_session`` runs it: the config is read again (``SessionConfig.load``), the
offers come from the store (``Offers.configured``), the site is loaded from them (``load_site``)
and the stages are gear sessions (``session_ports``). Nothing is patched and no registry is
written to.

The one stand-in is below the gear sessions: ``ToySite`` takes the place of ``ExecutionSite`` and its
Jobs are scripted (``ScriptedJobs`` in place of ``runner.operations.OperationClient``), so no
worker, container or GPU is needed. The scripted answers are what the toy images would answer
(``TOY_ANSWERS``): the dataset services, each toy component's Job and each toy decision's
``decide`` Job. Nothing here shows that an operation works.

The documents are the fixtures under ``tests/fixtures``: ``toy_models`` (an image with one model
and no gear), ``toy_gear`` and ``toy_gear_system`` (``describe.json`` generated from each
``gear/`` folder; see the acceptance test's docstring). No real gear's document is read.
"""

import hashlib
import itertools
import json
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from khai.core.cv.validation import atomic_json, digest
from khai.core.cv.vocab import ArtifactSchema
from khai.harness.cv.context import CvContext
from khai.harness.cv.loop.service import CvService, ServicePorts
from khai.harness.cv.loop.session import SessionConfig, load_site, session_ports
from khai.harness.cv.loop.store import LoopStore
from khai.harness.cv.offers import DescribeStore, Offers, digest_of
from khai.harness.cv.recipes import SESSION_STEP
from khai.harness.cv.runner.operations import Job, Outcome, Submission
from khai.harness.cv.runner.workspace import WorkspaceProviders
from khai.harness.cv.sessions.records import SESSIONS_DIR
from khai.harness.cv.site.site import RUNNER_DIR
from khai.integrations.model_sources.base import Release, ReleaseFile
from khai.integrations.model_sources.store import ModelFiles

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
REGISTRY = "registry.test/khai"
CONFIG_FILE, SITE_FILE = "khai-cv.json", "site.json"
GEARS_ROOT = "gears"
DRIVER_PREFIX = "khai-gear-"  # a gear session's driver thread is named khai-gear-<plan id>.<...>
DRIVER_SECONDS = 60.0  # how long one driver may take before the test gives up on it
SETTLE_ROUNDS = 20  # reconciles a stage may need before the plan stops waiting
REPORT = "report.json"
MANIFEST = "annotations.jsonl"
BINDING = MODEL = "toy-model"  # a catalog binding's id is its model's
CHECKPOINT = "ngc://nvidia/tao/toy-model:v1"  # the model's catalog checkpoint source
WEIGHTS = b"toy teacher weights"  # the bytes the fake source serves for CHECKPOINT
EXECUTOR = "executor-1"


class Source:
    """In-memory releases by URI, standing in for a model source's remote (``Source.resolve``/``fetch``)."""

    def __init__(self, releases: dict[str, dict[str, bytes]]) -> None:
        self.releases = releases

    def resolve(self, uri: str) -> Release:
        files = self.releases[uri]
        return Release(uri, "pinned", tuple(ReleaseFile(name, len(data)) for name, data in files.items()))

    def fetch(self, release: Release, file: ReleaseFile, destination: Path, progress) -> None:
        destination.write_bytes(self.releases[release.uri][file.path])
        progress(destination.stat().st_size)


@dataclass(frozen=True)
class ToyImage:
    """One image of the site: its ``key`` in the CV config and the ``fixture`` folder whose
    ``describe.json`` is the document ``khai-op describe`` publishes in it (a folder of
    ``tests/fixtures``, or the absolute path of a folder a test wrote)."""

    key: str
    fixture: str

    @property
    def path(self) -> Path:
        """The image's describe document."""
        return FIXTURES / self.fixture / "describe.json"

    def document(self) -> dict[str, Any]:
        """The describe document, read from the fixture."""
        return json.loads(self.path.read_text())

    @property
    def reference(self) -> str:
        """The image's pinned reference: its digest is the sha256 of its describe document."""
        return f"{REGISTRY}/{self.key}@sha256:{hashlib.sha256(self.path.read_bytes()).hexdigest()}"


MODELS = ToyImage("toy_models", "toy_models")
TOY = ToyImage("toy", "toy_gear")
TOY_SYSTEM = ToyImage("toy_system", "toy_gear_system")
DATA_FORMAT = MODELS.document()["capabilities"]["catalog"][MODEL]["data_format"]


@dataclass(frozen=True)
class Ran:
    """One Job the scripted backend ran: its ``operation``, the ``component`` it names (None for a
    dataset service), the ``step`` that asked for it and its PackJob ``options``."""

    operation: str
    component: str | None
    step: str
    options: Mapping[str, Any]


Answer = Callable[["ScriptedJobs", Mapping[str, Any]], Any]


class ScriptedJobs:
    """Stands in for ``OperationClient``: every Job answers at once with the document
    ``answers`` gives for the component it names (``options.component``), else for its operation,
    and is appended to ``ran``. A Job without an answer fails the test, so a workflow can never
    pass on a Job nobody scripted. ``cache``: the artifact cache of the session that runs the Job.
    """

    def __init__(self, workspace: WorkspaceProviders, site: "ToySite") -> None:
        self.cache = workspace.artifacts
        self.defaults = site.context.defaults
        self.methods = site.context.offers.methods()
        self.answers, self.ran = site.answers, site.ran

    def run(self, submission: Submission, job: Job) -> Outcome:
        operation, options = job.payload["operation"], job.payload["options"]
        component = options.get("component")
        name = component or operation
        if name not in self.answers:
            raise AssertionError(f"no scripted answer for the {name} Job of {submission.step_id}")
        self.ran.append(Ran(operation, component, submission.step_id, options))
        report = self.cache.put_json(self.answers[name](self, options))
        return Outcome({"operation": operation, "report": REPORT}, {REPORT: report})

    def jobs(self, run_id: str, step_id: str) -> list[dict[str, Any]]:
        return []

    def cancel_jobs(self, run_id: str, step_id: str) -> bool:
        return True


class ToySite:
    """Stands in for ``ExecutionSite``: a worker that passes its preflight check and whose Jobs are
    scripted. ``answers`` and ``ran`` are the gateway's, shared by every session's client."""

    gpus = None
    model_store = None

    def __init__(self, root: Path, context: CvContext, gateway: "ToyGateway") -> None:
        self.root, self.context = root, context
        self.answers, self.ran = gateway.answers, gateway.ran
        if context.stores is not None:
            self.model_store = ModelFiles(
                context.stores.models, {"ngc": Source({CHECKPOINT: {"model.pth": WEIGHTS}})}
            )

    def offers(self) -> Offers:
        return self.context.offers

    @property
    def providers(self) -> WorkspaceProviders:
        return WorkspaceProviders(self.root / RUNNER_DIR, defaults=self.context.defaults)

    def client(self, providers: WorkspaceProviders) -> ScriptedJobs:
        return ScriptedJobs(providers, self)

    def preflight(self, plan_id: str, project_id: str) -> dict[str, Any]:
        return {"worker_id": "scripted", "sharing": "mounts"}

    def open(self, plan_id: str, project_id: str) -> None:
        """Nothing to open: no Job of this site runs in a container."""

    def sweep_jobs(self) -> None:
        """The retention sweep: the scripted site's Job folders are its own to keep."""

    def release(self, plan_id: str, session_state: str) -> None:
        """Nothing to release."""


class ToyGateway:
    """The files of one gateway under ``root`` and the actions run on them. It starts with the
    model image alone (``MODELS``); ``answers``: the scripted Jobs' answers by component or
    operation (``TOY_ANSWERS`` to begin with); ``ran``: every Job that ran, in order."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.answers: dict[str, Answer] = dict(TOY_ANSWERS)
        self.ran: list[Ran] = []
        self._images: dict[str, str] = {}
        self._calls = itertools.count(1)  # one idempotency key per write call
        self._plans: list[str] = []  # the plans started here: their sessions' drivers are joined
        (root / GEARS_ROOT).mkdir(parents=True)
        atomic_json(
            root / SITE_FILE,
            {
                "bindings": [],
                "stores": {
                    "data": {"backend": "local", "root": "data"},
                    "models": {"backend": "local", "root": "models"},
                },
            },
        )
        self.install(MODELS)

    # --- adding and removing an image: the describe store and the CV config

    def install(self, image: ToyImage) -> None:
        """Add ``image`` as a release adds one: its describe document into the describe store
        under its digest, its pinned reference into the CV config's images."""
        self._images[image.key] = image.reference
        self._write_config()
        self._store().save(digest_of(image.reference), image.document())

    def remove(self, image: ToyImage) -> None:
        """Take ``image`` away: its reference out of the CV config's images and its document out
        of the describe store (``<root>/state/describe/<digest>.json``)."""
        reference = self._images.pop(image.key)
        self._write_config()
        stored = self.config().gear_execution.root / "state" / "describe"
        (stored / f"{digest_of(reference)}.json").unlink()

    def _write_config(self) -> None:
        execution = {"images": dict(self._images), "default_image": MODELS.key}
        config = {
            "db": "loop.sqlite",
            "workspace": "work",
            "site": SITE_FILE,
            "domain": "production",
            "execution": {"backend": "scripted", "scenario": "scenario.json", "state": "jobs"},
            "gears": {"data": {"root": GEARS_ROOT, "execution": execution}},
        }
        atomic_json(self.root / CONFIG_FILE, config)

    def _store(self) -> DescribeStore:
        return DescribeStore(self.config().gear_execution.root)

    # --- what every action reads again, as ``service_session`` does

    def config(self) -> SessionConfig:
        """The CV config as the gateway reads it for an action."""
        return SessionConfig.load(self.root / CONFIG_FILE)

    def offers(self) -> Offers:
        """The configured images' offers, from the describe store."""
        return Offers.configured(self.config().gear_execution)

    def context(self) -> CvContext:
        """The site, loaded from the offers (this installs their gear declarations)."""
        return load_site(self.config().site, offers=self.offers())

    @contextmanager
    def service(self) -> Iterator[CvService]:
        """The service of one action. No driver of an earlier action still runs when it loads
        the site, so a stage never reads declarations while they are installed again."""
        self._join_drivers()
        config = self.config()
        store = LoopStore(config.db)
        try:
            context = self.context()
            stages = session_ports(ToySite(config.gear_root, context, self))
            yield CvService(ServicePorts(store=store, stages=stages, context=context), config.workspace)
        finally:
            store.close()

    # --- a plan's actions

    def start(self, task: Mapping[str, Any]) -> str:
        """Draft, create and start the plan of ``task``, as Intake and the plan executor do; the
        plan id."""
        with self.service() as service:
            draft = service.draft_task(task)
            created = service.create_plan(self.key("create"), task, draft["digest"])
            self._plans.append(created["plan_id"])
            service.start(self.key("start"), created["plan_id"], EXECUTOR)
        return created["plan_id"]

    def key(self, action: str) -> str:
        """A new idempotency key for a write call of ``action``."""
        return f"{action}-{next(self._calls)}"

    def settle(self, plan_id: str) -> dict[str, Any]:
        """Reconcile until the plan no longer waits for its running stage; its status view."""
        for _ in range(SETTLE_ROUNDS):
            with self.service() as service:
                service.reconcile()
                status = service.status(plan_id)
            if status["next"] != "wait":
                return status
        raise AssertionError(f"the stage of {plan_id} did not end: {status}")

    def status(self, plan_id: str) -> dict[str, Any]:
        with self.service() as service:
            return service.status(plan_id)

    def stages(self, plan_id: str) -> list[dict[str, Any]]:
        """The first attempt's stage records in detail: status, outcome, judgment and steps."""
        with self.service() as service:
            return service.attempt_result(plan_id, 1)["stages"]

    def _join_drivers(self) -> None:
        """Wait until every driver thread of this gateway's gear sessions ended or parked."""
        names = tuple(f"{DRIVER_PREFIX}{plan_id}." for plan_id in self._plans)
        for thread in threading.enumerate():
            if thread.name.startswith(names):
                thread.join(DRIVER_SECONDS)
                assert not thread.is_alive(), f"{thread.name} did not end"

    def session_record(self, plan_id: str, gear: str) -> dict[str, Any]:
        """The saved record of the session of the first attempt's ``gear`` stage (its job, run
        spec, answered decisions and result), filed under the gear's name."""
        folder = self.config().gear_root / SESSIONS_DIR / gear
        return json.loads((folder / f"{plan_id}.1.{gear}.{SESSION_STEP}.json").read_text())


# --- what the toy images answer ---------------------------------------------------------------

LEFT = {"schema_version": 1, "choice": "left"}
RIGHT = {"schema_version": 1, "choice": "right"}
COUNTED = {"schema_version": 1, "count": 3, "identity_policy": "sample_id"}
SEEN = [["seen-1"]]  # the run state the toy layout sets and its entries read
QUESTION = "Which side of sides?"
KPI_METRIC, LATENCY_METRIC = "retrieval_map", "latency_ms"
ACCURACY, SLOW, FAST = 0.91, 80.0, 24.0  # what the toy stages report for the model


def _probe(jobs: ScriptedJobs, options: Mapping[str, Any]) -> dict[str, Any]:
    return {"reachable": True, "listing": digest(options["uri"])}


def _snapshot(jobs: ScriptedJobs, options: Mapping[str, Any]) -> dict[str, Any]:
    """A role's location as a snapshot bundle in the cache (a manifest file, no images)."""
    rows = {"role": options["role"], "location": options["location"]}
    files = {MANIFEST: jobs.cache.put_json(rows, ArtifactSchema.DATASET_FILE)}
    bundle = {"manifest": MANIFEST, "files": files}
    return {"dataset": jobs.cache.put_json(bundle, ArtifactSchema.DATASET), "profile": {}}


def _check_disjoint(jobs: ScriptedJobs, options: Mapping[str, Any]) -> dict[str, Any]:
    described = {"format": options["format"] or DATA_FORMAT, "embedding_spaces": ["toy-space"]}
    return {role: dict(described) for role in options["datasets"]}


def _counted(jobs: ScriptedJobs, options: Mapping[str, Any]) -> dict[str, Any]:
    return dict(COUNTED)


def _choose(jobs: ScriptedJobs, decide: Mapping[str, Any]) -> dict[str, Any]:
    """``toy.choose``: the submitted answer, else the question when the request may ask, else
    the gear's own default."""
    if decide.get("answer") is not None:
        return {"decision": dict(decide["answer"]), "reason": "the submitted answer"}
    if not decide["ask"]:
        return {"decision": dict(LEFT), "reason": "the toy gear's default"}
    declared = TOY.document()["capabilities"]["gears"]["toy_gear"]["gear"]["decisions"]["toy_choice"]
    pending = {
        "point": "toy_choice",
        "question": f"Which side of {decide['input']['subject']}?",
        "answer_schema": declared["answer"],
        "recommendation": dict(LEFT),
        "context": {"subject": decide["input"]["subject"]},
    }
    return {"pending": pending}


def _lay_out(jobs: ScriptedJobs, decide: Mapping[str, Any]) -> dict[str, Any]:
    """``toy.layout``: one pool check per ``defaults.checks`` of the gear, each excluding what
    the gear's run state (``toy_seen``, set here) holds."""
    request = {
        "schema_version": 1,
        "pool": {"$dataset": {"$option": "pool"}},
        "exclude": {"$state": "toy_seen"},
    }
    first = {"component": "inspect.pool.remaining", "request": request}
    checks = decide["input"]["state"]["defaults"]["checks"]
    entries = [first, *({**first, "id": f"again{number}"} for number in range(1, checks))]
    layout = {"schema_version": 1, "build": entries, "state": {"toy_seen": SEEN}}
    return {"decision": layout, "reason": f"{len(entries)} pool checks"}


def _toy_result(jobs: ScriptedJobs, decide: Mapping[str, Any]) -> dict[str, Any]:
    """``toy.result``: the choice the run's decision made as the stage's ``details``, the metrics
    of a model that meets the task and misses the latency limit, and a checkpoint of its own."""
    results = decide["input"]["results"]
    trained = jobs.cache.put_json({"weights": "toy-trained"}, ArtifactSchema.CHECKPOINT)
    result = {
        "details": {"choice": results["toy_decide"]["choice"]},
        "metrics": {KPI_METRIC: ACCURACY, LATENCY_METRIC: SLOW},
        "checkpoint": trained,
        "report": f"counted {results['toy_count']['count']} rows",
    }
    return {"decision": {"schema_version": 1, "result": result}, "reason": "the toy stage result"}


def _measured(jobs: ScriptedJobs, options: Mapping[str, Any]) -> dict[str, Any]:
    return {"schema_version": 1, LATENCY_METRIC: FAST}


def _fitted(jobs: ScriptedJobs, decide: Mapping[str, Any]) -> dict[str, Any]:
    """``toy.fitted``: the latency the run measured beside the task's metric, and its details."""
    latency = decide["input"]["results"]["toy_measure"][LATENCY_METRIC]
    result = {"details": {"fitted": True}, "metrics": {KPI_METRIC: ACCURACY, LATENCY_METRIC: latency}}
    return {"decision": {"schema_version": 1, "result": result}, "reason": "the toy system result"}


TOY_ANSWERS: dict[str, Answer] = {
    # the dataset services, by operation
    "probe": _probe,
    "snapshot": _snapshot,
    "check_disjoint": _check_disjoint,
    # the engine's pool check, which the toy layout's entries call
    "inspect.pool.remaining": _counted,
    # the toy gear's image
    "toy.count": _counted,
    "toy.choose": _choose,
    "toy.layout": _lay_out,
    "toy.result": _toy_result,
    # the toy system gear's image
    "toy.measure": _measured,
    "toy.fitted": _fitted,
}
