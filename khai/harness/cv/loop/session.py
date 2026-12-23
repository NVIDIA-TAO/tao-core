# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Configuration and the locked service session each khai.op action runs in (``run_action``).

The config is a JSON file; relative paths in it are resolved against the file's directory, or against
the folder ``SessionConfig.load`` is given (the gateway's working folder for its built-in config)::

    {"db": "loop.sqlite", "workspace": "work", "site": "site.json", "defaults": "defaults.json",
     "execution": {"backend": "scripted", "scenario": "scenario.json", "state": "jobs"}}

``site`` is the site the loop plans against (``CvContext``)::

    {"cv_defaults": {...}, "stores": {...}, "gears": {"data": {...}}}

The models the loop plans with are not the site's: the model catalog is the model configurations
the described images publish (``catalog_specs``: a described image's ``capabilities.catalog``, the
packaged catalog before its image is described), one binding per model with its id
(``registries.bindings.catalog_bindings``). A site file that still lists ``bindings`` is refused
(``invalid_config``); an empty list, as onboarding wrote before, is accepted.
``cv_defaults`` (optional) override the CV defaults (``khai.core.cv.defaults``), and under
``gears.<gear name>.<key>`` a gear's own default (its ``gear.yaml`` ``defaults``, checked against
the gear's ``defaults.schema`` once its image is described); ``stores`` (optional)
are the site's dataset and model stores and the model sources' local mirrors
(``cv/stores.py``; the sources' keys are the gateway's environment's, not the site's); ``gears.data``
(optional) holds this machine's values of the config's ``gears.data``: ``gpus`` and the execution's
``worker_id``, ``container_user``, ``shm_size``, ``transfers_url`` and ``min_free_gb``
(``SITE_GEAR_SCHEMA``; an old file's ``data_gear`` section — deprecated — still reads, unless
``gears.data`` gives different values).
``defaults`` is optional: the site's task defaults that complete partial TaskSpecs
(``cv/defaults.py``). ``domain`` is optional: ``scripted`` (default) runs the gear recipes on the
scripted backends; ``production`` runs every stage as a gear session on the workflow runner
(``recipes.SESSION_STAGE`` on ``sessions.sessions.GearSessions``, one per stage name: ``StageSessions``).
Production needs ``gears.data``::

    "gears": {"data": {"root": "gears", "gpus": 1,
                       "execution": {"images": {...}, "default_image": ...}}}

``root`` holds every gear's sessions, the runner workspace (its artifact cache holds the site's
checkpoints and every model the gears produce); ``execution`` names the images the Jobs run in, on a
worker through ComputeController (``GearExecution``: a gear session opens a container of each); ``gpus``
(optional) is how many GPUs the Jobs can use: a teacher whose training asks for more (``train.num_gpus``
or a ``train.gpu_ids`` entry) is refused before any Job runs.

``decision_overdue_seconds`` (optional, default ``DECISION_OVERDUE_SECONDS``) is how long a plan
may wait for the plan supervisor's decision after a gear stage ended before the user is told.

``execution.backend`` names the execution the config intends: ``docker``, the real one — the gear
Jobs run as Docker containers on the registered workers through ComputeController, which needs
``domain: production``; ``scripted``, the scenario playback for tests and demos, which needs its
``scenario`` and ``state``. A ``docker`` backend on another domain is refused rather than silently
scripted; a production domain on the scripted backend is an old config's spelling of the same real
execution and still reads.

The gateway injects its plan profile into ``vlm_endpoint``. Astra inherits its model, base URL and
credential variable. A gear Job using that credential can receive it for the configured URL.
Standalone callers can still provide a site default through ``llm_endpoint``.

On the scripted backend an attempt's first stage runs the scripted recipe's operation Jobs and
every later stage a scripted gear session (the scenario's ``sessions`` section; without it every
such stage fails with a reason, ``execution.fake.UNSCRIPTED_REASON``).
"""

import fcntl
import logging
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from khai.core.cv.defaults import GEARS
from khai.core.cv.defaults import load as load_cv_defaults
from khai.core.cv.resolved import method_choice
from khai.core.cv.workflows.declarations import Declarations
from khai.core.cv.workflows.declarations import install as install_declarations
from khai.core.errors import KhaiError, ValidationError
from khai.core.telemetry import TelemetryRecorder
from khai.harness.cv.context import ENDPOINT_PARAMS, CvContext
from khai.harness.cv.defaults import SiteDefaults
from khai.harness.cv.execution.fake import ScriptedExecution, ScriptedSessions
from khai.harness.cv.loop.plan_index import index_path
from khai.harness.cv.loop.records import StagePort, StagePorts
from khai.harness.cv.loop.service import DECISION_OVERDUE_SECONDS, CvService, ServicePorts
from khai.harness.cv.loop.store import LoopStore
from khai.harness.cv.offers import Offers
from khai.harness.cv.planner.model_catalog import CvModelCatalog
from khai.harness.cv.recipes import SCRIPTED_STAGE, SESSION_STAGE
from khai.harness.cv.registries.bindings import BindingCatalog, catalog_bindings
from khai.harness.cv.registries.models import ModelRegistry, catalog_specs
from khai.harness.cv.registries.tasks import TaskRegistry, default_tasks
from khai.harness.cv.registries.workflows import default_workflows
from khai.harness.cv.schema import merged, read_json, require_schema
from khai.harness.cv.sessions.records import SESSIONS_DIR
from khai.harness.cv.sessions.sessions import GearSessions
from khai.harness.cv.site import workers as readiness
from khai.harness.cv.site.placement import PLACEMENT_SCHEMA, WORKERS_SCHEMA, Worker, site_workers
from khai.harness.cv.site.site import JOBS_DIR, RUNNER_DIR, ExecutionSite
from khai.harness.cv.stores import STORES_SCHEMA, ContainerPaths, Stores
from khai.harness.logs import log_event

_LOGGER = logging.getLogger(__name__)

SCRIPTED_BACKEND = "scripted"
DOCKER_BACKEND = "docker"  # the real execution: the gear Jobs as Docker containers on the workers
SCRIPTED_DOMAIN = "scripted"
PRODUCTION_DOMAIN = "production"
EXECUTION_STATE = "execution.json"  # in the scripted backends' state folder: the operation Jobs
SESSIONS_STATE = "sessions.json"  # ... and the scripted gear sessions


# ``gears.data.execution``: how the gear Jobs run on a worker through ComputeController: the images
# and which one each operation uses, the worker (None: the first to register), the containers' user
# and /dev/shm size, the S3 location a worker that shares no folders with the gateway is checked
# against, the free space the worker's disk needs before a plan Project starts there
# (``min_free_gb``, in GB of 10^9 bytes), and how long a session's open containers stay warm for a
# resume after an answered decision (``warm_resume_seconds``). Job folders and the controller's
# journals are under ``<gears.data.root>/compute``.
COMPUTE_FOLDER = "compute"
DEFAULT_MIN_FREE_GB = 200.0


def work_root_owner(root: Path) -> str:
    """The ``uid:gid`` owning ``root`` (its nearest existing ancestor when ``root`` is not there
    yet): the default container user, so the Jobs' folders are readable by their owner."""
    path = root
    while not path.exists() and path != path.parent:
        path = path.parent
    info = path.stat()
    return f"{info.st_uid}:{info.st_gid}"
# How long a gear session's open containers stay warm for a resume after an answered decision
# (``cv/site/warm.py``): the worker re-check and the container opening are skipped within it.
DEFAULT_WARM_RESUME_SECONDS = 900.0
IMAGE_KEY = {"type": "string", "pattern": r"^[a-z][a-z0-9_]{0,63}$"}
PINNED_IMAGE = {"type": "string", "pattern": r"^[A-Za-z0-9][A-Za-z0-9._:/-]*@sha256:[0-9a-f]{64}$"}
OBJECT_PREFIX = {"type": "string", "pattern": r"^(s3|https?)://[^\s?#@]+/$"}  # an object URL prefix

EXECUTION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["images", "default_image"],
    "properties": {
        "images": {
            "type": "object",
            "minProperties": 1,
            "propertyNames": {"pattern": IMAGE_KEY["pattern"]},
            "additionalProperties": PINNED_IMAGE,
        },
        "default_image": IMAGE_KEY,
        "operation_images": {
            "type": "object",
            # a tie-break only: an operation two or more images offer (``Offers.configured``
            # refuses any other entry once the documents are there); which names the images
            # offer is a describe-document fact the schema cannot see
            "propertyNames": {"pattern": "^[a-z][a-z0-9_]*$"},
            "additionalProperties": IMAGE_KEY,
        },
        "worker_id": {"type": "string", "minLength": 1},
        "workers": WORKERS_SCHEMA,  # several labelled workers (``site.placement``), instead of worker_id
        "placement": PLACEMENT_SCHEMA,  # image key -> the labels a worker it runs on has
        "container_user": {"type": "string", "pattern": r"^[\w][\w.-]*(:[\w][\w.-]*)?$"},  # user[:group]
        "shm_size": {"type": "string", "pattern": r"^[1-9][0-9]*[bkmgBKMG]?$"},
        "transfers_url": OBJECT_PREFIX,
        "min_free_gb": {"type": "number", "minimum": 0},
        "warm_resume_seconds": {"type": "number", "minimum": 0},
    },
}


@dataclass(frozen=True)
class GearExecution:
    """The gear Jobs' ``images`` by key, the ``default_image`` and per-operation overrides, the
    ``worker_id`` (None: the first to register), the containers' ``container_user`` and ``shm_size``
    (None: the image's, Docker's), the ``root`` folder of the Job folders and journals, the
    ``transfers_url`` (an object URL prefix, ``s3://<bucket>/<prefix>/``) a worker that shares no
    folders with the gateway is checked against (None: no such check), and ``min_free_gb``, the GB
    (10^9 bytes) the disk of the worker's root folder must have free when a plan Project starts there
    (the worker's preflight check), and ``warm_resume_seconds``, how long a session's open
    containers stay warm for a resume after an answered decision (0: the worker is checked and
    the containers opened again every resume). ``workers`` (instead of ``worker_id``) are several
    labelled workers and ``placement`` the labels each image needs on the worker it runs on
    (``site.placement``)."""

    images: Mapping[str, str]
    default_image: str
    operation_images: Mapping[str, str] = field(default_factory=dict)
    worker_id: str | None = None
    container_user: str | None = None
    owner_user: str | None = None
    shm_size: str | None = None
    root: Path = Path(COMPUTE_FOLDER)
    transfers_url: str | None = None
    min_free_gb: float = DEFAULT_MIN_FREE_GB
    warm_resume_seconds: float = DEFAULT_WARM_RESUME_SECONDS
    workers: tuple[Worker, ...] = ()
    placement: Mapping[str, Mapping[str, str]] = field(default_factory=dict)

    def job_user(self) -> str | None:
        """The ``uid:gid`` (or ``user[:group]``) the Jobs' containers run as: ``container_user``
        when the site sets it, else the owner of the Jobs' work root (None: the image's)."""
        return self.container_user or self.owner_user

    def key_for(self, operation: str) -> str:
        """The image key of ``operation``: its override, else the default."""
        return self.operation_images.get(operation, self.default_image)

    def docker_options(self) -> dict[str, Any]:
        """The Docker options of the operation containers (``ContainerSpec.docker_options``)."""
        options = {"init": True, "user": self.job_user(), "shm_size": self.shm_size}
        return {name: value for name, value in options.items() if value is not None}


def gear_execution(section: Mapping[str, Any], root: Path = Path(COMPUTE_FOLDER)) -> GearExecution:
    """A schema-valid ``gears.data.execution`` section, its Job folders and journals under ``root``;
    ``invalid_config`` when it names an image key not in ``images``."""
    images, overrides = section["images"], section.get("operation_images", {})
    unknown = sorted({section["default_image"], *overrides.values()} - set(images))
    if unknown:
        raise ValidationError(
            "invalid_config",
            f"gears.data.execution names images not in 'images': {', '.join(unknown)}",
            {"unknown_images": unknown, "images": sorted(images)},
        )
    return GearExecution(
        images,
        section["default_image"],
        overrides,
        section.get("worker_id"),
        section.get("container_user"),
        work_root_owner(root),
        section.get("shm_size"),
        root,
        section.get("transfers_url"),
        float(section.get("min_free_gb", DEFAULT_MIN_FREE_GB)),
        float(section.get("warm_resume_seconds", DEFAULT_WARM_RESUME_SECONDS)),
        site_workers(section),
        {key: dict(labels) for key, labels in (section.get("placement") or {}).items()},
    )


# The config's ``gears.data`` section (and its deprecated ``data_gear`` name): this machine's
# ``root`` (the gears' sessions and the runner workspace), ``execution`` (the images and their
# routing, the worker, the containers' user and /dev/shm size, the transfers check's S3 location,
# the free disk space, the warm-resume window) and the optional ``gpus``/``gpu_model``.
GEAR_CONFIG_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["root", "execution"],
    "properties": {
        "root": {"type": "string"},
        "execution": EXECUTION_SCHEMA,
        "gpus": {"type": "integer", "minimum": 0},
        "gpu_model": {"type": "string"},
    },
}


CONFIG_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["db", "workspace", "site", "execution"],
    "properties": {
        "db": {"type": "string"},
        "workspace": {"type": "string"},
        "site": {"type": "string"},
        "defaults": {"type": "string"},
        "domain": {"enum": [SCRIPTED_DOMAIN, PRODUCTION_DOMAIN]},
        "decision_overdue_seconds": {"type": "number", "exclusiveMinimum": 0},
        "data_gear": {**GEAR_CONFIG_SCHEMA},  # deprecated: an old config's section, read as ``gears.data``
        # ``gears.<plug-in name>``: this machine's gear values — ``gears.data`` holds ``root`` (the
        # gears' sessions and the runner workspace), ``gpus`` and ``execution`` (the worker, the
        # containers' user and /dev/shm size, the transfers check's S3 location, the free disk
        # space, the warm-resume window, the images and their routing).
        "gears": {
            "type": "object",
            "additionalProperties": {"type": "object"},
            "properties": {"data": {**GEAR_CONFIG_SCHEMA}},
        },
        "execution": {
            "type": "object",
            "additionalProperties": False,
            "required": ["backend"],
            "properties": {
                "backend": {"enum": [SCRIPTED_BACKEND, DOCKER_BACKEND]},
                "scenario": {"type": "string"},
                "state": {"type": "string"},
            },
        },
    },
}


# The site file's optional ``gears.data`` section: this machine's values of the config's
# ``gears.data`` (``gpus``) and ``gears.data.execution`` (the worker, the containers' user and
# /dev/shm size, the transfers check's S3 location, the free disk space, the warm-resume window),
# over the config's own. The images and their routing stay the config's. An old file's ``data_gear``
# is the same section under its previous (deprecated) name.
SITE_EXECUTION_KEYS = (
    "worker_id",
    "container_user",
    "shm_size",
    "transfers_url",
    "min_free_gb",
    "warm_resume_seconds",
)
SITE_GEAR_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "gpus": CONFIG_SCHEMA["properties"]["data_gear"]["properties"]["gpus"],
        "execution": {
            "type": "object",
            "additionalProperties": False,
            "properties": {key: EXECUTION_SCHEMA["properties"][key] for key in SITE_EXECUTION_KEYS},
        },
    },
}


SITE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "bindings": {"type": "array", "items": {"type": "object"}},  # retired: only an empty list
        "cv_defaults": {"type": "object"},
        "stores": STORES_SCHEMA,
        "data_gear": SITE_GEAR_SCHEMA,  # deprecated: an old site file's section, read as ``gears.data``
        # ``gears.<plug-in name>``: this machine's values of the config's gear sections
        # (``gears.data``: ``gpus`` and the site-settable ``execution`` keys)
        "gears": {
            "type": "object",
            "additionalProperties": {"type": "object"},
            "properties": {"data": SITE_GEAR_SCHEMA},
        },
    },
}


@dataclass(frozen=True)
class SessionConfig:
    db: Path
    workspace: Path
    site: Path
    scenario: Path | None
    backend_state: Path | None
    defaults: Path | None = None
    domain: str = SCRIPTED_DOMAIN
    gear_root: Path | None = None
    gear_execution: GearExecution | None = None
    gpus: int | None = None
    gpu_model: str | None = None
    decision_overdue_seconds: float = DECISION_OVERDUE_SECONDS

    @classmethod
    def load(cls, path: Path, base: Path | None = None) -> "SessionConfig":
        """The config at ``path``, its relative paths resolved against ``base`` (default: the file's
        own folder). When the site file exists, its ``gears.data`` section overrides this machine's
        values of the config's ``gears.data`` (``SITE_GEAR_SCHEMA``)."""
        if not path.is_file():
            raise ValidationError("invalid_config", f"No khai.op config at {path}", {"path": str(path)})
        raw = read_json(path, "khai.op config")
        require_schema(CONFIG_SCHEMA, raw, "invalid_config", "The khai.op config is invalid")
        root = base if base is not None else path.parent
        site = root / raw["site"]
        execution = raw["execution"]
        backend, domain = execution["backend"], raw.get("domain", SCRIPTED_DOMAIN)
        if backend == SCRIPTED_BACKEND:
            missing = [key for key in ("scenario", "state") if key not in execution]
            if missing:
                raise ValidationError(
                    "invalid_config",
                    f"The scripted execution backend needs {', '.join(missing)}",
                )
        elif domain != PRODUCTION_DOMAIN:
            raise ValidationError(
                "invalid_config",
                "The docker execution backend runs the production domain",
            )
        gear = _with_site_values(_gear_section(raw, "The khai.op config", path), site)
        return cls(
            db=root / raw["db"],
            workspace=root / raw["workspace"],
            site=site,
            scenario=(root / execution["scenario"] if "scenario" in execution else None),
            backend_state=(root / execution["state"] if "state" in execution else None),
            defaults=root / raw["defaults"] if "defaults" in raw else None,
            domain=raw.get("domain", SCRIPTED_DOMAIN),
            gear_root=root / gear["root"] if gear else None,
            gear_execution=(
                gear_execution(gear["execution"], root / gear["root"] / COMPUTE_FOLDER) if gear else None
            ),
            gpus=gear.get("gpus") if gear else None,
            gpu_model=gear.get("gpu_model") if gear else None,
            decision_overdue_seconds=raw.get("decision_overdue_seconds", DECISION_OVERDUE_SECONDS),
        )


# The files whose deprecated ``data_gear`` section this process already warned about
# (``site.deprecated_key``).
_deprecated_files_warned: set[str] = set()


def _gear_section(
    raw: Mapping[str, Any], where: str, path: Path | None = None
) -> Mapping[str, Any] | None:
    """``raw``'s ``gears.data`` section — or its deprecated ``data_gear`` section's, mapped onto
    the new key and warned about once per file (``site.deprecated_key``). Both present with
    different values is refused (the old-and-new-key rule of the methods keys): ``where`` says
    which file it is."""
    old = raw.get("data_gear") if isinstance(raw, Mapping) else None
    gears = raw.get("gears") if isinstance(raw, Mapping) else None
    new = (gears or {}).get("data") if isinstance(gears, Mapping) else None
    if old is not None and new is not None and old != new:
        raise ValidationError(
            "invalid_config",
            f"{where} gives both 'data_gear' and 'gears.data' with different values",
        )
    if old is not None and new is None:
        file = str(path) if path is not None else where
        if file not in _deprecated_files_warned:
            _deprecated_files_warned.add(file)
            log_event(
                _LOGGER,
                "site.deprecated_key",
                level=logging.WARNING,
                file=file,
                key="data_gear",
                replacement="gears.data",
                message="rename 'data_gear' to 'gears.data'; the old key will be removed in a later release",
            )
    return new if new is not None else old


def _with_site_values(gear: Mapping[str, Any] | None, site: Path) -> dict[str, Any] | None:
    """The config's ``gears.data`` with the site file's ``gears.data`` values over it; a missing
    site file changes nothing (``load_site`` reports it). ``invalid_config`` for an invalid
    section."""
    if gear is None:
        return None
    if not site.is_file():
        return dict(gear)
    raw = read_json(site, "site")
    values = _gear_section(raw if isinstance(raw, Mapping) else {}, "The site", site) or {}
    require_schema(SITE_GEAR_SCHEMA, values, "invalid_config", "The site's gears.data section is invalid")
    merged = {**gear, "execution": {**gear["execution"], **values.get("execution", {})}}
    if "gpus" in values:
        merged["gpus"] = values["gpus"]
    return merged


def storage_paths(config: SessionConfig) -> dict[str, str]:
    """Where the CV service keeps its state, for the gateway's start line (``gateway.paths``):
    ``cv_database`` (the plans, their proposals, attempts and decisions), ``plans`` (each plan's
    folder: its ``plan.json`` record and its ``delivery``), ``site`` (the site file) and, with gears,
    ``jobs`` (each Job's folder: ``job.json``, ``inputs``, ``outputs``), ``runner`` (the runner's
    artifact cache, runs and step work) and ``gear_sessions`` (the gear sessions' records); the site's
    ``datasets`` and ``models`` stores when its file names them (a site file that cannot be read leaves
    them out: where the site is loaded says why)."""
    paths = {"cv_database": config.db, "plans": config.workspace, "site": config.site}
    if config.gear_execution is not None:
        paths["jobs"] = config.gear_execution.root / JOBS_DIR
    if config.gear_root is not None:
        paths["runner"] = config.gear_root / RUNNER_DIR
        paths["gear_sessions"] = config.gear_root / SESSIONS_DIR
    try:
        raw = read_json(config.site, "site")
        stores = Stores.load(raw["stores"], config.site.parent) if "stores" in raw else None
    except (KhaiError, KeyError, TypeError, OSError):
        stores = None
    if stores is not None:
        paths |= {"datasets": stores.data, "models": stores.models}
    return {name: str(path) for name, path in paths.items()}


@contextmanager
def service_session(
    config: SessionConfig,
    owner: str,
    compute: Any = None,
    model_store: Any = None,
    telemetry: TelemetryRecorder | None = None,
    llm_endpoint: Mapping[str, str] | None = None,
    log_dir: Path | None = None,
    vlm_check: Callable[[str, str], None] | None = None,
    vlm_endpoint: Mapping[str, str] | None = None,
    credentials: Mapping[str, str] | None = None,
    *,
    describe: bool = False,
) -> Iterator[CvService]:
    """``owner``'s service over the configured store and backends, under an exclusive file lock
    (``compute`` and ``model_store``: the composition root's injected providers; ``llm_endpoint`` and
    ``vlm_endpoint``: the gateway's LLM endpoint and its gap analysis' VLM endpoint,
    ``ENDPOINT_PARAMS``; ``credentials``: the API keys their gear Jobs get,
    ``ExecutionSite.credentials``; ``log_dir``: the gateway's log folder, which a diagnosis searches;
    ``vlm_check``: the check of a VLM model a request chooses, which a draft runs). ``describe``:
    fetch the describe documents of the configured images the store lacks before the site is
    loaded — a bound model is undescribed until then, and the load would refuse it
    ``unknown_model``. An image still without a document after the fetch fails
    ``undescribed_image`` naming it. Nothing is fetched without ``compute``, a ``gears.data``
    section or stores. With ``describe`` off and images still undescribed the site loads without
    its bindings: the actions that read no site models (``status``, ``queue``, ...) work before
    any describing action ran, and a read of a bound model fails ``unknown_model`` as for an
    unknown id."""
    config.db.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{config.db}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        store = LoopStore(config.db)
        try:
            offers = _site_offers(config)
            if describe and compute is not None and offers is not None and offers.undescribed:
                fetch = _offers_fetch(
                    config, load_site(config.site, bindings=False), compute
                )
                if fetch is not None:
                    offers = fetch()
                    offers.check_described()
            loaded = load_site(
                config.site,
                offers=offers,
                bindings=offers is None or not offers.undescribed,
                llm_endpoint=llm_endpoint,
                vlm_endpoint=vlm_endpoint,
            )
            context = replace(loaded, fetch_offers=_offers_fetch(config, loaded, compute))
            site = (
                gear_site(
                    config,
                    context,
                    compute,
                    model_store,
                    telemetry=telemetry,
                    credentials=credentials,
                )
                if config.domain == PRODUCTION_DOMAIN
                else None
            )
            ports = ServicePorts(
                store=store,
                stages=_stage_ports(
                    config, context, Providers(compute, model_store, telemetry, credentials), site
                ),
                context=context,
                defaults=SiteDefaults.load(config.defaults) if config.defaults else SiteDefaults(),
                decision_overdue_seconds=config.decision_overdue_seconds,
                telemetry=telemetry,
                log_dir=log_dir,
                session_records=(
                    config.gear_root / SESSIONS_DIR
                    if config.domain == PRODUCTION_DOMAIN and config.gear_root is not None
                    else None
                ),
                job_folders=(
                    config.gear_execution.root / JOBS_DIR
                    if config.domain == PRODUCTION_DOMAIN and config.gear_execution is not None
                    else None
                ),
                vlm_check=vlm_check,
                execution={
                    **_execution_facts(config, context, site),
                    "one_machine_per_plan": True,
                    "host_data_check": config.domain == PRODUCTION_DOMAIN,
                },
                plan_index=index_path(config.db),
            )
            yield CvService(ports, config.workspace, owner)
        finally:
            store.close()


def _execution_facts(
    config: SessionConfig, context: CvContext, site: "ExecutionSite | None"
) -> dict[str, Any]:
    """The catalog's execution facts from the registered workers' last readiness GPU reports
    (``workers.json`` under the execution root, ``site.workers``) — never the site's ``gears.data``
    ``gpus``/``gpu_model`` keys: those configure Job allocation only, and are kept readable for old
    site files (deprecated as catalog facts). Without a record, a production site asks its worker
    once; a worker it cannot ask leaves the facts unknown (an empty ``workers`` with the note)."""
    root = config.gear_execution.root if config.gear_execution is not None else None
    facts = (
        readiness.refresh(site)
        if site is not None and not readiness.recorded(root)
        else readiness.worker_facts(root)
    )
    if context.offers is not None:
        facts = {**facts, "hardware_profiles": context.offers.hardware_profiles()}
    return facts


def _site_offers(config: SessionConfig) -> "Offers | None":
    """The offers of ``config``'s configured images (its describe store), or None without a
    ``gears.data.execution`` section.
    """
    return Offers.configured(config.gear_execution) if config.gear_execution is not None else None


def _offers_fetch(
    config: SessionConfig, context: CvContext, compute: Any
) -> "Callable[[], Offers] | None":
    """How planning completes the offers when the describe store lacks a configured image's document
    (``CvContext.fetch_offers``): the gear site of ``config`` fetches what is missing on ``compute``
    (``ExecutionSite.fetch_describes_for_planning``, the site's one way to fill the store) and the store
    is read again. None when the service has nothing to run ``khai-op describe`` with — no
    ``compute``, no ``gears.data`` section, or no stores for the containers to mount: planning then
    fails ``undescribed_image``, which names the images and how to fetch their documents.
    """
    if compute is None or config.gear_execution is None or context.stores is None:
        return None

    def fetch() -> Offers:
        gear_site(config, context, compute).fetch_describes_for_planning()
        return Offers.configured(config.gear_execution)

    return fetch


def load_site(
    path: Path,
    offers: "Offers | None" = None,
    *,
    bindings: bool = True,
    llm_endpoint: Mapping[str, str] | None = None,
    vlm_endpoint: Mapping[str, str] | None = None,
) -> CvContext:
    """The site a khai.op config names: its bindings over the catalog models (the site's joined
    describe documents when ``offers`` is given, else the packaged catalog) and the CV defaults
    with the site's overrides, over ``llm_endpoint``'s (``endpoint_defaults``); ``invalid_config``
    for a malformed file, ``invalid_binding`` for a
    malformed binding. With ``offers`` the process's gear declarations become the site's
    (``_install_offered``), and the site's overrides of a gear's defaults (``cv_defaults.gears``)
    are checked against them (``_check_gear_overrides``). ``bindings=False`` loads the site's
    stores, defaults and registries without its bindings — the context the pre-load describe
    fetch runs on, whose bound models may still be undescribed.
    """
    raw = read_json(path, "site")
    require_schema(SITE_SCHEMA, raw, "invalid_config", "The site is invalid")
    if bindings and raw.get("bindings"):
        raise ValidationError(
            "invalid_config",
            f"{path} lists bindings, which are no longer read: the model catalog is the model"
            " configurations the gear images publish. Remove the bindings from the site file.",
            {"path": str(path)},
        )
    declared = _install_offered(offers) if offers is not None else None
    _check_endpoint(llm_endpoint)
    _check_endpoint(vlm_endpoint)
    defaults = load_cv_defaults(
        merged(
            endpoint_defaults(
                vlm_endpoint if vlm_endpoint is not None else llm_endpoint,
                offers.methods() if offers is not None else {},
            ),
            raw.get("cv_defaults") or {},
        )
    )
    if offers is not None:
        _check_method_overrides(raw.get("cv_defaults"), defaults, offers)
    if declared is not None:
        _check_gear_overrides(defaults, declared)
    tasks = TaskRegistry(offers=offers) if offers is not None else default_tasks()
    models = ModelRegistry(catalog_specs(offers=offers), defaults=defaults, tasks=tasks)
    resolved = catalog_bindings(models) if bindings else []
    stores = Stores.load(raw["stores"], path.parent) if "stores" in raw else None
    return CvContext(
        BindingCatalog(models, resolved, defaults=defaults),
        tasks=tasks,
        workflows=default_workflows(offers),
        defaults=defaults,
        stores=stores,
        offers=offers,
        llm_endpoint=dict(llm_endpoint) if llm_endpoint is not None else None,
        vlm_endpoint=dict(vlm_endpoint) if vlm_endpoint is not None else None,
    )


def endpoint_defaults(
    llm_endpoint: Mapping[str, str] | None, methods: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """CV defaults overrides that point every offered method whose default params name an LLM
    endpoint (``ENDPOINT_PARAMS``; ``methods``: ``Offers.methods()``) at ``llm_endpoint``; none
    without one. ``invalid_llm_endpoint`` when it is not those three params, each nonempty text
    (``_check_endpoint``)."""
    if llm_endpoint is None:
        return {}
    _check_endpoint(llm_endpoint)
    chosen: dict[str, dict[str, Any]] = {}
    for key, entry in (methods or {}).items():
        module, _, name = key.partition(".")
        params = (entry or {}).get("defaults")
        if isinstance(params, Mapping) and set(ENDPOINT_PARAMS) <= set(params):
            chosen.setdefault(module, {})[name] = dict(llm_endpoint)
    return {"methods": chosen}


def _check_endpoint(endpoint: Mapping[str, str] | None) -> None:
    """``invalid_llm_endpoint`` unless ``endpoint`` is None or exactly ``ENDPOINT_PARAMS``, each
    nonempty text."""
    if endpoint is not None and (
        set(endpoint) != set(ENDPOINT_PARAMS)
        or any(type(value) is not str or not value.strip() for value in endpoint.values())
    ):
        raise ValidationError(
            "invalid_llm_endpoint", f"An LLM endpoint is {', '.join(ENDPOINT_PARAMS)}, each nonempty text"
        )


def _install_offered(offers: Offers) -> Declarations | None:
    """Install the gear declarations of ``offers`` for the process (``Offers.declarations``) and
    return them (``None``: nothing was installed): the
    joined declarations of the configured images, which are none when every image is described
    and none declares a gear — a site that reloads after its last gear's image left the config
    lists no step type or workflow of that gear. While a configured image lacks its describe
    document nothing is installed and what the process holds stays: a partial catalog is worse
    than none, and planning refuses the request with ``undescribed_image`` until the document is
    fetched.
    """
    declared = offers.declarations()
    if declared is not None:
        install_declarations(declared)
    return declared


def _check_gear_overrides(defaults: Mapping[str, Any], declared: Declarations) -> None:
    """The site's ``cv_defaults.gears`` overrides checked against the installed gears
    (``Declarations.check_gear_overrides``): ``invalid_config`` naming the gear for an override
    of a gear no described image declares defaults for, and naming the gear, the key and the
    schema issue for a value the gear's ``defaults.schema`` refuses.
    """
    try:
        declared.check_gear_overrides(defaults[GEARS])
    except ValueError as error:
        raise ValidationError(
            "invalid_config", f"cv_defaults {error}", {"path": ["cv_defaults", GEARS]}
        ) from None


def _check_method_overrides(
    overrides: Mapping[str, Any] | None, defaults: Mapping[str, Any], offers: Offers
) -> None:
    """The site's ``cv_defaults.methods`` overrides checked against the described contracts
    (``Offers.methods()``): each module must be one a described image declares a method of
    (checked once every configured image is described; ``invalid_config`` naming the module and
    the described ones otherwise), and each named method's effective params must satisfy its
    schema (``invalid_config`` naming the method). A method no described contract declares keeps
    the built-in check ``load_cv_defaults`` already ran.
    """
    methods = offers.methods()
    for module, entry in ((overrides or {}).get("methods") or {}).items():
        if not offers.undescribed and module not in offers.modules():
            raise ValidationError(
                "invalid_config",
                f"cv_defaults methods.{module}: no described image declares a method of that"
                f" module (capabilities.methods); the modules described are {sorted(offers.modules())}",
                {"path": ["cv_defaults", "methods", module]},
            )
        for name in entry:
            if name == "default" or f"{module}.{name}" not in methods:
                continue
            try:
                method_choice(defaults, module, {"method": {"name": name}}, methods=methods)
            except ValidationError as error:
                raise ValidationError(
                    "invalid_config",
                    f"cv_defaults methods.{module}.{name}: {error.message}",
                    {"path": ["cv_defaults", "methods", module, name]},
                ) from None


def model_catalog(
    config_path: Path,
    base: Path | None = None,
    llm_endpoint: Mapping[str, str] | None = None,
    vlm_endpoint: Mapping[str, str] | None = None,
) -> CvModelCatalog:
    """The configured site's model catalog, outside any action session (``base``: as for
    ``SessionConfig.load``; ``llm_endpoint`` and ``vlm_endpoint``: as for ``service_session``)."""
    config = SessionConfig.load(config_path, base)
    return CvModelCatalog(
        load_site(
            config.site,
            offers=_site_offers(config),
            llm_endpoint=llm_endpoint,
            vlm_endpoint=vlm_endpoint,
        )
    )


def gear_site(
    config: SessionConfig,
    context: CvContext,
    compute: Any,
    model_store: Any = None,
    telemetry: TelemetryRecorder | None = None,
    credentials: Mapping[str, str] | None = None,
) -> ExecutionSite:
    """The site the gear sessions of ``config`` run on: its Jobs on ``compute`` (the composition root's
    ``RegisteredCompute``), mounting the site's stores; ``model_store``: the composition root's models
    store factory; ``credentials``: the API keys of the gateway's endpoints, by the variable holding
    each, with the base URL each may be sent to, which the Jobs that call one get
    (``ExecutionSite.credentials``). ``invalid_config`` without the ``data_gear`` section,
    ``compute_backend_unavailable`` without ``compute``, ``compute_mounts_need_stores`` when the site
    declares no stores.
    """
    if config.gear_root is None or config.gear_execution is None:
        raise ValidationError("invalid_config", "The production domain needs the gears.data section", {})
    if compute is None:
        raise ValidationError(
            "compute_backend_unavailable",
            "Gear Jobs run only through ComputeController: run the plans in the gateway with its"
            " worker listener enabled",
        )
    if context.stores is None:
        raise ValidationError(
            "compute_mounts_need_stores",
            "Gear Jobs mount the site's stores: declare stores in the khai-cv site file",
        )
    packs = tuple(context.host(key).binding.pack for key in context.bindings)
    paths = ContainerPaths.of(context.stores, context.defaults["packs"]["container"]["roots"], packs)
    store = model_store(context.stores.models, context.stores.sources) if model_store else None
    return ExecutionSite(
        context,
        config.gear_root,
        compute=compute,
        execution=config.gear_execution,
        paths=paths,
        gpus=config.gpus,
        model_store=store,
        telemetry=telemetry,
        credentials=dict(credentials or {}),
    )


@dataclass(frozen=True)
class Providers:
    """The composition root's injected providers: ``compute``, the models store factory, the
    telemetry recorder and ``credentials``, the API keys gear Jobs may get (``gear_site``)."""

    compute: Any
    model_store: Any = None
    telemetry: TelemetryRecorder | None = None
    credentials: Mapping[str, str] | None = None


class StageSessions:
    """The gear sessions of a site: one ``GearSessions`` per stage name a plan runs there, made
    when a stage of that name first needs it. A stage's name (the gear its workflow's steps belong
    to, else the workflow's id) is the key its sessions are filed under.
    """

    def __init__(self, site: ExecutionSite) -> None:
        self._site = site
        self._named: dict[str, GearSessions] = {}

    def named(self, name: str) -> GearSessions:
        """The sessions of the stages named ``name``."""
        if name not in self._named:
            self._named[name] = GearSessions(self._site, name)
        return self._named[name]


def session_ports(site: ExecutionSite) -> StagePorts:
    """Every stage of an attempt as a gear session on ``site``: the one session step, on the gear
    sessions of the stage's name."""
    sessions = StagePort(SESSION_STAGE, StageSessions(site).named)
    return StagePorts(first=sessions, following=sessions)


def _stage_ports(
    config: SessionConfig,
    context: CvContext,
    providers: Providers,
    site: "ExecutionSite | None" = None,
) -> StagePorts:
    """What an attempt's stages run. In production every stage is the one session step on the
    gear sessions of its name; else the first stage is the scripted recipe's operation Jobs and
    every later one the session step on the scripted sessions.
    """
    if config.domain == PRODUCTION_DOMAIN:
        site = site or gear_site(
            config,
            context,
            providers.compute,
            providers.model_store,
            telemetry=providers.telemetry,
            credentials=providers.credentials,
        )
        return session_ports(site)
    # a scripted domain on the scripted backend: ``load`` made both keys required
    assert config.scenario is not None and config.backend_state is not None
    scenario: Mapping[str, Any] = read_json(config.scenario, "scenario")
    state = config.backend_state
    state.mkdir(parents=True, exist_ok=True)
    task_profiles = {host.binding.model: host.binding.profile for host in context.bindings.values()}
    execution = ScriptedExecution(scenario, task_profiles, state / EXECUTION_STATE)
    return StagePorts(
        first=StagePort.shared(SCRIPTED_STAGE, execution),
        following=StagePort.shared(SESSION_STAGE, ScriptedSessions(scenario, state / SESSIONS_STATE)),
    )
