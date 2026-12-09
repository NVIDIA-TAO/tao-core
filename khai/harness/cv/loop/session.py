# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Configuration and the locked service session each khai.op action runs in (``run_action``).

The config is a JSON file; relative paths in it are resolved against the file's directory, or against
the folder ``SessionConfig.load`` is given (the gateway's working folder for its built-in config)::

    {"db": "loop.sqlite", "workspace": "work", "site": "site.json", "defaults": "defaults.json",
     "execution": {"backend": "scripted", "scenario": "scenario.json", "state": "jobs"}}

``site`` is the site the loop plans against (``CvContext``)::

    {"stores": {...}, "data_gear": {...}}

The models the loop plans with are not the site's: the model catalog is khai's built-in model
configurations (``khai/core/cv/config/models``), one binding per model with its id
(``registries.bindings.catalog_bindings``). A site file that still lists ``bindings`` is refused
(``invalid_config``); an empty list, as onboarding wrote before, is accepted.
The CV defaults are khai's own (``khai.core.cv.defaults``) and a plan's request chooses its methods
(``methods``): a site file that still has ``cv_defaults`` is refused (``invalid_config``).
``stores`` (optional) are the site's dataset and model stores and the model sources' local mirrors
(``cv/stores.py``; the sources' keys are the gateway's environment's, not the site's);
``data_gear`` (optional) holds this machine's values of the config's ``data_gear``: ``gpus`` and the
execution's ``worker_id``, ``container_user``, ``shm_size``, ``transfers_url`` and ``min_free_gb``
(``SITE_DATA_GEAR_SCHEMA``).
``defaults`` is optional: the site's task defaults that complete partial TaskSpecs
(``cv/defaults.py``). ``domain`` is optional: ``scripted`` (default) runs the gear recipes on the
scripted backends; ``production`` runs the Data Gear and the Model Gear as sessions on the workflow
runner (``DataGearSessions``, ``ModelGearSessions``). Production needs ``data_gear``::

    "data_gear": {"root": "gears", "gpus": 1,
                  "execution": {"images": {...}, "default_image": ...}}

``root`` holds both gears' sessions, the runner workspace (its artifact cache holds the site's
checkpoints and every model the gears produce); ``execution`` names the images the Jobs run in, on a
worker through ComputeController (``GearExecution``: a gear session opens a container of each); ``gpus``
(optional) is how many GPUs the Jobs can use: a teacher whose training asks for more (``train.num_gpus``
or a ``train.gpu_ids`` entry) is refused before any Job runs.

``decision_overdue_seconds`` (optional, default ``DECISION_OVERDUE_SECONDS``) is how long a plan
may wait for the plan supervisor's decision after a gear stage ended before the user is told.

The gateway injects its plan profile into ``vlm_endpoint``. Astra inherits its model, base URL and
credential variable. A gear Job using that credential can receive it for the configured URL.
Standalone callers can still provide a site default through ``llm_endpoint``.

Only the scripted backend exists; the session refuses any other rather than pretending to train.
The Model Gear is scripted when the scenario has a ``model_gear`` section, otherwise it is the
placeholder that fails every request.
"""

import fcntl
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from khai.core.cv.container import ExecutionPort
from khai.core.cv.defaults import load as load_cv_defaults
from khai.core.cv.vocab import Operation
from khai.core.errors import KhaiError, ValidationError
from khai.core.telemetry import TelemetryRecorder
from khai.harness.cv.context import ENDPOINT_PARAMS, CvContext
from khai.harness.cv.data_gear import DATA_GEAR_STEPS, DataGearSessions
from khai.harness.cv.defaults import SiteDefaults
from khai.harness.cv.execution.fake import ScriptedExecution, ScriptedModelGear
from khai.harness.cv.execution.model_gear import UnavailableModelGear
from khai.harness.cv.gear_session import JOBS_DIR, RUNNER_DIR, SESSIONS_DIR, GearSite, routes
from khai.harness.cv.loop.plan_index import index_path
from khai.harness.cv.loop.service import DECISION_OVERDUE_SECONDS, CvService, ServicePorts
from khai.harness.cv.loop.store import LoopStore
from khai.harness.cv.model_gear import MODEL_GEAR_STEPS, ModelGearSessions
from khai.harness.cv.planner.model_catalog import CvModelCatalog
from khai.harness.cv.recipes import STAGES
from khai.harness.cv.registries.bindings import BindingCatalog, catalog_bindings
from khai.harness.cv.registries.models import ModelRegistry, catalog_specs
from khai.harness.cv.schema import read_json, require_schema
from khai.harness.cv.stores import STORES_SCHEMA, ContainerPaths, Stores
from khai.harness.cv.targets import Gear

SCRIPTED_BACKEND = "scripted"
SCRIPTED_DOMAIN = "scripted"
PRODUCTION_DOMAIN = "production"
PRODUCTION_STAGES = {Gear.DATA: DATA_GEAR_STEPS, Gear.MODEL: MODEL_GEAR_STEPS}

# ``data_gear.execution``: how the gear Jobs run on a worker through ComputeController: the images and
# which one each operation uses, the worker (None: the first to register), the containers' user and
# /dev/shm size, the S3 location a worker that shares no folders with the gateway is checked against,
# and the free space the worker's disk needs before a plan Project starts there (``min_free_gb``, in
# GB of 10^9 bytes). Job folders and the controller's journals are under ``<data_gear.root>/compute``.
COMPUTE_FOLDER = "compute"
DEFAULT_MIN_FREE_GB = 200.0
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
            "propertyNames": {"enum": list(Operation.values())},
            "additionalProperties": IMAGE_KEY,
        },
        "worker_id": {"type": "string", "minLength": 1},
        "container_user": {"type": "string", "pattern": r"^[\w][\w.-]*(:[\w][\w.-]*)?$"},  # user[:group]
        "shm_size": {"type": "string", "pattern": r"^[1-9][0-9]*[bkmgBKMG]?$"},
        "transfers_url": OBJECT_PREFIX,
        "min_free_gb": {"type": "number", "minimum": 0},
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
    (the worker's preflight check)."""

    images: Mapping[str, str]
    default_image: str
    operation_images: Mapping[str, str] = field(default_factory=dict)
    worker_id: str | None = None
    container_user: str | None = None
    shm_size: str | None = None
    root: Path = Path(COMPUTE_FOLDER)
    transfers_url: str | None = None
    min_free_gb: float = DEFAULT_MIN_FREE_GB

    def key_for(self, operation: str) -> str:
        """The image key of ``operation``: its override, else the default."""
        return self.operation_images.get(operation, self.default_image)

    def docker_options(self) -> dict[str, Any]:
        """The Docker options of the operation containers (``ContainerSpec.docker_options``)."""
        options = {"init": True, "user": self.container_user, "shm_size": self.shm_size}
        return {name: value for name, value in options.items() if value is not None}


def gear_execution(section: Mapping[str, Any], root: Path = Path(COMPUTE_FOLDER)) -> GearExecution:
    """A schema-valid ``data_gear.execution`` section, its Job folders and journals under ``root``;
    ``invalid_config`` when it names an image key not in ``images``."""
    images, overrides = section["images"], section.get("operation_images", {})
    unknown = sorted({section["default_image"], *overrides.values()} - set(images))
    if unknown:
        raise ValidationError(
            "invalid_config",
            f"data_gear.execution names images not in 'images': {', '.join(unknown)}",
            {"unknown_images": unknown, "images": sorted(images)},
        )
    return GearExecution(
        images,
        section["default_image"],
        overrides,
        section.get("worker_id"),
        section.get("container_user"),
        section.get("shm_size"),
        root,
        section.get("transfers_url"),
        float(section.get("min_free_gb", DEFAULT_MIN_FREE_GB)),
    )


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
        "data_gear": {
            "type": "object",
            "additionalProperties": False,
            "required": ["root", "execution"],
            "properties": {
                "root": {"type": "string"},
                "execution": EXECUTION_SCHEMA,
                "gpus": {"type": "integer", "minimum": 0},
            },
        },
        "execution": {
            "type": "object",
            "additionalProperties": False,
            "required": ["backend", "scenario", "state"],
            "properties": {
                "backend": {"const": SCRIPTED_BACKEND},
                "scenario": {"type": "string"},
                "state": {"type": "string"},
            },
        },
    },
}


# The site file's optional ``data_gear`` section: this machine's values of the config's ``data_gear``
# (``gpus``) and ``data_gear.execution`` (the worker, the containers' user and /dev/shm size, the
# transfers check's S3 location, the free disk space), over the config's own. The images and their
# routing stay the config's.
SITE_EXECUTION_KEYS = ("worker_id", "container_user", "shm_size", "transfers_url", "min_free_gb")
SITE_DATA_GEAR_SCHEMA = {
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
        "stores": STORES_SCHEMA,
        "data_gear": SITE_DATA_GEAR_SCHEMA,
        # The site's layer of the CV knowledge registry (a directory, relative to the site file) and its
        # licence
        # policy: planner.knowledge in the CV defaults.
        "knowledge": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "registry_dir": {"type": "string", "minLength": 1},
                "licences": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "allowed": {
                            "type": ["array", "null"],
                            "items": {"type": "string", "minLength": 1},
                            "minItems": 1,
                        },
                        "require_known": {"type": "boolean"},
                    },
                },
            },
        },
    },
}


@dataclass(frozen=True)
class SessionConfig:
    db: Path
    workspace: Path
    site: Path
    scenario: Path
    backend_state: Path
    defaults: Path | None = None
    domain: str = SCRIPTED_DOMAIN
    data_gear_root: Path | None = None
    gear_execution: GearExecution | None = None
    gpus: int | None = None
    decision_overdue_seconds: float = DECISION_OVERDUE_SECONDS

    @classmethod
    def load(cls, path: Path, base: Path | None = None) -> "SessionConfig":
        """The config at ``path``, its relative paths resolved against ``base`` (default: the file's
        own folder). When the site file exists, its ``data_gear`` section overrides this machine's
        values of the config's ``data_gear`` (``SITE_DATA_GEAR_SCHEMA``)."""
        if not path.is_file():
            raise ValidationError("invalid_config", f"No khai.op config at {path}", {"path": str(path)})
        raw = read_json(path, "khai.op config")
        require_schema(CONFIG_SCHEMA, raw, "invalid_config", "The khai.op config is invalid")
        root = base if base is not None else path.parent
        site = root / raw["site"]
        execution = raw["execution"]
        gear = _with_site_values(raw.get("data_gear"), site)
        return cls(
            db=root / raw["db"],
            workspace=root / raw["workspace"],
            site=site,
            scenario=root / execution["scenario"],
            backend_state=root / execution["state"],
            defaults=root / raw["defaults"] if "defaults" in raw else None,
            domain=raw.get("domain", SCRIPTED_DOMAIN),
            data_gear_root=root / gear["root"] if gear else None,
            gear_execution=(
                gear_execution(gear["execution"], root / gear["root"] / COMPUTE_FOLDER) if gear else None
            ),
            gpus=gear.get("gpus") if gear else None,
            decision_overdue_seconds=raw.get("decision_overdue_seconds", DECISION_OVERDUE_SECONDS),
        )


def _with_site_values(gear: Mapping[str, Any] | None, site: Path) -> dict[str, Any] | None:
    """The config's ``data_gear`` with the site file's ``data_gear`` values over it; a missing site
    file changes nothing (``load_site`` reports it). ``invalid_config`` for an invalid section."""
    if gear is None:
        return None
    if not site.is_file():
        return dict(gear)
    raw = read_json(site, "site")
    values = raw.get("data_gear", {}) if isinstance(raw, Mapping) else {}
    require_schema(SITE_DATA_GEAR_SCHEMA, values, "invalid_config", "The site's data_gear section is invalid")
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
    if config.data_gear_root is not None:
        paths["runner"] = config.data_gear_root / RUNNER_DIR
        paths["gear_sessions"] = config.data_gear_root / SESSIONS_DIR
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
) -> Iterator[CvService]:
    """``owner``'s service over the configured store and backends, under an exclusive file lock
    (``compute`` and ``model_store``: the composition root's injected providers; ``llm_endpoint`` and
    ``vlm_endpoint``: the gateway's LLM endpoint and its gap analysis' VLM endpoint,
    ``ENDPOINT_PARAMS``; ``credentials``: the API keys their gear Jobs get, ``GearSite.credentials``;
    ``log_dir``: the gateway's log folder, which a diagnosis searches; ``vlm_check``: the check of a
    VLM model a request chooses, which a draft runs)."""
    config.db.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{config.db}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        store = LoopStore(config.db)
        try:
            context = load_site(config.site, llm_endpoint, vlm_endpoint)
            execution, model_gear = _backends(config, context, compute, model_store, telemetry, credentials)
            ports = ServicePorts(
                store=store,
                execution=execution,
                model_gear=model_gear,
                context=context,
                defaults=SiteDefaults.load(config.defaults) if config.defaults else SiteDefaults(),
                stages=PRODUCTION_STAGES if config.domain == PRODUCTION_DOMAIN else STAGES,
                decision_overdue_seconds=config.decision_overdue_seconds,
                telemetry=telemetry,
                log_dir=log_dir,
                session_records=(
                    config.data_gear_root / SESSIONS_DIR
                    if config.domain == PRODUCTION_DOMAIN and config.data_gear_root is not None
                    else None
                ),
                job_folders=(
                    config.gear_execution.root / JOBS_DIR
                    if config.domain == PRODUCTION_DOMAIN and config.gear_execution is not None
                    else None
                ),
                vlm_check=vlm_check,
                # a compute over several workers lists them, with their GPUs: drafts check the GPU type
                workers=compute.workers if routes(compute) else None,
                plan_index=index_path(config.db),
            )
            yield CvService(ports, config.workspace, owner)
        finally:
            store.close()


def load_site(
    path: Path, llm_endpoint: Mapping[str, str] | None = None, vlm_endpoint: Mapping[str, str] | None = None
) -> CvContext:
    """The site a khai.op config names: the model catalog's bindings (``catalog_bindings``: one per
    built-in model), khai's CV defaults over ``vlm_endpoint``'s, else ``llm_endpoint``'s
    (``endpoint_defaults``), both endpoints (``CvContext.llm_endpoint``, ``CvContext.vlm_endpoint``)
    and the site's stores. ``invalid_config`` for a malformed file or one that still lists bindings or
    ``cv_defaults``; ``invalid_llm_endpoint`` for an endpoint that is not ``ENDPOINT_PARAMS``.
    """
    raw = read_json(path, "site")
    if isinstance(raw, Mapping) and "cv_defaults" in raw:
        raise ValidationError(
            "invalid_config",
            f"{path} has cv_defaults, which are no longer read: the CV defaults are khai's"
            " (khai/core/cv/defaults.py) and a plan's request chooses its methods. Remove cv_defaults"
            " from the site file.",
            {"path": str(path)},
        )
    require_schema(SITE_SCHEMA, raw, "invalid_config", "The site is invalid")
    if raw.get("bindings"):
        raise ValidationError(
            "invalid_config",
            f"{path} lists bindings, which are no longer read: the model catalog is khai's built-in model"
            " configurations (khai/core/cv/config/models). Remove the bindings from the site file.",
            {"path": str(path)},
        )
    _check_endpoint(llm_endpoint)
    overrides = endpoint_defaults(vlm_endpoint if vlm_endpoint is not None else llm_endpoint)
    if "knowledge" in raw:
        knowledge = dict(raw["knowledge"])
        if "registry_dir" in knowledge:
            knowledge["registry_dir"] = str(path.parent / knowledge["registry_dir"])
        overrides = {**overrides, "planner": {"knowledge": knowledge}}
    defaults = load_cv_defaults(overrides)
    models = ModelRegistry(catalog_specs(), defaults=defaults)
    stores = Stores.load(raw["stores"], path.parent) if "stores" in raw else None
    catalog = BindingCatalog(models, catalog_bindings(models), defaults=defaults)
    context = CvContext(
        catalog,
        defaults=defaults,
        stores=stores,
        llm_endpoint=dict(llm_endpoint) if llm_endpoint is not None else None,
        vlm_endpoint=dict(vlm_endpoint) if vlm_endpoint is not None else None,
    )
    try:
        context.registry()  # a broken knowledge registry fails here, not in the middle of a plan
    except ValueError as error:
        raise ValidationError("invalid_config", f"{path}: {error}", {"path": str(path)}) from None
    return context


def endpoint_defaults(llm_endpoint: Mapping[str, str] | None) -> dict[str, Any]:
    """CV defaults overrides that point every method whose params name an LLM endpoint
    (``ENDPOINT_PARAMS``) at ``llm_endpoint``; none without one. ``invalid_llm_endpoint`` when it is
    not those three params, each nonempty text (``_check_endpoint``)."""
    if llm_endpoint is None:
        return {}
    _check_endpoint(llm_endpoint)
    methods = {
        module: {
            name: dict(llm_endpoint)
            for name, params in entry.items()
            if isinstance(params, Mapping) and set(ENDPOINT_PARAMS) <= set(params)
        }
        for module, entry in load_cv_defaults()["methods"].items()
    }
    return {"methods": {module: chosen for module, chosen in methods.items() if chosen}}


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


def model_catalog(
    config_path: Path,
    base: Path | None = None,
    llm_endpoint: Mapping[str, str] | None = None,
    vlm_endpoint: Mapping[str, str] | None = None,
) -> CvModelCatalog:
    """The configured site's model catalog, outside any action session (``base``: as for
    ``SessionConfig.load``; ``llm_endpoint`` and ``vlm_endpoint``: as for ``service_session``)."""
    return CvModelCatalog(load_site(SessionConfig.load(config_path, base).site, llm_endpoint, vlm_endpoint))


def gear_site(
    config: SessionConfig,
    context: CvContext,
    compute: Any,
    model_store: Any = None,
    telemetry: TelemetryRecorder | None = None,
    credentials: Mapping[str, str] | None = None,
) -> GearSite:
    """The site the gear sessions of ``config`` run on: its Jobs on ``compute`` (the composition root's
    ``RegisteredCompute``), mounting the site's stores; ``model_store``: the composition root's models
    store factory; ``credentials``: the API keys of the gateway's endpoints, by the variable holding
    each, with the base URL each may be sent to, which the Jobs that call one get
    (``GearSite.credentials``). ``invalid_config`` without the ``data_gear`` section,
    ``compute_backend_unavailable`` without ``compute``, ``compute_mounts_need_stores`` when the site
    declares no stores.
    """
    if config.data_gear_root is None or config.gear_execution is None:
        raise ValidationError("invalid_config", "The production domain needs the data_gear section", {})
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
    return GearSite(
        context,
        config.data_gear_root,
        compute=compute,
        execution=config.gear_execution,
        paths=paths,
        gpus=config.gpus,
        model_store=store,
        telemetry=telemetry,
        credentials=dict(credentials or {}),
    )


def _backends(
    config: SessionConfig,
    context: CvContext,
    compute: Any,
    model_store: Any = None,
    telemetry: TelemetryRecorder | None = None,
    credentials: Mapping[str, str] | None = None,
) -> tuple[ExecutionPort, ExecutionPort]:
    """Data Gear and Model Gear backends: the gear sessions in production, else scripted."""
    if config.domain == PRODUCTION_DOMAIN:
        site = gear_site(config, context, compute, model_store, telemetry=telemetry, credentials=credentials)
        return DataGearSessions(site), ModelGearSessions(site)
    scenario: Mapping[str, Any] = read_json(config.scenario, "scenario")
    config.backend_state.mkdir(parents=True, exist_ok=True)
    task_profiles = {host.binding.model: host.binding.profile for host in context.bindings.values()}
    execution = ScriptedExecution(scenario, task_profiles, config.backend_state / "execution.json")
    if "model_gear" not in scenario:
        return execution, UnavailableModelGear()
    return execution, ScriptedModelGear(scenario, config.backend_state / "model_gear.json")
