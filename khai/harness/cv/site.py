# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How a site is configured for computer vision: KHAI's own config file and the user's ``site.json``.

``CvConfig.load`` reads the config, a JSON file. Relative paths in it are resolved against the file's folder,
or against the folder that ``load`` is given (the gateway's working folder, for its built-in config)::

    {"db": "loop.sqlite", "workspace": "work", "site": "site.json", "defaults": "defaults.json",
     "domain": "production",
     "data_gear": {"root": "gears", "gpus": 1,
                   "execution": {"images": {...}, "default_image": ...}},
     "execution": {"backend": "scripted", "scenario": "scenario.json", "state": "jobs"}}

- ``data_gear``: ``root`` holds what the Jobs read and write; ``execution`` names the images that they run in
  and how their containers are made (``GearExecution``); ``gpus`` (optional) is how many GPUs they can use.
- ``defaults`` (optional): the site's task defaults, which complete a partial request (``cv/defaults.py``).
- ``decision_overdue_seconds`` (optional): how long a plan may wait for the plan supervisor's decision before
  the user is told.
- ``plans`` (optional): how the plans of a gateway run. ``segments`` (the default): the CV service runs them
  (``cv/loop/``). ``workflows``: the workflow engine does (``cv/plan/gateway.py``).
- ``domain`` and ``execution``: whether plans run on workers (``production``) or on the scripted backends of
  the tests (``scripted``, the default; ``cv/loop/session.py``).

``load_site`` reads ``site.json``, what a site says of itself (``CvContext``)::

    {"stores": {...}, "data_gear": {...}, "plans": "workflows",
     "skills": {"extra": ["my-skills"]},
     "images": {"label_check": "registry.example.com/label-check@sha256:<digest>"}}

- ``stores``: the site's dataset and model folders, and the model sources' local mirrors (``cv/stores.py``;
  the sources' keys are in the gateway's environment, not here).
- ``data_gear`` (optional): this machine's values of the config's ``data_gear``: ``gpus``, and the
  ``worker_id``, ``container_user``, ``shm_size``, ``transfers_url`` and ``min_free_gb`` of its execution.
- ``plans`` (optional): as in the config, over its value.
- ``skills`` and ``images`` (optional): what the site adds to KHAI's own skills and images
  (``cv/site_skills.py``). ``skills.extra`` names folders with skills; a relative one is in the folder of the
  site file. ``images`` has the images of their steps by the name that a step card uses. Only plans that run
  as workflows can use them.

The models are not the site's: the catalog is KHAI's built-in model configurations
(``khai/core/cv/config/models``), one binding for each model with its id. The CV defaults are KHAI's own too
(``khai.core.cv.defaults``), and a plan's request chooses its methods. So a site file that still has
``bindings`` or ``cv_defaults`` is refused (``invalid_config``); an empty list of bindings, as onboarding once
wrote, is accepted.

The gateway's own servers come from its settings (``/model``): the vision model and its key
(``vlm_endpoint``), and the services that make synthetic data (``sdg_endpoint``). A caller without a gateway
can name one for all methods (``llm_endpoint``).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from khai.core.cv.defaults import load as load_cv_defaults
from khai.core.cv.vocab import Operation
from khai.core.errors import KhaiError, ValidationError
from khai.core.workflow.names import IMAGE_NAME
from khai.harness.cv.context import ENDPOINT_PARAMS, CvContext
from khai.harness.cv.planner.model_catalog import CvModelCatalog
from khai.harness.cv.registries.bindings import BindingCatalog, catalog_bindings
from khai.harness.cv.registries.models import ModelRegistry, catalog_specs
from khai.harness.cv.schema import read_json, require_schema
from khai.harness.cv.stores import STORES_SCHEMA, Stores

SCRIPTED_BACKEND = "scripted"
SCRIPTED_DOMAIN = "scripted"
PRODUCTION_DOMAIN = "production"
DECISION_OVERDUE_SECONDS = 600.0
SEGMENTS, WORKFLOWS = "segments", "workflows"  # how the plans of a gateway run
_PLANS_SCHEMA = {"enum": [SEGMENTS, WORKFLOWS]}

# ``data_gear.execution``: how the gear Jobs run on a worker through ComputeController: the images and
# which one each operation uses, the worker (None: the first to register), the containers' user and
# /dev/shm size, the S3 location a worker that shares no folders with the gateway is checked against,
# and the free space the worker's disk needs before a plan Project starts there (``min_free_gb``, in
# GB of 10^9 bytes). Job folders and the controller's journals are under ``<data_gear.root>/compute``.
COMPUTE_FOLDER = "compute"
DEFAULT_MIN_FREE_GB = 200.0
IMAGE_KEY = {"type": "string", "pattern": f"^{IMAGE_NAME}$"}
PINNED_IMAGE = {"type": "string", "pattern": r"^[A-Za-z0-9][A-Za-z0-9._:/-]*@sha256:[0-9a-f]{64}$"}
OBJECT_PREFIX = {"type": "string", "pattern": r"^(s3|https?)://[^\s?#@]+/$"}  # an object URL prefix
_IMAGES_SCHEMA = {  # images by name
    "type": "object",
    "propertyNames": {"pattern": IMAGE_KEY["pattern"]},
    "additionalProperties": PINNED_IMAGE,
}

EXECUTION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["images", "default_image"],
    "properties": {
        "images": {**_IMAGES_SCHEMA, "minProperties": 1},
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
        "plans": _PLANS_SCHEMA,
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
        "plans": _PLANS_SCHEMA,
        "skills": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "extra": {"type": "array", "items": {"type": "string", "minLength": 1}, "uniqueItems": True}
            },
        },
        "images": _IMAGES_SCHEMA,
    },
}
_READ_BY_CONFIG = ("plans", "data_gear", "skills", "images")  # the sections that ``CvConfig`` reads
DERIVED_DIR = "derived"  # beside the site file: the one folder that the scripts of agents may change


@dataclass(frozen=True)
class CvConfig:
    """KHAI's CV config with this machine's values from the site file (see the module docstring).
    ``skill_folders``, ``images``: what the site adds to KHAI's own skills and images."""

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
    plans: str = SEGMENTS
    skill_folders: tuple[Path, ...] = ()
    images: Mapping[str, str] = field(default_factory=dict)

    @property
    def derived(self) -> Path:
        """The one folder that the scripts of agents may change, with its links followed."""
        return self.site.parent.resolve() / DERIVED_DIR

    @classmethod
    def load(cls, path: Path, base: Path | None = None) -> "CvConfig":
        """The config at ``path``, its relative paths resolved against ``base`` (default: the file's
        own folder). When the site file exists, its ``plans`` and this machine's values in its ``data_gear``
        section (``SITE_DATA_GEAR_SCHEMA``) go over the config's, and its ``skills`` and ``images`` come on
        top."""
        if not path.is_file():
            raise ValidationError("invalid_config", f"No khai.op config at {path}", {"path": str(path)})
        raw = read_json(path, "khai.op config")
        require_schema(CONFIG_SCHEMA, raw, "invalid_config", "The khai.op config is invalid")
        root = base if base is not None else path.parent
        site = root / raw["site"]
        execution = raw["execution"]
        machine = _site_values(site)
        gear = _with_site_values(raw.get("data_gear"), machine.get("data_gear", {}))
        plans = machine.get("plans", raw.get("plans", SEGMENTS))
        own = {"skills": machine.get("skills", {}).get("extra", ()), "images": machine.get("images", {})}
        if plans != WORKFLOWS and any(own.values()):
            _refuse_unused(site, [name for name, value in own.items() if value])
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
            plans=plans,
            skill_folders=tuple(site.parent / folder for folder in own["skills"]),
            images=own["images"],
        )


def _site_values(site: Path) -> dict[str, Any]:
    """What the site file says about the config's own settings (``_READ_BY_CONFIG``). A missing file says
    nothing (``load_site`` reports it). ``invalid_config`` for a wrong value."""
    if not site.is_file():
        return {}
    raw = read_json(site, "site")
    names = {name: SITE_SCHEMA["properties"][name] for name in _READ_BY_CONFIG}
    values = {name: raw[name] for name in names if name in raw} if isinstance(raw, Mapping) else {}
    for name, value in values.items():
        require_schema(names[name], value, "invalid_config", f"{name} in {site} is invalid")
    return values


def _refuse_unused(site: Path, unused: Sequence[str]) -> None:
    """``invalid_config``: the site file has settings that plans in segments cannot use."""
    raise ValidationError(
        "invalid_config",
        f"Only plans that run as workflows can use {' and '.join(unused)} in {site}. Write"
        f' "plans": "{WORKFLOWS}" in it too, or remove {"them" if len(unused) > 1 else "that section"}',
        {"path": str(site)},
    )


def _with_site_values(gear: Mapping[str, Any] | None, values: Mapping[str, Any]) -> dict[str, Any] | None:
    """The config's ``data_gear`` with the ``values`` of the site file over it."""
    if gear is None:
        return None
    merged = {**gear, "execution": {**gear["execution"], **values.get("execution", {})}}
    if "gpus" in values:
        merged["gpus"] = values["gpus"]
    return merged


def load_site(
    path: Path,
    llm_endpoint: Mapping[str, str] | None = None,
    vlm_endpoint: Mapping[str, str] | None = None,
    sdg_endpoint: Mapping[str, Any] | None = None,
) -> CvContext:
    """The site of the site file at ``path``, with the gateway's servers as they are now (``site_context``).
    ``invalid_config`` for a file that is wrong, or that still lists bindings or ``cv_defaults``."""
    return site_context(site_stores(path), llm_endpoint, vlm_endpoint, sdg_endpoint)


def site_stores(path: Path) -> Stores | None:
    """The stores that the site file at ``path`` names; None when it names none. ``invalid_config`` as for
    ``load_site``."""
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
    return Stores.load(raw["stores"], path.parent) if "stores" in raw else None


def store_paths(site: Path) -> dict[str, Path]:
    """Where the stores of the site file at ``site`` are, for a gateway that lists its folders: ``datasets``
    and ``models``. Nothing for a file that names none or cannot be read; ``load_site`` says why."""
    try:
        raw = read_json(site, "site")
        stores = Stores.load(raw["stores"], site.parent) if "stores" in raw else None
    except (KhaiError, KeyError, TypeError, OSError):
        stores = None
    return {"datasets": stores.data, "models": stores.models} if stores else {}


def site_context(
    stores: Stores | None,
    llm_endpoint: Mapping[str, str] | None = None,
    vlm_endpoint: Mapping[str, str] | None = None,
    sdg_endpoint: Mapping[str, Any] | None = None,
) -> CvContext:
    """A site with these ``stores`` and servers: the model catalog's bindings (``catalog_bindings``: one for
    each built-in model) and KHAI's CV defaults over the vision model's endpoint, else over ``llm_endpoint``
    (``endpoint_defaults``). ``invalid_llm_endpoint`` for an endpoint that is not ``ENDPOINT_PARAMS``."""
    _check_endpoint(llm_endpoint)
    defaults = load_cv_defaults(endpoint_defaults(vlm_endpoint if vlm_endpoint is not None else llm_endpoint))
    models = ModelRegistry(catalog_specs(), defaults=defaults)
    catalog = BindingCatalog(models, catalog_bindings(models), defaults=defaults)
    return CvContext(
        catalog,
        defaults=defaults,
        stores=stores,
        llm_endpoint=dict(llm_endpoint) if llm_endpoint is not None else None,
        vlm_endpoint=dict(vlm_endpoint) if vlm_endpoint is not None else None,
        sdg_endpoint=dict(sdg_endpoint) if sdg_endpoint is not None else None,
    )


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
    """The model catalog of the site that the config at ``config_path`` names (``base``: see
    ``CvConfig.load``; the endpoints: see ``load_site``)."""
    return CvModelCatalog(load_site(CvConfig.load(config_path, base).site, llm_endpoint, vlm_endpoint))


__all__ = [
    "COMPUTE_FOLDER",
    "CvConfig",
    "DECISION_OVERDUE_SECONDS",
    "DERIVED_DIR",
    "GearExecution",
    "PRODUCTION_DOMAIN",
    "SCRIPTED_DOMAIN",
    "endpoint_defaults",
    "gear_execution",
    "load_site",
    "model_catalog",
    "site_context",
    "site_stores",
]
