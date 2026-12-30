# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How a site is configured for computer vision: KHAI's own values, and what the site says in ``site.json``.

``CvConfig.load`` gives both for the gateway whose working folder (``KHAI_WORK_DIR``) it is told. KHAI's own
values are in this module, and there is no file for them: where the plans keep their files in the working
folder, and how the containers of steps are made (``GearExecution``).

``site.json`` in the working folder is optional. A site writes it only for what is different there::

    {"stores": {"data": {"backend": "local", "root": "datasets"}},
     "data_gear": {"execution": {"min_free_gb": 50, "transfers_url": "s3://bucket/khai/"}},
     "servers": {"label_model": {"base_url": "https://models.example.com/v1", "model": "label-7b",
                                 "api_key_env": "LABEL_MODEL_KEY"}}}

- ``stores`` (optional): the site's dataset and model folders, else ``data`` and ``models`` in the working
  folder, and the model sources' local mirrors (``cv/stores.py``; the sources' keys are in the gateway's
  environment, not here).
- ``data_gear`` (optional): ``keep_files_days``, and under ``execution`` the ``worker_id``,
  ``container_user``, ``shm_size``, ``transfers_url`` and ``min_free_gb`` of this machine.
- ``plans`` (optional): only ``workflows``, as all plans run. A site file that chose this way when there was
  another one stays valid; one that asks for the way of earlier versions (``segments``) is refused.
- ``servers`` (optional): servers outside KHAI that the steps of the site call, by the name that a step card
  uses under ``network``. ``model`` and ``api_key_env`` can be left out. ``api_key_env`` is the name of a
  variable in the gateway's environment; a worker gets its value only for a step whose card asks for it under
  ``secrets``. The names of KHAI's own servers, and its own variables (``KHAI_…``), are refused.

Skills, images and models are not in this file. Every skill is a folder in ``khai/skills``, and the front
matter of a master skill has the addresses of the images and names the models in them (``cv/site_skills.py``).
A file from before that still has ``skills``, ``images`` or ``models`` is refused with where they go now.

KHAI's own models are its built-in model configurations (``khai/core/cv/config/models``), one binding for
each model with its id. The CV defaults are KHAI's own too (``khai.core.cv.defaults``), and a plan's request
chooses its methods. So a site file that still has ``bindings`` or ``cv_defaults`` is refused
(``invalid_config``); an empty list of bindings, as onboarding once wrote, is accepted.

The gateway's own servers come from its settings (``/model``): the vision model and its key
(``vlm_endpoint``), and the services that make synthetic data (``sdg_endpoint``). A caller without a gateway
can name one for all methods (``llm_endpoint``).
"""

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from khai.core.cv.defaults import load as load_cv_defaults
from khai.core.errors import KhaiError, ValidationError
from khai.core.workflow.names import IMAGE_NAME
from khai.harness.cv.context import ENDPOINT_PARAMS, KHAI_SERVERS, CvContext
from khai.harness.cv.registries.bindings import BindingCatalog, catalog_bindings
from khai.harness.cv.registries.models import KnownModels, ModelRegistry, catalog_specs
from khai.harness.cv.schema import read_json, require_schema
from khai.harness.cv.stores import STORES_SCHEMA, Stores

DECISION_OVERDUE_SECONDS = 600.0
WORKFLOWS, _SEGMENTS = "workflows", "segments"  # how plans run, and how they ran in earlier versions

# Where a gateway keeps its files, in its working folder
SITE_FILE = "site.json"
_DATABASE, _PLANS, _GEARS = Path("state", "loop.sqlite"), Path("state", "work"), Path("gears")
COMPUTE_FOLDER = "compute"
DEFAULT_SHM_SIZE = "8g"  # what the loaders of a training need; Docker's own default is 64 MB
DEFAULT_MIN_FREE_GB = 200.0
_USER_FOR_ROOT = 1000  # the user of KHAI's images, as in scripts/lib/common.sh (GATEWAY_UID)
DEFAULT_KEEP_FILES_DAYS = 7.0
KEEP_FILES_DAYS = {"type": "number", "minimum": 1}
IMAGE_KEY = {"type": "string", "pattern": f"^{IMAGE_NAME}$"}
OBJECT_PREFIX = {"type": "string", "pattern": r"^(s3|https?)://[^\s?#@]+/$"}  # an object URL prefix
_SERVERS_SCHEMA = {  # the site's own servers by name, each with the ENDPOINT_PARAMS
    "type": "object",
    "propertyNames": {"pattern": IMAGE_KEY["pattern"], "not": {"enum": list(KHAI_SERVERS)}},
    "additionalProperties": {
        "type": "object",
        "additionalProperties": False,
        "required": ["base_url"],
        "properties": {
            "base_url": {"type": "string", "pattern": r"^https?://[^\s@?#]+$"},  # never with a password in it
            "model": {"type": "string", "minLength": 1},
            "api_key_env": {"type": "string", "pattern": r"^(?!KHAI_)[A-Z][A-Z0-9_]{0,127}$"},
        },
    },
}

EXECUTION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "worker_id": {"type": "string", "minLength": 1},
        "container_user": {"type": "string", "pattern": r"^[\w][\w.-]*(:[\w][\w.-]*)?$"},  # user[:group]
        "shm_size": {"type": "string", "pattern": r"^[1-9][0-9]*[bkmgBKMG]?$"},
        "transfers_url": OBJECT_PREFIX,
        "min_free_gb": {"type": "number", "minimum": 0},
    },
}


@dataclass(frozen=True)
class GearExecution:
    """How the containers of steps run: the only worker that the gateway uses (``worker_id``; None: all that
    are connected); the containers' ``container_user`` (None: the image's) and ``shm_size``; the
    ``root`` folder of the gateway's journals of its containers and Jobs; the ``transfers_url`` (an object URL
    prefix, ``s3://<bucket>/<prefix>/``) over which a worker that shares no folders with the gateway gets its
    files (None: the site has no object storage); and ``min_free_gb``, the GB (10^9 bytes) that the disk of a
    worker needs free before a container is made there."""

    worker_id: str | None = None
    container_user: str | None = None
    shm_size: str = DEFAULT_SHM_SIZE
    root: Path = Path(COMPUTE_FOLDER)
    transfers_url: str | None = None
    min_free_gb: float = DEFAULT_MIN_FREE_GB


def _gateway_user(folder: Path) -> str:
    """The user of this process with the group of the working ``folder``, as ``uid:gid``. The containers of
    steps run as it, so the gateway and they can change what the other has written. The group of the process
    may be another one: a gateway in Docker gets that of the folder only as an extra group. KHAI makes no
    container root."""
    group = folder.stat().st_gid if folder.is_dir() else os.getgid()
    return f"{os.getuid() or _USER_FOR_ROOT}:{group}"


SITE_DATA_GEAR_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "gpus": {"type": "integer", "minimum": 0},  # retired: refused with what to do instead
        "keep_files_days": KEEP_FILES_DAYS,
        "execution": EXECUTION_SCHEMA,
    },
}


SITE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "bindings": {"type": "array", "items": {"type": "object"}},  # retired: only an empty list
        "stores": STORES_SCHEMA,
        "data_gear": SITE_DATA_GEAR_SCHEMA,
        "plans": {"enum": [WORKFLOWS, _SEGMENTS]},
        "servers": _SERVERS_SCHEMA,
    },
}
# The sections that ``CvConfig`` reads
_READ_BY_CONFIG = ("plans", "data_gear", "servers")
DERIVED_DIR = "derived"  # beside the site file: the one folder that the scripts of agents may change


@dataclass(frozen=True)
class CvConfig:
    """KHAI's own values with those of the site file over them (see the module docstring).
    ``defaults``: a file with task defaults, which complete a partial request (``cv/defaults.py``); a site
    has none. ``decision_overdue_seconds``: how long a plan may wait for the plan supervisor's decision
    before the user is told.
    ``servers``: the servers that the site's own steps call.
    ``keep_files_days``: how long the large files of an ended plan stay in KHAI's file store
    (``FileCleanup``)."""

    db: Path
    workspace: Path
    site: Path
    data_gear_root: Path
    gear_execution: GearExecution
    defaults: Path | None = None
    decision_overdue_seconds: float = DECISION_OVERDUE_SECONDS
    keep_files_days: float = DEFAULT_KEEP_FILES_DAYS
    servers: Mapping[str, Mapping[str, str]] = field(default_factory=dict)

    @property
    def server_keys(self) -> frozenset[str]:
        """The variables of the gateway's environment with the keys of the site's own servers."""
        return frozenset(one["api_key_env"] for one in self.servers.values() if "api_key_env" in one)

    @property
    def derived(self) -> Path:
        """The one folder that the scripts of agents may change, with its links followed."""
        return self.site.parent.resolve() / DERIVED_DIR

    @classmethod
    def load(cls, folder: Path) -> "CvConfig":
        """The configuration of the gateway with this working folder. ``invalid_config`` for a site file with
        a wrong value."""
        site = folder / SITE_FILE
        said = _site_values(site)
        gear, gears = said.get("data_gear", {}), folder / _GEARS
        execution = {"container_user": _gateway_user(folder), **gear.get("execution", {})}
        return cls(
            db=folder / _DATABASE,
            workspace=folder / _PLANS,
            site=site,
            data_gear_root=gears,
            gear_execution=GearExecution(**execution, root=gears / COMPUTE_FOLDER),
            keep_files_days=float(gear.get("keep_files_days", DEFAULT_KEEP_FILES_DAYS)),
            servers=said.get("servers", {}),
        )


_SKILL = "khai/skills/<skill>/SKILL.md"
_MOVED = {  # what a site file had in earlier versions, and where it goes now
    "skills": "KHAI loads every skill in khai/skills. Copy the folders of your skills there",
    "images": "The master skill that uses an image has its address now, in the front matter of its SKILL.md."
    f" Write there ({_SKILL}): images: {{<name>: <address>}}. For the gears of KHAI that is skills/data-gear",
    "models": "The master skill has them now, beside its images. Write in the front matter of"
    " khai/skills/data-gear/SKILL.md: models: {<model>: <name of its image>}",
}


def _check_moved(raw: Any, path: Path) -> None:
    """``invalid_config`` for a site file with something that has another place now."""
    for name, text in _MOVED.items():
        if isinstance(raw, Mapping) and name in raw:
            raise ValidationError("invalid_config", f"Remove {name} from {path}. {text}", {"path": str(path)})


def _site_values(site: Path) -> dict[str, Any]:
    """What the site file says about the settings of ``CvConfig`` (``_READ_BY_CONFIG``). A missing file says
    nothing. ``invalid_config`` for a wrong value, and for one that has no meaning any more."""
    if not site.is_file():
        return {}
    raw = read_json(site, "site")
    _check_moved(raw, site)
    names = {name: SITE_SCHEMA["properties"][name] for name in _READ_BY_CONFIG}
    values = {name: raw[name] for name in names if name in raw} if isinstance(raw, Mapping) else {}
    for name, value in values.items():
        require_schema(names[name], value, "invalid_config", f"{name} in {site} is invalid")
    if values.get("plans") == _SEGMENTS:
        raise ValidationError(
            "invalid_config",
            f'Remove "plans": "{_SEGMENTS}" from {site}. This version of KHAI has only one way to run'
            " plans: as workflows",
            {"path": str(site)},
        )
    if "gpus" in values.get("data_gear", {}):
        raise ValidationError(
            "invalid_config",
            f"Remove data_gear.gpus from {site}. A worker says itself how many GPUs it has, and a plan"
            " how many of them each step gets",
            {"path": str(site)},
        )
    return values


def load_site(
    path: Path,
    llm_endpoint: Mapping[str, str] | None = None,
    vlm_endpoint: Mapping[str, str] | None = None,
    sdg_endpoint: Mapping[str, Any] | None = None,
) -> CvContext:
    """The site of the site file at ``path``, with the gateway's servers as they are now (``site_context``).
    ``invalid_config`` for a file that is wrong, or that still lists bindings or ``cv_defaults``."""
    return site_context(site_stores(path), llm_endpoint, vlm_endpoint, sdg_endpoint)


def site_stores(path: Path) -> Stores:
    """The stores of the site whose file is at ``path``: those that it names, else ``data`` and ``models``
    beside it, also when there is no file. ``invalid_config`` as for ``load_site``."""
    raw = read_json(path, "site") if path.is_file() else {}
    if isinstance(raw, Mapping) and "cv_defaults" in raw:
        raise ValidationError(
            "invalid_config",
            f"{path} has cv_defaults, which are no longer read: the CV defaults are khai's"
            " (khai/core/cv/defaults.py) and a plan's request chooses its methods. Remove cv_defaults"
            " from the site file.",
            {"path": str(path)},
        )
    _check_moved(raw, path)
    require_schema(SITE_SCHEMA, raw, "invalid_config", "The site is invalid")
    if raw.get("bindings"):
        raise ValidationError(
            "invalid_config",
            f"{path} lists bindings, which are no longer read: the model catalog is khai's built-in model"
            " configurations (khai/core/cv/config/models). Remove the bindings from the site file.",
            {"path": str(path)},
        )
    return Stores.load(raw.get("stores", {}), path.parent)


def store_paths(site: Path) -> dict[str, Path]:
    """Where the stores of the site file at ``site`` are, for a gateway that lists its folders: ``datasets``
    and ``models``. Nothing for a file that is wrong or cannot be read; ``load_site`` says why."""
    try:
        stores = site_stores(site)
    except (KhaiError, OSError):
        return {}
    return {"datasets": stores.data, "models": stores.models}


def site_context(
    stores: Stores | None,
    llm_endpoint: Mapping[str, str] | None = None,
    vlm_endpoint: Mapping[str, str] | None = None,
    sdg_endpoint: Mapping[str, Any] | None = None,
    *,
    known: KnownModels | None = None,
    servers: Mapping[str, Mapping[str, str]] | None = None,
) -> CvContext:
    """A site with these ``stores`` and servers: the model catalog's bindings (``catalog_bindings``: one for
    each model that the site knows; None: KHAI's own models) and KHAI's CV defaults over the vision model's
    endpoint, else over ``llm_endpoint`` (``endpoint_defaults``). ``invalid_llm_endpoint`` for an endpoint
    that is not ``ENDPOINT_PARAMS``. ``servers``: those that the site has added (``CvConfig.servers``)."""
    _check_endpoint(llm_endpoint)
    defaults = load_cv_defaults(endpoint_defaults(vlm_endpoint if vlm_endpoint is not None else llm_endpoint))
    models = ModelRegistry.of(known or KnownModels(catalog_specs()), defaults=defaults)
    catalog = BindingCatalog(models, catalog_bindings(models), defaults=defaults)
    return CvContext(
        catalog,
        defaults=defaults,
        stores=stores,
        llm_endpoint=dict(llm_endpoint) if llm_endpoint is not None else None,
        vlm_endpoint=dict(vlm_endpoint) if vlm_endpoint is not None else None,
        sdg_endpoint=dict(sdg_endpoint) if sdg_endpoint is not None else None,
        own_servers=dict(servers or {}),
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


__all__ = [
    "COMPUTE_FOLDER",
    "CvConfig",
    "DECISION_OVERDUE_SECONDS",
    "DERIVED_DIR",
    "GearExecution",
    "SITE_FILE",
    "WORKFLOWS",
    "endpoint_defaults",
    "load_site",
    "site_context",
    "site_stores",
]
