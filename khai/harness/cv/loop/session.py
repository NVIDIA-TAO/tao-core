# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration and the locked service session each khai.cv action runs in (``run_action``).

The config is a JSON file; relative paths in it are resolved against the file's directory::

    {"db": "loop.sqlite", "workspace": "work", "site": "site.json", "defaults": "defaults.json",
     "execution": {"backend": "scripted", "scenario": "scenario.json", "state": "jobs"}}

``site`` is the site the loop plans against (``CvContext``)::

    {"bindings": [{"id": "segformer-b2", "model": "segformer",
                   "checkpoint": {"uri": "s3://...", "sha256": "...", "schema": "model-checkpoint"}}],
     "cv_defaults": {...}}

``bindings`` are the site's model bindings (``registries.bindings.BindingCatalog``; a binding's
``pack`` may name a research pack folder with its own manifest, relative to the site file);
``cv_defaults`` (optional) override the CV defaults (``khai.core.cv.defaults``).
``defaults`` is optional: the site's task defaults that complete partial TaskSpecs
(``cv/defaults.py``). ``domain`` is optional: ``scripted`` (default) runs the gear recipes on the
scripted backends; ``production`` runs the Data Gear and the Model Gear as sessions on the workflow
runner (``DataGearSessions``, ``ModelGearSessions``). Production needs ``data_gear``::

    "data_gear": {"root": "gears", "khai_op": ["/opt/khai-cv/.venv/bin/khai-op"], "gpus": 1}

``root`` holds both gears' sessions, the runner workspace (its artifact cache holds the site's
checkpoints and every model the gears produce) and the local Jobs; ``khai_op`` is the command the
Jobs run; ``gpus`` (optional) is how many GPUs the Jobs can use: a teacher whose training asks
for more (``train.num_gpus`` or a ``train.gpu_ids`` entry) is refused before any Job runs.

``decision_overdue_seconds`` (optional, default ``DECISION_OVERDUE_SECONDS``) is how long a plan
may wait for the plan supervisor's decision after a gear stage ended before the user is told.

Only the scripted backend exists; the session refuses any other rather than pretending to train.
The Model Gear is scripted when the scenario has a ``model_gear`` section, otherwise it is the
placeholder that fails every request.
"""

import fcntl
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from khai.core.cv.container import ExecutionPort
from khai.core.cv.defaults import load as load_cv_defaults
from khai.core.errors import ValidationError
from khai.harness.cv.context import CvContext
from khai.harness.cv.data_gear import DATA_GEAR_STEPS, DataGearSessions
from khai.harness.cv.defaults import SiteDefaults
from khai.harness.cv.execution.fake import ScriptedExecution, ScriptedModelGear
from khai.harness.cv.execution.model_gear import UnavailableModelGear
from khai.harness.cv.gear_session import GearSite
from khai.harness.cv.loop.service import DECISION_OVERDUE_SECONDS, CvService, ServicePorts
from khai.harness.cv.loop.store import LoopStore
from khai.harness.cv.model_gear import MODEL_GEAR_STEPS, ModelGearSessions
from khai.harness.cv.planner.model_catalog import CvModelCatalog
from khai.harness.cv.recipes import STAGES
from khai.harness.cv.registries.bindings import BindingCatalog, register_external_packs
from khai.harness.cv.registries.models import ModelRegistry, catalog_specs
from khai.harness.cv.schema import read_json, require_schema
from khai.harness.cv.targets import Gear

SCRIPTED_BACKEND = "scripted"
SCRIPTED_DOMAIN = "scripted"
PRODUCTION_DOMAIN = "production"
PRODUCTION_STAGES = {Gear.DATA: DATA_GEAR_STEPS, Gear.MODEL: MODEL_GEAR_STEPS}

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
            "required": ["root", "khai_op"],
            "properties": {
                "root": {"type": "string"},
                "khai_op": {"type": "array", "minItems": 1, "items": {"type": "string"}},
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


SITE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["bindings"],
    "properties": {
        "bindings": {"type": "array", "items": {"type": "object"}},
        "cv_defaults": {"type": "object"},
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
    khai_op: tuple[str, ...] = ()
    gpus: int | None = None
    decision_overdue_seconds: float = DECISION_OVERDUE_SECONDS

    @classmethod
    def load(cls, path: Path) -> "SessionConfig":
        if not path.is_file():
            raise ValidationError("invalid_config", f"No khai-cv config at {path}", {"path": str(path)})
        raw = read_json(path, "khai-cv config")
        require_schema(CONFIG_SCHEMA, raw, "invalid_config", "The khai-cv config is invalid")
        root = path.parent
        execution = raw["execution"]
        return cls(
            db=root / raw["db"],
            workspace=root / raw["workspace"],
            site=root / raw["site"],
            scenario=root / execution["scenario"],
            backend_state=root / execution["state"],
            defaults=root / raw["defaults"] if "defaults" in raw else None,
            domain=raw.get("domain", SCRIPTED_DOMAIN),
            data_gear_root=root / raw["data_gear"]["root"] if "data_gear" in raw else None,
            khai_op=tuple(raw["data_gear"]["khai_op"]) if "data_gear" in raw else (),
            gpus=raw.get("data_gear", {}).get("gpus"),
            decision_overdue_seconds=raw.get("decision_overdue_seconds", DECISION_OVERDUE_SECONDS),
        )


@contextmanager
def service_session(config: SessionConfig, owner: str) -> Iterator[CvService]:
    """``owner``'s service over the configured store and backends, under an exclusive file lock."""
    config.db.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{config.db}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        store = LoopStore(config.db)
        try:
            context = load_site(config.site)
            execution, model_gear = _backends(config, context)
            ports = ServicePorts(
                store=store,
                execution=execution,
                model_gear=model_gear,
                context=context,
                defaults=SiteDefaults.load(config.defaults) if config.defaults else SiteDefaults(),
                stages=PRODUCTION_STAGES if config.domain == PRODUCTION_DOMAIN else STAGES,
                decision_overdue_seconds=config.decision_overdue_seconds,
            )
            yield CvService(ports, config.workspace, owner)
        finally:
            store.close()


def load_site(path: Path) -> CvContext:
    """The site a khai.cv config names: its bindings over the built-in models and the CV defaults
    with the site's overrides; ``invalid_config`` for a malformed file, ``invalid_binding`` for a
    malformed binding.
    """
    raw = read_json(path, "site")
    require_schema(SITE_SCHEMA, raw, "invalid_config", "The site is invalid")
    bindings = [_resolved_pack(binding, path.parent) for binding in raw["bindings"]]
    defaults = load_cv_defaults(raw.get("cv_defaults"))
    models = ModelRegistry(catalog_specs(), defaults=defaults)
    register_external_packs(models, bindings)
    return CvContext(BindingCatalog(models, bindings, defaults=defaults), defaults=defaults)


def _resolved_pack(binding: Mapping[str, Any], root: Path) -> dict[str, Any]:
    """``binding`` with a relative ``pack`` folder resolved against the site file's folder."""
    pack = binding.get("pack")
    if isinstance(pack, str) and not Path(pack).is_absolute():
        return {**binding, "pack": str(root / pack)}
    return dict(binding)


def model_catalog(config_path: Path) -> CvModelCatalog:
    """The configured site's model catalog, outside any action session."""
    return CvModelCatalog(load_site(SessionConfig.load(config_path).site))


def _backends(config: SessionConfig, context: CvContext) -> tuple[ExecutionPort, ExecutionPort]:
    """Data Gear and Model Gear backends: the gear sessions in production, else scripted."""
    if config.domain == PRODUCTION_DOMAIN:
        if config.data_gear_root is None:
            raise ValidationError(
                "invalid_config", "The production domain needs the data_gear section", {}
            )
        site = GearSite(context, config.data_gear_root, config.khai_op, config.gpus)
        return DataGearSessions(site), ModelGearSessions(site)
    scenario: Mapping[str, Any] = read_json(config.scenario, "scenario")
    config.backend_state.mkdir(parents=True, exist_ok=True)
    task_profiles = {host.binding.model: host.binding.profile for host in context.bindings.values()}
    execution = ScriptedExecution(scenario, task_profiles, config.backend_state / "execution.json")
    if "model_gear" not in scenario:
        return execution, UnavailableModelGear()
    return execution, ScriptedModelGear(scenario, config.backend_state / "model_gear.json")
