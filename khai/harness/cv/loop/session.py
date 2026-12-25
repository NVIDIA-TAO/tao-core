# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The locked service session that each khai.op action runs in (``run_action``), over a site's configuration
(``khai.harness.cv.site``).

The config's ``domain`` says what the plans run on: ``scripted`` (the default) runs the gear recipes on the
scripted backends; ``production`` runs the workflow segments the plan supervisor writes as sessions
on the workflow runner (``SegmentSessions``; ``ServicePorts.segments``) and a plan's final benchmark
as a session (``BenchmarkSessions``). Production needs the ``data_gear`` section: its ``root`` holds both
gears' sessions, the runner workspace (its artifact cache holds the site's checkpoints and every model the
gears produce), and its Jobs run on a worker through ComputeController (a gear session opens a container of
each image). A teacher whose training asks for more GPUs (``train.num_gpus`` or a ``train.gpu_ids`` entry)
than its ``gpus`` is refused before any Job runs.

Only the scripted backend exists; the session refuses any other rather than pretending to train.
The Model Gear is scripted when the scenario has a ``model_gear`` section, otherwise it is the
placeholder that fails every request. The final benchmark is scripted when the scenario has a
``benchmark`` section; otherwise the scripted domain scores none (its plans' records say why).
"""

import fcntl
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from khai.core.cv.container import ExecutionPort
from khai.core.errors import KhaiError, ValidationError
from khai.core.telemetry import TelemetryRecorder
from khai.harness.cv.benchmark import BENCHMARK_STEPS, BenchmarkSessions
from khai.harness.cv.context import CvContext
from khai.harness.cv.data_gear import DATA_GEAR_STEPS, DataGearSessions
from khai.harness.cv.defaults import SiteDefaults
from khai.harness.cv.execution.fake import ScriptedBenchmark, ScriptedExecution, ScriptedModelGear
from khai.harness.cv.execution.model_gear import UnavailableModelGear
from khai.harness.cv.gear_session import JOBS_DIR, RUNNER_DIR, SESSIONS_DIR, GearSite, routes
from khai.harness.cv.loop.service import CvService, ServicePorts
from khai.harness.cv.loop.store import LoopStore
from khai.harness.cv.model_gear import MODEL_GEAR_STEPS, ModelGearSessions
from khai.harness.cv.recipes import STAGES
from khai.harness.cv.report.plan_index import index_path
from khai.harness.cv.schema import read_json
from khai.harness.cv.segment_session import SegmentSessions
from khai.harness.cv.site import PRODUCTION_DOMAIN, CvConfig, load_site
from khai.harness.cv.stores import ContainerPaths, Stores
from khai.harness.cv.targets import Gear

PRODUCTION_STAGES = {
    Gear.DATA: DATA_GEAR_STEPS,
    Gear.MODEL: MODEL_GEAR_STEPS,
    Gear.BENCHMARK: BENCHMARK_STEPS,
}


def storage_paths(config: CvConfig) -> dict[str, str]:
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
    config: CvConfig,
    owner: str,
    compute: Any = None,
    model_store: Any = None,
    telemetry: TelemetryRecorder | None = None,
    llm_endpoint: Mapping[str, str] | None = None,
    log_dir: Path | None = None,
    vlm_check: Callable[[str, str], None] | None = None,
    vlm_endpoint: Mapping[str, str] | None = None,
    credentials: Mapping[str, str] | None = None,
    sdg_endpoint: Mapping[str, Any] | None = None,
) -> Iterator[CvService]:
    """``owner``'s service over the configured store and backends, under an exclusive file lock
    (``compute`` and ``model_store``: the composition root's injected providers; ``llm_endpoint`` and
    ``vlm_endpoint``: the gateway's LLM endpoint and its gap analysis' VLM endpoint,
    ``ENDPOINT_PARAMS``; ``credentials``: the API keys their gear Jobs get, ``GearSite.credentials``;
    ``log_dir``: the gateway's log folder, which a diagnosis searches; ``vlm_check``: the check of a
    VLM model a request chooses, which a draft runs; ``sdg_endpoint``: its synthetic-data services,
    ``CvContext.sdg_endpoint``)."""
    config.db.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{config.db}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        store = LoopStore(config.db)
        try:
            context = load_site(config.site, llm_endpoint, vlm_endpoint, sdg_endpoint)
            execution, model_gear, benchmark, segments = _backends(
                config, context, compute, model_store, telemetry, credentials
            )
            ports = ServicePorts(
                store=store,
                execution=execution,
                model_gear=model_gear,
                benchmark=benchmark,
                segments=segments,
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


def gear_site(
    config: CvConfig,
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
    config: CvConfig,
    context: CvContext,
    compute: Any,
    model_store: Any = None,
    telemetry: TelemetryRecorder | None = None,
    credentials: Mapping[str, str] | None = None,
) -> tuple[ExecutionPort, ExecutionPort, ExecutionPort | None, SegmentSessions | None]:
    """Data Gear, Model Gear and final benchmark backends and the plan supervisor's segment sessions: in
    production the plans run segments (the gear sessions are no longer driven), else the scripted gear
    stages (no final benchmark without the scenario's ``benchmark`` section)."""
    if config.domain == PRODUCTION_DOMAIN:
        site = gear_site(config, context, compute, model_store, telemetry=telemetry, credentials=credentials)
        data_gear = DataGearSessions(site)
        return data_gear, ModelGearSessions(site), BenchmarkSessions(site, data_gear), SegmentSessions(site)
    scenario: Mapping[str, Any] = read_json(config.scenario, "scenario")
    config.backend_state.mkdir(parents=True, exist_ok=True)
    task_profiles = {host.binding.model: host.binding.profile for host in context.bindings.values()}
    execution = ScriptedExecution(scenario, task_profiles, config.backend_state / "execution.json")
    benchmark = None
    if "benchmark" in scenario:
        benchmark = ScriptedBenchmark(scenario, config.backend_state / "benchmark.json")
    if "model_gear" not in scenario:
        return execution, UnavailableModelGear(), benchmark, None
    return execution, ScriptedModelGear(scenario, config.backend_state / "model_gear.json"), benchmark, None
