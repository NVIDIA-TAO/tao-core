# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ApplicationFactory: compose core contracts, harness and integration providers."""

import asyncio
import hashlib
import importlib.util
import logging
import os
import threading
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.llm import AgentModelConfig, ModelCapabilities, ModelRef
from khai.core.contracts.scope import AccessScope
from khai.core.errors import KhaiError, ProviderError, ValidationError
from khai.core.llm.retry import RetryPolicy
from khai.core.telemetry import TelemetryRecorder
from khai.core.tracing import NO_TRACER
from khai.integrations.compute.job_access import JournaledJobs, SentJobs
from khai.integrations.compute.relay import GatewayFiles
from khai.integrations.telemetry.resource_monitoring import SystemHealth
from khai.integrations.telemetry.store import SQLiteTelemetryStore
from khai.core.interfaces.knowledge import KnowledgePort
from khai.core.interfaces.telemetry import ModelUsageReader
from khai.harness.agents.cv_agent import (
    CV_AGENT,
    cv_agent_binding,
    cv_agent_definition,
)
from khai.harness.agents.definitions import AgentCatalog, AgentDefinition, ExecutionLimits
from khai.harness.agents.feedback_agent import (
    FEEDBACK_AGENT,
    feedback_agent_binding,
    feedback_agent_definition,
)
from khai.harness.agents.intake import IntakeAgent, intake_definition
from khai.harness.agents.plan_observations import plan_observations_binding
from khai.harness.agents.plan_supervisor import (
    PlanSupervisor,
    plan_supervisor_definition,
)
from khai.harness.agents.plan_tools import past_plan_facts, plan_tool_bindings
from khai.harness.agents.retrieval import RetrievalPolicy
from khai.harness.agents.step_agent import AgentModel
from khai.harness.agents.task_agent import SubAgent
from khai.harness.agents.tool_support import DEFAULT_CV_MAX_TOOL_CALLS, DEFAULT_CV_MAX_TOOL_ROUNDS, KhaiCvToolSettings
from khai.harness.context import EstimatedTokenCounter
from khai.harness.context.builder import ContextBuilder
from khai.harness.context.retrieval import RetrievalPorts
from khai.harness.cv.jobs import JobTracing
from khai.harness.cv.knowledge import catalog_policy, ingest_catalog
from khai.harness.cv.plan.gateway import CvPlans, plan_paths
from khai.harness.cv.planner.model_catalog import CvModelCatalog
from khai.harness.cv.site import DERIVED_DIR, CvConfig
from khai.harness.cv.site_skills import DATA_SKILL, REFERENCE_SKILLS
from khai.harness.logs import log_event
from khai.harness.planning.coordinator import PlanRuntime
from khai.harness.runtime.engine import ChatService
from khai.harness.sessions.lifecycle import (
    SessionBinding,
    SessionLifecycle,
    SessionStores,
)
from khai.harness.skills import Skills, load_skills
from khai.harness.tools.dispatcher import ToolDispatcher
from khai.harness.tools.registry import ToolRegistry
from khai.harness.tools.sandbox import SANDBOX_SKILL, SANDBOX_TOOL_REFS, WorkerScript, sandbox_bindings
from khai.harness.workflow.site_containers import ContainerSite, SiteContainers
from khai.harness.workflow.steps.worker_sandbox import run_worker_script
from khai.integrations.storage.s3_endpoints import S3EndpointRegistry
from khai.integrations.storage.sqlite import SQLiteAgentStore, SQLiteStoreConfig

from khai.apps.bootstrap.knowledge import (
    KnowledgeResources,
    agent_knowledge_policy,
    open_knowledge,
)
from khai.apps.bootstrap.llm import resolve_llm_settings, vlm_check
from khai.apps.config.app import AppConfig
from khai.apps.config.cv import PlanRuntimeSettings
from khai.apps.config.knowledge import KnowledgeSettings
from khai.apps.config.llm import LLMSettings, NemoRelaySettings
from khai.apps.config.worker_listener import WorkerListenerConfig
from khai.apps.config.workspace import RESTART
from khai.apps.host.gpu_smoke import GpuSmokeRunner

if TYPE_CHECKING:
    from khai.core.interfaces.sandbox import GatewaySandbox
    from khai.integrations.compute.backends.registered import WorkerComputes
    from khai.integrations.compute.connections import HostWorkerListener

_LOGGER = logging.getLogger(__name__)
JOURNAL_DIR = "journal"  # <execution root>/journal: the compute controller's journal of its Projects and Jobs

PROVIDER_NAME = "openai-compatible"

PRIVATE_DIRECTORY_MODE = 0o700
RELAY_DIR = "relay"  # <execution root>/relay: files of workers on their way to the gateway, and nothing else
OBJECTS_AT_ONCE = 8  # the objects one batch of the gateway's uploads or downloads moves at the same time


@dataclass(frozen=True, kw_only=True)
class Application:
    """Composed providers; the SQLite store opens per-operation connections and needs no close.

    ``storage_endpoints`` holds the S3 credentials users add at runtime, in memory only; the
    gateway signs object URLs with them and never sends them to workers. ``worker_listener`` is
    built but not started: whoever runs the application starts it inside its event loop and
    closes it on shutdown. It signs the object URLs of its workers' transfer Jobs. ``gpu_smoke``
    runs smoke tests on that listener's workers and exists exactly when the listener does.
    ``cv_compute`` runs plan steps and Intake scripts on registered workers (``WorkerComputes``). It is
    started on the event loop too. ``cv_plans``: the plans, when the gateway has a CV configuration.
    """

    config: AppConfig
    store: SQLiteAgentStore
    sessions: SessionLifecycle
    storage_endpoints: S3EndpointRegistry
    chat: ChatService | None = None
    worker_listener: "HostWorkerListener | None" = None
    gpu_smoke: GpuSmokeRunner | None = None
    cv_compute: "WorkerComputes | None" = None
    cv_plans: CvPlans | None = None
    plans: PlanRuntime | None = None
    knowledge: KnowledgeResources | None = None
    telemetry_store: SQLiteTelemetryStore | None = None
    telemetry: TelemetryRecorder | None = None
    # The gateway's system health check (its probe file in the work folder), run by the app's lifespan.
    health: SystemHealth | None = None
    # The gateway sandbox for local scripts. Intake can separately use a registered worker.
    sandbox: "GatewaySandbox | None" = None
    # The in-process NeMo Relay tracer (KHAI_NEMO_RELAY=true); closed, and its spans flushed, on close.
    tracing: "_RelayTracing | None" = None

    async def close_resources(self) -> None:
        """Close application-owned plans, RAG resources and agents' sandboxes after chat/plan work has
        stopped."""
        try:
            if self.cv_plans is not None:
                await asyncio.to_thread(self.cv_plans.close)
            if self.knowledge is not None:
                await self.knowledge.close()
            if self.sandbox is not None:
                await self.sandbox.close()
        finally:
            try:
                if self.tracing is not None:
                    await self.tracing.close()
            finally:
                try:
                    self.storage_endpoints.close()
                finally:
                    await self._close_telemetry()

    async def _close_telemetry(self) -> None:
        """Flush diagnostics even when another provider fails during cleanup."""
        if self.telemetry_store is not None:
            await self.telemetry_store.close()


class ApplicationFactory:
    """Wire the SQLite session stores into the harness session lifecycle."""

    def __init__(self, config: AppConfig, live=None) -> None:
        self._config = config
        self._live = live

    async def open(self) -> Application:
        """Create or validate the database schema and return the composed application."""
        config = self._config
        if config.llm is not None:
            config = replace(config, llm=await resolve_llm_settings(config.llm))
        live = self._live
        if live and config.llm:
            llm = live.profiles.bind(config.llm)
            config = replace(config, llm=llm)
        # The database holds private conversation text; only the owner may enter a directory we create.
        config.database.path.parent.mkdir(mode=PRIVATE_DIRECTORY_MODE, parents=True, exist_ok=True)
        telemetry_store = None
        recorder = None
        if config.telemetry.enabled:
            telemetry_store = await SQLiteTelemetryStore.open(
                config.telemetry.database_path(config.database.path),
                queue_capacity=config.telemetry.queue_capacity,
            )
            recorder = TelemetryRecorder(
                telemetry_store, config.scope, source_id=f"gateway:{telemetry_store.source_id}"
            )
            recorder.record(
                "application.opened", component="application", category="lifecycle", outcome="success"
            )
        try:
            store = await SQLiteAgentStore.open(
                SQLiteStoreConfig(
                    path=config.database.path,
                    scope=config.scope,
                    gateway=config.gateway_agent,
                    busy_timeout_seconds=config.database.busy_timeout_seconds,
                ),
                telemetry=recorder,
            )
        except BaseException:
            if telemetry_store is not None:
                await telemetry_store.close()
            raise
        stores = SessionStores(
            sessions=store.sessions,
            requests=store.requests,
            invocations=store.invocations,
            exchanges=store.exchanges,
            memory=store.memory,
            coordinator=store.coordinator,
        )
        binding = SessionBinding(scope=config.scope, gateway=config.gateway_agent)
        sessions = SessionLifecycle(stores, binding, telemetry=recorder)
        resources = None
        chat = None
        sandbox = None
        cv_plans = None
        tracing = _RelayTracing(_relay_directory(config), recorder)
        storage_endpoints = S3EndpointRegistry(telemetry=recorder)
        uploads = partial(_move_objects, storage_endpoints, _put_object, telemetry=recorder)
        downloads = partial(_move_objects, storage_endpoints, _get_object, telemetry=recorder)
        try:
            if config.knowledge is not None:
                resources = await open_knowledge(config.knowledge, config.scope, telemetry=recorder)
            plans = None
            worker_listener = gpu_smoke = cv_compute = None
            execution = _gear_execution(config.cv) if config.worker_listener is not None else None
            worker_files = None  # the files that go over the worker channel
            if execution is not None:
                worker_files = await asyncio.to_thread(GatewayFiles, execution.root / RELAY_DIR)
            if config.worker_listener is not None:
                if config.worker_listener.certificate is not None:  # files that cannot be used stop the start
                    await asyncio.to_thread(config.worker_listener.certificate.context)
                # Only gear Jobs in a configured workspace can receive the DEFT credential.
                worker_listener = _build_worker_listener(
                    config.worker_listener,
                    storage_endpoints,
                    telemetry_store,
                    config.llm if config.cv is not None else None,
                    jobs=_sent_jobs(execution),
                    files=worker_files,
                )
            if config.cv is not None:  # the site's model files come from its catalog sources
                from khai.integrations.model_sources import model_store

                config = replace(config, cv=replace(config.cv, model_store=model_store, telemetry=recorder))
            if config.cv is not None and config.llm is not None:
                cv = replace(
                    config.cv,
                    plans_enabled=config.llm.deft is not None,
                    vlm_endpoint=config.llm.deft.method_params() if config.llm.deft else None,
                    sdg_endpoint=config.llm.sdg.method_params() if config.llm.sdg else None,
                    credentials=_job_credentials(config.llm),
                    vlm_check=vlm_check(config.llm),
                )
                config = replace(config, cv=cv)
            if worker_listener is not None and (execution is not None or config.worker_exec_image):
                from khai.integrations.compute.backends.registered import WorkerComputes

                cv_compute = WorkerComputes(
                    worker_listener,
                    (execution.root if execution else config.database.path.parent) / JOURNAL_DIR,
                    execution.worker_id if execution else None,
                    uploads=uploads if execution else None,
                    downloads=downloads if execution else None,
                    relay=worker_files,
                    telemetry=recorder,
                )
                if config.cv is not None:
                    config = replace(config, cv=replace(config.cv, compute=cv_compute))

            def cv_now() -> KhaiCvToolSettings:
                """The CV settings as they are now: the user may change the servers while the gateway runs."""
                current = live.profiles.current if live is not None else None
                return config.cv if current is None else current[1]

            built: _Agents | None = None  # the newest agents

            def step_model(plan_id: str) -> AgentModel | None:
                """The language model for the agents that do steps of a plan: the one of its supervisor."""
                agents = built
                if live is not None and live.profiles.current is not None:
                    agents = live.profiles.for_plan(plan_id)[2]
                return agents.steps if agents is not None else None

            cv_plans = await asyncio.to_thread(
                _workflow_plans, config.cv, worker_listener, cv_now, step_model, lambda: sandbox
            )
            _log_paths(config, execution)
            sandbox = _code_sandbox(config, cv_plans)
            if worker_listener is not None:
                gpu_smoke = GpuSmokeRunner(
                    worker_listener, storage_endpoints, cv_plans.smoke_tests if cv_plans else None
                )
            if live is not None:
                live.profiles.listener = worker_listener if config.cv is not None else None
            async def prepare(llm):
                nonlocal chat, plans
                await tracing.start(llm)  # once: a gateway opened with no profile starts with its first
                cv = config.cv
                if cv is not None:
                    cv = replace(cv, plans_enabled=llm.deft is not None,
                                 current_settings=(lambda: live.profiles.current[1]) if live else None,
                                 vlm_endpoint=llm.deft.method_params() if llm.deft else None,
                                 sdg_endpoint=llm.sdg.method_params() if llm.sdg else None,
                                 credentials=_job_credentials(llm), vlm_check=vlm_check(llm))
                catalog = None
                if cv_plans is not None and config.cv_knowledge:
                    models = partial(_model_catalog, cv_plans)
                    catalog = await _catalog_knowledge(models, store.knowledge, config.scope)
                provider = store.knowledge
                if resources is not None:
                    from khai.integrations.knowledge.router import (
                        CollectionKnowledgeRouter,
                    )

                    provider = CollectionKnowledgeRouter(
                        {
                            "cv-catalog": store.knowledge,
                            **{name: resources.store.knowledge for name in config.knowledge.collections},
                        }
                    )
                retrieval = RetrievalPorts(memory=store.memory, knowledge=provider)
                gpu = None
                if cv_compute is not None and config.worker_exec_image:
                    containers = cv_plans.containers if cv_plans else await asyncio.to_thread(
                        SiteContainers, cv_compute, ContainerSite(jobs=config.database.path.parent / JOURNAL_DIR / "jobs")
                    )
                    gpu = partial(
                        run_worker_script, containers, config.worker_exec_image, cv_plans.engine_store if cv_plans else None
                    )

                def build(model_settings, cv_settings):
                    return _build_agents(_AgentSettings(
                        llm=model_settings, cv=cv_settings, gateway=config.gateway_agent, gpu=gpu,
                        knowledge=catalog, rag=config.knowledge, telemetry=recorder,
                        restart_command=RESTART[live.mode] if live else "", sandbox=sandbox,
                        plans=cv_plans, supervised=lambda: cv_now().plans_enabled,
                    ), retrieval)

                agents = await asyncio.to_thread(build, llm, cv)

                workspace = CvConfig.load(cv.work_dir).workspace if live and cv else None
                first_runtime = plans is None
                runtime = plans or _plan_runtime(
                    agents, config.plans, recorder, live.profiles if live else None, cv_plans
                )

                def activate():
                    nonlocal chat, plans, built
                    built = agents
                    if live is not None:
                        live.profiles.install(llm, cv, agents, build, workspace)
                    plans = runtime
                    wake = plans.wake if plans else None
                    if chat is None:
                        chat = ChatService(sessions, store.coordinator, agents.intake, on_plans_changed=wake, telemetry=recorder)
                    else:
                        chat.use_agent(agents.intake, wake)
                    if live is not None:
                        live.chat, live.plans = chat, plans
                        if first_runtime and plans and live.started:
                            plans.start(chat, asyncio.get_running_loop())
                return activate

            if live is not None:
                live.prepare = prepare
            if config.llm is not None:
                if live:
                    history = live.profiles.archive_credentials(config.llm, live.active)
                    live.profiles.publish_credentials(config.llm, live.active, history)
                activate = await prepare(config.llm)
                activate()
            # The health check's folder: the work folder, else the database's (none for an in-memory one).
            work_dir = config.cv.work_dir if config.cv is not None else None
            database = Path(config.database.path).parent if config.database.path else None
            folders = [Path(folder) for folder in (work_dir, database) if folder]
            health = SystemHealth(folders[0], "gateway", databases=tuple(folders)) if folders else None
            return Application(
                config=config,
                store=store,
                sessions=sessions,
                storage_endpoints=storage_endpoints,
                worker_listener=worker_listener,
                gpu_smoke=gpu_smoke,
                cv_compute=cv_compute,
                cv_plans=cv_plans,
                chat=chat,
                plans=plans,
                knowledge=resources,
                telemetry_store=telemetry_store,
                telemetry=recorder,
                health=health,
                sandbox=sandbox,
                tracing=tracing,
            )
        except BaseException:
            try:
                try:
                    await tracing.close()
                except Exception as error:  # noqa: BLE001 - keep cleaning up
                    _LOGGER.warning("NeMo Relay tracing not closed: %s", error)
            finally:
                try:
                    if chat is not None:
                        await chat.close()
                    if sandbox is not None:
                        await sandbox.close()
                    if cv_plans is not None:
                        cv_plans.close()
                finally:
                    try:
                        if resources is not None:
                            await resources.close()
                    finally:
                        try:
                            storage_endpoints.close()
                        finally:
                            if telemetry_store is not None:
                                await telemetry_store.close()
            raise


def _sent_jobs(execution: Any) -> SentJobs:
    """The Jobs that this gateway has sent to workers. ``execution``: the CV config's
    ``data_gear.execution``; None: it sends none."""
    from khai.integrations.compute.backends.registered import JOBS_JOURNAL

    return JournaledJobs(*([] if execution is None else [execution.root / JOURNAL_DIR / JOBS_JOURNAL]))


def _build_worker_listener(
    settings: WorkerListenerConfig,
    endpoints: S3EndpointRegistry,
    telemetry_store: SQLiteTelemetryStore | None = None,
    llm: LLMSettings | None = None,
    *,
    jobs: SentJobs,
    files: GatewayFiles | None = None,
) -> "HostWorkerListener":
    """Create the worker listener with open enrollment: every worker that reaches it may register.
    Constructing it opens no socket.

    It signs object URLs for the transfers of ``jobs``, and moves the parts of ``files``. Inference jobs can request the DEFT credential
    through ``ContainerSpec.credentials`` when the plan endpoint requires authentication.
    """
    from khai.integrations.compute.connections import HostWorkerListener
    from khai.integrations.compute.object_urls import ObjectUrlSigner

    signer = ObjectUrlSigner(endpoints, expires_seconds=settings.object_url_expiry_seconds)
    return HostWorkerListener(
        settings.host,
        settings.port,
        object_urls=signer,
        telemetry_store=telemetry_store,
        credentials=tuple(_job_credentials(llm)) if llm is not None else (),
        jobs=jobs,
        certificate=settings.certificate,
        files=files,
    )


def _job_credentials(llm: LLMSettings) -> dict[str, str]:
    """Workers may resolve only the plan credential, scoped to its inference URL, and the SDG services'
    keys (``/model sdg``), each scoped to its service's URL."""
    profile = llm.deft
    sdg = llm.sdg.credentials() if llm.sdg else {}
    return {**sdg, **({profile.api_key_env_var: profile.base_url} if profile and profile.api_key_set else {})}


def _code_sandbox(config: AppConfig, cv_plans: CvPlans | None = None) -> "GatewaySandbox | None":
    """The gateway sandbox has only scratch without CV. With CV it also reads the site's datasets and
    plan folders and may write derived data. What no decision may depend on stays closed in them
    (``CvPlans.closed_folders``). For a gateway in an OpenShell sandbox
    (``config.exec_in_place``) on a kernel with Landlock, in place, each script narrowed first. For a
    gateway on the host (``config.exec_image``), in OpenShell sandboxes, when the SDK (the extra
    ``sandbox``) and an OpenShell gateway are there; whether it answers is seen when a script runs. What
    another gateway left is deleted in the background. Intake can use workers independently."""
    if not (config.exec_in_place or config.exec_image):
        return None
    from khai.integrations.sandbox import confine, local, openshell

    if config.exec_in_place:
        missing = None if confine.supported() else "this kernel has no Landlock to narrow them with"
    else:
        missing = openshell.missing()
    if missing is not None:
        _LOGGER.warning("No local script sandbox: %s", missing)
        return None
    try:
        paths = _cv_paths(config.cv) if config.cv else {}
    except KhaiError:  # the plans report it where they load their config
        paths = {}
    folders = {
        "read_only": tuple(paths[name] for name in ("datasets", "plans") if name in paths),
        "closed": cv_plans.closed_folders if cv_plans is not None else tuple,
        "writable": _derived_folder(Path(config.cv.work_dir)) if config.cv else (),
    }
    if config.exec_in_place:
        sandbox: Any = local.LocalSandbox(local.LocalSandboxSettings(**folders))
    else:
        root = config.cv.work_dir if config.cv else config.database.path
        site = hashlib.sha256(str(Path(root).resolve()).encode()).hexdigest()[:16]
        settings = openshell.OpenShellSandboxSettings(image=config.exec_image, site=site, **folders)
        sandbox = openshell.OpenShellSandbox(settings)
    threading.Thread(target=_reap_sandboxes, args=(sandbox,), name="sandbox-reaper", daemon=True).start()
    return sandbox


def _derived_folder(work_dir: Path) -> tuple[str, ...]:
    """The folder scripts may change, ``<KHAI_WORK_DIR>/derived`` (``DERIVED_DIR``), made when missing:
    where an agent makes a changed copy of a dataset. Empty, with a warning, when it cannot be made."""
    folder = work_dir / DERIVED_DIR
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        _LOGGER.warning("Agents' scripts cannot change %s: %s", folder, error)
        return ()
    return (str(folder.resolve()),)


def _reap_sandboxes(sandbox: Any) -> None:
    try:
        if reaped := sandbox.reap():
            _LOGGER.info("Deleted %d agents' sandboxes or working folders that earlier gateways left", reaped)
    except Exception as error:  # OpenShell does not answer: so no script can run either, and each says so
        _LOGGER.warning("Could not delete the agents' sandboxes earlier gateways left: %s", error)


def _log_paths(config: AppConfig, execution: Any) -> None:
    """Log where the gateway keeps its state (``gateway.paths``), once at start: the conversation
    database (sessions, requests, invocations, memory), the telemetry and knowledge databases when they
    are on and, with plans, their work folder (``KHAI_WORK_DIR``), the gateway's logs, the
    plans' state (``_cv_paths``: the database, the plans' records and
    deliveries, the Job folders, what the Jobs made, the site's stores) and the compute journal."""
    paths: dict[str, Any] = {"database": config.database.path}
    if config.telemetry.enabled:
        paths["telemetry"] = config.telemetry.database_path(config.database.path)
    if config.knowledge is not None:
        paths["knowledge"] = config.knowledge.path
    cv = config.cv
    if cv is not None:
        paths |= {"work_dir": cv.work_dir, "logs": cv.log_dir}
        try:
            paths |= _cv_paths(cv)
        except KhaiError as error:  # the plans report it where they load their config
            paths["cv_state"] = f"unknown ({error.code})"
        if execution is not None:
            paths["compute_journal"] = execution.root / JOURNAL_DIR
    log_event(_LOGGER, "gateway.paths", **{name: str(path) for name, path in paths.items()})


def _cv_paths(cv: KhaiCvToolSettings) -> dict[str, str]:
    """Where the plans keep their things, by name."""
    return plan_paths(CvConfig.load(cv.work_dir))


def _workflow_plans(
    cv: KhaiCvToolSettings | None,
    listener: "HostWorkerListener | None",
    settings: Callable[[], KhaiCvToolSettings],
    agent_model: Callable[[str], AgentModel | None],
    sandbox: Callable[[], "GatewaySandbox | None"],
) -> CvPlans | None:
    """The plans of the site; None for a gateway without a CV configuration. ``settings``: the CV settings as
    they are now. ``agent_model`` and ``sandbox``: for the agents that do steps (``CvPlans``)."""
    if cv is None:
        return None
    config = CvConfig.load(cv.work_dir)
    if listener is None:
        raise ValidationError(
            "worker_listener_disabled",
            "The steps of plans run on workers. Set KHAI_WORKER_LISTENER_ENABLED to true, or unset KHAI_WORK_DIR"
            " for a gateway that only talks",
        )
    tracing = _job_tracing(os.environ)
    listener.site_credentials = config.server_keys | ({tracing.key} if tracing else set())
    recorder = cv.telemetry
    counts = recorder is not None and isinstance(recorder.sink, ModelUsageReader)
    return CvPlans(
        config,
        cv.compute,
        settings,
        lambda: listener.credentials | listener.site_credentials,
        model_store=cv.model_store,
        agent_model=agent_model,
        sandbox=sandbox,
        usage=partial(recorder.sink.model_usage, recorder.scope) if counts else None,
        log_dir=cv.log_dir,
        tracing=tracing,
    )


def _job_tracing(environment: Mapping[str, str]) -> JobTracing | None:
    """Where the gap analyses export the traces of their VLM calls: the gateway's own OTLP endpoint and
    credential (``KHAI_NEMO_RELAY*``, ``AURA_OTLP_AUTHORIZATION``); None unless tracing is on and has both."""
    from khai.integrations.llm.relay import AUTHORIZATION_ENV

    try:
        options = NemoRelaySettings.from_environment(environment)
    except ValidationError as error:  # tracing must never stop KHAI
        _LOGGER.warning("The gap analyses are not traced: %s", error.message)
        return None
    if options is None or options.otlp_endpoint is None or not environment.get(AUTHORIZATION_ENV, "").strip():
        return None
    return JobTracing(options.otlp_endpoint, options.service_name, AUTHORIZATION_ENV)


async def _move_objects(
    endpoints: S3EndpointRegistry,
    move: Callable[[Any, str, Path], Awaitable[Any]],
    files: Mapping[str, Path],
    *,
    telemetry: TelemetryRecorder | None = None,
) -> None:
    """``move(storage, key, local file)`` for each object URL of ``files``, with the gateway's own
    credentials for the endpoint it names (``s3://`` URLs: the default endpoint), through one storage
    controller per endpoint and bucket and ``OBJECTS_AT_ONCE`` objects at a time; the first failure
    stops the others. ``storage_unavailable`` when a storage cannot be opened (its log line has the
    reason)."""
    from khai.integrations.storage.s3 import S3StorageController
    from khai.integrations.storage.s3_urls import parse_object_url

    buckets: dict[tuple[str, str], list[tuple[str, Path]]] = {}
    for url, path in files.items():
        target = parse_object_url(url)
        buckets.setdefault((endpoints.endpoint_for(target), target.bucket), []).append((target.key, path))
    slots = asyncio.Semaphore(OBJECTS_AT_ONCE)

    async def one(storage: Any, key: str, path: Path) -> None:
        async with slots:
            await move(storage, key, path)

    for (endpoint_url, bucket), objects in buckets.items():
        controller = S3StorageController(telemetry=telemetry)
        try:
            storage = await controller.create_storage(endpoints.endpoint(endpoint_url).storage_config(bucket))
            if storage is None:
                raise ProviderError(
                    "storage_unavailable", "The gateway could not open the S3 storage; see its log", retryable=True
                )
            tasks = [asyncio.ensure_future(one(storage, key, path)) for key, path in objects]
            try:
                await asyncio.gather(*tasks)
            except BaseException:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
        finally:
            await controller.close()


async def _put_object(storage: Any, key: str, path: Path) -> None:
    """Upload the local file ``path`` to ``key`` of ``storage``."""
    await storage.upload(path, key)


async def _get_object(storage: Any, key: str, path: Path) -> None:
    """Download ``key`` of ``storage`` to the local file ``path`` (its folder exists)."""
    await storage.download(key, path)


@dataclass(frozen=True)
class _Agents:
    """``steps``: the language model for the agents that do steps of a workflow."""

    intake: IntakeAgent
    supervisor: PlanSupervisor | None = None
    steps: AgentModel | None = None


def _plan_runtime(
    agents: _Agents,
    settings: PlanRuntimeSettings,
    telemetry: TelemetryRecorder | None = None,
    profiles=None,
    plans: CvPlans | None = None,
) -> PlanRuntime | None:
    """The plan scheduler and executor threads, for a gateway with ``plans``, a plan supervisor and an enabled
    runtime."""
    if plans is None or agents.supervisor is None or not settings.enabled:
        return None
    runtime = PlanRuntime(
        plans.backend,
        agents.supervisor,
        settings.poll_seconds,
        settings.max_executing_plans,
        telemetry=telemetry,
        driver=plans.driver,
    )
    if profiles:
        runtime.executor.select_agent = lambda plan_id: profiles.for_plan(plan_id)[2].supervisor
    return runtime


@dataclass(frozen=True, kw_only=True)
class _AgentSettings:
    """``plans``: None for a gateway that only talks. ``supervised``: whether the plan supervisor has a model
    now."""

    llm: LLMSettings
    cv: KhaiCvToolSettings | None
    gateway: AgentRef
    knowledge: RetrievalPolicy | None = None
    restart_command: str = ""
    rag: KnowledgeSettings | None = None
    telemetry: TelemetryRecorder | None = None
    sandbox: "GatewaySandbox | None" = None
    gpu: WorkerScript | None = None
    plans: CvPlans | None = None
    supervised: Callable[[], bool] = lambda: True


def _relay_directory(config: AppConfig) -> Path:
    """NeMo Relay's files (plugin configuration and recorded events), beside the database."""
    base = Path(config.database.path).parent if config.database.path else Path.home() / ".khai"
    return base / "nemo-relay"


class _RelayTracing:
    """The in-process NeMo Relay tracer (``KHAI_NEMO_RELAY=true``) for the gateway's lifetime: started
    once at open, or with the first profile, and attached to the telemetry recorder the harness and
    providers receive; stopped (its spans flushed) at close. KHAI_NEMO_RELAY* settings are read from the
    environment at each start (ENVIRONMENT_ONLY), so a profile change never changes them. Without a
    recorder (telemetry off), the nemo-relay package or a working start, KHAI runs without tracing."""

    def __init__(self, directory: Path, recorder: TelemetryRecorder | None) -> None:
        self._directory = directory
        self._recorder = recorder
        self._tracer = None
        self._tried = False  # one attempt per process
        self._closed = False
        self._starting = asyncio.Lock()  # start and close one at a time; a concurrent prepare waits

    @property
    def active(self) -> bool:
        return self._tracer is not None

    async def start(self, llm: LLMSettings | None) -> None:
        options = llm.nemo_relay if llm is not None else None
        if options is None:
            return
        async with self._starting:
            if self._tried or self._closed:
                return
            self._tried = True  # even if cancelled: Relay may be up already; a retry would start it twice
            try:
                await self._attempt(options)
            except Exception as error:  # noqa: BLE001 - tracing must never stop KHAI
                # The type only: an error's text can quote the credential.
                _LOGGER.warning("NeMo Relay tracing did not start (%s); KHAI runs without tracing",
                                type(error).__name__)

    async def _attempt(self, options: NemoRelaySettings) -> None:
        if self._recorder is None or importlib.util.find_spec("nemo_relay") is None:
            _LOGGER.warning(
                "KHAI_NEMO_RELAY=true needs KHAI telemetry on and the nemo-relay package (the relay-sdk extra, "
                "Python 3.11 or later); KHAI runs without tracing"
            )
            return
        from khai.integrations.llm.relay import write_plugin_configuration
        from khai.integrations.llm.relay_sdk import RelayTracer

        path = await asyncio.to_thread(
            write_plugin_configuration, self._directory, options.otlp_endpoint, options.service_name
        )
        if path is None:
            return

        tracer = RelayTracer()
        if await tracer.start(path):
            self._tracer = tracer
            self._recorder.tracer = tracer

    async def close(self) -> None:
        async with self._starting:  # after any start in progress
            self._closed = True
            tracer, self._tracer = self._tracer, None
            if self._recorder is not None:
                self._recorder.tracer = NO_TRACER
            if tracer is not None:
                await tracer.stop()


def _model_catalog(plans: CvPlans) -> CvModelCatalog:
    """The models that plans can use now."""
    return CvModelCatalog(plans.requests().context)


async def _catalog_knowledge(
    models: Callable[[], CvModelCatalog], knowledge: KnowledgePort, scope: AccessScope
) -> RetrievalPolicy | None:
    """Ingest the CV catalog into the structured knowledge store and return the policy that retrieves it. It has
    the ``models`` of the moment when the agents are made; what the site gets later is in their ``catalog`` tool.
    None (logged) when the catalog cannot be read (e.g. the production catalog is not implemented yet)."""
    try:
        snapshot = await ingest_catalog(knowledge, await asyncio.to_thread(models), scope)
    except KhaiError as error:
        _LOGGER.warning("CV catalog knowledge not available: %s", error.info.message)
        return None
    return catalog_policy(snapshot)


def _build_agents(settings: _AgentSettings, retrieval: RetrievalPorts) -> _Agents:
    """Bind Intake, CV and Feedback to the harness provider and plan execution to DEFT.

    The agents share a role-scoped tool dispatcher and a context builder. CV retrieves catalog
    knowledge when available. Intake lists models through its catalog tool. Both providers
    resolve their own credential reference from the process environment at call time.
    """
    from khai.integrations.llm.openai import (
        OpenAICompatibleConfig,
        OpenAICompatibleProvider,
        OutputTokenParameter,
    )

    llm, plans = settings.llm, settings.plans
    cv = settings.cv if plans is not None else None  # without plans there is nothing for its tools to do
    model = ModelRef(provider=PROVIDER_NAME, name=llm.model_name)
    place = None if cv is not None else (
        "your local sandbox with no network or site mounts (load the `run-code` skill first)"
    )
    intake_scripts = sandbox_bindings(settings.sandbox, place, gpu=settings.gpu)
    scripts = bool(intake_scripts)
    capabilities = ModelCapabilities(
        max_context_tokens=llm.max_context_tokens,
        max_output_tokens=llm.max_output_tokens,
        supports_tools=cv is not None or scripts,
    )
    chat_config = OpenAICompatibleConfig(
        model=model,
        capabilities=capabilities,
        base_url=llm.base_url,
        api_key_env_var=None if llm.anonymous else llm.api_key_env_var,
        timeout_seconds=llm.timeout_seconds,
        max_response_bytes=llm.max_response_bytes,
        output_token_parameter=OutputTokenParameter(llm.output_token_parameter),
        allow_http=llm.allow_http,
        trace_headers=llm.trace_headers,
    )
    provider = OpenAICompatibleProvider(chat_config, telemetry=settings.telemetry)
    agent_model = AgentModelConfig(model=model, max_output_tokens=llm.max_output_tokens)
    registry = ToolRegistry(plan_tool_bindings(plans, settings.supervised) if plans is not None else ())
    counter = None
    policy = None
    if llm.compaction is not None:
        policy = llm.compaction.policy(llm.max_output_tokens)
        counter = EstimatedTokenCounter()
    retries = RetryPolicy(max_retries=llm.max_retries)
    builder = ContextBuilder(
        ToolDispatcher(registry, telemetry=settings.telemetry),
        capabilities,
        retrieval,
        counter,
        telemetry=settings.telemetry,
        retries=retries,
    )
    context = (llm.max_context_tokens, llm.context_reserve_tokens, llm.timeout_seconds)

    for binding in intake_scripts:
        registry.register(binding)
    if cv is not None and settings.sandbox is not None and settings.gpu is not None:
        for binding in sandbox_bindings(settings.sandbox):
            registry.register(binding)

    def intake_tools(definition: AgentDefinition, skills: Skills, names: tuple[str, ...]) -> AgentDefinition:
        """Only Intake can select a worker outside a plan. CV and step agents retain their own bindings."""
        if scripts:
            refs = tuple(binding.ref for binding in intake_scripts)
            definition = replace(definition, allowed_tools=(*definition.allowed_tools, *refs))
            names = (*names, SANDBOX_SKILL)
        readable = (*names, *REFERENCE_SKILLS)
        bundle = skills.only(readable, "intake")
        registry.register(bundle.binding())
        return bundle.add_to(definition, tuple(bundle.skills))

    def intake_agent(definition):
        if settings.restart_command:
            instructions = definition.instructions
            if cv is None:
                instructions += (
                    "\nUse /model in the CLI to change khai llm (Intake and CV) or deft vlm "
                    "(supervisor and Astra). Use /hugging_face and /ngc_api for registry keys."
                )
            instructions += "\nAfter changing /system settings, restart the gateway with " + settings.restart_command
            definition = replace(definition, instructions=instructions)
        return IntakeAgent(definition, provider, builder)

    if cv is None:
        limits = ExecutionLimits(
            max_model_turns=DEFAULT_CV_MAX_TOOL_ROUNDS if scripts else 1,
            max_tool_calls=DEFAULT_CV_MAX_TOOL_CALLS if scripts else 0,
            max_handoffs=0,
            max_context_tokens=llm.max_context_tokens,
            context_reserve_tokens=llm.context_reserve_tokens,
            model_timeout_seconds=llm.timeout_seconds,
            tool_timeout_seconds=llm.turn_timeout_seconds,
            invocation_timeout_seconds=llm.turn_timeout_seconds,
        )
        definition = intake_definition(
            settings.gateway,
            agent_model,
            limits,
            llm.history_messages,
            retrieval=agent_knowledge_policy(settings.rag, None, "text"),
            effort=llm.effort,
        )
        if scripts:
            definition = intake_tools(definition, load_skills(), (DATA_SKILL,))
        if policy is not None:
            definition = replace(definition, compaction=policy)
        return _Agents(intake=intake_agent(definition))
    internal = cv.limits(*context)
    # khai/skills/: an invalid one stops start-up. The plan supervisor can load all of them. Intake and the
    # CV agent load the master skills, which say what KHAI can do and what to ask the user
    questions = {name: pipeline.asks for name, pipeline in plans.pipelines.items()}
    skills = replace(load_skills(plans.skills.root), questions=questions)
    readable = skills.masters() + ((SANDBOX_SKILL,) if settings.sandbox is not None else ())
    for_planning = skills.only(readable, "planning")
    registry.register(skills.binding())
    registry.register(for_planning.binding())
    cv_definition = cv_agent_definition(
        agent_model,
        internal,
        agent_knowledge_policy(settings.rag, settings.knowledge, "intent"),
    )
    gateway_definition = intake_definition(
        settings.gateway,
        agent_model,
        cv.limits(*context, gateway=True),
        llm.history_messages,
        cv,
        agent_knowledge_policy(settings.rag, None, "text"),  # the catalog: its `catalog` tool
        effort=llm.effort,
    )
    if settings.sandbox is not None:
        cv_definition = replace(cv_definition, allowed_tools=(*cv_definition.allowed_tools, *SANDBOX_TOOL_REFS))
    cv_definition = for_planning.add_to(cv_definition, readable)
    gateway_definition = intake_tools(gateway_definition, skills, skills.masters())
    feedback = feedback_agent_definition(agent_model, internal)
    definitions = AgentCatalog(definitions=(cv_definition, feedback, gateway_definition))
    if policy is not None:
        definitions = AgentCatalog(
            definitions=tuple(replace(item, compaction=policy) for item in definitions.definitions)
        )
    registry.register(cv_agent_binding(SubAgent(definitions.resolve(CV_AGENT), provider, builder)))
    # the Feedback agent's observations of past plans, written by the same model: registered before the
    # agent, whose tools must all be
    registry.register(
        plan_observations_binding(
            past_plan_facts(plans),
            cv.tool_timeout_seconds,
            provider,
            agent_model,
            llm.timeout_seconds,
            telemetry=settings.telemetry,
            retries=retries,
        )
    )
    registry.register(feedback_agent_binding(SubAgent(definitions.resolve(FEEDBACK_AGENT), provider, builder)))
    intake = intake_agent(definitions.resolve(settings.gateway))
    if llm.deft is None:
        return _Agents(intake=intake)
    profile = llm.deft
    plan_model = replace(agent_model, model=ModelRef(provider=PROVIDER_NAME, name=profile.model))
    plan_config = replace(
        chat_config, model=plan_model.model, base_url=profile.base_url, allow_http=profile.allow_http,
        api_key_env_var=profile.api_key_env_var if profile.api_key_set else None, use_responses=True,
    )
    plan_provider = OpenAICompatibleProvider(plan_config, telemetry=settings.telemetry)
    definition = plan_supervisor_definition(plan_model, internal, skills, sandbox=settings.sandbox is not None)
    if policy is not None:
        definition = replace(definition, compaction=policy)
    supervisor = PlanSupervisor(definition, plan_provider, builder)
    steps = AgentModel(
        llm=plan_provider,
        config=plan_model,
        capabilities=capabilities,
        context_reserve_tokens=llm.context_reserve_tokens,
        timeout_seconds=llm.timeout_seconds,
        retries=retries,
        telemetry=settings.telemetry,
    )
    return _Agents(intake=intake, supervisor=supervisor, steps=steps)


def _gear_execution(cv: Any) -> Any:
    """How the containers of steps are made on this site (``GearExecution``); None without the CV settings."""
    if cv is None:
        return None
    return CvConfig.load(cv.work_dir).gear_execution
