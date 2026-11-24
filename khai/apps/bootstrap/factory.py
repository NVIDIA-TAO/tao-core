# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ApplicationFactory: compose core contracts, harness and integration providers."""

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.llm import AgentModelConfig, ModelCapabilities, ModelRef
from khai.core.contracts.scope import AccessScope
from khai.core.errors import KhaiError, ProviderError
from khai.core.llm.retry import RetryPolicy
from khai.core.telemetry import TelemetryRecorder
from khai.integrations.telemetry.store import SQLiteTelemetryStore
from khai.core.interfaces.knowledge import KnowledgePort
from khai.harness.agents.agent_tasks import AgentTasks, gear_agent_tasks
from khai.harness.agents.cv_agent import (
    CV_AGENT,
    cv_agent_binding,
    cv_agent_definition,
)
from khai.harness.agents.definitions import AgentCatalog, ExecutionLimits
from khai.harness.agents.feedback_agent import (
    FEEDBACK_AGENT,
    feedback_agent_binding,
    feedback_agent_definition,
)
from khai.harness.agents.intake import IntakeAgent, intake_definition
from khai.harness.agents.khai_cv_tool import KhaiCvToolSettings, khai_cv_bindings
from khai.harness.agents.plan_supervisor import (
    PLAN_SUPERVISOR,
    PlanSupervisor,
    plan_supervisor_definition,
)
from khai.harness.agents.retrieval import RetrievalPolicy
from khai.harness.agents.task_agent import SubAgent
from khai.harness.context import EstimatedTokenCounter
from khai.harness.context.builder import ContextBuilder
from khai.harness.context.retrieval import RetrievalPorts
from khai.harness.cv.knowledge import catalog_policy, ingest_catalog
from khai.harness.cv.loop.actions import run_action
from khai.harness.cv.loop.backend import CvPlanBackend
from khai.harness.cv.loop.session import SessionConfig, model_catalog, storage_paths
from khai.harness.logs import log_event
from khai.harness.planning.coordinator import PlanRuntime
from khai.harness.runtime.engine import ChatService
from khai.harness.sessions.lifecycle import (
    SessionBinding,
    SessionLifecycle,
    SessionStores,
)
from khai.harness.tools.dispatcher import ToolDispatcher
from khai.harness.tools.registry import ToolRegistry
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
from khai.apps.config.llm import VLM_API_KEY_ENV_VAR, LLMSettings
from khai.apps.config.worker_listener import WorkerListenerConfig
from khai.apps.host.gpu_smoke import GpuSmokeRunner

if TYPE_CHECKING:
    from khai.integrations.compute.backends.registered import RegisteredCompute
    from khai.integrations.compute.connections import HostWorkerListener

_LOGGER = logging.getLogger(__name__)
JOURNAL_DIR = "journal"  # <execution root>/journal: the compute controller's journal of its Projects and Jobs

PROVIDER_NAME = "openai-compatible"

PRIVATE_DIRECTORY_MODE = 0o700
OBJECTS_AT_ONCE = 8  # the objects one batch of the gateway's uploads or downloads moves at the same time


@dataclass(frozen=True, kw_only=True)
class Application:
    """Composed providers; the SQLite store opens per-operation connections and needs no close.

    ``storage_endpoints`` holds the S3 credentials users add at runtime, in memory only; the
    gateway signs object URLs with them and never sends them to workers. ``worker_listener`` is
    built but not started: whoever runs the application starts it inside its event loop and
    closes it on shutdown. It signs the object URLs of its workers' transfer Jobs. ``gpu_smoke``
    runs smoke tests on that listener's workers and exists exactly when the listener does.
    ``cv_compute`` runs the gear sessions' Jobs on those workers when the khai-cv config has a
    ``data_gear.execution`` section; it is
    started on the event loop too.
    """

    config: AppConfig
    store: SQLiteAgentStore
    sessions: SessionLifecycle
    storage_endpoints: S3EndpointRegistry
    chat: ChatService | None = None
    worker_listener: "HostWorkerListener | None" = None
    gpu_smoke: GpuSmokeRunner | None = None
    cv_compute: "RegisteredCompute | None" = None
    plans: PlanRuntime | None = None
    knowledge: KnowledgeResources | None = None
    telemetry_store: SQLiteTelemetryStore | None = None
    telemetry: TelemetryRecorder | None = None

    async def close_resources(self) -> None:
        """Close application-owned RAG resources after chat/plan work has stopped."""
        try:
            if self.knowledge is not None:
                await self.knowledge.close()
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

    def __init__(self, config: AppConfig) -> None:
        self._config = config

    async def open(self) -> Application:
        """Create or validate the database schema and return the composed application."""
        config = self._config
        if config.llm is not None:
            config = replace(config, llm=await resolve_llm_settings(config.llm))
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
        storage_endpoints = S3EndpointRegistry(telemetry=recorder)
        uploads = partial(_move_objects, storage_endpoints, _put_object, telemetry=recorder)
        downloads = partial(_move_objects, storage_endpoints, _get_object, telemetry=recorder)
        try:
            if config.knowledge is not None:
                resources = await open_knowledge(config.knowledge, config.scope, telemetry=recorder)
            chat = None
            plans = None
            worker_listener = gpu_smoke = cv_compute = None
            if config.worker_listener is not None:
                # Only gear Jobs (KHAI_WORK_DIR set) ever need the LLM's key on a worker.
                worker_listener = _build_worker_listener(
                    config.worker_listener,
                    storage_endpoints,
                    telemetry_store,
                    config.llm if config.cv is not None else None,
                )
            if config.cv is not None:  # the site's model files come from its catalog sources
                from khai.integrations.model_sources import model_store

                config = replace(config, cv=replace(config.cv, model_store=model_store, telemetry=recorder))
            if config.cv is not None and config.llm is not None:
                # The CV methods that call an LLM (the Astra gap analysis) ask the gap analysis' own VLM
                # endpoint (KHAI_VLM_*), else the gateway's LLM; a plan may ask either, each with its own
                # key, and a VLM model or endpoint a plan's request chooses is checked there before it is
                # proposed.
                cv = replace(
                    config.cv,
                    llm_endpoint=_llm_endpoint(config.llm),
                    vlm_endpoint=_vlm_endpoint(config.llm),
                    credentials=_job_credentials(config.llm),
                    vlm_check=vlm_check(config.llm),
                )
                config = replace(config, cv=cv)
            execution = _gear_execution(config.cv) if worker_listener is not None else None
            if execution is not None:
                from khai.integrations.compute.backends.registered import RegisteredCompute

                cv_compute = RegisteredCompute.on_listener(
                    worker_listener,
                    execution.root / JOURNAL_DIR,
                    execution.worker_id,
                    uploads=uploads,
                    downloads=downloads,
                    telemetry=recorder,
                )
                config = replace(config, cv=replace(config.cv, compute=cv_compute))
            _log_paths(config, execution)
            if worker_listener is not None:
                gpu_smoke = GpuSmokeRunner(
                    worker_listener,
                    storage_endpoints,
                    config.gpu_smoke,
                    cv=config.cv,
                    uploads=uploads,
                    downloads=downloads,
                )
            if config.llm is not None:
                catalog = None
                if config.cv is not None and config.cv_knowledge:
                    catalog = await _catalog_knowledge(config.cv, store.knowledge, config.scope)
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
                agents = await asyncio.to_thread(
                    _build_agents,
                    _AgentSettings(
                        llm=config.llm,
                        cv=config.cv,
                        gateway=config.gateway_agent,
                        knowledge=catalog,
                        rag=config.knowledge,
                        telemetry=recorder,
                    ),
                    retrieval,
                )
                plans = _plan_runtime(config.cv, agents, config.plans, recorder)
                chat = ChatService(
                    sessions,
                    store.coordinator,
                    agents.intake,
                    on_plans_changed=plans.wake if plans is not None else None,
                    telemetry=recorder,
                )
            return Application(
                config=config,
                store=store,
                sessions=sessions,
                storage_endpoints=storage_endpoints,
                worker_listener=worker_listener,
                gpu_smoke=gpu_smoke,
                cv_compute=cv_compute,
                chat=chat,
                plans=plans,
                knowledge=resources,
                telemetry_store=telemetry_store,
                telemetry=recorder,
            )
        except BaseException:
            try:
                if chat is not None:
                    await chat.close()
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


def _build_worker_listener(
    settings: WorkerListenerConfig,
    endpoints: S3EndpointRegistry,
    telemetry_store: SQLiteTelemetryStore | None = None,
    llm: LLMSettings | None = None,
) -> "HostWorkerListener":
    """Create the worker listener with open enrollment; constructing it opens no socket.

    It signs the object URLs its workers ask for while running transfers, with ``endpoints``, and
    gives them the API keys of the gateway's inference endpoints (``_job_credentials``: the LLM's,
    and the gap analysis VLM's unless it is empty) for the Jobs that call one (their
    ``ContainerSpec.credentials``); no credential without ``llm``.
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
    )


def _llm_endpoint(llm: LLMSettings) -> dict[str, str]:
    """The gateway's LLM endpoint as the params of a CV method that calls one (``model``,
    ``base_url``, ``api_key_env``: KHAI_LLM_MODEL, KHAI_LLM_BASE_URL and the name of the API key's
    variable, KHAI_LLM_API_KEY unless KHAI_LLM_API_KEY_ENV renames it)."""
    return {"model": llm.model_name, "base_url": llm.base_url, "api_key_env": llm.api_key_env_var}


def _vlm_endpoint(llm: LLMSettings) -> dict[str, str] | None:
    """The gap analysis' own VLM endpoint as the same params (KHAI_VLM_MODEL, KHAI_VLM_BASE_URL and
    KHAI_VLM_API_KEY, the variable its Jobs name even when it is empty); None when onboarding set
    none."""
    if llm.vlm_base_url is None:
        return None
    return {"model": llm.vlm_model, "base_url": llm.vlm_base_url, "api_key_env": VLM_API_KEY_ENV_VAR}


def _job_credentials(llm: LLMSettings) -> dict[str, str]:
    """The API keys the gateway gives gear Jobs, by the variable holding each, with the base URL each
    may be sent to (``GearSite.credentials``): the LLM's, and the gap analysis VLM's when it has a
    value (an endpoint that needs no key is asked without one)."""
    credentials = {llm.api_key_env_var: llm.base_url}
    if llm.vlm_base_url is not None and llm.vlm_api_key_set:
        credentials[VLM_API_KEY_ENV_VAR] = llm.vlm_base_url
    return credentials


def _log_paths(config: AppConfig, execution: Any) -> None:
    """Log where the gateway keeps its state (``gateway.paths``), once at start: the conversation
    database (sessions, requests, invocations, memory), the telemetry and knowledge databases when they
    are on and, with the CV service, its work folder (``KHAI_WORK_DIR``), the gateway's logs, the
    khai-cv config, the CV service's state (``storage_paths``: its database, the plans' records and
    deliveries, the Job folders, the runner's artifacts, the gear sessions, the site's stores) and the
    compute journal."""
    paths: dict[str, Any] = {"database": config.database.path}
    if config.telemetry.enabled:
        paths["telemetry"] = config.telemetry.database_path(config.database.path)
    if config.knowledge is not None:
        paths["knowledge"] = config.knowledge.path
    cv = config.cv
    if cv is not None:
        paths |= {"work_dir": cv.work_dir, "logs": cv.log_dir, "cv_config": cv.config_path}
        try:
            paths |= storage_paths(SessionConfig.load(cv.config_path, cv.work_dir))
        except KhaiError as error:  # the CV service reports it where it loads its config
            paths["cv_state"] = f"unknown ({error.code})"
        if execution is not None:
            paths["compute_journal"] = execution.root / JOURNAL_DIR
    log_event(_LOGGER, "gateway.paths", **{name: str(path) for name, path in paths.items()})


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
    intake: IntakeAgent
    supervisor: PlanSupervisor | None = None
    gear: AgentTasks | None = None


def _plan_runtime(
    cv: KhaiCvToolSettings | None,
    agents: _Agents,
    settings: PlanRuntimeSettings,
    telemetry: TelemetryRecorder | None = None,
) -> PlanRuntime | None:
    """The plan scheduler and executor threads, with the CV settings and an enabled runtime; the
    executor answers the gears' decisions with the gear agent."""
    if cv is None or agents.supervisor is None or not settings.enabled:
        return None
    return PlanRuntime(
        CvPlanBackend(
            cv.config_path,
            partial(
                run_action,
                compute=cv.compute,
                model_store=cv.model_store,
                base=cv.work_dir,
                telemetry=cv.telemetry,
                llm_endpoint=cv.llm_endpoint,
                vlm_endpoint=cv.vlm_endpoint,
                credentials=cv.credentials,
                vlm_check=cv.vlm_check,
            ),
        ),
        agents.supervisor,
        settings.poll_seconds,
        settings.max_executing_plans,
        agents.gear,
        telemetry=telemetry,
    )


@dataclass(frozen=True, kw_only=True)
class _AgentSettings:
    llm: LLMSettings
    cv: KhaiCvToolSettings | None
    gateway: AgentRef
    knowledge: RetrievalPolicy | None = None
    rag: KnowledgeSettings | None = None
    telemetry: TelemetryRecorder | None = None


async def _catalog_knowledge(
    cv: KhaiCvToolSettings, knowledge: KnowledgePort, scope: AccessScope
) -> RetrievalPolicy | None:
    """Ingest the configured CV catalog into the structured knowledge store and return the policy
    that retrieves it; None (logged) when the catalog cannot be read (e.g. the production catalog
    is not implemented yet)."""
    try:
        snapshot = await ingest_catalog(
            knowledge, model_catalog(cv.config_path, cv.work_dir, cv.llm_endpoint, cv.vlm_endpoint), scope
        )
    except KhaiError as error:
        _LOGGER.warning("CV catalog knowledge not available: %s", error.info.message)
        return None
    return catalog_policy(snapshot)


def _build_agents(settings: _AgentSettings, retrieval: RetrievalPorts) -> _Agents:
    """Compose the OpenAI-compatible provider and the khai.harness agents on it, each from its
    definition, over one context builder. With the khai.cv settings, one tool registry holds every
    khai.cv action binding and the ``cv_agent`` and ``feedback_agent`` bindings, and one dispatcher
    runs them for all agents, each limited to its role's tools: Intake (its agent instructions, the
    ``cv_agent`` and ``feedback_agent`` tools and the Intake-role khai.cv tools), the CV agent, the
    Feedback agent (it explains a failure or a plan's history from its evidence, with read-only
    tools), the plan supervisor (run in the plan executor) and the gear agent (the agent tasks that
    answer the gears' decisions). The CV agent
    gets the CV catalog knowledge when it was ingested; Intake retrieves only the configured
    documents and lists the catalog with its ``catalog`` tool, which has every model, where the
    retrieved records can be a subset. All agents use the same provider and model.

    The provider reads the API key from the environment variable named in the settings at
    call time; the key is not stored here.
    """
    from khai.integrations.llm.openai import (
        OpenAICompatibleConfig,
        OpenAICompatibleProvider,
        OutputTokenParameter,
    )

    llm, cv = settings.llm, settings.cv
    model = ModelRef(provider=PROVIDER_NAME, name=llm.model_name)
    capabilities = ModelCapabilities(
        max_context_tokens=llm.max_context_tokens,
        max_output_tokens=llm.max_output_tokens,
        supports_tools=cv is not None,
    )
    provider = OpenAICompatibleProvider(
        OpenAICompatibleConfig(
            model=model,
            capabilities=capabilities,
            base_url=llm.base_url,
            api_key_env_var=llm.api_key_env_var,
            timeout_seconds=llm.timeout_seconds,
            max_response_bytes=llm.max_response_bytes,
            output_token_parameter=OutputTokenParameter(llm.output_token_parameter),
            allow_http=llm.allow_http,
        ),
        telemetry=settings.telemetry,
    )
    agent_model = AgentModelConfig(model=model, max_output_tokens=llm.max_output_tokens)
    registry = ToolRegistry(khai_cv_bindings(cv) if cv is not None else ())
    counter = None
    policy = None
    if llm.compaction is not None:
        policy = llm.compaction.policy()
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
    if cv is None:
        limits = ExecutionLimits(
            max_model_turns=1,
            max_tool_calls=0,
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
        )
        if policy is not None:
            definition = replace(definition, compaction=policy)
        return _Agents(intake=IntakeAgent(definition, provider, builder))
    internal = cv.limits(*context)
    definitions = AgentCatalog(
        definitions=(
            cv_agent_definition(
                agent_model,
                internal,
                agent_knowledge_policy(settings.rag, settings.knowledge, "intent"),
            ),
            feedback_agent_definition(agent_model, internal),
            plan_supervisor_definition(agent_model, internal),
            intake_definition(
                settings.gateway,
                agent_model,
                cv.limits(*context, gateway=True),
                llm.history_messages,
                cv,
                agent_knowledge_policy(settings.rag, None, "text"),  # the catalog: its `catalog` tool
            ),
        )
    )
    if policy is not None:
        definitions = AgentCatalog(
            definitions=tuple(replace(item, compaction=policy) for item in definitions.definitions)
        )
    registry.register(cv_agent_binding(SubAgent(definitions.resolve(CV_AGENT), provider, builder)))
    registry.register(feedback_agent_binding(SubAgent(definitions.resolve(FEEDBACK_AGENT), provider, builder)))
    supervisor = PlanSupervisor(definitions.resolve(PLAN_SUPERVISOR), provider, builder)
    intake = IntakeAgent(definitions.resolve(settings.gateway), provider, builder)
    gear = gear_agent_tasks(
        provider, agent_model, llm.turn_timeout_seconds, telemetry=settings.telemetry, retries=retries
    )
    return _Agents(intake=intake, supervisor=supervisor, gear=gear)


def _gear_execution(cv: Any) -> Any:
    """The khai-cv config's ``data_gear.execution`` (``GearExecution``); None without one."""
    if cv is None or not Path(cv.config_path).is_file():
        return None
    from khai.harness.cv.loop.session import SessionConfig

    return SessionConfig.load(Path(cv.config_path), cv.work_dir).gear_execution
