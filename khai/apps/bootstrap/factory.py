# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ApplicationFactory: compose core contracts, harness and integration providers.

``open`` is a short sequence of subsystem builders: the state stores and session lifecycle
(``_open_state``), the object transfers (``factory_objects``), the worker listener and compute
backend (``_open_execution``/``factory_worker``), the knowledge resources, and the LLM, agents,
plan runtime and chat service (``_open_agents``/``factory_agents``)."""

import asyncio
import logging
import threading
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from khai.core.contracts.llm import AgentModelConfig, ModelCapabilities, ModelRef
from khai.core.errors import KhaiError
from khai.core.llm.retry import RetryPolicy
from khai.core.telemetry import TelemetryRecorder
from khai.harness.agents.agent_tasks import gear_agent_tasks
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
from khai.harness.agents.khai_cv_tool import (
    KhaiCvToolSettings,
    khai_cv_bindings,
    run_action_async,
)
from khai.harness.agents.plan_observations import plan_observations_binding
from khai.harness.agents.plan_supervisor import (
    PlanSupervisor,
    plan_supervisor_definition,
)
from khai.harness.agents.task_agent import SubAgent
from khai.harness.context import EstimatedTokenCounter
from khai.harness.context.builder import ContextBuilder
from khai.harness.context.retrieval import RetrievalPorts
from khai.harness.cv.loop.actions import run_action
from khai.harness.cv.loop.backend import CvPlanBackend
from khai.harness.cv.loop.session import SessionConfig, gear_site, load_site, storage_paths
from khai.harness.planning.coordinator import PlanRuntime
from khai.harness.logs import log_event
from khai.harness.runtime.engine import ChatService
from khai.harness.tools.dispatcher import ToolDispatcher
from khai.harness.tools.registry import ToolRegistry
from khai.harness.sessions.lifecycle import (
    SessionBinding,
    SessionLifecycle,
    SessionStores,
)
from khai.integrations.knowledge.router import CollectionKnowledgeRouter
from khai.integrations.model_sources import model_store
from khai.integrations.storage.s3_endpoints import S3EndpointRegistry
from khai.integrations.storage.sqlite import SQLiteAgentStore, SQLiteStoreConfig
from khai.integrations.telemetry.resource_monitoring import SystemHealth
from khai.integrations.telemetry.store import SQLiteTelemetryStore

from khai.apps.bootstrap.factory_agents import (
    PROVIDER_NAME,
    _Agents,
    _AgentSettings,
    _catalog_knowledge,
)
from khai.apps.bootstrap.factory_objects import (
    OBJECTS_AT_ONCE,  # noqa: F401  (kept importable here)
    _get_object,
    _move_objects,
    _put_object,
)
from khai.apps.bootstrap.factory_worker import _build_worker_listener, _gear_execution, _job_credentials
from khai.apps.bootstrap.knowledge import (
    KnowledgeResources,
    agent_knowledge_policy,
    open_knowledge,
)
from khai.apps.bootstrap.llm import resolve_llm_settings, vlm_check
from khai.apps.bootstrap.providers import load, provider_module
from khai.apps.config.app import AppConfig
from khai.apps.config.cv import PlanRuntimeSettings

from khai.apps.config.workspace import RESTART
from khai.apps.host.gpu_smoke import GpuSmokeRunner

if TYPE_CHECKING:
    from khai.core.interfaces.llm import LLMPort
    from khai.harness.agents.agent_tasks import AgentTasks
    from khai.harness.context.summaries import CompactionPolicy
    from khai.integrations.compute.backends.registered import RegisteredCompute
    from khai.integrations.compute.connections import HostWorkerListener

_LOGGER = logging.getLogger(__name__)
JOURNAL_DIR = "journal"  # <execution root>/journal: the compute controller's journal of its Projects and Jobs

PRIVATE_DIRECTORY_MODE = 0o700


@dataclass(frozen=True, kw_only=True)
class Application:
    """Composed providers; the SQLite store opens per-operation connections and needs no close.

    ``storage_endpoints`` holds the S3 credentials users add at runtime, in memory only; the
    gateway signs object URLs with them and never sends them to workers. ``worker_listener`` is
    built but not started: whoever runs the application starts it inside its event loop and
    closes it on shutdown. It signs the object URLs of its workers' transfer Jobs. ``gpu_smoke``
    runs smoke tests on that listener's workers and exists exactly when the listener does.
    ``cv_compute`` runs the gear sessions' Jobs on those workers when the khai-cv config has a
    ``gears.data.execution`` section; it is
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
    health: SystemHealth | None = None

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
        store, telemetry_store, recorder = await _open_state(config)
        sessions = _session_lifecycle(config, store, recorder)
        storage_endpoints = S3EndpointRegistry(telemetry=recorder)
        uploads = partial(_move_objects, storage_endpoints, _put_object, telemetry=recorder)
        downloads = partial(_move_objects, storage_endpoints, _get_object, telemetry=recorder)
        resources = None
        chat = None
        try:
            if config.knowledge is not None:
                resources = await open_knowledge(config.knowledge, config.scope, telemetry=recorder)
            worker_listener, gpu_smoke, cv_compute, config = _open_execution(
                config, storage_endpoints, telemetry_store, uploads, downloads, recorder
            )
            if live is not None:
                live.profiles.listener = worker_listener if config.cv is not None else None
            plans = None
            if config.llm is not None or live is not None:
                plans, chat = await _open_agents(
                    config, store, sessions, resources, recorder, live=live
                )
            _prefetch_cv_describes(config.cv, cv_compute)
            # The health check's folder: the work folder, else the database's (none for an in-memory
            # one).
            work_dir = config.cv.work_dir if config.cv is not None else None
            database = Path(config.database.path).parent if config.database.path else None
            folders = [Path(folder) for folder in (work_dir, database) if folder]
            health = (
                SystemHealth(folders[0], "gateway", databases=tuple(folders)) if folders else None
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
                health=health,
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


async def _open_state(
    config: AppConfig,
) -> tuple[SQLiteAgentStore, SQLiteTelemetryStore | None, TelemetryRecorder | None]:
    """The telemetry recorder and the session store over one SQLite database, the telemetry store
    closed again when the store cannot be opened."""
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
    return store, telemetry_store, recorder


def _session_lifecycle(
    config: AppConfig, store: SQLiteAgentStore, recorder: TelemetryRecorder | None
) -> SessionLifecycle:
    """The session lifecycle over the store's session, request, invocation, exchange, memory and
    coordinator views."""
    stores = SessionStores(
        sessions=store.sessions,
        requests=store.requests,
        invocations=store.invocations,
        exchanges=store.exchanges,
        memory=store.memory,
        coordinator=store.coordinator,
    )
    binding = SessionBinding(scope=config.scope, gateway=config.gateway_agent)
    return SessionLifecycle(stores, binding, telemetry=recorder)


PREFETCH_START_SECONDS = 300.0


def _prefetch_cv_describes(
    cv: KhaiCvToolSettings | None, compute: Any
) -> threading.Thread | None:
    """Start the site's describe fetch in the background when its store lacks documents
    (``describes.start_fetch_for_planning``): the app's open does not wait for it, and a chat turn
    that needs the offers waits for this one fetch instead of running a second one. The compute
    backend's calls need the loop the app start binds, so a daemon thread starts the fetch once
    ``compute.wait_started`` reports it (the returned thread, for tests). A prefetch that cannot
    start is logged, never raised: planning fetches on demand as before."""
    if cv is None or compute is None:
        return None
    try:
        config = SessionConfig.load(cv.config_path, cv.work_dir)
        context = load_site(config.site, bindings=False)
        if context.stores is None:
            return None
        site = gear_site(config, context, compute)
    except Exception:
        _LOGGER.warning("could not prepare the describe prefetch", exc_info=True)
        return None
    prefetch = threading.Thread(
        target=_prefetch_describes,
        args=(site, compute, config.site),
        daemon=True,
        name="khai-cv-describe-prefetch",
    )
    prefetch.start()
    return prefetch


def _prefetch_describes(site: Any, compute: Any, site_path: Path) -> None:
    """The prefetch thread: start the fetch once the compute backend runs."""
    try:
        if not compute.wait_started(PREFETCH_START_SECONDS):
            _LOGGER.warning("describe prefetch gave up: the compute backend never started")
            return
        if site.start_describe_fetch_for_planning():
            _LOGGER.info("describe prefetch started for %s", site_path)
    except Exception:
        _LOGGER.warning("could not start the describe prefetch", exc_info=True)


def _open_execution(
    config: AppConfig,
    storage_endpoints: S3EndpointRegistry,
    telemetry_store: SQLiteTelemetryStore | None,
    uploads: Any,
    downloads: Any,
    recorder: TelemetryRecorder | None,
) -> tuple["HostWorkerListener | None", GpuSmokeRunner | None, "RegisteredCompute | None", AppConfig]:
    """The worker listener, the CV settings' model store and LLM endpoints, the registered compute
    backend on the gear execution and the GPU smoke runner; the config it returns carries the CV
    additions."""
    worker_listener = gpu_smoke = cv_compute = None
    if config.worker_listener is not None:
        # Only gear Jobs in a configured workspace can receive the DEFT credential.
        worker_listener = _build_worker_listener(
            config.worker_listener,
            storage_endpoints,
            telemetry_store,
            config.llm if config.cv is not None else None,
        )
    if config.cv is not None:  # the site's model files come from its catalog sources
        config = replace(config, cv=replace(config.cv, model_store=model_store, telemetry=recorder))
    if config.cv is not None and config.llm is not None:
        # Plan inference is the DEFT profile's: its endpoint is the only one the CV methods that
        # call an LLM (the Astra gap analysis) may use, and Jobs get only its credential.
        cv = replace(
            config.cv,
            plans_enabled=config.llm.deft is not None,
            vlm_endpoint=config.llm.deft.method_params() if config.llm.deft else None,
            credentials=_job_credentials(config.llm),
            vlm_check=vlm_check(config.llm),
        )
        config = replace(config, cv=cv)
    execution = _gear_execution(config.cv) if worker_listener is not None else None
    if execution is not None:
        cv_compute = load("compute", "registered").on_listener(
            worker_listener,
            execution.root / JOURNAL_DIR,
            execution.worker_id,
            uploads=uploads,
            downloads=downloads,
            telemetry=recorder,
            workers=tuple(worker.id for worker in execution.workers),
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
    return worker_listener, gpu_smoke, cv_compute, config


async def _open_agents(
    config: AppConfig,
    store: SQLiteAgentStore,
    sessions: SessionLifecycle,
    resources: KnowledgeResources | None,
    recorder: TelemetryRecorder | None,
    live=None,
) -> tuple[Any, ChatService]:
    """The CV catalog's knowledge, the agents on the harness and DEFT providers, the plan runtime
    and the chat service; without an LLM none of these exist. ``prepare(llm)`` composes them for
    one model profile, so a ``/model`` change rebuilds them live (``GatewayConfiguration``)."""
    chat = plans = None

    async def prepare(llm):
        nonlocal chat, plans
        catalog = None
        if config.cv is not None and config.cv_knowledge:
            catalog = await _catalog_knowledge(config.cv, store.knowledge, config.scope)
        provider = store.knowledge
        if resources is not None:
            provider = CollectionKnowledgeRouter(
                {
                    "cv-catalog": store.knowledge,
                    **{name: resources.store.knowledge for name in config.knowledge.collections},
                }
            )
        retrieval = RetrievalPorts(memory=store.memory, knowledge=provider)
        cv = config.cv
        if cv is not None:
            cv = replace(
                cv,
                plans_enabled=llm.deft is not None,
                current_settings=(lambda: live.profiles.current[1]) if live else None,
                vlm_endpoint=llm.deft.method_params() if llm.deft else None,
                credentials=_job_credentials(llm),
                vlm_check=vlm_check(llm),
            )

        def build(model_settings, cv_settings):
            return _build_agents(
                _AgentSettings(
                    llm=model_settings,
                    cv=cv_settings,
                    gateway=config.gateway_agent,
                    knowledge=catalog,
                    rag=config.knowledge,
                    telemetry=recorder,
                    restart_command=RESTART[live.mode] if live else "",
                ),
                retrieval,
            )

        agents = await asyncio.to_thread(build, llm, cv)
        workspace = (
            SessionConfig.load(Path(cv.config_path), cv.work_dir).workspace
            if live and cv
            else None
        )
        first_runtime = plans is None
        runtime = plans or _plan_runtime(
            cv, agents, config.plans, recorder, live.profiles if live else None
        )

        def activate():
            nonlocal chat, plans
            if live is not None:
                live.profiles.install(llm, cv, agents, build, workspace)
            plans = runtime
            wake = plans.wake if plans else None
            if chat is None:
                chat = ChatService(
                    sessions,
                    store.coordinator,
                    agents.intake,
                    on_plans_changed=wake,
                    telemetry=recorder,
                    proposal_pending=(
                        partial(_proposal_pending, cv) if cv is not None else None
                    ),
                )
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
    return plans, chat


async def _proposal_pending(settings: KhaiCvToolSettings, owner: str) -> bool:
    """True when the session's owner has a plan proposal waiting for approval; False when the
    check itself cannot run (a turn's forced ``cv_agent`` then just falls back)."""
    try:
        output = await run_action_async(settings, owner, "plan-proposal", {})
    except KhaiError:
        return False
    return bool(output.get("proposal"))


def _plan_runtime(
    cv: KhaiCvToolSettings | None,
    agents: _Agents,
    settings: PlanRuntimeSettings,
    telemetry: TelemetryRecorder | None = None,
    profiles=None,
) -> PlanRuntime | None:
    """The plan scheduler and executor threads, with the CV settings and an enabled runtime; the
    executor answers the gears' decisions with the gear agent. ``profiles`` (the live
    ``PlanProfiles``) resolves each plan's own DEFT profile and agents from its recorded binding."""
    if cv is None or agents.supervisor is None or not settings.enabled:
        return None

    def run(path, owner, action, arguments):
        selected = profiles.for_plan(arguments.get("plan_id"))[1] if profiles else cv
        return run_action(
            path,
            owner,
            action,
            arguments,
            compute=selected.compute,
            model_store=selected.model_store,
            base=selected.work_dir,
            telemetry=selected.telemetry,
            llm_endpoint=selected.llm_endpoint,
            vlm_endpoint=selected.vlm_endpoint,
            credentials=selected.credentials,
            vlm_check=selected.vlm_check,
        )

    runtime = PlanRuntime(
        CvPlanBackend(cv.config_path, run),
        agents.supervisor,
        settings.poll_seconds,
        settings.max_executing_plans,
        agents.gear,
        telemetry=telemetry,
    )
    if profiles:

        def select(plan_id):
            selected = profiles.for_plan(plan_id)[2]
            return selected.supervisor, selected.gear

        runtime.executor.select_agents = select
    return runtime




def _model_capabilities(settings: _AgentSettings) -> ModelCapabilities:
    """The shared model's limits; it supports tools only when the CV settings bind them."""
    llm = settings.llm
    return ModelCapabilities(
        max_context_tokens=llm.max_context_tokens,
        max_output_tokens=llm.max_output_tokens,
        supports_tools=settings.cv is not None,
    )


def _agent_provider(
    settings: _AgentSettings, model: ModelRef, capabilities: ModelCapabilities
) -> "LLMPort":
    """The OpenAI-compatible provider the harness agents share. It reads the API key from the
    environment variable named in the settings at call time; the key is not stored here."""
    openai = provider_module("llm", PROVIDER_NAME)
    return openai.OpenAICompatibleProvider(
        _agent_provider_config(settings, model, capabilities),
        telemetry=settings.telemetry,
    )


def _agent_provider_config(
    settings: _AgentSettings, model: ModelRef, capabilities: ModelCapabilities
):
    """The provider's typed config (the harness profile's endpoint, limits and dialect)."""
    openai = provider_module("llm", PROVIDER_NAME)
    llm = settings.llm
    return openai.OpenAICompatibleConfig(
        model=model,
        capabilities=capabilities,
        base_url=llm.base_url,
        api_key_env_var=None if llm.anonymous else llm.api_key_env_var,
        timeout_seconds=llm.timeout_seconds,
        max_response_bytes=llm.max_response_bytes,
        output_token_parameter=openai.OutputTokenParameter(llm.output_token_parameter),
        allow_http=llm.allow_http,
        requires_reasoning_replay=llm.requires_reasoning_replay,
    )


def _agent_runtime(
    settings: _AgentSettings, capabilities: ModelCapabilities, retrieval: RetrievalPorts
) -> tuple[ToolRegistry, ContextBuilder, RetryPolicy, "CompactionPolicy | None"]:
    """The tool registry, dispatcher, context builder and retry policy the agents share; the
    compaction policy exists only when the LLM settings configure it."""
    llm = settings.llm
    registry = ToolRegistry(khai_cv_bindings(settings.cv) if settings.cv is not None else ())
    counter, policy = None, None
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
    return registry, builder, retries, policy


def _intake_only(
    settings: _AgentSettings,
    provider: "LLMPort",
    builder: ContextBuilder,
    agent_model: AgentModelConfig,
    policy: "CompactionPolicy | None",
) -> _Agents:
    """Intake alone without the CV settings: one model turn, no tools, no compaction by
    default."""
    llm = settings.llm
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
        effort=llm.effort,
    )
    if policy is not None:
        definition = replace(definition, compaction=policy)
    return _Agents(
        intake=IntakeAgent(_restart_instructions(settings, definition), provider, builder)
    )


def _agent_definitions(
    settings: _AgentSettings,
    cv: KhaiCvToolSettings,
    agent_model: AgentModelConfig,
    context: tuple[int, int, float],
    policy: "CompactionPolicy | None",
) -> AgentCatalog:
    """The CV, Feedback, plan-supervisor and Intake definitions, each with its role's limits
    and knowledge policy. Intake lists the catalog with its ``catalog`` tool, which has every
    model, where its retrieved records can be a subset."""
    llm = settings.llm
    internal = cv.limits(*context)
    definitions = AgentCatalog(
        definitions=(
            cv_agent_definition(
                agent_model,
                internal,
                agent_knowledge_policy(settings.rag, settings.knowledge, "intent"),
            ),
            feedback_agent_definition(agent_model, internal),
            intake_definition(
                settings.gateway,
                agent_model,
                cv.limits(*context, gateway=True),
                llm.history_messages,
                cv,
                agent_knowledge_policy(settings.rag, None, "text"),  # the catalog: its `catalog` tool
                effort=llm.effort,
            ),
        )
    )
    if policy is not None:
        definitions = AgentCatalog(
            definitions=tuple(replace(item, compaction=policy) for item in definitions.definitions)
        )
    return definitions


def _cv_agent(definitions: AgentCatalog, provider: "LLMPort", builder: ContextBuilder) -> SubAgent:
    """The CV agent as one of Intake's sub-agent tools."""
    return SubAgent(definitions.resolve(CV_AGENT), provider, builder)


def _feedback_agent(
    definitions: AgentCatalog, provider: "LLMPort", builder: ContextBuilder
) -> SubAgent:
    """The Feedback agent as Intake's other sub-agent tool, explaining failures and history."""
    return SubAgent(definitions.resolve(FEEDBACK_AGENT), provider, builder)


def _intake_agent(
    settings: _AgentSettings,
    definitions: AgentCatalog,
    provider: "LLMPort",
    builder: ContextBuilder,
) -> IntakeAgent:
    """The conversational gateway agent, told the /model and restart commands it relays."""
    return IntakeAgent(
        _restart_instructions(settings, definitions.resolve(settings.gateway)), provider, builder
    )


def _restart_instructions(settings: _AgentSettings, definition):
    """The gateway-CLI commands the agent can tell the user about (``restart_command`` empty: this
    is not a managed gateway)."""
    if not settings.restart_command:
        return definition
    instructions = definition.instructions
    if settings.cv is None:
        instructions += (
            "\nUse /model in the CLI to change khai llm (Intake and CV) or deft vlm "
            "(supervisor, gear decisions and Astra). Use /hugging_face and /ngc_api for registry keys."
        )
    instructions += "\nAfter changing /system settings, restart the gateway with " + settings.restart_command
    return replace(definition, instructions=instructions)


def _plan_supervisor(
    plan_model: AgentModelConfig,
    internal: ExecutionLimits,
    provider: "LLMPort",
    builder: ContextBuilder,
    policy: "CompactionPolicy | None",
) -> PlanSupervisor:
    """The agent the plan executor runs to supervise each plan, on the DEFT profile's provider."""
    definition = plan_supervisor_definition(plan_model, internal)
    if policy is not None:
        definition = replace(definition, compaction=policy)
    return PlanSupervisor(definition, provider, builder)


def _gear_agent(
    settings: _AgentSettings,
    provider: "LLMPort",
    agent_model: AgentModelConfig,
    retries: RetryPolicy,
) -> "AgentTasks":
    """The agent tasks that answer the gears' decisions."""
    return gear_agent_tasks(
        provider,
        agent_model,
        settings.llm.turn_timeout_seconds,
        telemetry=settings.telemetry,
        retries=retries,
    )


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
    retrieved records can be a subset. Intake, the CV agent and Feedback use the harness provider
    (``llm``); the plan supervisor and the gear decisions use the DEFT profile's provider
    (``use_responses``); without one there are no plan agents.
    """
    llm, cv = settings.llm, settings.cv
    model = ModelRef(provider=PROVIDER_NAME, name=llm.model_name)
    capabilities = _model_capabilities(settings)
    chat_config = _agent_provider_config(settings, model, capabilities)
    openai = provider_module("llm", PROVIDER_NAME)
    provider = openai.OpenAICompatibleProvider(chat_config, telemetry=settings.telemetry)
    agent_model = AgentModelConfig(model=model, max_output_tokens=llm.max_output_tokens)
    registry, builder, retries, policy = _agent_runtime(settings, capabilities, retrieval)
    if cv is None:
        return _intake_only(settings, provider, builder, agent_model, policy)
    context = (llm.max_context_tokens, llm.context_reserve_tokens, llm.timeout_seconds)
    internal = cv.limits(*context)
    definitions = _agent_definitions(settings, cv, agent_model, context, policy)
    registry.register(cv_agent_binding(_cv_agent(definitions, provider, builder)))
    # the Feedback agent's observations of past plans, written by the same model: registered before the
    # agent, whose tools must all be
    registry.register(
        plan_observations_binding(
            cv, provider, agent_model, llm.timeout_seconds, telemetry=settings.telemetry, retries=retries
        )
    )
    registry.register(feedback_agent_binding(_feedback_agent(definitions, provider, builder)))
    intake = _intake_agent(settings, definitions, provider, builder)
    if llm.deft is None:
        return _Agents(intake=intake)
    profile = llm.deft
    plan_model = replace(agent_model, model=ModelRef(provider=PROVIDER_NAME, name=profile.model))
    plan_config = replace(
        chat_config,
        model=plan_model.model,
        base_url=profile.base_url,
        allow_http=profile.allow_http,
        api_key_env_var=profile.api_key_env_var if profile.api_key_set else None,
        use_responses=True,
    )
    plan_provider = openai.OpenAICompatibleProvider(plan_config, telemetry=settings.telemetry)
    supervisor = _plan_supervisor(plan_model, internal, plan_provider, builder, policy)
    gear = _gear_agent(settings, plan_provider, plan_model, retries)
    return _Agents(intake=intake, supervisor=supervisor, gear=gear)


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
