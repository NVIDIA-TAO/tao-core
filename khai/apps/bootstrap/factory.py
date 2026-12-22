# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ApplicationFactory: compose core contracts, harness and integration providers."""

import asyncio
import hashlib
import logging
import threading
from contextlib import AsyncExitStack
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
from khai.harness.agents.tool_support import KhaiCvToolSettings
from khai.harness.context import EstimatedTokenCounter
from khai.harness.context.builder import ContextBuilder
from khai.harness.context.retrieval import RetrievalPorts
from khai.harness.cv.knowledge import catalog_policy, ingest_catalog
from khai.harness.cv.plan.gateway import CvPlans, plan_paths
from khai.harness.cv.planner.model_catalog import CvModelCatalog
from khai.harness.cv.site import DERIVED_DIR, CvConfig
from khai.harness.logs import log_event
from khai.harness.planning.coordinator import PlanRuntime
from khai.harness.runtime.engine import ChatService
from khai.harness.sessions.lifecycle import (
    SessionBinding,
    SessionLifecycle,
    SessionStores,
)
from khai.harness.skills import load_skills
from khai.harness.tools.dispatcher import ToolDispatcher
from khai.harness.tools.registry import ToolRegistry
from khai.harness.tools.sandbox import (
    SANDBOX_SKILL, SANDBOX_TOOL_REFS, sandbox_bindings,
)
from khai.integrations.storage.s3_endpoints import S3EndpointRegistry
from khai.integrations.storage.sqlite import SQLiteAgentStore, SQLiteStoreConfig

from khai.apps.bootstrap.agent_execution import IntakeExecution, intake_execution
from khai.apps.bootstrap.session_inputs import HostSessionInputs
from khai.apps.bootstrap.knowledge import (
    KnowledgeResources,
    agent_knowledge_policy,
    open_knowledge,
)
from khai.apps.bootstrap.llm import resolve_llm_settings, vlm_check
from khai.apps.config.app import AppConfig
from khai.apps.config.cv import PlanRuntimeSettings
from khai.apps.config.execution import ExecutionSettings, WorkerChannel
from khai.apps.config.knowledge import KnowledgeSettings
from khai.apps.config.llm import LLMSettings
from khai.apps.config.worker_listener import WorkerListenerConfig
from khai.apps.config.workspace import RESTART
from khai.apps.host.gpu_smoke import GpuSmokeRunner

if TYPE_CHECKING:
    from ssl import SSLContext

    from khai.core.interfaces.sandbox import CodeSandbox, ScriptProvenanceStore
    from khai.core.interfaces.targets import TargetExecutor
    from khai.integrations.compute.backends.registered import WorkerComputes
    from khai.integrations.compute.connections import HostWorkerListener
    from khai.integrations.sandbox.worker_inventory import WorkerInventory
    from khai.integrations.sandbox.gpu import GpuExecution
    from khai.core.interfaces.sandbox import GatewaySandbox
    from khai.integrations.llm.relay import NemoRelay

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
    runs smoke tests only on a general compute listener. In unified execution only enrolled
    workflow workers receive transfer and credential services for their own jobs.
    ``cv_compute`` runs the containers of the plans' steps on those workers (``WorkerComputes``); it is
    started on the event loop too. ``cv_plans``: the plans, when the gateway has a CV configuration.
    """

    config: AppConfig
    store: SQLiteAgentStore
    sessions: SessionLifecycle
    storage_endpoints: S3EndpointRegistry
    chat: ChatService | None = None
    worker_listener: "HostWorkerListener | None" = None
    targets: "TargetExecutor | None" = None
    gpu_smoke: GpuSmokeRunner | None = None
    cv_compute: "WorkerComputes | None" = None
    cv_plans: CvPlans | None = None
    plans: PlanRuntime | None = None
    knowledge: KnowledgeResources | None = None
    telemetry_store: SQLiteTelemetryStore | None = None
    telemetry: TelemetryRecorder | None = None
    # The gateway's system health check (its probe file in the work folder), run by the app's lifespan.
    health: SystemHealth | None = None
    relay: "NemoRelay | None" = None
    # A plan step gets a private sandbox with only its declared inputs. A session may use another provider.
    plan_sandbox: "GatewaySandbox | None" = None
    sandbox: "CodeSandbox | None" = None
    gpu: "GpuExecution | None" = None

    def host_inputs(self, work: Path, *private_files: Path) -> HostSessionInputs | None:
        """Distinguish private worker snapshots from read-only host mounts."""
        from khai.integrations.sandbox.targets import TargetExecution

        closed = self.cv_plans.closed_folders if self.cv_plans is not None else tuple
        unified = self.config.execution.unified
        store = self.targets.store if isinstance(self.targets, TargetExecution) else None
        if unified is not None:
            if self.sandbox is None and self.gpu is None and store is None:
                return None
            protected = (
                *_private_stores(self.config), *private_files, unified.root, *unified.private_files,
                *((self.gpu.root,) if self.gpu else ()),
            )
            return HostSessionInputs(
                closed=closed, sandbox=self.sandbox, gpu=self.gpu, work=work, protected=protected, target_store=store,
            )
        channel = self.config.execution.targets
        if channel is not None and store is not None:
            protected = (*_private_stores(self.config), *private_files, *channel.private_files)
            return HostSessionInputs(closed=closed, sandbox=None, work=work, protected=protected, target_store=store)
        cpu = self.config.execution.cpu
        if cpu is not None and cpu.workspace == "session":
            from khai.integrations.sandbox.cpu import CpuSession

            if not isinstance(self.sandbox, CpuSession):
                raise ValidationError("invalid_config", "CPU session provider unavailable")
            protected = (*_private_stores(self.config), *private_files, *cpu.private_files)
            return HostSessionInputs(closed=closed, sandbox=self.sandbox, work=work, protected=protected)
        enrollment = self.config.execution.gpu
        if enrollment is not None and self.gpu is not None:
            protected = (*_private_stores(self.config), *private_files, *enrollment.private_files, self.gpu.root)
            return HostSessionInputs(closed=closed, sandbox=None, work=work, protected=protected, gpu=self.gpu)
        if self.sandbox is None or self.config.execution.mode != "scratch" or self.config.exec_in_place:
            return None
        from khai.integrations.sandbox.session import OpenShellSandbox

        if not isinstance(self.sandbox, OpenShellSandbox):
            return None
        protected = (*_private_stores(self.config), *private_files)
        if self.gpu is not None:
            protected = (*protected, self.gpu.root)
        return HostSessionInputs(closed=closed, sandbox=self.sandbox, work=work, protected=protected, gpu=self.gpu)

    async def publish_dataset(self, session_id: str, name: str) -> Path:
        """Publish an explicitly granted, staged dataset on behalf of a trusted application caller."""
        from khai.apps.bootstrap.cv_sandbox import CvScriptGrants
        from khai.integrations.sandbox.local_session import LocalSandbox

        if not isinstance(self.sandbox, LocalSandbox) or not isinstance(self.sandbox.inputs, CvScriptGrants):
            raise ValidationError("dataset_not_granted", "No dataset publication grants are configured")
        session = await self.sessions.restore(session_id)
        return await self.sandbox.inputs.publish(self.sandbox, session.key, name)

    async def close_resources(self) -> None:
        """Close application-owned plans, RAG resources and agents' sandboxes after chat/plan work has
        stopped."""
        try:
            async with AsyncExitStack() as stack:
                if self.relay is not None:
                    stack.push_async_callback(asyncio.to_thread, self.relay.close)
                if self.plan_sandbox is not None and self.plan_sandbox is not self.sandbox:
                    stack.push_async_callback(self.plan_sandbox.close)
                if self.sandbox is not None:
                    stack.push_async_callback(self.sandbox.close)
                if self.gpu is not None:
                    stack.push_async_callback(self.gpu.close)
                if self.knowledge is not None:
                    stack.push_async_callback(self.knowledge.close)
                if self.cv_plans is not None:
                    stack.push_async_callback(asyncio.to_thread, self.cv_plans.close)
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
            provenance=store.provenance,
        )
        binding = SessionBinding(scope=config.scope, gateway=config.gateway_agent)
        sessions = SessionLifecycle(stores, binding, telemetry=recorder)
        resources = None
        chat = None
        sandbox = gpu = plan_sandbox = None
        cv_plans = None
        relay = _nemo_relay(config)
        storage_endpoints = S3EndpointRegistry(telemetry=recorder)
        uploads = partial(_move_objects, storage_endpoints, _put_object, telemetry=recorder)
        downloads = partial(_move_objects, storage_endpoints, _get_object, telemetry=recorder)
        try:
            if config.knowledge is not None:
                resources = await open_knowledge(config.knowledge, config.scope, telemetry=recorder)
            plans = None
            worker_listener = gpu_smoke = cv_compute = None
            execution = await asyncio.to_thread(_gear_execution, config.cv) if config.worker_listener else None
            worker_files = None  # the files that go over the worker channel
            if execution is not None:
                worker_files = await asyncio.to_thread(GatewayFiles, execution.root / RELAY_DIR)
            inventory = None
            if config.execution.unified is not None:
                from khai.integrations.sandbox.worker_inventory import load_inventory

                inventory = await asyncio.to_thread(load_inventory, config.execution.unified.root)
                inventory.check_routes(
                    pytorch=config.execution.gpu_root is not None, training=config.cv is not None,
                )
                worker_listener = await asyncio.to_thread(
                    _build_unified_listener, config, inventory, telemetry_store,
                    jobs=_sent_jobs(execution), files=worker_files, endpoints=storage_endpoints,
                )
            elif config.execution.targets is not None:
                worker_listener = await asyncio.to_thread(_build_target_listener, config, telemetry_store)
            elif config.execution.cpu is not None or config.execution.gpu is not None:
                worker_listener = await asyncio.to_thread(_build_openshell_listener, config, telemetry_store)
            elif config.worker_listener is not None:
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
            if execution is not None:
                from khai.integrations.compute.backends.registered import WorkerComputes

                training = worker_listener.for_workers(inventory.select("training")) if inventory else worker_listener
                cv_compute = WorkerComputes(
                    training,
                    execution.root / JOURNAL_DIR,
                    execution.worker_id,
                    uploads=uploads,
                    downloads=downloads,
                    relay=worker_files,
                    telemetry=recorder,
                )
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
                _workflow_plans, config.cv, worker_listener, cv_now, step_model, lambda: plan_sandbox
            )
            _log_paths(config, execution)
            targets = None
            if config.execution.target_root is not None or (inventory and inventory.targets):
                from khai.integrations.sandbox.targets import TargetExecution

                registered = inventory is not None or config.execution.targets is not None
                endpoint = worker_listener.for_targets(inventory.select("targets")) if inventory else worker_listener
                targets = await asyncio.to_thread(
                    TargetExecution, inventory.root if inventory else config.execution.target_root,
                    registered=registered, listener=endpoint if registered else None, inventory=inventory,
                )
                log_event(_LOGGER, "gateway.execution.targets", mode=config.execution.mode, approval="per_job")
            sandbox = await asyncio.to_thread(
                _code_sandbox, config, cv_plans, worker_listener=worker_listener, inventory=inventory
            )
            if cv_plans is not None and config.execution.mode != "off":
                # Worker sessions have no access to the plan's local inputs. Only the step agent
                # receives the private child of the workflow sandbox.
                if callable(getattr(sandbox, "private", None)):
                    plan_sandbox = sandbox
                elif config.execution.mode != "auto" or sandbox is not None:
                    plan_sandbox = await asyncio.to_thread(_plan_sandbox, config, cv_plans, private_only=True)
            if config.execution.gpu_root is not None and (inventory or sandbox or config.execution.gpu):
                from khai.integrations.sandbox.gpu import GpuExecution

                endpoint = worker_listener.for_workers(inventory.select("pytorch")) if inventory else worker_listener
                gpu = await asyncio.to_thread(
                    GpuExecution, endpoint, config.scope, config.execution.gpu_root, config.execution.gpu_image,
                    inputs_active=sandbox.has_inputs if sandbox is not None and not inventory else None,
                    openshell=inventory is not None or config.execution.gpu is not None,
                    physical_reservations=inventory is not None,
                )
            if worker_listener is not None and not (
                inventory or config.execution.cpu or config.execution.gpu or config.execution.targets
            ):
                gpu_smoke = GpuSmokeRunner(
                    worker_listener, storage_endpoints, cv_plans.smoke_tests if cv_plans else None
                )
            if live is not None:
                live.profiles.listener = worker_listener if config.cv is not None else None

            async def prepare(llm):
                nonlocal chat, plans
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
                def build(model_settings, cv_settings):
                    return _build_agents(_AgentSettings(
                        llm=model_settings, cv=cv_settings, gateway=config.gateway_agent,
                        knowledge=catalog, rag=config.knowledge, telemetry=recorder,
                        restart_command=RESTART[live.mode] if live else "", sandbox=sandbox, relay=relay,
                        plans=cv_plans, supervised=lambda: cv_now().plans_enabled,
                        execution=config.execution, gpu=gpu, provenance=store.provenance, targets=targets,
                        skill_roots=config.skill_roots, protected=_private_stores(config),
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
                targets=targets if inventory or config.execution.targets else None,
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
                plan_sandbox=plan_sandbox,
                relay=relay,
                gpu=gpu,
            )
        except BaseException:
            try:
                async with AsyncExitStack() as stack:
                    stack.push_async_callback(asyncio.to_thread, relay.close)
                    if cv_plans is not None:
                        stack.push_async_callback(asyncio.to_thread, cv_plans.close)
                    if plan_sandbox is not None and plan_sandbox is not sandbox:
                        stack.push_async_callback(plan_sandbox.close)
                    if sandbox is not None:
                        stack.push_async_callback(sandbox.close)
                    if gpu is not None:
                        stack.push_async_callback(gpu.close)
                    if chat is not None:
                        stack.push_async_callback(chat.close)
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


def _listener_context(channel: WorkerChannel) -> "SSLContext | None":
    """Never fall back to ws if TLS verification or certificate loading fails."""
    if channel.trusted_ws:
        return None
    from khai.integrations.compute.connections import listener_tls

    return listener_tls(ca=channel.ca, cert=channel.cert, key=channel.key)


def _build_unified_listener(
    config: AppConfig, inventory: "WorkerInventory", telemetry_store: SQLiteTelemetryStore | None,
    *, jobs: SentJobs | None = None, files: GatewayFiles | None = None, endpoints: S3EndpointRegistry | None = None,
) -> "HostWorkerListener":
    """Enroll each worker once. Providers receive only their capability's worker view."""
    from khai.integrations.compute.connections import HostWorkerListener, WorkerBinding

    channel, listener = config.execution.unified, config.worker_listener
    if channel is None or listener is None or channel.root != inventory.root:
        raise ValidationError("invalid_config", "Invalid shared worker enrollment")
    for member in inventory.members:
        channel.check_pin(member.certificate_sha256)
    bindings = tuple(
        WorkerBinding(
            worker_id=member.worker_id, target_id=member.target_id, scope=config.scope,
            certificate_sha256=member.certificate_sha256, trusted_ws=channel.trusted_ws, gpu_devices=member.devices,
            target_worker=member.runtime == "openshell-target", target_images=member.target_images,
            workflow=member.runtime == "docker",
        ) for member in inventory.members
    )
    workflow = {}
    if any(binding.workflow for binding in bindings):
        from khai.integrations.compute.object_urls import ObjectUrlSigner

        workflow = dict(
            jobs=jobs, files=files, credentials=tuple(_job_credentials(config.llm)) if config.llm else (),
            object_urls=ObjectUrlSigner(endpoints, expires_seconds=listener.object_url_expiry_seconds)
            if endpoints is not None else None,
        )
    return HostWorkerListener(
        listener.host, listener.port, workers=bindings, telemetry_store=telemetry_store,
        ssl_context=_listener_context(channel), **workflow,
    )


def _build_target_listener(
    config: AppConfig, telemetry_store: SQLiteTelemetryStore | None,
) -> "HostWorkerListener":
    """Only enrolled target workers may connect. Aliases share one worker binding."""
    from khai.integrations.compute.connections import HostWorkerListener, WorkerBinding
    from khai.integrations.sandbox.target_config import workers

    channel, listener, root = config.execution.targets, config.worker_listener, config.execution.target_root
    if channel is None or listener is None or root is None:
        raise ValidationError("invalid_config", "Missing OpenShell target listener configuration")
    bindings = {}
    for worker in workers(root).values():
        if worker.target_id is None:
            raise ValidationError("invalid_config", "openshell-targets requires a v3 inventory")
        channel.check_pin(worker.certificate_sha256)
        bindings[worker.worker_id] = WorkerBinding(
            worker_id=worker.worker_id, target_id=worker.target_id, scope=config.scope,
            certificate_sha256=worker.certificate_sha256, trusted_ws=channel.trusted_ws,
            gpu_devices=worker.gpu_devices, target_worker=True,
        )
    return HostWorkerListener(
        listener.host, listener.port, workers=tuple(bindings.values()), telemetry_store=telemetry_store,
        ssl_context=_listener_context(channel),
    )


def _build_openshell_listener(
    config: AppConfig, telemetry_store: SQLiteTelemetryStore | None,
) -> "HostWorkerListener":
    """Restrict the listener to one worker without granting access to model or storage credentials."""
    from khai.integrations.compute.connections import HostWorkerListener, WorkerBinding

    worker = config.execution.cpu or config.execution.gpu
    listener = config.worker_listener
    if worker is None or listener is None:
        raise ValidationError("invalid_config", "Missing OpenShell worker listener configuration")
    binding = WorkerBinding(
        worker_id=worker.worker_id, target_id=worker.target_id, scope=config.scope,
        certificate_sha256=worker.certificate_sha256, trusted_ws=worker.trusted_ws,
        gpu_devices=config.execution.gpu.devices if config.execution.gpu else (),
    )
    return HostWorkerListener(
        listener.host, listener.port, workers=(binding,), telemetry_store=telemetry_store,
        ssl_context=_listener_context(worker),
    )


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


def _plan_sandbox(
    config: AppConfig, cv_plans: CvPlans | None = None, *, private_only: bool = False
) -> "GatewaySandbox | None":
    """Where agents run their scripts, with plans: the site's datasets and the plans'
    folders readable, nothing else of the host. What no decision may depend on stays closed in them
    (``CvPlans.closed_folders``). For a gateway in an OpenShell sandbox
    (``config.exec_in_place``) on a kernel with Landlock, in place, each script narrowed first. For a
    gateway on the host (``config.exec_image``), in OpenShell sandboxes, when the SDK (the extra
    ``sandbox``) and an OpenShell gateway are there; whether it answers is seen when a script runs. What
    another gateway left is deleted in the background. None otherwise: agents then have no ``exec_bash`` or
    ``exec_python``."""
    if config.cv is None or not (config.exec_in_place or config.exec_image):
        return None
    from khai.integrations.sandbox import confine, local, openshell

    if config.exec_in_place:
        missing = None if confine.supported() else "this kernel has no Landlock to narrow them with"
    else:
        missing = openshell.missing()
    if missing is not None:
        _LOGGER.warning("Agents run no scripts: %s", missing)
        return None
    try:
        paths = {} if private_only else _cv_paths(config.cv)
    except KhaiError:  # the plans report it where they load their config
        paths = {}
    folders = {
        "read_only": tuple(paths[name] for name in ("datasets", "plans") if name in paths),
        "closed": cv_plans.closed_folders if cv_plans is not None else tuple,
        "writable": () if private_only else _derived_folder(Path(config.cv.work_dir)),
    }
    if config.exec_in_place:
        sandbox: Any = local.LocalSandbox(local.LocalSandboxSettings(**folders))
    else:
        site = hashlib.sha256(str(Path(config.cv.work_dir).resolve()).encode()).hexdigest()[:16]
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


def _private_stores(config: AppConfig) -> tuple[Path, ...]:
    paths = [config.database.path, *config.skill_roots]
    if config.execution.target_root is not None:
        paths.append(config.execution.target_root)
    if config.telemetry.enabled:
        paths.append(config.telemetry.database_path(config.database.path))
    if config.knowledge is not None:
        paths.append(config.knowledge.path)
    return tuple(paths)


def _code_sandbox(
    config: AppConfig, cv_plans: CvPlans | None = None,
    *, worker_listener: "HostWorkerListener | None" = None, inventory: "WorkerInventory | None" = None,
) -> "CodeSandbox | None":
    """Select an execution provider at startup. Run filesystem and launcher checks off the event loop."""
    policy = config.execution

    def disabled(reason: str, *, warn: bool = True) -> None:
        if warn:
            _LOGGER.warning("Agents run no scripts: %s", reason)
        log_event(_LOGGER, "gateway.execution", mode=policy.mode, backend="none", tools=[], reason=reason)

    def ready(backend: str, **limits: Any) -> None:
        tools_available = config.llm is not None and config.llm.supports_tools
        tools = [ref.name for ref in SANDBOX_TOOL_REFS]
        log_event(
            _LOGGER, "gateway.execution", mode=policy.mode, backend=backend,
            tools=tools if tools_available else [],
            reason=None if tools_available else "waiting for a tool-capable model",
            max_tool_calls=policy.max_tool_calls if config.cv is None else config.cv.max_tool_calls,
            **limits,
        )

    if policy.unified is not None:
        if inventory is None or worker_listener is None or worker_listener.open_enrollment:
            raise ValidationError("invalid_config", "Unified OpenShell execution requires enrolled workers")
        log_event(
            _LOGGER, "gateway.execution", mode=policy.mode, backend="openshell",
            workers=len(inventory.members), targets=len(inventory.targets), cpu=inventory.cpu is not None,
            pytorch=bool(inventory.select("pytorch")), training=bool(inventory.select("training")),
        )
        if inventory.cpu is None:
            return None
        from khai.integrations.sandbox.cpu import CpuSession

        return CpuSession(
            worker_listener.for_workers(inventory.select("scratch")), inventory.root / "state" / "cpu-jobs",
            inventory.cpu.image, unified=True,
        )
    if policy.gpu is not None:
        if worker_listener is None or worker_listener.open_enrollment:
            raise ValidationError("invalid_config", "OpenShell GPU execution requires its dedicated listener")
        binding = worker_listener.binding(policy.gpu.worker_id)
        if (
            binding.scope != config.scope or binding.target_id != policy.gpu.target_id
            or binding.trusted_ws != policy.gpu.trusted_ws
            or binding.certificate_sha256 != policy.gpu.certificate_sha256
            or binding.gpu_devices != policy.gpu.devices
        ):
            raise ValidationError("invalid_config", "GPU listener differs from worker enrollment")
        log_event(_LOGGER, "gateway.execution", mode=policy.mode, backend="openshell-gpu",
                  scripts=policy.gpu_root is not None, managed=config.cv is not None)
        return None
    if policy.targets is not None:
        if worker_listener is None or worker_listener.open_enrollment:
            raise ValidationError("invalid_config", "OpenShell targets require their dedicated listener")
        return None
    if policy.mode == "targets":
        return None
    if policy.mode == "off":
        return disabled("disabled by configuration", warn=False)
    if policy.mode == "auto" and config.cv is None:
        return disabled("auto requires CV, use scratch for standalone scripts", warn=False)
    if policy.mode == "auto" and config.cv is not None and policy.cgroup_parent is None:
        from khai.apps.bootstrap.cv_sandbox import INPUTS_FILE

        # Explicit session grants must never fall back to site-wide access.
        if not (config.cv.work_dir / INPUTS_FILE).is_symlink() and not (config.cv.work_dir / INPUTS_FILE).exists():
            return _plan_sandbox(config, cv_plans)
    if policy.cpu is not None:
        if worker_listener is None or worker_listener.open_enrollment:
            raise ValidationError("invalid_config", "OpenShell CPU execution requires its dedicated listener")
        enrollment = worker_listener.binding(policy.cpu.worker_id)
        if (
            enrollment.scope != config.scope or enrollment.target_id != policy.cpu.target_id
            or enrollment.trusted_ws != policy.cpu.trusted_ws
            or enrollment.certificate_sha256 != policy.cpu.certificate_sha256
        ):
            raise ValidationError("invalid_config", "OpenShell CPU worker enrollment mismatch")
        from khai.integrations.sandbox.cpu import CpuExecution, CpuSession

        provider = CpuSession if policy.cpu.workspace == "session" else CpuExecution
        cpu = provider(worker_listener, config.database.path.parent / "cpu-jobs", policy.cpu.image)
        ready("openshell-cpu", cpu_cores=2, memory_bytes=4 * 1024**3, workspace=policy.cpu.workspace)
        return cpu
    if config.llm is not None and not config.llm.supports_tools:
        return disabled("the configured model does not support tools")
    if not config.exec_in_place:
        if config.exec_image is None:
            return disabled("no execution provider in this deployment", warn=policy.mode == "scratch")
        if policy.mode != "scratch":
            return disabled("host-managed OpenShell requires explicit scratch mode", warn=False)
        if policy.cgroup_parent is not None:
            return disabled("a local cgroup parent cannot be applied to a host-managed sandbox")
        from khai.integrations.sandbox.session import MAX_RUNNING, OpenShellSandbox, OpenShellSandboxSettings

        remote = OpenShellSandboxSettings(image=config.exec_image)
        host = OpenShellSandbox(remote)
        try:
            host.preflight()
        except KhaiError as error:
            return disabled(f"OpenShell preflight failed ({error.code})")
        ready(
            "openshell", max_running=MAX_RUNNING, max_sandboxes=remote.max_sandboxes,
            cpu_cores=2, memory_bytes=4 * 1024**3, max_processes=2048, disk_quota=False,
        )
        return host

    from khai.integrations.sandbox import session_confine as confine
    from khai.integrations.sandbox.local_session import LocalSandbox, LocalSandboxSettings

    if not confine.supported():
        return disabled("no Landlock support for script confinement on this kernel or architecture")
    try:
        protected = _private_stores(config)
        if any(path.resolve().is_relative_to(root) for path in protected for root in confine.SYSTEM_READ):
            return disabled("a private database is in a system directory readable by scripts")
        confine.check_launcher()
        grants = None
        if policy.mode == "auto" and config.cv is not None:
            from khai.apps.bootstrap.cv_sandbox import cv_script_grants

            grants = cv_script_grants(
                config.cv, config.scope, protected_paths=protected,
                closed=cv_plans.closed_folders if cv_plans is not None else tuple,
            )
        settings = LocalSandboxSettings(inputs=grants, cgroup_parent=policy.cgroup_parent)
        sandbox = LocalSandbox(settings)
        reaped = sandbox.reap()
    except KhaiError as error:
        return disabled(f"execution preflight failed ({error.code})")
    except OSError:
        return disabled("the confined launcher or private workspace is unavailable")

    ready(
        "local", max_running=settings.max_running,
        cpu_seconds=settings.cpu_seconds, memory_bytes=settings.memory_bytes, file_bytes=settings.file_bytes,
        max_processes=settings.max_processes if settings.cgroup_parent else None,
        capabilities=sandbox.capabilities(), reaped=reaped,
    )
    return sandbox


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
    listener.site_credentials = config.server_keys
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
    )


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
    sandbox: "CodeSandbox | None" = None
    execution: ExecutionSettings = ExecutionSettings()
    skill_roots: tuple[Path, ...] = ()
    protected: tuple[Path, ...] = ()
    provenance: "ScriptProvenanceStore | None" = None
    targets: "TargetExecutor | None" = None
    gpu: "GpuExecution | None" = None
    plans: CvPlans | None = None
    supervised: Callable[[], bool] = lambda: True
    relay: "NemoRelay | None" = None


def _nemo_relay(config: AppConfig) -> "NemoRelay":
    """The NeMo Relay gateways for the harness endpoint, kept beside the database (owner-only); none
    starts until a ``KHAI_NEMO_RELAY=true`` model profile asks for one."""
    from khai.integrations.llm.relay import NemoRelay

    base = Path(config.database.path).parent if config.database.path else Path.home() / ".khai"
    return NemoRelay(base / "nemo-relay")


def _harness_endpoint(llm: LLMSettings, relay: "NemoRelay | None") -> tuple[str, bool | None, bool]:
    """The harness provider's base URL, HTTP flag and trace-header flag: through NeMo Relay when
    ``KHAI_NEMO_RELAY`` is on and Relay runs (headers on, so Relay groups each session's calls), else
    the configured endpoint as it is."""
    if llm.nemo_relay is not None and relay is not None:
        options = llm.nemo_relay
        routed = relay.route(
            llm.base_url,
            binary=options.binary,
            otlp_endpoint=options.otlp_endpoint,
            service_name=options.service_name,
        )
        if routed is not None:
            return routed, True, True
    return llm.base_url, llm.allow_http, llm.trace_headers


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
    if cv is not None and not llm.supports_tools:
        raise ValidationError("invalid_llm_setting", "CV requires a tool-capable model or KHAI_CV_ENABLED=false")
    scripts = (
        (settings.sandbox is not None or settings.targets is not None or settings.gpu is not None)
        and llm.supports_tools and settings.execution.mode != "off"
    )
    cpu = settings.execution.cpu
    disposable = cpu is not None and cpu.workspace == "disposable"
    if cpu is not None and (
        cv is not None or getattr(settings.sandbox, "disposable", False) is not disposable
        or (not disposable and getattr(settings.sandbox, "session_workspace", False) is not True)
        or settings.gpu is not None or settings.targets is not None or settings.provenance is None
    ):
        raise ValidationError("invalid_config", "Expected the dedicated OpenShell CPU provider")
    # Only a workflow sandbox can be shared with the CV agent and supervisor.
    # Session providers retain private grants and cannot guarantee cleanup on gateway restart.
    cv_scripts = (
        cv is not None and scripts and settings.execution.mode == "auto"
        and callable(getattr(settings.sandbox, "private", None))
    )
    model = ModelRef(provider=PROVIDER_NAME, name=llm.model_name)
    capabilities = ModelCapabilities(
        max_context_tokens=llm.max_context_tokens,
        max_output_tokens=llm.max_output_tokens,
        supports_tools=cv is not None or scripts or bool(settings.skill_roots and llm.supports_tools),
    )
    base_url, allow_http, traced = _harness_endpoint(llm, settings.relay)
    chat_config = OpenAICompatibleConfig(
        model=model,
        capabilities=capabilities,
        base_url=base_url,
        api_key_env_var=None if llm.anonymous else llm.api_key_env_var,
        timeout_seconds=llm.timeout_seconds,
        max_response_bytes=llm.max_response_bytes,
        output_token_parameter=OutputTokenParameter(llm.output_token_parameter),
        allow_http=allow_http,
        trace_headers=traced,
    )
    provider = OpenAICompatibleProvider(chat_config, telemetry=settings.telemetry)
    agent_model = AgentModelConfig(model=model, max_output_tokens=llm.max_output_tokens)
    registry = ToolRegistry(plan_tool_bindings(plans, settings.supervised) if plans is not None else ())
    scripts_index = (SANDBOX_SKILL,) if scripts and not disposable else ()
    skills = None
    if cv is not None:
        questions = {name: pipeline.asks for name, pipeline in plans.pipelines.items()}
        skills = replace(load_skills(plans.skills.root, extra=settings.skill_roots), questions=questions)
    elif scripts_index or settings.skill_roots:
        skills = load_skills(extra=settings.skill_roots)
    if skills is not None:
        registry.register(skills.binding())
    partner_skills = skills.extra_names if skills is not None and llm.supports_tools else ()
    planning = skills.masters() if cv is not None else ()
    session = IntakeExecution()
    if cv_scripts:
        for binding in sandbox_bindings(settings.sandbox):
            registry.register(binding)
    elif scripts:
        session = intake_execution(
            settings.execution, skills, sandbox=settings.sandbox, gpu=settings.gpu, targets=settings.targets,
            provenance=settings.provenance, cv=cv, protected=settings.protected,
        )
        for binding in session.tools:
            registry.register(binding)

    def with_skills(definition: AgentDefinition, *, intake: bool = True) -> AgentDefinition:
        names = planning
        if intake:
            names = (*names, *session.skills, *partner_skills)
        if not scripts or (not intake and not cv_scripts):
            return skills.add_to(definition, names) if names else definition
        if cv_scripts:
            return skills.add_to(
                replace(definition, allowed_tools=(*definition.allowed_tools, *SANDBOX_TOOL_REFS)),
                (*names, *scripts_index),
            )
        tools = (*definition.allowed_tools, *(binding.ref for binding in session.tools))
        definition = replace(
            definition, allowed_tools=tools, instructions=definition.instructions + session.instructions,
        )
        granted = tuple(dict.fromkeys((*scripts_index, *names)))
        return skills.add_to(definition, granted) if granted else definition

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
        calls = settings.execution.max_tool_calls if scripts or partner_skills else 0
        limits = ExecutionLimits(
            max_model_turns=calls + 1,
            max_tool_calls=calls,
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
        return _Agents(intake=intake_agent(with_skills(definition)))
    internal = cv.limits(*context)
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
    cv_definition, gateway_definition = with_skills(cv_definition, intake=False), with_skills(gateway_definition)
    definitions = AgentCatalog(
        definitions=(cv_definition, feedback_agent_definition(agent_model, internal), gateway_definition)
    )
    if policy is not None:
        definitions = AgentCatalog(
            definitions=tuple(replace(item, compaction=policy) for item in definitions.definitions)
        )
    registry.register(cv_agent_binding(SubAgent(definitions.resolve(CV_AGENT), provider, builder)))
    # the Feedback agent's observations of past plans, written by the same model: registered before the
    # agent, whose tools must all be available when its definition is validated.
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
        trace_headers=llm.trace_headers,  # KHAI_LLM_TRACE_HEADERS only: KHAI_NEMO_RELAY routes the harness
    )
    plan_provider = OpenAICompatibleProvider(plan_config, telemetry=settings.telemetry)
    definition = plan_supervisor_definition(plan_model, internal, skills, sandbox=cv_scripts)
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
