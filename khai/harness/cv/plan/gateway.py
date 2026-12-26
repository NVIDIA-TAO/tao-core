# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The CV plans of a gateway, with everything that runs them.

``CvPlans`` puts the parts together: the database, the file store, the steps, the engine, the CV domain and
the plans on top of them. What the site is like is in its configuration (``khai.harness.cv.site``). The rest
only the gateway knows, so it hands that in: its workers, its settings, where model files come from, and the
language model and the sandboxes of the agents that do steps.

    <folder of db>/plans.sqlite       the plans, their runs and every step
    <folder of db>/plans.plan-index.sqlite
                                      one row per plan, for the search over past plans
    <workspace>/<plan>/               a plan's own folder: its record, its workflow files, its steps, and what
                                      the user gets
    <data_gear root>/objects/         what the steps have made, by checksum
    <data_gear root>/steps/           the folders of the steps that run now, as their containers and
                                      sandboxes see them
    <data_gear root>/files.sqlite     which files the object storage and the workers have

The site's folders, skills and images stay as they are until the gateway starts again. Its servers can change
at any time (``/model``): a request takes the ones of that moment, and a plan keeps those that it was approved
with.
"""

import json
import threading
import time
from collections.abc import Callable, Collection, Mapping
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

from khai.core.contracts.worker_channels import machine_identity
from khai.core.cv.container import Root
from khai.core.cv.defaults import load as load_cv_defaults
from khai.core.errors import KhaiError, ValidationError
from khai.core.interfaces.sandbox import GatewaySandbox
from khai.core.workflow.cards import GATEWAY_SANDBOX, GPU_SANDBOX
from khai.core.workflow.names import StepType
from khai.harness.agents.step_agent import AgentModel
from khai.harness.cv.context import CvContext
from khai.harness.cv.defaults import SiteDefaults
from khai.harness.cv.deft.steps import deft_rules
from khai.harness.cv.formats import json_formats
from khai.harness.cv.hpo.propose import hpo_rules
from khai.harness.cv.jobs import JobTask
from khai.harness.cv.methods import site_servers
from khai.harness.cv.model.ladder import ladder_rules
from khai.harness.cv.objects import ObjectStore
from khai.harness.cv.plan.data import folder, held_out
from khai.harness.cv.plan.domain import CvDomain, CvSite
from khai.harness.cv.plan.past_plans import WorkflowPlans
from khai.harness.cv.plan.prepare import ModelFiles
from khai.harness.cv.plan.review import MAX_ROWS, REVIEW_SKILL
from khai.harness.cv.registries.models import ModelRegistry, catalog_specs
from khai.harness.cv.report.delivery import PlanReports, Usage
from khai.harness.cv.report.plan_index import PastPlans, index_path
from khai.harness.cv.site import CvConfig, site_context, site_stores, store_paths
from khai.harness.cv.site_skills import SiteSkills
from khai.harness.cv.stores import Stores
from khai.harness.readers import LogReader
from khai.harness.workflow.compile import Offer
from khai.harness.workflow.containers import Computes
from khai.harness.workflow.driver import DriverOptions
from khai.harness.workflow.engine import WorkflowEngine
from khai.harness.workflow.files import SiteFolder
from khai.harness.workflow.plans.backend import WorkflowPlanBackend
from khai.harness.workflow.plans.driver import PlanDriver
from khai.harness.workflow.plans.evidence import PlanEvidence
from khai.harness.workflow.plans.parts import PlanOptions, PlanParts
from khai.harness.workflow.plans.service import PlanService
from khai.harness.workflow.plans.store import PlanStore
from khai.harness.workflow.plans.work import PlanWork
from khai.harness.workflow.services import Services
from khai.harness.workflow.site_containers import ContainerSite, SiteContainers
from khai.harness.workflow.steps.agent import AgentSteps
from khai.harness.workflow.steps.code import CodeSteps
from khai.harness.workflow.steps.command import CommandTask
from khai.harness.workflow.steps.docker import DockerSteps
from khai.harness.workflow.steps.exchange import Exchange
from khai.harness.workflow.store import WorkflowStore

DATABASE = "plans.sqlite"
OBJECTS_FOLDER, STEPS_FOLDER = "objects", "steps"
_GB = 1e9

ModelStore = Callable[[Path, Mapping[str, Any]], ModelFiles]


class ServerSettings(Protocol):
    """The servers of the gateway as its settings name them now. The endpoints: see ``site_context``.
    ``vlm_check`` raises a ``KhaiError`` for a vision model that the user may not or cannot use."""

    llm_endpoint: Mapping[str, str] | None
    vlm_endpoint: Mapping[str, str] | None
    sdg_endpoint: Mapping[str, Any] | None
    vlm_check: Callable[[str, str], None] | None


class CvPlans:
    """The plans of the site that ``config`` describes.

    ``computes``: the gateway's workers. ``settings``: its servers now. ``keys``: the environment variables
    whose values it gives to workers; a server whose key is not among them is called without one.
    ``model_store``: makes the folder of model files, with the places where they come from. ``agent_model``:
    the language model for the agents that do steps of a plan, by its id; None: it has none. ``sandbox``:
    where the scripts of these agents run on the gateway's machine, as far as it is known; None: nowhere.
    ``usage``: what a plan has used of the language model. ``log_dir``: the gateway's log files; None: it
    keeps none. ``driver``: how often the engine looks at what runs.

    ``skills`` has the skills and the images that the plans can use, KHAI's own and those of the site.
    ``service`` is what one can do with the plans, and ``backend`` what the plan threads see of them.
    ``evidence`` explains what went wrong with one, and ``past_plans`` searches and compares all.
    ``closed_folders`` is what the scripts of the agents may not read."""

    def __init__(
        self,
        config: CvConfig,
        computes: Computes,
        settings: Callable[[], ServerSettings],
        keys: Callable[[], Collection[str]],
        *,
        model_store: ModelStore | None = None,
        agent_model: Callable[[str], AgentModel | None] = lambda plan_id: None,
        sandbox: Callable[[], GatewaySandbox | None] = lambda: None,
        usage: Usage | None = None,
        log_dir: Path | None = None,
        clock: Callable[[], float] = time.time,
        options: PlanOptions | None = None,
        driver: DriverOptions = DriverOptions(),
    ) -> None:
        self.stores, self._defaults = _checked(config)
        self._computes, self._settings, self._keys = computes, settings, keys
        self._agent_model, self._sandbox = agent_model, sandbox
        self.skills, self._machine_id = SiteSkills.of(config), machine_identity()
        self._domains: dict[str, CvDomain] = {}  # of the plans, by the servers that they were approved with
        self._test_sets: dict[str, list[str]] = {}  # the folders of each plan's, which never change
        self._lock = threading.Lock()
        self._cards = self.skills.folders.cards()

        database = config.db.with_name(DATABASE)
        self.objects = ObjectStore(config.data_gear_root / OBJECTS_FOLDER)
        self._exchange = Exchange(self.objects, json_formats())
        self.engine_store = WorkflowStore(database, clock=clock)
        self.store = PlanStore(self.engine_store)
        models = ModelRegistry(catalog_specs(), defaults=load_cv_defaults())
        self._rules = {**deft_rules(self.objects), **hpo_rules(models), **ladder_rules()}
        self.containers = SiteContainers(computes, _container_site(config, self.stores))
        self.steps = DockerSteps(self.containers, self._tasks(models))
        self.agents = AgentSteps(
            self.containers, self._exchange, self.skills.folders, agent_model, sandbox, self.closed_folders
        )
        self.engine = WorkflowEngine(
            self.engine_store,
            {
                StepType.DOCKER: self.steps,
                StepType.CODE: CodeSteps(self._rules),
                StepType.AGENT: self.agents,
            },
            computes,
            options=driver,
            clock=clock,
            earlier_plans=self.store.earlier,
            holds=self.objects.holds,
        )
        self._site = CvSite(
            self.engine_store,
            self.objects,
            PlanReports(self.store, self.engine_store, self.objects, usage, clock),
            model_store(self.stores.models, self.stores.sources) if model_store else None,
            computes.workers,
            self._mined_rows,
            self.skills.own,
            self._offer,
        )
        self.parts = PlanParts(
            self.store,
            self.engine,
            self.domain,
            self.offer,
            config.workspace,
            options or PlanOptions(overdue_seconds=config.decision_overdue_seconds),
            self.containers.close_plan,
        )
        self.work = PlanWork(self.parts)
        self.driver = PlanDriver(self.work)
        self.service = PlanService(self.parts, changed=self.driver.wake)
        self.backend = WorkflowPlanBackend(self.service)
        self.evidence = PlanEvidence(self.parts, LogReader(log_dir), (self.stores.models,))
        self.past_plans = PastPlans(WorkflowPlans(self.store), config.workspace, index_path(database), clock)

    def close(self) -> None:
        """Let go of the runs, stop the agents that do steps, and close the database. Nothing may use the
        plans any more."""
        self.engine.close()
        self.agents.close()
        self.engine_store.close()

    # ---- the site, for a request or for a plan -------------------------------------------------------------
    def domain(self, plan_id: str | None) -> CvDomain:
        """The CV domain: for a request (None) with the gateway's servers as they are now, for a plan with
        those that it was approved with."""
        if plan_id is None:
            now = self._settings()
            servers = {
                "llm_endpoint": now.llm_endpoint,
                "vlm_endpoint": now.vlm_endpoint,
                "sdg_endpoint": now.sdg_endpoint,
            }
            return CvDomain(self.context(servers), self._defaults, self._site, now.vlm_check)
        servers = self.store.plan(plan_id).servers
        same = json.dumps(servers, sort_keys=True)
        with self._lock:
            if same not in self._domains:
                self._domains[same] = CvDomain(self.context(servers), self._defaults, self._site)
            return self._domains[same]

    def context(self, servers: Mapping[str, Any]) -> CvContext:
        """The site with these ``servers``."""
        return site_context(self.stores, **servers)

    def services(self, plan_id: str) -> Services:
        """The servers that the steps of a plan call."""
        keys = self._keys()
        servers = site_servers(self.domain(plan_id).context)
        found = {
            name: replace(server, key=server.key if server.key in keys else None)
            for name, server in servers.items()
        }
        return Services(found, self._machine_id)

    def offer(self, plan_id: str) -> Offer:
        """What the site has for a workflow file of a plan."""
        found = self._offer(self.domain(plan_id).context)
        return replace(found, runs=found.runs - {StepType.AGENT}) if self._without_agents(plan_id) else found

    def _offer(self, context: CvContext) -> Offer:
        """What the site has for a workflow file, with the servers of ``context``. A sandbox with GPUs is on a
        worker, and one that can make them may only be away for a moment. Whether there is a language model
        for the agents of steps can only be told for a plan."""
        here = frozenset() if self._sandbox() is None else frozenset({GATEWAY_SANDBOX})
        return Offer(
            cards=self._cards,
            fingerprint=self.skills.folders.fingerprint,
            images=self.skills.images,
            servers=frozenset(site_servers(context)),
            rules=frozenset(self._rules),
            runs=frozenset(StepType),
            sandboxes=here | {GPU_SANDBOX},
            workers=tuple(self._computes.workers()),
        )

    def _mined_rows(self) -> Mapping[str, int] | None:
        """Between which numbers the review of a round may limit its rows, as its step card says. None: its
        scripts cannot run here now."""
        if self._sandbox() is None:
            return None
        rule = self._cards[REVIEW_SKILL].outputs[MAX_ROWS]
        return {"min": rule["min"], "max": rule["max"]}

    def _without_agents(self, plan_id: str) -> bool:
        """Whether there is no language model for the agents of a plan's steps."""
        try:
            return self._agent_model(plan_id) is None
        except KhaiError:  # there is one that cannot be used now. The step that needs it says why
            return False

    def closed_folders(self) -> list[str]:
        """What no script of an agent may read, because no decision may depend on it: the test sets of all
        plans, and what a plan that has not ended has scored on its own. A test set stays closed when its plan
        has ended: the next plan may be judged by it too."""
        for plan_id, *_ in self.store.heads():
            if plan_id not in self._test_sets:
                data = self.store.plan(plan_id).spec["source_task"]["data"]
                self._test_sets[plan_id] = [folder(one) for role, one in data.items() if held_out(role, one)]
        test_sets = {one for found in self._test_sets.values() for one in found}
        return sorted(test_sets | {str(one) for one in self.evidence.closed_folders()})

    def _tasks(self, models: ModelRegistry) -> dict[str, Any]:
        """What runs in the containers, by the word on a step card."""
        return {
            "command": CommandTask(self._exchange, self.skills.folders, self.services),
            "job": JobTask(self.objects, self.services, models),
        }


def plan_paths(config: CvConfig) -> dict[str, str]:
    """Where the plans of a gateway keep their things, each folder and file by a short name: their database,
    their own folders, the site file, the folders that running containers see (``jobs``), what the steps have
    made (``objects``), and the site's ``datasets`` and ``models``."""
    paths = {"cv_database": config.db.with_name(DATABASE), "plans": config.workspace, "site": config.site}
    if config.data_gear_root is not None:
        paths["jobs"] = config.data_gear_root / STEPS_FOLDER
        paths["objects"] = config.data_gear_root / OBJECTS_FOLDER
    return {name: str(path) for name, path in {**paths, **store_paths(config.site)}.items()}


def _checked(config: CvConfig) -> tuple[Stores, SiteDefaults]:
    """The folders and the task defaults of a site that can run plans as workflows. ``ValidationError`` for
    any other site, and for a setting that would have no effect."""
    if config.data_gear_root is None or config.gear_execution is None:
        raise ValidationError(
            "invalid_config", "Plans that run as workflows need the data_gear section of the CV config"
        )
    stores = site_stores(config.site)
    if stores is None:
        raise ValidationError(
            "compute_mounts_need_stores",
            f"The containers of a plan see the site's data and model folders. Name them in {config.site}, as"
            " its stores",
            {"path": str(config.site)},
        )
    defaults = SiteDefaults.load(config.defaults) if config.defaults else SiteDefaults()
    if defaults.teacher_wall_clock_s is not None:
        raise ValidationError(
            "invalid_config",
            f"Remove teacher.wall_clock_s from {config.defaults}. A plan that runs as workflows has one time"
            " limit for all its gears, budget.wall_clock_s",
            {"path": str(config.defaults)},
        )
    if config.gpus is not None:
        raise ValidationError(
            "invalid_config",
            f"Remove data_gear.gpus from {config.site}. A worker says itself how many GPUs it has, and a plan"
            " how many of them each step gets",
            {"path": str(config.site)},
        )
    return stores, defaults


def _container_site(config: CvConfig, stores: Stores) -> ContainerSite:
    """How the containers of this site are made, and which of its folders they see."""
    execution, roots = config.gear_execution, load_cv_defaults()["packs"]["container"]["roots"]
    return ContainerSite(
        jobs=config.data_gear_root / STEPS_FOLDER,
        folders=(
            SiteFolder(stores.data, PurePosixPath(roots[Root.DATA.value])),
            SiteFolder(stores.models, PurePosixPath(roots[Root.MODELS.value]), whole=True),
        ),
        inside=PurePosixPath(roots[Root.JOBS.value]),
        storage_url=execution.transfers_url,
        user=execution.container_user,
        shm=execution.shm_size,
        min_free_bytes=execution.min_free_gb * _GB,
    )


__all__ = ["DATABASE", "CvPlans", "ModelStore", "ServerSettings", "plan_paths"]
