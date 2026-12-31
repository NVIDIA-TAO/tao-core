# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The CV plans of a gateway, with everything that runs them.

``CvPlans`` puts the parts together: the database, the file store, the steps, the engine, and the plans on top
of them, those for KHAI's own gears (``khai.harness.cv.plan.domain``) and those for the site's pipelines
(``khai.harness.cv.pipelines.domain``). What the site is like is in its configuration
(``khai.harness.cv.site``). The rest only the gateway knows, so it hands that in: its workers, its settings,
where model files come from, and the language model and the sandboxes of the agents that do steps.

    <folder of db>/plans.sqlite       the plans, their runs and every step
    <folder of db>/plans.plan-index.sqlite
                                      one row per plan, for the search over past plans
    <folder of db>/images/            how KHAI has asked the site's own images which models they have
    <folder of db>/gpu-smoke/         the GPU smoke tests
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
from khai.harness.cv.formats import json_formats
from khai.harness.cv.jobs import JobTask, JobTracing
from khai.harness.cv.methods import site_servers
from khai.harness.cv.objects import ObjectStore
from khai.harness.cv.pipelines.delivery import PipelineReports
from khai.harness.cv.pipelines.domain import PipelineDomain, PipelineSite
from khai.harness.cv.pipelines.pipeline import read_pipelines
from khai.harness.cv.pipelines.request import PipelineRequests
from khai.harness.cv.plan.data import folder, held_out
from khai.harness.cv.plan.domain import CvDomain, CvSite
from khai.harness.cv.plan.gear import GearSkills
from khai.harness.cv.plan.old_plans import read_old_plans, shown
from khai.harness.cv.plan.past_plans import SitePlans
from khai.harness.cv.plan.prepare import ModelFiles
from khai.harness.cv.plan.review import MAX_ROWS, REVIEW_SKILL
from khai.harness.cv.report.delivery import PlanReports, Usage
from khai.harness.cv.report.plan_index import PastPlans, index_path
from khai.harness.cv.site import CvConfig, site_context, site_stores, store_paths
from khai.harness.cv.site_models import PLAN_ID as QUESTIONS
from khai.harness.cv.site_models import ImageQuestions, SiteModels
from khai.harness.cv.site_requests import SiteRequests, is_for_pipeline
from khai.harness.cv.site_skills import SiteSkills
from khai.harness.cv.smoke import PLAN_ID as SMOKE_TEST
from khai.harness.cv.smoke import SmokeTests
from khai.harness.cv.stores import Stores
from khai.harness.readers import LogReader
from khai.harness.workflow.compile import Offer
from khai.harness.workflow.containers import Computes
from khai.harness.workflow.driver import DriverOptions
from khai.harness.workflow.engine import WorkflowEngine
from khai.harness.workflow.files import SiteFolder
from khai.harness.workflow.plans.backend import WorkflowPlanBackend
from khai.harness.workflow.plans.cleanup import SECONDS_PER_DAY, FileCleanup
from khai.harness.workflow.plans.driver import PlanDriver
from khai.harness.workflow.plans.evidence import PlanEvidence
from khai.harness.workflow.plans.parts import PlanOptions, PlanParts
from khai.harness.workflow.plans.service import PlanService
from khai.harness.workflow.plans.store import PlanStore
from khai.harness.workflow.plans.work import PlanWork
from khai.harness.workflow.services import Services
from khai.harness.workflow.site_containers import ContainerSite, SiteContainers
from khai.harness.workflow.skill_code import SkillCode
from khai.harness.workflow.steps.agent import AgentSteps
from khai.harness.workflow.steps.code import CodeSteps, skill_rules
from khai.harness.workflow.steps.command import CommandTask
from khai.harness.workflow.steps.docker import DockerSteps
from khai.harness.workflow.steps.exchange import Exchange
from khai.harness.workflow.store import WorkflowStore

DATABASE = "plans.sqlite"
OBJECTS_FOLDER, STEPS_FOLDER = "objects", "steps"
_GB = 1e9
_STOP_SECONDS = 10.0  # for the threads that ask images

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
    ``skills``: the skills of the site; None: those in ``khai/skills``.
    ``model_store``: makes the folder of model files, with the places where they come from. ``agent_model``:
    the language model for the agents that do steps of a plan, by its id; None: it has none. ``sandbox``:
    where the scripts of these agents run on the gateway's machine, as far as it is known; None: nowhere.
    ``usage``: what a plan has used of the language model. ``log_dir``: the gateway's log files; None: it
    keeps none. ``driver``: how often the engine looks at what runs. ``tracing``: where the gap analyses
    export the traces of their vision model calls; None: nowhere.

    The attribute ``skills`` has the skills and the images that the plans can use, ``pipelines`` the pipelines
    among them, and ``models`` the models. The ``driver`` also has the images asked that bring models along
    (``questions``). ``smoke_tests`` are the site's GPU smoke tests. ``service`` is what one can do with the
    plans, and ``backend`` what the plan threads see of them. ``evidence`` explains what went wrong with one,
    and ``past_plans`` searches and compares all. ``closed_folders`` is what the scripts of the agents may not
    read."""

    def __init__(
        self,
        config: CvConfig,
        computes: Computes,
        settings: Callable[[], ServerSettings],
        keys: Callable[[], Collection[str]],
        *,
        skills: SiteSkills | None = None,
        model_store: ModelStore | None = None,
        agent_model: Callable[[str], AgentModel | None] = lambda plan_id: None,
        sandbox: Callable[[], GatewaySandbox | None] = lambda: None,
        usage: Usage | None = None,
        log_dir: Path | None = None,
        clock: Callable[[], float] = time.time,
        options: PlanOptions | None = None,
        driver: DriverOptions = DriverOptions(),
        tracing: JobTracing | None = None,
    ) -> None:
        self.stores, self._defaults = _checked(config)
        self._computes, self._settings, self._keys = computes, settings, keys
        self._servers, self._tracing = config.servers, tracing
        self._agent_model, self._sandbox = agent_model, sandbox
        self.skills, self._machine_id = skills or SiteSkills.of(config), machine_identity()
        # The domains of the plans, by the kind of their work and the servers that they were approved with
        self._domains: dict[str, CvDomain | PipelineDomain] = {}
        old = read_old_plans(config.db)
        # The folders of each plan's test set, which never change
        self._test_sets = {plan_id: _test_set(plan.spec) for plan_id, plan in old.items()}
        self._lock = threading.Lock()
        self._cards = self.skills.folders.cards()
        self.pipelines = read_pipelines(self.skills.folders, self._cards)

        database = config.db.with_name(DATABASE)
        self.objects = ObjectStore(config.data_gear_root / OBJECTS_FOLDER)
        self._exchange = Exchange(self.objects, json_formats())
        self.engine_store = WorkflowStore(database, clock=clock)
        self.store = PlanStore(self.engine_store)
        self.models = SiteModels(self.skills.models, self.skills.images, self.engine_store)
        self.code = SkillCode(self.skills.folders)
        self.containers = SiteContainers(computes, _container_site(config, self.stores))
        self.steps = DockerSteps(self.containers, self._tasks())
        self.agents = AgentSteps(
            self.containers, self._exchange, self.skills.folders, agent_model, sandbox, self.closed_folders
        )
        self.engine = WorkflowEngine(
            self.engine_store,
            {
                StepType.DOCKER: self.steps,
                StepType.CODE: CodeSteps(skill_rules(self.code), self.objects, self.models),
                StepType.AGENT: self.agents,
            },
            computes,
            options=driver,
            clock=clock,
            earlier_plans=self.store.earlier,
            holds=self.objects.holds,
            images=self.containers,
        )
        files = model_store(self.stores.models, self.stores.sources) if model_store else None
        self._site = CvSite(
            self.engine_store,
            self.objects,
            PlanReports(self.store, self.engine_store, self.objects, usage, clock),
            GearSkills(self.code),
            files,
            computes.workers,
            self._mined_rows,
            self.skills.own,
            self._offer,
            computes.outdated_workers,
            frozenset(uses for pipeline in self.pipelines.values() for uses in pipeline.uses),
        )
        reports = PipelineReports(self.store, self.engine_store, self.objects, usage, clock)
        self._pipeline_site = PipelineSite(self.pipelines, self.objects, reports, self._offer)
        self.parts = PlanParts(
            self.store,
            self.engine,
            self.requests,
            self.domain,
            self.offer,
            config.workspace,
            options or PlanOptions(overdue_seconds=config.decision_overdue_seconds),
            self.containers.close_plan,
            shown(old, config.workspace),
            self.objects.holds,
        )
        self.work = PlanWork(self.parts)
        folder = config.db.with_name(QUESTIONS)
        self.questions = ImageQuestions(self.models, self.engine, folder, changed=self._models_changed)
        folder, images = config.db.with_name(SMOKE_TEST), self.skills.khai_images
        self.smoke_tests = SmokeTests(self.engine, self.containers, self.objects, images, files, folder)
        keep = config.keep_files_days * SECONDS_PER_DAY
        self.cleanup = FileCleanup(self.objects, self.store, self.engine_store, keep)
        self.driver = PlanDriver(self.work, beside=(self.questions, self.smoke_tests, self.cleanup))
        self.service = PlanService(self.parts, changed=self.driver.wake)
        self.backend = WorkflowPlanBackend(self.service)
        self.evidence = PlanEvidence(self.parts, LogReader(log_dir), (self.stores.models,))
        self.past_plans = PastPlans(SitePlans(self.store, old), config.workspace, index_path(database), clock)

    def close(self) -> None:
        """Let go of the runs, stop the agents that do steps, and close the database. Nothing may use the
        plans any more."""
        self.engine.close()
        self.questions.stop(_STOP_SECONDS)
        self.agents.close()
        self.engine_store.close()

    # ---- the site, for a request or for a plan -------------------------------------------------------------
    def requests(self) -> SiteRequests:
        """The requests for plans, with the gateway's servers as they are now."""
        now = self._settings()
        servers = {
            "llm_endpoint": now.llm_endpoint,
            "vlm_endpoint": now.vlm_endpoint,
            "sdg_endpoint": now.sdg_endpoint,
        }
        context = self.context(servers)
        return SiteRequests(
            CvDomain(context, self._defaults, self._site, now.vlm_check),
            PipelineRequests(context, self._defaults, self.pipelines, self._offer),
        )

    def domain(self, plan_id: str) -> CvDomain | PipelineDomain:
        """The work of a plan, with the servers that it was approved with."""
        plan = self.store.plan(plan_id)
        for_pipeline = is_for_pipeline(plan.spec["source_task"])
        same = json.dumps([for_pipeline, plan.servers], sort_keys=True)
        with self._lock:
            if same not in self._domains:
                context = self.context(plan.servers)
                self._domains[same] = (
                    PipelineDomain(context, self._pipeline_site)
                    if for_pipeline
                    else CvDomain(context, self._defaults, self._site)
                )
            return self._domains[same]

    def context(self, servers: Mapping[str, Any]) -> CvContext:
        """The site with these ``servers``, and with the models that it knows now."""
        return site_context(self.stores, **servers, known=self.models.known(), servers=self._servers)

    def _models_changed(self) -> None:
        """An image has said which models it has. What was made for the plans before does not know them."""
        with self._lock:
            self._domains.clear()

    def services(self, plan_id: str) -> Services:
        """The servers that the steps of a plan call."""
        if plan_id in (QUESTIONS, SMOKE_TEST):  # these runs belong to no plan, and call no server
            return Services({}, self._machine_id)
        keys = self._keys()
        servers = site_servers(self.domain(plan_id).context)
        found = {
            name: replace(server, key=server.key if server.key in keys else None)
            for name, server in servers.items()
        }
        return Services(found, self._machine_id)

    def offer(self, plan_id: str) -> Offer:
        """What the site has for a workflow file of a plan."""
        domain = self.domain(plan_id)
        if isinstance(domain, PipelineDomain):  # a pipeline has images of its own
            found = domain.offer(self.store.plan(plan_id).spec)
        else:
            found = self._offer(domain.context)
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
            runs=frozenset(StepType),
            sandboxes=here | {GPU_SANDBOX},
            workers=tuple(self._computes.workers()),
            outdated=tuple(self._computes.outdated_workers()),
            code_problem=self.code.problem,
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
                self._test_sets[plan_id] = _test_set(self.store.plan(plan_id).spec)
        test_sets = {one for found in self._test_sets.values() for one in found}
        return sorted(test_sets | {str(one) for one in self.evidence.closed_folders()})

    def _tasks(self) -> dict[str, Any]:
        """What runs in the containers, by the word on a step card."""
        return {
            "command": CommandTask(self._exchange, self.skills.folders, self.services),
            "job": JobTask(self.objects, self.services, self.models, self._tracing),
        }


def _test_set(spec: Mapping[str, Any]) -> list[str]:
    """The folders of this machine with the test set of a plan. A pipeline has none, and the data of a plan
    from before the workflows may be somewhere else."""
    data = (spec.get("source_task") or {}).get("data") or {}
    found = [folder(one) for role, one in data.items() if held_out(role, one)]
    return [one for one in found if Path(one).is_absolute()]


def plan_paths(config: CvConfig) -> dict[str, str]:
    """Where the plans of a gateway keep their things, each folder and file by a short name: their database,
    their own folders, the site file, the folders that running containers see (``jobs``), what the steps have
    made (``objects``), and the site's ``datasets`` and ``models``."""
    paths = {
        "cv_database": config.db.with_name(DATABASE),
        "plans": config.workspace,
        "site": config.site,
        "jobs": config.data_gear_root / STEPS_FOLDER,
        "objects": config.data_gear_root / OBJECTS_FOLDER,
    }
    return {name: str(path) for name, path in {**paths, **store_paths(config.site)}.items()}


def _checked(config: CvConfig) -> tuple[Stores, SiteDefaults]:
    """The folders and the task defaults of the site. ``ValidationError`` for a wrong site file, and for a
    setting that would have no effect."""
    stores = site_stores(config.site)
    defaults = SiteDefaults.load(config.defaults) if config.defaults else SiteDefaults()
    if defaults.teacher_wall_clock_s is not None:
        raise ValidationError(
            "invalid_config",
            f"Remove teacher.wall_clock_s from {config.defaults}. A plan has one time limit for all gears,"
            " budget.wall_clock_s",
            {"path": str(config.defaults)},
        )
    for store in (stores.data, stores.models):
        if store.parent == config.site.parent.resolve():  # in the working folder, which is the gateway's own
            store.mkdir(parents=True, exist_ok=True)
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
