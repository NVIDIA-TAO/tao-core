# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Computer vision as a field of work for the workflow engine's plans (``PlanDomain``).

The plan layer knows how a plan is proposed, approved, run and ended, but nothing about models or data. For
that it asks this class. Most answers are in the modules beside this one:

- ``request``: from what the user asks for to the approved plan, and what a change of a plan costs
- ``models``, ``choices``: which gear may run next, on which model, and from which ready file
- ``prepare``, ``values``: what a gear needs on this site, and what its workflow file may use
- ``results``, ``texts``: how the results stand, and how the user hears of them
- ``khai.harness.cv.report.delivery``: the report, and the folder with what the user gets
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from khai.core.cv.vocab import Role
from khai.harness.cv.context import CvContext
from khai.harness.cv.defaults import SiteDefaults
from khai.harness.cv.kit import CvKit
from khai.harness.cv.objects import ObjectStore
from khai.harness.cv.plan import texts
from khai.harness.cv.plan.choices import SKILL, ready_file
from khai.harness.cv.plan.models import DATA_GEAR, GearModel
from khai.harness.cv.plan.prepare import ModelFiles, Preparation, Workers
from khai.harness.cv.plan.request import Requests
from khai.harness.cv.plan.results import GearResult, best_result, gear_result, judged_targets, missed, verdict
from khai.harness.cv.plan.spec import PlannedWork
from khai.harness.cv.plan.values import approved_gear, given_data
from khai.harness.cv.planner.model_catalog import CvModelCatalog
from khai.harness.cv.report.delivery import PlanReports
from khai.harness.cv.targets import own_kpi
from khai.harness.workflow.compile import Approved
from khai.harness.workflow.plans.domain import GearChoice, Header, NewPlan, PlanFacts, Verdict
from khai.harness.workflow.plans.records import Proposal
from khai.harness.workflow.store import RoundRecord, RunRecord, WorkflowStore


@dataclass(frozen=True)
class CvSite:
    """What all CV plans of a gateway share. ``files``: the folder of model files and where they come from;
    None on a site without one. ``workers``: the workers that are connected now."""

    store: WorkflowStore
    objects: ObjectStore
    reports: PlanReports
    files: ModelFiles | None = None
    workers: Workers | None = None


class CvDomain:
    """The CV plans of a site (``PlanDomain`` describes each method). ``context``: the site as it is now, or
    for a plan that exists with the servers that the plan was approved with. ``vlm_check``: raises a
    ``KhaiError`` for a vision model that the user may not or cannot use."""

    def __init__(
        self,
        context: CvContext,
        defaults: SiteDefaults,
        site: CvSite,
        vlm_check: Callable[[str, str], None] | None = None,
    ) -> None:
        self.context, self.site = context, site
        self.requests = Requests(context, defaults, site.workers, vlm_check)
        self.models = self.requests.models
        self._preparation = Preparation(context, site.objects, site.files, site.workers)

    # ---- what a request can ask for ------------------------------------------------------------------------
    def catalog(self, task_profile: str | None = None) -> dict[str, Any]:
        """The site's models, all or those for a task, and what a request has to say (``planning``)."""
        models = CvModelCatalog(self.context).for_agent(task_profile)
        return {"models": models, "planning": self.requests.compiler.input_requirements(task_profile)}

    def model(self, model_id: str) -> dict[str, Any]:
        """One model of the site, with its settings."""
        return CvModelCatalog(self.context).detail(model_id)

    # ---- a request, until it is a plan -------------------------------------------------------------------
    def draft(self, task: Any) -> dict[str, Any]:
        """The request, complete and checked."""
        return self.requests.draft(task)

    def stale(self, draft: Mapping[str, Any]) -> Mapping[str, Any] | None:
        """Why a draft cannot be approved any more."""
        return self.requests.stale(draft)

    def create(self, proposal: Proposal, header: Header) -> NewPlan:
        """The plan of a proposal."""
        return self.requests.create(proposal, header)

    def changed(self, draft: Mapping[str, Any], change: Mapping[str, Any]) -> Any:
        """The request with the user's change in it."""
        return self.requests.changed(draft, change)

    def costs_more(self, spec: Mapping[str, Any], draft: Mapping[str, Any]) -> list[str]:
        """Why the user has to approve a changed plan."""
        return self.requests.costs_more(spec, draft)

    def terms(self, spec: Mapping[str, Any]) -> dict[str, Any]:
        """The limits of a plan, and in words what they mean."""
        constraints = spec["execution_constraints"]
        return {
            "execution_constraints": constraints,
            "execution_disclosure": texts.limits_text(constraints),
        }

    # ---- a plan, while it runs ---------------------------------------------------------------------------
    def choices(self, facts: PlanFacts) -> Sequence[GearChoice]:
        """The gear that may run next: the first model, or the next one when the target is missed."""
        work = self._work(facts)
        gear = self._next_gear(work, facts)
        if gear is None:
            return ()
        model = self._model(work, facts, gear)
        test_set = Role.BENCHMARK in given_data(work, facts.plan.prepared)
        file = ready_file(work, test_set=test_set, generates=model.generates)
        why = "the plan starts with it"
        if gear != DATA_GEAR:
            why = f"the target is missed, and the plan may also try the model {model.host.id}"
        return (GearChoice(gear, SKILL, **file, why=why),)

    def prepare(self, facts: PlanFacts, report: Callable[[str], None]) -> Mapping[str, Any]:
        """Get the files that the next gear needs."""
        work = self._work(facts)
        gear = self._next_gear(work, facts)
        return self._preparation.run(work, self._model(work, facts, gear), gear, facts.plan.prepared, report)

    def approved(self, facts: PlanFacts, gear: str) -> tuple[Approved, CvKit]:
        """What the plan allows the workflow file of a gear."""
        work = self._work(facts)
        model = self._model(work, facts, gear)
        return approved_gear(self.context, self.site.store, facts, gear, work, model)

    def verdict(self, facts: PlanFacts) -> Verdict:
        """How the results stand."""
        work = self._work(facts)
        return verdict(work, facts.runs, self._best(work, facts))

    def view(self, facts: PlanFacts) -> dict[str, Any]:
        """What the plan does, on which models and with which methods, and how close the best model so far is
        to its targets."""
        work = self._work(facts)
        gears = [run.gear for run in facts.runs] or [DATA_GEAR]
        return {
            "task": work.task["task"],
            "targets": judged_targets(work.targets, self._best(work, facts)),
            "work": {"id": work.workflow.id, "title": work.workflow.title, "rounds": work.rounds},
            "models": [self._model_view(self._model(work, facts, gear), gear) for gear in gears],
            "max_models": work.max_models,
        }

    def report(self, facts: PlanFacts) -> None:
        """Write the report of a plan that goes on."""
        self.site.reports.write(facts, self._work(facts), self.verdict(facts))

    # ---- the end -----------------------------------------------------------------------------------------
    def deliver(self, facts: PlanFacts, verdict: Verdict) -> dict[str, Any]:
        """Fill the delivery folder, and say what is there."""
        return self.site.reports.deliver(facts, self._work(facts), verdict)

    # ---- words for the user ------------------------------------------------------------------------------
    def started_text(self, facts: PlanFacts) -> str:
        """The limits of the plan."""
        return texts.limits_text(facts.plan.spec["execution_constraints"])

    def progress_text(self, facts: PlanFacts, run: RunRecord, round: RoundRecord | None) -> str:
        """What a round or a whole gear has brought."""
        work = self._work(facts)
        if round is None:
            judged = judged_targets(work.targets, gear_result(self.site.store, run))
            return texts.gear_text(work, self.models.of(work, facts, run.gear), run.reason, judged)
        made = self.site.reports.rounds.of(run)[round.round - 1]
        return texts.round_text(work, round.state, made)

    def ended_text(self, facts: PlanFacts) -> str:
        """The result of a plan that has ended."""
        return texts.ended_text(facts.plan, self._work(facts))

    # ---- helpers -----------------------------------------------------------------------------------------
    def _work(self, facts: PlanFacts) -> PlannedWork:
        return PlannedWork.of_plan(facts.plan.spec, self.context.workflows)

    def _model(self, work: PlannedWork, facts: PlanFacts, gear: str) -> GearModel:
        return self.models.model(work, self.models.of(work, facts, gear))

    def _best(self, work: PlannedWork, facts: PlanFacts) -> GearResult | None:
        """The best result of the plan's gears. The metrics are those of the first model, which every model
        for the same task also has."""
        kpi = own_kpi(self.context.host(self.models.first(work)).binding, work.gears["kpi"])
        return best_result(self.site.store, facts.runs, kpi)

    def _next_gear(self, work: PlannedWork, facts: PlanFacts) -> str | None:
        return self.models.next_gear(work, facts, missed(work.targets, self._best(work, facts)))

    def _model_view(self, model: GearModel, gear: str) -> dict[str, Any]:
        """A model of the plan, with its methods. A method that asks a vision model says which one."""
        methods = {}
        for module, method in model.methods.items():
            vlm = self.context.vlm(module, method)
            methods[module] = {**method, **({} if vlm is None else {"vlm": vlm})}
        return {"gear": gear, "model": model.host.id, "methods": methods}


__all__ = ["CvDomain", "CvSite"]
