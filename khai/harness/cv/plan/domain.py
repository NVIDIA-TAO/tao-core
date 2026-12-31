# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Computer vision as a field of work for the workflow engine's plans (``PlanDomain``).

The plan layer knows how a plan is proposed, approved, run and ended, but nothing about models or data. For
that it asks this class. Most answers are in the modules beside this one:

- ``request``: from what the user asks for to the approved plan, and what a change of a plan costs
- ``gear``: the gears of the site, each with what its skill says of it. ``extra_steps``: what a plan may do
  with the site's own skills
- ``continued``: what the user should know of a new plan that goes on from an ended one
- ``offers``, ``models``: which gears may run next, and on which model
- ``prepare``, ``values``: what a gear needs on this site, and what its workflow file may use
- ``results``, ``texts``: how the results stand, and how the user hears of them
- ``khai.harness.cv.report.delivery``: the report, and the folder with what the user gets
"""

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

from khai.core.contracts.worker_channels import OutdatedWorker
from khai.harness.cv.context import CvContext
from khai.harness.cv.defaults import SiteDefaults
from khai.harness.cv.kit import CvKit
from khai.harness.cv.objects import ObjectStore
from khai.harness.cv.pipelines.answers import take_in
from khai.harness.cv.plan import review, texts
from khai.harness.cv.plan.continued import Continuation, kept_settings
from khai.harness.cv.plan.extra_steps import ExtraSteps
from khai.harness.cv.plan.gear import FILES as GEAR_FILES
from khai.harness.cv.plan.gear import GearSkills, Offer
from khai.harness.cv.plan.gear_work import flat
from khai.harness.cv.plan.models import GearModel
from khai.harness.cv.plan.offers import Offers
from khai.harness.cv.plan.prepare import ModelFiles, Preparation, Workers
from khai.harness.cv.plan.request import Requests
from khai.harness.cv.plan.results import gear_result, judged_targets, verdict
from khai.harness.cv.plan.spec import DATA_GEAR, EXTRA_GEARS, EXTRA_STEPS, PlannedWork
from khai.harness.cv.plan.values import GearValues
from khai.harness.cv.planner.model_catalog import CvModelCatalog
from khai.harness.cv.report.delivery import PlanReports, stop_name
from khai.harness.workflow.compile import Approved
from khai.harness.workflow.compile import Offer as SiteOffer
from khai.harness.workflow.plans.domain import GearChoice, Header, NewPlan, PlanFacts, Verdict
from khai.harness.workflow.plans.records import Plan, Proposal
from khai.harness.workflow.store import RoundRecord, RunRecord, WorkflowStore

NOT_READY = "not_ready"  # in ``CvDomain.catalog``


@dataclass(frozen=True)
class CvSite:
    """What all CV plans of a gateway share. ``gears``: what the skills know of the gears. ``files``: the
    folder of model files and where they come from; None on a site without one. ``workers``: the workers that
    are connected now. ``mined_rows``: between which numbers (``min``, ``max``) an agent may limit how many
    rows a round mines; None: it cannot run here now. ``own_skills``: the names of the skills that the site
    has added to those of KHAI. ``offer``: what the site has for a workflow file now, with the servers of a
    ``CvContext``. ``outdated``: the workers that the gateway cannot use, because they have another version of
    the worker service. ``in_pipelines``: the step cards that the pipelines of the site use."""

    store: WorkflowStore
    objects: ObjectStore
    reports: PlanReports
    gears: GearSkills
    files: ModelFiles | None = None
    workers: Workers | None = None
    mined_rows: Callable[[], Mapping[str, int] | None] = lambda: None
    own_skills: frozenset[str] = frozenset()
    offer: Callable[[CvContext], SiteOffer] | None = None
    outdated: Callable[[], Sequence[OutdatedWorker]] | None = None
    in_pipelines: frozenset[str] = frozenset()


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
        offer = partial(site.offer, context) if site.offer else None
        steps = ExtraSteps(site.own_skills, offer, site.in_pipelines)
        self.requests = Requests(
            context,
            defaults,
            site.gears,
            site.workers,
            vlm_check,
            steps,
            site.mined_rows,
            site.outdated,
            offer,
        )
        self.models, self.gears = self.requests.models, self.requests.gears
        self.offers = Offers(context, site.store, self.models, self.gears)
        self._preparation = Preparation(context, site.objects, site.files, site.workers)

    # ---- what a request can ask for ------------------------------------------------------------------------
    def catalog(self, task_profile: str | None = None) -> dict[str, Any]:
        """The site's models, all or those for a task, and what a request has to say (``planning``). There,
        ``gears`` has the gears that a plan can go on with after its Data Gear, each with what it is for and
        the form of the user's answers, and ``extra_steps`` has the steps of the site's own skills, if it has
        any. ``not_ready``: the models of the site that no plan can use yet, each with the reason. Nobody
        knows their tasks."""
        models = CvModelCatalog(self.context).for_agent(task_profile)
        waiting = self.context.models.waiting()
        planning, steps = self.requests.compiler.input_requirements(task_profile), self.requests.extra_steps
        own = steps.catalog()
        return {
            "models": models,
            **({NOT_READY: waiting} if waiting else {}),
            "planning": {
                **planning,
                EXTRA_GEARS: [gear.catalog() for gear in self.gears.extra],
                **({EXTRA_STEPS: own} if own else {}),
            },
        }

    def model(self, model_id: str) -> dict[str, Any]:
        """One model of the site, with its settings."""
        return CvModelCatalog(self.context).detail(model_id)

    # ---- a request, until it is a plan -------------------------------------------------------------------
    def draft(self, task: Any, before: PlanFacts | None = None) -> dict[str, Any]:
        """The request, complete and checked."""
        rows = self.site.mined_rows()
        if before is not None and not review.may_follow(self.site.store, before, self._work(before)):
            rows = None
        return self.requests.draft(task, rows)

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

    def continued(
        self, before: PlanFacts, draft: Mapping[str, Any]
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """How far an ended plan has come, what a new plan that goes on from it does in another way, and
        whether the new one would get any further."""
        new = PlannedWork.of_draft(draft, self.context.workflows)
        found = Continuation(self.offers, before, self._work(before), new)
        return found.facts(), list(found.warnings())

    def kept_settings(self, before: Plan, draft: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        """What the user has agreed to in the plan before, as far as it fits the new request."""
        workflows = self.context.workflows
        old, new = PlannedWork.of_plan(before.spec, workflows), PlannedWork.of_draft(draft, workflows)
        return kept_settings(before.settings, old, new, self.gears)

    def terms(self, spec: Mapping[str, Any]) -> dict[str, Any]:
        """The limits of a plan, and in words what they mean."""
        constraints = spec["execution_constraints"]
        return {
            "execution_constraints": constraints,
            "execution_disclosure": texts.limits_text(constraints, self.gears),
        }

    # ---- a plan, while it runs ---------------------------------------------------------------------------
    def choices(self, facts: PlanFacts) -> Sequence[GearChoice]:
        """The gears that may run next, each with the ready file that its own file starts from."""
        work = self._work(facts)
        return tuple(self._choice(work, facts, offer) for offer in self.offers.next(work, facts))

    def _choice(self, work: PlannedWork, facts: PlanFacts, offer: Offer) -> GearChoice:
        gear = self.gears.of(offer.gear)
        return GearChoice(offer.gear, gear.skill.name, **gear.file(work, facts, offer), why=offer.why)

    def prepare(self, facts: PlanFacts, report: Callable[[str], None]) -> Mapping[str, Any]:
        """Get the files that the gears need which may run next."""
        work = self._work(facts)
        gears = {one.gear: self._to_run(work, one.model) for one in self.offers.next(work, facts)}
        prepared = self._preparation.run(work, gears, facts.plan.prepared, report)
        files = self._gear_files(work, gears, prepared.get(GEAR_FILES) or {}, report)
        return {**prepared, GEAR_FILES: files} if files else prepared

    def _gear_files(
        self,
        work: PlannedWork,
        gears: Iterable[str],
        before: Mapping[str, Any],
        report: Callable[[str], None],
    ) -> dict[str, Any]:
        """The files that the user has given for these gears, in KHAI's store. ``before``: those that are
        there already."""
        found = dict(before)
        for gear in {gear.name: gear for gear in map(self.gears.of, gears)}.values():
            if gear.name not in found and (files := gear.files(work)):
                pinned = flat(gear.own.asks, work.extra_gears[gear.name])
                found[gear.name] = {
                    name: take_in(self.site.objects, pinned[name], one, report) for name, one in files.items()
                }
        return found

    def approved(self, facts: PlanFacts, gear: str) -> tuple[Approved, CvKit]:
        """What the plan allows the workflow file of a gear."""
        work = self._work(facts)
        return self._approved(work, facts, gear, self._to_run(work, self.models.of(work, facts, gear)))

    def plan_values(self, facts: PlanFacts, gear: str) -> Mapping[str, Any]:
        """The values that the workflow file of a gear can use."""
        work = self._work(facts)
        return self._approved(work, facts, gear, self._model(work, facts, gear))[0].values

    def _approved(
        self, work: PlannedWork, facts: PlanFacts, gear: str, model: GearModel
    ) -> tuple[Approved, CvKit]:
        beyond = self.offers.beyond_target(work, facts, gear)
        values = GearValues(self.context, self.site.store, facts, work, beyond)
        after = self.offers.source(work, facts, gear)
        return self.gears.of(gear).approved(values, gear, model, after)

    def verdict(self, facts: PlanFacts) -> Verdict:
        """How the results stand."""
        work = self._work(facts)
        return verdict(work, facts.runs, self.offers.best(work, facts.runs))

    def view(self, facts: PlanFacts) -> dict[str, Any]:
        """What the plan does, on which models and with which methods, and how close the best model so far is
        to its targets."""
        work = self._work(facts)
        gears = [run.gear for run in facts.runs] or [DATA_GEAR]
        return {
            "task": work.task["task"],
            "targets": judged_targets(work.targets, self.offers.best(work, facts.runs)),
            "work": {"id": work.workflow.id, "title": work.workflow.title, "rounds": work.rounds},
            "models": [self._model_view(work, self._model(work, facts, gear), gear) for gear in gears],
            "max_models": work.max_models,
        }

    def report(self, facts: PlanFacts) -> None:
        """Write the report of a plan that goes on."""
        self.site.reports.write(facts, self._work(facts), self.verdict(facts), self.gears)

    # ---- the end -----------------------------------------------------------------------------------------
    def deliver(self, facts: PlanFacts, verdict: Verdict) -> dict[str, Any]:
        """Fill the delivery folder, and say what is there."""
        return self.site.reports.deliver(facts, self._work(facts), verdict, self.gears)

    # ---- words for the user ------------------------------------------------------------------------------
    def started_text(self, facts: PlanFacts) -> str:
        """The limits of the plan."""
        return texts.limits_text(facts.plan.spec["execution_constraints"], self.gears)

    def progress_text(self, facts: PlanFacts, run: RunRecord, round: RoundRecord | None) -> str:
        """What a round or a whole gear has brought; a round also says what it has used. Empty for a round of
        a search that is no trial, because nothing was left to try, and for a trial or a small copy that was
        stopped."""
        work, gear, rounds = self._work(facts), self.gears.of(run.gear), self.site.reports.rounds.of(run)
        if round is None:
            judged = judged_targets(work.targets, gear_result(self.site.store, run))
            model, stop = self.models.of(work, facts, run.gear), stop_name(work, gear, run.reason)
            better = any(one["effect"]["kept"] for one in rounds)
            return gear.ended_text(work, model, texts.why(stop, work, self.gears), judged, better)
        made = next((one for one in rounds if one["iteration"] == round.round), None)
        said = "" if made is None else gear.round_text(work, round.state, made)
        return f"{said}{texts.round_cost_text(made['cost'])}" if said else ""

    def ended_text(self, facts: PlanFacts) -> str:
        """The result of a plan that has ended."""
        return texts.ended_text(facts.plan, self._work(facts), self.gears)

    # ---- helpers -----------------------------------------------------------------------------------------
    def _work(self, facts: PlanFacts) -> PlannedWork:
        return PlannedWork.of_plan(facts.plan.spec, self.context.workflows)

    def _model(self, work: PlannedWork, facts: PlanFacts, gear: str) -> GearModel:
        return self.models.model(work, self.models.of(work, facts, gear))

    def _to_run(self, work: PlannedWork, key: str) -> GearModel:
        """The model ``key`` for a gear that is still to run. ``KhaiError`` when the site has lost it since
        the plan was approved."""
        model = self.models.model(work, key)
        self.context.models.check_still_there(model.host.binding.model)
        return model

    def _model_view(self, work: PlannedWork, model: GearModel, gear: str) -> dict[str, Any]:
        """The model of a gear, and the methods that the gear uses."""
        methods = self.gears.of(gear).methods(work, model)
        return {"gear": gear, "model": model.host.id, "methods": methods}


__all__ = ["NOT_READY", "CvDomain", "CvSite"]
