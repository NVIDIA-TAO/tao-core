# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A request for CV work, from what the user asks for to the approved plan.

KHAI completes the request with the site's defaults and checks it (``khai.harness.cv.task``). Then it makes
sure that the workflow engine can run the work, so that nobody approves a plan that cannot run. The user sees
the complete request with its limits, and approves exactly that:

- how many GPUs the steps get is fixed in the proposal, because the GPU budget counts each of them
- so are the servers that the work calls; when the site changes one before the approval, the plan has to be
  proposed again
- what the plan may do after its Data Gear is part of the limits, with every setting: each gear says what the
  user is asked, and what it may do (``gear``). So are the steps of the site's own skills that the user asks
  for (``extra_steps``)
- the plan keeps the limits as the proposal showed them
"""

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from functools import partial
from pathlib import PurePosixPath
from typing import Any

from jsonschema import Draft202012Validator

from khai.core.contracts.worker_channels import OutdatedWorker, WorkerRegistration
from khai.core.cv.defaults import with_methods
from khai.core.cv.schema import workflow_id
from khai.core.cv.vocab import Module, Role
from khai.core.errors import ConflictError, ValidationError
from khai.harness.cv.context import CvContext
from khai.harness.cv.defaults import SiteDefaults
from khai.harness.cv.gpus import outdated_row
from khai.harness.cv.methods import called_servers, shown_servers
from khai.harness.cv.plan import review
from khai.harness.cv.plan.changes import changed_task, costs_more
from khai.harness.cv.plan.data import folder, held_out
from khai.harness.cv.plan.extra_steps import ExtraSteps, servers_of
from khai.harness.cv.plan.gear import Gear, GearSite, GearSkills
from khai.harness.cv.plan.image_groups import group_problems
from khai.harness.cv.plan.models import TASK_OPTIONS, GearModel, PlanModels
from khai.harness.cv.plan.prepare import CHECKPOINT_CHANGED
from khai.harness.cv.plan.spec import (
    EXTRA_GEARS,
    EXTRA_STEPS,
    IMAGES,
    MINED_ROWS,
    PATIENCE,
    SERVERS,
    TEST_SET_HOURS,
    PlannedWork,
)
from khai.harness.cv.plan.stale import (
    bare_url,
    changed_deft_model,
    changed_images,
    changed_servers,
    lost_gpus,
)
from khai.harness.cv.plan.texts import limits_text
from khai.harness.cv.plan.values import bind_model
from khai.harness.cv.registries.bindings import HostBinding
from khai.harness.cv.registries.models import ModelBinding
from khai.harness.cv.registries.workflows import Workflow
from khai.harness.cv.targets import own_kpi, wanted
from khai.harness.cv.task import ONE_GPU_MODEL, PlanCompiler, PlanHeader, Replan
from khai.harness.workflow.compile import Offer as SiteOffer
from khai.harness.workflow.plans.domain import Header, NewPlan
from khai.harness.workflow.plans.records import SECONDS_PER_HOUR, PlanLimits, Proposal
from khai.harness.workflow.words import listed

_DEFAULT_RUNTIME = "budget.wall_clock_s = "  # how the line begins that says that KHAI has added the run time


class Requests:
    """The requests on a site as it is configured now. ``gears``: what the skills know of the gears.
    ``workers``: the workers that are connected. ``vlm_check``: raises a ``KhaiError`` for a vision model that
    the user may not or cannot use. ``extra_steps``: the steps of the site's own skills; None: it has none.
    ``mined_rows``: see ``GearSite``. ``outdated``: the workers that the gateway cannot use for their
    version. ``offer``: what the site has for a workflow file; None: nobody can say it."""

    def __init__(
        self,
        context: CvContext,
        defaults: SiteDefaults,
        gears: GearSkills,
        workers: Callable[[], Sequence[WorkerRegistration]] | None = None,
        vlm_check: Callable[[str, str], None] | None = None,
        extra_steps: ExtraSteps | None = None,
        mined_rows: Callable[[], Mapping[str, int] | None] = lambda: None,
        outdated: Callable[[], Sequence[OutdatedWorker]] | None = None,
        offer: Callable[[], SiteOffer] | None = None,
    ) -> None:
        self.outdated, self._offer = outdated or tuple, offer
        self.context, self.workers, self.models = context, workers, PlanModels(context, defaults)
        self.gears = gears.at(GearSite(context, self.models, workers, mined_rows))
        self.extra_steps = extra_steps or ExtraSteps()
        compiler = partial(PlanCompiler, context, defaults, vlm_check, workers, outdated=outdated)
        self.compiler = compiler(extras=self._complete_extras)
        self._as_shown = compiler(extras=partial(self._complete_extras, as_shown=True))

    # ---- the proposal ------------------------------------------------------------------------------------
    def draft(self, task: Any, rows: Mapping[str, int] | None = None) -> dict[str, Any]:
        """The request, complete and checked (``PlanDomain.draft``). ``rows``: between which numbers an agent
        may limit how many rows a round mines, unless the user has said it (``review``); None: no agent
        may."""
        self._refuse_waiting(task)
        draft = self.compiler.draft(task)
        work = PlannedWork.of_draft(draft, self.context.workflows)
        found, summary = self.gears.first.problems(work), draft["summary"]
        if not found:
            model = self.models.model(work, self.models.first(work))
            asked = [gear for gear in self.gears.extra if _is_wanted(gear, draft["task"])]
            gears = {gear.name: gear.shown(work, model.host) for gear in asked}
            extras = {EXTRA_GEARS: gears, EXTRA_STEPS: self.extra_steps.shown(work)}
            limits = {**work.constraints, **{name: one for name, one in extras.items() if one}}
            work = replace(work, constraints=limits)
            found = list(self._refusals(work, model))
        if found:
            details = {"issues": found, "defaults_applied": draft["defaults_applied"]}
            if outdated := self.outdated():  # one of them may have what a step needs
                details["outdated_workers"] = [outdated_row(one) for one in outdated]
            raise ValidationError("invalid_task", "The task cannot be planned", details)
        constraints = {**work.constraints, SERVERS: self._servers(work, model)}
        if images := self._images(work, model):
            constraints[IMAGES] = images
        if work.scores_test_set:
            hours = self.context.defaults["planner"]["plan"]["final_benchmark_gpu_hours"]
            constraints["budget"] = {**constraints["budget"], TEST_SET_HOURS: hours}
        if rows is not None and work.is_loop and review.is_open(model.methods, {}):
            constraints["rounds"] = {**constraints["rounds"], MINED_ROWS: review.shown(rows)}
        others = [gear for gear in self.gears.extra if gear not in asked]
        why_not = {gear.name: gear.why_not(work, model.host) for gear in others}
        for gear in others:
            constraints |= gear.absent(constraints, why_not[gear.name])
        warnings = [
            *(summary.get("warnings") or ()),
            *_unused_gpus(work, model),
            *_unmeasured(
                work, model, asked, {metric: why_not[one.name] for one in others for metric in one.measures}
            ),
            *(warning for gear in asked for warning in gear.warnings(work)),
        ]
        shown = {
            **summary,
            "execution_constraints": constraints,
            "execution_disclosure": limits_text(constraints, self.gears),
            **({"warnings": warnings} if warnings else {}),
        }
        return {**draft, "summary": shown}

    def _refuse_waiting(self, task: Any) -> None:
        """A request for a model that cannot be used yet is a good one, so nobody is asked to change it."""
        models = self.context.models
        for name in _named_models(task):
            if name in models.waiting():
                models.refuse(name)

    def _complete_extras(
        self,
        task: dict[str, Any],
        workflow: Workflow,
        host: HostBinding,
        gpus: int | None,
        as_shown: bool = False,
    ) -> tuple[list[str], list[str]]:
        """Fill in and check what the request says of other gears and of extra steps
        (``khai.harness.cv.task.ExtrasCheck``). ``as_shown``: the user has approved the request as it is."""
        filled, found = [], [*self._gear_problems(task)]
        if not found:
            work = PlannedWork(task, {}, {"budget": {"gpu_count": gpus}}, 1, workflow)
            for gear in self.gears.extra:
                more, wrong = gear.complete(task, work, host, as_shown)
                filled, found = filled + more, found + wrong
        more, wrong = self.extra_steps.complete(task)
        return filled + more, found + wrong

    def _gear_problems(self, task: Mapping[str, Any]) -> Iterator[str]:
        """A gear that the site does not have, and answers that do not fit its questions."""
        known = {gear.name: gear for gear in self.gears.extra}
        for name, given in (task.get(EXTRA_GEARS) or {}).items():
            if name not in known:
                have = f"A plan can go on with {listed(known)}" if known else "A plan has only its Data Gear"
                yield f"{EXTRA_GEARS}/{name}: KHAI has no such gear. {have}"
            elif given is not None:
                yield from known[name].question_problems(given)

    def _refusals(self, work: PlannedWork, model: GearModel) -> Iterator[str]:
        """What the workflow engine cannot do of a request that is fine otherwise."""
        for role, entry in work.task["data"].items():
            if held_out(role, entry) and role != Role.BENCHMARK.value:
                yield f"data/{role}: only the benchmark can be sealed"
        for role, entry in work.data.items():
            path = folder(entry)
            if "://" in path or not PurePosixPath(path).is_absolute():
                yield f"data/{role}: KHAI needs a folder on the gateway's machine (its full path), not {path}"
        if type(work.patience) is not int or work.patience < 1:
            yield f"decisions/{PATIENCE}: must be a whole number of rounds, 1 or more; it is {work.patience}"
        yield from self.extra_steps.problems(work, self.gears.first.skills(work, model))
        spec = model.host.binding.spec
        if work.epochs is not None and not spec.manifest.get("supports_epochs"):
            yield f"{workflow_id(work.task)}/epochs: {model.host.id} does not take a number of epochs"
        try:
            binding = bind_model(self.context, model.host, model.config, work.gpus)
        except ValueError as error:
            yield f"model/config: {error}"
            return
        yield from self._score_options(binding)
        yield from group_problems(self.context, work, model)
        try:
            own_kpi(binding, work.gears["kpi"])
        except ValueError as error:
            yield f"kpi: {error}"

    def _score_options(self, binding: ModelBinding) -> Iterator[str]:
        """What a score has to know of the data and nobody has said, such as the classes of a segmentation, or
        what it does not take. The program would only say so when the plan runs."""
        profile = binding.profile
        schema = self.context.tasks.describe(profile)["options_schema"]
        given, needed = binding.config.get(TASK_OPTIONS) or {}, schema.get("required") or ()
        for name in needed:
            if name not in given:
                what = schema["properties"][name].get("description", "it has no default")
                yield f"scoring/{profile}/{name}: the score needs it: {what}"
        for error in Draft202012Validator({**schema, "required": []}).iter_errors(given):
            place = "/".join(map(str, (profile, *error.path)))
            yield f"scoring/{place}: {error.message}"

    def _servers(self, work: PlannedWork, model: GearModel) -> dict[str, dict[str, Any]]:
        """The servers that the steps of the plan call, each with its model and its address."""
        used = {Module.GAP_ANALYSIS.value: work.does("analyze"), Module.SYNTHETIC.value: model.generates}
        methods = with_methods(self.context.defaults, model.methods)["methods"]
        found = {}
        for module, method in model.methods.items():
            if used.get(module):
                for server, (_, endpoint) in called_servers(module, methods[module][method["name"]]).items():
                    address = bare_url(endpoint["base_url"])
                    found[server] = {"model": endpoint.get("model"), "base_url": address}
        return dict(sorted({**shown_servers(self.context, servers_of(work)), **found}.items()))

    def _images(self, work: PlannedWork, model: GearModel) -> dict[str, str]:
        """The images in which the gears of the plan may run: the address of each by its name."""
        if self._offer is None:
            return {}
        site, uses = self._offer(), set(work.extra_steps)
        for gear in (self.gears.first, *map(self.gears.of, work.extra_gears)):
            skills = gear.skills(work, model)
            uses |= {card.uses for card in site.cards.values() if card.skill in skills}
            uses |= set() if skills else gear.own.steps.keys()
        names = {site.cards[one].body["task"].get("image") for one in uses if one in site.cards}
        own = model.host.binding.spec.image  # a model can bring its own image along
        return {name: url for name, url in sorted(site.images.items()) if name in names or url == own}

    # ---- the approval ------------------------------------------------------------------------------------
    def stale(self, draft: Mapping[str, Any]) -> dict[str, Any] | None:
        """Why a draft cannot be approved any more (``PlanDomain.stale``): a server that the plan calls is
        another one now, no worker has its GPUs, or a gear cannot do its work any more."""
        if other_model := changed_deft_model(self.context, draft["summary"]):
            return other_model
        work = PlannedWork.of_draft(draft, self.context.workflows)
        model = self.models.model(work, self.models.first(work))
        servers, images = self._servers(work, model), work.constraints.get(IMAGES)
        workers = self.workers() if self.workers else ()
        return (
            changed_servers(work.constraints.get(SERVERS) or {}, servers)
            or (changed_images(images, self._images(work, model)) if images is not None else None)
            or lost_gpus(workers, work.gpus, work.task.get("gpu_type"))
            or next(filter(None, (self.gears.of(name).refusal(work) for name in work.extra_gears)), None)
        )

    def create(self, proposal: Proposal, header: Header) -> NewPlan:
        """The plan of a proposal, exactly as it was shown (``PlanDomain.create``)."""
        self._refuse_waiting(proposal.task)
        replaces, draft = header.replaces, proposal.draft
        spec = self._as_shown.compile(
            _as_proposed(proposal.task, draft),
            proposal.digest,
            PlanHeader(
                header.plan_id,
                header.created_at,
                Replan(replaces["plan_id"], replaces["reason"]) if replaces else None,
                header.trace,
            ),
        )
        refuse_changed_checkpoint(draft, spec)
        spec["execution_constraints"] = draft["summary"]["execution_constraints"]
        spec["defaults_applied"] = list(draft["defaults_applied"])
        budget, context = spec["budget"], self.context
        work = PlannedWork.of_plan(spec, context.workflows)
        limits = PlanLimits(
            gpu_seconds=budget["gpu_hours"] * SECONDS_PER_HOUR,
            wall_seconds=budget.get("wall_clock_s"),
            final_gpu_seconds=work.test_set_hours * SECONDS_PER_HOUR,
            gpus=work.gpu_limit,
        )
        servers = {
            "llm_endpoint": context.llm_endpoint,
            "vlm_endpoint": context.vlm_endpoint,
            "sdg_endpoint": context.sdg_endpoint,
        }
        resolved = {**self.compiler.resolved(spec["gears"]), **servers, "cv_defaults": context.defaults}
        return NewPlan(spec, limits, resolved, servers)

    # ---- a changed plan ----------------------------------------------------------------------------------
    def changed(self, draft: Mapping[str, Any], change: Any) -> dict[str, Any]:
        """The request of ``draft`` with the user's change in it (``PlanDomain.changed``)."""
        added = draft["defaults_applied"]
        return changed_task(
            draft["task"],
            change,
            default_runtime=any(line.startswith(_DEFAULT_RUNTIME) for line in added),
            default_gears=[
                gear.name for gear in self.gears.extra if any(line.startswith(gear.added) for line in added)
            ],
        )

    def costs_more(self, spec: Mapping[str, Any], draft: Mapping[str, Any]) -> list[str]:
        """Why the user has to approve a changed plan (``PlanDomain.costs_more``)."""
        workflows = self.context.workflows
        before, after = PlannedWork.of_plan(spec, workflows), PlannedWork.of_draft(draft, workflows)
        return costs_more(before, after, self.gears)


# ---- helpers -----------------------------------------------------------------------------------------------
def _is_wanted(gear: Gear, task: Mapping[str, Any]) -> bool:
    """Whether a completed request has this gear."""
    return (task.get(EXTRA_GEARS) or {}).get(gear.name) is not None


def with_proposed_gpu(task: Any, draft: Mapping[str, Any]) -> Any:
    """The request as it was written, with the GPU type that its ``draft`` gave it (the default: the one of
    the first connected worker). So the plan runs on the GPU that the user has approved, even when another
    worker is the first one now."""
    proposed = (draft.get("task") or {}).get("gpu_type")
    if isinstance(task, Mapping) and proposed is not None and task.get("gpu_type") is None:
        return {**task, "gpu_type": proposed}
    return task


def _named_models(task: Any) -> list[str]:
    """The models that a request names, whatever else is wrong with it."""
    model = task.get("model") if isinstance(task, Mapping) else None
    if not isinstance(model, Mapping):
        return []
    several = model.get("candidates")
    several = several.get("ids") if isinstance(several, Mapping) else several
    return [
        one
        for one in (model.get("id"), *(several if isinstance(several, (list, tuple)) else ()))
        if isinstance(one, str)
    ]


def _as_proposed(task: Any, draft: Mapping[str, Any]) -> Any:
    """The request as it was written, with everything that its ``draft`` got from the workers, the defaults
    and the step cards of that moment: the GPU type, the gears after the Data Gear and the extra steps."""
    task = with_proposed_gpu(task, draft)
    completed = {name: draft["task"][name] for name in (EXTRA_GEARS, EXTRA_STEPS) if name in draft["task"]}
    return {**task, **completed} if completed else task


def refuse_changed_checkpoint(draft: Mapping[str, Any], spec: Mapping[str, Any]) -> None:
    """Refuse a plan whose own checkpoint file (``summary.start_checkpoint``) is not the one any more that its
    proposal showed."""
    shown = (draft.get("summary") or {}).get("start_checkpoint")
    pinned = spec["gears"]["model"]["checkpoint"]
    if shown is not None and shown["sha256"] != pinned["sha256"]:
        now = {"uri": pinned["uri"], "sha256": pinned["sha256"]}
        raise ConflictError(
            CHECKPOINT_CHANGED,
            f"The checkpoint {pinned['uri']} changed since the plan was proposed (its sha256 was"
            f" {shown['sha256']}, it is {pinned['sha256']}); propose the plan again",
            {"proposed": dict(shown), "now": now},
        )


def _unused_gpus(work: PlannedWork, model: GearModel) -> Iterator[dict[str, Any]]:
    """The user wants more GPUs than a step of this model can use."""
    wanted, name = work.gpu_limit or 1, model.host.binding.model
    if wanted > 1 and work.constraints["budget"]["gpu_count_basis"] == ONE_GPU_MODEL:
        yield {
            "code": ONE_GPU_MODEL,
            "message": f"You asked for {wanted} GPUs, but the model {name} runs on one. So each step gets 1"
            f" GPU, and the plan never uses more than {wanted} at the same time.",
            "details": {"model": name, "gpu_count": wanted},
        }


def _unmeasured(
    work: PlannedWork, model: GearModel, gears: Sequence[Gear], why_not: Mapping[str, Sequence[str]]
) -> Iterator[dict[str, Any]]:
    """The limits of the user that no step of this plan can measure. How fast the model is, or how much memory
    it takes, shows only an engine of the Model Gear. ``gears``: those that the plan has after its Data Gear.
    ``why_not``: for a metric that only another gear can measure, why the plan cannot have that gear."""
    known = {*model.host.binding.spec.metrics, *(metric for gear in gears for metric in gear.measures)}
    for target in work.targets.values():
        metric = target["metric"]
        if target["target"] is None or metric in known:
            continue
        reasons = [*why_not.get(metric, ())]
        because = f" KHAI cannot build an engine to measure it: {'; '.join(reasons)}." if reasons else ""
        yield {
            "code": "guard_not_measured",
            "message": f"No step of this plan measures {metric}, so the plan cannot say whether it is"
            f" {wanted(target)}. This target counts as not met until somebody has measured it.{because}",
            "details": {"metric": metric, **({"reasons": reasons} if reasons else {})},
        }


__all__ = [
    "Requests",
    "refuse_changed_checkpoint",
    "with_proposed_gpu",
]
