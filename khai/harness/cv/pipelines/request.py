# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""From a request for one of the site's pipelines to the approved plan (``PlanRequests``).

A request (``khai.core.cv.schema.PipelineRequest``) names the pipeline, answers its questions, and says how
much the plan may use, and perhaps where single steps run:

    pipeline: pose-finetune
    values: {data: {images: /data/bop, train_list: /data/bop/train.jsonl}, epochs: 10}
    budget: {gpu_hours: 4}
    place: {pose-predict: {gpu_type: Jetson Thor}}

KHAI fills in what is left out, and checks everything that it can without starting anything: the answers, the
budget, the GPUs, and the workflow file with these answers in it. So a proposal is a plan that can run. For a
composed pipeline there is no file yet: the proposal shows the step cards that it can be made of.
"""

from collections.abc import Callable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

from khai.core.cv.schema import PipelineRequest
from khai.core.errors import ConflictError, KhaiError, ProviderError, ValidationError
from khai.core.workflow.cards import GPUS_OF_PLAN, StepCard
from khai.core.workflow.masters import ROUNDS
from khai.core.workflow.names import StepType
from khai.core.workflow.values import value_problem
from khai.harness.cv.context import CvContext
from khai.harness.cv.defaults import SiteDefaults
from khai.harness.cv.gpus import (
    NO_WORKER,
    gpu_count,
    gpu_field,
    gpu_summary,
    outdated_warnings,
    with_gpu_type,
    worker_with,
)
from khai.harness.cv.limits import (
    FROM_DEFAULT,
    FROM_REQUEST,
    budget_facts,
    budget_issues,
    budget_text,
    runtime_facts,
    runtime_warnings,
)
from khai.harness.cv.methods import shown_servers
from khai.harness.cv.pipelines import changes
from khai.harness.cv.pipelines.answers import FILE_CHANGED, Answers, as_stored, read_answers
from khai.harness.cv.pipelines.kit import PipelineKit, allowed, grouped, plan_values
from khai.harness.cv.pipelines.pipeline import Pipeline
from khai.harness.cv.pipelines.questions import MAX_ROUNDS_RULE, every_step
from khai.harness.cv.pipelines.texts import limits_text
from khai.harness.cv.pipelines.trial import why_not
from khai.harness.cv.pipelines.work import (
    COMPOSED,
    FILES,
    IMAGES,
    PIPELINE,
    QUESTIONS,
    SPEC_VERSION,
    PipelineWork,
)
from khai.harness.cv.plan.extra_steps import what_runs
from khai.harness.cv.plan.stale import AGAIN, GPUS_GONE, changed_deft_model, changed_servers
from khai.harness.cv.schema import digest
from khai.harness.cv.site_files import file_digest, is_readable
from khai.harness.workflow.compile import (
    Approved,
    Compiled,
    Offer,
    called,
    card_requirements,
    compile_workflow,
)
from khai.harness.workflow.plans.domain import Header, NewPlan, PlanFacts
from khai.harness.workflow.plans.records import SECONDS_PER_HOUR, Plan, PlanLimits, Proposal
from khai.harness.workflow.words import listed
from khai.harness.workflow.workers import no_worker, runs_scripts

# Why a proposal cannot be approved any more (and see ``khai.harness.cv.plan.stale``)
PIPELINE_CHANGED = "pipeline_changed"
# Where the number of GPUs of a plan comes from (``budget.gpu_count_basis``), besides ``gpus.gpu_count``
OF_THE_CARDS, NO_GPUS = "step_cards", "no_step_uses_a_gpu"
_DRAFT = "plan-draft"  # the id in the workflow file until the plan has one
_PLACE = ("worker", "gpu_type")
_GPU_FIELDS = ("gpu_type", "gpu_count", "gpu_devices")


class PipelineRequests:
    """The requests for the ``pipelines`` of a site, as it is configured now (``PlanRequests`` describes each
    method). ``offer``: what the site has for a workflow file, with the servers of a context."""

    def __init__(
        self,
        context: CvContext,
        defaults: SiteDefaults,
        pipelines: Mapping[str, Pipeline],
        offer: Callable[[CvContext], Offer],
    ) -> None:
        self.context, self.pipelines = context, pipelines
        self._defaults, self._offer = defaults, offer

    # ---- what a request can ask for ------------------------------------------------------------------------
    def catalog(self) -> list[dict[str, Any]]:
        """Every pipeline of the site: what it is for, what it asks (``asks``), what its steps run, and, if no
        plan can use it here, the reasons (``why_not``)."""
        offer = self._offer(self.context)
        return [self._row(pipeline, offer) for pipeline in self.pipelines.values()]

    def _row(self, pipeline: Pipeline, offer: Offer) -> dict[str, Any]:
        problems = why_not(pipeline, offer)
        return {
            PIPELINE: pipeline.name,
            "description": pipeline.master.description,
            **({COMPOSED: True} if pipeline.is_composed else {}),
            "asks": grouped({name: _question(rule) for name, rule in pipeline.asks.items()}),
            "steps": [
                {"uses": uses, **_what(step), "gpus": step.body["requirements"]["gpu"]}
                for uses, step in pipeline.steps.items()
            ],
            **({"why_not": problems} if problems else {}),
        }

    # ---- the proposal --------------------------------------------------------------------------------------
    def draft(self, task: Any, before: PlanFacts | None = None) -> dict[str, Any]:
        """The request, complete and checked. ``ValidationError`` (``invalid_task``) lists everything that is
        wrong with it."""
        request, applied = _form(task)
        offer = self._offer(self.context)
        pipeline = self._pipeline(request[PIPELINE], offer)
        source = FROM_REQUEST if (request.get("budget") or {}).get("wall_clock_s") else FROM_DEFAULT
        offer = pipeline.on(offer)
        answers = read_answers(
            pipeline.asks, request.get("values") or {}, self.context.stores, name=pipeline.name
        )
        request["values"] = grouped(answers.values)
        applied += [*answers.filled, *self._defaults.with_budget(request, self.context)]
        issues = [
            *answers.issues,
            *_place_issues(request, pipeline),
            *budget_issues(request["budget"], self.context.defaults["limits"]),
        ]
        refused = None
        try:
            gpus, filled, wrong = _gpus(request, pipeline, offer)
            applied, issues = [*applied, *filled], [*issues, *wrong]
        except KhaiError as error:
            if not issues:
                raise
            refused = error
        if issues:
            _refuse(issues, applied, refused)
        parts = self._checked(pipeline, request, answers, gpus["count"], offer, applied)
        return {
            "task": request,
            "defaults_applied": applied,
            "digest": digest(
                {
                    "task": request,
                    PIPELINE: pipeline.fingerprint,
                    FILES: {name: one["sha256"] for name, one in answers.files.items()},
                }
            ),
            "summary": self._summary(pipeline, request, answers, parts, gpus, source, offer),
            PIPELINE: {
                **_named(pipeline),
                "fingerprint": pipeline.fingerprint,
                QUESTIONS: [*pipeline.asks],
            },
            FILES: dict(answers.files),
        }

    def _pipeline(self, name: str, offer: Offer) -> Pipeline:
        """The pipeline that a request names, if a plan can use it here."""
        pipeline = self.pipelines.get(name)
        if pipeline is None:
            has = f"It has {listed(self.pipelines)}" if self.pipelines else "It has none"
            _refuse([f"{PIPELINE}: this site has no pipeline {name}. {has}"])
        if problems := why_not(pipeline, offer):
            _refuse([f"{PIPELINE}: no plan can use {name} on this site: {'; '.join(problems)}"])
        return pipeline

    def _checked(
        self,
        pipeline: Pipeline,
        request: Mapping[str, Any],
        answers: Answers,
        gpus: int,
        offer: Offer,
        applied: Sequence[str],
    ) -> "_Parts":
        """What the plan runs, with the answers of the user in it. A step that no connected worker can do is a
        problem too: the plan would wait for one."""
        try:
            parts = _parts(pipeline, request, answers.values, answers.files, gpus, offer)
        except ValidationError as error:
            _refuse([f"workflow: {problem}" for problem in error.detail["problems"]], applied)
        if missing := list(_without_worker(parts, offer)):
            _refuse([f"workflow: {text}" for text in missing], applied)
        return parts

    def _summary(
        self,
        pipeline: Pipeline,
        request: Mapping[str, Any],
        answers: Answers,
        parts: "_Parts",
        gpus: Mapping[str, Any],
        source: str,
        offer: Offer,
    ) -> dict[str, Any]:
        """What the user is shown before they approve the plan."""
        budget, supervisor = request["budget"], self.context.vlm_endpoint or {}
        warnings = [*runtime_warnings(budget), *outdated_warnings(offer.outdated)]
        constraints = {
            "budget": budget_facts(budget, gpus),
            **({"runtime": runtime_facts(budget, source)} if budget.get("wall_clock_s") else {}),
            **({"rounds": {"maximum": parts.rounds}} if parts.rounds is not None else {}),
            **({COMPOSED: True} if pipeline.is_composed else {}),
            "servers": shown_servers(self.context, parts.servers),
            IMAGES: parts.images(offer.images),
            "steps": parts.shown,
        }
        return {
            PIPELINE: _named(pipeline),
            "values": request["values"],
            **({FILES: dict(answers.files)} if answers.files else {}),
            **({} if parts.results is None else {"results": list(parts.results)}),
            "deft_model": supervisor.get("model"),
            "deft_base_url": supervisor.get("base_url"),
            "budget": budget_text(budget),
            "execution_constraints": constraints,
            "execution_disclosure": limits_text(constraints),
            **({"gpu": gpu_summary(request, offer.workers, gpus)} if gpus["count"] else {}),
            **({"warnings": warnings} if warnings else {}),
        }

    # ---- the approval --------------------------------------------------------------------------------------
    def stale(self, draft: Mapping[str, Any]) -> dict[str, Any] | None:
        """Why a draft cannot be approved any more: the site has another pipeline, model, server or worker
        now, or a file is another one."""
        work, offer = PipelineWork.of_draft(draft), self._offer(self.context)
        shown = work.constraints["servers"]
        return (
            changed_deft_model(self.context, draft["summary"])
            or changed_servers(shown, shown_servers(self.context, shown))
            or _changed_files(work)
            or self._cannot_run(work, offer)
        )

    def _cannot_run(self, work: PipelineWork, offer: Offer) -> dict[str, Any] | None:
        """Why the site cannot run the pipeline any more as the user has seen it."""
        pipeline = self.pipelines.get(work.name)
        if (reason := changed_since(work, pipeline)) is not None:
            return {"code": PIPELINE_CHANGED, "message": f"{reason}. {AGAIN}", "details": {}}
        offer = pipeline.on(offer)
        if not offer.workers:
            return None  # one may be back in a moment, and until then no plan is created
        try:
            parts = _parts(pipeline, work.request, work.answers, work.files, work.gpus, offer)
        except ValidationError as error:
            problems = list(error.detail["problems"])
            said = f"This site cannot run the pipeline {work.name} any more: {'; '.join(problems)}"
            return {
                "code": PIPELINE_CHANGED,
                "message": f"{said}. {AGAIN}",
                "details": {"problems": problems},
            }
        except ProviderError as error:  # the GPUs that the user has named
            return {"code": GPUS_GONE, "message": f"{error.message}. {AGAIN}", "details": dict(error.detail)}
        shown = work.constraints.get(IMAGES)
        if shown is not None and shown != parts.images(offer.images):
            said = f"The images of the pipeline {work.name} have other addresses now"
            return {"code": PIPELINE_CHANGED, "message": f"{said}. {AGAIN}", "details": {}}
        if missing := list(_without_worker(parts, offer)):
            return {"code": GPUS_GONE, "message": f"{'; '.join(missing)}. {AGAIN}", "details": {}}
        return None

    def create(self, proposal: Proposal, header: Header) -> NewPlan:
        """The plan of a proposal, exactly as it was shown. ``ConflictError`` when the site has another
        pipeline of this name now (``pipeline_changed``), or no worker that is connected
        (``no_gpu_worker``)."""
        draft, replaces, context = proposal.draft, header.replaces, self.context
        work, offer = PipelineWork.of_draft(draft), self._offer(context)
        pipeline = self.pipelines.get(work.name)
        if (reason := changed_since(work, pipeline)) is not None:
            raise ConflictError(PIPELINE_CHANGED, f"{reason}. {AGAIN}", {PIPELINE: work.name})
        if work.on_workers and not offer.workers:
            raise ConflictError(
                NO_WORKER,
                f"No worker is connected now, and {listed(work.on_workers)} would wait for one. Approve the"
                " plan again when a worker is there",
                {"steps": work.on_workers},
            )
        budget, cards = work.request["budget"], pipeline.steps
        spec = {
            "schema_version": SPEC_VERSION,
            "plan_id": header.plan_id,
            "revision": 1,
            "source_task": deepcopy(dict(work.request)),
            "task_digest": proposal.digest,
            "defaults_applied": list(draft["defaults_applied"]),
            PIPELINE: {
                **draft[PIPELINE],
                "asks": {name: dict(rule) for name, rule in pipeline.asks.items()},
                "uses": list(pipeline.uses),
                "file": None if pipeline.is_composed else pipeline.written_for(header.plan_id),
            },
            FILES: dict(work.files),
            "budget": dict(budget),
            "compiled_at": header.created_at,
            "execution_constraints": work.constraints,
            "trace": dict(header.trace),
            **(
                {"parent_plan_id": replaces["plan_id"], "replan_reason": replaces["reason"]}
                if replaces
                else {}
            ),
        }
        limits = PlanLimits(
            gpu_seconds=budget["gpu_hours"] * SECONDS_PER_HOUR,
            wall_seconds=budget.get("wall_clock_s"),
            final_gpu_seconds=0.0,  # a pipeline has no test set of its own
            gpus=work.gpu_limit,
        )
        servers = {
            "llm_endpoint": context.llm_endpoint,
            "vlm_endpoint": context.vlm_endpoint,
            "sdg_endpoint": context.sdg_endpoint,
        }
        steps = {uses: _resolved(card, pipeline.master.images) for uses, card in cards.items()}
        return NewPlan(spec, limits, {"steps": steps, **servers}, servers)

    # ---- a changed plan ------------------------------------------------------------------------------------
    def changed(self, draft: Mapping[str, Any], change: Any) -> dict[str, Any]:
        """The request of ``draft`` with the user's change in it."""
        return changes.changed_request(draft, change, self.pipelines.get(draft["task"][PIPELINE]))

    def costs_more(self, spec: Mapping[str, Any], draft: Mapping[str, Any]) -> list[str]:
        """Why the user has to approve a changed plan."""
        return changes.costs_more(PipelineWork.of_plan(spec), PipelineWork.of_draft(draft))

    def continued(
        self, before: PlanFacts, draft: Mapping[str, Any]
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """How far an ended plan has come, and whether the new one gets any further."""
        old, new = PipelineWork.of_plan(before.plan.spec), PipelineWork.of_draft(draft)
        return changes.facts(before, old, new), list(changes.warnings(before, old, new))

    def kept_settings(self, before: Plan, draft: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        """What the user has agreed to in the plan before, as far as it fits the new request."""
        old, new = PipelineWork.of_plan(before.spec), PipelineWork.of_draft(draft)
        return changes.kept_settings(before.settings, old, new, self.pipelines[new.name])

    def terms(self, spec: Mapping[str, Any]) -> dict[str, Any]:
        """The limits of a plan, and in words what they mean."""
        return terms(spec)


# ---- what a plan for a pipeline also needs while it runs ---------------------------------------------------
def terms(spec: Mapping[str, Any]) -> dict[str, Any]:
    """The limits of a plan, and in words what they mean (``PlanDomain.terms``)."""
    constraints = spec["execution_constraints"]
    return {"execution_constraints": constraints, "execution_disclosure": limits_text(constraints)}


def changed_since(work: PipelineWork, pipeline: Pipeline | None) -> str | None:
    """Why the site's ``pipeline`` is not the one any more that the user has approved or was shown; None: it
    is."""
    if pipeline is None:
        return f"This site has no pipeline {work.name} any more"
    if pipeline.fingerprint != work.pipeline["fingerprint"]:
        return f"The pipeline {work.name} has changed on this site"
    if pipeline.problems:
        return f"This site cannot run the pipeline {work.name} any more: {'; '.join(pipeline.problems)}"
    return None


@dataclass(frozen=True)
class _Parts:
    """What a plan runs, as its proposal shows it. ``steps``: what each step is and what it needs, by its name
    in the workflow file; for a composed pipeline, whose file nobody knows yet, by its step card.
    ``place``: where the user wants single steps. ``rounds``: of the loop; None: there is none. ``results``:
    the names of what the user gets; None: nobody knows them yet."""

    steps: Mapping[str, tuple[StepCard, Mapping[str, Any]]]
    place: Mapping[str, Mapping[str, str]]
    rounds: int | None
    results: tuple[str, ...] | None

    @property
    def servers(self) -> list[str]:
        """The servers that the steps call."""
        return sorted({name for _, needs in self.steps.values() for name in called(needs)})

    def images(self, addresses: Mapping[str, str]) -> dict[str, str]:
        """The images in which the steps run, by their names. ``addresses``: those of the site."""
        names = {card.body["task"].get("image") for card, _ in self.steps.values()}
        return {name: addresses[name] for name in sorted(names - {None})}

    @property
    def shown(self) -> dict[str, dict[str, Any]]:
        """The steps as a proposal shows them."""
        return {
            name: {"uses": card.uses, **_what(card), "gpus": needs["gpu"], **self._own_place(card, needs)}
            for name, (card, needs) in self.steps.items()
        }

    def _own_place(self, card: StepCard, needs: Mapping[str, Any]) -> dict[str, Any]:
        """Where a step has to run, when its card or the user says so for this step alone."""
        said = {**card.body["requirements"], **self.place.get(card.uses, {})}
        return {name: needs[name] for name in _PLACE if said.get(name) and needs.get(name)}


def _parts(
    pipeline: Pipeline,
    request: Mapping[str, Any],
    answers: Mapping[str, Any],
    files: Mapping[str, Mapping[str, Any]],
    gpus: int,
    offer: Offer,
) -> _Parts:
    """The parts of a plan (``compiled`` has the arguments and the errors)."""
    place = request.get("place") or {}
    if not pipeline.is_composed:
        lock = compiled(pipeline, request, answers, files, gpus, offer).workflow
        needs = {step.name: step.requirements for step in lock.every_step}
        cards = {name: pipeline.steps[one.uses] for name, one in every_step(pipeline.file(_DRAFT))}
        steps = {name: (card, needs[name]) for name, card in cards.items()}
        return _Parts(steps, place, lock.loop.max_rounds if lock.loop else None, tuple(lock.deliver))
    approved = _allowed(pipeline, request, answers, files, gpus, offer)
    steps = {uses: (one, card_requirements(one, approved, offer)) for uses, one in pipeline.steps.items()}
    rounds = answers.get(ROUNDS) if ROUNDS in pipeline.asks else None
    problem = None if rounds is None else value_problem(rounds, MAX_ROUNDS_RULE)
    if problem:
        problems = [f"values.{ROUNDS}: {problem}"]
        raise ValidationError("invalid_workflow_file", problems[0], {"problems": problems})
    return _Parts(steps, place, rounds, None)


def compiled(
    pipeline: Pipeline,
    request: Mapping[str, Any],
    answers: Mapping[str, Any],
    files: Mapping[str, Mapping[str, Any]],
    gpus: int,
    offer: Offer,
) -> Compiled:
    """The workflow file of a request, compiled as it will be for its plan. ``gpus``: how many a step with
    ``gpu: plan`` gets. ``ValidationError`` with its ``problems``, and ``ProviderError`` when no worker has
    the GPUs that the user has named."""
    approved = _allowed(pipeline, request, answers, files, gpus, offer)
    return compile_workflow(pipeline.written_for(_DRAFT), approved, offer, PipelineKit())


def _allowed(
    pipeline: Pipeline,
    request: Mapping[str, Any],
    answers: Mapping[str, Any],
    files: Mapping[str, Mapping[str, Any]],
    gpus: int,
    offer: Offer,
) -> Approved:
    """What the plan of a request will allow."""
    devices = request.get("gpu_devices")
    return allowed(
        pipeline,
        _DRAFT,
        plan_values(pipeline.asks, answers, as_stored(pipeline.asks, files)),
        gpus=gpus or 1,
        gpu_type=request.get("gpu_type"),
        worker=worker_with(request, offer.workers) if devices else None,
        gpu_devices=tuple(devices) if devices else None,
        place=request.get("place") or {},
    )


# ---- helpers -----------------------------------------------------------------------------------------------
def _form(task: Any) -> tuple[dict[str, Any], list[str]]:
    """The request without its empty fields, and what was filled in. ``invalid_task`` when it has not the form
    of one."""
    if not isinstance(task, Mapping):
        _refuse([f"<root>: a request for a pipeline is a JSON object with {PIPELINE} and values"])
    given = _without_empty(task)
    if isinstance(given.get("budget"), Mapping):
        given["budget"] = _without_empty(given["budget"])
    if not given.get("place"):
        given.pop("place", None)
    known = PipelineRequest.model_fields
    issues = [
        f"{name}: a request for a pipeline has no such field. The answers to its questions go under values"
        for name in given
        if name not in known
    ]
    applied = [] if "schema_version" in given else ["schema_version = 1 (request schema)"]
    request = {"schema_version": 1, **{name: value for name, value in given.items() if name in known}}
    found = PipelineRequest.problems(request, "request")
    issues += [text.removeprefix("Invalid request: ") for text in found]
    if issues:
        _refuse(issues, applied)
    return request, applied


def _without_empty(fields: Mapping[str, Any]) -> dict[str, Any]:
    return {name: deepcopy(value) for name, value in fields.items() if value is not None}


def _gpus(
    request: dict[str, Any], pipeline: Pipeline, offer: Offer
) -> tuple[dict[str, Any], list[str], list[str]]:
    """The GPUs of the plan (``count``, and its ``basis``), what was filled in for them in the ``request``,
    and what is wrong with what it says. ``KhaiError`` when no connected worker has such GPUs."""
    if pipeline.is_composed:
        cards = pipeline.steps
    else:
        cards = {name: pipeline.steps[one.uses] for name, one in every_step(pipeline.file(_DRAFT))}
    wanted = {name: card.body["requirements"]["gpu"] for name, card in cards.items()}
    if not any(wanted.values()):
        asked = [name for name in _GPU_FIELDS if name in request]
        wrong = [f"{name}: no step of {pipeline.name} uses a GPU" for name in asked]
        return {"count": 0, "basis": NO_GPUS}, [], wrong
    filled = with_gpu_type(request, offer.workers, offer.outdated)
    limit = len(request["gpu_devices"]) if request.get("gpu_devices") else request.get("gpu_count")
    fixed = {name: count for name, count in wanted.items() if count != GPUS_OF_PLAN}
    wrong = [
        f"gpu_count: the step {name} needs {count} GPUs, so the plan cannot do with {limit}"
        for name, count in fixed.items()
        if limit is not None and count > limit
    ]
    if GPUS_OF_PLAN in wanted.values():
        return gpu_count(request, offer.workers), filled, wrong
    return {"count": max(fixed.values()), "basis": OF_THE_CARDS}, filled, wrong


def _without_worker(parts: _Parts, offer: Offer) -> Iterator[str]:
    """Each step that no connected worker can do, with what it needs."""
    for name, (card, needs) in parts.steps.items():
        on_worker = card.type is StepType.DOCKER or runs_scripts(needs)
        if on_worker and (missing := no_worker(needs, offer.workers, offer.outdated)):
            yield f"the step {name} needs {missing}"


def _changed_files(work: PipelineWork) -> dict[str, Any] | None:
    """The refusal when a file that the plan pins is another one now."""
    for name, one in work.files.items():
        path = Path(one["path"])
        if not is_readable(path) or file_digest(path) != one["sha256"]:
            message = f"The file {path} (values.{name}) has changed since this plan was proposed. {AGAIN}"
            return {"code": FILE_CHANGED, "message": message, "details": {"path": str(path)}}
    return None


def _place_issues(request: Mapping[str, Any], pipeline: Pipeline) -> Iterator[str]:
    """What is wrong with the places of single steps, before anybody looks for the workers."""
    for uses in request.get("place") or {}:
        card = pipeline.steps.get(uses)
        if card is None:
            yield f"place.{uses}: {pipeline.name} has no such step card. It has {listed(pipeline.steps)}"
        elif card.type is not StepType.DOCKER and not runs_scripts(card.body["requirements"]):
            yield f"place.{uses}: this step runs in the gateway, on no worker"


def _what(card: StepCard) -> dict[str, Any]:
    return {"description": card.description, **what_runs(card)}


def _resolved(card: StepCard, images: Mapping[str, str]) -> dict[str, Any]:
    """What a step card leaves to the site, as it is now."""
    image = card.body["task"].get("image")
    return {"version": card.version, **({"image": images[image]} if image else {})}


def _question(rule: Mapping[str, Any]) -> dict[str, Any]:
    """The rule of a question as the catalog shows it. Most questions need an answer, so only the others say
    that they do not."""
    shown = {name: value for name, value in rule.items() if name != "required"}
    return shown if rule["required"] else {**shown, "required": False}


def _named(pipeline: Pipeline) -> dict[str, str]:
    return {"name": pipeline.name, "description": pipeline.master.description}


def _refuse(issues: Sequence[str], applied: Sequence[str] = (), gpu: KhaiError | None = None) -> NoReturn:
    """``invalid_task`` with every issue, and what was filled in. ``gpu``: why no worker has the GPUs."""
    details: dict[str, Any] = {"issues": list(issues), "defaults_applied": list(applied)}
    if gpu is not None:
        details["issues"].append(f"{gpu_field(gpu)}: {gpu.message}")
        details["gpu"] = {"code": gpu.code, **gpu.detail}
    raise ValidationError("invalid_task", "The task cannot be planned", details)


__all__ = [
    "FILE_CHANGED",
    "PIPELINE_CHANGED",
    "PipelineRequests",
    "changed_since",
    "compiled",
    "terms",
]
