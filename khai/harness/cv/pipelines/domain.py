# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A plan for one of the site's pipelines, while it runs (``PlanDomain``).

The whole workflow of such a plan is its one gear. The user has approved its file, so the plan supervisor
compiles it as it is and decides nothing about the steps. For a composed pipeline the user has approved the
step cards instead, and the supervisor writes the file from them. It is also needed when a step fails: it
finds out why, and asks the user before a setting is changed.
"""

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from khai.core.errors import ConflictError, ValidationError
from khai.core.workflow.files import parse_workflow
from khai.core.workflow.masters import ROUNDS
from khai.core.workflow.names import READY_FILE, PlanStatus
from khai.core.workflow.values import shown
from khai.harness.cv.context import CvContext
from khai.harness.cv.gpus import worker_with
from khai.harness.cv.objects import ObjectStore
from khai.harness.cv.pipelines import texts
from khai.harness.cv.pipelines.answers import as_stored, place_problems, take_in
from khai.harness.cv.pipelines.delivery import PipelineReports
from khai.harness.cv.pipelines.kit import PipelineKit, allowed, plan_values
from khai.harness.cv.pipelines.pipeline import Pipeline
from khai.harness.cv.pipelines.questions import every_step
from khai.harness.cv.pipelines.request import PIPELINE_CHANGED, changed_since, terms
from khai.harness.cv.pipelines.work import PIPELINE, PipelineWork
from khai.harness.cv.plan.results import CUT_SHORT
from khai.harness.cv.report.steps import SHORT
from khai.harness.workflow.compile import Approved, Offer
from khai.harness.workflow.objects import is_artifact
from khai.harness.workflow.plans.domain import GearChoice, PlanFacts, Verdict
from khai.harness.workflow.store import RoundRecord, RunRecord
from khai.harness.workflow.words import listed

NOT_READABLE = "file_not_readable"
STORED, WORKER = "files", "worker"  # in ``Plan.prepared``
_ALL = "It is all of this plan."


@dataclass(frozen=True)
class PipelineSite:
    """What all plans for pipelines share: the ``pipelines`` of the site by their names, the ``objects`` that
    the steps read and make, and the ``reports``. ``offer``: what the site has for a workflow file now, with
    the servers of a ``CvContext``."""

    pipelines: Mapping[str, Pipeline]
    objects: ObjectStore
    reports: PipelineReports
    offer: Callable[[CvContext], Offer]


class PipelineDomain:
    """The plans for pipelines on a site whose servers are those of ``context``, with which a plan was
    approved (``PlanDomain`` describes each method)."""

    def __init__(self, context: CvContext, site: PipelineSite) -> None:
        self.context, self.site = context, site

    def terms(self, spec: Mapping[str, Any]) -> dict[str, Any]:
        """The limits of a plan, and in words what they mean."""
        return terms(spec)

    def offer(self, spec: Mapping[str, Any]) -> Offer:
        """What the site has for the workflow file of a plan, with the images of its pipeline."""
        offer = self.site.offer(self.context)
        pipeline = self.site.pipelines.get(PipelineWork.of_plan(spec).name)
        return offer if pipeline is None else pipeline.on(offer)

    # ---- while the plan runs -------------------------------------------------------------------------------
    def choices(self, facts: PlanFacts) -> Sequence[GearChoice]:
        """The pipeline, until it has run."""
        if facts.runs:
            return ()
        work = self._work(facts)
        if work.is_composed:
            return (GearChoice(work.name, work.name, "", change=_how_to_compose(work), why=_ALL),)
        as_it_is = "Write only the lines under metadata anew: the user has approved this file as it is"
        change = (as_it_is, *_lines_to_leave_out(facts))
        return (GearChoice(work.name, work.name, READY_FILE, change=change, why=_ALL),)

    def prepare(self, facts: PlanFacts, report: Callable[[str], None]) -> Mapping[str, Any]:
        """Take the user's files into KHAI's store, look at the folders once more, and find the worker whose
        GPUs the user has named."""
        work = self._work(facts)
        asks, stored = self._pipeline(work).asks, {}
        files = as_stored(asks, work.files)
        held = {name: self.site.objects.held(one["sha256"], one["schema"]) for name, one in files.items()}
        there = {name: value for name, value in work.answers.items() if held.get(name) is None}
        if problems := place_problems(asks, there, self.context.stores):
            raise ValidationError(NOT_READABLE, "; ".join(problems.values()), {"issues": problems})
        for name, one in files.items():
            stored[name] = take_in(self.site.objects, work.files[name], one, report)
        prepared: dict[str, Any] = {STORED: stored}
        if work.request.get("gpu_devices"):
            before = facts.plan.prepared.get(WORKER)
            prepared[WORKER] = before or worker_with(work.request, self.site.offer(self.context).workers)
        return prepared

    def approved(self, facts: PlanFacts, gear: str) -> tuple[Approved, PipelineKit]:
        """The file that the user has approved, with their answers."""
        work, plan = self._work(facts), facts.plan
        devices = work.request.get("gpu_devices")
        found = allowed(
            self._pipeline(work),
            plan.plan_id,
            self.plan_values(facts, gear),
            gpus=work.gpus or 1,
            gpu_type=work.request.get("gpu_type"),
            worker=plan.prepared.get(WORKER),
            gpu_devices=tuple(devices) if devices else None,
            place=work.request.get("place") or {},
            settings=plan.settings,
        )
        return found, PipelineKit()

    def plan_values(self, facts: PlanFacts, gear: str) -> Mapping[str, Any]:
        """The user's answers, with the files as KHAI has stored them."""
        work = self._work(facts)
        asks = work.pipeline["asks"]
        files = facts.plan.prepared.get(STORED) or as_stored(asks, work.files)
        return plan_values(asks, work.answers, files)

    def verdict(self, facts: PlanFacts) -> Verdict:
        """Whether the pipeline has done its work. How good its results are is for the user to judge: KHAI
        does not know what they mean."""
        run = facts.last
        if run is None:
            return Verdict(PlanStatus.EXHAUSTED, "no step has run")
        made = {name: value for name, value in (run.delivered or {}).items() if value is not None}
        failed, reason = bool(run.detail.get("failures")), texts.why(run)
        if failed and not made:
            said = f"the pipeline {run.gear} has failed before it made anything"
            return Verdict(PlanStatus.FAILED, f"{said}: {reason}")
        run_id, result = (
            run.run_id if made else None,
            {"made": {name: _short(one) for name, one in made.items()}},
        )
        if failed or run.reason in CUT_SHORT:
            return Verdict(PlanStatus.EXHAUSTED, f"the work is not complete: {reason}", run_id, result)
        return Verdict(PlanStatus.COMPLETED, reason, run_id, result)

    def view(self, facts: PlanFacts) -> dict[str, Any]:
        """Which pipeline the plan runs, and the user's answers."""
        work = self._work(facts)
        about = {name: work.pipeline[name] for name in ("name", "description")}
        return {PIPELINE: about, "answers": work.request["values"]}

    def report(self, facts: PlanFacts) -> None:
        """Write the report of a plan that goes on."""
        self.site.reports.write(facts, self._work(facts))

    # ---- the end -------------------------------------------------------------------------------------------
    def deliver(self, facts: PlanFacts, verdict: Verdict) -> dict[str, Any]:
        """Fill the delivery folder, and say what is there."""
        return self.site.reports.deliver(facts, self._work(facts))

    # ---- words for the user --------------------------------------------------------------------------------
    def started_text(self, facts: PlanFacts) -> str:
        """The limits of the plan, and its steps."""
        return texts.limits_text(facts.plan.spec["execution_constraints"])

    def progress_text(self, facts: PlanFacts, run: RunRecord, round: RoundRecord | None) -> str:
        """What a round of the pipeline's loop has brought. Nothing when the whole pipeline is done: the plan
        ends then, and the user hears the result."""
        if round is None:
            return ""
        return texts.round_text(round, self._work(facts).constraints["rounds"]["maximum"])

    def ended_text(self, facts: PlanFacts) -> str:
        """What the plan has made."""
        return texts.ended_text(facts.plan)

    # ---- helpers -------------------------------------------------------------------------------------------
    def _work(self, facts: PlanFacts) -> PipelineWork:
        return PipelineWork.of_plan(facts.plan.spec)

    def _pipeline(self, work: PipelineWork) -> Pipeline:
        """The site's pipeline of the plan. ``ConflictError`` when it is not the approved one any more."""
        pipeline = self.site.pipelines.get(work.name)
        if (reason := changed_since(work, pipeline)) is not None:
            raise ConflictError(
                PIPELINE_CHANGED,
                f"{reason}. The user has approved the old one. A new plan can go on from this one",
                {PIPELINE: work.name},
            )
        return pipeline


def _how_to_compose(work: PipelineWork) -> tuple[str, ...]:
    """What the supervisor may write for a composed pipeline."""
    rounds = work.constraints.get("rounds")
    most = f"max_rounds: ${{plan.{ROUNDS}}}, which is {rounds['maximum']}" if rounds else None
    return (
        f"Write the whole file yourself, from these step cards only: {listed(work.constraints['steps'])}",
        f"It may have one loop, with {most}" if most else "It may have no loop",
    )


def _lines_to_leave_out(facts: PlanFacts) -> Iterator[str]:
    """The settings in the approved file for which the user has agreed to another value since. KHAI fills it
    in where the file says nothing."""
    agreed = facts.plan.settings
    for name, step in every_step(parse_workflow(facts.plan.spec[PIPELINE]["file"])):
        for setting in step.settings:
            if setting in agreed.get(step.uses, {}):
                value = shown(agreed[step.uses][setting])
                yield f"Leave out the line {setting} of the step {name}: the user has agreed to {value} since"


def _short(value: Any) -> Any:
    """A result for the supervisor: a file by its name and its format, and a long value by its size."""
    if is_artifact(value):
        return {name: value[name] for name in ("name", "schema") if name in value}
    text = str(value)
    return value if len(text) <= SHORT else f"{len(text):,} characters"


__all__ = ["NOT_READABLE", "PipelineDomain", "PipelineSite"]
