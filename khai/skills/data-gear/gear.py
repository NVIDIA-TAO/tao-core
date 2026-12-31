# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What KHAI has to know about the gear ``data``: the DEFT loop, or one part of it that the user has asked
for, such as a gap analysis.

A request says what this gear does in its own blocks (``workflow``, ``data``, ``methods``), so the gear has no
questions of its own. ``khai.harness.cv.plan.gear`` explains each method."""

from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

from khai.core.cv.vocab import Module, Role
from khai.harness.cv.kit import HYPERPARAMETERS, CvKit
from khai.harness.cv.plan import gear as general
from khai.harness.cv.plan.changes import same_steps
from khai.harness.cv.plan.extra_steps import approved_settings, approved_steps, to_add
from khai.harness.cv.plan.gear import Offer, Standing, Stop, has_test_set
from khai.harness.cv.plan.models import GearModel
from khai.harness.cv.plan.results import GearResult
from khai.harness.cv.plan.review import has_review
from khai.harness.cv.plan.spec import IMAGE_GROUPS, PATIENCE, ROUNDS, PlannedWork, kind_of
from khai.harness.cv.plan.texts import reaches, why
from khai.harness.cv.plan.values import TRAINING_STEPS, GearValues
from khai.harness.cv.report.record import review_reasons
from khai.harness.workflow.compile import Approved, joined_settings
from khai.harness.workflow.plans.domain import PlanFacts
from khai.harness.workflow.store import FAILED_ROUND, RunRecord, WorkflowStore
from khai.harness.workflow.words import how_many

from .ready_files import allowed_skills, problems, ready_file
from .report import section

# The methods that this gear never uses: they are for small copies of a model
_NOT_HERE = (Module.QUANTIZE.value, Module.COMPILE.value, Module.MEASURE.value)


class Gear(general.Gear):
    """The Data Gear. Its second run, ``data-2``, is the same loop with another model."""

    takes_workflow = True
    order = 0
    stops = {
        "no_gain": Stop(
            why="the last rounds brought no better model",
            rule="stop when as many rounds in a row as the plan allows brought no better model",
            next_step="add other images to the data pool, or allow another model",
        ),
        "no_failures": Stop(
            why="the gap analysis found nothing left to fix",
            rule="stop when the gap analysis finds nothing left to fix",
            next_step="check the target and the tuning set, or let the gap analysis report smaller groups"
            " (minimum_support): it finds nothing left to fix",
            needs="other data, or another analysis of the failures",
        ),
        "needs_review": Stop(
            why="there is a kind of failure that no rule covers",
            rule="stop when no rule says what to do with a kind of failure: a person has to look",
            needs="deft_mining.routed_kinds with the kinds of failure that had no rule",
        ),
        "no_data_left": Stop(
            why="no new row was found to train on",
            rule="stop when a round finds no new row to train on",
            next_step="add new images to the data pool",
            needs="other images in the data pool",
        ),
    }

    # ---- a request -----------------------------------------------------------------------------------------
    def problems(self, work: PlannedWork) -> list[str]:
        """No ready file does what the request asks for."""
        return problems(work)

    def skills(self, work: PlannedWork, model: GearModel) -> frozenset[str]:
        """The skills whose steps the gear may use when everything that the request has is there."""
        test_set = Role.BENCHMARK.value in work.data
        return allowed_skills(work, test_set=test_set, generates=model.generates, reviews=True)

    # ---- the plan runs -------------------------------------------------------------------------------------
    def offers(self, now: Standing) -> Iterator[Offer]:
        """The work of the request, once. After that the DEFT loop with another model, when a better one could
        help and the site has one."""
        work, tried = now.work, now.ran(self.name)
        if not tried:
            if now.best is None or not _only_scores(work):  # else another gear has scored the start model
                yield self.offer(now, f"it does what the user has asked for: {work.workflow.title}")
            return
        if now.better is None or not (work.is_loop and work.has_target and len(tried) < work.max_models):
            return
        gear = self.next_name(now)
        model = self.site.models.another(work, now.facts, gear, [run.gear for run in tried])
        if model is not None:
            yield Offer(gear, model, None, f"{now.better}, and the plan may also try the model {model}")

    def source(self, best: GearResult | None) -> None:
        """None: every training begins with the start model of the plan, whatever has run before."""
        return None

    def file(self, work: PlannedWork, facts: PlanFacts, offer: Offer) -> dict[str, Any]:
        """The ready file for this work, without the steps that the plan has no use for."""
        model = self.site.models.model(work, offer.model)
        reviews = has_review(work, model.methods, facts.plan.settings)
        found = ready_file(
            work,
            test_set=has_test_set(work, facts),
            generates=model.generates,
            reviews=reviews and self.site.mined_rows() is not None,
        )
        return {**found, "change": found["change"] + to_add(work)}

    def approved(
        self, values: GearValues, gear: str, model: GearModel, after: str | None
    ) -> tuple[Approved, CvKit]:
        """It also has the steps of the site's own skills that the user has asked for."""
        work, binding, settings = values.work, values.binding(model), dict(values.facts.plan.settings)
        methods = _with_detector(model.methods, values.files(model).get("detector"))
        for uses, own in approved_settings(work).items():
            settings[uses] = joined_settings(own, settings.get(uses, {}))  # agreed to since the approval
        approved = values.approved(
            gear,
            model,
            binding,
            {
                "methods": {module: one["name"] for module, one in methods.items()},
                **({ROUNDS: work.rounds} if work.is_loop else {}),
                **({} if work.image_groups is None else {IMAGE_GROUPS: work.image_groups}),
                "epochs": work.epochs,
                "patience": work.patience,
            },
            gears=values.reads_all(gear),
            skills=allowed_skills(
                work,
                test_set=Role.BENCHMARK in values.data,
                generates=model.generates,
                reviews=has_review(work, methods, values.facts.plan.settings),
            ),
            steps=approved_steps(work),
            gpus=work.gpus,
            rounds=ROUNDS if work.is_loop else None,
            settings=settings,
        )
        later = (one.reads(work) for one in self.gears.extra if one.name in work.extra_gears)
        kit = CvKit(
            self.site.context.defaults,
            binding,
            methods,
            kinds=work.kinds,
            only_kinds=work.only_kinds,
            scores_model=work.scores_model,
            read_later=frozenset().union(*later),
        )
        return approved, kit

    def methods(self, work: PlannedWork, model: GearModel) -> dict[str, Any]:
        """The methods of the loop; one that asks a vision model says which one."""
        found = {}
        for module, method in model.methods.items():
            if module not in _NOT_HERE:
                vlm = self.site.context.vlm(module, method)
                found[module] = {**method, **({} if vlm is None else {"vlm": vlm})}
        return found

    def keeps(self, card: str, given: Mapping[str, Any], same: Callable[..., bool]) -> Mapping[str, Any]:
        """A setting of the training holds for its model, whatever the methods of the loop are."""
        if card not in TRAINING_STEPS:
            return super().keeps(card, given, same)
        holds = {"epochs": same("model", "epochs"), HYPERPARAMETERS: same("model")}
        return {name: value for name, value in given.items() if holds.get(name)}

    def needs(self, run: RunRecord, old: PlannedWork, new: PlannedWork, store: WorkflowStore) -> list[str]:
        """More rounds or more patience, when the steps are the same."""
        if not same_steps(old, new):
            return []
        needs = self.needs_more(run, new, new.rounds, store)
        if run.reason == "no_gain" and new.patience <= old.patience:
            needs.append(f"decisions.{PATIENCE} above {old.patience}")
        return needs

    # ---- what the user hears -------------------------------------------------------------------------------
    def round_text(self, work: PlannedWork, state: str, made: Mapping[str, Any]) -> str:
        """What a round has brought, and why it has trained nothing."""
        name, effect = f"round {made['iteration']} of {work.rounds}", made["effect"]
        if state == FAILED_ROUND:
            return f"{name} has failed, and the plan goes on with the best model so far: {effect['failed']}"
        scored = reaches(work, effect)
        if not scored:
            reason = effect["check"]["cause"]
            because = f", because {why(reason, work, self.gears)}" if reason else ""
            return f"{name} has trained no model{because}"
        return (
            f"{name} has trained a model on {how_many(made['action']['trained_rows'], 'row')}, which {scored}"
        )

    def work_text(self, model: str) -> str:
        """What the gear is."""
        return f"the work with the model {model}"

    # ---- the report ----------------------------------------------------------------------------------------
    def section(self, record: Mapping[str, Any], rounds: Mapping[str, Mapping[str, Any]]) -> list[str]:
        """The tables of the rounds; nothing for a plan that has run only other gears."""
        ran = [kind_of(one["gear"]) for one in record.get("gears") or ()]
        return section(record, rounds) if rounds or not ran or self.name in ran else []

    def next_step(self, stop: str, rounds: Sequence[Mapping[str, Any]]) -> str:
        """For a failure without a rule: what a person has to look at."""
        if stop != "needs_review":
            return super().next_step(stop, rounds)
        look = "; ".join(review_reasons(rounds)) or "a kind of failure that no rule covers"
        return f"look at the failures in the gap report: {look}"


def _only_scores(work: PlannedWork) -> bool:
    """Whether the work is nothing but the score of the start model."""
    return {step["step"] for step in work.workflow.steps()} == {"evaluate"}


def _with_detector(
    methods: Mapping[str, Mapping[str, Any]], detector: str | None
) -> dict[str, Mapping[str, Any]]:
    """``methods`` with the file that finds the people in synthetic images."""
    if detector is None:
        return dict(methods)
    module = Module.SYNTHETIC.value
    params = {**methods[module]["params"], "detector": detector}
    return {**methods, module: {**methods[module], "params": params}}


__all__ = ["Gear"]
