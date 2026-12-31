# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What KHAI has to know about the gear ``hpo``: a search for better training settings.

Here is what the user is asked about a search, when a plan is offered one, what its workflow file may use, and
what the chat and the report tell of its trials. ``khai.harness.cv.plan.gear`` explains each method."""

from collections.abc import Collection, Iterator, Mapping, Sequence
from typing import Any

from pydantic import Field

from khai.core.cv.config.search_space import grid_size, is_epochs, search_space, searchable, searched_epochs
from khai.core.cv.defaults import MAX_TRIALS
from khai.core.cv.schema.common import Count, Document, HyperparameterSpace, Positive
from khai.core.cv.schema.request import GpuCount
from khai.core.cv.vocab import HpoMethod
from khai.core.workflow.names import READY_FILE, Reason
from khai.harness.cv.handed_on import COLLECTED
from khai.harness.cv.kit import HYPERPARAMETERS, CvKit
from khai.harness.cv.plan import gear as general
from khai.harness.cv.plan.changes import Difference, counts, epochs
from khai.harness.cv.plan.gear import (
    TEST_SET_STEPS,
    Offer,
    Standing,
    Stop,
    has_test_set,
)
from khai.harness.cv.plan.models import GearModel
from khai.harness.cv.plan.spec import EXTRA_GEARS, PlannedWork, kind_of
from khai.harness.cv.plan.texts import reaches, score_text
from khai.harness.cv.plan.values import TRAINING_STEPS, GearValues
from khai.harness.cv.registries.bindings import HostBinding
from khai.harness.cv.report.record import trials
from khai.harness.cv.report.tables import (
    METRIC_LABELS,
    change_text,
    fmt,
    kept_text,
    note_lines,
    score_names,
    settings_text,
)
from khai.harness.cv.schema import by_path
from khai.harness.cv.targets import ACCURACY
from khai.harness.workflow.compile import Approved
from khai.harness.workflow.plans.domain import PlanFacts
from khai.harness.workflow.store import FAILED_ROUND, RunRecord, WorkflowStore
from khai.harness.workflow.words import how_many, listed

SPACE = "space"
TRIALS = "trials"  # the plan value that limits the loop of the gear
# The skills whose steps its workflow file may use
SKILLS = frozenset(
    {
        "data-gear/data",
        "data-gear/train",
        "data-gear/evaluate",
        "data-gear/keep-best",
        "hpo-gear/propose",
    }
)
_FILLED_IN = (TRIALS, "method", "seed", "default_first")  # when the request leaves it out
_SPACE_LIMITS = ("grid_points", "sample_attempts")  # what the site says about every search space


class Questions(Document):
    """The search for better training settings (HPO). Each trial trains the start model on the same data, with
    other settings, and the best model of all trials is kept. What is left out is filled in from the site's
    defaults (``planner.gears.hpo``)."""

    trials: int | None = Field(None, ge=1, le=MAX_TRIALS)
    method: HpoMethod | None = None  # how the settings of a trial are chosen
    seed: Count | None = None  # the same seed always gives the same trials
    default_first: bool | None = None  # the first trial has the settings of the plan, unchanged
    # changes of the model's own search space: which settings are searched, and between which values
    space: HyperparameterSpace | None = None
    gpus_per_trial: GpuCount | None = None  # left out: as many as the plan's other steps get
    epochs: Positive | None = None  # left out: as many as in the Data Gear, unless the search has them


class Gear(general.Gear):
    """The search. One trial is one round of it."""

    round_name = "trial"
    order = 10
    questions = Questions
    stop_names = {Reason.MAX_ROUNDS.value: "max_trials"}
    stops = {
        "max_trials": Stop(
            why="every trial has run",
            rule="stop when every trial of the search for better training settings has run",
            next_step="allow more trials in the search for better training settings",
        ),
        "no_settings_left": Stop(
            why="the search has no other settings to try",
            rule="stop when the search has no other training settings to try",
            next_step="let the search try other training settings too",
            needs="other settings for the search to try (gears.hpo.space)",
        ),
    }

    # ---- a request -----------------------------------------------------------------------------------------
    def complete(
        self, task: dict[str, Any], work: PlannedWork, host: HostBinding, as_shown: bool
    ) -> tuple[list[str], list[str]]:
        """Fill in the trials, the method, the seed and the first trial from the site's defaults."""
        search = (task.get(EXTRA_GEARS) or {}).get(self.name)
        if search is None:
            return [], []
        place, defaults = f"{EXTRA_GEARS}.{self.name}", self._defaults()
        missing = {name: defaults[name] for name in _FILLED_IN if name not in search}
        search.update(missing)
        filled = [f"{place}.{name} = {value} (planner.{place})" for name, value in missing.items()]
        return filled, [f"{self._place}{text}" for text in self._problems(work, host)]

    def _problems(self, work: PlannedWork, host: HostBinding) -> Iterator[str]:
        """Why the plan cannot search for better training settings, or not in this way."""
        if not work.trains:
            yield ": only a plan that trains a model can search for better training settings"
            return
        if not work.scores_model:
            yield ": a search keeps the model with the best score, but this request wants no score of a model"
            return
        search, gpus = self.asked(work), work.constraints["budget"].get("gpu_count")
        wanted, each = search.get("epochs"), search.get("gpus_per_trial")
        if wanted is not None and not host.binding.spec.manifest.get("supports_epochs"):
            yield f"/epochs: {host.id} does not take a number of epochs"
        if gpus is not None and each is not None and each > gpus:
            yield f"/gpus_per_trial: is {each}, but a step of this plan gets {gpus} (gpu_count)"
        try:
            space = self._space(work, host, _own_settings(work))
        except ValueError as error:
            yield f"/{SPACE}: {error}"
            return
        searched = searched_epochs(space)
        if wanted is not None and searched is not None:
            yield f"/epochs: the search tries out {searched} itself. Leave one of the two out"

    def shown(self, work: PlannedWork, host: HostBinding) -> dict[str, Any]:
        """The search with every setting. ``epochs``: of each trial; None: as many as the model says itself,
        or as the search tries out."""
        search, space = self.asked(work), self._space(work, host, _own_settings(work))
        return {
            **{name: search[name] for name in _FILLED_IN},
            "epochs": search.get("epochs") or (None if searched_epochs(space) else work.epochs),
            "gpus_per_trial": search.get("gpus_per_trial") or work.gpus,
            SPACE: space,
        }

    def warnings(self, work: PlannedWork) -> Iterator[dict[str, Any]]:
        """A grid that has more points than there are trials."""
        search = work.extra_gears[self.name]
        if search["method"] != HpoMethod.GRID.value:
            return
        points = grid_size(search[SPACE], search[SPACE]["grid_points"])
        tried = search[TRIALS] - search["default_first"]
        if points > tried:
            yield {
                "code": "grid_not_complete",
                "message": f"The grid of the search has {points:,} combinations, but its {search[TRIALS]}"
                f" trials can try only the first {tried}. More trials, fewer settings, or a random search"
                " would cover it better.",
                "details": {"combinations": points, "tried": tried},
            }

    def limits_text(self, settings: Mapping[str, Any], constraints: Mapping[str, Any]) -> str:
        """What the search may do."""
        each = "one training"
        if settings["epochs"]:
            each += f" of {how_many(settings['epochs'], 'epoch')}"
        if settings["gpus_per_trial"] != constraints["budget"]["gpu_count"]:
            each += f" on {how_many(settings['gpus_per_trial'], 'GPU')}"
        names = listed(sorted(settings[SPACE]["params"]))
        return (
            "Unless the target is met by then, it may go on with a search for better training settings (HPO)"
            f" of at most {how_many(settings[TRIALS], 'trial')}. A trial is {each} with other values of"
            f" {names}."
        )

    def model_text(self, settings: Mapping[str, Any]) -> str:
        """Which settings of the model a search can try out."""
        return f"a search can try out {', '.join(settings[SPACE]['params'])}"

    def differences(
        self, before: Mapping[str, Any] | None, after: Mapping[str, Any] | None
    ) -> Iterator[Difference]:
        """A plan that does without the search, or with fewer trials, only gets smaller."""
        if after is None:
            if before is not None:
                yield False, "there is no search for better training settings any more"
            return
        if before is None:
            trials = after[TRIALS]
            yield True, f"the plan may go on with a search for better training settings, of {trials} trials"
            return
        numbers = {
            "trials of the search": (before[TRIALS], after[TRIALS]),
            "GPUs for each trial": (before["gpus_per_trial"], after["gpus_per_trial"]),
        }
        yield from counts(numbers)
        yield from epochs("trial", before["epochs"], after["epochs"])
        for name in ("method", "seed", "default_first"):
            if before[name] != after[name]:
                yield True, f"gears.hpo.{name} changes from {before[name]} to {after[name]}"
        yield from _other_space(before[SPACE], after[SPACE])

    # ---- the plan runs -------------------------------------------------------------------------------------
    def offers(self, now: Standing) -> Iterator[Offer]:
        """For the best model that a Data Gear has given, once, as long as a better one could help. Without a
        Data Gear before it there are no rows to train on, and no score to beat."""
        best, work = now.best, now.work
        if self.name not in work.extra_gears or now.better is None or best is None or best.evaluation is None:
            return
        source = best.run
        if now.is_done(self.name) or kind_of(source.gear) != self.own.goes_on_from:
            return
        if work.is_loop and not (source.delivered or {}).get(COLLECTED):
            return  # no round has got any data, so there is nothing to train on
        model = self.site.models.of(work, now.facts, source.gear)
        if self.space(work, self.site.context.host(model)) is None:
            return
        yield Offer(
            self.next_name(now),
            model,
            source.gear,
            f"{now.better}, and with other training settings the best model of {source.gear} may get better",
        )

    def file(self, work: PlannedWork, facts: PlanFacts, offer: Offer) -> dict[str, Any]:
        """The loop of trials on the rows of the Data Gear, or on the training set of the user."""
        return {
            "start_from": READY_FILE if work.is_loop else "workflows/training-set.yaml",
            "leave_out": () if has_test_set(work, facts) else TEST_SET_STEPS,
            "change": self.read_instead(offer.after),
        }

    def approved(
        self, values: GearValues, gear: str, model: GearModel, after: str | None
    ) -> tuple[Approved, CvKit]:
        """Its own values are ``trials`` and ``search``, which has the settings to try out."""
        work, wanted, binding = values.work, values.work.extra_gears[self.name], values.binding(model)
        agreed, settings = _agreed(values.facts.plan.settings)
        space = self._still_open(self.space(work, model.host), agreed, work)
        searched = searched_epochs(space)
        own = {
            TRIALS: wanted[TRIALS],
            "search": {**{name: wanted[name] for name in ("method", "seed", "default_first")}, SPACE: space},
            "epochs": None if searched else wanted["epochs"] or work.epochs,
            "patience": None,  # a trial that brings nothing says nothing about the next one
        }
        approved = values.approved(
            gear,
            model,
            binding,
            own,
            gears=values.reads(after),
            skills=SKILLS,
            gpus=wanted["gpus_per_trial"],
            rounds=TRIALS,
            settings=settings,
        )
        # a search over the number of epochs begins with the one of the plan
        first = {searched: work.epochs} if searched and work.epochs else {}
        training = {card: {**first, **agreed.get(card, {})} for card in TRAINING_STEPS}
        return approved, CvKit(self.site.context.defaults, binding, {}, training=training)

    def reads(self, work: PlannedWork) -> frozenset[str]:
        """The rows that the DEFT loop has collected."""
        return frozenset({COLLECTED} if work.is_loop else ())

    def space(self, work: PlannedWork, host: HostBinding) -> dict[str, Any] | None:
        """The settings that the plan's search tries out on a model. For the model that the plan started with
        they are the ones that the user has seen. A later model has settings of its own; None when the request
        names one that it does not have."""
        if host.id == work.gears["model"]["model_id"]:
            return dict(work.extra_gears[self.name][SPACE])
        try:
            return self._space(work, host, ())  # the request's own settings are for its first model alone
        except ValueError:
            return None

    def owns(self, card: str) -> bool:
        """The step that proposes the settings of a trial."""
        return card.startswith("hpo-gear/")

    def needs(self, run: RunRecord, old: PlannedWork, new: PlannedWork, store: WorkflowStore) -> list[str]:
        """More trials, when the search is the same."""
        was, now = (
            {name: value for name, value in work.extra_gears[self.name].items() if name != TRIALS}
            for work in (old, new)
        )
        if was != now:
            return []
        return self.needs_more(run, new, new.extra_gears[self.name][TRIALS], store)

    # ---- what the user hears -------------------------------------------------------------------------------
    def round_text(self, work: PlannedWork, state: str, made: Mapping[str, Any]) -> str:
        """What a trial has brought; empty for one that was stopped before it had a score."""
        settings = settings_text(made["action"]["settings"])
        name = f"trial {made['iteration']} of {work.extra_gears[self.name][TRIALS]} ({settings})"
        if state == FAILED_ROUND:
            return f"{name} has failed, and the search goes on: {made['effect']['failed']}"
        scored = reaches(work, made["effect"])
        return f"{name} {scored}" if scored else ""

    def ended_text(
        self, work: PlannedWork, model: str, why: str, judged: Mapping[str, Mapping[str, Any]], better: bool
    ) -> str:
        """What the search has brought."""
        goal = judged[ACCURACY]
        if goal["value"] is None or better:
            return super().ended_text(work, model, why, judged, better)
        return (
            f"{self.work_text(model)} has ended, because {why}: no trial was better than the model before it,"
            f" which reaches {score_text(goal)}"
        )

    def work_text(self, model: str) -> str:
        """What the gear is."""
        return "the search for better training settings"

    # ---- the report ----------------------------------------------------------------------------------------
    def aim(self, made: Mapping[str, Any]) -> dict[str, Any]:
        """The settings that the trial trained with."""
        settings = settings_text(made["action"]["settings"])
        return {"aimed_at": "better training settings", "how": f"trained with {settings}"}

    def section(self, record: Mapping[str, Any], rounds: Mapping[str, Mapping[str, Any]]) -> list[str]:
        """The table of the trials."""
        if not rounds:
            return []
        metric = record["header"]["headline"]["metric"]
        names = [name for name in score_names(trials(record), metric) if name != metric]
        lines = [
            "",
            "## Trials",
            "",
            "The search for better training settings. Each trial has trained the start model once more, on"
            " the same rows as the best model before the search. A setting that is not named here is the one"
            " of the plan.",
            "",
            f"| Trial | Training settings | Tuning {metric}, best before → this trial | "
            + "".join(f"{METRIC_LABELS.get(name, name)} | " for name in names)
            + "GPU-hours | Kept |",
            "|---" * (5 + len(names)) + "|",
        ]
        for key, one in rounds.items():
            before, after = one["tuning"]
            others = "".join(f"{fmt(one['scores'].get(name))} | " for name in names)
            lines.append(
                f"| {key} | {settings_text(one['settings'])} "
                f"| {fmt(before)} → {fmt(after)}{change_text(one['change'])} | {others}"
                f"{fmt(one['gpu_hours'])} | {kept_text(one)} |"
            )
        return lines + note_lines(rounds)

    def suggestion(self, work: PlannedWork, runs: Sequence[RunRecord]) -> str:
        """A search, when there is a model to compare its trials with and data to train them on."""
        if not work.scores_model:
            return ""
        if work.is_loop and not any((run.delivered or {}).get(COLLECTED) for run in runs):
            return ""
        return "let KHAI search for better training settings (HPO)"

    # ---- helpers -------------------------------------------------------------------------------------------
    def _defaults(self) -> Mapping[str, Any]:
        return self.site.context.defaults["planner"][EXTRA_GEARS][self.name]

    def _space(self, work: PlannedWork, host: HostBinding, fixed: Collection[str]) -> dict[str, Any]:
        """``fixed``: the settings that the user has given a value. ``ValueError`` when nothing can be
        searched on this model as the request wants it."""
        search = self.asked(work)
        schema = host.binding.spec.manifest.get("config_schema") or {}
        if search.get("epochs"):
            fixed = [*fixed, *filter(is_epochs, searchable(schema))]
        defaults = self._defaults()
        limits = {name: defaults[name] for name in _SPACE_LIMITS}
        return {**limits, **search_space(schema, search.get(SPACE), fixed)}

    def _still_open(
        self, space: Mapping[str, Any], agreed: Mapping[str, Any], work: PlannedWork
    ) -> dict[str, Any]:
        """``space`` without the settings that the user has given a value since: it stays as it is, unless the
        request itself names the setting for the search."""
        named = (self.asked(work).get(SPACE) or {}).get("params") or {}
        given = {name for settings in agreed.values() for name in settings} - set(named)
        left = {name: one for name, one in space["params"].items() if name not in given}
        return {**space, "params": left or space["params"]}


def _own_settings(work: PlannedWork) -> list[str]:
    """The settings of the model that the user has given a value, by dotted name."""
    config = work.task["model"].get("config")
    return [name for name, _ in by_path(config)] if config else []


def _agreed(settings: Mapping[str, Mapping[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    """What the user has agreed to since the approval: the settings of the trainings, by step card, and all
    others. In a search the first are not all that a training gets, so they go into the model's settings."""
    training = {card: one[HYPERPARAMETERS] for card, one in settings.items() if one.get(HYPERPARAMETERS)}
    others = {
        card: {name: value for name, value in one.items() if name != HYPERPARAMETERS}
        for card, one in settings.items()
    }
    return training, {card: one for card, one in others.items() if one}


def _other_space(before: Mapping[str, Any], after: Mapping[str, Any]) -> Iterator[Difference]:
    """What the search tries out in another way."""
    old, new = before["params"], after["params"]
    changed = [
        *(f"also {name}" for name in sorted(new.keys() - old.keys())),
        *(f"{name} no more" for name in sorted(old.keys() - new.keys())),
        *(
            f"{name} between other values"
            for name in sorted(old.keys() & new.keys())
            if old[name] != new[name]
        ),
    ]
    if changed:
        yield True, f"the search tries out other settings: {', '.join(changed)}"
    for name in sorted((before.keys() | after.keys()) - {"params"}):
        if before.get(name) != after.get(name):
            yield True, f"gears.hpo.space.{name} changes from {before.get(name)} to {after.get(name)}"


__all__ = ["Gear", "Questions", "SKILLS", "SPACE", "TRIALS"]
