# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Steps of the site's own skills in a plan: the block ``extra_steps`` of a request, completed and checked.

A site can add skills to those of KHAI (``khai.harness.cv.site_skills``). No agent puts one of their steps
into a plan by itself, because the user has to know what the plan does. So the request names each step, says
what it is for, and may give its settings:

    extra_steps:
      - {uses: label-check, purpose: Check the captions of the mined rows, settings: {min_score: 0.3}}

KHAI fills in the settings that are left out, and checks that the step can run on this site and has its place
in this work. The user then sees everything about it in the limits of the plan. Once they are approved, the
workflow file of every Data Gear has to use the step, with exactly these settings
(``khai.harness.workflow.compile.ApprovedStep``).
"""

from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from typing import Any

from khai.core.cv.vocab import Role
from khai.core.workflow.cards import (
    FOLDER_FORMAT,
    GPUS_OF_PLAN,
    StepCard,
    plan_values_of_command,
    value_kind,
)
from khai.core.workflow.names import StepType
from khai.core.workflow.references import Reference, has_reference, references
from khai.core.workflow.values import value_problem
from khai.harness.cv.formats import CHECKPOINT, Format, formats
from khai.harness.cv.plan.spec import EXTRA_STEPS, NO_PLAIN_VALUES, PLAN_VALUES, ROUNDS, PlannedWork
from khai.harness.cv.roles import DATA
from khai.harness.workflow.compile import ApprovedStep, Offer, called, site_problems
from khai.harness.workflow.workers import no_worker

FROM_PLAN = frozenset({CHECKPOINT, FOLDER_FORMAT})  # inputs that the plan itself can give a step
TEST_SET = ((DATA,), (DATA, Role.BENCHMARK.value))  # what of the plan holds its folder
_ON_CARD = ("type", "enum", "min", "max", "default", "description")  # what an agent hears of a setting


class ExtraSteps:
    """The steps of the site's own skills, for its requests. ``own``: the names of these skills. ``offer``:
    what the site has for a workflow file now; None: a site without a skill of its own. ``in_pipelines``: the
    step cards that the pipelines of the site use."""

    def __init__(
        self,
        own: Collection[str] = (),
        offer: Callable[[], Offer] | None = None,
        in_pipelines: Collection[str] = (),
    ) -> None:
        self._own, self._offer = frozenset(own) if offer else frozenset(), offer
        self._in_pipelines = frozenset(in_pipelines)

    def catalog(self) -> list[dict[str, Any]]:
        """The steps that a request can name, each with its settings, what it runs and, when it cannot run on
        this site now, ``why_not``. A step of a pipeline that cannot run in a DEFT loop is left out: it is
        there for its pipeline, so nothing is wrong with it."""
        offer = self._offer() if self._own else None
        rows = [_row(card, offer) for card in self._cards(offer).values()]
        return [row for row in rows if "why_not" not in row or row["uses"] not in self._in_pipelines]

    # ---- a request -----------------------------------------------------------------------------------------
    def complete(self, task: Mapping[str, Any]) -> tuple[list[str], list[str]]:
        """Fill in the settings that the request leaves out, and check each step by itself. Gives a line for
        each value filled in, and every problem."""
        asked = task.get(EXTRA_STEPS)
        if not asked:
            return [], []
        offer, filled, found = self._offer() if self._own else None, [], []
        cards = self._cards(offer)
        for one in asked:
            uses, card = one["uses"], cards.get(one["uses"])
            if card is None:
                found.append(f"{EXTRA_STEPS}/{uses}: {_unknown(cards)}")
                continue
            found += [f"{EXTRA_STEPS}/{uses}: {text}" for text in _site_problems(card, offer)]
            given = dict(one.get("settings") or {})
            missing = {name: value for name, value in _defaults(card).items() if name not in given}
            filled += [
                f"{EXTRA_STEPS}.{uses}.{name} = {value} (its step card)" for name, value in missing.items()
            ]
            found += [f"{EXTRA_STEPS}/{uses}/{text}" for text in _setting_problems(card, given)]
            one.pop("settings", None)
            if settings := {**given, **missing}:
                one["settings"] = settings
        return filled, found

    def problems(self, work: PlannedWork, skills: Collection[str]) -> Iterator[str]:
        """Why this work has no place for one of its steps. ``skills``: those whose steps its file may use
        besides."""
        asked = [one["uses"] for one in work.task.get(EXTRA_STEPS) or ()]
        offer = self._offer() if asked else None
        for uses in asked:
            card = offer.cards[uses]
            others = {
                name: one
                for name, one in offer.cards.items()
                if name != uses and (one.skill in skills or name in asked)
            }
            found = [*_place_problems(card, others), *_plan_problems(card, work)]
            found = found or list(_worker_problems(card, work, offer))
            yield from (f"{EXTRA_STEPS}/{uses}: {text}" for text in found)

    def shown(self, work: PlannedWork) -> dict[str, dict[str, Any]]:
        """Everything about the steps of a checked request that the user should know, by step card
        (``PlannedWork.extra_steps``). A setting that takes a value of the plan is shown as ``${plan.…}``."""
        asked = work.task.get(EXTRA_STEPS) or ()
        offer, found = self._offer() if asked else None, {}
        for one in asked:
            card = offer.cards[one["uses"]]
            found[card.uses] = {
                "purpose": one["purpose"],
                "settings": {**_from_plan(card), **(one.get("settings") or {})},
                **what_runs(card),
                "gpus": _gpus(card, work.gpus),
            }
        return found

    # ---- helpers -------------------------------------------------------------------------------------------
    def _cards(self, offer: Offer | None) -> dict[str, StepCard]:
        cards = offer.cards if offer else {}
        return {uses: card for uses, card in cards.items() if card.skill in self._own}


# ---- an approved plan --------------------------------------------------------------------------------------
def approved_steps(work: PlannedWork) -> dict[str, ApprovedStep]:
    """The steps that the file of each Data Gear has to use, as the user has approved them."""
    return {
        uses: ApprovedStep(
            one["purpose"], StepType(one["type"]), one["gpus"], frozenset(one.get("servers") or ())
        )
        for uses, one in work.extra_steps.items()
    }


def approved_settings(work: PlannedWork) -> dict[str, dict[str, Any]]:
    """Their settings, without those that take a value of the plan."""
    found = {uses: _plain(one["settings"]) for uses, one in work.extra_steps.items()}
    return {uses: settings for uses, settings in found.items() if settings}


def to_add(work: PlannedWork) -> tuple[str, ...]:
    """What the supervisor has to add to a ready file, one sentence for each step (``GearChoice.change``)."""
    return tuple(
        f"Add a step that uses {uses}: {' '.join(one['purpose'].split()).rstrip('.')}."
        " Its skill says where it goes"
        for uses, one in work.extra_steps.items()
    )


def servers_of(work: PlannedWork) -> list[str]:
    """The servers that these steps call, by the names of their cards."""
    return sorted({name for one in work.extra_steps.values() for name in one.get("servers") or ()})


# ---- one step card -----------------------------------------------------------------------------------------
def what_runs(card: StepCard) -> dict[str, Any]:
    """What a step runs, and which servers its program calls."""
    needs, image = card.body["requirements"], card.body["task"].get("image")
    return {
        "type": card.type.value,
        **({"image": image} if image else {}),
        **({"gpu_type": needs["gpu_type"]} if needs.get("gpu_type") else {}),
        **({"servers": sorted(called(needs))} if called(needs) else {}),
    }


def _row(card: StepCard, offer: Offer) -> dict[str, Any]:
    why_not = _site_problems(card, offer)
    settings = {}
    for name, rule in _open(card).items():
        settings[name] = {key: rule[key] for key in _ON_CARD if key in rule}
        if _needs_value(rule):
            settings[name]["needs_value"] = True
    return {
        "uses": card.uses,
        "description": card.description,
        "settings": settings,
        **what_runs(card),
        "gpus": card.body["requirements"]["gpu"],
        **({"why_not": why_not} if why_not else {}),
    }


def _open(card: StepCard) -> dict[str, Mapping[str, Any]]:
    """The settings that a user can give."""
    return {name: rule for name, rule in card.params.items() if not rule.get("added_by")}


def _needs_value(rule: Mapping[str, Any]) -> bool:
    return rule["required"] and rule.get("default") is None


def _defaults(card: StepCard) -> dict[str, Any]:
    return _plain({name: rule.get("default") for name, rule in _open(card).items()})


def _from_plan(card: StepCard) -> dict[str, Any]:
    """The settings that take a value of the plan, as the card writes it."""
    defaults = {name: rule.get("default") for name, rule in _open(card).items()}
    return {name: value for name, value in defaults.items() if has_reference(value)}


def _plain(settings: Mapping[str, Any]) -> dict[str, Any]:
    return {name: value for name, value in settings.items() if value is not None and not has_reference(value)}


def _gpus(card: StepCard, of_plan: int) -> int:
    wanted = card.body["requirements"]["gpu"]
    return of_plan if wanted == GPUS_OF_PLAN else wanted


def _site_problems(card: StepCard, offer: Offer) -> list[str]:
    """Why no plan of this site can have the step."""
    problems = site_problems(card, card.body["task"], card.body["requirements"], offer)
    return [*problems, *never_added(card)]


def never_added(card: StepCard) -> Iterator[str]:
    """What the step needs of KHAI itself (``added_by: khai``), which only KHAI's own steps get."""
    for what, rules in (("input", card.inputs), ("setting", card.params)):
        for name, rule in rules.items():
            if rule.get("added_by") and rule.get("required", True):
                text = f"its {what} {name} is for KHAI to add"
                yield f"{text}, but KHAI adds nothing to a step of the site"


def _unknown(cards: Collection[str]) -> str:
    if not cards:
        return "this site has no steps of its own. An admin adds them as skills in khai/skills"
    return f"this site has no such step of its own. It has {', '.join(sorted(cards))}"


def _setting_problems(card: StepCard, given: Mapping[str, Any]) -> Iterator[str]:
    """What is wrong with the settings of a request. An empty one counts as not given."""
    rules = _open(card)
    for name, value in given.items():
        if name not in rules:
            known = f"It has {', '.join(rules)}" if rules else "It has none"
            yield f"{name}: the step has no such setting. {known}"
        elif value is None:
            yield f"{name}: is empty. Give it a value, or leave the setting out"
        elif isinstance(value, str) and "${" in value:
            yield f"{name}: must be a plain value, not {value}"
        elif problem := value_problem(value, rules[name]):
            yield f"{name}: {problem}"
    for name, rule in rules.items():
        if name not in given and _needs_value(rule):
            what = f" ({rule['description'].rstrip('.')})" if rule.get("description") else ""
            yield f"{name}: needs a value{what}, because the step card has no default for it"


# ---- its place in the work ---------------------------------------------------------------------------------
def _place_problems(card: StepCard, others: Mapping[str, StepCard]) -> Iterator[str]:
    """What the step reads, or comes after, that no other step of the work can give."""
    given = kinds_of(others.values()) | FROM_PLAN
    for name, rule in card.inputs.items():
        if rule["required"] is True and "format" in rule and rule["format"] not in given:
            yield f"its input {name} takes {rule['format']}, but no other step of this work gives that"
    for uses in card.body["after"]:
        if uses not in others:
            yield f"it comes after a step that uses {uses}, but this work has no such step"


def kinds_of(cards: Iterable[StepCard]) -> set[str]:
    """The formats that the outputs of these steps have, or that a file can read inside them."""
    found: set[str] = set()
    left = [value_kind(rule) for card in cards for rule in card.outputs.values()]
    while left:
        kind = left.pop()
        if kind not in found:
            found.add(kind)
            left += [one for one in formats().get(kind, Format()).fields.values() if one]
    return found


def _plan_problems(card: StepCard, work: PlannedWork) -> Iterator[str]:
    """What the card reads of the plan that a Data Gear does not have, or that no such step may read."""
    unreadable = no_plain_values(card)
    for one in dict.fromkeys(references(card.body)):
        if one.source != "plan":
            continue
        if one.path in TEST_SET and Role.BENCHMARK.value in work.data:
            yield f"it reads the test set ({one}), which only the score at the end may do"
        elif not _is_there(one, work):
            yield f"it needs {one}, but the plan has no such value for it"
        elif one in unreadable:
            yield unreadable[one]


def no_plain_values(card: StepCard) -> dict[Reference, str]:
    """What the card's command reads of the plan though it is no text and no number, each with the reason why
    it cannot. The compile step says the same for every value (``khai.harness.workflow.compile``)."""
    return {
        one: f"its command reads {one}, which is no text and no number. It has to be an input of the step"
        for one in plan_values_of_command(card)
        if one.path[0] in NO_PLAIN_VALUES and (len(one.path) == 1 or one.path[0] == DATA)
    }


def _is_there(one: Reference, work: PlannedWork) -> bool:
    """Whether a Data Gear of this work has the value of the plan that ``one`` names."""
    name, *rest = one.path
    if name == DATA and rest:
        return rest[0] in work.data
    return name in PLAN_VALUES and (name != ROUNDS or work.is_loop)


def _worker_problems(card: StepCard, work: PlannedWork, offer: Offer) -> Iterator[str]:
    """Why no connected worker can run the step, or not with the GPUs that the user allows."""
    needs, count = card.body["requirements"], _gpus(card, work.gpus)
    if work.gpu_limit is not None and count > work.gpu_limit:
        yield f"it takes {count} GPUs, but the plan may use only {work.gpu_limit} (gpu_count)"
        return
    kind = needs.get("gpu_type") or (work.task.get("gpu_type") if count else None)
    wanted = {"gpu": count, "gpu_type": kind, "sandbox": needs.get("sandbox")}
    if missing := no_worker(wanted, offer.workers, offer.outdated):
        yield f"it needs {missing}"


__all__ = [
    "ExtraSteps",
    "FROM_PLAN",
    "TEST_SET",
    "approved_settings",
    "approved_steps",
    "kinds_of",
    "never_added",
    "no_plain_values",
    "servers_of",
    "to_add",
    "what_runs",
]
