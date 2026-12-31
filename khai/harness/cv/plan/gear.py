# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What KHAI has to know about a gear of a CV plan, and where it learns it.

A gear is one workflow of a plan. Its master skill has the workflow file, and in ``SKILL.md`` it says to KHAI
which gear it is:

    gear: hpo          # its name in a plan and in a request
    code: gear.py      # a file beside SKILL.md with a class Gear

The class says what no workflow file can say: what the user is asked, when the gear is offered, what its
workflow file may use, and what the chat and the report tell of it. It extends the class ``Gear`` here, whose
methods are the general rules, so it only has the ones that are different for its gear. KHAI's own gears are
made in the same way: ``gear.py`` in ``skills/data-gear``, ``skills/hpo-gear`` and ``skills/model-gear``.

What protects the user is no part of such a class. KHAI itself makes sure that a plan only runs gears that the
user has approved (``khai.harness.cv.plan.offers``), keeps to the budget and the time, judges the targets by
the measured scores, and keeps the test set closed.

A skill without ``code:`` is a gear too. It has the general rules: it is offered as soon as there is what its
workflow file reads, once for each best model. What the user is asked, which step cards its file may use and
what it reads all come from its workflow file and from the step cards (``khai.harness.cv.plan.gear_work``).
KHAI checks the answers against these rules.

**No code here says which gear comes first, or whether a gear is worth its GPU-hours.** A gear only says
whether it has something to work with. The plan supervisor chooses, and the skill ``next-gear`` tells it how.

``GearSkills`` loads the classes. ``Gears`` has one object of each for a site as it is now.
"""

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.cv.schema.common import Document
from khai.core.cv.vocab import Role
from khai.core.errors import ValidationError
from khai.core.workflow.cards import FOLDER_FORMAT
from khai.core.workflow.masters import INVALID_MASTER, MasterSkill
from khai.core.workflow.names import READY_FILE, Reason
from khai.harness.cv.context import CvContext
from khai.harness.cv.handed_on import BEST
from khai.harness.cv.kit import CvKit
from khai.harness.cv.pipelines.answers import Answers, as_stored, read_answers
from khai.harness.cv.plan.changes import Difference
from khai.harness.cv.plan.gear_work import GearWork, flat, gear_work, nested
from khai.harness.cv.plan.models import GearModel, PlanModels
from khai.harness.cv.plan.results import GearResult, gear_result, missed
from khai.harness.cv.plan.spec import EXTRA_GEARS, PlannedWork, kind_of
from khai.harness.cv.plan.texts import model_text, reaches, score_text
from khai.harness.cv.plan.values import GearValues, given_data
from khai.harness.cv.registries.bindings import HostBinding
from khai.harness.cv.report.tables import rounds_section, settings_text
from khai.harness.cv.roles import DATA
from khai.harness.cv.site_files import local_path
from khai.harness.cv.targets import ACCURACY
from khai.harness.workflow.compile import Approved
from khai.harness.workflow.plans.domain import PlanFacts
from khai.harness.workflow.skill_code import SkillCode
from khai.harness.workflow.store import (
    FAILED_ROUND,
    OPEN,
    STOPPED_ROUND,
    RoundRecord,
    RunRecord,
    WorkflowStore,
)
from khai.harness.workflow.words import how_many

CLASS = "Gear"  # the name of the class in the file that ``code:`` names
FILES = "gear_files"  # in ``Plan.prepared``: the user's files for each gear, by question
FINAL_STAGE = Role.BENCHMARK.value  # the report names the scoring of the test set so
TEST_SET_STEPS = ("benchmark", "best-on-benchmark", "start-on-benchmark")  # in a ready file that trains


@dataclass(frozen=True)
class Offer:
    """A gear that may run next. ``model``: the id of the model that it works on. ``after``: the gear whose
    best model it goes on from; None for a gear that begins with a start model. ``why``: in words."""

    gear: str
    model: str
    after: str | None
    why: str


@dataclass(frozen=True)
class Stop:
    """A reason for which the rounds of a gear end, as its workflow file or its rules name it. ``why``: the
    end of "it has ended, because …". ``rule``: how the report explains it. ``next_step``: what the user can
    do then. ``needs``: what a new plan has to say to get further; empty: more of the same."""

    why: str
    rule: str
    next_step: str = ""
    needs: str = ""


@dataclass(frozen=True)
class GearSite:
    """What a gear can ask about the site. ``models``: which model a plan uses, and how. ``workers``: the
    workers that are connected now; None: nobody can say it. ``mined_rows``: between which numbers an agent
    may limit the rows that a round mines; None: it cannot run here now."""

    context: CvContext
    models: PlanModels
    workers: Callable[[], Sequence[WorkerRegistration]] | None = None
    mined_rows: Callable[[], Mapping[str, int] | None] = lambda: None


@dataclass(frozen=True)
class Standing:
    """How a plan stands when KHAI asks its gears which of them may run next. ``best``: the best result of all
    gears so far. ``better``: why a better model could help, in words; None when it could not."""

    work: PlannedWork
    facts: PlanFacts
    best: GearResult | None
    better: str | None

    def ran(self, kind: str) -> list[RunRecord]:
        """The gears of this kind that have run."""
        return [run for run in self.facts.runs if kind_of(run.gear) == kind]

    def is_done(self, kind: str) -> bool:
        """Whether a gear of this kind has worked on the best model already, or has made it. The same work
        once more would bring the same."""
        since = self.best.run.number if self.best is not None else 0
        return any(run.number >= since for run in self.ran(kind))


class Gear:
    """One gear, on a site as it is now. The methods here are the general rules: the gear works on the best
    model so far, once, with the questions of its skill. ``skill``: its master skill. ``gears``: all gears of
    the site. ``own``: what its files say of its work, for a gear without ``questions`` in its class."""

    # Whether it does the work that a request describes in its block ``workflow``. One gear of a site does. A
    # request names every other gear in its block ``gears``
    takes_workflow: ClassVar[bool] = False
    round_name: ClassVar[str] = "round"  # what the user reads for one round of it
    order: ClassVar[int] = 50  # its place in a list, the lowest first. Not the order in which gears run
    questions: ClassVar[type[Document] | None] = (
        None  # what a request can say of it; None: ``asks`` of SKILL.md
    )
    stops: ClassVar[Mapping[str, Stop]] = {}  # why its rounds can end, besides the general reasons
    stop_names: ClassVar[Mapping[str, str]] = {}  # other names for general reasons, such as ``max_rounds``
    measures: ClassVar[Sequence[str]] = ()  # metrics that only a plan with this gear can measure

    def __init__(
        self, skill: MasterSkill, site: GearSite, gears: "Gears", own: GearWork | None = None
    ) -> None:
        self.skill, self.site, self.gears, self.own = skill, site, gears, own or GearWork()

    @property
    def name(self) -> str:
        """Its name in a plan; the second run of it is ``<name>-2``."""
        return self.skill.gear

    @property
    def added(self) -> str:
        """How the line begins that says that KHAI has added the gear to a request itself."""
        return f"{EXTRA_GEARS}.{self.name} = "

    @property
    def _place(self) -> str:
        """Where a request speaks of it, for a problem."""
        return f"{EXTRA_GEARS}/{self.name}"

    # ---- a request, until the user approves it -------------------------------------------------------------
    def catalog(self) -> dict[str, Any]:
        """The gear for the agents that talk about a new plan: its master skill, and what the user can say of
        it: ``settings``, a JSON schema, or ``asks``, the rule of each question."""
        found = {"gear": self.name, "skill": self.skill.name, "description": self.skill.description}
        if self.questions is not None:
            return {**found, "settings": self.questions.model_json_schema()}
        return {**found, "asks": {name: dict(rule) for name, rule in self.own.asks.items()}}

    def problems(self, work: PlannedWork) -> list[str]:
        """Why KHAI cannot run what the block ``workflow`` asks for. Only asked of the gear that
        ``takes_workflow``."""
        return []

    def skills(self, work: PlannedWork, model: GearModel) -> frozenset[str]:
        """The skills whose steps its workflow file may use."""
        return frozenset()

    def question_problems(self, given: Mapping[str, Any]) -> list[str]:
        """What is wrong with the user's answers, whatever the plan is."""
        if self.questions is None:
            return []
        return [f"{self._place}: {one}" for one in self.questions.problems(given, "settings")]

    def complete(
        self, task: dict[str, Any], work: PlannedWork, host: HostBinding, as_shown: bool
    ) -> tuple[list[str], list[str]]:
        """Fill in what the request ``task`` leaves out about this gear, and check the rest: a line for each
        value filled in, and every problem. It is also asked when the request does not name the gear, because
        it may add itself. ``host``: the model that the plan starts with. ``as_shown``: the user has approved
        the request as it is, so nothing may be added."""
        given = (task.get(EXTRA_GEARS) or {}).get(self.name)
        if given is None or self.questions is not None:
            return [], []
        answers = self._answers(given)
        task[EXTRA_GEARS] = {**task[EXTRA_GEARS], self.name: nested(answers.values)}
        return list(answers.filled), list(answers.issues)

    def shown(self, work: PlannedWork, host: HostBinding) -> dict[str, Any]:
        """Everything that the gear may do in this plan, for the user. The plan then keeps exactly this
        (``PlannedWork.extra_gears``). Only asked when the request has the gear. An answer that is a file is
        there with its SHA-256, so the gear reads exactly the one that the user has approved."""
        if self.questions is not None:
            return dict(self.asked(work))
        answers = self._answers(self.asked(work))
        return nested({**answers.values, **answers.files})

    def why_not(self, work: PlannedWork, host: HostBinding) -> list[str]:
        """Why a plan without this gear could not have it, for a gear that has ``measures``."""
        return []

    def absent(self, constraints: Mapping[str, Any], why_not: Sequence[str]) -> Mapping[str, Any]:
        """What the limits that the user sees say because the plan does not have this gear."""
        return {}

    def warnings(self, work: PlannedWork) -> Iterator[dict[str, Any]]:
        """What the user should know before they approve the gear: ``code``, ``message`` and ``details``."""
        yield from ()

    def limits_text(self, settings: Mapping[str, Any], constraints: Mapping[str, Any]) -> str:
        """What the gear may do, in one or two sentences for the user. ``settings``: what ``shown`` gave.
        ``constraints``: all limits of the plan."""
        answers = {name: _short(value) for name, value in flat(self.own.asks, settings).items()}
        answers = answers or settings
        said = f" ({settings_text(answers)})" if answers else ""
        return f"It may run the gear {self.name}{said}: {_first_sentence(self.skill.description)}"

    def absent_text(self, constraints: Mapping[str, Any]) -> str:
        """What the user should know of a plan without this gear. Empty: nothing."""
        return ""

    def refusal(self, work: PlannedWork) -> dict[str, Any] | None:
        """Why a proposal with this gear cannot be approved any more, because the site is not the same now:
        ``code``, ``message`` and ``details``."""
        return None

    def differences(
        self, before: Mapping[str, Any] | None, after: Mapping[str, Any] | None
    ) -> Iterator[Difference]:
        """What is different in a new plan, each with whether the user has to approve it. ``before``,
        ``after``: what ``shown`` gave for the two plans; None for a plan without the gear."""
        if after is None and before is not None:
            yield False, f"the plan does not run the gear {self.name} any more"
        elif before is None and after is not None:
            yield True, f"the plan may run the gear {self.name}"
        elif before is not None and after is not None:
            for name in sorted(before.keys() | after.keys()):
                was, now = before.get(name), after.get(name)
                if was != now:
                    yield True, f"{EXTRA_GEARS}.{self.name}.{name} changes from {was} to {now}"

    def model_text(self, settings: Mapping[str, Any]) -> str:
        """What the gear can do with a model, for ``khai workflow check``."""
        return f"a plan can run {self.name}"

    def asked(self, work: PlannedWork) -> Mapping[str, Any]:
        """What the request says of the gear."""
        return (work.task.get(EXTRA_GEARS) or {}).get(self.name) or {}

    # ---- the plan runs -------------------------------------------------------------------------------------
    def offers(self, now: Standing) -> Iterator[Offer]:
        """The gear, when there is something for it to do: what its file reads is there, and it has not worked
        on this model yet. KHAI asks before the first gear of the plan and after each one, and leaves out what
        the user has not approved. Whether the gear should run now, and before which other one, is no question
        here: the plan supervisor decides that."""
        if now.is_done(self.name) or (now.best is None and self.own.goes_on_from is not None):
            return
        yield self.offer(now, "the user has approved it, and it has not worked on this model yet")

    def offer(self, now: Standing, why: str) -> Offer:
        """The gear on offer, for the best model so far, or for the start model of the plan."""
        after, models = self.source(now.best), self.site.models
        model = models.first(now.work) if after is None else models.of(now.work, now.facts, after)
        return Offer(self.next_name(now), model, after, why)

    def source(self, best: GearResult | None) -> str | None:
        """The gear whose best model it goes on from (``Offer.after``). ``best``: the best result of the gears
        before it."""
        return None if best is None else best.run.gear

    def next_name(self, now: Standing) -> str:
        """Its name when it runs next: ``data``, then ``data-2``."""
        before = now.ran(self.name)
        return f"{self.name}-{len(before) + 1}" if before else self.name

    def file(self, work: PlannedWork, facts: PlanFacts, offer: Offer) -> dict[str, Any]:
        """Where the workflow file of the gear starts from: ``start_from``, the ready file in the folder of
        its skill; the steps to ``leave_out``; and what else to ``change``, each in one sentence."""
        roles = frozenset(given_data(work, facts.plan.prepared))
        return {
            "start_from": "" if self.skill.is_composed else READY_FILE,
            "leave_out": self.own.without(roles),
            "change": self.read_instead(offer.after),
        }

    def read_instead(self, after: str | None) -> tuple[str, ...]:
        """The change of its ready file, which can name only one gear to go on from, when that is the gear
        ``after`` in this plan. Empty: the file is right as it is."""
        usual = self.own.goes_on_from
        if None in (after, usual) or after == usual:
            return ()
        return (f"Read the gear {after}: write ${{gears.{after}.…}} for every ${{gears.{usual}.…}}",)

    def approved(
        self, values: GearValues, gear: str, model: GearModel, after: str | None
    ) -> tuple[Approved, CvKit]:
        """What the plan allows the workflow file of the gear, and the kit that completes the file.
        ``values`` has what every gear can use, and makes the answer. ``after``: see ``Offer``. The file may
        use the step cards of the skill and no others, with the values of the plan and the user's answers."""
        work, own, model_methods = values.work, self.own, model.methods
        binding = values.binding(model)
        answers = nested(self._stored(work, values.facts))
        methods = {module: one["name"] for module, one in model_methods.items()}
        given = {"methods": methods, "epochs": work.epochs, "patience": work.patience, **answers}
        if DATA in answers:
            given[DATA] = {**values.data, **answers[DATA]}
        approved = values.approved(
            gear,
            model,
            binding,
            given,
            kinds=own.kinds,
            gears=values.reads(after),
            skills=frozenset(card.skill for card in own.steps.values()),
            cards=frozenset(own.steps),
            gpus=work.gpus,
            rounds=own.rounds,
            settings=values.facts.plan.settings,
        )
        return approved, CvKit(self.site.context.defaults, binding, model_methods)

    def reads(self, work: PlannedWork) -> frozenset[str]:
        """What the gear reads of the one before it besides the best model, by the name under ``deliver``."""
        return self.own.reads() - {BEST}

    def files(self, work: PlannedWork) -> dict[str, dict[str, Any]]:
        """The files among the user's answers, by question, as the steps get them. KHAI takes them into its
        store before the gear runs."""
        answers = flat(self.own.asks, work.extra_gears.get(self.name) or {})
        return as_stored(self.own.asks, {name: answers[name] for name in self.own.files if name in answers})

    def methods(self, work: PlannedWork, model: GearModel) -> dict[str, Any]:
        """The methods that the gear uses, by module, for the plan's status."""
        return {}

    def keeps(self, card: str, given: Mapping[str, Any], same: Callable[..., bool]) -> Mapping[str, Any]:
        """What still holds of the settings that the user has agreed to for a step card of this gear, when a
        new plan takes the place of the plan or goes on from it. ``same("model", "methods")`` says whether
        these blocks of the two requests are the same."""
        return given if same("model", "methods") else {}

    def owns(self, card: str) -> bool:
        """Whether this step card is one that only this gear uses."""
        others = (gear for gear in self.gears if gear is not self)
        return card in self.own.steps and not any(card in gear.own.steps for gear in others)

    def needs(self, run: RunRecord, old: PlannedWork, new: PlannedWork, store: WorkflowStore) -> list[str]:
        """What the request ``new`` would have to say so that the gear gets further than ``run`` did in the
        plan ``old``. Empty: it does. The new plan takes over every step that is the same."""
        same = old.extra_gears.get(self.name) == new.extra_gears.get(self.name)
        return [f"other answers for the gear {self.name}"] if same else []

    def needs_more(self, run: RunRecord, new: PlannedWork, most: int, store: WorkflowStore) -> list[str]:
        """The same for a gear with rounds that would do the same again, only up to ``most`` times."""
        stop = self.stops.get(run.reason or "")
        if run.reason == Reason.COMPLETED.value:
            return ["other work, data or settings"]
        if stop is not None and stop.needs:
            return [stop.needs]
        ran = complete_rounds(store.rounds(run.run_id))
        needs = [] if most > ran else [f"more than {how_many(ran, self.round_name)}"]
        met = not missed(new.targets, gear_result(store, run))
        if run.reason == "target_met" and new.has_target and met:
            needs.append("a harder target")
        return needs

    # ---- what the user hears -------------------------------------------------------------------------------
    def round_text(self, work: PlannedWork, state: str, made: Mapping[str, Any]) -> str:
        """What a round has brought, as one sentence without its full stop. ``made``: its record in the
        report. Empty: nothing to say."""
        name, effect = f"{self.round_name} {made['iteration']} of the gear {self.name}", made["effect"]
        if state == FAILED_ROUND:
            return f"{name} has failed, and the plan goes on without it: {effect['failed']}"
        scored = reaches(work, effect)
        return f"{name} {scored}" if scored else ""

    def ended_text(
        self, work: PlannedWork, model: str, why: str, judged: Mapping[str, Mapping[str, Any]], better: bool
    ) -> str:
        """What the whole gear has brought. ``model``: the one that it worked on. ``why``: why it has ended.
        ``judged``: the targets with the values of its best result. ``better``: whether a round was better
        than the model before it."""
        text, goal = f"{self.work_text(model)} has ended, because {why}", judged[ACCURACY]
        if goal["value"] is None:
            return text
        return f"{text}: {self.result_text(work)} reaches {score_text(goal)}"

    def work_text(self, model: str) -> str:
        """What the gear is, at the start of a sentence."""
        return f"the gear {self.name} with the model {model}"

    def result_text(self, work: PlannedWork) -> str:
        """What the result of the gear is."""
        return model_text(work, "its")

    # ---- the report ----------------------------------------------------------------------------------------
    def aim(self, made: Mapping[str, Any]) -> dict[str, Any] | None:
        """What a round of the gear was for (``aimed_at``) and what it did (``how``). ``made``: its record.
        None: the report finds it by what the steps have done."""
        return None

    def section(self, record: Mapping[str, Any], rounds: Mapping[str, Mapping[str, Any]]) -> list[str]:
        """The part of ``report.md`` about this gear, line by line. ``record``: the whole ``report.json``.
        ``rounds``: the rounds of this gear in it (``iterations``)."""
        metric = record["header"]["headline"]["metric"]
        return rounds_section(f"Gear {self.name}", metric, rounds) if rounds else []

    def next_step(self, stop: str, rounds: Sequence[Mapping[str, Any]]) -> str:
        """What the user can do next when the gear has ended for the reason ``stop``. ``rounds``: the records
        of all rounds of the plan. Empty: nothing that KHAI knows."""
        known = self.stops.get(stop)
        return known.next_step if known else ""

    def suggestion(self, work: PlannedWork, runs: Sequence[RunRecord]) -> str:
        """What the report may suggest for a new plan, when this plan ended without the gear and its target
        was missed. Empty: nothing."""
        return ""

    # ---- the answers of a gear without questions in its class ----------------------------------------------
    def _answers(self, given: Mapping[str, Any]) -> Answers:
        """What a request answers, complete and checked in code."""
        stores = self.site.context.stores
        return read_answers(self.own.asks, given, stores, name=f"the gear {self.name}", place=self._place)

    def _stored(self, work: PlannedWork, facts: PlanFacts) -> dict[str, Any]:
        """Every question with its answer: a file as KHAI has stored it, a folder as its path, and None for a
        question that is open."""
        answers = flat(self.own.asks, work.extra_gears.get(self.name) or {})
        stored = (facts.plan.prepared.get(FILES) or {}).get(self.name) or self.files(work)
        folders = {name: str(local_path(one)) for name, one in answers.items() if self._is_folder(name)}
        return {**dict.fromkeys(self.own.asks), **answers, **folders, **stored}

    def _is_folder(self, name: str) -> bool:
        return self.own.asks[name].get("format") == FOLDER_FORMAT


def has_test_set(work: PlannedWork, facts: PlanFacts) -> bool:
    """Whether the plan has a test set, and it is there."""
    return Role.BENCHMARK in given_data(work, facts.plan.prepared)


def complete_rounds(rounds: Sequence[RoundRecord]) -> int:
    """How many rounds have run to their end. The loop can stop in the middle of one, and then the ones that
    run beside it are cut off too."""
    for one in rounds:
        if one.state == STOPPED_ROUND:
            return one.round if one.stop["step"] else one.round - 1
    return sum(one.state != OPEN for one in rounds)


def _short(value: Any) -> Any:
    """An answer for the user: a file by its path."""
    return value["path"] if isinstance(value, Mapping) and "path" in value else value


def _first_sentence(text: str) -> str:
    return text.partition(". ")[0].rstrip(".") + "."


class Gears:
    """The gears of a site as it is now: ``classes`` has the class of each one by its name, with its master
    skill and what the files of the skill say of its work."""

    def __init__(self, classes: Mapping[str, "GearClass"], site: GearSite) -> None:
        made = {name: made(skill, site, self, own) for name, (skill, made, own) in classes.items()}
        self._gears = dict(sorted(made.items(), key=lambda item: (item[1].order, item[0])))
        self._site = site

    def __iter__(self) -> Iterator[Gear]:
        return iter(self._gears.values())

    def __contains__(self, name: str) -> bool:
        return name in self._gears

    @property
    def main(self) -> Gear:
        """The gear that does the work which a request describes in its block ``workflow``."""
        return next(gear for gear in self if gear.takes_workflow)

    @property
    def extra(self) -> list[Gear]:
        """The gears that a request can name in its block ``gears``."""
        return [gear for gear in self if not gear.takes_workflow]

    def of(self, gear: str) -> Gear:
        """The gear with this name in a plan, such as ``hpo-2``. An old plan may name one that the site does
        not have any more. Then these are the general rules, for its report."""
        kind = kind_of(gear)
        return self._gears.get(kind) or Gear(MasterSkill(kind, kind, gear=kind), self._site, self)

    @property
    def stops(self) -> dict[str, Stop]:
        """Why the rounds of any gear can end."""
        return {name: stop for gear in self for name, stop in gear.stops.items()}


GearClass = tuple[MasterSkill, type[Gear], GearWork]


@dataclass(frozen=True)
class GearSkills:
    """The gears that the master skills describe, each with its class. ``code`` loads the classes."""

    code: SkillCode
    classes: Mapping[str, GearClass] = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "classes", _classes(self.code))

    def at(self, site: GearSite) -> Gears:
        """The gears on this site."""
        return Gears(self.classes, site)


def _classes(code: SkillCode) -> dict[str, GearClass]:
    """``ValidationError`` for two skills with the same gear, for a file without such a class, and for files
    that do not fit together."""
    found: dict[str, GearClass] = {}
    cards = code.folders.cards()
    for skill in code.folders.masters().values():
        if skill.gear is None:
            continue
        if skill.gear in found:
            both = f"{found[skill.gear][0].name} and {skill.name}"
            raise _invalid(f"The skills {both} both have the gear {skill.gear}. A plan needs one of them")
        if skill.gear == FINAL_STAGE:
            raise _invalid(f"The gear of the skill {skill.name} needs another name: {FINAL_STAGE} is taken")
        made = gear_class(code, skill)
        asks = made.questions is None and not made.takes_workflow
        own = gear_work(code.folders, skill, cards, asks)
        found[skill.gear] = (skill, made, own)
    main = [skill.name for skill, made, _ in found.values() if made.takes_workflow]
    if len(main) != 1:
        have = f"these do: {', '.join(main)}" if main else "none does"
        what = "the gear that does the work of a request (takes_workflow)"
        raise _invalid(f"One skill needs {what}, but {have}")
    return found


def gear_class(code: SkillCode, skill: MasterSkill) -> type[Gear]:
    """The class of the gear of a master skill."""
    if skill.code is None:
        return Gear
    found = code.get(skill.name, f"{skill.code}:{CLASS}")
    if not (isinstance(found, type) and issubclass(found, Gear)):
        raise _invalid(
            f"{CLASS} in {skill.code} of the skill {skill.name} has to be a class that extends"
            " khai.harness.cv.plan.gear.Gear"
        )
    return found


def _invalid(message: str) -> ValidationError:
    return ValidationError(INVALID_MASTER, message)


__all__ = [
    "Gear",
    "GearSite",
    "GearSkills",
    "Gears",
    "Offer",
    "Standing",
    "Stop",
    "TEST_SET_STEPS",
    "complete_rounds",
    "gear_class",
    "has_test_set",
]
