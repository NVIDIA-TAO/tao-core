# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The compile step: from the file that the plan supervisor wrote to the file that the engine runs.

``compile_workflow`` checks ``workflow.yaml`` against the step cards, the approved plan and the site. It fills
in what the file does not say: images, settings, limits and the order of the steps. It starts nothing and
writes nothing. When something is wrong it raises one error with every problem, in words that say what to
change, so the supervisor can repair the whole file at once.

Whatever a file says, a compiled file has these properties:

- it uses only skills that the plan allows, and only images, servers and rules that the site has
- it has every step that the user has asked for by its name, with exactly what they have approved for it
- each setting has the value that was approved, or a step gives it where the card allows that
- its loop has the approved number of rounds
- when the user has approved a whole file, it is that file

The compile step knows no field of work. What a value holds, which settings a method has and which data may
go where are the business of a ``Kit``.
"""

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

from khai.core.contracts.worker_channels import OutdatedWorker, WorkerRegistration, gpu_indexes
from khai.core.errors import ValidationError
from khai.core.workflow.cards import (
    FOLDER_FORMAT,
    GPU_SANDBOX,
    GPUS_OF_PLAN,
    IN_LOOP,
    NO_NETWORK,
    RUNTIME,
    VALUE_TYPES,
    StepCard,
    plan_values_of_command,
    value_kind,
)
from khai.core.workflow.files import (
    MAX_AT_ONCE,
    MAX_ROUNDS,
    REUSE_ALWAYS,
    REUSE_NEVER,
    REUSE_SAME_PLAN,
    FileLoop,
    FileStep,
    LockedWorkflow,
    WorkflowFile,
    parse_lock,
    parse_workflow,
)
from khai.core.workflow.names import LOCK_VERSION, WORKFLOW_KIND, StepType, skill_names
from khai.core.workflow.problems import refuse
from khai.core.workflow.references import (
    Reference,
    fill_known,
    has_reference,
    look_up,
    references,
    whole,
)
from khai.core.workflow.values import same, shown, value_problem
from khai.harness.workflow.approved_file import differences
from khai.harness.workflow.steps import StepFailed
from khai.harness.workflow.values import check_outputs
from khai.harness.workflow.words import how_many, listed
from khai.harness.workflow.workers import runs_scripts, without_sandboxes

_ANY = "any"  # the kind of a value whose step has a problem of its own already
_RUNS = {StepType.DOCKER: "a program", StepType.CODE: "a rule of KHAI", StepType.AGENT: "an agent"}
_PLAIN = frozenset(VALUE_TYPES) - {"json"}
_CHECKED = ("type", "enum", "min", "max", "default", "required")  # what is checked again when a step starts


# ---- what the compile step is given ------------------------------------------------------------------------
@dataclass(frozen=True)
class ApprovedStep:
    """A step that the user has asked for by its name, and approved with the plan. ``purpose``: what the user
    wants it for, in words. ``type``, ``gpus`` and ``servers``: what it runs, on how many GPUs, and which
    servers it calls, as the user has seen it."""

    purpose: str
    type: StepType = StepType.DOCKER
    gpus: int = 0
    servers: frozenset[str] = frozenset()

    def more_than(self, type: StepType, gpus: int, servers: Iterable[str]) -> list[str]:
        """What the user has not approved of a step that is like this now. Its card may have changed."""
        found = []
        if type is not self.type:
            found.append(f"runs {_RUNS[type]} instead of {_RUNS[self.type]}")
        if gpus > self.gpus:
            found.append(f"takes {how_many(gpus, 'GPU')} instead of {self.gpus}")
        if more := sorted(set(servers) - self.servers):
            found.append(f"calls {listed(more)}")
        return found


@dataclass(frozen=True)
class Approved:
    """What the approved plan allows one workflow file.

    ``values``: what ``${plan.…}`` names, with only the numbers of this gear in it. ``kinds``: the format of
    each plan value that a step can take as an input, by its dotted name (``data.proxy``). ``gears``: the
    earlier gears that the file may read, each with the kind of every value that it handed on. ``skills``: the
    skills that the file may use. ``steps``: the steps that it has to use besides, by step card. ``gpus``: how
    many GPUs a step with ``gpu: plan`` gets. ``gpu_type``, ``worker``, ``gpu_devices``: where the user wants
    the steps to run. ``rounds``: the name of the plan value that limits the loop; None: no loop.
    ``settings``: the settings of single steps that the user approved, by step card. ``file``: the file that
    the user has approved as it is, with everything that it says; None: the supervisor chooses the steps.
    ``cards``: the only step cards that it may choose, and it may then hand any value of the plan to any of
    their settings, because the user has given these values for exactly that; None: every card of ``skills``.
    ``place``: where the user wants single steps (``worker``, ``gpu_type``), by step card. It goes before
    ``gpu_type``, ``worker`` and ``gpu_devices``, and before what the card says.
    """

    plan_id: str
    gear: str
    values: Mapping[str, Any]
    kinds: Mapping[str, str] = field(default_factory=dict)
    gears: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    skills: frozenset[str] = frozenset()
    steps: Mapping[str, ApprovedStep] = field(default_factory=dict)
    gpus: int = 1
    gpu_type: str | None = None
    worker: str | None = None
    gpu_devices: tuple[int, ...] | None = None
    rounds: str | None = None
    settings: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    file: WorkflowFile | None = None
    cards: frozenset[str] | None = None
    place: Mapping[str, Mapping[str, str]] = field(default_factory=dict)

    def allows(self, card: StepCard) -> bool:
        """Whether the file may use a step card."""
        if self.cards is not None and card.uses not in self.cards:
            return False
        return card.skill in self.skills or card.uses in self.steps


@dataclass(frozen=True)
class Offer:
    """What the site has: the step ``cards`` by the name that a file uses, the ``fingerprint`` of a skill's
    files, the ``images`` of the master skill (the address of each by its name), the ``servers`` that steps
    may call, the types of step that it ``runs``, the ``sandboxes`` that it can have for the scripts of agents
    (as a card names them), and the ``workers`` connected now. ``outdated``: the workers that it cannot use
    until somebody upgrades them. ``code_problem``: why KHAI cannot call the ``function:`` of a ``code`` step,
    by the skill and the function; None when it can."""

    cards: Mapping[str, StepCard]
    fingerprint: Callable[[str], str]
    images: Mapping[str, str] = field(default_factory=dict)
    servers: frozenset[str] = frozenset()
    runs: frozenset[StepType] = frozenset(StepType)
    sandboxes: frozenset[str] = frozenset()
    workers: Sequence[WorkerRegistration] = ()
    outdated: Sequence[OutdatedWorker] = ()
    code_problem: Callable[[str, str], str | None] = lambda skill, function: None


@dataclass(frozen=True)
class OwnSettings:
    """The settings of the method that a card names. ``rules``: like the ones on a card; ``approved: true`` in
    a rule means that the plan itself says the value, so it is no default that a step could replace.
    ``runtime``: the settings that cannot change the result, which a file may set as it likes."""

    rules: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    runtime: frozenset[str] = frozenset()


# ---- the file while it is compiled -------------------------------------------------------------------------
class Part(str, Enum):
    """Where in the file a step is."""

    MAIN = "main"  # outside the loop
    LOOP = "loop"
    FINAL = "final"


@dataclass
class DraftStep:
    """One step while the file is compiled. ``inputs`` holds references as the file has them, ``settings``
    every known value and the references to those that a step gives. ``task`` and ``requirements`` have the
    plan's values filled in. A kit may change all of them. ``checks``: the rules of the settings whose value
    is known only when the step starts."""

    id: str
    name: str
    part: Part
    card: StepCard
    inputs: dict[str, str]
    settings: dict[str, Any]
    runtime: dict[str, Any]
    task: dict[str, Any]
    requirements: dict[str, Any]
    stop_if: list[dict[str, Any]]
    on_error: dict[str, Any] | None
    checks: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def operation(self) -> str | None:
        """What the step's Job does; None for a step that runs none."""
        return self.task.get("job", {}).get("operation")

    @property
    def rule(self) -> str | None:
        """The name that the card gives the rule of a ``code`` step; None for one without a name, and for any
        other step."""
        return self.task.get("rule")

    def connected(self, value: Any) -> Any:
        """A line of the card by what the file says for this step: ``${inputs.best.checkpoint}`` is
        ``${vars.best.checkpoint}`` when the file connects ``best`` to ``${vars.best}``. None for an input
        or a setting that is empty."""
        reference = whole(value)
        if reference is None or reference.source not in ("inputs", "with"):
            return value
        name, *inside = reference.path
        given = (self.inputs if reference.source == "inputs" else self.settings).get(name)
        source = whole(given)
        if source is None:
            return look_up(given, tuple(inside))
        return str(Reference(source.source, (*source.path, *inside)))


@dataclass
class Draft:
    """The whole file while it is compiled: every step whose card is known, in the order of the file.
    ``deliver``: the lines that hand a value on, and ``delivers`` the kind of each one that is right.
    ``variables``: the kind of each value that the loop carries."""

    steps: list[DraftStep]
    loop: FileLoop | None
    deliver: Mapping[str, str]
    delivers: Mapping[str, str] = field(default_factory=dict)
    variables: Mapping[str, str | None] = field(default_factory=dict)

    def step(self, id: str) -> DraftStep | None:
        """The step with this id."""
        return next((step for step in self.steps if step.id == id), None)

    def origins(self, value: Any) -> Iterator[Reference]:
        """Where ``value`` can come from: its references, and for a value of the loop those of its ``start``
        and its ``next``."""
        for reference in references(value):
            if reference.source != "vars":
                yield reference
                continue
            rule = (self.loop.variables if self.loop else {}).get(reference.path[0], {})
            for source in references([rule.get("start"), rule.get("next")]):
                yield Reference(source.source, (*source.path, *reference.path[1:]))


class Kit(Protocol):
    """What a field of work adds to the compile step."""

    def settings(self, card: StepCard, approved: Approved) -> OwnSettings:
        """The settings that the card takes from its method (``params_from``), and its runtime settings."""
        ...

    def fields(self, kind: str) -> Mapping[str, str | None] | None:
        """What a file can read inside a value of the format ``kind``: each field with its kind, None for one
        that cannot be told. None: the format is not known, so any field may be there."""
        ...

    def finish(self, draft: Draft, approved: Approved) -> list[str]:
        """Fill in what KHAI itself connects, complete the tasks, and give the problems that only the whole
        file shows. The file may have other problems too, so an input or a step can be missing."""
        ...

    def settings_problem(self, card: StepCard, settings: Mapping[str, Any]) -> str | None:
        """What is wrong with the values of a step's settings, though each one fits its rule."""
        ...


@dataclass(frozen=True)
class Compiled:
    """The compiled file. ``notes``: what the user should know, though it stops nothing."""

    document: dict[str, Any]
    workflow: LockedWorkflow
    notes: tuple[str, ...] = ()


def compile_workflow(document: Any, approved: Approved, offer: Offer, kit: Kit) -> Compiled:
    """The compiled file of ``document``, a workflow file already read as YAML. ``ValidationError``
    (``invalid_workflow_file``) lists every problem. Nothing was started then."""
    file = parse_workflow(document)
    if approved.file is not None:
        refuse(
            "invalid_workflow_file",
            f"The user has approved the file of {approved.gear} as it is, and this one is different. Take it"
            " as it is, and change only the lines under metadata. Nothing was started.",
            differences(file, approved.file, approved.settings),
        )
    return _Compiler(file, approved, offer, kit).compile()


def settings_problems(
    settings: Mapping[str, Mapping[str, Any]], approved: Approved, offer: Offer, kit: Kit
) -> list[str]:
    """What is wrong with ``settings``, by step card, before the user is asked to add them to those that the
    plan has already (``Approved.settings``)."""
    found = []
    for uses, values in settings.items():
        card = offer.cards.get(uses)
        if card is None or not approved.allows(card):
            found.append(f"{uses} is no step that this plan can use")
            continue
        rules = _setting_rules(card, kit.settings(card, approved))
        together = joined_settings(approved.settings.get(uses, {}), values)
        for name, value in values.items():
            if name not in rules:
                found.append(f"{uses} has no setting {name}. It has {listed(rules)}")
            elif problem := value_problem(value, rules[name]):
                found.append(f"{uses}: {name} {problem}")
        if not found and (problem := kit.settings_problem(card, together)):
            found.append(f"{uses}: {problem}")
    return found


def site_problems(
    card: StepCard, task: Mapping[str, Any], requirements: Mapping[str, Any], offer: Offer
) -> Iterator[str]:
    """Why a site cannot run a step of this card at all. ``task`` and ``requirements``: those of the card,
    with or without the values of a plan."""
    sandbox, image = requirements.get("sandbox"), task.get("image")
    if card.type not in offer.runs:
        yield f"this site cannot run {card.type.value} steps"
    elif sandbox is not None and sandbox not in offer.sandboxes:
        yield f"this site has no {sandbox} sandbox for the scripts of its agent"
    if image is not None and image not in offer.images:
        yield f"the master skill names no image {image}. It has {listed(offer.images)}"
    if card.type is StepType.CODE and (problem := offer.code_problem(card.skill, task["function"])):
        yield problem
    for name in called(requirements):
        if name not in offer.servers:
            yield f"this site has no server {name}"


def card_requirements(card: StepCard, approved: Approved, offer: Offer) -> dict[str, Any]:
    """The card's requirements with the plan's numbers, and with the place that the plan names. A step with a
    worker of its own gets no GPU type and no worker of the plan: those are for the other steps."""
    wanted = fill_known(card.body["requirements"], {"plan": approved.values})
    wanted = {name: value for name, value in wanted.items() if value is not None}
    if wanted["gpu"] == GPUS_OF_PLAN:
        wanted["gpu"] = approved.gpus
    if card.type is not StepType.DOCKER and wanted.get("sandbox") != GPU_SANDBOX:
        return wanted
    wanted |= approved.place.get(card.uses, {})
    if wanted.get("worker") not in (None, approved.worker):
        return wanted
    if wanted["gpu"] and approved.gpu_type:
        wanted.setdefault("gpu_type", approved.gpu_type)
    if approved.worker and _worker_has(wanted, approved, offer):
        wanted["worker"] = approved.worker
        if wanted["gpu"] and approved.gpu_devices is not None:
            wanted["gpu_devices"] = list(approved.gpu_devices)
    return wanted


def _worker_has(wanted: Mapping[str, Any], approved: Approved, offer: Offer) -> bool:
    """Whether the plan's own worker can take the step. Only a step whose card asks for another GPU type, such
    as the one the model will run on later, may go to another worker."""
    if wanted.get("gpu_type") in (None, approved.gpu_type):
        return True
    for worker in offer.workers:
        if worker.worker_id == approved.worker:
            named = approved.gpu_devices
            fitting = [
                index for index in gpu_indexes(worker, wanted["gpu_type"]) if named is None or index in named
            ]
            return len(fitting) >= wanted["gpu"]
    return False


def called(requirements: Mapping[str, Any]) -> tuple[str, ...]:
    """The servers that a step calls, by the names of its card."""
    network = requirements.get("network", NO_NETWORK)
    return () if network == NO_NETWORK else tuple(network)


def joined_settings(before: Mapping[str, Any], more: Mapping[str, Any]) -> dict[str, Any]:
    """The settings of a step with ``more`` on top. A setting that is itself a list of named values, such as
    the training settings of a model, keeps the others that it has."""
    joined = {**before, **more}
    for name, value in more.items():
        if isinstance(value, Mapping) and isinstance(before.get(name), Mapping):
            joined[name] = {**before[name], **value}
    return joined


# ---- the work ----------------------------------------------------------------------------------------------
class _Wrong(Exception):
    """A reference that reads nothing; its text says what to change."""


@dataclass(frozen=True)
class _Reader:
    """Who reads a value: a step (``id``), the loop's own lines or the lines under ``deliver``. ``seen``: the
    steps whose results it can read. ``vars``: whether it can read the values of the loop."""

    part: Part
    seen: frozenset[str]
    vars: bool = False
    id: str = ""


@dataclass(frozen=True)
class _Setting:
    """What is known of one setting before the file is read. ``value``: what applies when the file says
    nothing. ``approved``: the plan says it. ``on_card``: the card itself lists the setting, so a step may
    give it. ``name_in_plan``: how a file names the plan's value."""

    rule: Mapping[str, Any]
    value: Any
    approved: bool
    on_card: bool
    name_in_plan: str | None = None


class _Compiler:
    def __init__(self, file: WorkflowFile, approved: Approved, offer: Offer, kit: Kit) -> None:
        self.file, self.approved, self.offer, self.kit = file, approved, offer, kit
        self.scope = {"plan": approved.values}
        self.loop = file.loop
        self.inner = {step.id for step in self.loop.steps} if self.loop else set()
        self.written: dict[str, tuple[FileStep, Part]] = {}
        for item in file.steps:
            if isinstance(item, FileLoop):
                self.written.update({step.id: (step, Part.LOOP) for step in item.steps})
            else:
                self.written[item.id] = (item, Part.MAIN)
        self.written.update({step.id: (step, Part.FINAL) for step in file.final})
        self.variables: dict[str, str | None] = {}  # the kind of each value of the loop
        self.steps: list[DraftStep] = []
        self.max_rounds, self.at_once, self.allow_failed = 0, 1, 0
        self.delivers: dict[str, str] = {}
        self.images: dict[str, str] = {}  # the address of each image that a step runs in, by its name
        self.fingerprints: dict[str, str] = {}
        self.found: list[str] = []

    def compile(self) -> Compiled:
        self._check_metadata()
        seen: frozenset[str] = frozenset()
        looped = False
        for item in self.file.steps:
            if isinstance(item, FileLoop):
                self._read_loop(item, seen)
                looped = True
            else:
                self._read_step(item, _Reader(Part.MAIN, seen, looped, item.id))
                seen |= {item.id}
        for step in self.file.final:
            self._read_step(step, _Reader(Part.FINAL, seen, looped, step.id))
            seen |= {step.id}
        self._read_deliver(_Reader(Part.MAIN, seen, looped))
        draft = Draft(self.steps, self.loop, self.file.deliver, self.delivers, self.variables)
        self.found += self.kit.finish(draft, self.approved)
        for step in self.steps:
            self._check_site(step)
        self._check_approved_steps()
        self._check_images()
        needs = self._order()
        refuse(
            "invalid_workflow_file",
            f"{how_many(len(self.found), 'problem')} found. Nothing was started.",
            self.found,
        )
        document = self._document(needs)
        return Compiled(document, parse_lock(document), tuple(self._notes()))

    def _add(self, place: str, text: str) -> None:
        self.found.append(f"{place}: {text}")

    def _check_metadata(self) -> None:
        for name, wanted in (("plan", self.approved.plan_id), ("gear", self.approved.gear)):
            if self.file.metadata[name] != wanted:
                self._add("metadata", f"{name} is {self.file.metadata[name]}, but this file is for {wanted}")

    # ---- the loop and the last lines -----------------------------------------------------------------------
    def _read_loop(self, loop: FileLoop, seen: frozenset[str]) -> None:
        self.max_rounds = self._read_rounds(loop)
        self.at_once = self._read_count(loop.at_once, f"{loop.id}.at_once", 1, MAX_AT_ONCE)
        self.allow_failed = self._read_count(loop.allow_failed, f"{loop.id}.allow_failed", 0, MAX_ROUNDS)
        inside = _Reader(Part.LOOP, seen | self.inner)
        for name, rule in loop.variables.items():
            self.variables[name] = self._read_variable(rule, f"{loop.id}.vars.{name}", inside, seen)
        for step in loop.steps:
            self._read_step(step, _Reader(Part.LOOP, seen, True, step.id))
            seen |= {step.id}

    def _read_rounds(self, loop: FileLoop) -> int:
        """The number of rounds, which is always the approved one."""
        place, name = f"{loop.id}.max_rounds", self.approved.rounds
        if self.approved.file is not None:
            return self._read_count(loop.max_rounds, place, 0, MAX_ROUNDS) or 0
        limit = self.approved.values.get(name) if name else None
        if limit is None:
            self._add(loop.id, "the approved plan has no rounds for this gear, so there can be no loop")
            return 0
        rounds = self._read_count(loop.max_rounds, place, 0, MAX_ROUNDS)
        if rounds is not None and rounds != limit:
            self._add(place, f"is {rounds}, but the approved plan says {limit}. Use ${{plan.{name}}}")
        return limit

    def _read_count(self, value: int | str, place: str, least: int, most: int) -> int | None:
        """A number of the loop, or the plan's value that it names."""
        reference = whole(value)
        if reference is not None:
            if reference.source != "plan":
                self._add(place, f"must be a whole number, or a value of the plan, not {value}")
                return None
            try:
                value = self._plan_value(reference)
            except _Wrong as wrong:
                self._add(place, str(wrong))
                return None
        problem = value_problem(value, {"type": "integer", "min": least, "max": most})
        if problem:
            self._add(place, problem)
            return None
        return value

    def _read_variable(
        self, rule: Mapping[str, str | None], place: str, inside: _Reader, before: frozenset[str]
    ) -> str | None:
        """The kind of a value that the loop carries: the one of ``next``, which ``start`` has to have too."""
        following = whole(rule["next"])
        if following.source != "steps" or following.path[0] not in self.inner:
            self._add(f"{place}.next", f"{following} is no result of a step of the loop")
            return _ANY
        try:
            kind = self._kind(following, inside)
        except _Wrong as wrong:
            self._add(f"{place}.next", str(wrong))
            return _ANY
        if rule["start"] is None:
            return kind
        start = whole(rule["start"])
        try:
            if start.source not in ("steps", "gears"):
                raise _Wrong(f"{start} is no result of a step before the loop, or of an earlier gear")
            first = self._kind(start, _Reader(Part.MAIN, before))
        except _Wrong as wrong:
            self._add(f"{place}.start", str(wrong))
            return kind
        if not _fits(first, kind):
            self._add(place, f"starts as {_shown_kind(first)}, but goes on as {_shown_kind(kind)}")
        return kind

    def _read_deliver(self, reader: _Reader) -> None:
        for name, value in self.file.deliver.items():
            reference = whole(value)
            try:
                if reference.source == "plan":
                    raise _Wrong(f"{reference}: only the result of a step can be handed on")
                self.delivers[name] = self._kind(reference, reader) or "json"
            except _Wrong as wrong:
                self._add(f"deliver.{name}", str(wrong))

    # ---- one step ------------------------------------------------------------------------------------------
    def _read_step(self, step: FileStep, reader: _Reader) -> None:
        place = f"{self.loop.id}.{step.id}" if reader.part is Part.LOOP else step.id
        card = self._card(step, place)
        if card is None:
            return
        missing = self._missing_values(card)
        for reference in missing:
            self._add(place, f"{card.uses} needs {reference}, but the approved plan has no such value")
        self._check_command(card, place)
        inputs = self._read_inputs(step, card, reader, place)
        settings, runtime, checks = self._read_settings(step, card, reader, place)
        if missing:
            return
        body = card.body
        try:
            task = fill_known(body["task"], self.scope)
        except ValidationError as error:
            self._add(place, f"{card.uses}: {error.message}")
            return
        self.steps.append(
            DraftStep(
                id=step.id,
                name=place,
                part=reader.part,
                card=card,
                inputs=inputs,
                settings=settings,
                runtime=runtime,
                task=task,
                requirements=card_requirements(card, self.approved, self.offer),
                stop_if=fill_known(body["stop_if"], self.scope),
                on_error=self._on_error(card, place),
                checks=checks,
            )
        )

    def _check_command(self, card: StepCard, place: str) -> None:
        """A program gets the texts and numbers of the plan as they are. Its container has only the files of
        its inputs, so a file or a folder of the plan has to be one of them."""
        kinds = self.approved.kinds
        for one in plan_values_of_command(card):
            names = [".".join(one.path[:length]) for length in range(1, len(one.path) + 1)]
            kind = next((kinds[name] for name in names if name in kinds), None)
            if kind:
                what = f", a file or a folder ({kind})"
            elif isinstance(look_up(self.approved.values, one.path), (Mapping, list, tuple)):
                what = ", which is no text and no number"
            else:
                continue
            advice = "Its card has to take it as an input"
            self._add(place, f"the command of {card.uses} reads {one}{what}. {advice}")

    def _on_error(self, card: StepCard, place: str) -> dict[str, Any] | None:
        """What counts when the step fails, with the plan's values. It has to fit the outputs of the card."""
        rule = fill_known(card.body["on_error"], self.scope)
        if rule is not None:
            try:
                check_outputs(rule["use"], card.outputs)
            except StepFailed as error:
                wrong = "; ".join(error.details["problems"])
                self._add(place, f"on_error of the card {card.uses}: {wrong}")
        return rule

    def _card(self, step: FileStep, place: str) -> StepCard | None:
        """The card that a step uses, if the plan and the site have it."""
        card = self.offer.cards.get(step.uses)
        if card is None and step.uses in self.approved.steps:
            return None  # ``_check_approved_steps`` says that the site does not have it any more
        allowed = [uses for uses, one in self.offer.cards.items() if self.approved.allows(one)]
        if card is not None and step.uses in allowed:
            return card
        # of a misspelled name, the longest part that is right
        names = (card.skill,) if card is not None else skill_names(step.uses)
        beside = {one: [uses for uses in allowed if f"{uses}/".startswith(f"{one}/")] for one in names}
        skill = next((one for one in names if beside[one]), names[0])
        steps = beside[skill]
        if steps:
            self._add(place, f"there is no step card {step.uses}. The cards of {skill} are {listed(steps)}")
        elif card is not None:
            self._add(place, f"the approved plan does not allow {skill}. It allows {listed(allowed)}")
        else:
            self._add(place, f"there is no step card {step.uses}. The plan allows {listed(allowed)}")
        return None

    def _missing_values(self, card: StepCard) -> list[Reference]:
        """The plan's values that the card names and that this plan does not have. An empty value is there."""
        used = dict.fromkeys(one for one in references(card.body) if one.source == "plan")
        return [one for one in used if not _has(self.approved.values, one.path)]

    # ---- inputs --------------------------------------------------------------------------------------------
    def _read_inputs(self, step: FileStep, card: StepCard, reader: _Reader, place: str) -> dict[str, str]:
        inputs = {}
        for name, value in step.inputs.items():
            rule = card.inputs.get(name)
            if rule is None:
                known = [key for key, one in card.inputs.items() if not one.get("added_by")]
                self._add(place, f'{card.uses} takes no input "{name}". It takes {listed(known)}')
            elif rule.get("added_by"):
                self._add(place, f'KHAI itself connects the input "{name}". Leave the line out')
            else:
                try:
                    if self._check_input(whole(value), rule, reader):
                        inputs[name] = value
                except _Wrong as wrong:
                    self._add(f"{place}.{name}", str(wrong))
        for name, rule in card.inputs.items():
            if name in step.inputs or rule.get("added_by"):
                continue
            if rule["required"] is True:
                self._add(place, f'input "{name}" is missing.{self._hint(name, rule, reader)}')
            elif rule["required"] == IN_LOOP and reader.part is Part.LOOP:
                hint = self._hint(name, rule, reader)
                self._add(place, f'input "{name}" is missing. Inside a loop it must be connected.{hint}')
        return inputs

    def _check_input(self, reference: Reference, rule: Mapping[str, Any], reader: _Reader) -> bool:
        """Whether the input has a value to read. ``_Wrong`` when it cannot take the one it names."""
        wanted = value_kind(rule)
        if reference.source == "plan":
            value = self._plan_value(reference)
            if value is None:
                if rule["required"] is True:
                    raise _Wrong(f"{reference} is empty in the approved plan, but the step needs it")
                return False
            kind = self.approved.kinds.get(".".join(reference.path))
            if "type" in rule and kind is None:
                problem = value_problem(value, rule)
                if problem:
                    raise _Wrong(f"{reference} {problem}")
                return True
        else:
            kind = self._kind(reference, reader)
        if not _fits(kind, wanted):
            raise _Wrong(f"takes {_shown_kind(wanted)}, but {reference} is {_shown_kind(kind)}")
        return True

    def _hint(self, name: str, rule: Mapping[str, Any], reader: _Reader) -> str:
        """The line to add, when only one value of the file fits."""
        wanted, fitting = value_kind(rule), []
        if reader.vars:
            fitting = [f"${{vars.{key}}}" for key, kind in self.variables.items() if kind == wanted]
        if not fitting:
            fitting = [
                f"${{steps.{id}.outputs.{key}}}"
                for id, (step, part) in self.written.items()
                if id in reader.seen and (part is not Part.LOOP or reader.part is Part.LOOP)
                for key, output in self._outputs(step.uses).items()
                if value_kind(output) == wanted
            ]
        return f" Add this line:  {name}: {fitting[0]}" if len(fitting) == 1 else ""

    def _outputs(self, uses: str) -> Mapping[str, Mapping[str, Any]]:
        card = self.offer.cards.get(uses)
        return card.outputs if card else {}

    # ---- settings ------------------------------------------------------------------------------------------
    def _read_settings(
        self, step: FileStep, card: StepCard, reader: _Reader, place: str
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
        """The value of every setting, the runtime settings, and the rules that are checked later."""
        own = self.kit.settings(card, self.approved)
        known = self._known_settings(card, own, place)
        settings = {name: setting.value for name, setting in known.items() if setting.value is not None}
        checks: dict[str, dict[str, Any]] = {}
        before = len(self.found)
        for name, written in step.settings.items():
            if name == RUNTIME:
                continue
            setting = known.get(name)
            if setting is None:
                open_ones = [key for key, one in known.items() if not one.rule.get("added_by")]
                self._add(place, f'{card.uses} has no setting "{name}". It has {listed(open_ones)}')
            elif setting.rule.get("added_by"):
                self._add(place, f'KHAI itself sets "{name}". Leave the line out')
            elif card.uses in self.approved.steps and not setting.approved:
                text = f'the user has approved no value for "{name}", so no file can choose it'
                self._add(place, f"{text}. Leave the line out, or ask the user to change the plan")
            elif any(reference.source != "plan" for reference in references(written)):
                if self._check_given(name, written, setting, reader, place):
                    settings[name] = written
                    checks[name] = {key: value for key, value in setting.rule.items() if key in _CHECKED}
                    checks[name]["default"] = setting.value
            else:
                value = self._check_written(name, written, setting, place)
                if value is not None:
                    settings[name] = value
        wrong = {name for name in step.settings if len(self.found) > before and name not in settings}
        for name, setting in known.items():
            rule = setting.rule
            if name in settings or name in wrong or rule.get("added_by") or not rule.get("required", True):
                continue
            choices = f". It is one of {listed(rule['enum'])}" if "enum" in rule else ""
            self._add(place, f'the setting "{name}" is missing{choices}')
        return settings, self._read_runtime(step, card, own, place), checks

    def _known_settings(self, card: StepCard, own: OwnSettings, place: str) -> dict[str, _Setting]:
        """Every setting of the step: those of the card and those of its method. A value that breaks its own
        rule is a problem of the plan."""
        given = self.approved.settings.get(card.uses, {})
        known = {}
        for name, rule in _setting_rules(card, own).items():
            on_card, of_method = card.params.get(name), own.rules.get(name, {})
            value, approved, name_in_plan = rule.get("default"), False, None
            if name in given:
                value, approved = given[name], True
            elif of_method.get("approved"):
                value, approved = of_method.get("default"), True
            elif has_reference(value):
                if not all(_has(self.approved.values, one.path) for one in references(value)):
                    continue  # it is on the list of the plan's missing values already
                name_in_plan = str(whole(value) or "") or None
                value = fill_known(value, self.scope)
                approved = value is not None
            if value is None and not approved:
                value = of_method.get("default")
            problem = None if value is None else value_problem(value, rule)
            if problem:
                self._add(place, f"the approved plan does not fit {card.uses}: {name} {problem}")
            known[name] = _Setting(rule, value, approved, on_card is not None, name_in_plan)
        extra = [name for name in given if name not in known]
        if extra:
            self._add(place, f"the approved plan sets {listed(extra)}, which {card.uses} does not have")
        return known

    def _check_given(self, name: str, written: Any, setting: _Setting, reader: _Reader, place: str) -> bool:
        """Whether a step may give this setting its value."""
        reference = whole(written)
        if reference is None:
            self._add(f"{place}.{name}", "must be a plain value, or one reference and nothing else")
        elif setting.approved:
            said = "leaves it empty" if setting.value is None else f"says {shown(setting.value)}"
            text = f"the approved plan {said}, so no step can choose it. Leave the line out"
            self._add(f"{place}.{name}", text)
        elif not setting.on_card:
            self._add(f"{place}.{name}", "only the approved plan can change this setting. Leave the line out")
        else:
            wanted = setting.rule["type"]
            try:
                kind = self._kind(reference, reader)
                if not _fits(kind, wanted):
                    raise _Wrong(f"takes {_shown_kind(wanted)}, but {reference} is {_shown_kind(kind)}")
                return True
            except _Wrong as wrong:
                self._add(f"{place}.{name}", str(wrong))
        return False

    def _check_written(self, name: str, written: Any, setting: _Setting, place: str) -> Any:
        """The value that the file says, when it is the approved one, or when the choice is up to the file:
        the card may say so, or the user has approved the file with its values. None for an empty one: the
        default applies."""
        try:
            for reference in references(written):
                self._plan_value(reference)
            value = fill_known(written, self.scope)
        except (_Wrong, ValidationError) as wrong:
            self._add(f"{place}.{name}", str(wrong))
            return None
        if value is None or (setting.value is not None and same(value, setting.value)):
            return None
        of_plan = self.approved.cards is not None and whole(written) is not None
        free = (self.approved.file is not None or of_plan) and not setting.approved
        if setting.value is not None and not free:
            source = "the approved plan says" if setting.approved else "the plan was approved with"
            use = f"Use {setting.name_in_plan}" if setting.name_in_plan else "Leave the line out"
            self._add(place, f"{name} is {shown(value)}, but {source} {shown(setting.value)}. {use}")
        elif free or setting.rule.get("required", True):
            problem = value_problem(value, setting.rule)
            if problem is None:
                return value
            self._add(f"{place}.{name}", problem)
        else:
            text = f"{name} is {shown(value)}, but the approved plan does not set it"
            self._add(place, f"{text}. Leave the line out, or ask the user to change the plan")
        return None

    def _read_runtime(self, step: FileStep, card: StepCard, own: OwnSettings, place: str) -> dict[str, Any]:
        """The settings that cannot change the result."""
        written = step.settings.get(RUNTIME)
        if written is None:
            return {}
        if not isinstance(written, Mapping):
            self._add(f"{place}.{RUNTIME}", "must be a mapping of settings")
            return {}
        if not own.runtime:
            self._add(place, f"{card.uses} has no {RUNTIME} settings. Leave the line out")
            return {}
        allowed = {}
        for name, value in written.items():
            if name not in own.runtime:
                text = f"{name} can change the result, so it must be in the approved plan"
                self._add(place, f"{text}. The {RUNTIME} settings are {listed(sorted(own.runtime))}")
            elif has_reference(value):
                self._add(f"{place}.{name}", "must be a plain value")
            else:
                allowed[name] = value
        return allowed

    # ---- references ----------------------------------------------------------------------------------------
    def _plan_value(self, reference: Reference) -> Any:
        values, name = self.approved.values, ".".join(reference.path)
        if not _has(values, reference.path):
            has = listed(_names_beside(values, reference.path))
            raise _Wrong(f"{reference}: the approved plan has no value {name}. It has {has}")
        return look_up(values, reference.path)

    def _kind(self, reference: Reference, reader: _Reader) -> str | None:
        """What a reference reads: a format, a type, or None when that cannot be told. ``_Wrong`` when the
        reader finds nothing there."""
        if reference.source == "plan":
            self._plan_value(reference)
            return self.approved.kinds.get(".".join(reference.path))
        if reference.source == "loop":
            if reader.part is not Part.LOOP:
                raise _Wrong(f"{reference}: only a step of the loop has a round")
            if reference.path != ("round",):
                raise _Wrong(f"{reference}: of the loop, a step can read only ${{loop.round}}")
            return "integer"
        if reference.source == "vars":
            return self._kind_of_variable(reference, reader)
        if reference.source == "gears":
            return self._kind_from_gear(reference)
        return self._kind_of_output(reference, reader)

    def _kind_of_variable(self, reference: Reference, reader: _Reader) -> str | None:
        name, *inside = reference.path
        if self.loop is None:
            raise _Wrong(f"{reference}: the file has no loop, so there are no values under vars")
        if not reader.vars:
            raise _Wrong(f"{reference}: the loop has not run yet at this place")
        if name not in self.loop.variables:
            known = listed(self.loop.variables)
            raise _Wrong(f"{reference}: the loop carries no {name}. It carries {known}")
        return self._kind_inside(self.variables.get(name, _ANY), inside, reference)

    def _kind_from_gear(self, reference: Reference) -> str | None:
        gear, *names = reference.path
        gears = self.approved.gears
        if gear not in gears:
            known = f"It can read {listed(gears)}" if gears else "No gear has run before it"
            raise _Wrong(f"{reference}: this file cannot read a gear {gear}. {known}")
        if not names or names[0] not in gears[gear]:
            raise _Wrong(f"{reference}: the gear {gear} hands on {listed(gears[gear])}, and nothing else")
        return self._kind_inside(gears[gear][names[0]], names[1:], reference)

    def _kind_of_output(self, reference: Reference, reader: _Reader) -> str | None:
        id, *rest = reference.path
        if self.loop is not None and id == self.loop.id:
            raise _Wrong(f"{reference}: {id} is the loop. Read the values it carries: ${{vars.<name>}}")
        if id not in self.written:
            raise _Wrong(f"{reference}: the file has no step {id}")
        if len(rest) < 2 or rest[0] != "outputs":
            raise _Wrong(f"{reference}: an output is written as ${{steps.{id}.outputs.<name>}}")
        step, part = self.written[id]
        if part is Part.LOOP and reader.part is not Part.LOOP:
            raise _Wrong(
                f"{reference}: {id} is a step of the loop. Only a value under vars brings its result out:"
                " read ${vars.<name>}"
            )
        if part is Part.FINAL and reader.part is not Part.FINAL:
            raise _Wrong(f"{reference}: nothing outside final can read a score of the test set")
        if id == reader.id:
            raise _Wrong(f"{reference}: a step cannot read its own result")
        if id not in reader.seen:
            raise _Wrong(f"{reference}: {id} comes later in the file, so it has no result yet")
        if step.uses not in self.offer.cards:
            return _ANY
        outputs = self._outputs(step.uses)
        if rest[1] not in outputs:
            raise _Wrong(f"{reference}: {id} has no output {rest[1]}. It has {listed(outputs)}")
        return self._kind_inside(value_kind(outputs[rest[1]]), rest[2:], reference)

    def _kind_inside(self, kind: str | None, names: Iterable[str], reference: Reference) -> str | None:
        """The kind of a field inside a value of the kind ``kind``."""
        for name in names:
            if kind in (_ANY, None, "json", "object", "array"):
                return None if kind != _ANY else _ANY
            fields = {} if kind in _PLAIN else self.kit.fields(kind)
            if fields is None:
                return None
            if name not in fields:
                known = f"It has {listed(fields)}" if fields else "It has no fields that a file can read"
                raise _Wrong(f"{reference}: {_shown_kind(kind)} has no field {name}. {known}")
            kind = fields[name]
        return kind

    # ---- what a step needs ---------------------------------------------------------------------------------
    def _check_site(self, step: DraftStep) -> None:
        """Whether the site can run the step at all, and whether KHAI set all that it sets itself."""
        advice = ". Leave the step out"
        if step.card.uses in self.approved.steps:
            advice = ". The user has approved this step, so ask the user"
        elif self.approved.file is not None:
            advice = ""  # the file needs every step, and only the site's admin can change the site
        for text in site_problems(step.card, step.task, step.requirements, self.offer):
            self._add(step.name, f"{text}{advice}")
        if step.task.get("image") in self.offer.images:
            self.images[step.task["image"]] = self.offer.images[step.task["image"]]
            step.task = {**step.task, "image": self.offer.images[step.task["image"]]}
        for name, rule in step.card.params.items():
            if rule.get("added_by") and rule.get("required", True) and name not in step.settings:
                self._add(step.name, f'KHAI has no value for "{name}"')

    def _check_images(self) -> None:
        """The file may repeat the images of the master skill, and names no other. The steps take them from
        the skill, so nothing is missing when it does not."""
        right = self.offer.images
        for name, address in self.file.images.items():
            if name not in right:
                self._add("images", f"the master skill names no image {name}. It has {listed(right)}")
            elif address != right[name]:
                self._add("images", f"{name} is {address}, but the master skill says {right[name]}")

    def _check_approved_steps(self) -> None:
        """Each step that the user has asked for by its name is in the file, is still what they have approved,
        and changes something."""
        written = {step.uses for step, _ in self.written.values()}
        for uses, approved in self.approved.steps.items():
            text = f'the user has approved the step {uses} ("{approved.purpose}")'
            if uses not in self.offer.cards:
                self._add("steps", f"{text}, but this site does not have it any more. Ask the user")
            elif uses not in written:
                self._add("steps", f"{text}, but no step of the file uses it. Its skill says where it goes")
            for step in self.steps:
                if step.card.uses != uses:
                    continue
                needs = step.requirements
                if more := approved.more_than(step.card.type, needs["gpu"], called(needs)):
                    text = f"{uses} has changed since the user has approved it: now it {' and '.join(more)}"
                    self._add(step.name, f"{text}. Ask the user")
                if unread := self._unread(step):
                    self._add(
                        step.name,
                        f"no step reads its result, so it changes nothing. Let a later step take its output"
                        f" {listed(unread)} in place of what it takes now",
                    )

    def _unread(self, step: DraftStep) -> list[str]:
        """The outputs of the step that others are made to read, when nothing in the file reads any of them.
        A step that only writes a report has none."""
        others = [one for name, (one, _) in self.written.items() if name != step.id]
        lines = [[one.inputs, one.settings] for one in others]
        lines += [self.file.deliver, self.loop.variables if self.loop else {}]
        if any(one.source == "steps" and one.path[0] == step.id for one in references(lines)):
            return []
        return [
            name
            for name, rule in step.card.outputs.items()
            if rule.get("format") not in (None, FOLDER_FORMAT)
        ]

    # ---- the order -----------------------------------------------------------------------------------------
    def _order(self) -> dict[str, list[str]]:
        """The steps that each step and the loop wait for, by full name; for a step of the loop only those of
        the loop, because the loop itself waits for the others."""
        waits: dict[str, set[str]] = {step.name: set() for step in self.steps}
        loop = self.loop.id if self.loop else ""
        before_loop = {id for id, (_, part) in self.written.items() if part is Part.MAIN}
        order = {id: number for number, id in enumerate(self.written)}
        outside: set[str] = set()  # what the loop waits for
        if self.loop:
            starts = [rule["start"] for rule in self.loop.variables.values()]
            outside |= {one.path[0] for one in references(starts) if one.source == "steps"}
        for step in self.steps:
            wanted = {
                loop if one.source == "vars" else one.path[0]
                for one in references([step.inputs, step.settings])
                if one.source == "steps" or (one.source == "vars" and step.part is not Part.LOOP)
            }
            wanted |= self._listed_after(step)
            if step.part is Part.LOOP:
                outside |= wanted & before_loop
                wanted = (wanted & self.inner) | self._barriers(step, order)
            waits[step.name] = wanted
        first_inner = min((order[id] for id in self.inner), default=0)
        outside |= {
            step.id
            for step in self.steps
            if step.part is Part.MAIN and order[step.id] < first_inner and _can_stop(step)
        }
        waits[loop] = outside
        place = {**order, loop: first_inner}
        return {name: sorted(wanted & place.keys(), key=place.get) for name, wanted in waits.items()}

    def _listed_after(self, step: DraftStep) -> set[str]:
        """The steps that use a card which this step's card has under ``after:``."""
        wanted, ids = set(), list(self.written)
        earlier = ids[: ids.index(step.id)]
        for uses in step.card.body["after"]:
            found = {id for id in earlier if self.written[id][0].uses == uses}
            if not found:
                self._add(step.name, f"a step that uses {uses} must come before it")
            wanted |= found
        return wanted

    def _barriers(self, step: DraftStep, order: Mapping[str, int]) -> set[str]:
        """The earlier steps of the loop that can stop it: nothing after them starts before they are done."""
        return {
            one.id
            for one in self.steps
            if one.part is Part.LOOP and order[one.id] < order[step.id] and _can_stop(one)
        }

    # ---- the compiled file ---------------------------------------------------------------------------------
    def _document(self, needs: Mapping[str, list[str]]) -> dict[str, Any]:
        locked = {step.id: self._locked(step, needs[step.name]) for step in self.steps}
        steps: list[dict[str, Any]] = []
        for item in self.file.steps:
            if isinstance(item, FileStep):
                steps.append(locked[item.id])
                continue
            loop = {
                "max_rounds": self.max_rounds,
                "at_once": self.at_once,
                "allow_failed": self.allow_failed,
                "vars": {name: dict(rule) for name, rule in item.variables.items()},
                "steps": [locked[step.id] for step in item.steps],
            }
            steps.append({"id": item.id, "needs": needs[item.id], "loop": loop})
        return {
            "apiVersion": LOCK_VERSION,
            "kind": WORKFLOW_KIND,
            "metadata": dict(self.file.metadata),
            "steps": steps,
            "final": [locked[step.id] for step in self.file.final],
            "deliver": dict(self.file.deliver),
            "delivers": self.delivers,
            **({"images": dict(sorted(self.images.items()))} if self.images else {}),
        }

    def _locked(self, step: DraftStep, needs: list[str]) -> dict[str, Any]:
        card, body = step.card, step.card.body
        rules = card.inputs
        if card.skill not in self.fingerprints:
            self.fingerprints[card.skill] = self.offer.fingerprint(card.skill)
        folders = [name for name in step.inputs if rules[name].get("format") == FOLDER_FORMAT]
        inputs = fill_known(step.inputs, self.scope)
        if card.type is not StepType.DOCKER:
            inputs = {name: inputs.get(name) for name in rules}  # also the ones that the file leaves out
        if card.type is StepType.CODE:
            reuse = REUSE_NEVER  # it takes no time, and it may write a file that belongs to its plan
        else:
            reuse = REUSE_SAME_PLAN if folders else REUSE_ALWAYS
        lines = {
            "id": step.name,
            "uses": card.uses,
            "skill": {"version": card.version, "fingerprint": self.fingerprints[card.skill]},
            "needs": needs,
            "task": step.task,
            "requirements": step.requirements,
            "inputs": inputs,
            "skip_if_empty": [name for name in step.inputs if rules[name]["required"] is True],
            "folders": folders,
            "with": step.settings,
            "runtime": step.runtime,
            "check_with": step.checks,
            "outputs": {name: dict(rule) for name, rule in card.outputs.items()},
            "stop_if": step.stop_if,
            "timeout": body["timeout"],
            "retry": dict(body["retry"]),
            "on_error": step.on_error,
            "reuse": reuse,
        }
        # people read this file too, so it has no empty lines except the one that says "waits for nothing"
        return {name: value for name, value in lines.items() if value or name == "needs"}

    def _notes(self) -> Iterator[str]:
        """What no connected worker has now: the steps would wait for it."""
        wanted: dict[tuple[int, str | None, str | None, bool], list[DraftStep]] = {}
        for step in self.steps:
            needs, scripts = step.requirements, runs_scripts(step.requirements)
            on_gpu = needs["gpu"] or needs.get("gpu_type")  # a step can want such a worker and book no GPU
            program = step.card.type is StepType.DOCKER and (on_gpu or not self.offer.workers)
            if program or scripts:
                least = 1 if needs.get("gpu_type") else 0
                key = (max(needs["gpu"], least), needs.get("gpu_type"), needs.get("worker"), scripts)
                wanted.setdefault(key, []).append(step)
        if wanted and not self.offer.workers:
            yield "No worker is connected now, so the steps that run on one would wait for it"
            return
        for (count, gpu_type, worker, scripts), steps in wanted.items():
            names = listed(step.name for step in steps)
            able = [
                one
                for one in self.offer.workers
                if worker in (None, one.worker_id) and len(gpu_indexes(one, gpu_type)) >= count
            ]
            gpus = how_many(count, f"{gpu_type} GPU" if gpu_type else "GPU")
            if not able:
                which = f"The worker {worker} with {gpus} is not" if worker else f"No worker with {gpus} is"
                yield f"{which} connected now, so {names} would wait for it"
            elif scripts and all(one.sandbox_error for one in able):
                asked_for = any(step.card.uses in self.approved.steps for step in steps)
                advice = "" if asked_for else ". Leave the step out if the file works without it"
                yield (
                    f"No connected worker with {gpus} can run the scripts of agents"
                    f" ({without_sandboxes(able)}), so {names} would wait for one{advice}"
                )


# ---- small helpers -----------------------------------------------------------------------------------------
def _fits(kind: str | None, wanted: str | None) -> bool:
    """Whether a value of ``kind`` can be read as ``wanted``. A value of no known kind can be a plain one,
    which is checked when it is there, but never one with a format."""
    if _ANY in (kind, wanted) or kind == wanted or wanted in (None, "json"):
        return True
    if kind in (None, "json"):
        return wanted in _PLAIN
    return (kind, wanted) == ("integer", "number")


def _can_stop(step: DraftStep) -> bool:
    """Whether one of the step's stop rules can fire. One is off when the plan leaves its number empty."""
    return any("in_a_row" not in rule or rule["in_a_row"] is not None for rule in step.stop_if)


def _setting_rules(card: StepCard, own: OwnSettings) -> dict[str, dict[str, Any]]:
    """The rule of every setting of a step: those of its card, and those of its method. Where both have one,
    the card says more."""
    names = dict.fromkeys((*card.params, *own.rules))
    return {name: {**own.rules.get(name, {}), **card.params.get(name, {})} for name in names}


def _has(value: Any, path: Iterable[str]) -> bool:
    """Whether there is a value at ``path``, be it empty."""
    for name in path:
        if isinstance(value, Mapping) and name in value:
            value = value[name]
        elif isinstance(value, (list, tuple)) and name.isdigit() and int(name) < len(value):
            value = value[int(name)]
        else:
            return False
    return True


def _names_beside(values: Mapping[str, Any], path: Iterable[str]) -> list[str]:
    """What there is in place of ``path``, which ``values`` does not have: the names in the innermost group on
    its way that is there."""
    way = ""
    for name in path:
        if not isinstance(values.get(name), Mapping):
            break
        values, way = values[name], f"{way}{name}."
    return [f"{way}{name}" for name in values]


def _shown_kind(kind: str | None) -> str:
    """A kind of value in a message."""
    return "a value of no known format" if kind is None else kind


__all__ = [
    "Approved",
    "ApprovedStep",
    "Compiled",
    "Draft",
    "DraftStep",
    "Kit",
    "Offer",
    "OwnSettings",
    "Part",
    "called",
    "compile_workflow",
    "joined_settings",
    "settings_problems",
    "site_problems",
]
