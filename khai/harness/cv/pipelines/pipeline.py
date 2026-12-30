# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The pipelines of a site: work that KHAI's own gears cannot do, put together from step cards.

A pipeline is a master skill without a gear (``khai.core.workflow.masters``). Its ``SKILL.md`` tells the
agents what it is for and what to ask the user, and its ``workflow.yaml`` connects its steps. The user
approves that file with the plan. So KHAI runs it as it is, with only the plan's id in it. What the user is
asked follows from the step cards (``khai.harness.cv.pipelines.questions``).

A pipeline that lists its step cards under ``steps`` has no ``workflow.yaml``. The user approves its step
cards and the limits of the plan, and the plan supervisor writes a workflow file from these cards, and from no
other.

All files are read once, when the gateway starts. A wrong front matter keeps the gateway from starting, like
any wrong step card. With anything else that is wrong with a pipeline, no plan can use it, and the rest of the
site works. ``khai.harness.cv.pipelines.trial`` finds all of that.
"""

from collections.abc import Collection, Iterator, Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import Any

from khai.core.cv.vocab import Role
from khai.core.errors import ValidationError
from khai.core.workflow.cards import FOLDER_FORMAT, StepCard
from khai.core.workflow.files import WorkflowFile, file_problems, parse_workflow
from khai.core.workflow.masters import MasterSkill
from khai.core.workflow.names import READY_FILE, StepType
from khai.core.workflow.references import Reference, references
from khai.harness.cv.formats import CHECKPOINT, formats
from khai.harness.cv.pipelines.questions import every_step, is_part, questions_and_problems, used_cards
from khai.harness.cv.plan.extra_steps import never_added
from khai.harness.cv.plan.spec import kind_of
from khai.harness.cv.schema import digest
from khai.harness.skills import SKILL_FILE
from khai.harness.workflow.compile import Offer
from khai.harness.workflow.skills import SkillFolders, read_ready_file

_TEST_SET = Role.BENCHMARK.value  # KHAI's own plans call the stage so that scores the test set
# What of a step card decides what the step does for the pipeline
_DECIDES = ("requirements", "after", "stop_if", "on_error")


@dataclass(frozen=True)
class Pipeline:
    """A pipeline of this site. ``master``: what its front matter says. ``document``: its ``workflow.yaml``,
    already read as YAML; None for a composed pipeline. ``steps``: the step cards that it uses, without those
    that the site does not have. The plan supervisor may use each step card of a composed pipeline as often as
    it likes. ``asks``: what the user is asked (``questions_of``). ``problems``: why its files do not fit
    together, whatever the user answers and whatever the site has besides; without any, ``document`` is a
    right workflow file. ``unread``: the questions whose answer no step reads. With any ``problems``, nobody
    has looked for them, and in a composed pipeline neither."""

    master: MasterSkill
    document: Any
    steps: Mapping[str, StepCard]
    asks: Mapping[str, Mapping[str, Any]]
    problems: tuple[str, ...] = ()
    unread: tuple[str, ...] = ()

    @property
    def name(self) -> str:
        """The name of its skill, which is also the name of the gear that runs it."""
        return self.master.name

    @property
    def is_composed(self) -> bool:
        """Whether the plan supervisor writes its workflow file."""
        return self.master.is_composed

    @property
    def uses(self) -> tuple[str, ...]:
        """The names of its step cards."""
        return self.master.steps or tuple(self.steps)

    def on(self, offer: Offer) -> Offer:
        """What the site has for its workflow file: the ``offer`` of the site, with the images that this
        master skill names and with no other."""
        return replace(offer, images=self.master.images)

    def written_for(self, plan_id: str) -> dict[str, Any]:
        """Its workflow file for a plan. It is a copy: whoever changes it does not change the pipeline."""
        metadata = {"name": self.name, "plan": plan_id, "gear": self.name, "skill": self.name}
        return {**deepcopy(self.document), "metadata": metadata}

    def file(self, plan_id: str) -> WorkflowFile:
        """The same, read."""
        return parse_workflow(self.written_for(plan_id))

    @cached_property
    def fingerprint(self) -> str:
        """The digest of everything that decides what the pipeline does: its questions, its workflow file, and
        what its step cards take, give and need. A plan keeps it, because the user has approved exactly this.
        Texts are not part of it, and neither are the image, the command and the time limit of a step: the
        admin of the site can repair those."""
        file = self.document
        if isinstance(file, Mapping):
            file = {name: value for name, value in file.items() if name != "metadata"}
        steps = {uses: _decides(card) for uses, card in self.steps.items()}
        composed = {"compose": True} if self.is_composed else {}
        return digest({"asks": _rules(self.asks), "file": file, "steps": steps, **composed})


def is_pipeline(master: MasterSkill) -> bool:
    """Whether a master skill is a plan of its own, and no gear."""
    return master.gear is None


def read_pipelines(folders: SkillFolders, cards: Mapping[str, StepCard]) -> dict[str, Pipeline]:
    """Every pipeline among the skills in ``folders``, by its name. ``cards``: the step cards of the site.
    ``ValidationError`` (``invalid_master_skill``) for a wrong front matter of a master skill."""
    masters = folders.masters()
    found = {name: master for name, master in masters.items() if is_pipeline(master)}
    gears = {master.gear for master in masters.values() if master.gear is not None}
    places = folders.folders() if found else {}
    return {name: pipeline_in(places[name], master, cards, gears) for name, master in found.items()}


def pipeline_in(
    folder: Path, master: MasterSkill, cards: Mapping[str, StepCard], gears: Collection[str]
) -> Pipeline:
    """The pipeline whose files are in ``folder``. ``master``: its front matter. ``gears``: the names of the
    site's gears, which no pipeline can have."""
    file = document = None
    wrong = []
    if not master.is_composed:
        try:
            document = read_ready_file(folder)
            wrong = _document_problems(document)
        except ValidationError as error:
            wrong = [error.message]
        file = None if wrong else parse_workflow(document)
    steps = used_cards(master, file, cards)
    asks, unclear = questions_and_problems(master, file, cards)
    if not wrong:
        wrong = list(_problems(master, file, steps, asks))
        named = master.steps if file is None else {step.uses for _, step in every_step(file)}
        if len(steps) == len(named):  # without its card, nobody knows what a step takes
            wrong += unclear
    unread = () if wrong or file is None else tuple(_unread(asks, file, steps))
    own = tuple(_own_problems(master, gears))
    return Pipeline(master, document, steps, asks, (*own, *wrong), unread)


# ---- the fingerprint ---------------------------------------------------------------------------------------
def _rules(rules: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Rules of a card without the texts for people."""
    return {
        name: {key: value for key, value in rule.items() if key != "description"}
        for name, rule in rules.items()
    }


def _decides(card: StepCard) -> dict[str, Any]:
    return {
        "type": card.type.value,
        "inputs": _rules(card.inputs),
        "params": _rules(card.params),
        "outputs": _rules(card.outputs),
        **{name: card.body[name] for name in _DECIDES},
    }


# ---- what can be wrong with a pipeline ---------------------------------------------------------------------
def _own_problems(master: MasterSkill, gears: Collection[str]) -> Iterator[str]:
    """What is wrong with the front matter alone."""
    if kind_of(master.name) in gears or master.name == _TEST_SET:
        yield f"KHAI's own plans use the name {master.name}, so its skill needs another one"
    if master.models:
        yield (
            f"{SKILL_FILE}: models: a pipeline has none. A step says itself in which image it runs, and only"
            " KHAI's own gears choose the image by the model"
        )


def _document_problems(document: Any) -> list[str]:
    if document is None:
        return [f"its {READY_FILE}, which connects its steps, is empty"]
    return [f"{READY_FILE}: {text}" for text in file_problems(document)]


def _problems(
    master: MasterSkill,
    file: WorkflowFile | None,
    steps: Mapping[str, StepCard],
    asks: Mapping[str, Mapping[str, Any]],
) -> Iterator[str]:
    """What does not fit together. ``file``: None for a composed pipeline."""
    if file is None:
        for uses in master.steps:
            if uses not in steps:
                yield f"{SKILL_FILE}: steps: this site has no step card {uses}"
    else:
        for name in ("gear", "skill"):
            if file.metadata.get(name, master.name) != master.name:
                yield f"{READY_FILE}: metadata: {name} must be {master.name}"
        if file.final:
            yield f"{READY_FILE}: only KHAI's own gears have steps under final. Put them under steps"
        for name, step in every_step(file):
            if step.uses not in steps:
                yield f"{READY_FILE}: {name} uses {step.uses}, but this site has no such step card"
    for uses, step in steps.items():
        yield from (f"the step card {uses}: {text}" for text in _step_problems(step))
    yield from _format_problems(asks)
    if file is not None:
        yield from _folder_problems(asks, file, steps)


def _step_problems(card: StepCard) -> Iterator[str]:
    """Why a step cannot be part of a pipeline, though it may be a right step elsewhere."""
    if card.type is StepType.CODE:
        yield "it is a rule of KHAI's own gears. A step of a pipeline runs a command, or an agent does it"
    elif "job" in card.body["task"]:
        yield "its job needs a model and methods, which only KHAI's own plans have. Give the step a command"
    if card.body["params_from"]:
        yield "its settings come from a method (params_from), which only KHAI's own plans have"
    yield from never_added(card)


def _folder_problems(
    asks: Mapping[str, Mapping[str, Any]], file: WorkflowFile, steps: Mapping[str, StepCard]
) -> Iterator[str]:
    """Settings that read a folder of the user."""
    folders = {name for name, rule in asks.items() if rule.get("format") == FOLDER_FORMAT}
    for place, value in _settings(file, steps):
        for one in map(_name, references(value)):
            if any(folder == one or folder.startswith(f"{one}.") for folder in folders):
                yield f"{place} reads ${{plan.{one}}}, a folder. A step has to take a folder as an input"


def _format_problems(asks: Mapping[str, Mapping[str, Any]]) -> Iterator[str]:
    """Questions for something that no user has."""
    made_by_steps = formats().keys() - {CHECKPOINT, FOLDER_FORMAT}
    for name, rule in asks.items():
        if rule.get("format") in made_by_steps:
            yield (
                f"the user is asked for {name}, but {rule['format']} is what KHAI's own steps make of files,"
                " so a user cannot give one"
            )


def _unread(asks: Mapping[str, Any], file: WorkflowFile, steps: Mapping[str, StepCard]) -> Iterator[str]:
    """The questions whose answer neither the workflow file nor a step card reads."""
    read = [_name(one) for one in references([_lines(file), [step.body for step in steps.values()]])]
    yield from (name for name in asks if not any(_belong_together(name, one) for one in read))


def _lines(file: WorkflowFile) -> list[Any]:
    """Everything in a workflow file that can hold a reference."""
    loop = file.loop
    of_loop = [loop.max_rounds, loop.at_once, loop.allow_failed, loop.variables] if loop else []
    return [of_loop, *([step.inputs, step.settings] for _, step in every_step(file))]


def _settings(file: WorkflowFile, steps: Mapping[str, StepCard]) -> Iterator[tuple[str, Any]]:
    """Each setting that the workflow file gives a step, and each one that a step card itself takes from the
    plan, with its place."""
    for name, step in every_step(file):
        yield from ((f"{READY_FILE}: {name}.with.{key}", value) for key, value in step.settings.items())
    for uses, card in steps.items():
        for key, rule in card.params.items():
            yield f"the step card {uses}: params.{key}", rule.get("default")


def _name(reference: Reference) -> str | None:
    """The question that a reference names; None for a reference to something else."""
    return ".".join(reference.path) if reference.source == "plan" else None


def _belong_together(question: str, read: str | None) -> bool:
    """Whether who reads ``read`` reads the answer to ``question``: it, its whole group, or a value in it."""
    return read is not None and (is_part(read, question) or is_part(question, read))


__all__ = ["Pipeline", "is_pipeline", "pipeline_in", "read_pipelines"]
