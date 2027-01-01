# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the files of a master skill say of the work of its gear.

KHAI's own gears say in Python what to ask the user and what their workflow file may use
(``khai.harness.cv.plan.gear``). A gear without such code needs only the files that every skill has: its
``workflow.yaml``, or the step cards under ``steps`` in its ``SKILL.md``. This module reads from them:

- what the user is asked: every value ``${plan.…}`` that is not one of the plan itself (``GIVEN``), with the
  rule of the step card that takes it (``khai.harness.cv.pipelines.questions``)
- which step cards the gear may use, and which question limits its loop
- what it reads of the gear before it, and which data sets
"""

from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

from khai.core.cv.vocab import Role
from khai.core.workflow.cards import StepCard
from khai.core.workflow.files import FileStep, WorkflowFile, file_problems, parse_workflow
from khai.core.workflow.masters import INVALID_MASTER, ROUNDS, MasterSkill
from khai.core.workflow.names import READY_FILE
from khai.core.workflow.problems import refuse
from khai.core.workflow.references import Reference, references, whole
from khai.harness.cv.pipelines.questions import every_step, questions_of, used_cards
from khai.harness.cv.roles import DATA
from khai.harness.workflow.skills import SkillFolders, read_ready_file

# The values that every gear can use without a question. The user has given them for the whole plan
OF_PLAN = ("model", "task", "data_format", "start_checkpoint", "target", "methods", "epochs", "patience")
GIVEN = (*OF_PLAN, *(f"{DATA}.{role.value}" for role in Role))


@dataclass(frozen=True)
class GearWork:
    """What the files of a skill say. ``file``: its ready workflow file; None when the plan supervisor writes
    the file. ``steps``: the step cards that the gear may use. ``asks``: the rule of each question by the name
    that a workflow file uses after ``plan.``."""

    file: WorkflowFile | None = None
    steps: Mapping[str, StepCard] = field(default_factory=dict)
    asks: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    @property
    def rounds(self) -> str | None:
        """The name of the value that limits the loop; None: the file may have no loop."""
        if self.file is None:
            return ROUNDS if ROUNDS in self.asks else None
        limit = whole(self.file.loop.max_rounds) if self.file.loop else None
        return ".".join(limit.path) if limit is not None and limit.source == "plan" else None

    @property
    def files(self) -> tuple[str, ...]:
        """The questions whose answer is a file."""
        return tuple(name for name, rule in self.asks.items() if rule.get("format", "folder") != "folder")

    @property
    def kinds(self) -> dict[str, str]:
        """The format of each answer that a step can take as an input."""
        return {name: rule["format"] for name, rule in self.asks.items() if "format" in rule}

    @property
    def goes_on_from(self) -> str | None:
        """The gear whose results the file reads, by the name that the file has for it. None: it reads none,
        so a plan can also begin with it."""
        return next((path[0] for path in self._of_gears()), None)

    def reads(self) -> frozenset[str]:
        """What it reads of the gear before it, by the name under ``deliver``."""
        return frozenset(path[1] for path in self._of_gears() if len(path) > 1)

    def _of_gears(self) -> Iterator[tuple[str, ...]]:
        """Every place where the file reads another gear."""
        for _, value in self._values():
            yield from (one.path for one in references(value) if one.source == "gears")

    def without(self, roles: Collection[str]) -> tuple[str, ...]:
        """The ids of the steps that cannot run in a plan without some data set, in the order of the file:
        each one that needs the data set itself, or something of such a step. ``roles``: the data that the
        plan has."""
        lost: dict[str, None] = {}
        found = True
        while found:
            found = False
            for _, step in every_step(self.file) if self.file else ():
                if step.id not in lost and any(self._is_lost(one, roles, lost) for one in self._needed(step)):
                    lost[step.id], found = None, True
        order = [step.id for _, step in every_step(self.file)] if self.file else []
        return tuple(id for id in order if id in lost)

    def _needed(self, step: FileStep) -> Iterator[Reference]:
        """What the inputs read without which the step cannot run."""
        rules = self.steps[step.uses].inputs
        for name, value in step.inputs.items():
            if rules.get(name, {}).get("required", True) is True:
                yield from references(value)

    def _is_lost(self, one: Reference, roles: Collection[str], lost: Collection[str]) -> bool:
        """Whether the plan does not have what a reference names."""
        if one.source == "steps":
            return one.path[0] in lost
        if one.source != "plan" or one.path[0] != DATA or len(one.path) < 2:
            return False
        return f"{DATA}.{one.path[1]}" not in self.asks and one.path[1] not in roles

    def _values(self) -> Iterator[tuple[str, Any]]:
        """Everything that a line of the file connects, each with its step."""
        if self.file is None:
            return
        for name, step in every_step(self.file):
            yield from ((name, value) for value in (step.inputs, step.settings))
        if self.file.loop:
            yield self.file.loop.id, self.file.loop.variables
        yield "deliver", self.file.deliver


def gear_work(
    folders: SkillFolders, master: MasterSkill, cards: Mapping[str, StepCard], asks: bool
) -> GearWork:
    """The work of the gear of a master skill. ``cards``: every step card of KHAI. ``asks``: whether these
    files say what the user is asked; False: the Python class of the gear does. ``ValidationError``
    (``invalid_master_skill``) when the files do not fit together."""
    file = None
    if not master.is_composed:
        document = read_ready_file(folders.folders()[master.name])
        wrong = file_problems(document)
        refuse(INVALID_MASTER, f"{READY_FILE} of the skill {master.name} has problems:", wrong)
        file = parse_workflow(document)
    steps = used_cards(master, file, cards)
    named = master.steps if file is None else dict.fromkeys(step.uses for _, step in every_step(file))
    lost = [f"KHAI has no step card {uses}" for uses in named if uses not in steps]
    if asks and file is not None and file.loop and whole(file.loop.max_rounds) is None:
        lost.append(
            f"{READY_FILE}: {file.loop.id}.max_rounds must be a value of the plan, such as ${{plan.rounds}}:"
            " the user approves how many rounds a gear may run"
        )
    refuse(INVALID_MASTER, f"The skill {master.name} has problems:", lost)
    return GearWork(file, steps, questions_of(master, file, cards, GIVEN) if asks else {})


def nested(values: Mapping[str, Any]) -> dict[str, Any]:
    """Answers by their whole names, such as ``data.images``, in the groups that a request has."""
    found: dict[str, Any] = {}
    for name, value in values.items():
        group, _, inner = name.partition(".")
        if inner:
            found.setdefault(group, {})[inner] = value
        else:
            found[group] = value
    return found


def flat(asks: Mapping[str, Any], given: Mapping[str, Any]) -> dict[str, Any]:
    """The other way round: each answer in ``given`` by the whole name of its question."""
    found = {}
    for name in asks:
        group, _, inner = name.partition(".")
        value = given.get(group)
        if inner:
            value = value.get(inner) if isinstance(value, Mapping) else None
        if value is not None:
            found[name] = value
    return found


__all__ = ["GIVEN", "GearWork", "OF_PLAN", "flat", "gear_work", "nested"]
