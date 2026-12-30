# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check a skill before a gateway loads it, for ``khai workflow check``.

A gateway reads every skill in ``khai/skills`` when it starts, and does not start when one is wrong. Other
mistakes, such as a misspelled format, only show when a user asks for the step or for the pipeline.
``check_skills`` finds both before that, also for a skill in another folder that somebody wants to copy there.
It reads files, and starts nothing. It asks no worker, no server and no registry, so a note says what somebody
has to look after there.
"""

import json
import os
import re
from collections.abc import Collection, Iterable, Iterator, Mapping
from difflib import get_close_matches
from functools import cached_property
from pathlib import Path
from textwrap import dedent
from typing import Any

from khai.core.errors import ValidationError
from khai.core.workflow.cards import GATEWAY_SANDBOX, GPU_SANDBOX, GPUS_OF_PLAN, StepCard
from khai.core.workflow.files import file_problems
from khai.core.workflow.masters import MasterSkill
from khai.core.workflow.names import CARDS_FILE, READY_FILE, StepType, skill_names
from khai.core.workflow.references import FILE_SOURCES, reference_problems, references
from khai.harness.cv.findings import (
    ERROR,
    NOTE,
    OK,
    Finding,
    in_front_matter,
    needs_servers,
)
from khai.harness.cv.formats import formats
from khai.harness.cv.methods import SERVERS
from khai.harness.cv.pipelines.pipeline import Pipeline, is_pipeline, pipeline_in
from khai.harness.cv.pipelines.questions import every_step
from khai.harness.cv.pipelines.trial import why_not
from khai.harness.cv.plan.extra_steps import FROM_PLAN, TEST_SET, ExtraSteps, kinds_of, no_plain_values
from khai.harness.cv.plan.gear import gear_class
from khai.harness.cv.plan.gear_work import GearWork, gear_work
from khai.harness.cv.plan.spec import PLAN_VALUES
from khai.harness.cv.rules import RULES
from khai.harness.cv.site import CvConfig
from khai.harness.cv.site_skills import KHAIS_SKILLS, SiteSkills, gear_problems
from khai.harness.skills import SKILL_FILE, SKILLS_ROOT, Skill, load_skill, skill_folders, skill_place
from khai.harness.workflow.compile import Offer
from khai.harness.workflow.documents import read_yaml
from khai.harness.workflow.skill_code import SkillCode
from khai.harness.workflow.skills import SkillFolders, read_cards, read_master
from khai.harness.workflow.words import listed

_YAML = re.compile(r"^( *)```ya?ml[^\n]*\n(.*?)^\1```", re.DOTALL | re.MULTILINE)
_FILE_OF_SKILL = re.compile(r"\$\{skill\.dir\}/([^\s\"',\]}]+)")
_WHERE_SCRIPTS_RUN = {
    GATEWAY_SANDBOX: "its agent runs scripts, so the gateway needs a sandbox for them",
    GPU_SANDBOX: "its agent runs scripts on a worker, so one of them needs OpenShell: khai worker list shows"
    " which ones can run scripts",
}


def check_skills(config: CvConfig, folder: Path | None = None, root: Path = SKILLS_ROOT) -> list[Finding]:
    """What there is to say about the skill in ``folder``, or about each skill in it. None: every
    skill in ``root`` that KHAI does not bring along. ``ValidationError`` when there is no skill, or when a
    skill in ``root`` keeps the gateway from starting."""
    site = SiteSkills.of(config, root)
    if folder is not None:
        folders = _skills_in(folder.resolve())
    else:
        found = site.folders.folders().items()
        folders = [path.resolve() for name, path in found if name not in KHAIS_SKILLS]
    if not folders:
        raise ValidationError(
            "no_skill",
            f"{root} has only the skills that KHAI brings along. Name another one: khai workflow check"
            " <folder>",
        )
    return [line for one in folders for line in _Check(one, site, config).lines()]


def _skills_in(folder: Path) -> list[Path]:
    """The skill in ``folder`` itself with those inside it, or each folder in it: a gateway takes every one of
    them for a skill."""
    if not folder.is_dir():
        raise ValidationError("no_skill", f"There is no folder {folder}")
    if _is_skill(folder):
        every, name = skill_place(folder)
        found = skill_folders(every).items()
        return [path for one, path in found if one == name or one.startswith(f"{name}/")]
    inside = list(SkillFolders(folder).folders().values())
    if not any(map(_is_skill, inside)):
        raise ValidationError(
            "no_skill", f"There is no skill in {folder}. A skill is a folder with a {SKILL_FILE}"
        )
    return inside


def _is_skill(folder: Path) -> bool:
    return any((folder / name).is_file() for name in (SKILL_FILE, CARDS_FILE))


class _Check:
    """The check of one skill."""

    def __init__(self, folder: Path, site: SiteSkills, config: CvConfig) -> None:
        self.folder, self.site, self.config = folder, site, config
        self.root, self.name = skill_place(folder)  # the folder with this skill and those beside it
        self.is_loaded = self.root == site.root.resolve()
        self.is_khais = self.is_loaded and self.name in KHAIS_SKILLS
        every = {**_beside(self.root), **site.folders.folders()}
        self.others = {name: path for name, path in every.items() if path.resolve() != folder}

    def lines(self) -> Iterator[Finding]:
        """Everything that there is to say, file by file."""
        name = self.name
        text, cards = f"{name}/{SKILL_FILE}", f"{name}/{CARDS_FILE}"
        if name in self.others:
            yield Finding(ERROR, name, f"{self.others[name]} has this name already. Choose another one")
        skill, problems = _read(load_skill, self.folder)
        yield from (Finding(ERROR, text, one) for one in problems)
        own, wrong = _read(read_cards, self.folder)
        master, more = _read(read_master, self.folder)
        yield from _found(cards, wrong)
        yield from _found(text, [one for one in more if one not in problems])
        if skill:
            yield Finding(OK, text, "an agent can read it")
            yield from _found(text, _example_problems(skill, own or ()))
        if master and is_pipeline(master):
            yield from self._pipeline(master)
        else:
            yield from self._cards(own or (), skill)
            if master and not (wrong or self.is_khais):
                yield from self._gear(master, own or ())
        if not (master or own or wrong or more or self.is_khais):
            text = f"it has no {CARDS_FILE} and no {READY_FILE}, so it only explains something to an agent"
            yield Finding(NOTE, name, text)
        if not self.is_khais:
            yield self._place(master, own or ())

    def _offer(self, cards: Mapping[str, StepCard], images: Mapping[str, str]) -> Offer:
        """What the site has for the steps ``cards``, which run in these ``images``."""
        return Offer(
            cards=cards,
            fingerprint=str,
            images=images,
            servers=frozenset({*SERVERS.values(), *self.config.servers}),
            code_problem=self._code_problem,
            sandboxes=frozenset({GATEWAY_SANDBOX, GPU_SANDBOX}),
        )

    def _code_problem(self, skill: str, function: str) -> str | None:
        """Why KHAI cannot call a function of a skill: of one beside this skill, or else of the site."""
        beside = SkillFolders(self.root)
        folders = beside if skill in beside.folders() else self.site.folders
        return SkillCode(folders).problem(skill, function)

    # ---- the step cards ------------------------------------------------------------------------------------
    def _cards(self, own: tuple[StepCard, ...], skill: Skill | None) -> Iterator[Finding]:
        cards = {card.uses: card for card in own}
        every = {**self._other_cards, **cards}
        pipelines, all_known = self._pipelines_of(every)
        for card in own:
            using = [one for one in pipelines if card.uses in one.uses]
            row = self._row(card, using if all_known else pipelines, not (using and all_known))
            in_loops = all_known and not (using or self.is_khais)  # a user asks for it in a DEFT loop
            found = [*self._file_problems(card), *_rule_problems(card)]
            if all_known:
                found = [*_format_problems(card, every, using), *found]
            if not self.is_khais:
                found += row.get("why_not", ())
            if in_loops:
                found += self._plan_problems(card)
            yield from _found(card.uses, found)
            if not found:
                yield Finding(OK, card.uses, _what_it_runs(card, row, "pipeline" if using else "user"))
            yield from (Finding(NOTE, card.uses, one) for one in self._notes(card, row))
            if in_loops and skill and not any(_steps_of(skill, card)):
                text = "has no YAML with this step, so the plan supervisor must guess where it goes"
                yield Finding(NOTE, card.uses, f"{SKILL_FILE} {text}")

    def _row(self, card: StepCard, pipelines: Iterable[Pipeline], in_gears: bool) -> Mapping[str, Any]:
        """What a user would be told of the step. ``pipelines``: those that have it, or that may have it.
        Their master skills name its image, or with ``in_gears`` also those of KHAI's gears."""
        images = {name: url for one in pipelines for name, url in one.master.images.items()}
        if in_gears:
            coming = {} if self.is_loaded else dict.fromkeys(self._new_images([card]), "")
            images = {**self.site.images, **coming, **images}
        offer = self._offer({card.uses: card}, images)
        [row] = ExtraSteps([self.name], lambda: offer).catalog()
        return row

    @cached_property
    def _other_cards(self) -> dict[str, StepCard]:
        """Those of all other skills. A skill whose cards are wrong has a check of its own."""
        found = [_read(read_cards, folder)[0] or () for folder in self.others.values()]
        return {card.uses: card for cards in found for card in cards}

    @cached_property
    def _gear_skills(self) -> list[MasterSkill]:
        """The master skills of the gears that the site has, without this skill."""
        found = self.site.folders.masters().values()
        return [one for one in found if one.gear is not None and one.name != self.name]

    @property
    def _gears(self) -> set[str]:
        """The names of these gears."""
        return {one.gear for one in self._gear_skills if one.gear is not None}

    def _pipelines_of(self, every: Mapping[str, StepCard]) -> tuple[list[Pipeline], bool]:
        """The pipelines among the other skills, and whether all of their steps are known. A pipeline says
        where its steps go and what they get. While it is wrong, or names a step that is not there, nobody can
        say which steps are for no pipeline. ``every``: the step cards of the site."""
        found = {folder: _read(read_master, folder) for folder in self.others.values()}
        pipelines = [
            pipeline_in(folder, master, every, self._gears)
            for folder, (master, _) in found.items()
            if master and is_pipeline(master)
        ]
        are_there = all(uses in every for one in pipelines for uses in _named(one))
        are_right = all(one.is_composed or one.steps for one in pipelines)
        return pipelines, are_there and are_right and not any(problems for _, problems in found.values())

    def _plan_problems(self, card: StepCard) -> Iterator[str]:
        """What a card of the site reads of the plan, though no Data Gear has it or no such step may read
        it."""
        unreadable = no_plain_values(card)
        for one in dict.fromkeys(references(card.body)):
            if one.source != "plan":
                continue
            if one.path in TEST_SET:
                yield f"it reads the test set ({one}), which only the score at the end may do"
            elif one.path[0] not in PLAN_VALUES:
                closest = _closest(one.path[0], PLAN_VALUES, "${{plan.{}}}")
                yield f"it needs {one}, but a plan has no such value.{closest}"
            elif one in unreadable:
                yield unreadable[one]

    def _file_problems(self, card: StepCard) -> Iterator[str]:
        """The files of the skill that the card names, and that are not there."""
        for name in dict.fromkeys(_FILE_OF_SKILL.findall(str(card.body["task"]))):
            if "${" not in name and not (self.folder / name).exists():
                yield f"the skill has no file {name}"

    def _notes(self, card: StepCard, row: Mapping[str, Any]) -> Iterator[str]:
        """What else has to be there for the step, and what no file can show."""
        if servers := row.get("servers"):
            yield needs_servers(servers)
        if sandbox := card.body["requirements"].get("sandbox"):
            yield _WHERE_SCRIPTS_RUN[sandbox]

    # ---- a pipeline ----------------------------------------------------------------------------------------
    def _pipeline(self, master: MasterSkill) -> Iterator[Finding]:
        """Whether plans can use this pipeline."""
        name, cards = self.name, self._other_cards
        pipeline = pipeline_in(self.folder, master, cards, self._gears)
        used = _skills_of(pipeline, self.others)
        if wrong := [skill for skill in used if self._has_wrong_cards(skill)]:
            text = f"it uses {listed(wrong)}, whose {CARDS_FILE} is wrong. Repair that first"
            yield Finding(ERROR, name, text)
            return
        found = why_not(pipeline, self._offer(cards, {}))  # its images are its own
        yield from _found(name, found)
        if not found:
            yield Finding(OK, name, _what_it_asks(pipeline))
            images = ", ".join(f"{one} is {url}" for one, url in master.images.items())
            yield from [Finding(OK, name, f"its images: {images}")] if images else []

    # ---- a gear --------------------------------------------------------------------------------------------
    def _gear(self, master: MasterSkill, own: tuple[StepCard, ...]) -> Iterator[Finding]:
        """Whether a plan can have this gear next to those of the site. ``own``: its step cards."""
        cards = {**self._other_cards, **{card.uses: card for card in own}}
        name, folders = self.name, SkillFolders(self.root)
        found = [] if self.is_loaded else list(gear_problems([*self._gear_skills, master]))
        if master.gear in self._gears:
            found.append(f"another skill has the gear {master.gear} already. Choose another name")
        made, wrong = _read(lambda _: gear_class(SkillCode(folders), master), self.folder)
        found += wrong
        asks = made is not None and made.questions is None
        work, wrong = _read(lambda _: gear_work(folders, master, cards, asks), self.folder)
        found += wrong
        yield from _found(name, found)
        if not found:
            text = f"the gear {master.gear}, for after the DEFT loop. {_what_it_does(work, asks)}"
            yield Finding(OK, name, text)

    def _has_wrong_cards(self, skill: str) -> bool:
        return skill in self.others and bool(_read(read_cards, self.others[skill])[1])

    # ---- the place of the skill ----------------------------------------------------------------------------
    def _place(self, master: MasterSkill | None, own: Iterable[StepCard]) -> Finding:
        """Whether the gateway loads the skill, and what there is to do before a plan can use it."""
        name, root = self.name, self.site.root
        todo = []
        if not self.is_loaded:
            beside = []
            if master and is_pipeline(master):
                pipeline = pipeline_in(self.folder, master, self._other_cards, self._gears)
                skills = _skills_of(pipeline, self.others)
                beside = [one for one in skills if one in self.others and self._is_beside(one)]
            together = f", together with {listed(beside)}" if beside else ""
            place = (root / name).parent
            todo.append(f"the gateway does not load this skill yet. Copy its folder to {place}{together}")
        pipelines, _ = self._pipelines_of({**self._other_cards, **{card.uses: card for card in own}})
        asked = [card for card in own if not any(card.uses in one.uses for one in pipelines)]
        if images := self._new_images(asked):
            line = ", ".join(f"{image}: <its address>" for image in images)
            todo.append(in_front_matter(root, f"images: {{{line}}}"))
        if todo:
            return Finding(NOTE, name, f"{'. '.join(todo)}. Then check it again")
        return Finding(OK, name, "the gateway loads this skill when it starts")

    def _is_beside(self, skill: str) -> bool:
        return skill_place(self.others[skill].resolve())[0] == self.root

    def _new_images(self, own: Iterable[StepCard]) -> list[str]:
        """The images of the cards that the gears of the site do not have."""
        return sorted({card.body["task"].get("image") for card in own} - {None, *self.site.images})


# ---- helpers -----------------------------------------------------------------------------------------------
def _beside(root: Path) -> dict[str, Path]:
    """The skills in the same folder. An admin copies them together with this one."""
    folders = SkillFolders(root).folders()
    files = (SKILL_FILE, CARDS_FILE)
    return {
        name: path for name, path in folders.items() if any(os.access(path / one, os.R_OK) for one in files)
    }


def _read(read: Any, folder: Path) -> tuple[Any, list[str]]:
    """What ``read`` finds in the folder, or None and what is wrong."""
    try:
        return read(folder), []
    except ValidationError as error:
        return None, list(error.detail.get("problems") or [error.message])


def _found(about: str, problems: Iterable[str]) -> Iterator[Finding]:
    return (Finding(ERROR, about, one) for one in dict.fromkeys(problems))


def _rule_problems(card: StepCard) -> Iterator[str]:
    """A name of a rule that KHAI does not know. The step would run, but KHAI would not see what it does."""
    named = card.body["task"].get("rule")
    if named is not None and named not in RULES:
        yield f"KHAI knows no rule {named}.{_closest(named, RULES)} Leave the line out for a rule of your own"


def _what_it_runs(card: StepCard, row: Mapping[str, Any], who: str) -> str:
    """The step in one line: what a plan would do with it. ``who``: the one that gives the settings."""
    kinds = {
        StepType.DOCKER: f"runs a program in the image {row.get('image')}",
        StepType.AGENT: "an agent does it",
        StepType.CODE: f"calls {card.body['task'].get('function')} inside KHAI",
    }
    details = [_setting(name, rule, who) for name, rule in row["settings"].items()]
    gpus = {0: "no GPU", 1: "1 GPU", GPUS_OF_PLAN: "as many GPUs as the plan gets"}
    details.append(gpus.get(row["gpus"], f"{row['gpus']} GPUs"))
    return f"{kinds[card.type]} ({'; '.join(details)})"


def _setting(name: str, rule: Mapping[str, Any], who: str) -> str:
    """A setting with its default as the card writes it, or who has to give it."""
    if rule.get("needs_value"):
        return f"the {who} has to give {name}"
    default = rule.get("default")
    return f"{name} {default if isinstance(default, str) else json.dumps(default)}"


def _what_it_asks(pipeline: Pipeline) -> str:
    """The pipeline in one line."""
    how = "the plan supervisor writes its workflow file from" if pipeline.is_composed else "runs"
    return f"{how} {listed(pipeline.uses)}. {_questions(pipeline.asks)}"


def _what_it_does(work: GearWork, asks: bool) -> str:
    """A gear in one line. ``asks``: whether its files say what the user is asked."""
    how = "The plan supervisor writes its workflow file from" if work.file is None else "It runs"
    asked = _questions(work.asks) if asks else "Its Python code says what the user is asked"
    return f"{how} {listed(work.steps)}. {asked}"


def _questions(asks: Mapping[str, Mapping[str, Any]]) -> str:
    """What the user is asked, in one sentence."""
    needed = [name for name, rule in asks.items() if rule["required"] and rule.get("default") is None]
    more = [name for name in asks if name not in needed]
    said = [f"has to give {listed(needed)}"] if needed else []
    said += [f"can give {listed(more)}"] if more else []
    return f"The user {', and '.join(said) or 'is asked nothing'}"


def _skills_of(pipeline: Pipeline, known: Collection[str]) -> list[str]:
    """The skills that the steps of the pipeline are from. ``known``: the names of the other skills."""
    names = (skill_names(uses) for uses in _named(pipeline))
    return list(dict.fromkeys(next((one for one in each if one in known), each[-1]) for each in names))


def _named(pipeline: Pipeline) -> Iterator[str]:
    """The step cards that the pipeline names, also those that are not there."""
    if pipeline.is_composed or file_problems(pipeline.document or {}):
        yield from pipeline.uses
    else:
        yield from (step.uses for _, step in every_step(pipeline.file("plan-check")))


def _format_problems(
    card: StepCard, every: Mapping[str, StepCard], pipelines: Iterable[Pipeline]
) -> Iterator[str]:
    """Formats that nobody gives or takes, most likely because a name is misspelled. ``every``: the step cards
    of the site, this one included: in a loop, a step can read what it gave in the round before.
    ``pipelines``: those that use the card. A user can give what they ask for."""
    asked = {rule["format"] for one in pipelines for rule in one.asks.values() if "format" in rule}
    given = kinds_of(every.values()) | FROM_PLAN | asked
    for name, rule in card.inputs.items():
        kind = rule.get("format")
        if kind and kind not in given:
            yield f"its input {name} takes {kind}, but no step gives that.{_closest(kind, given)}"
    taken = {rule["format"] for one in every.values() for rule in one.inputs.values() if "format" in rule}
    for name, rule in card.outputs.items():
        kind = rule.get("format")
        if kind and kind not in taken and kind not in formats() and (closest := _closest(kind, formats())):
            yield f"its output {name} has the format {kind}, but no step takes that.{closest}"
    for uses in card.body["after"]:
        if uses not in every:
            yield f"it comes after {uses}, but there is no such step.{_closest(uses, every)}"


def _closest(name: str, known: Iterable[str], shown: str = "{}") -> str:
    found = get_close_matches(name, list(known), n=1, cutoff=0.75)
    return f" Do you mean {shown.format(found[0])}?" if found else ""


# ---- the example in SKILL.md -------------------------------------------------------------------------------
def _steps_of(skill: Skill, card: StepCard) -> Iterator[tuple[Mapping[str, Any], Any]]:
    """The steps in the YAML of ``SKILL.md`` that use the card, each with the whole block that it is in."""
    for _, text in _YAML.findall(skill.instructions):
        try:
            block = read_yaml(dedent(text), SKILL_FILE)
        except ValidationError:
            continue  # it shows something else, or only a part of a file
        yield from ((step, block) for step in _steps_in(block) if step["uses"] == card.uses)


def _steps_in(value: Any) -> Iterator[Mapping[str, Any]]:
    if isinstance(value, Mapping):
        if isinstance(value.get("uses"), str):
            yield value
        for one in value.values():
            yield from _steps_in(one)
    elif isinstance(value, list):
        for one in value:
            yield from _steps_in(one)


def _example_problems(skill: Skill, cards: Iterable[StepCard]) -> Iterator[str]:
    """Where the YAML in ``SKILL.md`` does not fit the step card. The plan supervisor copies it."""
    for card in cards:
        needed = {name for name, rule in card.inputs.items() if rule["required"] is True}
        for step, block in _steps_of(skill, card):
            inputs, settings = step.get("inputs") or {}, step.get("with") or {}
            for name in inputs:
                if name not in card.inputs:
                    yield f"its YAML gives {card.uses} the input {name}. The card has {_and(card.inputs)}"
            for name in sorted(needed - set(inputs)):
                yield f"its YAML gives {card.uses} no input {name}"
            for name in settings:
                if name not in card.params and not card.body["params_from"]:
                    yield f"its YAML gives {card.uses} the setting {name}. The card has {_and(card.params)}"
            yield from _reference_problems(step, block, card)


def _reference_problems(step: Mapping[str, Any], block: Any, card: StepCard) -> Iterator[str]:
    """The references of the ``block``: those that no workflow file can have, and those that read something
    of the ``step`` that it does not give."""
    if wrong := reference_problems(block):
        yield from (f"its YAML: {text}" for text in wrong)
        return
    for one in references(block):
        what, *name = one.path[1:] or ("",)
        if one.source not in FILE_SOURCES:
            yield f"its YAML has {one}, but that is only for a step card"
        elif (one.source, one.path[:1]) != ("steps", (step.get("id"),)):
            continue  # it reads another step, which has a card of its own
        elif what != "outputs" or not name or name[0] not in card.outputs:
            yield f"its YAML reads {one}. The card has the outputs {_and(card.outputs)}"


def _and(names: Iterable[str]) -> str:
    return ", ".join(names) or "none"


__all__ = ["check_skills"]
