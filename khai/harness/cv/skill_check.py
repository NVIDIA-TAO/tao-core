# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check a skill before a gateway loads it, for ``khai workflow check``.

A gateway reads the skills of its site when it starts, and does not start when one is wrong. Other mistakes,
such as a misspelled format, only show when a user asks for the step. ``check_skills`` finds both before that.
It reads the files of the skill and the site file, and starts nothing. It asks no worker, no server and no
registry, so a note says what somebody has to look after there.
"""

import json
import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from difflib import get_close_matches
from pathlib import Path
from textwrap import dedent
from typing import Any

from khai.core.errors import ValidationError
from khai.core.workflow.cards import GATEWAY_SANDBOX, GPU_SANDBOX, GPUS_OF_PLAN, StepCard
from khai.core.workflow.names import CARDS_FILE, StepType
from khai.core.workflow.references import FILE_SOURCES, reference_problems, references
from khai.harness.cv.formats import formats
from khai.harness.cv.methods import SERVERS
from khai.harness.cv.plan.extra_steps import FROM_PLAN, TEST_SET, ExtraSteps, kinds_of
from khai.harness.cv.plan.spec import PLAN_VALUES
from khai.harness.cv.site import WORKFLOWS, CvConfig
from khai.harness.cv.site_skills import SiteSkills, open_to_agents
from khai.harness.skills import SKILL_FILE, SKILLS_ROOT, Skill, load_skill
from khai.harness.workflow.compile import Offer
from khai.harness.workflow.documents import read_yaml
from khai.harness.workflow.skills import SkillFolders, read_cards

OK, NOTE, ERROR = "ok", "note", "error"
_YAML = re.compile(r"^( *)```ya?ml[^\n]*\n(.*?)^\1```", re.DOTALL | re.MULTILINE)
_FILE_OF_SKILL = re.compile(r"\$\{skill\.dir\}/([^\s\"',\]}]+)")
_WHERE_SCRIPTS_RUN = {
    GATEWAY_SANDBOX: "its agent runs scripts, so the gateway needs a sandbox for them",
    GPU_SANDBOX: "its agent runs scripts on a worker, so one has to allow that: KHAI_AGENT_SANDBOXES=true"
    " at its setup",
}


@dataclass(frozen=True)
class Finding:
    """One line of the answer. ``level``: ``ok``, ``note`` (a thing to know) or ``error`` (a gateway or a plan
    would refuse it). ``about``: the file or the step card that it is about."""

    level: str
    about: str
    text: str


def check_skills(config: CvConfig, folder: Path | None = None) -> list[Finding]:
    """What there is to say about the skill in ``folder``, or about each skill in it. None: every skill that
    the site of ``config`` adds. ``ValidationError`` when there is no skill, or the site file is wrong."""
    site = SiteSkills.of(config)
    folders = site.own_folders() if folder is None else _skills_in(folder.resolve())
    if not folders:
        raise ValidationError(
            "no_skill",
            f"{config.site} names no folder with skills of the site. Name one: khai workflow check <folder>",
        )
    return [line for one in folders for line in _Check(one, site, config).lines()]


def _skills_in(folder: Path) -> list[Path]:
    """The skill in ``folder`` itself, or each folder in it: a gateway takes every one of them for a skill."""
    if not folder.is_dir():
        raise ValidationError("no_skill", f"There is no folder {folder}")
    if _is_skill(folder):
        return [folder]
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
        self.is_khais = folder.is_relative_to(SKILLS_ROOT)
        self.is_loaded = self.is_khais or folder.parent in [one.resolve() for one in config.skill_folders]
        self.others = {
            name: path for name, path in site.folders.folders().items() if path.resolve() != folder
        }

    def lines(self) -> Iterator[Finding]:
        """Everything that there is to say, file by file."""
        name = self.folder.name
        text, cards = f"{name}/{SKILL_FILE}", f"{name}/{CARDS_FILE}"
        if name in self.others:
            yield Finding(ERROR, name, f"{self.others[name]} has this name already. Choose another one")
        skill, problems = _read(load_skill, self.folder)
        yield from (Finding(ERROR, text, one) for one in problems)
        own, problems = _read(read_cards, self.folder)
        yield from (Finding(ERROR, cards, one) for one in problems)
        if skill:
            yield Finding(OK, text, "an agent can read it")
            yield from _found(text, _example_problems(skill, own or ()))
        if own == () and not self.is_khais:
            yield Finding(NOTE, name, f"it has no {CARDS_FILE}, so it only explains something to an agent")
        if own:
            yield from self._cards(own, skill)
        if not self.is_khais:
            yield self._site_file(own or ())

    # ---- the step cards ------------------------------------------------------------------------------------
    def _cards(self, own: tuple[StepCard, ...], skill: Skill | None) -> Iterator[Finding]:
        cards = {card.uses: card for card in own}
        every = {**self._other_cards(), **cards}
        coming = {} if self.is_loaded else dict.fromkeys(self._new_images(own), "")
        offer = Offer(
            cards=cards,
            fingerprint=str,
            images={**self.site.images, **coming},
            servers=frozenset(SERVERS.values()),
            rules=_rules(),
            sandboxes=frozenset({GATEWAY_SANDBOX, GPU_SANDBOX}),
        )
        rows = {row["uses"]: row for row in ExtraSteps([self.folder.name], lambda: offer).catalog()}
        for card in own:
            row = rows[card.uses]
            found = [*_format_problems(card, every), *self._file_problems(card)]
            if not self.is_khais:
                found += [*row.get("why_not", ()), *self._plan_problems(card)]
            yield from _found(card.uses, found)
            if not found:
                yield Finding(OK, card.uses, _what_it_runs(card, row))
            yield from (Finding(NOTE, card.uses, one) for one in self._notes(card, row, skill))

    def _other_cards(self) -> dict[str, StepCard]:
        """Those of all other skills. A skill whose cards are wrong has a check of its own."""
        found = [_read(read_cards, folder)[0] or () for folder in self.others.values()]
        return {card.uses: card for cards in found for card in cards}

    def _plan_problems(self, card: StepCard) -> Iterator[str]:
        """What a card of the site reads of the plan, though no Data Gear has it or no such step may read
        it."""
        for one in dict.fromkeys(references(card.body)):
            if one.source != "plan":
                continue
            if one.path in TEST_SET:
                yield f"it reads the test set ({one}), which only the score at the end may do"
            elif one.path[0] not in PLAN_VALUES:
                closest = _closest(one.path[0], PLAN_VALUES, "${{plan.{}}}")
                yield f"it needs {one}, but a plan has no such value.{closest}"

    def _file_problems(self, card: StepCard) -> Iterator[str]:
        """The files of the skill that the card names, and that are not there."""
        for name in dict.fromkeys(_FILE_OF_SKILL.findall(str(card.body["task"]))):
            if "${" not in name and not (self.folder / name).exists():
                yield f"the skill has no file {name}"

    def _notes(self, card: StepCard, row: Mapping[str, Any], skill: Skill | None) -> Iterator[str]:
        """What else has to be there for the step, and what no file can show."""
        image = row.get("image")
        if image in self.config.images:
            repository = self.config.images[image].partition("@")[0]
            yield f"each worker has to allow its image: KHAI_ALLOWED_IMAGES={repository} at its setup"
        if servers := row.get("servers"):
            yield f"it calls {', '.join(servers)}, so the gateway needs that in its settings (/model)"
        if sandbox := card.body["requirements"].get("sandbox"):
            yield _WHERE_SCRIPTS_RUN[sandbox]
        if skill and not self.is_khais and not any(_steps_of(skill, card)):
            yield f"{SKILL_FILE} has no YAML with this step, so the plan supervisor must guess where it goes"

    # ---- the site file -------------------------------------------------------------------------------------
    def _site_file(self, own: tuple[StepCard, ...]) -> Finding:
        """Whether the gateway of the site loads the skill, and what to write in the site file if not."""
        file, parent = self.config.site, self.folder.parent
        if problem := open_to_agents(parent, self.config):
            return Finding(ERROR, file.name, f"the gateway does not load this skill: {problem}")
        if self.is_loaded:
            return Finding(OK, file.name, "the gateway loads this skill when it starts")
        base = file.parent.resolve()
        shown = parent.relative_to(base) if parent.is_relative_to(base) else parent
        lines = [] if self.config.plans == WORKFLOWS else [f'"plans": "{WORKFLOWS}"']
        lines.append(f'"skills": {{"extra": ["{shown}"]}}')
        if images := self._new_images(own):
            named = ", ".join(f'"{name}": "<its repository>@sha256:<its digest>"' for name in images)
            lines.append(f'"images": {{{named}}}')
        text = f"the gateway does not load this skill yet. Write in {file}: {', '.join(lines)}."
        return Finding(NOTE, file.name, f"{text} Then check it again")

    def _new_images(self, own: tuple[StepCard, ...]) -> list[str]:
        """The images of the cards that the site does not have."""
        return sorted({card.body["task"].get("image") for card in own} - {None, *self.site.images})


# ---- helpers -----------------------------------------------------------------------------------------------
def _read(read: Any, folder: Path) -> tuple[Any, list[str]]:
    """What ``read`` finds in the folder, or None and what is wrong."""
    try:
        return read(folder), []
    except ValidationError as error:
        return None, list(error.detail.get("problems") or [error.message])


def _found(about: str, problems: Iterable[str]) -> Iterator[Finding]:
    return (Finding(ERROR, about, one) for one in dict.fromkeys(problems))


def _rules() -> frozenset[str]:
    """The fixed rules that KHAI has: those that its own step cards run."""
    cards = SkillFolders(SKILLS_ROOT).cards().values()
    return frozenset(card.body["task"]["function"] for card in cards if card.type is StepType.CODE)


def _what_it_runs(card: StepCard, row: Mapping[str, Any]) -> str:
    """The step in one line: what a plan would do with it."""
    kinds = {
        StepType.DOCKER: f"runs a program in the image {row.get('image')}",
        StepType.AGENT: "an agent does it",
        StepType.CODE: f"runs the rule {card.body['task'].get('function')} of KHAI",
    }
    details = [
        f"the user has to give {name}" if rule.get("needs_value") else f"{name} {_plain(rule.get('default'))}"
        for name, rule in row["settings"].items()
    ]
    gpus = {0: "no GPU", 1: "1 GPU", GPUS_OF_PLAN: "as many GPUs as the plan gets"}
    details.append(gpus.get(row["gpus"], f"{row['gpus']} GPUs"))
    return f"{kinds[card.type]} ({'; '.join(details)})"


def _plain(value: Any) -> str:
    """A default as the card writes it."""
    return value if isinstance(value, str) else json.dumps(value)


def _format_problems(card: StepCard, every: Mapping[str, StepCard]) -> Iterator[str]:
    """Formats that nobody gives or takes, most likely because a name is misspelled. ``every``: the step cards
    of the site, this one included: in a loop, a step can read what it gave in the round before."""
    given = kinds_of(every.values()) | FROM_PLAN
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


__all__ = ["ERROR", "Finding", "NOTE", "OK", "check_skills"]
