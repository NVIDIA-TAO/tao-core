# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The folders with the skills whose steps a workflow can use.

A skill with steps has its step cards in ``skill.yaml``, beside the ``SKILL.md`` for the AI. The compile step
reads the cards. The engine needs the skill's other files when they are what runs: the scripts of a
``command:`` and the instructions of an agent step. A fingerprint says whether they are still the files that
the plan was compiled with.

The steps of a gear are in the folder of its master skill. Their names have both folders: ``data-gear/mine``
(``khai.harness.skills``).

A master skill puts the steps of other skills together. What KHAI has to know of it is in the front matter of
its ``SKILL.md`` (``khai.core.workflow.masters``), and ``workflow.yaml`` beside it is the workflow file.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from khai.core.cv.validation import digest, file_sha256
from khai.core.errors import ValidationError
from khai.core.workflow.cards import StepCard, parse_cards
from khai.core.workflow.masters import INVALID_MASTER, MasterSkill, is_master, parse_master
from khai.core.workflow.names import CARDS_FILE, READY_FILE, Cause, skill_names
from khai.harness.skills import front_matter, skill_files, skill_folders, skill_place
from khai.harness.workflow.documents import read_yaml
from khai.harness.workflow.steps import StepFailed


class SkillFolders:
    """The skills below ``roots``: KHAI's own and those that a site adds. Two of them never share a name, so a
    site cannot replace a skill of KHAI by accident."""

    def __init__(self, *roots: Path) -> None:
        self.roots = roots

    def folders(self) -> dict[str, Path]:
        """The folder of each skill by its name. ``ValidationError`` (``invalid_step_card``) when two share
        one."""
        found: dict[str, Path] = {}
        for root in self.roots:
            for name, folder in skill_folders(root).items():
                if name in found:
                    raise ValidationError(
                        "invalid_step_card", f"Two skills have the name {name}: {found[name]} and {folder}"
                    )
                found[name] = folder
        return found

    def skill_of(self, uses: str) -> str:
        """The skill whose step card has the name ``uses``. ``StepFailed`` (``bad_request``) when there is no
        such skill any more."""
        folders = self.folders()
        found = next((name for name in skill_names(uses) if name in folders), None)
        if found is None:
            raise StepFailed(Cause.BAD_REQUEST, f"This site has no skill for the step {uses}", {"uses": uses})
        return found

    def cards(self) -> dict[str, StepCard]:
        """Every step card by the name that a workflow uses, read anew. ``ValidationError``
        (``invalid_step_card``) for a wrong card, or two skills or two steps with one name."""
        found: dict[str, StepCard] = {}
        for card in (card for folder in self.folders().values() for card in read_cards(folder)):
            if card.uses in found:  # a step of a master skill, and a skill inside it
                skills = f"{found[card.uses].skill} and {card.skill}"
                raise ValidationError(
                    "invalid_step_card",
                    f"The skills {skills} both have a step card with the name {card.uses}",
                )
            found[card.uses] = card
        return found

    def masters(self) -> dict[str, MasterSkill]:
        """Each master skill by its name, read anew. ``ValidationError`` (``invalid_master_skill``) for a
        wrong one."""
        found = map(read_master, self.folders().values())
        return {one.name: one for one in found if one is not None}

    def fingerprint(self, skill: str) -> str:
        """The fingerprint of all files of ``skill``."""
        return _fingerprint(self._files(skill))

    def files(self, skill: Mapping[str, str], name: str) -> dict[str, Path]:
        """The files of the skill ``name`` by their path in its folder. ``skill``: what the compiled file says
        of it. ``StepFailed`` (``bad_request``) when the files have changed since then."""
        files = self._files(name)
        if _fingerprint(files) != skill["fingerprint"]:
            raise StepFailed(
                Cause.BAD_REQUEST,
                f"The files of the skill {name} are not the ones that this workflow was compiled with."
                " Compile the workflow again",
                {"skill": name},
            )
        return files

    def _files(self, skill: str) -> dict[str, Path]:
        for root in self.roots:
            if (root / skill).is_dir():
                return skill_files(root / skill)
        raise StepFailed(Cause.BAD_REQUEST, f"This site has no skill {skill}", {"skill": skill})


def read_cards(folder: Path) -> tuple[StepCard, ...]:
    """The step cards of the skill in ``folder``; none when it has no ``skill.yaml``.
    ``ValidationError`` (``invalid_step_card``) for a wrong one."""
    document = _document(folder / CARDS_FILE)
    return () if document is _NO_FILE else parse_cards(document, skill_place(folder)[1])


def read_master(folder: Path) -> MasterSkill | None:
    """The master skill in ``folder``; None when the skill there is no master skill. ``ValidationError``
    (``invalid_master_skill``) for a wrong one."""
    meta, has_workflow = front_matter(folder), (folder / READY_FILE).is_file()
    if not is_master(meta, has_workflow):
        return None
    _, name = skill_place(folder)
    if "/" in name:
        raise ValidationError(
            INVALID_MASTER,
            f"{name} is a master skill inside another skill. Put its folder beside that one",
        )
    return parse_master(meta, has_workflow)


def read_ready_file(folder: Path) -> Any:
    """What the ready workflow file of the skill in ``folder`` holds; None when it has none.
    ``ValidationError`` when it is no YAML. Whether it is a right workflow file is not checked."""
    document = _document(folder / READY_FILE)
    return None if document is _NO_FILE else document


_NO_FILE = object()


def _document(file: Path) -> Any:
    """What a YAML file of a skill holds, which can also be nothing."""
    name = f"{file.parent.name}/{file.name}"
    if not file.is_file():
        return _NO_FILE
    try:
        return read_yaml(file.read_text(encoding="utf-8"), name)
    except UnicodeDecodeError:
        raise ValidationError("invalid_step_card", f"{name} is not UTF-8 text") from None


def _fingerprint(files: Mapping[str, Path]) -> str:
    return digest({name: file_sha256(path) for name, path in files.items()})


__all__ = ["SkillFolders", "read_cards", "read_master", "read_ready_file"]
