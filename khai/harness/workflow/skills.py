# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The folders with the skills whose steps a workflow can use.

A skill with steps has its step cards in ``skill.yaml``, beside the ``SKILL.md`` for the AI. The compile step
reads the cards. The engine needs the skill's other files when they are what runs: the scripts of a
``command:`` and the instructions of an agent step. A fingerprint says whether they are still the files that
the plan was compiled with.
"""

from collections.abc import Mapping
from pathlib import Path

from khai.core.cv.validation import digest, file_sha256
from khai.core.errors import ValidationError
from khai.core.workflow.cards import StepCard, parse_cards
from khai.core.workflow.names import CARDS_FILE, Cause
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
            for folder in sorted(
                path for path in root.iterdir() if path.is_dir() and not _ignored(path.name)
            ):
                if folder.name in found:
                    raise ValidationError(
                        "invalid_step_card",
                        f"Two skills have the name {folder.name}: {found[folder.name]} and {folder}",
                    )
                found[folder.name] = folder
        return found

    def cards(self) -> dict[str, StepCard]:
        """Every step card by the name that a workflow uses, read anew. ``ValidationError``
        (``invalid_step_card``) for a wrong card or two skills with one name."""
        return {card.uses: card for folder in self.folders().values() for card in read_cards(folder)}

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
            folder = root / skill
            if folder.is_dir():
                paths = {path.relative_to(folder): path for path in sorted(folder.rglob("*"))}
                return {
                    inside.as_posix(): path
                    for inside, path in paths.items()
                    if path.is_file() and not any(_ignored(part) for part in inside.parts)
                }
        raise StepFailed(Cause.BAD_REQUEST, f"This site has no skill {skill}", {"skill": skill})


def read_cards(folder: Path) -> tuple[StepCard, ...]:
    """The step cards of the skill in ``folder``; none when it has no ``skill.yaml``. ``ValidationError``
    (``invalid_step_card``) for a wrong one."""
    file, name = folder / CARDS_FILE, f"{folder.name}/{CARDS_FILE}"
    return parse_cards(read_yaml(_text(file, name), name), folder.name) if file.is_file() else ()


def _text(file: Path, name: str) -> str:
    try:
        return file.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise ValidationError("invalid_step_card", f"{name} is not UTF-8 text") from None


def _fingerprint(files: Mapping[str, Path]) -> str:
    return digest({name: file_sha256(path) for name, path in files.items()})


def _ignored(name: str) -> bool:
    return name.startswith(".") or name == "__pycache__"


__all__ = ["SkillFolders", "read_cards"]
