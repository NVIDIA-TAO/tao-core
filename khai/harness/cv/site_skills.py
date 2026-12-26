# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The skills and the images of a site: KHAI's own, and what the site adds to them.

The admin names both in the site file (``site.json``), so a new step for a workflow needs no change of KHAI::

    "skills": {"extra": ["my-skills"]},
    "images": {"label_check": "registry.example.com/label-check@sha256:<digest>"}

A skill is a folder in one of these folders, as in ``khai/skills``. A site adds, and never replaces: neither a
skill nor an image can have a name that KHAI uses itself, because KHAI's own workflows count on what is there.
Everything is read when the gateway starts.
"""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

from khai.core.errors import ValidationError
from khai.harness.cv.site import CvConfig
from khai.harness.skills import SKILL_FILE, SKILLS_ROOT
from khai.harness.workflow.skills import SkillFolders


@dataclass(frozen=True)
class SiteSkills:
    """``folders``: every skill. ``own``: the names of those that the site has added. ``images``: every image
    by the name that a step card uses, with its digest."""

    folders: SkillFolders
    own: frozenset[str]
    images: Mapping[str, str]

    @classmethod
    def of(cls, config: CvConfig) -> "SiteSkills":
        """The skills and the images of the site that ``config`` describes. ``ValidationError``
        (``invalid_config``) names every setting that cannot be right."""
        images = config.gear_execution.images if config.gear_execution else {}
        if found := [*_folder_problems(config), *_image_problems(config.images, images)]:
            raise ValidationError(
                "invalid_config", f"{config.site}: {'; '.join(found)}", {"path": str(config.site)}
            )
        own = SkillFolders(*config.skill_folders)
        return cls(
            SkillFolders(SKILLS_ROOT, *config.skill_folders),
            frozenset(own.folders()),
            {**images, **config.images},
        )

    def own_folders(self) -> list[Path]:
        """The folder of each skill that the site has added."""
        return [folder for name, folder in self.folders.folders().items() if name in self.own]


def _folder_problems(config: CvConfig) -> Iterator[str]:
    for folder in config.skill_folders:
        if not folder.is_dir():
            yield f"skills.extra names {folder}, but the gateway sees no such folder"
        elif (folder / SKILL_FILE).is_file():
            yield f"skills.extra names {folder}, which is a skill. Name the folder that it is in"
        elif problem := open_to_agents(folder, config):
            yield f"skills.extra names {folder}, but {problem}"


def open_to_agents(folder: Path, config: CvConfig) -> str | None:
    """Why the site cannot have skills in ``folder``: the scripts of an agent could change what they run."""
    if not folder.resolve().is_relative_to(config.derived):
        return None
    return f"agents' scripts may change what is in {config.derived}. Put the skills into another folder"


def _image_problems(added: Mapping[str, str], images: Mapping[str, str]) -> Iterator[str]:
    for name in added.keys() & images.keys():
        yield f"images.{name} has the name of an image of KHAI. Choose another name"


__all__ = ["SiteSkills", "open_to_agents"]
