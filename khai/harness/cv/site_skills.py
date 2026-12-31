# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The skills of a site, and the images and the models that their front matter names.

Every skill is a folder in ``khai/skills``, KHAI's own and those that somebody has added there. A step card
says in which image its step runs, by a short name. The master skill that puts the steps together has the full
address of that image in the front matter of its ``SKILL.md`` (``khai.core.workflow.masters``)::

    images:
      pytorch: ghcr.io/nvidia-tao/tao-pytorch:v1.0
      my_pytorch: registry.example.com/my-pytorch:v2
    models: {segformer: my_pytorch}

A pipeline has its own images. The gears of a plan share theirs, because one step card can be part of several
gears: ``data-gear/train`` trains in the Data Gear and in a search. So their master skills have to agree on
the address of each name, and on the image of each model. The models come out of these images
(``cv/site_models.py``).

Everything is read when the gateway starts.
"""

from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from khai.core.errors import ValidationError
from khai.core.workflow.masters import INVALID_MASTER, MasterSkill
from khai.core.workflow.problems import refuse
from khai.harness.cv.pipelines.pipeline import is_pipeline
from khai.harness.cv.plan.review import REVIEW_SKILL
from khai.harness.cv.site import CvConfig
from khai.harness.skills import SKILL_FILE, SKILLS_ROOT
from khai.harness.workflow.skills import SkillFolders

# The skills with the steps of KHAI's own gears. A plan has them when its work needs them, so no user asks
_OF_KHAI = frozenset(
    {
        "data-gear/analyze",
        "data-gear/data",
        "data-gear/evaluate",
        "data-gear/generate",
        "data-gear/groups",
        "data-gear/keep-best",
        "data-gear/mine",
        "data-gear/route",
        "data-gear/train",
        REVIEW_SKILL,
        "hpo-gear/propose",
        "model-gear/build-plugin",
        "model-gear/compile",
        "model-gear/edit-graph",
        "model-gear/evaluate",
        "model-gear/export",
        "model-gear/measure",
        "model-gear/profile-engine",
        "model-gear/profile-kernels",
        "model-gear/quantize",
        "model-gear/run-engine",
    }
)
# Every skill that KHAI brings along: also the gears themselves, and those that only explain something
KHAIS_SKILLS = _OF_KHAI | {
    "data-gear",
    "hpo-gear",
    "model-gear",
    "model-gear/cuda",
    "model-gear/ncu",
    "model-gear/nsys",
    "model-gear/platforms",
    "model-gear/read-model",
    "model-gear/tensorrt",
    "next-gear",
    "plan-command",
    "run-code",
    "workflow-yaml",
}


@dataclass(frozen=True)
class SiteSkills:
    """``folders``: every skill. ``own``: the names of those with steps that are not of KHAI's own gears, so a
    user can ask for one. ``images``: the images of the gears, by the name that a step card uses. ``models``:
    the models that these images bring along, each by its id with the name of its image.
    ``khai_images``: those of ``images`` in which KHAI's own gears run, whose program is ``khai-op``."""

    folders: SkillFolders
    own: frozenset[str]
    images: Mapping[str, str]
    models: Mapping[str, str]
    khai_images: Mapping[str, str]

    @classmethod
    def of(cls, config: CvConfig, root: Path = SKILLS_ROOT) -> "SiteSkills":
        """The skills in ``root`` for the site that ``config`` describes. ``ValidationError``
        (``invalid_master_skill`` or ``invalid_config``) names everything that cannot be right."""
        if problem := open_to_agents(root, config):
            raise ValidationError("invalid_config", f"The skills are in {root}, but {problem}")
        folders = SkillFolders(root)
        gears = [master for master in folders.masters().values() if not is_pipeline(master)]
        refuse(INVALID_MASTER, f"The master skills in {root} have problems:", list(gear_problems(gears)))
        cards = folders.cards().values()
        own = {card.skill for card in cards} - _OF_KHAI
        used = {card.body["task"].get("image") for card in cards if card.skill not in own}
        images = {name: url for master in gears for name, url in master.images.items()}
        models = {model: name for master in gears for model, name in master.models.items()}
        khais = {name: url for name, url in images.items() if name in used}
        return cls(folders, frozenset(own), images, models, khais)

    @property
    def root(self) -> Path:
        """The folder with every skill."""
        return self.folders.roots[0]

    def with_model(self, model: str, image: str, address: str) -> "SiteSkills":
        """The same skills on a site that takes this model, and no other, from the ``image`` with this
        ``address``."""
        return replace(self, images={**self.images, image: address}, models={model: image})


def gear_problems(gears: Collection[MasterSkill]) -> Iterator[str]:
    """Where the master skills of gears do not agree with each other, or with themselves."""
    addresses: dict[str, tuple[str, str]] = {}
    places: dict[str, tuple[str, str]] = {}
    for master in gears:
        for name, url in master.images.items():
            other, first = addresses.setdefault(name, (master.name, url))
            if url != first:
                yield (
                    f"images.{name} is {first} in {other}/{SKILL_FILE}, but {url} in"
                    f" {master.name}/{SKILL_FILE}. The gears of a plan share their images, so write the same"
                    " address in both"
                )
    for master in gears:
        for model, name in master.models.items():
            other, first = places.setdefault(model, (master.name, name))
            if name != first:
                yield (
                    f"models.{model} is in the image {first} in {other}/{SKILL_FILE}, but in {name} in"
                    f" {master.name}/{SKILL_FILE}"
                )
            if name not in addresses:
                yield (
                    f"{master.name}/{SKILL_FILE}: models.{model} names the image {name}, but images has no"
                    f" such name. It has {', '.join(sorted(addresses)) or 'none'}"
                )


def open_to_agents(folder: Path, config: CvConfig) -> str | None:
    """Why the site cannot have skills in ``folder``: the scripts of an agent could change what they run."""
    if not folder.resolve().is_relative_to(config.derived):
        return None
    return f"agents' scripts may change what is in {config.derived}. Put the skills into another folder"


__all__ = ["KHAIS_SKILLS", "SiteSkills", "gear_problems", "open_to_agents"]
