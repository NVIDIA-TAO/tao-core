# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KHAI's own skills for the tests: the code in their folders, loaded as KHAI loads it, and a copy of all of
them to which a site has added its own (``with_own``)."""

import shutil
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import yaml

from khai.harness.cv.plan.gear import GearSkills
from khai.harness.skills import SKILLS_ROOT
from khai.harness.workflow.skill_code import SkillCode
from khai.harness.workflow.skills import SkillFolders

KHAIS_CODE = SkillCode(SkillFolders(SKILLS_ROOT))
KHAIS_GEARS = GearSkills(KHAIS_CODE)  # what the skills know of the gears


def skill_code(skill: str, name: str) -> Any:
    """What a skill of KHAI has as ``route.py:route`` in its folder ``scripts``."""
    return KHAIS_CODE.get(skill, f"scripts/{name}")


def with_own(
    root: Path,
    folders: Iterable[Path] = (),
    images: Mapping[str, str] | None = None,
    models: Mapping[str, str] | None = None,
) -> Path:
    """The folder ``root`` with KHAI's skills as an admin has changed them: every skill in ``folders`` is
    copied there, and the front matter of ``data-gear`` has these ``images`` and ``models`` too. What was in
    ``root`` goes."""
    shutil.rmtree(root, ignore_errors=True)
    shutil.copytree(SKILLS_ROOT, root, ignore=shutil.ignore_patterns("__pycache__"))
    for folder in folders:
        for skill in sorted(one for one in folder.iterdir() if one.is_dir() and one.name != "__pycache__"):
            shutil.copytree(skill, root / skill.name)
    change_front(root / "data-gear", images=dict(images or {}), models=dict(models or {}))
    return root


def change_front(folder: Path, **sections: Mapping[str, Any]) -> None:
    """Add these lines to sections of the front matter of the skill in ``folder``."""
    file = folder / "SKILL.md"
    _, front, text = file.read_text().split("---\n", 2)
    meta = yaml.safe_load(front)
    for name, lines in sections.items():
        if lines:
            meta[name] = {**meta.get(name, {}), **lines}
    file.write_text(f"---\n{yaml.safe_dump(meta, sort_keys=False)}---\n{text}")
