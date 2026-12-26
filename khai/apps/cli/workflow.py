# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``khai workflow``: the steps that a site adds to its workflows. ``check`` looks for mistakes in their skills. It
reads files and starts nothing, so it needs no gateway. It runs on any machine that has the skill; on the gateway's
machine it also knows the site file."""

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import TextIO

from khai.harness.cv.site import CvConfig
from khai.harness.cv.skill_check import ERROR, check_skills

from khai.apps.config.cv import BUILTIN_CV_CONFIG
from khai.apps.config.dotenv import load_settings_file
from khai.apps.config.workspace import workspace_directory


def add_commands(groups: argparse._SubParsersAction) -> None:
    """Add the commands of ``khai workflow``."""
    commands = groups.add_parser(
        "workflow", help="the steps that this site adds to workflows"
    ).add_subparsers(dest="command", required=True)
    check = commands.add_parser(
        "check", help="look for mistakes in skills before the gateway loads them; it starts nothing"
    )
    check.add_argument(
        "folder",
        nargs="?",
        type=Path,
        help="a skill, or a folder with several, here or in the gateway's working folder"
        " (default: every skill that site.json adds)",
    )


def run(arguments: argparse.Namespace, environment: Mapping[str, str], out: TextIO, err: TextIO) -> int:
    """Run one ``khai workflow`` command."""
    work = workspace_directory({**load_settings_file(environment), **environment})
    config = CvConfig.load(BUILTIN_CV_CONFIG, work)
    found = check_skills(config, _folder(arguments.folder, work))
    width = max(len(one.about) for one in found)
    for one in found:
        print(f"{one.level:<5}  {one.about:<{width}}  {' '.join(one.text.split())}", file=out)
    wrong = sum(one.level == ERROR for one in found)
    if wrong:
        print(f"{wrong} problem{'' if wrong == 1 else 's'} found", file=err)
    return 1 if wrong else 0


def _folder(given: Path | None, work: Path) -> Path | None:
    """Where the skill is. The site file names it from its own place, so that name works here too."""
    return work / given if given and not given.exists() and (work / given).exists() else given
