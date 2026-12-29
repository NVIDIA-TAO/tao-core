# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``khai workflow``: what a site adds to its workflows. ``check`` looks for mistakes in a skill with steps, in a
pipeline of such steps, or in what KHAI knows of a model. It reads files and starts nothing, so it needs no gateway. It
runs on any machine that has the files."""

import argparse
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import TextIO

from khai.core.errors import ValidationError
from khai.harness.cv.findings import ERROR
from khai.harness.cv.model_check import check_model
from khai.harness.cv.site import CvConfig
from khai.harness.cv.skill_check import check_skills

from khai.apps.config.cv import BUILTIN_CV_CONFIG
from khai.apps.config.dotenv import load_settings_file
from khai.apps.config.workspace import workspace_directory


def add_commands(groups: argparse._SubParsersAction) -> None:
    """Add the commands of ``khai workflow``."""
    commands = groups.add_parser(
        "workflow", help="the steps, pipelines and models that this site adds to workflows"
    ).add_subparsers(dest="command", required=True)
    check = commands.add_parser(
        "check", help="look for mistakes in a skill or a model before a user plans with it; it starts nothing"
    )
    what = check.add_mutually_exclusive_group()
    what.add_argument(
        "folder",
        nargs="?",
        type=Path,
        help="a skill, or a folder with several (default: every skill in khai/skills that KHAI does not bring"
        " along)",
    )
    what.add_argument(
        "--model",
        metavar="ID",
        help="check this model instead: plan one round of the DEFT loop with it, and compile the workflow",
    )
    check.add_argument(
        "--description",
        type=Path,
        metavar="FILE",
        help="with --model: what an image says about its models (docker run --rm <image> describe > FILE)."
        " Without it, the gateway has to have asked the model's image",
    )


def run(arguments: argparse.Namespace, environment: Mapping[str, str], out: TextIO, err: TextIO) -> int:
    """Run one ``khai workflow`` command."""
    if arguments.description is not None and arguments.model is None:
        raise ValidationError("invalid_arguments", "--description needs --model: which model of it to check")
    logging.getLogger("khai").addHandler(logging.NullHandler())  # the answer says all that a log would
    work = workspace_directory({**load_settings_file(environment), **environment})
    config = CvConfig.load(BUILTIN_CV_CONFIG, work)
    if arguments.model is None:
        found = check_skills(config, arguments.folder)
    else:
        found = check_model(config, arguments.model, arguments.description)
    width = max(len(one.about) for one in found)
    for one in found:
        print(f"{one.level:<5}  {one.about:<{width}}  {' '.join(one.text.split())}", file=out)
    wrong = sum(one.level == ERROR for one in found)
    if wrong:
        print(f"{wrong} problem{'' if wrong == 1 else 's'} found", file=err)
    return 1 if wrong else 0
