# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The gear layout of the CV workflow configuration files."""

from khai.core.cv.vocab import Gear
from khai.core.cv.workflows.definitions import WORKFLOWS_DIR

GEAR_NAMES = {gear.value for gear in Gear} | {"common"}


def test_every_workflow_folder_and_steps_file_is_named_after_a_gear():
    yaml_folders = {
        p.parent.name
        for p in WORKFLOWS_DIR.glob("*/*.yaml")
        if p.parent.name != "steps"  # the step-type catalog, not a workflow folder
    }
    assert yaml_folders <= GEAR_NAMES, yaml_folders - GEAR_NAMES
    steps_files = {p.stem for p in (WORKFLOWS_DIR / "steps").glob("*.yaml")}
    assert steps_files <= GEAR_NAMES, steps_files - GEAR_NAMES
