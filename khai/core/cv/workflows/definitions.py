# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load the predefined workflow configs (``workflows/<gear>/<id>.yaml``) and name them for requests.
The settings and catalog rules they pass live in ``workflows.validate``; its public names are
re-exported here for callers that already import them from this module.
"""

from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from khai.core.cv.vocab import Gear
from khai.core.cv.workflows.validate import (
    check_workflow,
    is_setting,  # noqa: F401 - re-exported for callers of this module
    resolve,  # noqa: F401 - re-exported for callers of this module
    settings_properties,  # noqa: F401 - re-exported for callers of this module
    settings_schema,  # noqa: F401 - re-exported for callers of this module
    typed_settings,  # noqa: F401 - re-exported for callers of this module
    workflow_gear,
)

WORKFLOWS_DIR = Path(__file__).resolve().parent


@lru_cache(maxsize=1)
def _predefined() -> dict[str, dict[str, Any]]:
    """The predefined workflow configs by id, each validated (``Workflow.check``) and filed under its gear's
    folder as ``workflows/<gear>/<id>.yaml`` (``common/`` for the workflows every gear may run); read once.
    """
    workflows = {}
    folders = sorted(
        path
        for path in WORKFLOWS_DIR.iterdir()
        if path.is_dir() and path.name not in ("steps", "__pycache__")
    )
    for folder_path in folders:
        folder = folder_path.name
        if folder != "common" and folder not in Gear.values():
            raise ValueError(f"Workflow folder {folder!r} is not common or a gear of vocab.Gear")
        for path in sorted(folder_path.glob("*.yaml")):
            config = yaml.safe_load(path.read_text())
            check_workflow(config, f"workflow {path.name}")
            if config["id"] != path.stem:
                raise ValueError(
                    f"Workflow {config['id']} must be in"
                    f" khai.core/cv/workflows/{folder}/{config['id']}.yaml"
                )
            if config["id"] in workflows:
                raise ValueError(f"Workflow {config['id']} is defined twice")
            gear = workflow_gear(config)
            if (folder == "common") != (gear is None) or (gear is not None and gear != folder):
                raise ValueError(f"Workflow {config['id']} of gear {gear} does not belong in {folder}/")
            workflows[config["id"]] = config
    return workflows


def predefined_workflows() -> dict[str, dict[str, Any]]:
    """The predefined workflow configs, by id (validated; fresh copies)."""
    return deepcopy(_predefined())


def workflow_names() -> dict[str, str]:
    """Every predefined workflow id and alias -> its id (the names a request's settings block may use)."""
    return {name: key for key, config in _predefined().items() for name in (key, *config.get("aliases", []))}
