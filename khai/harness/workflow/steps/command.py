# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``command:`` on a step card: any program, in any image of the site. It needs to know nothing of KHAI.

What the program gets for a reference in its command or its environment:

- a text, a number, true or false: the value as text
- a folder of the user: its path
- any other value: the path of a file that holds it (``steps.exchange`` says how)
- ``${skill.dir}``: a folder with the files of the skill
- ``${step.inputs}``, ``${step.outputs}``: the folders with its files, and for the files it writes

An argument that is one empty reference is left out. What the program writes for each output is in
``steps.exchange`` as well.
"""

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.errors import ValidationError
from khai.core.workflow.names import Cause
from khai.core.workflow.references import Reference, fill, references
from khai.harness.workflow.files import INPUTS, StepFiles, output_file
from khai.harness.workflow.services import Services
from khai.harness.workflow.skills import SkillFolders
from khai.harness.workflow.steps import StepCall, StepFailed
from khai.harness.workflow.steps.docker import Program
from khai.harness.workflow.steps.exchange import Exchange

SKILL_FOLDER = "skill"  # in the inputs folder: the skill's files


class CommandTask:
    """Runs the command of a card. ``services``: the servers that a plan calls, by its id."""

    report = None  # the program's log says why it failed

    def __init__(self, exchange: Exchange, skills: SkillFolders, services: Callable[[str], Services]) -> None:
        self.exchange, self.skills, self.services = exchange, skills, services

    def program(self, call: StepCall, files: StepFiles, worker: WorkerRegistration) -> Program:
        """The command and the environment with every value filled in, and every file it reads."""
        task = {"command": call.step.task["command"], "env": call.step.task.get("env", {})}
        scope = {
            "inputs": call.inputs,
            "with": call.settings,
            "step": {"inputs": str(files.folder / INPUTS), "outputs": files.outputs},
            **call.scope,
        }
        if any(reference.source == "skill" for reference in references(task)):
            scope["skill"] = {"dir": self._skill_folder(call, files)}
        try:
            filled = fill(task, scope, given=lambda reference, value: self._handed(reference, value, files))
        except ValidationError as error:
            raise StepFailed(Cause.BAD_REQUEST, error.message) from None
        told, keys = self.services(call.plan_id).environment(call.step.requirements, worker)
        env = {name: _text(value) for name, value in filled["env"].items()}
        return Program(tuple(map(_text, filled["command"])), {**told, **env}, keys)

    def outputs(self, call: StepCall, folder: Path) -> dict[str, Any]:
        """The value of each output that the program wrote."""
        rules = call.step.outputs
        files = {name: output_file(folder, rule["path"]) for name, rule in rules.items()}
        missing = [
            f"{rule['path']} (its output {name})"
            for name, rule in rules.items()
            if files[name] is None and rule.get("required", True)
        ]
        if missing:
            raise StepFailed(
                Cause.BAD_OUTPUT, f"The program ended well, but it did not write {', '.join(missing)}"
            )
        return {
            name: self.exchange.output(
                name, rules[name].get("format"), file, lambda path: output_file(folder, path)
            )
            for name, file in files.items()
            if file is not None
        }

    def failure(self, call: StepCall, report: Path | None, exit_code: int) -> StepFailed | None:
        """Nothing: only its log tells why it failed."""
        return None

    def _skill_folder(self, call: StepCall, files: StepFiles) -> str:
        skill = self.skills.skill_of(call.step.uses)
        for name, path in self.skills.files(call.step.skill, skill).items():
            files.add(f"{SKILL_FOLDER}/{name}", path)
        return str(files.folder / INPUTS / SKILL_FOLDER)

    def _handed(self, reference: Reference, value: Any, files: StepFiles) -> str:
        """The text that stands for ``value`` in the command."""
        if not isinstance(value, (Mapping, list, tuple)):
            return _text(value)
        return self.exchange.handed(reference.source, ".".join(reference.path), value, files)


def _text(value: Any) -> str:
    """A plain value as text. The compile step has put the numbers of the plan into the command already."""
    return value if isinstance(value, str) else json.dumps(value)


__all__ = ["CommandTask"]
