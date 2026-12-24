# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``command:`` on a step card: any program, in any image of the site. It needs to know nothing of KHAI.

What the program gets for a reference in its command or its environment:

- a text, a number, true or false: the value as text
- a folder of the user: its path
- a stored file: its path. When it is a JSON file that names further files, such as the images of a data set,
  each of them is in the inputs folder (``${step.inputs}``) under its SHA-256.
- any other value: the path of a JSON file that holds it. Each stored file in it has its path as ``uri``.
- ``${skill.dir}``: a folder with the files of the skill
- ``${step.inputs}``, ``${step.outputs}``: the folders with its files, and for the files it writes

An argument that is one empty reference is left out.

What the program writes for an output with a ``type:`` is a JSON file with the value. For an output with a
``format:`` it is the file itself, unless KHAI keeps values of that format as JSON. A JSON output names a
file that the program wrote as ``{"path": "rows.jsonl", "schema": "<its format>"}``, and a file that it was
given by the reference it found (``uri``, ``sha256`` and ``schema``).
"""

import json
from collections.abc import Callable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any

from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.errors import ValidationError
from khai.core.workflow.names import Cause
from khai.core.workflow.references import Reference, fill, references
from khai.harness.workflow.files import INPUTS, StepFiles, output_file
from khai.harness.workflow.objects import ObjectStore, bare, is_artifact
from khai.harness.workflow.services import Services
from khai.harness.workflow.skills import SkillFolders
from khai.harness.workflow.steps import StepCall, StepFailed
from khai.harness.workflow.steps.docker import Program

# Folders in the inputs folder: the skill's files, and the files that have a name of their own.
SKILL_FOLDER, NAMED_FOLDER = "skill", "named"
WRITTEN_FILE = {"path", "schema"}  # how a program names a file that it wrote, in a JSON output


class CommandTask:
    """Runs the command of a card. ``formats``: the formats whose values are JSON, each with a check that
    raises ``ValueError`` for a value that is not of the format."""

    report = None  # the program's log says why it failed

    def __init__(
        self,
        store: ObjectStore,
        skills: SkillFolders,
        services: Services,
        formats: Mapping[str, Callable[[Any], None]] | None = None,
    ) -> None:
        self.store, self.skills, self.services = store, skills, services
        self.formats = dict(formats or {})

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
        told, keys = self.services.environment(call.step.requirements, worker)
        return Program(tuple(filled["command"]), {**told, **filled["env"]}, keys)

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
            raise _bad_output(f"The program ended well, but it did not write {', '.join(missing)}")
        return {
            name: self._output(name, rules[name].get("format"), file, folder)
            for name, file in files.items()
            if file is not None
        }

    def failure(self, call: StepCall, report: Path | None, exit_code: int) -> StepFailed | None:
        """Nothing: only its log tells why it failed."""
        return None

    # ---- what the program gets ---------------------------------------------------------------------------
    def _skill_folder(self, call: StepCall, files: StepFiles) -> str:
        for name, path in self.skills.files(call.step.skill, call.step.uses.partition("/")[0]).items():
            files.add(f"{SKILL_FOLDER}/{name}", path)
        return str(files.folder / INPUTS / SKILL_FOLDER)

    def _handed(self, reference: Reference, value: Any, files: StepFiles) -> str:
        """The text that stands for ``value`` in the command."""
        if isinstance(value, str):
            return value
        if not isinstance(value, (Mapping, list, tuple)):
            return json.dumps(value)
        name = ".".join(reference.path)
        try:
            held = {one["sha256"]: self.store.path(one) for one in self.store.references(bare(value))}
        except (OSError, ValueError) as error:
            raise StepFailed(Cause.BAD_REQUEST, f"A file of {reference} cannot be read: {error}") from None
        paths = {sha256: files.add(sha256, path, sha256) for sha256, path in held.items()}
        if not is_artifact(value):
            return files.document(f"{reference.source}-{name}.json", _placed(bare(value), paths))
        own_name = PurePosixPath(str(value.get("name") or "")).name
        if own_name in ("", ".."):
            return paths[value["sha256"]]
        # some programs look at the ending of a file, so it keeps the name that it was written with
        return files.add(f"{NAMED_FOLDER}/{name}/{own_name}", held[value["sha256"]], value["sha256"])

    # ---- what the program gives --------------------------------------------------------------------------
    def _output(self, name: str, form: str | None, file: Path, folder: Path) -> Any:
        if form is not None and form not in self.formats and form not in self.store.CONTAINERS:
            return {**self.store.put_file(file, form), "name": file.name}
        try:
            value = self._stored(json.loads(file.read_bytes()), folder)
            if form in self.formats:
                self.formats[form](value)
            return self.store.put_json(value, form) if form in self.store.CONTAINERS else value
        except ValueError as error:
            raise _bad_output(f"The output {name} is wrong: {file.name}: {error}") from None

    def _stored(self, value: Any, folder: Path) -> Any:
        """A JSON value of the program with every file in it as a stored one."""
        if isinstance(value, dict):
            if value.keys() == WRITTEN_FILE:
                file = output_file(folder, str(value["path"]))
                if file is None:
                    raise ValueError(f"it names the file {value['path']}, which the program did not write")
                return self.store.put_file(file, value["schema"])
            if is_artifact(value):
                held = self.store.held(str(value["sha256"]), value["schema"])
                if held is None:
                    raise ValueError(f"it names the file {value['sha256']}, which KHAI does not have")
                return {**value, **held}
            return {key: self._stored(child, folder) for key, child in value.items()}
        return [self._stored(child, folder) for child in value] if isinstance(value, list) else value


def _placed(value: Any, paths: Mapping[str, str]) -> Any:
    """``value`` with the path in the container as the address of each stored file."""
    if is_artifact(value):
        return {**value, "uri": f"file://{paths[value['sha256']]}"}
    if isinstance(value, Mapping):
        return {name: _placed(child, paths) for name, child in value.items()}
    return [_placed(child, paths) for child in value] if isinstance(value, list) else value


def _bad_output(message: str) -> StepFailed:
    return StepFailed(Cause.BAD_OUTPUT, message)


__all__ = ["CommandTask"]
