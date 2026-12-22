# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compile installed workflows into bounded sequences of literal OpenShell target jobs."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from khai.core.contracts.targets import DEFAULT_TIMEOUT, MAX_FILES, MAX_TIMEOUT, valid_path
from khai.core.errors import ValidationError
from khai.core.validation import digest
from khai.harness.skills import COMMAND_FILE, SkillLoader, Skills

Name = Annotated[str, Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$", max_length=64)]
MAX_STEPS = 16


class _Definition(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class _Command(_Definition):
    type: Literal["openshell"]
    interpreter: Literal["argv", "python", "bash"]
    argv: list[str] | None = Field(default=None, min_length=1, max_length=1024)
    script: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def check_program(self):
        if self.interpreter == "argv":
            if not self.argv or not self.argv[0].strip() or "script" in self.model_fields_set:
                raise ValueError("Expected a literal argv")
        elif not self.script or not self.script.strip() or "argv" in self.model_fields_set:
            raise ValueError("Expected script source")
        if any(b"\0" in arg.encode() for arg in (self.argv or [self.script])):
            raise ValueError("Invalid program")
        return self


class _Card(_Definition):
    apiVersion: Literal["khai.skill/v1"]
    name: Name
    task: _Command
    inputs: dict[Name, str] = Field(max_length=MAX_FILES)
    outputs: dict[Name, str] = Field(max_length=MAX_FILES)
    timeout_seconds: int = Field(default=DEFAULT_TIMEOUT, ge=1, le=MAX_TIMEOUT)

    @model_validator(mode="after")
    def check_paths(self):
        for paths in (self.inputs, self.outputs):
            names = set(paths.values())
            if (
                len(names) != len(paths) or not all(map(valid_path, names))
                or any(a.startswith(b + "/") for a in names for b in names)
            ):
                raise ValueError("Invalid artifact paths")
        return self


class _Step(_Definition):
    id: Name
    uses: str
    inputs: dict[Name, str] = Field(max_length=MAX_FILES)


class _Metadata(_Definition):
    name: Name


class _Workflow(_Definition):
    apiVersion: Literal["khai.workflow/v1"]
    kind: Literal["Workflow"]
    metadata: _Metadata
    delivery: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_]{0,63}$")
    inputs: list[Name] = Field(max_length=MAX_FILES)
    steps: list[_Step] = Field(min_length=1, max_length=MAX_STEPS)


@dataclass(frozen=True)
class Workflow:
    """An immutable choice of operations, locked to a single version of each step card."""

    definition: _Workflow
    cards: Mapping[str, _Card]
    fingerprint: str

    @property
    def roots(self) -> set[str]:
        """All role grants required by the master and its referenced operations."""
        return {self.definition.metadata.name, *(name.split("/")[0] for name in self.cards)}

    def command(self, state: Mapping[str, Any]) -> dict[str, Any]:
        """Build the next exact approval from original inputs and confirmed receipts only."""
        sources = {f"${{inputs.{name}}}": value for name, value in state["inputs"].items()}
        completed = state["completed"]
        for receipt in completed:
            for name, value in receipt["outputs"].items():
                sources[f"${{steps.{receipt['step']}.outputs.{name}}}"] = value
        step = self.definition.steps[len(completed)]
        card = self.cards[step.uses]
        return {
            "target": state["target"], "environment": state["environment"],
            **card.task.model_dump(exclude={"type"}, exclude_none=True),
            "inputs": {path: sources[step.inputs[name]] for name, path in card.inputs.items()},
            "artifacts": sorted(card.outputs.values()), "timeout_seconds": card.timeout_seconds,
        }


def _compile(name: str, definition: _Workflow, cards: Mapping[str, _Card]) -> Workflow:
    if definition.metadata.name != name or len(set(definition.inputs)) != len(definition.inputs):
        raise ValueError("Invalid workflow name or duplicate input")
    available = {f"${{inputs.{key}}}" for key in definition.inputs}
    used = set()
    selected = {}
    for step in definition.steps:
        card = cards.get(step.uses)
        if (
            card is None or step.id in used or card.inputs.keys() != step.inputs.keys()
            or not available.issuperset(step.inputs.values())
        ):
            raise ValueError("Invalid operation, step or artifact reference")
        used.add(step.id)
        selected[step.uses] = card
        available.update(f"${{steps.{step.id}.outputs.{key}}}" for key in card.outputs)
    fingerprint = digest({
        "workflow": definition.model_dump(exclude_none=True),
        "cards": {key: card.model_dump() for key, card in selected.items()},
    })
    return Workflow(definition, selected, fingerprint)


def _load_card(text: str, folder: str, files: Mapping[str, str]) -> _Card:
    """Resolve a served sibling once, before command validation, fingerprinting and review."""
    raw = yaml.load(text, Loader=SkillLoader)
    task = raw.get("task") if isinstance(raw, dict) else None
    if isinstance(task, dict) and "script_file" in task:
        name = task.pop("script_file")
        interpreter = task.get("interpreter")
        if (
            interpreter not in ("python", "bash") or "script" in task or "argv" in task
            or not valid_path(name) or "/" in name
            or not name.endswith(".py" if interpreter == "python" else ".sh")
        ):
            raise ValueError("Expected a single sibling script matching the interpreter")
        path = f"{folder}/{name}" if folder else name
        if path not in files:
            raise ValueError("Missing script in the served skill files")
        task["script"] = files[path]
    return _Card.model_validate(raw)


def compile_workflows(skills: Skills) -> dict[str, Workflow]:
    """Compile literal commands, independently of the plan engine's workflow and step files.

    Read the earlier file names only in extra site snapshots. These are never plan
    skills and cannot request a gateway delivery, even under the new file names.
    """
    cards: dict[str, _Card] = {}
    workflows = {}
    for name, skill in skills.skills.items():
        filenames = {COMMAND_FILE}
        if name in skills.extra_names:
            filenames.add("skill.yaml")
        for path, text in skill.files.items():
            folder, _, filename = path.rpartition("/")
            if filename not in filenames:
                continue
            key = f"{name}/{folder}" if folder else name
            try:
                if "/" in name or (folder and ("/" in folder or f"{folder}/SKILL.md" not in skill.files)):
                    raise ValueError("Missing operation guide")
                card = _load_card(text, folder, skill.files)
                if card.name != (folder or name) or key in cards:
                    raise ValueError("Invalid or duplicate card name")
                cards[key] = card
            except (ValueError, RecursionError, yaml.YAMLError):
                raise ValidationError("invalid_skill", f"Invalid OpenShell card {name}/{path}") from None
    for name, skill in skills.skills.items():
        paths = ["execution.yml"]
        if name in skills.extra_names:
            paths.append("workflow.yaml")
        for path in paths:
            if path not in skill.files:
                continue
            try:
                raw = yaml.load(skill.files[path], Loader=SkillLoader)
                compiled = _compile(name, _Workflow.model_validate(raw), cards)
                if name in workflows:
                    raise ValueError("Duplicate workflow")
                if compiled.definition.delivery and (
                    not skills.bundled or compiled.roots.intersection(skills.extra_names)
                    or len(compiled.definition.steps) != 1
                ):
                    raise ValueError("A delivery requires a single trusted command")
                workflows[name] = compiled
            except (ValueError, RecursionError, yaml.YAMLError):
                raise ValidationError("invalid_skill", f"Invalid workflow {name}/{path}") from None
    return workflows
