# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The workflow file (``workflow.yaml``) and the compiled file the engine runs (``workflow.lock.yaml``).

The plan supervisor writes the first: which steps, and how they connect. The compile step turns it into the
second, with the image, the command, the limits and every setting filled in. The engine reads only the
second (``LockedWorkflow``), so nothing that the supervisor writes reaches a worker unchecked.

A file has a list of steps, at most one of which is a ``loop`` with steps of its own, then ``final`` steps
(the test set) and ``deliver`` (the values handed on). A step's name is its id, or ``<loop>.<id>`` inside the
loop. Ids are unique in the whole file, so a reference inside the loop uses the short id.
"""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

from khai.core.errors import ValidationError
from khai.core.workflow.names import (
    CARD_NAME,
    IMAGE_NAME,
    LOCK_VERSION,
    STEP_NAME,
    VALUE_NAME,
    WORKFLOW_KIND,
    WORKFLOW_VERSION,
    StepType,
)
from khai.core.workflow.problems import closed, problems, refuse
from khai.core.workflow.references import FILE_SOURCES, reference_problems, references

MAX_STEPS = 100
MAX_ROUNDS = 1000
MAX_AT_ONCE = 64

_REFERENCE = {
    "type": "string",
    "pattern": r"^\$\{[^{}]+\}$",
    "description": "must be one reference such as ${steps.<id>.outputs.<name>}",
}
_COUNT = {
    "anyOf": [{"type": "integer", "minimum": 0}, _REFERENCE],
    "description": "must be a whole number, or one reference such as ${plan.rounds}",
}
_ID = {
    "type": "string",
    "pattern": f"^{STEP_NAME}$",
    "description": "must be a short name of small letters, digits, - and _",
}
_VALUES = {"type": "object", "propertyNames": {"pattern": f"^{VALUE_NAME}$"}}
_REFERENCES = {**_VALUES, "additionalProperties": _REFERENCE}
_VARS = {
    **_VALUES,
    "additionalProperties": {
        "type": "object",
        "additionalProperties": False,
        "required": ["start", "next"],
        "properties": {
            "start": {
                "anyOf": [_REFERENCE, {"type": "null"}],
                "description": "must be one reference, or null when the loop starts with nothing",
            },
            "next": _REFERENCE,
        },
    },
}


_STEP = closed(
    {
        "id": _ID,
        "uses": {"type": "string", "pattern": f"^{CARD_NAME}$"},
        "inputs": _REFERENCES,
        "with": _VALUES,
    },
    "id",
    "uses",
)
_LOOP_FIELDS = {"max_rounds": _COUNT, "at_once": _COUNT, "allow_failed": _COUNT, "vars": _VARS}
_LOOP = closed(
    {
        "id": _ID,
        "loop": closed(
            {**_LOOP_FIELDS, "steps": {"type": "array", "items": _STEP, "minItems": 1}}, "max_rounds", "steps"
        ),
    },
    "id",
    "loop",
)
_METADATA = closed(
    {
        "name": {"type": "string", "minLength": 1, "maxLength": 128},
        "plan": {"type": "string", "minLength": 1},
        "gear": {"type": "string", "minLength": 1},
        "skill": {"type": "string", "minLength": 1},
    },
    "name",
    "plan",
    "gear",
)
_IMAGES = {  # the address of an image by the name that the step cards use
    "type": "object",
    "propertyNames": {"pattern": f"^{IMAGE_NAME}$"},
    "additionalProperties": {"type": "string", "minLength": 1},
}
_FILE = closed(
    {
        "apiVersion": {"const": WORKFLOW_VERSION},
        "kind": {"const": WORKFLOW_KIND},
        "metadata": _METADATA,
        "steps": {
            "type": "array",
            "minItems": 1,
            "maxItems": MAX_STEPS,
            "items": {"if": {"type": "object", "required": ["loop"]}, "then": _LOOP, "else": _STEP},
        },
        "final": {"type": "array", "items": _STEP, "maxItems": MAX_STEPS},
        "deliver": {**_REFERENCES, "minProperties": 1},
        "images": _IMAGES,
    },
    "apiVersion",
    "kind",
    "metadata",
    "steps",
    "deliver",
)


@dataclass(frozen=True)
class FileStep:
    """One step as the supervisor wrote it."""

    id: str
    uses: str
    inputs: Mapping[str, str] = field(default_factory=dict)
    settings: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FileLoop:
    """The loop as the supervisor wrote it: ``variables`` by name, each with ``start`` and ``next``."""

    id: str
    max_rounds: int | str
    steps: tuple[FileStep, ...]
    at_once: int | str = 1
    allow_failed: int | str = 0
    variables: Mapping[str, Mapping[str, str | None]] = field(default_factory=dict)


@dataclass(frozen=True)
class WorkflowFile:
    """A workflow file whose form is right; nothing about its meaning has been checked yet. ``images``: the
    address of each image by its name, as far as the file says it."""

    metadata: Mapping[str, str]
    steps: tuple[FileStep | FileLoop, ...]
    final: tuple[FileStep, ...]
    deliver: Mapping[str, str]
    images: Mapping[str, str] = field(default_factory=dict)

    @property
    def loop(self) -> FileLoop | None:
        """The file's loop, if it has one."""
        return next((step for step in self.steps if isinstance(step, FileLoop)), None)


def parse_workflow(document: Any) -> WorkflowFile:
    """The workflow file in ``document`` (already read as YAML). ``ValidationError``
    (``invalid_workflow_file``) lists every problem with its form at once: fields, ids, references."""
    refuse("invalid_workflow_file", "The workflow file has problems:", file_problems(document))
    return WorkflowFile(
        metadata=dict(document["metadata"]),
        steps=tuple(_file_loop(step) if "loop" in step else _file_step(step) for step in document["steps"]),
        final=tuple(_file_step(step) for step in document.get("final", [])),
        deliver=dict(document["deliver"]),
        images=dict(document.get("images") or {}),
    )


def file_problems(document: Any) -> list[str]:
    """Every problem with the form of a workflow file; empty when ``parse_workflow`` can read it."""
    if not isinstance(document, Mapping):
        return ["the file must be a mapping with apiVersion, kind, metadata, steps and deliver"]
    if document.get("apiVersion") != WORKFLOW_VERSION:
        return [f"apiVersion must be {WORKFLOW_VERSION}: this KHAI reads no other version"]
    found = [_named(document, text) for text in problems(document, _FILE)]
    if found:
        return found
    names = [name for name, _ in _every_step(document)]
    ids = [name.rsplit(".", 1)[-1] for name in names]
    found += [
        f"two steps have the id {name}" for name in sorted({name for name in ids if ids.count(name) > 1})
    ]
    if sum("loop" in step for step in document["steps"]) > 1:
        found.append("a file can have one loop at most")
    found += reference_problems(document)
    if not found:
        found += [
            f"{reference}: a workflow file cannot read {reference.source}, only a step card can"
            for reference in references(document)
            if reference.source not in FILE_SOURCES
        ]
    return found


def _every_step(document: Mapping[str, Any]) -> Iterator[tuple[str, Mapping[str, Any]]]:
    """Every step and loop with its name, in the order of the file."""
    for step in (*document["steps"], *document.get("final", [])):
        yield step["id"], step
        for inner in step["loop"]["steps"] if "loop" in step else ():
            yield f"{step['id']}.{inner['id']}", inner


def _named(document: Mapping[str, Any], text: str) -> str:
    """``steps.3.loop.steps.1.inputs: …`` with the steps' ids in place of their positions."""
    where, colon, rest = text.partition(": ")
    if not colon:
        return text
    names, value = [], document
    for part in where.split("."):
        value = (
            value[int(part)]
            if isinstance(value, list) and part.isdigit()
            else (value.get(part) if isinstance(value, Mapping) else None)
        )
        listed = part.isdigit() and isinstance(value, Mapping) and isinstance(value.get("id"), str)
        if part in ("steps", "loop") and names != []:
            continue
        names.append(value["id"] if listed else part)
    if len(names) > 1 and names[0] == "steps":
        names = names[1:]
    return f"{'.'.join(names)}: {rest}"


def _file_step(step: Mapping[str, Any]) -> FileStep:
    return FileStep(step["id"], step["uses"], dict(step.get("inputs", {})), dict(step.get("with", {})))


def _file_loop(step: Mapping[str, Any]) -> FileLoop:
    loop = step["loop"]
    return FileLoop(
        id=step["id"],
        max_rounds=loop["max_rounds"],
        steps=tuple(_file_step(inner) for inner in loop["steps"]),
        at_once=loop.get("at_once", 1),
        allow_failed=loop.get("allow_failed", 0),
        variables={name: dict(rule) for name, rule in loop.get("vars", {}).items()},
    )


# ---- the compiled file ------------------------------------------------------------------------------------
_LOCKED_NAME = {"type": "string", "pattern": rf"^{STEP_NAME}(?:\.{STEP_NAME})?$"}
_LOCKED_STEP = closed(
    {
        "id": _LOCKED_NAME,
        "uses": {"type": "string", "pattern": f"^{CARD_NAME}$"},
        "skill": closed(
            {"version": {"type": "string"}, "fingerprint": {"type": "string"}}, "version", "fingerprint"
        ),
        "needs": {"type": "array", "items": _ID, "uniqueItems": True},
        "task": {
            "type": "object",
            "required": ["type"],
            "properties": {"type": {"enum": [kind.value for kind in StepType]}},
        },
        "requirements": {
            "type": "object",
            "required": ["gpu"],
            "properties": {"gpu": {"type": "integer", "minimum": 0}},
        },
        "inputs": _VALUES,
        "skip_if_empty": {"type": "array", "items": {"type": "string"}, "uniqueItems": True},
        "folders": {"type": "array", "items": {"type": "string"}, "uniqueItems": True},
        "with": _VALUES,
        "runtime": {"type": "object"},  # its names can be places in a model's config: ``train.num_workers``
        "check_with": _VALUES,
        "outputs": {**_VALUES, "minProperties": 1},
        "stop_if": {"type": "array", "items": {"type": "object", "required": ["value", "equals", "reason"]}},
        "timeout": {"type": "integer", "minimum": 1},
        "retry": closed(
            {
                "max_attempts": {"type": "integer", "minimum": 1},
                "on": {"type": "array", "items": {"type": "string"}},
            },
            "max_attempts",
            "on",
        ),
        "on_error": {"type": ["object", "null"]},
        "reuse": {"enum": ["always", "same_plan", "never"]},
    },
    "id",
    "uses",
    "skill",
    "needs",
    "task",
    "requirements",
    "outputs",
    "timeout",
)
_LOCKED_LOOP = closed(
    {
        "id": _ID,
        "needs": {"type": "array", "items": _ID, "uniqueItems": True},
        "loop": closed(
            {
                "max_rounds": {"type": "integer", "minimum": 0, "maximum": MAX_ROUNDS},
                "at_once": {"type": "integer", "minimum": 1, "maximum": MAX_AT_ONCE},
                "allow_failed": {"type": "integer", "minimum": 0},
                "vars": _VARS,
                "steps": {"type": "array", "items": _LOCKED_STEP, "minItems": 1},
            },
            "max_rounds",
            "at_once",
            "allow_failed",
            "vars",
            "steps",
        ),
    },
    "id",
    "needs",
    "loop",
)
_LOCK = closed(
    {
        "apiVersion": {"const": LOCK_VERSION},
        "kind": {"const": WORKFLOW_KIND},
        "metadata": {"type": "object", "required": ["name", "plan", "gear"]},
        "steps": {
            "type": "array",
            "minItems": 1,
            "items": {
                "if": {"type": "object", "required": ["loop"]},
                "then": _LOCKED_LOOP,
                "else": _LOCKED_STEP,
            },
        },
        "final": {"type": "array", "items": _LOCKED_STEP},
        "deliver": {**_REFERENCES, "minProperties": 1},
        "delivers": {**_VALUES, "additionalProperties": {"type": "string"}},
        "images": _IMAGES,
    },
    "apiVersion",
    "kind",
    "metadata",
    "steps",
    "final",
    "deliver",
)

REUSE_ALWAYS, REUSE_SAME_PLAN, REUSE_NEVER = "always", "same_plan", "never"


@dataclass(frozen=True)
class LockedStep:
    """One step the engine runs, with everything but the values that earlier steps give.

    ``id`` is the short id, ``name`` the full one (``rounds.mine``). ``needs``: the short ids of the steps
    that end before this one starts; the engine adds nothing to it. ``skip_if_empty``: the inputs without
    which the step is skipped. ``folders``: the inputs that name folders of this site, which the step reads
    where they are. ``check_with``: the rules (``type``, ``enum``, ``min``, ``max``) of the settings whose
    value is known only when the step starts. ``runtime``: settings that cannot change the result, so they
    are no part of its fingerprint. ``reuse``: whether a saved result of the same work may be taken from any
    plan, from the same plan only, or never.
    """

    id: str
    name: str
    uses: str
    skill: Mapping[str, str]
    needs: tuple[str, ...]
    task: Mapping[str, Any]
    requirements: Mapping[str, Any]
    inputs: Mapping[str, Any]
    skip_if_empty: tuple[str, ...]
    folders: tuple[str, ...]
    settings: Mapping[str, Any]
    runtime: Mapping[str, Any]
    check_with: Mapping[str, Mapping[str, Any]]
    outputs: Mapping[str, Mapping[str, Any]]
    stop_if: tuple[Mapping[str, Any], ...]
    timeout: int
    max_attempts: int
    retry_on: tuple[str, ...]
    on_error: Mapping[str, Any] | None
    reuse: str

    @property
    def type(self) -> StepType:
        """What the step runs."""
        return StepType(self.task["type"])

    @property
    def gpus(self) -> int:
        """How many GPUs the step books."""
        return self.requirements["gpu"]

    @property
    def reads_round_before(self) -> bool:
        """Whether the step reads a value the loop carries, so the round before has to be over first."""
        used = references([self.inputs, self.settings, self.runtime])
        return any(reference.source == "vars" for reference in used)


@dataclass(frozen=True)
class LockedLoop:
    """The loop the engine runs."""

    id: str
    needs: tuple[str, ...]
    max_rounds: int
    at_once: int
    allow_failed: int
    variables: Mapping[str, Mapping[str, str | None]]
    steps: tuple[LockedStep, ...]


@dataclass(frozen=True)
class LockedWorkflow:
    """The compiled file. ``delivers``: the format or the type of each value under ``deliver``, by which the
    next gear's file is checked. ``document`` is the file itself, as it is saved."""

    metadata: Mapping[str, Any]
    steps: tuple[LockedStep | LockedLoop, ...]
    final: tuple[LockedStep, ...]
    deliver: Mapping[str, str]
    delivers: Mapping[str, str]
    document: Mapping[str, Any]

    @property
    def loop(self) -> LockedLoop | None:
        """The file's loop, if it has one."""
        return next((step for step in self.steps if isinstance(step, LockedLoop)), None)

    @property
    def before_loop(self) -> tuple[LockedStep, ...]:
        """Every step outside the loop and outside ``final``, in the order of the file."""
        return tuple(step for step in self.steps if isinstance(step, LockedStep))

    @property
    def every_step(self) -> tuple[LockedStep, ...]:
        """The steps outside the loop, those of one round, and those of ``final``."""
        return (*self.before_loop, *(self.loop.steps if self.loop else ()), *self.final)


def parse_lock(document: Any) -> LockedWorkflow:
    """The compiled file in ``document``. ``ValidationError`` (``invalid_workflow_lock``) when it is not one
    this engine can run: an unknown version, a missing field, an unknown or a later step in ``needs``."""
    if not isinstance(document, Mapping) or document.get("apiVersion") != LOCK_VERSION:
        raise ValidationError(
            "invalid_workflow_lock", f"The compiled workflow must have apiVersion {LOCK_VERSION}"
        )
    found = problems(document, _LOCK)
    found = found or reference_problems(document)
    refuse("invalid_workflow_lock", "The compiled workflow file has problems:", found)
    workflow = LockedWorkflow(
        metadata=dict(document["metadata"]),
        steps=tuple(
            _locked_loop(step) if "loop" in step else _locked_step(step) for step in document["steps"]
        ),
        final=tuple(_locked_step(step) for step in document["final"]),
        deliver=dict(document["deliver"]),
        delivers=dict(document.get("delivers", {})),
        document=document,
    )
    refuse("invalid_workflow_lock", "The compiled workflow file has problems:", _order_problems(workflow))
    return workflow


def _order_problems(workflow: LockedWorkflow) -> list[str]:
    """A step needs only steps before it, so the file has no circle and nothing waits for ever."""
    found, known, loops = [], set(), 0

    def check(item: LockedStep | LockedLoop, name: str) -> None:
        if item.id in known:
            found.append(f"two steps have the id {item.id}")
        found.extend(
            f"{name}: no step before it has the id {need}" for need in item.needs if need not in known
        )

    for item in workflow.steps:
        if isinstance(item, LockedLoop):
            loops += 1
            check(item, item.id)
            for step in item.steps:
                check(step, step.name)
                known.add(step.id)
        else:
            check(item, item.name)
        known.add(item.id)
    for step in workflow.final:
        check(step, step.name)
        known.add(step.id)
    if loops > 1:
        found.append("a file can have one loop at most")
    return found


def _locked_step(step: Mapping[str, Any]) -> LockedStep:
    retry = step.get("retry", {"max_attempts": 1, "on": []})
    return LockedStep(
        id=step["id"].rsplit(".", 1)[-1],
        name=step["id"],
        uses=step["uses"],
        skill=dict(step["skill"]),
        needs=tuple(step["needs"]),
        task=step["task"],
        requirements=step["requirements"],
        inputs=dict(step.get("inputs", {})),
        skip_if_empty=tuple(step.get("skip_if_empty", [])),
        folders=tuple(step.get("folders", [])),
        settings=dict(step.get("with", {})),
        runtime=dict(step.get("runtime", {})),
        check_with=dict(step.get("check_with", {})),
        outputs=dict(step["outputs"]),
        stop_if=tuple(step.get("stop_if", [])),
        timeout=step["timeout"],
        max_attempts=retry["max_attempts"],
        retry_on=tuple(retry["on"]),
        on_error=step.get("on_error"),
        reuse=step.get("reuse", REUSE_ALWAYS),
    )


def _locked_loop(step: Mapping[str, Any]) -> LockedLoop:
    loop = step["loop"]
    return LockedLoop(
        id=step["id"],
        needs=tuple(step["needs"]),
        max_rounds=loop["max_rounds"],
        at_once=loop["at_once"],
        allow_failed=loop["allow_failed"],
        variables={name: dict(rule) for name, rule in loop["vars"].items()},
        steps=tuple(_locked_step(inner) for inner in loop["steps"]),
    )


__all__ = [
    "FileLoop",
    "FileStep",
    "LockedLoop",
    "LockedStep",
    "LockedWorkflow",
    "MAX_AT_ONCE",
    "MAX_ROUNDS",
    "REUSE_ALWAYS",
    "REUSE_NEVER",
    "REUSE_SAME_PLAN",
    "WorkflowFile",
    "file_problems",
    "parse_lock",
    "parse_workflow",
]
